//! Drop-in NVML (`libnvidia-ml`) C ABI library backed by AMDA runtime discovery.

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use amda_elf::IsaTarget;
use amda_hal::{
    discover_kfd_topology_devices, parse_kfd_topology_properties, DeviceBackend, DeviceInfo,
    MockBackend,
};
use core::ffi::{c_char, c_uint, c_ulonglong, c_void};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub type NvmlDeviceT = *mut c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NvmlReturnT {
    NVML_SUCCESS = 0,
    NVML_ERROR_UNINITIALIZED = 1,
    NVML_ERROR_INVALID_ARGUMENT = 2,
    NVML_ERROR_NOT_SUPPORTED = 3,
    NVML_ERROR_NO_PERMISSION = 4,
    NVML_ERROR_NOT_FOUND = 6,
    NVML_ERROR_INSUFFICIENT_SIZE = 7,
    NVML_ERROR_UNKNOWN = 999,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NvmlTemperatureSensorsT {
    NVML_TEMPERATURE_GPU = 0,
    NVML_TEMPERATURE_COUNT = 1,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct NvmlMemoryT {
    pub total: c_ulonglong,
    pub free: c_ulonglong,
    pub used: c_ulonglong,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct NvmlUtilizationT {
    pub gpu: c_uint,
    pub memory: c_uint,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct NvmlPciInfoT {
    pub busIdLegacy: [c_char; 16],
    pub domain: c_uint,
    pub bus: c_uint,
    pub device: c_uint,
    pub pciDeviceId: c_uint,
    pub pciSubSystemId: c_uint,
    pub busId: [c_char; 32],
}

#[derive(Default)]
struct NvmlState {
    init_count: usize,
    devices: Option<Vec<DeviceInfo>>,
}

fn discover_nvml_devices() -> Result<Vec<DeviceInfo>, NvmlReturnT> {
    let mode = std::env::var("AMDA_BACKEND")
        .unwrap_or_else(|_| "auto".to_owned())
        .to_ascii_lowercase();
    match mode.as_str() {
        "kfd" => discover_kfd_topology_devices().map_err(|_| NvmlReturnT::NVML_ERROR_UNKNOWN),
        "mock" => Ok(MockBackend::from_env().devices().to_vec()),
        _ => match discover_kfd_topology_devices() {
            Ok(devs) if !devs.is_empty() => Ok(devs),
            _ => Ok(MockBackend::from_env().devices().to_vec()),
        },
    }
}

static NVML_STATE: OnceLock<Mutex<NvmlState>> = OnceLock::new();

fn state() -> &'static Mutex<NvmlState> {
    NVML_STATE.get_or_init(|| Mutex::new(NvmlState::default()))
}

fn nvml_try<F>(f: F) -> NvmlReturnT
where
    F: FnOnce() -> Result<(), NvmlReturnT>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NvmlReturnT::NVML_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => NvmlReturnT::NVML_ERROR_UNKNOWN,
    }
}

fn get_runtime_and_device(device: NvmlDeviceT) -> Result<(usize, DeviceInfo), NvmlReturnT> {
    let st = state().lock().expect("nvml state lock");
    if st.init_count == 0 {
        return Err(NvmlReturnT::NVML_ERROR_UNINITIALIZED);
    }
    let devs = st
        .devices
        .as_ref()
        .ok_or(NvmlReturnT::NVML_ERROR_UNINITIALIZED)?;
    let raw = device as usize;
    let idx = raw
        .checked_sub(1)
        .ok_or(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT)?;
    let info = devs
        .get(idx)
        .cloned()
        .ok_or(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT)?;
    Ok((idx, info))
}

fn write_cstr_buf(dst: *mut c_char, capacity: usize, text: &str) -> Result<(), NvmlReturnT> {
    if dst.is_null() || capacity == 0 {
        return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
    }
    let bytes = text.as_bytes();
    if bytes.len() + 1 > capacity {
        return Err(NvmlReturnT::NVML_ERROR_INSUFFICIENT_SIZE);
    }
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
        *dst.add(bytes.len()) = 0;
    }
    Ok(())
}

fn write_fixed_cstr(dst: &mut [c_char], text: &str) {
    let bytes = text.as_bytes();
    let n = bytes.len().min(dst.len().saturating_sub(1));
    for slot in dst.iter_mut() {
        *slot = 0;
    }
    for (i, &b) in bytes[..n].iter().enumerate() {
        dst[i] = b as c_char;
    }
}

fn amd_pci_device_id(isa: IsaTarget) -> c_uint {
    match isa {
        IsaTarget::Gfx1100 => 0x744C_1002,
        IsaTarget::Gfx1101 => 0x747E_1002,
        IsaTarget::Gfx1102 => 0x7480_1002,
        IsaTarget::Gfx1103 => 0x15BF_1002,
        IsaTarget::Gfx1150 => 0x150E_1002,
        IsaTarget::Gfx1151 => 0x1586_1002,
        IsaTarget::Gfx950 => 0x74A5_1002,
        IsaTarget::Gfx942 => 0x74A1_1002,
        IsaTarget::Gfx90a => 0x740C_1002,
        IsaTarget::Gfx908 => 0x738C_1002,
        IsaTarget::Gfx1030 => 0x73BF_1002,
        IsaTarget::Gfx1200 => 0x7590_1002,
        IsaTarget::Gfx1201 => 0x7550_1002,
    }
}

/// Parsed PCI `domain:bus:device.function` address extracted from Linux `PCI_SLOT_NAME`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPciBdf {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
    pub bus_id: String,
    pub bus_id_legacy: String,
}

/// Parses a PCI BDF (`domain:bus:device.function`, e.g. `"0000:c1:00.0"`) or a Linux `uevent`
/// payload containing a `PCI_SLOT_NAME=...` line into structured NVML fields.
pub fn parse_pci_slot_name(input: &str) -> Option<ParsedPciBdf> {
    let raw = if input.contains("PCI_SLOT_NAME=") || input.contains('\n') {
        input.lines().find_map(|line| {
            line.trim()
                .strip_prefix("PCI_SLOT_NAME=")
                .map(str::trim)
        })?
    } else {
        input.trim().strip_prefix("PCI_SLOT_NAME=").unwrap_or(input.trim())
    };

    let mut colon_parts = raw.split(':');
    let domain_str = colon_parts.next()?;
    let bus_str = colon_parts.next()?;
    let dev_fn_str = colon_parts.next()?;
    if colon_parts.next().is_some() {
        return None;
    }

    let (dev_str, fn_str) = dev_fn_str.split_once('.')?;
    if domain_str.is_empty()
        || domain_str.len() > 8
        || !domain_str.chars().all(|c| c.is_ascii_hexdigit())
        || bus_str.is_empty()
        || bus_str.len() > 2
        || !bus_str.chars().all(|c| c.is_ascii_hexdigit())
        || dev_str.is_empty()
        || dev_str.len() > 2
        || !dev_str.chars().all(|c| c.is_ascii_hexdigit())
        || fn_str.len() != 1
        || !fn_str.chars().all(|c| c.is_ascii_hexdigit())
    {
        return None;
    }

    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u32::from_str_radix(bus_str, 16).ok()?;
    let device = u32::from_str_radix(dev_str, 16).ok()?;
    let function = u32::from_str_radix(fn_str, 16).ok()?;
    if bus > 0xFF || device > 0x1F || function > 0x7 {
        return None;
    }

    let bus_id = if domain > 0xFFFF {
        format!("{domain:08x}:{bus:02x}:{device:02x}.{function:x}")
    } else {
        format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}")
    };
    let bus_id_legacy = format!("{:04x}:{bus:02x}:{device:02x}.{function:x}", domain & 0xFFFF);

    Some(ParsedPciBdf {
        domain,
        bus,
        device,
        function,
        bus_id,
        bus_id_legacy,
    })
}

/// Filters `/sys/class/drm` `(entry_name, vendor_sysfs_text)` pairs to AMD GPUs (`0x1002`),
/// ignoring non-AMD BMC/iGPU cards (`card0` ASPEED/Matrox) and connector entries (`card1-DP-1`),
/// and sorts `card<N>` **numerically** by `<N>` (`card2` before `card10`).
pub fn filter_and_sort_drm_cards<S1: AsRef<str>, S2: AsRef<str>>(
    entries: &[(S1, Option<S2>)],
) -> Vec<String> {
    let mut matched: Vec<(u32, String)> = Vec::new();
    for (name_ref, vendor_opt) in entries {
        let name = name_ref.as_ref().trim();
        let Some(num_str) = name.strip_prefix("card") else {
            continue;
        };
        if num_str.is_empty() || !num_str.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(card_idx) = num_str.parse::<u32>() else {
            continue;
        };
        let is_amd = vendor_opt
            .as_ref()
            .is_some_and(|v| v.as_ref().trim().eq_ignore_ascii_case("0x1002"));
        if is_amd {
            matched.push((card_idx, name.to_owned()));
        }
    }
    matched.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    matched.into_iter().map(|(_, name)| name).collect()
}

/// Extracts `drm_render_minor` numbers from `/sys/class/kfd/kfd/topology/nodes/<N>/properties`
/// `(node_dir_name, properties_text)` pairs sorted **numerically** by `<N>`, skipping CPU-only
/// nodes (`simd_count == 0` or `gfx_target_version == 0`) and unsupported GPU targets identically
/// to `KfdBackend`.
pub fn resolve_kfd_render_minors<S1: AsRef<str>, S2: AsRef<str>>(
    nodes: &[(S1, S2)],
) -> Vec<u32> {
    let mut numbered: Vec<(u32, &str)> = Vec::new();
    for (dir_name, props_text) in nodes {
        let trimmed = dir_name.as_ref().trim();
        if trimmed.is_empty() || !trimmed.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if let Ok(node_num) = trimmed.parse::<u32>() {
            numbered.push((node_num, props_text.as_ref()));
        }
    }
    numbered.sort_by_key(|&(n, _)| n);

    let mut minors = Vec::new();
    for (_, props_text) in numbered {
        if let Some(props) = parse_kfd_topology_properties(props_text) {
            if props.drm_render_minor > 0
                && amda_hal::decode_gfx_target_version(props.gfx_target_version).ok().is_some()
            {
                minors.push(props.drm_render_minor);
            }
        }
    }
    minors
}

fn parse_sysfs_hex_u16(text: &str) -> Option<u16> {
    let t = text.trim();
    let hex = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    if hex.is_empty() || hex.len() > 4 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u16::from_str_radix(hex, 16).ok()
}

fn parse_sysfs_pci_id_pair(vendor_text: &str, device_text: &str) -> Option<c_uint> {
    let vendor = u32::from(parse_sysfs_hex_u16(vendor_text)?);
    let device = u32::from(parse_sysfs_hex_u16(device_text)?);
    Some((device << 16) | vendor)
}

fn resolve_drm_device_dir_in(sysfs_root: &Path, dev_idx: usize) -> Option<PathBuf> {
    // 1. Prefer KFD topology `/sys/class/kfd/kfd/topology/nodes/<N>/properties` -> `renderD{minor}/device`
    let kfd_nodes_dir = sysfs_root.join("class/kfd/kfd/topology/nodes");
    if let Ok(entries) = fs::read_dir(&kfd_nodes_dir) {
        let mut raw_nodes: Vec<(String, String)> = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if let Ok(props_text) = fs::read_to_string(entry.path().join("properties")) {
                raw_nodes.push((name, props_text));
            }
        }
        let minors = resolve_kfd_render_minors(&raw_nodes);
        if let Some(&minor) = minors.get(dev_idx) {
            let render_dev = sysfs_root.join(format!("class/drm/renderD{minor}/device"));
            if render_dev.exists() {
                return Some(render_dev);
            }
        }
    }

    // 2. Fall back to `/sys/class/drm/card<N>` sorted numerically and filtered to AMD `0x1002`.
    let drm_dir = sysfs_root.join("class/drm");
    if let Ok(entries) = fs::read_dir(&drm_dir) {
        let mut raw_cards: Vec<(String, Option<String>)> = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if !name.starts_with("card") {
                continue;
            }
            let vendor = fs::read_to_string(entry.path().join("device/vendor")).ok();
            raw_cards.push((name, vendor));
        }
        let sorted_amd_cards = filter_and_sort_drm_cards(&raw_cards);
        if let Some(card) = sorted_amd_cards.get(dev_idx) {
            let card_dev = drm_dir.join(card).join("device");
            if card_dev.exists() {
                return Some(card_dev);
            }
        }
    }

    None
}

fn linux_sysfs_root() -> Option<&'static Path> {
    if cfg!(target_os = "linux") {
        Some(Path::new("/sys"))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DrmTelemetry {
    vram_used: Option<u64>,
    gpu_busy: Option<c_uint>,
    mem_busy: Option<c_uint>,
    temp_c: Option<c_uint>,
}

fn probe_drm_telemetry_in(sysfs_root: &Path, dev_idx: usize) -> DrmTelemetry {
    let Some(base) = resolve_drm_device_dir_in(sysfs_root, dev_idx) else {
        return DrmTelemetry::default();
    };
    let vram_used_raw = fs::read_to_string(base.join("mem_info_vram_used"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let gtt_used_raw = fs::read_to_string(base.join("mem_info_gtt_used"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let vram_used = vram_used_raw
        .filter(|&v| v > 0)
        .or(gtt_used_raw)
        .or(vram_used_raw);
    let gpu_busy = fs::read_to_string(base.join("gpu_busy_percent"))
        .ok()
        .and_then(|s| s.trim().parse::<c_uint>().ok())
        .map(|v| v.min(100));
    let mem_busy = fs::read_to_string(base.join("mem_busy_percent"))
        .ok()
        .and_then(|s| s.trim().parse::<c_uint>().ok())
        .map(|v| v.min(100));
    let mut temp_c = None;
    if let Ok(hwmons) = fs::read_dir(base.join("hwmon")) {
        let mut hw_paths: Vec<PathBuf> = hwmons.filter_map(Result::ok).map(|h| h.path()).collect();
        hw_paths.sort();
        for hw in hw_paths {
            if let Ok(raw) = fs::read_to_string(hw.join("temp1_input")) {
                if let Ok(millic) = raw.trim().parse::<i32>() {
                    if millic >= 0 {
                        temp_c = Some((millic as c_uint) / 1000);
                        break;
                    }
                }
            }
        }
    }
    DrmTelemetry {
        vram_used,
        gpu_busy,
        mem_busy,
        temp_c,
    }
}

fn probe_linux_drm_telemetry(dev_idx: usize) -> DrmTelemetry {
    let Some(root) = linux_sysfs_root() else {
        return DrmTelemetry::default();
    };
    probe_drm_telemetry_in(root, dev_idx)
}

fn memory_info_from_telemetry(
    total: u64,
    telemetry: DrmTelemetry,
) -> Result<NvmlMemoryT, NvmlReturnT> {
    let used = telemetry
        .vram_used
        .ok_or(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)?
        .min(total);
    Ok(NvmlMemoryT {
        total,
        free: total.saturating_sub(used),
        used,
    })
}

fn temperature_from_telemetry(telemetry: DrmTelemetry) -> Result<c_uint, NvmlReturnT> {
    telemetry
        .temp_c
        .ok_or(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
}

fn utilization_from_telemetry(telemetry: DrmTelemetry) -> Result<NvmlUtilizationT, NvmlReturnT> {
    Ok(NvmlUtilizationT {
        gpu: telemetry
            .gpu_busy
            .ok_or(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)?,
        memory: telemetry
            .mem_busy
            .ok_or(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)?,
    })
}

fn probe_pci_info_in(
    sysfs_root: Option<&Path>,
    dev_idx: usize,
    fallback_isa: IsaTarget,
) -> NvmlPciInfoT {
    let fallback_bus = ((dev_idx + 1) & 0xFF) as c_uint;
    let fallback_bdf = format!("0000:{fallback_bus:02x}:00.0");

    let mut domain: c_uint = 0;
    let mut bus: c_uint = fallback_bus;
    let mut device_num: c_uint = 0;
    let mut bus_id_str = fallback_bdf.clone();
    let mut bus_id_legacy_str = fallback_bdf;
    let mut pci_device_id = amd_pci_device_id(fallback_isa);
    let mut pci_subsys_id: c_uint = 0x0B0C_1002;

    if let Some(base) = sysfs_root.and_then(|root| resolve_drm_device_dir_in(root, dev_idx)) {
        if let Ok(uevent) = fs::read_to_string(base.join("uevent")) {
            if let Some(parsed) = parse_pci_slot_name(&uevent) {
                domain = parsed.domain;
                bus = parsed.bus;
                device_num = parsed.device;
                bus_id_str = parsed.bus_id;
                bus_id_legacy_str = parsed.bus_id_legacy;
            }
        }
        if let (Ok(ven), Ok(dev)) = (
            fs::read_to_string(base.join("vendor")),
            fs::read_to_string(base.join("device")),
        ) {
            if let Some(combined) = parse_sysfs_pci_id_pair(&ven, &dev) {
                pci_device_id = combined;
            }
        }
        if let (Ok(sven), Ok(sdev)) = (
            fs::read_to_string(base.join("subsystem_vendor")),
            fs::read_to_string(base.join("subsystem_device")),
        ) {
            if let Some(combined) = parse_sysfs_pci_id_pair(&sven, &sdev) {
                pci_subsys_id = combined;
            }
        }
    }

    let mut out = NvmlPciInfoT {
        domain,
        bus,
        device: device_num,
        pciDeviceId: pci_device_id,
        pciSubSystemId: pci_subsys_id,
        ..NvmlPciInfoT::default()
    };
    write_fixed_cstr(&mut out.busId, &bus_id_str);
    write_fixed_cstr(&mut out.busIdLegacy, &bus_id_legacy_str);
    out
}

#[no_mangle]
pub extern "C" fn nvmlInit_v2() -> NvmlReturnT {
    nvmlInitWithFlags(0)
}

#[no_mangle]
pub extern "C" fn nvmlInit() -> NvmlReturnT {
    nvmlInitWithFlags(0)
}

#[no_mangle]
pub extern "C" fn nvmlInitWithFlags(_flags: c_uint) -> NvmlReturnT {
    nvml_try(|| {
        let mut st = state().lock().expect("nvml state lock");
        if st.devices.is_none() {
            let devs = discover_nvml_devices()?;
            st.devices = Some(devs);
        }
        st.init_count += 1;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlShutdown() -> NvmlReturnT {
    nvml_try(|| {
        let mut st = state().lock().expect("nvml state lock");
        if st.init_count == 0 {
            return Err(NvmlReturnT::NVML_ERROR_UNINITIALIZED);
        }
        st.init_count -= 1;
        if st.init_count == 0 {
            st.devices = None;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetCount_v2(deviceCount: *mut c_uint) -> NvmlReturnT {
    nvml_try(|| {
        if deviceCount.is_null() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let st = state().lock().expect("nvml state lock");
        if st.init_count == 0 {
            return Err(NvmlReturnT::NVML_ERROR_UNINITIALIZED);
        }
        let devs = st
            .devices
            .as_ref()
            .ok_or(NvmlReturnT::NVML_ERROR_UNINITIALIZED)?;
        unsafe {
            *deviceCount = devs.len() as c_uint;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetCount(deviceCount: *mut c_uint) -> NvmlReturnT {
    nvmlDeviceGetCount_v2(deviceCount)
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetHandleByIndex_v2(
    index: c_uint,
    device: *mut NvmlDeviceT,
) -> NvmlReturnT {
    nvml_try(|| {
        if device.is_null() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let st = state().lock().expect("nvml state lock");
        if st.init_count == 0 {
            return Err(NvmlReturnT::NVML_ERROR_UNINITIALIZED);
        }
        let devs = st
            .devices
            .as_ref()
            .ok_or(NvmlReturnT::NVML_ERROR_UNINITIALIZED)?;
        let idx = index as usize;
        if idx >= devs.len() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        unsafe {
            *device = (idx + 1) as NvmlDeviceT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetHandleByIndex(
    index: c_uint,
    device: *mut NvmlDeviceT,
) -> NvmlReturnT {
    nvmlDeviceGetHandleByIndex_v2(index, device)
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetName(
    device: NvmlDeviceT,
    name: *mut c_char,
    length: c_uint,
) -> NvmlReturnT {
    nvml_try(|| {
        let (_, info) = get_runtime_and_device(device)?;
        write_cstr_buf(name, length as usize, &info.name)
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetMemoryInfo(
    device: NvmlDeviceT,
    memory: *mut NvmlMemoryT,
) -> NvmlReturnT {
    nvml_try(|| {
        if memory.is_null() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let (idx, info) = get_runtime_and_device(device)?;
        let total = info.vram_bytes;
        let out = if info.backend_name == "mock-virtual-gpu" {
            NvmlMemoryT {
                total,
                free: total,
                used: 0,
            }
        } else {
            memory_info_from_telemetry(total, probe_linux_drm_telemetry(idx))?
        };
        unsafe {
            *memory = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetUUID(
    device: NvmlDeviceT,
    uuid: *mut c_char,
    length: c_uint,
) -> NvmlReturnT {
    nvml_try(|| {
        let (idx, info) = get_runtime_and_device(device)?;
        let formatted = format!("GPU-amda-{}-{idx:04}", info.isa);
        write_cstr_buf(uuid, length as usize, &formatted)
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetTemperature(
    device: NvmlDeviceT,
    sensorType: NvmlTemperatureSensorsT,
    temp: *mut c_uint,
) -> NvmlReturnT {
    nvml_try(|| {
        if temp.is_null() || sensorType != NvmlTemperatureSensorsT::NVML_TEMPERATURE_GPU {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let (idx, info) = get_runtime_and_device(device)?;
        let reading = if info.backend_name == "mock-virtual-gpu" {
            42
        } else {
            temperature_from_telemetry(probe_linux_drm_telemetry(idx))?
        };
        unsafe {
            *temp = reading;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetUtilizationRates(
    device: NvmlDeviceT,
    utilization: *mut NvmlUtilizationT,
) -> NvmlReturnT {
    nvml_try(|| {
        if utilization.is_null() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let (idx, info) = get_runtime_and_device(device)?;
        let (gpu, memory) = if info.backend_name == "mock-virtual-gpu" {
            (0, 0)
        } else {
            let tel = utilization_from_telemetry(probe_linux_drm_telemetry(idx))?;
            (tel.gpu, tel.memory)
        };
        unsafe {
            *utilization = NvmlUtilizationT { gpu, memory };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetPciInfo_v3(
    device: NvmlDeviceT,
    pci: *mut NvmlPciInfoT,
) -> NvmlReturnT {
    nvml_try(|| {
        if pci.is_null() {
            return Err(NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT);
        }
        let (idx, info) = get_runtime_and_device(device)?;
        let sysfs = if info.backend_name == "mock-virtual-gpu" {
            None
        } else {
            linux_sysfs_root()
        };
        let out = probe_pci_info_in(sysfs, idx, info.isa);
        unsafe {
            *pci = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetPciInfo_v2(
    device: NvmlDeviceT,
    pci: *mut NvmlPciInfoT,
) -> NvmlReturnT {
    nvmlDeviceGetPciInfo_v3(device, pci)
}

#[no_mangle]
pub extern "C" fn nvmlDeviceGetPciInfo(
    device: NvmlDeviceT,
    pci: *mut NvmlPciInfoT,
) -> NvmlReturnT {
    nvmlDeviceGetPciInfo_v2(device, pci)
}

#[no_mangle]
pub extern "C" fn nvmlErrorString(result: NvmlReturnT) -> *const c_char {
    let msg: &'static [u8] = match result {
        NvmlReturnT::NVML_SUCCESS => b"Success\0",
        NvmlReturnT::NVML_ERROR_UNINITIALIZED => b"Uninitialized\0",
        NvmlReturnT::NVML_ERROR_INVALID_ARGUMENT => b"Invalid Argument\0",
        NvmlReturnT::NVML_ERROR_NOT_SUPPORTED => b"Not Supported\0",
        NvmlReturnT::NVML_ERROR_NO_PERMISSION => b"No Permission\0",
        NvmlReturnT::NVML_ERROR_NOT_FOUND => b"Not Found\0",
        NvmlReturnT::NVML_ERROR_INSUFFICIENT_SIZE => b"Insufficient Size\0",
        NvmlReturnT::NVML_ERROR_UNKNOWN => b"Unknown Error\0",
    };
    msg.as_ptr() as *const c_char
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::CStr;

    static NVML_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn nvml_lifecycle_and_device_queries() {
        let _guard = NVML_TEST_LOCK.lock().expect("nvml lock");

        // Ensure uninitialized check when refcount == 0
        let mut cnt = 0;
        assert_eq!(nvmlDeviceGetCount_v2(&mut cnt), NvmlReturnT::NVML_ERROR_UNINITIALIZED);

        assert_eq!(nvmlInit_v2(), NvmlReturnT::NVML_SUCCESS);
        assert_eq!(nvmlInitWithFlags(0), NvmlReturnT::NVML_SUCCESS);

        assert_eq!(nvmlDeviceGetCount_v2(&mut cnt), NvmlReturnT::NVML_SUCCESS);
        assert!(cnt >= 1);

        let mut dev: NvmlDeviceT = core::ptr::null_mut();
        assert_eq!(nvmlDeviceGetHandleByIndex_v2(0, &mut dev), NvmlReturnT::NVML_SUCCESS);
        assert!(!dev.is_null());

        let mut name_buf = [0 as c_char; 128];
        assert_eq!(
            nvmlDeviceGetName(dev, name_buf.as_mut_ptr(), 128),
            NvmlReturnT::NVML_SUCCESS
        );
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(name.contains("AMD"));

        let mut mem = NvmlMemoryT::default();
        assert_eq!(nvmlDeviceGetMemoryInfo(dev, &mut mem), NvmlReturnT::NVML_SUCCESS);
        assert!(mem.total > 0 && mem.free <= mem.total);

        let mut uuid_buf = [0 as c_char; 64];
        assert_eq!(
            nvmlDeviceGetUUID(dev, uuid_buf.as_mut_ptr(), 64),
            NvmlReturnT::NVML_SUCCESS
        );
        let uuid = unsafe { CStr::from_ptr(uuid_buf.as_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(uuid.starts_with("GPU-amda-"));

        assert_eq!(
            nvmlDeviceGetUUID(dev, uuid_buf.as_mut_ptr(), 4),
            NvmlReturnT::NVML_ERROR_INSUFFICIENT_SIZE
        );

        let mut temp = 0;
        assert_eq!(
            nvmlDeviceGetTemperature(dev, NvmlTemperatureSensorsT::NVML_TEMPERATURE_GPU, &mut temp),
            NvmlReturnT::NVML_SUCCESS
        );
        assert!(temp < 200);

        let mut util = NvmlUtilizationT { gpu: 99, memory: 99 };
        assert_eq!(nvmlDeviceGetUtilizationRates(dev, &mut util), NvmlReturnT::NVML_SUCCESS);
        assert!(util.gpu <= 100 && util.memory <= 100);

        let mut pci = NvmlPciInfoT::default();
        assert_eq!(nvmlDeviceGetPciInfo_v2(dev, &mut pci), NvmlReturnT::NVML_SUCCESS);
        assert_eq!(pci.pciDeviceId & 0xFFFF, 0x1002);
        let bus_id = unsafe { CStr::from_ptr(pci.busId.as_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(parse_pci_slot_name(bus_id).is_some());

        let mut pci_v3 = NvmlPciInfoT::default();
        assert_eq!(
            nvmlDeviceGetPciInfo_v3(dev, &mut pci_v3),
            NvmlReturnT::NVML_SUCCESS
        );
        assert_eq!(pci_v3.pciDeviceId, pci.pciDeviceId);
        assert_eq!(pci_v3.busId, pci.busId);

        let ok_str = unsafe { CStr::from_ptr(nvmlErrorString(NvmlReturnT::NVML_SUCCESS)) }
            .to_str()
            .expect("utf8");
        assert_eq!(ok_str, "Success");

        assert_eq!(nvmlShutdown(), NvmlReturnT::NVML_SUCCESS);
        // Second init still active
        assert_eq!(nvmlDeviceGetCount_v2(&mut cnt), NvmlReturnT::NVML_SUCCESS);
        assert_eq!(nvmlShutdown(), NvmlReturnT::NVML_SUCCESS);
    }

    #[test]
    fn drm_card_filtering_and_numeric_sorting_skips_bmc() {
        let entries = [
            ("card10", Some("0x1002\n")),
            ("card0", Some("0x1a03\n")), // ASPEED BMC
            ("card2", Some("0x1002\n")),
            ("card1", Some("0x102b\n")), // Matrox BMC
            ("card3", Some("0x1002")),
            ("card3-DP-1", Some("0x1002\n")), // DRM connector, not a card<N>
            ("renderD128", Some("0x1002\n")),
            ("card9", None),
        ];
        let sorted = filter_and_sort_drm_cards(&entries);
        assert_eq!(sorted, vec!["card2", "card3", "card10"]);
    }

    #[test]
    fn kfd_topology_render_minors_numeric_order_and_cpu_filter() {
        let cpu0 = "cpu_cores_count 64\nsimd_count 0\ngfx_target_version 0\n";
        let cpu1 = "cpu_cores_count 64\nsimd_count 0\ngfx_target_version 0\n";
        // Unsupported Ryzen Raphael/Granite Ridge iGPU (`gfx1036` = `100306`) must be skipped
        // identically to `KfdBackend` so `dev_idx 0` resolves to the supported dGPU (`renderD129`).
        let ryzen_igpu_node_1 = "\
gpu_id 12001
simd_count 4
simd_per_cu 2
gfx_target_version 100306
drm_render_minor 128
";
        let gpu_node_2 = "\
gpu_id 50001
simd_count 1216
simd_per_cu 4
gfx_target_version 90402
drm_render_minor 129
";
        let gpu_node_10 = "\
gpu_id 50009
simd_count 1216
simd_per_cu 4
gfx_target_version 90402
drm_render_minor 137
";
        // Provide out-of-order directory names ("10" before "2") to verify numeric sorting.
        let nodes = [
            ("10", gpu_node_10),
            ("0", cpu0),
            ("1", ryzen_igpu_node_1),
            ("2", gpu_node_2),
            ("3", cpu1),
            ("non_numeric", gpu_node_2),
        ];
        let minors = resolve_kfd_render_minors(&nodes);
        assert_eq!(minors, vec![129, 137]);
    }

    #[test]
    fn pci_slot_name_hex_bdf_and_uevent_parsing() {
        let bdf = parse_pci_slot_name("0000:c1:00.0").expect("valid hex BDF");
        assert_eq!(bdf.domain, 0x0000);
        assert_eq!(bdf.bus, 0xC1);
        assert_eq!(bdf.device, 0x00);
        assert_eq!(bdf.function, 0);
        assert_eq!(bdf.bus_id, "0000:c1:00.0");
        assert_eq!(bdf.bus_id_legacy, "0000:c1:00.0");

        let uevent = "\
DRIVER=amdgpu
PCI_CLASS=38000
PCI_ID=1002:74A1
PCI_SUBSYS_ID=1002:0C34
PCI_SLOT_NAME=0000:8a:1f.3
MODALIAS=pci:v00001002d000074A1
";
        let from_uevent = parse_pci_slot_name(uevent).expect("uevent PCI_SLOT_NAME");
        assert_eq!(from_uevent.domain, 0);
        assert_eq!(from_uevent.bus, 0x8A);
        assert_eq!(from_uevent.device, 0x1F);
        assert_eq!(from_uevent.function, 3);
        assert_eq!(from_uevent.bus_id, "0000:8a:1f.3");

        let wide_domain = parse_pci_slot_name("00010000:04:00.0").expect("32-bit PCI domain");
        assert_eq!(wide_domain.domain, 0x0001_0000);
        assert_eq!(wide_domain.bus, 4);
        assert_eq!(wide_domain.bus_id, "00010000:04:00.0");
        assert_eq!(wide_domain.bus_id_legacy, "0000:04:00.0");

        assert!(parse_pci_slot_name("").is_none());
        assert!(parse_pci_slot_name("DRIVER=amdgpu\n").is_none());
        assert!(parse_pci_slot_name("0000:zz:00.0").is_none());
        assert!(parse_pci_slot_name("0000:c1:20.0").is_none()); // PCI slot device > 0x1F (5-bit max)
        assert!(parse_pci_slot_name("0000:c1:00.9").is_none()); // function > 7
        assert!(parse_pci_slot_name("0000:c1:00").is_none());
    }

    #[test]
    fn missing_and_partial_drm_telemetry_is_unavailable() {
        let tmp_root = std::env::temp_dir().join(format!(
            "amda_nvml_missing_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp_root).unwrap();

        let empty = probe_drm_telemetry_in(&tmp_root, 0);
        assert_eq!(empty, DrmTelemetry::default());
        assert!(matches!(
            memory_info_from_telemetry(1024, empty),
            Err(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
        ));
        assert_eq!(
            temperature_from_telemetry(empty),
            Err(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
        );
        assert!(matches!(
            utilization_from_telemetry(empty),
            Err(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
        ));

        let device = tmp_root.join("class/drm/card0/device");
        fs::create_dir_all(device.join("hwmon/hwmon0")).unwrap();
        fs::write(device.join("vendor"), "0x1002\n").unwrap();
        fs::write(device.join("mem_info_vram_used"), "0\n").unwrap();
        fs::write(device.join("gpu_busy_percent"), "0\n").unwrap();
        fs::write(device.join("hwmon/hwmon0/temp1_input"), "-2000\n").unwrap();

        let partial = probe_drm_telemetry_in(&tmp_root, 0);
        assert_eq!(partial.vram_used, Some(0));
        assert_eq!(partial.temp_c, None);
        let memory = memory_info_from_telemetry(1024, partial).unwrap();
        assert_eq!((memory.total, memory.free, memory.used), (1024, 1024, 0));
        assert_eq!(
            temperature_from_telemetry(partial),
            Err(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
        );
        assert!(matches!(
            utilization_from_telemetry(partial),
            Err(NvmlReturnT::NVML_ERROR_NOT_SUPPORTED)
        ));

        fs::write(device.join("mem_busy_percent"), "0\n").unwrap();
        fs::write(device.join("hwmon/hwmon0/temp1_input"), "58000\n").unwrap();
        let complete = probe_drm_telemetry_in(&tmp_root, 0);
        assert_eq!(temperature_from_telemetry(complete), Ok(58));
        let util = utilization_from_telemetry(complete).unwrap();
        assert_eq!((util.gpu, util.memory), (0, 0));

        fs::remove_dir_all(&tmp_root).unwrap();
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn real_device_queries_preserve_outputs_without_telemetry() {
        let _guard = NVML_TEST_LOCK.lock().unwrap();
        assert_eq!(nvmlInit_v2(), NvmlReturnT::NVML_SUCCESS);
        let original_backend = {
            let mut st = state().lock().unwrap();
            let device = &mut st.devices.as_mut().unwrap()[0];
            std::mem::replace(&mut device.backend_name, "kfd")
        };
        let dev = 1 as NvmlDeviceT;
        let mut memory = NvmlMemoryT {
            total: 11,
            free: 22,
            used: 33,
        };
        let memory_status = nvmlDeviceGetMemoryInfo(dev, &mut memory);
        let mut temp = 77;
        let temp_status = nvmlDeviceGetTemperature(
            dev,
            NvmlTemperatureSensorsT::NVML_TEMPERATURE_GPU,
            &mut temp,
        );
        let mut utilization = NvmlUtilizationT { gpu: 88, memory: 99 };
        let utilization_status = nvmlDeviceGetUtilizationRates(dev, &mut utilization);
        {
            let mut st = state().lock().unwrap();
            st.devices.as_mut().unwrap()[0].backend_name = original_backend;
        }
        assert_eq!(nvmlShutdown(), NvmlReturnT::NVML_SUCCESS);

        assert_eq!(memory_status, NvmlReturnT::NVML_ERROR_NOT_SUPPORTED);
        assert_eq!((memory.total, memory.free, memory.used), (11, 22, 33));
        assert_eq!(temp_status, NvmlReturnT::NVML_ERROR_NOT_SUPPORTED);
        assert_eq!(temp, 77);
        assert_eq!(utilization_status, NvmlReturnT::NVML_ERROR_NOT_SUPPORTED);
        assert_eq!((utilization.gpu, utilization.memory), (88, 99));
    }

    #[test]
    fn synthetic_sysfs_kfd_render_minor_and_drm_fallback_end_to_end() {
        let tmp_root = std::env::temp_dir().join(format!(
            "amda_nvml_sysfs_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&tmp_root);

        // Build KFD topology: node 0 (CPU), node 2 (renderD129), node 10 (renderD137)
        let kfd_base = tmp_root.join("class/kfd/kfd/topology/nodes");
        fs::create_dir_all(kfd_base.join("0")).unwrap();
        fs::write(
            kfd_base.join("0/properties"),
            "simd_count 0\ngfx_target_version 0\n",
        )
        .unwrap();

        fs::create_dir_all(kfd_base.join("2")).unwrap();
        fs::write(
            kfd_base.join("2/properties"),
            "gpu_id 100\nsimd_count 1216\nsimd_per_cu 4\ngfx_target_version 90402\ndrm_render_minor 129\n",
        )
        .unwrap();

        fs::create_dir_all(kfd_base.join("10")).unwrap();
        fs::write(
            kfd_base.join("10/properties"),
            "gpu_id 101\nsimd_count 1216\nsimd_per_cu 4\ngfx_target_version 90402\ndrm_render_minor 137\n",
        )
        .unwrap();

        // Populate renderD129/device and renderD137/device with real PCI uevent & telemetry
        let r129 = tmp_root.join("class/drm/renderD129/device");
        fs::create_dir_all(r129.join("hwmon/hwmon0")).unwrap();
        fs::write(r129.join("vendor"), "0x1002\n").unwrap();
        fs::write(r129.join("device"), "0x74a1\n").unwrap();
        fs::write(r129.join("subsystem_vendor"), "0x1002\n").unwrap();
        fs::write(r129.join("subsystem_device"), "0x0c34\n").unwrap();
        fs::write(r129.join("uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:c1:00.0\n").unwrap();
        fs::write(r129.join("mem_info_vram_used"), "4294967296\n").unwrap();
        fs::write(r129.join("gpu_busy_percent"), "73\n").unwrap();
        fs::write(r129.join("mem_busy_percent"), "41\n").unwrap();
        fs::write(r129.join("hwmon/hwmon0/temp1_input"), "58000\n").unwrap();

        let r137 = tmp_root.join("class/drm/renderD137/device");
        fs::create_dir_all(r137.join("hwmon/hwmon0")).unwrap();
        fs::write(r137.join("vendor"), "0x1002\n").unwrap();
        fs::write(r137.join("device"), "0x74a1\n").unwrap();
        fs::write(r137.join("uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:e3:00.0\n").unwrap();
        fs::write(r137.join("mem_info_vram_used"), "0\n").unwrap();
        fs::write(r137.join("mem_info_gtt_used"), "1073741824\n").unwrap();
        fs::write(r137.join("hwmon/hwmon0/temp1_input"), "-2000\n").unwrap();

        assert_eq!(
            probe_drm_telemetry_in(&tmp_root, 0),
            DrmTelemetry {
                vram_used: Some(4_294_967_296),
                gpu_busy: Some(73),
                mem_busy: Some(41),
                temp_c: Some(58),
            }
        );
        assert_eq!(
            probe_drm_telemetry_in(&tmp_root, 1),
            DrmTelemetry {
                vram_used: Some(1_073_741_824),
                gpu_busy: None,
                mem_busy: None,
                temp_c: None,
            }
        );
        let pci0 = probe_pci_info_in(Some(&tmp_root), 0, IsaTarget::Gfx942);
        assert_eq!(pci0.domain, 0);
        assert_eq!(pci0.bus, 0xC1);
        assert_eq!(pci0.device, 0);
        assert_eq!(pci0.pciDeviceId, 0x74A1_1002);
        assert_eq!(pci0.pciSubSystemId, 0x0C34_1002);
        let bus0 = unsafe { CStr::from_ptr(pci0.busId.as_ptr()) }.to_str().unwrap();
        assert_eq!(bus0, "0000:c1:00.0");

        let pci1 = probe_pci_info_in(Some(&tmp_root), 1, IsaTarget::Gfx942);
        assert_eq!(pci1.bus, 0xE3);
        let bus1 = unsafe { CStr::from_ptr(pci1.busId.as_ptr()) }.to_str().unwrap();
        assert_eq!(bus1, "0000:e3:00.0");

        // Remove KFD tree and verify `/sys/class/drm/card<N>` fallback skips BMC `card0` and sorts `card2` before `card10`.
        fs::remove_dir_all(tmp_root.join("class/kfd")).unwrap();
        let c0 = tmp_root.join("class/drm/card0/device");
        let c2 = tmp_root.join("class/drm/card2/device");
        let c10 = tmp_root.join("class/drm/card10/device");
        fs::create_dir_all(&c0).unwrap();
        fs::create_dir_all(&c2).unwrap();
        fs::create_dir_all(&c10).unwrap();
        fs::write(c0.join("vendor"), "0x1a03\n").unwrap(); // BMC ignored
        fs::write(c2.join("vendor"), "0x1002\n").unwrap();
        fs::write(c2.join("device"), "0x744c\n").unwrap();
        fs::write(c2.join("uevent"), "PCI_SLOT_NAME=0000:03:00.0\n").unwrap();
        fs::write(c10.join("vendor"), "0x1002\n").unwrap();
        fs::write(c10.join("device"), "0x744c\n").unwrap();
        fs::write(c10.join("uevent"), "PCI_SLOT_NAME=0000:45:00.0\n").unwrap();

        let fb0 = probe_pci_info_in(Some(&tmp_root), 0, IsaTarget::Gfx1100);
        assert_eq!(fb0.bus, 0x03);
        assert_eq!(fb0.pciDeviceId, 0x744C_1002);
        let fb1 = probe_pci_info_in(Some(&tmp_root), 1, IsaTarget::Gfx1100);
        assert_eq!(fb1.bus, 0x45);

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
