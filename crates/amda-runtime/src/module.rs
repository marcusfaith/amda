//! Module loader, kernel descriptor wrapper, and kernarg buffer packing.

use crate::error::RuntimeError;
use amda_compiler::{
    fingerprint_ggml_fattn_tile, fingerprint_ggml_mmq, fingerprint_ggml_mmvq,
    ggml_mmq_kernel_name, ggml_mmvq_kernel_name, ggml_mmvq_qkv3_kernel_name,
    inspect_module_bytes_for_target, is_ggml_fattn_combine_symbol, is_ggml_mmq_fixup_symbol,
    scan_ptx_entries_fast, sha256, CompileTier, Compiler, ExtractedInput, GgmlMmQuantType,
    IrKernel, IrModule, MmqTileVariant, MmvqWaveWidth, ParsedGgmlFattnTileSymbol,
    ParsedGgmlMmqSymbol, ParsedGgmlMmvqSymbol, PtxModule, RegAllocSummary, TierPolicy,
    GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME, GGML_FATTN_MFMA_F16, GGML_MMVQ_GLU_Q8_1_KERNEL_NAME,
    GGML_RMS_NORM_Q8_1_KERNEL_NAME, GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME, WARP_PACK64_SUFFIX,
};
use amda_elf::{parse_hsaco, IsaTarget, KernelMetadata};
use amda_hal::{CodeObjectId, DeviceBackend, KernelHandle};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const LAZY_PTX_KERNEL_THRESHOLD: usize = 8;

pub(crate) fn prefer_native_hsaco(backend: &dyn DeviceBackend, device: usize) -> bool {
    backend
        .devices()
        .get(device)
        .is_none_or(|d| d.backend_name != "mock-virtual-gpu")
}

/// Pre-loaded native Wave64/Wave32 `ggml` `mmvq` kernel handle & metadata entry.
#[derive(Debug, Clone)]
pub struct MmvqNativeEntry {
    pub handle: KernelHandle,
    pub metadata: KernelMetadata,
}

/// Device-loaded native `Q4_GEMV_MODULE` lookup table shared across eager launches and graphs.
#[derive(Debug)]
pub struct MmvqNativeTable {
    pub code_object: CodeObjectId,
    pub single: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub qkv3: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub rms_norm_q8_1: MmvqNativeEntry,
    pub fattn_combine_q8_1: MmvqNativeEntry,
    pub mmvq_glu_q8_1: MmvqNativeEntry,
    pub rope_qk_set_rows_v: MmvqNativeEntry,
}

impl MmvqNativeTable {
    /// Compiles (or hits embedded AOT) and loads the native quantized `mmvq` module onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_q4_gemv_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut single = HashMap::with_capacity(10);
        let mut qkv3 = HashMap::with_capacity(10);
        for width in MmvqWaveWidth::ALL {
            for qtype in GgmlMmQuantType::ALL {
                let s_name = ggml_mmvq_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &s_name) {
                    Ok((handle, metadata)) => {
                        single.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
                let q_name = ggml_mmvq_qkv3_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &q_name) {
                    Ok((handle, metadata)) => {
                        qkv3.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        let load_extra = |name: &str| -> Result<MmvqNativeEntry, RuntimeError> {
            match backend.get_kernel(code_object, name) {
                Ok((handle, metadata)) => Ok(MmvqNativeEntry { handle, metadata }),
                Err(e) => {
                    let _ = backend.unload_code_object(code_object);
                    Err(e.into())
                }
            }
        };
        let rms_norm_q8_1 = load_extra(GGML_RMS_NORM_Q8_1_KERNEL_NAME)?;
        let fattn_combine_q8_1 = load_extra(GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME)?;
        let mmvq_glu_q8_1 = load_extra(GGML_MMVQ_GLU_Q8_1_KERNEL_NAME)?;
        let rope_qk_set_rows_v = load_extra(GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME)?;
        Ok(Self {
            code_object,
            single,
            qkv3,
            rms_norm_q8_1,
            fattn_combine_q8_1,
            mmvq_glu_q8_1,
            rope_qk_set_rows_v,
        })
    }
}

/// Device-loaded native `MMQ_MODULE` lookup table shared across eager launches and CUDA Graphs.
#[derive(Debug)]
pub struct MmqNativeTable {
    pub code_object: CodeObjectId,
    pub kernels: HashMap<(MmqTileVariant, GgmlMmQuantType), MmvqNativeEntry>,
}

impl MmqNativeTable {
    /// Compiles (or hits embedded AOT) and loads all native INT8-MFMA/WMMA `MMQ` kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_mmq_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut kernels = HashMap::with_capacity(amda_compiler::MMQ_KERNEL_COUNT);
        for variant in MmqTileVariant::ALL {
            for qtype in GgmlMmQuantType::ALL {
                let kname = ggml_mmq_kernel_name(variant, qtype);
                match backend.get_kernel(code_object, &kname) {
                    Ok((handle, metadata)) => {
                        kernels.insert((variant, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        Ok(Self {
            code_object,
            kernels,
        })
    }
}

/// Device-loaded native `FLASH_ATTN_MODULE` entry for `llama.cpp` `flash_attn_tile`.
#[derive(Debug)]
pub struct FattnNativeTable {
    pub code_object: CodeObjectId,
    pub prefill: MmvqNativeEntry,
}

impl FattnNativeTable {
    /// Compiles (or hits embedded AOT) and loads `amda_ggml_fattn_mfma_f16` onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_flash_attn_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        match backend.get_kernel(code_object, GGML_FATTN_MFMA_F16) {
            Ok((handle, metadata)) => Ok(Self {
                code_object,
                prefill: MmvqNativeEntry { handle, metadata },
            }),
            Err(e) => {
                let _ = backend.unload_code_object(code_object);
                Err(e.into())
            }
        }
    }
}

/// Resolved executable kernel inside a [`LoadedModule`].
#[derive(Debug, Clone)]
pub struct KernelFunction {
    pub name: String,
    pub handle: KernelHandle,
    pub warp_packed_handle: Option<KernelHandle>,
    pub warp_packed_lds_bytes: u32,
    pub mmvq_symbol: Option<ParsedGgmlMmvqSymbol>,
    pub mmq_symbol: Option<ParsedGgmlMmqSymbol>,
    pub is_mmq_fixup: bool,
    pub fattn_tile_symbol: Option<ParsedGgmlFattnTileSymbol>,
    pub is_fattn_combine: bool,
    pub metadata: KernelMetadata,
    pub ir_kernel: Option<Arc<IrKernel>>,
    pub tier: CompileTier,
    pub regalloc: Option<RegAllocSummary>,
}

struct LazyPtxModule {
    ptx_src: Arc<str>,
    entries: Arc<Vec<(String, usize, usize)>>,
    fallback_ptx_mod: OnceLock<PtxModule>,
    module_digest: [u8; 32],
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    device: usize,
    isa: IsaTarget,
    policy: TierPolicy,
    prefer_native_hsaco: bool,
    compiled_kernels: Mutex<HashMap<String, KernelFunction>>,
    code_objects: Mutex<Vec<CodeObjectId>>,
}

/// Loaded module managing its HSACO code object and resolved kernel entry points.
pub struct LoadedModule {
    pub code_object: CodeObjectId,
    pub tier: CompileTier,
    pub kernels: HashMap<String, KernelFunction>,
    lazy: Option<LazyPtxModule>,
}

impl LoadedModule {
    /// Compiles/validates `data` (HSACO, fatbin, or PTX), loads it onto `device`, and indexes kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        Self::load_eager(backend, compiler, device, isa, data)
    }

    /// Loads `data` onto `device`, using on-demand per-kernel compilation when a PTX/fatbin module
    /// contains more than [`LAZY_PTX_KERNEL_THRESHOLD`] `.entry` kernels (unless `AMDA_EAGER_MODULE_COMPILE=1`).
    pub fn load_shared(
        backend: &Arc<dyn DeviceBackend>,
        compiler: &Arc<Compiler>,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let eager_forced = std::env::var("AMDA_EAGER_MODULE_COMPILE").as_deref() == Ok("1")
            || amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data);
        let prefer_native_hsaco = prefer_native_hsaco(&**backend, device);
        if !eager_forced {
            let extracted = inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco)?;
            let maybe_ptx = match &extracted {
                ExtractedInput::RawPtx(s) => Some(*s),
                ExtractedInput::FatbinPtx(s) => Some(s.as_str()),
                ExtractedInput::Hsaco(_) | ExtractedInput::FatbinHsaco(_) => None,
            };
            if let Some(ptx_src) = maybe_ptx {
                if !compiler.has_tier1_aot_or_cached(isa, ptx_src.as_bytes()) {
                    let entries = scan_ptx_entries_fast(ptx_src);
                    if entries.len() > LAZY_PTX_KERNEL_THRESHOLD {
                        let module_digest = sha256(ptx_src.as_bytes());
                        let policy = TierPolicy::from_env();
                        let tier = match policy {
                            TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
                            TierPolicy::ForceTier1 | TierPolicy::Auto => CompileTier::Tier1Optimizing,
                        };
                        return Ok(Self {
                            code_object: CodeObjectId(0),
                            tier,
                            kernels: HashMap::new(),
                            lazy: Some(LazyPtxModule {
                                ptx_src: Arc::from(ptx_src),
                                entries: Arc::new(entries),
                                fallback_ptx_mod: OnceLock::new(),
                                module_digest,
                                backend: Arc::clone(backend),
                                compiler: Arc::clone(compiler),
                                device,
                                isa,
                                policy,
                                prefer_native_hsaco,
                                compiled_kernels: Mutex::new(HashMap::new()),
                                code_objects: Mutex::new(Vec::new()),
                            }),
                        });
                    }
                }
            }
        }
        Self::load_eager(&**backend, compiler, device, isa, data)
    }

    fn load_eager(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let prefer_native_hsaco = prefer_native_hsaco(backend, device);
        let artifact =
            compiler.compile_module_artifact_with_mode(data, isa, prefer_native_hsaco)?;
        let image = parse_hsaco(&artifact.hsaco)?;
        let ir_mod = image
            .amda_ir_payload
            .as_deref()
            .and_then(|bytes| IrModule::from_bytes(bytes).ok());

        let code_object = backend.load_code_object(device, &artifact.hsaco)?;
        let mut raw_handles = HashMap::with_capacity(image.kernels.len());
        let mut wp_lds_map = HashMap::new();
        let mut non_wp_metas = Vec::with_capacity(image.kernels.len());
        for meta in image.kernels {
            if meta.name.ends_with(WARP_PACK64_SUFFIX) {
                if let Ok((handle, resolved_meta)) = backend.get_kernel(code_object, &meta.name) {
                    wp_lds_map.insert(
                        resolved_meta.name.clone(),
                        resolved_meta.group_segment_fixed_size,
                    );
                    raw_handles.insert(resolved_meta.name, handle);
                }
            } else {
                let (handle, resolved_meta) = backend.get_kernel(code_object, &meta.name)?;
                raw_handles.insert(resolved_meta.name.clone(), handle);
                non_wp_metas.push((handle, resolved_meta));
            }
        }

        let mut kernels = HashMap::with_capacity(non_wp_metas.len());
        for (handle, resolved_meta) in non_wp_metas {
            let wp_name = format!("{}{WARP_PACK64_SUFFIX}", resolved_meta.name);
            let warp_packed_handle = raw_handles.get(&wp_name).copied();
            let warp_packed_lds_bytes = wp_lds_map.get(&wp_name).copied().unwrap_or(0);
            let ir_kernel = ir_mod.as_ref().and_then(|m| {
                m.kernels
                    .iter()
                    .find(|k| k.name == resolved_meta.name)
                    .cloned()
                    .map(Arc::new)
            });
            let regalloc = artifact
                .regalloc
                .iter()
                .find(|r| r.kernel_name == resolved_meta.name)
                .cloned();
            let mmvq_symbol = fingerprint_ggml_mmvq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let mmq_symbol = fingerprint_ggml_mmq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
            let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
            kernels.insert(
                resolved_meta.name.clone(),
                KernelFunction {
                    name: resolved_meta.name.clone(),
                    handle,
                    warp_packed_handle,
                    warp_packed_lds_bytes,
                    mmvq_symbol,
                    mmq_symbol,
                    is_mmq_fixup,
                    fattn_tile_symbol,
                    is_fattn_combine,
                    metadata: resolved_meta,
                    ir_kernel,
                    tier: artifact.tier,
                    regalloc,
                },
            );
        }

        Ok(Self {
            code_object,
            tier: artifact.tier,
            kernels,
            lazy: None,
        })
    }

    /// Returns `true` when `name` is already materialized in memory (no lazy HSACO load required).
    pub fn is_function_compiled(&self, name: &str) -> bool {
        if self.kernels.contains_key(name) {
            return true;
        }
        self.lazy.as_ref().is_some_and(|l| {
            l.compiled_kernels
                .lock()
                .expect("lazy compiled_kernels lock")
                .contains_key(name)
        })
    }

    /// Looks up a kernel entry point by name (compiling it on demand for large template modules).
    pub fn get_function(&self, name: &str) -> Result<KernelFunction, RuntimeError> {
        if let Some(kf) = self.kernels.get(name) {
            return Ok(kf.clone());
        }
        let Some(lazy) = &self.lazy else {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        };
        if let Some(existing) = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .get(name)
            .cloned()
        {
            return Ok(existing);
        }
        if !lazy.entries.iter().any(|(k, _, _)| k == name) {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        }

        let artifact = lazy.compiler.compile_ptx_single_kernel_lazy_with_mode(
            &lazy.ptx_src,
            &lazy.entries,
            &lazy.fallback_ptx_mod,
            &lazy.module_digest,
            name,
            lazy.isa,
            lazy.policy,
            lazy.prefer_native_hsaco,
        )?;
        let code_object = lazy.backend.load_code_object(lazy.device, &artifact.hsaco)?;
        let (handle, resolved_meta) = match lazy.backend.get_kernel(code_object, name) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = lazy.backend.unload_code_object(code_object);
                return Err(e.into());
            }
        };
        let ir_kernel = artifact
            .ir
            .kernels
            .iter()
            .find(|k| k.name == resolved_meta.name)
            .cloned()
            .map(Arc::new);
        let regalloc = artifact
            .regalloc
            .iter()
            .find(|r| r.kernel_name == resolved_meta.name)
            .cloned();
        let wp_name = format!("{name}{WARP_PACK64_SUFFIX}");
        let (warp_packed_handle, warp_packed_lds_bytes) = match lazy
            .backend
            .get_kernel(code_object, &wp_name)
        {
            Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
            Err(_) => (None, 0),
        };
        let mmvq_symbol = fingerprint_ggml_mmvq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let mmq_symbol = fingerprint_ggml_mmq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
        let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
        let kf = KernelFunction {
            name: resolved_meta.name.clone(),
            handle,
            warp_packed_handle,
            warp_packed_lds_bytes,
            mmvq_symbol,
            mmq_symbol,
            is_mmq_fixup,
            fattn_tile_symbol,
            is_fattn_combine,
            metadata: resolved_meta,
            ir_kernel,
            tier: artifact.tier,
            regalloc,
        };

        let mut ck_guard = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock");
        if let Some(raced) = ck_guard.get(name).cloned() {
            drop(ck_guard);
            let _ = lazy.backend.unload_code_object(code_object);
            return Ok(raced);
        }
        ck_guard.insert(name.to_owned(), kf.clone());
        drop(ck_guard);
        lazy.code_objects
            .lock()
            .expect("lazy code_objects lock")
            .push(code_object);
        Ok(kf)
    }

    pub(crate) fn lazy_kernel_count(&self) -> Option<usize> {
        self.lazy.as_ref().map(|l| l.entries.len())
    }

    pub(crate) fn drain_lazy_resources(&self) -> (Vec<KernelHandle>, Vec<CodeObjectId>) {
        let Some(lazy) = &self.lazy else {
            return (Vec::new(), Vec::new());
        };
        let handles = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .drain()
            .map(|(_, kf)| kf.handle)
            .collect();
        let objs = lazy
            .code_objects
            .lock()
            .expect("lazy code_objects lock")
            .drain(..)
            .collect();
        (handles, objs)
    }
}

/// Packs ordered argument byte slices into an AMDGPU `kernarg` segment buffer
/// matching `meta.args` offsets and `meta.kernarg_segment_size`.
pub fn pack_kernargs(meta: &KernelMetadata, arg_slices: &[&[u8]]) -> Result<Vec<u8>, RuntimeError> {
    if arg_slices.len() < meta.args.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "kernel '{}' expects {} arguments, got {}",
            meta.name,
            meta.args.len(),
            arg_slices.len()
        )));
    }

    let mut buf = vec![0u8; meta.kernarg_segment_size as usize];
    for (arg_meta, bytes) in meta.args.iter().zip(arg_slices.iter()) {
        let start = arg_meta.offset as usize;
        let size = arg_meta.size as usize;
        let end = start + size;
        if end > buf.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "kernel '{}' argument '{}' exceeds kernarg segment size",
                meta.name, arg_meta.name
            )));
        }
        let copy_len = bytes.len().min(size);
        buf[start..start + copy_len].copy_from_slice(&bytes[..copy_len]);
    }
    Ok(buf)
}
