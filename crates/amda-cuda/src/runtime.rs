//! CUDA Runtime API (`cuda*`) C ABI exports layered over AMDA contexts.
//!
//! Includes NVIDIA `nvcc` host-runtime registration entrypoints (`__cudaRegisterFatBinary`,
//! `__cudaRegisterFunction`, `__cudaPushCallConfiguration`, `cudaLaunchKernel`, etc.).

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use crate::driver::{
    cuDeviceGetAttribute, cuDeviceGetCount, cuDriverGetVersion, cuEventCreate, cuEventDestroy_v2,
    cuEventElapsedTime, cuEventQuery, cuEventRecord, cuEventSynchronize, cuGraphCreate,
    cuGraphDestroy, cuGraphExecDestroy, cuGraphExecUpdate_v2, cuGraphInstantiateWithFlags,
    cuGraphLaunch, cuInit, cuLaunchKernel, cuMemAllocAsync, cuMemAllocManaged,
    cuMemAlloc_v2, cuMemFreeAsync, cuMemFree_v2, cuMemGetInfo_v2, cuMemcpyDtoDAsync_v2,
    cuMemcpyDtoD_v2, cuMemcpyDtoHAsync_v2, cuMemcpyDtoH_v2, cuMemcpyHtoDAsync_v2, cuMemcpyHtoD_v2,
    cuMemcpyHtoHAsync_internal, cuMemsetD8Async, cuModuleGetFunction, cuModuleUnload,
    cuStreamBeginCapture_v2, cuStreamCreate, cuStreamCreateWithPriority, cuStreamDestroy_v2,
    cuStreamEndCapture, cuStreamIsCapturing, cuStreamQuery, cuStreamSynchronize, cuStreamWaitEvent,
    cuda_warp_size, ensure_initialized_and_context, format_pci_bus_id, get_device_cache_config_for,
    get_device_info, get_device_limit_for, get_or_init_runtime, graph_get_nodes_internal,
    graph_node_get_type_internal, invalidate_device_captures, is_device_ptr, isa_hw_metrics,
    load_module_from_slice, map_runtime_err, parse_pci_bus_id_ordinal, read_module_image_bytes,
    reset_device_contexts, set_device_cache_config_for, set_device_limit_for, validate_stream,
};
use crate::types::{
    cudaOccupancyDisableCachingOverride, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec,
    CUgraphExecUpdateResult, CUgraphExecUpdateResultInfo, CUgraphNode, CUmodule, CUresult,
    CUstream, CUstreamCaptureMode, CUstreamCaptureStatus, CudaDeviceProp, CudaErrorT, CudaEventT,
    CudaFuncAttribute, CudaFuncAttributes, CudaFuncCache, CudaGraphExecT,
    CudaGraphExecUpdateResult, CudaGraphExecUpdateResultInfo, CudaGraphNodeT, CudaGraphNodeType,
    CudaGraphT, CudaLaunchConfigT, CudaLimit, CudaMemcpyKind, CudaMemoryType,
    CudaPointerAttributes, CudaStreamCaptureMode, CudaStreamCaptureStatus, CudaStreamT, Dim3,
    FatBinCWrapper,
};
use amda_compiler::fatbin::FATBIN_WRAPPER_MAGIC;
use amda_runtime::{trace_log, Context};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const PINNED_HOST_ALIGN: usize = 4096;
const CUDA_RUNTIME_VERSION: c_int = 13050;

pub(crate) struct PinnedHostEntry {
    pub req_size: usize,
    pub alloc_size: usize,
    pub mappings: Vec<(Weak<Context>, u64)>,
}

pub(crate) struct RegisteredHostEntry {
    pub size: usize,
    pub mappings: Vec<(Weak<Context>, u64)>,
}

pub(crate) struct ManagedAllocEntry {
    pub req_size: usize,
    pub host_alloc_size: usize,
    pub device_index: usize,
    pub ctx_weak: Weak<Context>,
}

static PINNED_HOST_ALLOCS: OnceLock<Mutex<HashMap<usize, PinnedHostEntry>>> = OnceLock::new();
static REGISTERED_HOST_RANGES: OnceLock<Mutex<HashMap<usize, RegisteredHostEntry>>> =
    OnceLock::new();
static MANAGED_DEVICE_RANGES: OnceLock<Mutex<HashMap<u64, ManagedAllocEntry>>> = OnceLock::new();
static DEVICE_FLAGS: OnceLock<Mutex<HashMap<usize, c_uint>>> = OnceLock::new();

fn pinned_host_allocs() -> &'static Mutex<HashMap<usize, PinnedHostEntry>> {
    PINNED_HOST_ALLOCS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn registered_host_ranges() -> &'static Mutex<HashMap<usize, RegisteredHostEntry>> {
    REGISTERED_HOST_RANGES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn managed_device_ranges() -> &'static Mutex<HashMap<u64, ManagedAllocEntry>> {
    MANAGED_DEVICE_RANGES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn device_flags_map() -> &'static Mutex<HashMap<usize, c_uint>> {
    DEVICE_FLAGS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn is_pinned_host_ptr(addr: usize) -> bool {
    if addr == 0 {
        return false;
    }
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                if addr >= base && addr < base.saturating_add(entry.req_size) {
                    return true;
                }
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                if addr >= base && addr < base.saturating_add(entry.size) {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolves an aliased `USERPTR` device pointer (`gpu_va != host_addr`) back to `(host_ptr, gpu_ptr)`.
fn resolve_pinned_host_attributes(
    ctx: Option<&Arc<Context>>,
    addr: usize,
) -> Option<(*mut c_void, *mut c_void)> {
    if addr == 0 {
        return None;
    }
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        if let Ok(mut map) = lock.lock() {
            for (&base, entry) in map.iter_mut() {
                if addr >= base && addr < base.saturating_add(entry.req_size) {
                    let off = addr - base;
                    let gpu_base = find_or_map_userptr(ctx, base, entry.alloc_size, &mut entry.mappings)
                        .unwrap_or(base as u64);
                    return Some((addr as *mut c_void, (gpu_base + off as u64) as *mut c_void));
                }
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0 {
                        let u = addr as u64;
                        if u >= *gpu_base && u < gpu_base.saturating_add(entry.req_size as u64) {
                            let off = (u - *gpu_base) as usize;
                            return Some(((base + off) as *mut c_void, addr as *mut c_void));
                        }
                    }
                }
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        if let Ok(mut map) = lock.lock() {
            for (&base, entry) in map.iter_mut() {
                if addr >= base && addr < base.saturating_add(entry.size) {
                    let off = addr - base;
                    let gpu_base = find_or_map_userptr(ctx, base, entry.size, &mut entry.mappings)
                        .unwrap_or(base as u64);
                    return Some((addr as *mut c_void, (gpu_base + off as u64) as *mut c_void));
                }
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0 {
                        let u = addr as u64;
                        if u >= *gpu_base && u < gpu_base.saturating_add(entry.size as u64) {
                            let off = (u - *gpu_base) as usize;
                            return Some(((base + off) as *mut c_void, addr as *mut c_void));
                        }
                    }
                }
            }
        }
    }
    None
}

fn find_or_map_userptr(
    ctx: Option<&Arc<Context>>,
    host_base: usize,
    map_size: usize,
    mappings: &mut Vec<(Weak<Context>, u64)>,
) -> Option<u64> {
    mappings.retain(|(w, _)| w.strong_count() > 0);
    if let Some(c) = ctx {
        for (w, gpu_va) in mappings.iter() {
            if let Some(up) = w.upgrade() {
                if Arc::ptr_eq(&up, c) {
                    return Some(*gpu_va);
                }
            }
        }
        if let Ok(gpu_va) = c.register_userptr(host_base as *mut u8, map_size) {
            mappings.push((Arc::downgrade(c), gpu_va));
            return Some(gpu_va);
        }
    } else if let Some((_, gpu_va)) = mappings.first() {
        return Some(*gpu_va);
    }
    None
}

pub(crate) fn lookup_managed_device_ptr(ptr: u64) -> Option<usize> {
    if ptr == 0 {
        return None;
    }
    let lock = MANAGED_DEVICE_RANGES.get()?;
    let map = lock.lock().ok()?;
    for (&base, entry) in &*map {
        if ptr >= base && ptr < base.saturating_add(entry.req_size as u64) {
            return Some(entry.device_index);
        }
    }
    None
}

fn is_managed_device_ptr(ptr: u64) -> bool {
    lookup_managed_device_ptr(ptr).is_some()
}

pub(crate) fn is_userptr_device_only_alias(ptr: u64) -> bool {
    if ptr == 0 {
        return false;
    }
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0
                        && *gpu_base != base as u64
                        && ptr >= *gpu_base
                        && ptr < gpu_base.saturating_add(entry.req_size as u64)
                    {
                        return true;
                    }
                }
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0
                        && *gpu_base != base as u64
                        && ptr >= *gpu_base
                        && ptr < gpu_base.saturating_add(entry.size as u64)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(crate) fn host_alloc_zero_copy(
    ctx: Option<&Arc<Context>>,
    size: usize,
    flags: c_uint,
) -> Result<*mut c_void, CUresult> {
    if (flags & !0x07) != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let req_bytes = size.max(1);
    let alloc_size = req_bytes
        .checked_add(PINNED_HOST_ALIGN - 1)
        .map(|n| n & !(PINNED_HOST_ALIGN - 1))
        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let layout = Layout::from_size_align(alloc_size, PINNED_HOST_ALIGN)
        .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
    }
    let mut mappings = Vec::new();
    if let Some(c) = ctx {
        if let Ok(gpu_va) = c.register_userptr(ptr, alloc_size) {
            mappings.push((Arc::downgrade(c), gpu_va));
        }
    }
    pinned_host_allocs()
        .lock()
        .expect("pinned host alloc lock")
        .insert(
            ptr as usize,
            PinnedHostEntry {
                req_size: req_bytes,
                alloc_size,
                mappings,
            },
        );
    Ok(ptr as *mut c_void)
}

pub(crate) fn host_free_zero_copy(ptr: *mut c_void) -> Result<(), CUresult> {
    crate::driver::flush_all_deferred_streams()?;
    let addr = ptr as usize;
    let entry = pinned_host_allocs()
        .lock()
        .expect("pinned host alloc lock")
        .remove(&addr)
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    for (w, gpu_va) in entry.mappings {
        if let Some(c) = w.upgrade() {
            let _ = c.unregister_userptr(gpu_va);
        }
    }
    let layout = Layout::from_size_align(entry.alloc_size, PINNED_HOST_ALIGN)
        .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
    unsafe {
        dealloc(ptr as *mut u8, layout);
    }
    Ok(())
}

pub(crate) fn host_register_zero_copy(
    ctx: &Arc<Context>,
    ptr: *mut c_void,
    size: usize,
    flags: c_uint,
) -> Result<(), CUresult> {
    if ptr.is_null() || size == 0 || (flags & !0x0F) != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let addr = ptr as usize;
    if addr.checked_add(size).is_none() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let gpu_va = ctx
        .register_userptr(ptr as *mut u8, size)
        .map_err(map_runtime_err)?;
    let prev = registered_host_ranges()
        .lock()
        .expect("registered host ranges lock")
        .insert(
            addr,
            RegisteredHostEntry {
                size,
                mappings: vec![(Arc::downgrade(ctx), gpu_va)],
            },
        );
    if let Some(old) = prev {
        for (w, old_va) in old.mappings {
            if let Some(c) = w.upgrade() {
                let _ = c.unregister_userptr(old_va);
            }
        }
    }
    Ok(())
}

pub(crate) fn host_unregister_zero_copy(ptr: *mut c_void) -> Result<(), CUresult> {
    if ptr.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    crate::driver::flush_all_deferred_streams()?;
    let entry = registered_host_ranges()
        .lock()
        .expect("registered host ranges lock")
        .remove(&(ptr as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    for (w, gpu_va) in entry.mappings {
        if let Some(c) = w.upgrade() {
            let _ = c.unregister_userptr(gpu_va);
        }
    }
    Ok(())
}

pub(crate) fn host_get_device_pointer_zero_copy(
    ctx: &Arc<Context>,
    p_host: *mut c_void,
    flags: c_uint,
) -> Result<CUdeviceptr, CUresult> {
    if p_host.is_null() || flags != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let addr = p_host as usize;
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        let mut map = lock.lock().expect("pinned host alloc lock");
        for (&base, entry) in map.iter_mut() {
            if addr >= base && addr < base.saturating_add(entry.req_size) {
                let off = addr - base;
                let gpu_base =
                    find_or_map_userptr(Some(ctx), base, entry.alloc_size, &mut entry.mappings)
                        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
                return Ok(gpu_base + off as u64);
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        let mut map = lock.lock().expect("registered host ranges lock");
        for (&base, entry) in map.iter_mut() {
            if addr >= base && addr < base.saturating_add(entry.size) {
                let off = addr - base;
                let gpu_base =
                    find_or_map_userptr(Some(ctx), base, entry.size, &mut entry.mappings)
                        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
                return Ok(gpu_base + off as u64);
            }
        }
    }
    if is_managed_device_ptr(addr as u64) {
        return Ok(addr as CUdeviceptr);
    }
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

pub(crate) fn alloc_managed_zero_copy(
    ctx: &Arc<Context>,
    size: usize,
    flags: c_uint,
) -> Result<CUdeviceptr, CUresult> {
    if size == 0 || (flags != 0 && flags != 1 && flags != 2) {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if ctx.device_info().backend_name == "kfd" {
        let dptr = ctx.alloc(size).map_err(map_runtime_err)?;
        if let Some(hptr) = ctx.vram_host_ptr(dptr, size) {
            if hptr as u64 == dptr {
                unsafe {
                    core::ptr::write_bytes(hptr, 0, size);
                }
                managed_device_ranges()
                    .lock()
                    .expect("managed device alloc lock")
                    .insert(
                        dptr,
                        ManagedAllocEntry {
                            req_size: size,
                            host_alloc_size: 0,
                            device_index: ctx.device_index(),
                            ctx_weak: Arc::downgrade(ctx),
                        },
                    );
                return Ok(dptr);
            }
        }
        let _ = ctx.free(dptr);
    }

    let alloc_size = size
        .checked_add(PINNED_HOST_ALIGN - 1)
        .map(|n| n & !(PINNED_HOST_ALIGN - 1))
        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let layout = Layout::from_size_align(alloc_size, PINNED_HOST_ALIGN)
        .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
    }
    let gpu_va = match ctx.register_userptr(ptr, alloc_size) {
        Ok(va) => va,
        Err(e) => {
            unsafe {
                dealloc(ptr, layout);
            }
            return Err(map_runtime_err(e));
        }
    };
    managed_device_ranges()
        .lock()
        .expect("managed device alloc lock")
        .insert(
            gpu_va,
            ManagedAllocEntry {
                req_size: size,
                host_alloc_size: alloc_size,
                device_index: ctx.device_index(),
                ctx_weak: Arc::downgrade(ctx),
            },
        );
    Ok(gpu_va)
}

pub(crate) fn try_free_managed_zero_copy(
    ctx: &Context,
    dptr: CUdeviceptr,
) -> Option<Result<(), CUresult>> {
    let entry = managed_device_ranges()
        .lock()
        .expect("managed device alloc lock")
        .remove(&dptr)?;
    if entry.host_alloc_size > 0 {
        let host_ptr = if let Some(owner) = entry.ctx_weak.upgrade() {
            let h = owner.vram_host_ptr(dptr, 1).unwrap_or(dptr as *mut u8);
            let _ = owner.unregister_userptr(dptr);
            h
        } else {
            let h = ctx.vram_host_ptr(dptr, 1).unwrap_or(dptr as *mut u8);
            let _ = ctx.unregister_userptr(dptr);
            h
        };
        if let Ok(layout) = Layout::from_size_align(entry.host_alloc_size, PINNED_HOST_ALIGN) {
            unsafe {
                dealloc(host_ptr, layout);
            }
        }
        Some(Ok(()))
    } else {
        Some(ctx.free(dptr).map_err(map_runtime_err))
    }
}

#[derive(Default)]
struct FatbinRegistry {
    next_handle: usize,
    fatbins: HashMap<usize, Vec<u8>>,
    functions: HashMap<usize, (usize, String)>,
    vars: HashMap<usize, (usize, String, usize)>,
    var_device_ptrs: HashMap<(usize, usize), (u64, Weak<Context>)>,
    loaded_modules: HashMap<(usize, usize), usize>,
    cached_funcs: HashMap<(usize, usize, String), usize>,
}

impl FatbinRegistry {
    fn new() -> Self {
        Self {
            next_handle: 0x5001,
            ..Self::default()
        }
    }

    fn alloc_handle(&mut self) -> usize {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x5001);
        id
    }
}

static FATBIN_REGISTRY: OnceLock<Mutex<FatbinRegistry>> = OnceLock::new();

fn fatbin_registry() -> &'static Mutex<FatbinRegistry> {
    FATBIN_REGISTRY.get_or_init(|| Mutex::new(FatbinRegistry::new()))
}

#[derive(Clone, Copy)]
struct CallConfig {
    grid_dim: Dim3,
    block_dim: Dim3,
    shared_mem: usize,
    stream: CudaStreamT,
}

thread_local! {
    static CURRENT_DEVICE: Cell<c_int> = const { Cell::new(0) };
    static LAST_ERROR: Cell<CudaErrorT> = const { Cell::new(CudaErrorT::CudaSuccess) };
    static CALL_CONFIG_STACK: RefCell<Vec<CallConfig>> = const { RefCell::new(Vec::new()) };
}

fn map_cu_result(res: CUresult) -> CudaErrorT {
    match res {
        CUresult::CUDA_SUCCESS => CudaErrorT::CudaSuccess,
        CUresult::CUDA_ERROR_INVALID_VALUE => CudaErrorT::CudaErrorInvalidValue,
        CUresult::CUDA_ERROR_OUT_OF_MEMORY => CudaErrorT::CudaErrorMemoryAllocation,
        CUresult::CUDA_ERROR_NOT_INITIALIZED => CudaErrorT::CudaErrorInitializationError,
        CUresult::CUDA_ERROR_INVALID_HANDLE => CudaErrorT::CudaErrorInvalidResourceHandle,
        CUresult::CUDA_ERROR_NOT_READY => CudaErrorT::CudaErrorNotReady,
        CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
            CudaErrorT::CudaErrorPeerAccessAlreadyEnabled
        }
        CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => CudaErrorT::CudaErrorPeerAccessNotEnabled,
        CUresult::CUDA_ERROR_LAUNCH_FAILED => CudaErrorT::CudaErrorLaunchFailure,
        CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
            CudaErrorT::CudaErrorStreamCaptureUnsupported
        }
        CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
            CudaErrorT::CudaErrorStreamCaptureInvalidated
        }
        _ => CudaErrorT::CudaErrorUnknown,
    }
}

fn rt_try<F>(f: F) -> CudaErrorT
where
    F: FnOnce() -> CudaErrorT,
{
    let res = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(err) => err,
        Err(_) => CudaErrorT::CudaErrorUnknown,
    };
    if res != CudaErrorT::CudaSuccess {
        LAST_ERROR.set(res);
    }
    res
}

fn ensure_runtime_ctx_arc() -> Result<Arc<Context>, CudaErrorT> {
    let dev = CURRENT_DEVICE.get();
    if dev < 0 {
        return Err(CudaErrorT::CudaErrorInvalidDevice);
    }
    ensure_initialized_and_context(dev as usize).map_err(map_cu_result)
}

fn ensure_runtime_ctx() -> Result<(), CudaErrorT> {
    ensure_runtime_ctx_arc().map(|_| ())
}

fn infer_memcpy_kind(dst: *const c_void, src: *const c_void, kind: CudaMemcpyKind) -> CudaMemcpyKind {
    match kind {
        CudaMemcpyKind::Default => {
            let dst_dev =
                is_device_ptr(dst as u64).is_some() || is_userptr_device_only_alias(dst as u64);
            let src_dev =
                is_device_ptr(src as u64).is_some() || is_userptr_device_only_alias(src as u64);
            match (dst_dev, src_dev) {
                (true, true) => CudaMemcpyKind::DeviceToDevice,
                (true, false) => CudaMemcpyKind::HostToDevice,
                (false, true) => CudaMemcpyKind::DeviceToHost,
                (false, false) => CudaMemcpyKind::HostToHost,
            }
        }
        other => other,
    }
}

fn memcpy_impl_with_stream(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() || src.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let resolved = infer_memcpy_kind(dst as *const c_void, src, kind);
    match resolved {
        CudaMemcpyKind::HostToHost => match stream {
            Some(s) => map_cu_result(cuMemcpyHtoHAsync_internal(dst, src, count, s as CUstream)),
            None => {
                if count > isize::MAX as usize {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
                if let Ok(ctx) = ensure_runtime_ctx_arc() {
                    if let Err(e) = ctx.flush_dirty_queues() {
                        return map_cu_result(map_runtime_err(e));
                    }
                }
                let dst_addr = dst as usize;
                let src_addr = src as usize;
                if dst_addr.abs_diff(src_addr) >= count {
                    let src_slice =
                        unsafe { std::slice::from_raw_parts(src as *const u8, count) };
                    let dst_slice =
                        unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, count) };
                    dst_slice.copy_from_slice(src_slice);
                } else if dst_addr != src_addr {
                    unsafe {
                        core::ptr::copy(src as *const u8, dst as *mut u8, count);
                    }
                }
                CudaErrorT::CudaSuccess
            }
        },
        CudaMemcpyKind::HostToDevice => match stream {
            Some(s) => map_cu_result(cuMemcpyHtoDAsync_v2(
                dst as CUdeviceptr,
                src,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyHtoD_v2(dst as CUdeviceptr, src, count)),
        },
        CudaMemcpyKind::DeviceToHost => match stream {
            Some(s) => map_cu_result(cuMemcpyDtoHAsync_v2(
                dst,
                src as CUdeviceptr,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyDtoH_v2(dst, src as CUdeviceptr, count)),
        },
        CudaMemcpyKind::DeviceToDevice => match stream {
            Some(s) => map_cu_result(cuMemcpyDtoDAsync_v2(
                dst as CUdeviceptr,
                src as CUdeviceptr,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyDtoD_v2(
                dst as CUdeviceptr,
                src as CUdeviceptr,
                count,
            )),
        },
        CudaMemcpyKind::Default => unreachable!(),
    }
}

fn memcpy_impl(dst: *mut c_void, src: *const c_void, count: usize, kind: CudaMemcpyKind) -> CudaErrorT {
    memcpy_impl_with_stream(dst, src, count, kind, None)
}

fn memset_impl(ctx: &Context, dev_ptr: *mut c_void, value: c_int, count: usize) -> CudaErrorT {
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dev_ptr.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    match ctx.memset_d8(dev_ptr as u64, (value & 0xFF) as u8, count) {
        Ok(()) => CudaErrorT::CudaSuccess,
        Err(e) => map_cu_result(map_runtime_err(e)),
    }
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceCount(count: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        let rc = cuInit(0);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        map_cu_result(cuDeviceGetCount(count))
    })
}

#[no_mangle]
pub extern "C" fn cudaSetDevice(device: c_int) -> CudaErrorT {
    rt_try(|| {
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        let mut count: c_int = 0;
        let rc = cuInit(0);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        let rc = cuDeviceGetCount(&mut count);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        if device >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        CURRENT_DEVICE.set(device);
        match ensure_initialized_and_context(device as usize) {
            Ok(_) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDevice(device: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if device.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        unsafe {
            *device = CURRENT_DEVICE.get();
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties(prop: *mut CudaDeviceProp, device: c_int) -> CudaErrorT {
    rt_try(|| {
        if prop.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let info = match get_device_info(device as usize) {
            Ok(i) => i,
            Err(_) => return CudaErrorT::CudaErrorInvalidDevice,
        };
        let (core_khz, mem_khz, bus_bits, l2_bytes) = isa_hw_metrics(info.isa);
        let lds = info.features.lds_bytes_per_cu as usize;
        let mut out = CudaDeviceProp::default();
        let name_bytes = info.name.as_bytes();
        let copy_len = name_bytes.len().min(out.name.len() - 1);
        for (i, &b) in name_bytes[..copy_len].iter().enumerate() {
            out.name[i] = b as c_char;
        }
        let isa_bytes = info.isa.to_string();
        for (i, &b) in isa_bytes.as_bytes().iter().take(12).enumerate() {
            out.uuid[i] = b;
        }
        out.uuid[15] = device as u8;
        out.totalGlobalMem = info.vram_bytes as usize;
        out.sharedMemPerBlock = lds;
        out.regsPerBlock = 65_536;
        out.warpSize = cuda_warp_size(&info);
        out.memPitch = 2_147_483_647;
        out.maxThreadsPerBlock = 1024;
        out.maxThreadsDim = [1024, 1024, 64];
        out.maxGridSize = [2_147_483_647, 65_535, 65_535];
        out.clockRate = core_khz;
        out.totalConstMem = 64 * 1024;
        out.major = 8;
        out.minor = 0;
        out.textureAlignment = 512;
        out.texturePitchAlignment = 32;
        out.deviceOverlap = 1;
        out.multiProcessorCount = info.features.compute_units as c_int;
        out.integrated = c_int::from(info.features.unified_memory);
        out.canMapHostMemory = 1;
        out.computeMode = 0;
        out.surfaceAlignment = 512;
        out.concurrentKernels = 1;
        out.pciDeviceID = device;
        out.asyncEngineCount = 2;
        out.unifiedAddressing = 1;
        out.memoryClockRate = mem_khz;
        out.memoryBusWidth = bus_bits;
        out.l2CacheSize = l2_bytes;
        out.maxThreadsPerMultiProcessor = 2048;
        out.streamPrioritiesSupported = 1;
        out.globalL1CacheSupported = 1;
        out.localL1CacheSupported = 1;
        out.sharedMemPerMultiprocessor = lds;
        out.regsPerMultiprocessor = 65_536;
        out.managedMemory = 1;
        out.hostNativeAtomicSupported = 1;
        out.singleToDoublePrecisionPerfRatio = 2;
        out.pageableMemoryAccess = c_int::from(info.features.unified_memory);
        out.concurrentManagedAccess = 1;
        out.computePreemptionSupported = 1;
        out.canUseHostPointerForRegisteredMem = 1;
        out.cooperativeLaunch = 0;
        out.sharedMemPerBlockOptin = lds;
        out.pageableMemoryAccessUsesHostPageTables = c_int::from(info.features.unified_memory);
        out.directManagedMemAccessFromHost = c_int::from(info.features.unified_memory);
        out.maxBlocksPerMultiProcessor = 32;
        out.hostRegisterSupported = 1;
        out.hostRegisterReadOnlySupported = 1;
        out.memoryPoolsSupported = 1;
        out.ipcEventSupported = 1;
        unsafe {
            *prop = out;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties_v2(
    prop: *mut CudaDeviceProp,
    device: c_int,
) -> CudaErrorT {
    cudaGetDeviceProperties(prop, device)
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetAttribute(
    value: *mut c_int,
    attr: c_int,
    device: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuDeviceGetAttribute(value, attr, device))
    })
}

#[no_mangle]
pub extern "C" fn cudaDriverGetVersion(driverVersion: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if driverVersion.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        map_cu_result(cuDriverGetVersion(driverVersion))
    })
}

#[no_mangle]
pub extern "C" fn cudaRuntimeGetVersion(runtimeVersion: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if runtimeVersion.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *runtimeVersion = CUDA_RUNTIME_VERSION;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceReset() -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = crate::driver::flush_current_context() {
            return map_cu_result(e);
        }
        if ctx.synchronize().is_err() {
            return CudaErrorT::CudaErrorLaunchFailure;
        }
        let dev = ctx.device_index();
        {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            reg.var_device_ptrs.retain(|&(_, d), _| d != dev);
            reg.loaded_modules.retain(|&(_, d), _| d != dev);
            reg.cached_funcs.retain(|&(_, d, _), _| d != dev);
        }
        match reset_device_contexts(dev) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMalloc(devPtr: *mut *mut c_void, size: usize) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAlloc_v2(&mut dptr, size);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFree(devPtr: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemFree_v2(devPtr as CUdeviceptr))
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocManaged(
    devPtr: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAllocManaged(&mut dptr, size, flags);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocAsync(
    devPtr: *mut *mut c_void,
    size: usize,
    hStream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAllocAsync(&mut dptr, size, hStream as CUstream);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFreeAsync(devPtr: *mut c_void, hStream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemFreeAsync(devPtr as CUdeviceptr, hStream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaHostAlloc(
    pHost: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if pHost.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx_opt = ensure_runtime_ctx_arc().ok();
        match host_alloc_zero_copy(ctx_opt.as_ref(), size, flags) {
            Ok(ptr) => {
                unsafe {
                    *pHost = ptr;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> CudaErrorT {
    cudaHostAlloc(ptr, size, 0)
}

#[no_mangle]
pub extern "C" fn cudaFreeHost(ptr: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if ptr.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        map_cu_result(match host_free_zero_copy(ptr) {
            Ok(()) => CUresult::CUDA_SUCCESS,
            Err(e) => e,
        })
    })
}

#[no_mangle]
pub extern "C" fn cudaHostRegister(
    ptr: *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match host_register_zero_copy(&ctx, ptr, size, flags) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaHostUnregister(ptr: *mut c_void) -> CudaErrorT {
    rt_try(|| match host_unregister_zero_copy(ptr) {
        Ok(()) => CudaErrorT::CudaSuccess,
        Err(e) => map_cu_result(e),
    })
}

#[no_mangle]
pub extern "C" fn cudaHostGetDevicePointer(
    pDevice: *mut *mut c_void,
    pHost: *mut c_void,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if pDevice.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match host_get_device_pointer_zero_copy(&ctx, pHost, flags) {
            Ok(dptr) => {
                unsafe {
                    *pDevice = dptr as *mut c_void;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaPointerGetAttributes(
    attributes: *mut CudaPointerAttributes,
    ptr: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if attributes.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if ptr.is_null() {
            unsafe {
                *attributes = CudaPointerAttributes {
                    type_: CudaMemoryType::cudaMemoryTypeUnregistered,
                    device: -2,
                    devicePointer: core::ptr::null_mut(),
                    hostPointer: core::ptr::null_mut(),
                };
            }
            return CudaErrorT::CudaSuccess;
        }

        let out = if let Some(dev) = lookup_managed_device_ptr(ptr as u64) {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeManaged,
                device: dev as c_int,
                devicePointer: ptr as *mut c_void,
                hostPointer: ptr as *mut c_void,
            }
        } else if let Some((_, dev)) = is_device_ptr(ptr as u64) {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeDevice,
                device: dev as c_int,
                devicePointer: ptr as *mut c_void,
                hostPointer: core::ptr::null_mut(),
            }
        } else if let Some((h_ptr, d_ptr)) =
            resolve_pinned_host_attributes(Some(&ctx), ptr as usize)
        {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeHost,
                device: CURRENT_DEVICE.get().max(0),
                devicePointer: d_ptr,
                hostPointer: h_ptr,
            }
        } else {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeUnregistered,
                device: -2,
                devicePointer: core::ptr::null_mut(),
                hostPointer: core::ptr::null_mut(),
            }
        };

        unsafe {
            *attributes = out;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMemset(devPtr: *mut c_void, value: c_int, count: usize) -> CudaErrorT {
    rt_try(|| {
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = crate::driver::flush_deferred_stream(core::ptr::null_mut()) {
            return map_cu_result(e);
        }
        memset_impl(&ctx, devPtr, value, count)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemsetAsync(
    devPtr: *mut c_void,
    value: c_int,
    count: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemsetD8Async(
            devPtr as CUdeviceptr,
            (value & 0xFF) as u8,
            count,
            stream as CUstream,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpy(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| {
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        memcpy_impl(dst, src, count, kind)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpyAsync(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if count == 0 {
            return map_cu_result(cuMemcpyDtoDAsync_v2(0, 0, 0, stream as CUstream));
        }
        if dst.is_null() || src.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_impl_with_stream(dst, src, count, kind, Some(stream))
    })
}

#[allow(clippy::too_many_arguments)]
fn memcpy2d_impl(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    if width == 0 || height == 0 {
        if let Some(s) = stream {
            return map_cu_result(cuMemcpyDtoDAsync_v2(0, 0, 0, s as CUstream));
        }
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() || src.is_null() || dpitch < width || spitch < width {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let resolved = infer_memcpy_kind(dst as *const c_void, src, kind);
    if dpitch == width && spitch == width {
        let Some(total) = width.checked_mul(height) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        return memcpy_impl_with_stream(dst, src, total, resolved, stream);
    }
    let dst_base = dst as usize;
    let src_base = src as usize;
    for row in 0..height {
        let Some(dst_off) = row.checked_mul(dpitch).and_then(|o| dst_base.checked_add(o)) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let Some(src_off) = row.checked_mul(spitch).and_then(|o| src_base.checked_add(o)) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let rc = memcpy_impl_with_stream(
            dst_off as *mut c_void,
            src_off as *const c_void,
            width,
            resolved,
            stream,
        );
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
    }
    CudaErrorT::CudaSuccess
}

#[no_mangle]
pub extern "C" fn cudaMemcpy2D(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        memcpy2d_impl(dst, dpitch, src, spitch, width, height, kind, None)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpy2DAsync(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy2d_impl(dst, dpitch, src, spitch, width, height, kind, Some(stream))
    })
}

#[no_mangle]
pub extern "C" fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> CudaErrorT {
    rt_try(|| {
        if free.is_null() || total.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemGetInfo_v2(free, total))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSynchronize() -> CudaErrorT {
    rt_try(|| {
        let dev = CURRENT_DEVICE.get().max(0) as usize;
        let ctx = match ensure_initialized_and_context(dev) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        if invalidate_device_captures(dev) {
            return CudaErrorT::CudaErrorStreamCaptureUnsupported;
        }
        if let Err(e) = crate::driver::flush_current_context() {
            return map_cu_result(e);
        }
        match ctx.synchronize() {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(_) => CudaErrorT::CudaErrorLaunchFailure,
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetStreamPriorityRange(
    leastPriority: *mut c_int,
    greatestPriority: *mut c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if !leastPriority.is_null() {
            unsafe {
                *leastPriority = 0;
            }
        }
        if !greatestPriority.is_null() {
            unsafe {
                *greatestPriority = -1;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetPCIBusId(
    pciBusId: *mut c_char,
    len: c_int,
    device: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if pciBusId.is_null() || len <= 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut count: c_int = 0;
        let rc = cudaGetDeviceCount(&mut count);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        if device < 0 || device >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        let formatted = format_pci_bus_id(device as usize);
        let bytes = formatted.as_bytes();
        if (len as usize) <= bytes.len() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pciBusId as *mut u8, bytes.len());
            *pciBusId.add(bytes.len()) = 0;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetByPCIBusId(
    device: *mut c_int,
    pciBusId: *const c_char,
) -> CudaErrorT {
    rt_try(|| {
        if device.is_null() || pciBusId.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut count: c_int = 0;
        let rc = cudaGetDeviceCount(&mut count);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        let Ok(s) = (unsafe { CStr::from_ptr(pciBusId).to_str() }) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let Some(ord) = parse_pci_bus_id_ordinal(s, count as usize) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        unsafe {
            *device = ord as c_int;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetLimit(limit: CudaLimit, value: usize) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        map_cu_result(
            set_device_limit_for(ctx.device_index(), limit as c_int, value)
                .err()
                .unwrap_or(CUresult::CUDA_SUCCESS),
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetLimit(pValue: *mut usize, limit: CudaLimit) -> CudaErrorT {
    rt_try(|| {
        if pValue.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match get_device_limit_for(ctx.device_index(), limit as c_int) {
            Ok(v) => {
                unsafe {
                    *pValue = v;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetCacheConfig(cacheConfig: CudaFuncCache) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        map_cu_result(
            set_device_cache_config_for(ctx.device_index(), cacheConfig as c_int)
                .err()
                .unwrap_or(CUresult::CUDA_SUCCESS),
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetCacheConfig(pCacheConfig: *mut CudaFuncCache) -> CudaErrorT {
    rt_try(|| {
        if pCacheConfig.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let raw = get_device_cache_config_for(ctx.device_index());
        let cfg = match raw {
            1 => CudaFuncCache::cudaFuncCachePreferShared,
            2 => CudaFuncCache::cudaFuncCachePreferL1,
            3 => CudaFuncCache::cudaFuncCachePreferEqual,
            _ => CudaFuncCache::cudaFuncCachePreferNone,
        };
        unsafe {
            *pCacheConfig = cfg;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncSetCacheConfig(
    _func: *const c_void,
    cacheConfig: CudaFuncCache,
) -> CudaErrorT {
    rt_try(|| {
        let raw = cacheConfig as c_int;
        if !(0..=3).contains(&raw) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaSetValidDevices(device_arr: *mut c_int, len: c_int) -> CudaErrorT {
    rt_try(|| {
        if len < 0 || (len > 0 && device_arr.is_null()) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut count: c_int = 0;
        let rc = cudaGetDeviceCount(&mut count);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        if len > 0 {
            let slice = unsafe { std::slice::from_raw_parts(device_arr, len as usize) };
            for &d in slice {
                if d < 0 || d >= count {
                    return CudaErrorT::CudaErrorInvalidDevice;
                }
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaSetDeviceFlags(flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if (flags & !0x1F) != 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let dev = CURRENT_DEVICE.get().max(0) as usize;
        device_flags_map()
            .lock()
            .expect("device flags lock")
            .insert(dev, flags);
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceFlags(flags: *mut c_uint) -> CudaErrorT {
    rt_try(|| {
        if flags.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let dev = CURRENT_DEVICE.get().max(0) as usize;
        let val = device_flags_map()
            .lock()
            .expect("device flags lock")
            .get(&dev)
            .copied()
            .unwrap_or(0);
        unsafe {
            *flags = val;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamAttachMemAsync(
    stream: CudaStreamT,
    devPtr: *mut c_void,
    _length: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() || (flags != 0 && flags != 1 && flags != 2 && flags != 4) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamQuery(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        let Ok(device) = usize::try_from(CURRENT_DEVICE.get()) else {
            return CudaErrorT::CudaErrorInvalidDevice;
        };
        if let Err(e) = crate::driver::ensure_query_context(device) {
            return map_cu_result(e);
        }
        map_cu_result(cuStreamQuery(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamCreate(pStream: *mut CudaStreamT) -> CudaErrorT {
    cudaStreamCreateWithFlags(pStream, 0)
}

#[no_mangle]
pub extern "C" fn cudaStreamCreateWithFlags(
    pStream: *mut CudaStreamT,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamCreate(pStream as *mut CUstream, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamCreateWithPriority(
    pStream: *mut CudaStreamT,
    flags: c_uint,
    priority: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamCreateWithPriority(
            pStream as *mut CUstream,
            flags,
            priority,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamBeginCapture(
    stream: CudaStreamT,
    mode: CudaStreamCaptureMode,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let drv_mode = match mode as c_uint {
            0 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
            1 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            2 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            _ => return CudaErrorT::CudaErrorInvalidValue,
        };
        map_cu_result(cuStreamBeginCapture_v2(stream as CUstream, drv_mode))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamEndCapture(
    stream: CudaStreamT,
    pGraph: *mut CudaGraphT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamEndCapture(stream as CUstream, pGraph as *mut CUgraph))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamIsCapturing(
    stream: CudaStreamT,
    pCaptureStatus: *mut CudaStreamCaptureStatus,
) -> CudaErrorT {
    rt_try(|| {
        if pCaptureStatus.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut drv_status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let rc = cuStreamIsCapturing(stream as CUstream, &mut drv_status);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *pCaptureStatus = match drv_status {
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusNone
                }
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusActive
                }
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated
                }
            };
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphCreate(pGraph: *mut CudaGraphT, flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphCreate(pGraph as *mut CUgraph, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphInstantiate(
    pGraphExec: *mut CudaGraphExecT,
    graph: CudaGraphT,
    flags: u64,
) -> CudaErrorT {
    cudaGraphInstantiateWithFlags(pGraphExec, graph, flags)
}

#[no_mangle]
pub extern "C" fn cudaGraphInstantiateWithFlags(
    pGraphExec: *mut CudaGraphExecT,
    graph: CudaGraphT,
    flags: u64,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphInstantiateWithFlags(
            pGraphExec as *mut CUgraphExec,
            graph as CUgraph,
            flags,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphLaunch(
    graphExec: CudaGraphExecT,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphLaunch(graphExec as CUgraphExec, stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphExecUpdate(
    hGraphExec: CudaGraphExecT,
    hGraph: CudaGraphT,
    resultInfo: *mut CudaGraphExecUpdateResultInfo,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut drv_info = CUgraphExecUpdateResultInfo {
            result: CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR,
            errorNode: core::ptr::null_mut(),
            errorFromNode: core::ptr::null_mut(),
        };
        let rc = cuGraphExecUpdate_v2(
            hGraphExec as CUgraphExec,
            hGraph as CUgraph,
            if resultInfo.is_null() {
                core::ptr::null_mut()
            } else {
                &mut drv_info
            },
        );
        if !resultInfo.is_null() {
            let mapped_res = match drv_info.result {
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateSuccess
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorNodeTypeChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorFunctionChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorParametersChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorNotSupported
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorUnsupportedFunctionChange
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorAttributesChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateError
                }
            };
            unsafe {
                *resultInfo = CudaGraphExecUpdateResultInfo {
                    result: mapped_res,
                    errorNode: drv_info.errorNode,
                    errorFromNode: drv_info.errorFromNode,
                };
            }
        }
        map_cu_result(rc)
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphDestroy(graph: CudaGraphT) -> CudaErrorT {
    rt_try(|| {
        if graph.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphDestroy(graph as CUgraph))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphExecDestroy(graphExec: CudaGraphExecT) -> CudaErrorT {
    rt_try(|| {
        if graphExec.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphExecDestroy(graphExec as CUgraphExec))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphGetNodes(
    graph: CudaGraphT,
    nodes: *mut CudaGraphNodeT,
    numNodes: *mut usize,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(graph_get_nodes_internal(
            graph as CUgraph,
            nodes as *mut CUgraphNode,
            numNodes,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphNodeGetType(
    node: CudaGraphNodeT,
    pType: *mut CudaGraphNodeType,
) -> CudaErrorT {
    rt_try(|| {
        if pType.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match graph_node_get_type_internal(node as CUgraphNode) {
            Ok(ty) => {
                unsafe {
                    *pType = ty;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphKernelNodeGetAttribute(
    hNode: CudaGraphNodeT,
    attr: c_int,
    value_out: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if value_out.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match graph_node_get_type_internal(hNode as CUgraphNode) {
            Ok(CudaGraphNodeType::cudaGraphNodeTypeKernel) => {}
            Ok(_) => return CudaErrorT::CudaErrorInvalidValue,
            Err(e) => return map_cu_result(e),
        }
        // `cudaLaunchAttributeValue` is a 64-byte union (`char pad[64]`); default clusterDim
        // (`cudaLaunchAttributeClusterDimension == 4`) is `{1, 1, 1}`.
        unsafe {
            core::ptr::write_bytes(value_out as *mut u8, 0, 64);
            if attr == 4 {
                let cluster = value_out as *mut c_uint;
                *cluster.add(0) = 1;
                *cluster.add(1) = 1;
                *cluster.add(2) = 1;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamDestroy(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if stream.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        map_cu_result(cuStreamDestroy_v2(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamSynchronize(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamSynchronize(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamWaitEvent(
    stream: CudaStreamT,
    event: CudaEventT,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamWaitEvent(stream as CUstream, event as CUevent, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventCreate(event: *mut CudaEventT) -> CudaErrorT {
    cudaEventCreateWithFlags(event, 0)
}

#[no_mangle]
pub extern "C" fn cudaEventCreateWithFlags(event: *mut CudaEventT, flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventCreate(event as *mut CUevent, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventDestroy(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if event.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventDestroy_v2(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventRecord(event: CudaEventT, stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventRecord(event as CUevent, stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventSynchronize(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventSynchronize(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventQuery(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventQuery(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventElapsedTime(
    ms: *mut f32,
    start: CudaEventT,
    end: CudaEventT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventElapsedTime(ms, start as CUevent, end as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    numBlocks: *mut c_int,
    _func: *const c_void,
    blockSize: c_int,
    dynamicSMemSize: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if numBlocks.is_null()
            || blockSize <= 0
            || blockSize > 1024
            || (flags & !cudaOccupancyDisableCachingOverride) != 0
        {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let info = ctx.device_info();
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        if dynamicSMemSize > lds_per_cu {
            unsafe {
                *numBlocks = 0;
            }
            return CudaErrorT::CudaSuccess;
        }
        let max_threads_per_cu = 2048usize;
        let by_threads = (max_threads_per_cu / (blockSize as usize)).max(1);
        let by_lds = if dynamicSMemSize > 0 {
            lds_per_cu / dynamicSMemSize
        } else {
            32
        };
        let active = by_threads.min(by_lds).min(32) as c_int;
        unsafe {
            *numBlocks = active;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    numBlocks: *mut c_int,
    func: *const c_void,
    blockSize: c_int,
    dynamicSMemSize: usize,
) -> CudaErrorT {
    cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks,
        func,
        blockSize,
        dynamicSMemSize,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxPotentialBlockSizeWithFlags(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    _func: *const c_void,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if minGridSize.is_null()
            || blockSize.is_null()
            || (flags & !cudaOccupancyDisableCachingOverride) != 0
        {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let info = ctx.device_info();
        let wave = info.isa.native_wave_size() as c_int;
        let cap = if blockSizeLimit > 0 {
            blockSizeLimit.min(1024)
        } else {
            1024
        };
        let chosen_block = if cap >= 256 {
            256
        } else {
            (cap / wave).max(1) * wave
        };
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        let by_threads = (2048usize / (chosen_block as usize)).max(1);
        let by_lds = if dynamicSMemSize > 0 {
            lds_per_cu / dynamicSMemSize
        } else {
            32
        };
        let blocks_per_cu = by_threads.min(by_lds).clamp(1, 32);
        let grid = (info.features.compute_units as usize).saturating_mul(blocks_per_cu) as c_int;
        unsafe {
            *blockSize = chosen_block;
            *minGridSize = grid;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxPotentialBlockSize(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: *const c_void,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
) -> CudaErrorT {
    cudaOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize,
        blockSize,
        func,
        dynamicSMemSize,
        blockSizeLimit,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cudaGetErrorName(error: CudaErrorT) -> *const c_char {
    let name: &'static [u8] = match error {
        CudaErrorT::CudaSuccess => b"cudaSuccess\0",
        CudaErrorT::CudaErrorInvalidValue => b"cudaErrorInvalidValue\0",
        CudaErrorT::CudaErrorMemoryAllocation => b"cudaErrorMemoryAllocation\0",
        CudaErrorT::CudaErrorInitializationError => b"cudaErrorInitializationError\0",
        CudaErrorT::CudaErrorInvalidDeviceFunction => b"cudaErrorInvalidDeviceFunction\0",
        CudaErrorT::CudaErrorInvalidDevice => b"cudaErrorInvalidDevice\0",
        CudaErrorT::CudaErrorInvalidResourceHandle => b"cudaErrorInvalidResourceHandle\0",
        CudaErrorT::CudaErrorNotReady => b"cudaErrorNotReady\0",
        CudaErrorT::CudaErrorPeerAccessAlreadyEnabled => b"cudaErrorPeerAccessAlreadyEnabled\0",
        CudaErrorT::CudaErrorPeerAccessNotEnabled => b"cudaErrorPeerAccessNotEnabled\0",
        CudaErrorT::CudaErrorLaunchFailure => b"cudaErrorLaunchFailure\0",
        CudaErrorT::CudaErrorStreamCaptureUnsupported => b"cudaErrorStreamCaptureUnsupported\0",
        CudaErrorT::CudaErrorStreamCaptureInvalidated => b"cudaErrorStreamCaptureInvalidated\0",
        CudaErrorT::CudaErrorUnknown => b"cudaErrorUnknown\0",
    };
    name.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn cudaGetLastError() -> CudaErrorT {
    let err = LAST_ERROR.get();
    LAST_ERROR.set(CudaErrorT::CudaSuccess);
    err
}

#[no_mangle]
pub extern "C" fn cudaPeekAtLastError() -> CudaErrorT {
    LAST_ERROR.get()
}

#[no_mangle]
pub extern "C" fn cudaGetErrorString(error: CudaErrorT) -> *const c_char {
    let msg: &'static [u8] = match error {
        CudaErrorT::CudaSuccess => b"no error\0",
        CudaErrorT::CudaErrorInvalidValue => b"invalid argument\0",
        CudaErrorT::CudaErrorMemoryAllocation => b"out of memory\0",
        CudaErrorT::CudaErrorInitializationError => b"initialization error\0",
        CudaErrorT::CudaErrorInvalidDeviceFunction => b"invalid device function\0",
        CudaErrorT::CudaErrorInvalidDevice => b"invalid device ordinal\0",
        CudaErrorT::CudaErrorInvalidResourceHandle => b"invalid resource handle\0",
        CudaErrorT::CudaErrorNotReady => b"device not ready\0",
        CudaErrorT::CudaErrorPeerAccessAlreadyEnabled => b"peer access is already enabled\0",
        CudaErrorT::CudaErrorPeerAccessNotEnabled => b"peer access has not been enabled\0",
        CudaErrorT::CudaErrorLaunchFailure => b"unspecified launch failure\0",
        CudaErrorT::CudaErrorStreamCaptureUnsupported => {
            b"operation not permitted when stream is capturing\0"
        }
        CudaErrorT::CudaErrorStreamCaptureInvalidated => {
            b"operation failed due to a previous error during capture\0"
        }
        CudaErrorT::CudaErrorUnknown => b"unknown error\0",
    };
    msg.as_ptr() as *const c_char
}

// ============================================================================
// nvcc Host Startup Fatbin Registration & Call Configuration ABI
// ============================================================================

/// Registers an embedded CUDA fatbin wrapper, raw fatbin, ELF, or PTX image without initializing the GPU.
#[no_mangle]
pub extern "C" fn __cudaRegisterFatBinary(fatCubin: *mut c_void) -> *mut *mut c_void {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubin.is_null() {
            return core::ptr::null_mut();
        }
        let ptr = fatCubin as *const u8;
        let mut first4 = [0u8; 4];
        let mut reached_nul = false;
        for i in 0..4 {
            let b = *ptr.add(i);
            first4[i] = b;
            if b == 0 {
                if i == 0 {
                    return core::ptr::null_mut();
                }
                if first4[0] != 0x50 && first4[0] != 0x7F {
                    reached_nul = true;
                    break;
                }
            }
        }

        let image_bytes = if !reached_nul && u32::from_le_bytes(first4) == FATBIN_WRAPPER_MAGIC {
            let wrapper = &*(fatCubin as *const FatBinCWrapper);
            if wrapper.data.is_null() {
                return core::ptr::null_mut();
            }
            match read_module_image_bytes(wrapper.data) {
                Ok(b) => b,
                Err(_) => return core::ptr::null_mut(),
            }
        } else {
            match read_module_image_bytes(fatCubin as *const c_void) {
                Ok(b) => b,
                Err(_) => return core::ptr::null_mut(),
            }
        };

        if image_bytes.is_empty() {
            return core::ptr::null_mut();
        }

        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        let id = reg.alloc_handle();
        let len = image_bytes.len();
        reg.fatbins.insert(id, image_bytes.to_vec());
        trace_log(
            "cuda-runtime",
            &format!("__cudaRegisterFatBinary handle=0x{id:x} bytes={len}"),
        );
        id as *mut *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn __cudaRegisterFatBinaryEnd(_fatCubinHandle: *mut *mut c_void) {}

#[no_mangle]
pub extern "C" fn __cudaUnregisterFatBinary(fatCubinHandle: *mut *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if fatCubinHandle.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let (to_unload, to_free): (Vec<CUmodule>, Vec<(u64, Weak<Context>)>) = {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            reg.fatbins.remove(&fatbin_id);
            reg.functions.retain(|_, (fid, _)| *fid != fatbin_id);
            let removed_vars: Vec<usize> = reg
                .vars
                .iter()
                .filter_map(|(&var_key, &(fid, _, _))| (fid == fatbin_id).then_some(var_key))
                .collect();
            reg.vars.retain(|_, (fid, _, _)| *fid != fatbin_id);
            let mut ptrs_to_free = Vec::new();
            for vk in removed_vars {
                let keys: Vec<(usize, usize)> = reg
                    .var_device_ptrs
                    .keys()
                    .filter(|(k, _)| *k == vk)
                    .copied()
                    .collect();
                for k in keys {
                    if let Some(entry) = reg.var_device_ptrs.remove(&k) {
                        ptrs_to_free.push(entry);
                    }
                }
            }
            reg.cached_funcs.retain(|(fid, _, _), _| *fid != fatbin_id);

            let keys: Vec<(usize, usize)> = reg
                .loaded_modules
                .keys()
                .filter(|(fid, _)| *fid == fatbin_id)
                .copied()
                .collect();
            let mut mods = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(m) = reg.loaded_modules.remove(&k) {
                    mods.push(m as CUmodule);
                }
            }
            (mods, ptrs_to_free)
        };

        for (dptr, weak_ctx) in to_free {
            if let Some(owner_ctx) = weak_ctx.upgrade() {
                let _ = owner_ctx.free(dptr);
            }
        }
        for hmod in to_unload {
            let _ = cuModuleUnload(hmod);
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaRegisterFunction(
    fatCubinHandle: *mut *mut c_void,
    hostFun: *const c_char,
    deviceFun: *mut c_char,
    deviceName: *const c_char,
    _thread_limit: c_int,
    _tid: *mut c_void,
    _bid: *mut c_void,
    _bDim: *mut c_void,
    _gDim: *mut c_void,
    _wSize: *mut c_int,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubinHandle.is_null() || hostFun.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let name_from_dev = if !deviceName.is_null() {
            CStr::from_ptr(deviceName)
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        let kernel_name = if let Some(n) = name_from_dev {
            n.to_owned()
        } else if !deviceFun.is_null() {
            match CStr::from_ptr(deviceFun).to_str() {
                Ok(s) if !s.is_empty() => s.to_owned(),
                _ => return,
            }
        } else {
            return;
        };

        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if reg.fatbins.contains_key(&fatbin_id) {
            reg.functions
                .insert(hostFun as usize, (fatbin_id, kernel_name));
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaRegisterVar(
    fatCubinHandle: *mut *mut c_void,
    hostVar: *mut c_char,
    _deviceAddress: *mut c_char,
    deviceName: *const c_char,
    _ext: c_int,
    size: usize,
    _constant: c_int,
    _global: c_int,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubinHandle.is_null() || hostVar.is_null() || deviceName.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let Ok(name) = CStr::from_ptr(deviceName).to_str() else {
            return;
        };
        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if reg.fatbins.contains_key(&fatbin_id) {
            reg.vars
                .insert(hostVar as usize, (fatbin_id, name.to_owned(), size));
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaPushCallConfiguration(
    gridDim: Dim3,
    blockDim: Dim3,
    sharedMem: usize,
    stream: CudaStreamT,
) -> c_uint {
    catch_unwind(AssertUnwindSafe(|| {
        if gridDim.x == 0
            || gridDim.y == 0
            || gridDim.z == 0
            || blockDim.x == 0
            || blockDim.y == 0
            || blockDim.z == 0
        {
            return 1;
        }
        CALL_CONFIG_STACK.with(|stack| {
            stack.borrow_mut().push(CallConfig {
                grid_dim: gridDim,
                block_dim: blockDim,
                shared_mem: sharedMem,
                stream,
            });
        });
        0
    }))
    .unwrap_or(1)
}

#[no_mangle]
pub extern "C" fn __cudaPopCallConfiguration(
    gridDim: *mut Dim3,
    blockDim: *mut Dim3,
    sharedMem: *mut usize,
    stream: *mut CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if gridDim.is_null() || blockDim.is_null() || sharedMem.is_null() || stream.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let cfg = CALL_CONFIG_STACK.with(|stack| stack.borrow_mut().pop());
        let Some(cfg) = cfg else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        unsafe {
            *gridDim = cfg.grid_dim;
            *blockDim = cfg.block_dim;
            *sharedMem = cfg.shared_mem;
            *stream = cfg.stream;
        }
        CudaErrorT::CudaSuccess
    })
}

fn resolve_runtime_function(func: *const c_void, dev: usize) -> Result<CUfunction, CudaErrorT> {
    if func.is_null() {
        return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
    }
    let (fatbin_id, kernel_name, cached_fn, existing_mod, image_bytes) = {
        let reg = fatbin_registry().lock().expect("fatbin registry lock");
        let Some((fid, kname)) = reg.functions.get(&(func as usize)).cloned() else {
            return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
        };
        if let Some(&hfunc) = reg.cached_funcs.get(&(fid, dev, kname.clone())) {
            (fid, kname, Some(hfunc as CUfunction), None, None)
        } else if let Some(&hmod) = reg.loaded_modules.get(&(fid, dev)) {
            (fid, kname, None, Some(hmod as CUmodule), None)
        } else {
            let bytes = reg.fatbins.get(&fid).cloned();
            (fid, kname, None, None, bytes)
        }
    };

    if let Some(f) = cached_fn {
        return Ok(f);
    }

    let hmod = if let Some(m) = existing_mod {
        m
    } else {
        let Some(bytes) = image_bytes else {
            return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
        };
        let loaded_mod = load_module_from_slice(&bytes).map_err(map_cu_result)?;
        let mut duplicate_mod: Option<CUmodule> = None;
        let chosen = {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            if !reg.fatbins.contains_key(&fatbin_id) {
                duplicate_mod = Some(loaded_mod);
                None
            } else if let Some(&already) = reg.loaded_modules.get(&(fatbin_id, dev)) {
                duplicate_mod = Some(loaded_mod);
                Some(already as CUmodule)
            } else {
                reg.loaded_modules
                    .insert((fatbin_id, dev), loaded_mod as usize);
                Some(loaded_mod)
            }
        };
        if let Some(dup) = duplicate_mod {
            let _ = cuModuleUnload(dup);
        }
        chosen.ok_or(CudaErrorT::CudaErrorInvalidDeviceFunction)?
    };

    let c_kname =
        CString::new(kernel_name.as_str()).map_err(|_| CudaErrorT::CudaErrorInvalidDeviceFunction)?;
    let mut resolved_fn: CUfunction = core::ptr::null_mut();
    let rc = cuModuleGetFunction(&mut resolved_fn, hmod, c_kname.as_ptr());
    if rc != CUresult::CUDA_SUCCESS {
        return Err(if rc == CUresult::CUDA_ERROR_NOT_FOUND {
            CudaErrorT::CudaErrorInvalidDeviceFunction
        } else {
            map_cu_result(rc)
        });
    }
    let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
    if !reg.fatbins.contains_key(&fatbin_id) {
        return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
    }
    reg.cached_funcs
        .insert((fatbin_id, dev, kernel_name), resolved_fn as usize);
    Ok(resolved_fn)
}

#[no_mangle]
pub extern "C" fn cudaLaunchKernel(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        let hfunc = match resolve_runtime_function(func, ctx.device_index()) {
            Ok(f) => f,
            Err(e) => return e,
        };

        trace_log(
            "cuda-runtime",
            &format!(
                "cudaLaunchKernel func={:?} grid=({},{},{}) block=({},{},{}) shared={sharedMem}",
                func, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z
            ),
        );
        let shared_bytes = u32::try_from(sharedMem).unwrap_or(u32::MAX);
        let rc = cuLaunchKernel(
            hfunc,
            gridDim.x,
            gridDim.y,
            gridDim.z,
            blockDim.x,
            blockDim.y,
            blockDim.z,
            shared_bytes,
            stream as CUstream,
            args,
            core::ptr::null_mut(),
        );
        map_cu_result(rc)
    })
}

#[no_mangle]
pub extern "C" fn cudaLaunchCooperativeKernel(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream)
}

#[no_mangle]
pub extern "C" fn cudaLaunchKernelExC(
    config: *const CudaLaunchConfigT,
    func: *const c_void,
    args: *mut *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if config.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let cfg = unsafe { &*config };
        cudaLaunchKernel(
            func,
            cfg.gridDim,
            cfg.blockDim,
            args,
            cfg.dynamicSmemBytes,
            cfg.stream,
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncSetAttribute(
    func: *const c_void,
    attr: CudaFuncAttribute,
    value: c_int,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = resolve_runtime_function(func, ctx.device_index()) {
            return e;
        }
        let lds_limit = ctx.device_info().features.lds_bytes_per_cu as usize;
        match attr {
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize => {
                if value < 0 || (value as usize) > lds_limit {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
            }
            CudaFuncAttribute::cudaFuncAttributePreferredSharedMemoryCarveout => {
                if !(-1..=100).contains(&value) {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
            }
            CudaFuncAttribute::cudaFuncAttributeClusterDimMustBeSet
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterWidth
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterHeight
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterDepth
            | CudaFuncAttribute::cudaFuncAttributeNonPortableClusterSizeAllowed
            | CudaFuncAttribute::cudaFuncAttributeClusterSchedulingPolicyPreference => {
                if value < 0 {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
            }
            CudaFuncAttribute::cudaFuncAttributeMax => {
                return CudaErrorT::CudaErrorInvalidValue;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncGetAttributes(
    attr: *mut CudaFuncAttributes,
    func: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if attr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = resolve_runtime_function(func, ctx.device_index()) {
            return e;
        }
        let info = ctx.device_info();
        let out = CudaFuncAttributes {
            maxThreadsPerBlock: 1024,
            numRegs: 32,
            ptxVersion: 80,
            binaryVersion: 80,
            maxDynamicSharedSizeBytes: info.features.lds_bytes_per_cu as c_int,
            ..Default::default()
        };
        unsafe {
            *attr = out;
        }
        CudaErrorT::CudaSuccess
    })
}

fn resolve_or_alloc_symbol(symbol: *const c_void) -> Result<(u64, usize), CudaErrorT> {
    if symbol.is_null() {
        return Err(CudaErrorT::CudaErrorInvalidValue);
    }
    let ctx = ensure_runtime_ctx_arc()?;
    let dev = ctx.device_index();
    let sym_key = symbol as usize;
    let size = {
        let reg = fatbin_registry().lock().expect("fatbin registry lock");
        let Some(&(_fid, _, sym_size)) = reg.vars.get(&sym_key) else {
            return Err(CudaErrorT::CudaErrorInvalidValue);
        };
        if let Some((dptr, weak_owner)) = reg.var_device_ptrs.get(&(sym_key, dev)) {
            if weak_owner.upgrade().is_some_and(|c| Arc::ptr_eq(&c, &ctx)) {
                return Ok((*dptr, sym_size));
            }
        }
        sym_size
    };

    let alloc_bytes = size.max(1);
    let dptr = ctx
        .alloc(alloc_bytes)
        .map_err(|e| map_cu_result(map_runtime_err(e)))?;
    let zero_rc = memset_impl(&ctx, dptr as *mut c_void, 0, alloc_bytes);
    if zero_rc != CudaErrorT::CudaSuccess {
        let _ = ctx.free(dptr);
        return Err(zero_rc);
    }

    let mut duplicate = false;
    let chosen = {
        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if !reg.vars.contains_key(&sym_key) {
            duplicate = true;
            None
        } else if let Some((existing, weak_owner)) = reg.var_device_ptrs.get(&(sym_key, dev)) {
            if weak_owner.upgrade().is_some_and(|c| Arc::ptr_eq(&c, &ctx)) {
                duplicate = true;
                Some(*existing)
            } else {
                reg.var_device_ptrs
                    .insert((sym_key, dev), (dptr, Arc::downgrade(&ctx)));
                Some(dptr)
            }
        } else {
            reg.var_device_ptrs
                .insert((sym_key, dev), (dptr, Arc::downgrade(&ctx)));
            Some(dptr)
        }
    };
    if duplicate {
        let _ = ctx.free(dptr);
    }
    match chosen {
        Some(ptr) => Ok((ptr, size)),
        None => Err(CudaErrorT::CudaErrorInvalidValue),
    }
}

#[no_mangle]
pub extern "C" fn cudaGetSymbolAddress(
    devPtr: *mut *mut c_void,
    symbol: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let (dptr, _) = match resolve_or_alloc_symbol(symbol) {
            Ok(v) => v,
            Err(e) => return e,
        };
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetSymbolSize(size: *mut usize, symbol: *const c_void) -> CudaErrorT {
    rt_try(|| {
        if size.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let (_, sym_size) = match resolve_or_alloc_symbol(symbol) {
            Ok(v) => v,
            Err(e) => return e,
        };
        unsafe {
            *size = sym_size;
        }
        CudaErrorT::CudaSuccess
    })
}

fn memcpy_to_symbol_impl(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    let (dptr, sym_size) = match resolve_or_alloc_symbol(symbol) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(end) = offset.checked_add(count) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    if end > sym_size {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if src.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let Some(dst_addr) = (dptr as usize).checked_add(offset) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    let resolved_kind = match kind {
        CudaMemcpyKind::Default => {
            if is_device_ptr(src as u64).is_some() {
                CudaMemcpyKind::DeviceToDevice
            } else {
                CudaMemcpyKind::HostToDevice
            }
        }
        CudaMemcpyKind::HostToDevice | CudaMemcpyKind::DeviceToDevice => kind,
        _ => return CudaErrorT::CudaErrorInvalidValue,
    };
    memcpy_impl_with_stream(dst_addr as *mut c_void, src, count, resolved_kind, stream)
}

#[no_mangle]
pub extern "C" fn cudaMemcpyToSymbol(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| memcpy_to_symbol_impl(symbol, src, count, offset, kind, None))
}

#[no_mangle]
pub extern "C" fn cudaMemcpyToSymbolAsync(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_to_symbol_impl(symbol, src, count, offset, kind, Some(stream))
    })
}

fn memcpy_from_symbol_impl(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    let (dptr, sym_size) = match resolve_or_alloc_symbol(symbol) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(end) = offset.checked_add(count) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    if end > sym_size {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let Some(src_addr) = (dptr as usize).checked_add(offset) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    let resolved_kind = match kind {
        CudaMemcpyKind::Default => {
            if is_device_ptr(dst as u64).is_some() {
                CudaMemcpyKind::DeviceToDevice
            } else {
                CudaMemcpyKind::DeviceToHost
            }
        }
        CudaMemcpyKind::DeviceToHost | CudaMemcpyKind::DeviceToDevice => kind,
        _ => return CudaErrorT::CudaErrorInvalidValue,
    };
    memcpy_impl_with_stream(
        dst,
        src_addr as *const c_void,
        count,
        resolved_kind,
        stream,
    )
}

#[no_mangle]
pub extern "C" fn cudaMemcpyFromSymbol(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| memcpy_from_symbol_impl(dst, symbol, count, offset, kind, None))
}

#[no_mangle]
pub extern "C" fn cudaMemcpyFromSymbolAsync(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_from_symbol_impl(dst, symbol, count, offset, kind, Some(stream))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceCanAccessPeer(
    canAccessPeer: *mut c_int,
    device: c_int,
    peerDevice: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if canAccessPeer.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if device < 0 || device >= count || peerDevice < 0 || peerDevice >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match rt.can_access_peer(device as usize, peerDevice as usize) {
            Ok(can) => {
                unsafe {
                    *canAccessPeer = c_int::from(can);
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceEnablePeerAccess(
    peerDevice: c_int,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if flags != 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut cur_dev: c_int = 0;
        let rc = cudaGetDevice(&mut cur_dev);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if peerDevice < 0 || peerDevice >= count || peerDevice == cur_dev {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = ensure_initialized_and_context(cur_dev as usize) {
            return map_cu_result(e);
        }
        if let Err(e) = ensure_initialized_and_context(peerDevice as usize) {
            return map_cu_result(e);
        }
        match rt.enable_peer_access(cur_dev as usize, peerDevice as usize) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceDisablePeerAccess(peerDevice: c_int) -> CudaErrorT {
    rt_try(|| {
        let mut cur_dev: c_int = 0;
        let rc = cudaGetDevice(&mut cur_dev);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if peerDevice < 0 || peerDevice >= count || peerDevice == cur_dev {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match rt.disable_peer_access(cur_dev as usize, peerDevice as usize) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpyPeer(
    dst: *mut c_void,
    dstDevice: c_int,
    src: *const c_void,
    srcDevice: c_int,
    count: usize,
) -> CudaErrorT {
    cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn cudaMemcpyPeerAsync(
    dst: *mut c_void,
    dstDevice: c_int,
    src: *const c_void,
    srcDevice: c_int,
    count: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let num_devs = rt.devices().len() as c_int;
        if dstDevice < 0 || dstDevice >= num_devs || srcDevice < 0 || srcDevice >= num_devs {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if dst.is_null() || src.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = crate::driver::flush_deferred_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        let prev_dev = CURRENT_DEVICE.with(Cell::get);
        let src_ctx = match ensure_initialized_and_context(srcDevice as usize) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        let dst_ctx = match ensure_initialized_and_context(dstDevice as usize) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        let _ = ensure_initialized_and_context(prev_dev as usize);
        if let Err(e) = src_ctx.synchronize().and_then(|_| dst_ctx.synchronize()) {
            return map_cu_result(map_runtime_err(e));
        }
        match rt.copy_peer(
            dstDevice as usize,
            dst as u64,
            srcDevice as usize,
            src as u64,
            count,
        ) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

