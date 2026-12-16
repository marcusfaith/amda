//! CUDA Driver API (`cu*`) C ABI exports and global handle state.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use crate::types::{
    CUcontext, CUdevice, CUdeviceptr, CUdevprop, CUevent, CUfunction, CUgraph, CUgraphExec,
    CUgraphNode, CUkernel, CUlibrary, CUmemAccessDesc, CUmemAccess_flags,
    CUmemAllocationGranularity_flags, CUmemAllocationProp, CUmemAllocationType,
    CUmemGenericAllocationHandle, CUmemLocationType, CUmodule, CUoccupancyB2DSize, CUresult,
    CUstream, CUuuid, CudaKernelNodeParams,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
    CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH,
    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, CU_DEVICE_ATTRIBUTE_ECC_ENABLED,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, CU_DEVICE_ATTRIBUTE_GPU_OVERLAP,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
    CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED, CU_DEVICE_ATTRIBUTE_TCC_DRIVER,
    CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT,
    CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_CACHE_MODE_CA,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_PTX_VERSION, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_MEMORYTYPE_DEVICE,
    CU_MEMORYTYPE_HOST, CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE, CU_POINTER_ATTRIBUTE_CONTEXT,
    CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
    CU_POINTER_ATTRIBUTE_HOST_POINTER, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
};
use amda_compiler::fatbin::FATBIN_MAGIC;
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{DeviceInfo, HalError};
use amda_runtime::{
    pack_kernargs, trace_enabled, trace_log, AliasStats, Context, Event, ExecutableGraph,
    ExecutionGraph, KernelFunction, LoadedModule, Runtime, RuntimeError, Stream, VmmAccessProt,
    VMM_GRANULARITY,
};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

const CUDA_DRIVER_VERSION: c_int = 13050;
const CUDA_CONTEXT_API_VERSION: c_uint = 12000;

struct StoredFunction {
    ctx_id: usize,
    func: KernelFunction,
}

struct StoredModule {
    ctx_id: usize,
    module: Arc<LoadedModule>,
    func_handles: Vec<usize>,
}

struct ActiveStreamCapture {
    graph: ExecutionGraph,
    last_node: Option<usize>,
    mode: c_uint,
    invalidated: bool,
    captured_allocs: Vec<(u64, usize)>,
    deferred_frees: HashSet<u64>,
}

struct StoredStream {
    ctx_id: usize,
    stream: Stream,
    #[allow(dead_code)]
    priority: c_int,
    capture: Option<ActiveStreamCapture>,
}

struct StoredEvent {
    ctx_id: usize,
    event: Event,
}

struct StoredGraph {
    ctx_id: usize,
    graph: Arc<ExecutionGraph>,
}

struct StoredGraphExec {
    ctx_id: usize,
    exec: Arc<ExecutableGraph>,
}

struct GlobalState {
    runtime: Option<Arc<Runtime>>,
    next_handle: usize,
    contexts: HashMap<usize, Arc<Context>>,
    modules: HashMap<usize, StoredModule>,
    functions: HashMap<usize, StoredFunction>,
    streams: HashMap<usize, StoredStream>,
    events: HashMap<usize, StoredEvent>,
    graphs: HashMap<usize, StoredGraph>,
    graph_execs: HashMap<usize, StoredGraphExec>,
    default_stream_captures: HashMap<usize, ActiveStreamCapture>,
    primary_contexts: HashMap<usize, usize>,
    primary_ctx_refcounts: HashMap<usize, usize>,
    device_limits: HashMap<(usize, c_int), usize>,
    device_cache_configs: HashMap<usize, c_int>,
}

impl GlobalState {
    fn new() -> Self {
        Self {
            runtime: None,
            next_handle: 0x1001,
            contexts: HashMap::new(),
            modules: HashMap::new(),
            functions: HashMap::new(),
            streams: HashMap::new(),
            events: HashMap::new(),
            graphs: HashMap::new(),
            graph_execs: HashMap::new(),
            default_stream_captures: HashMap::new(),
            primary_contexts: HashMap::new(),
            primary_ctx_refcounts: HashMap::new(),
            device_limits: HashMap::new(),
            device_cache_configs: HashMap::new(),
        }
    }

    fn alloc_handle(&mut self) -> usize {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x1001);
        id
    }
}

static GLOBAL: OnceLock<Mutex<GlobalState>> = OnceLock::new();

#[derive(Clone)]
struct PendingRawLaunch {
    func: usize,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem: c_uint,
    stream: usize,
    packed_kernargs: Vec<u8>,
    src_ptr: u64,
    dst_ptr: u64,
    elem_count: u64,
}

#[derive(Clone)]
struct PendingQ4GemmLaunch {
    func: usize,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    stream: usize,
    kernargs: [u8; 80],
    c_f16_ptr: u64,
    c_elems: u64,
}

#[derive(Clone, Default)]
struct DeferredStreamFusion {
    pending_q4_gemm: Option<PendingQ4GemmLaunch>,
    pending_dequant: Option<PendingRawLaunch>,
    pending_f32_to_f16: Option<PendingRawLaunch>,
}

impl DeferredStreamFusion {
    fn replay(self) -> Result<(), CUresult> {
        if let Some(p) = self.pending_q4_gemm {
            replay_pending_q4_gemm(p)?;
        }
        if let Some(p) = self.pending_dequant {
            replay_pending_raw(p)?;
        }
        if let Some(p) = self.pending_f32_to_f16 {
            replay_pending_raw(p)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct DeferredStream {
    pending: DeferredStreamFusion,
    replay: Option<std::thread::JoinHandle<Result<(), CUresult>>>,
    replay_error: Option<CUresult>,
}

impl DeferredStream {
    // Stream-ordered calls must see the previous batch submitted before proceeding.
    // Never wait with the global handle table or deferred stream map locked.
    fn finish_replay(&mut self) -> Result<(), CUresult> {
        if let Some(error) = self.replay_error.take() {
            return Err(error);
        }
        if let Some(job) = self.replay.take() {
            job.join().map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)??;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), CUresult> {
        self.finish_replay()?;
        std::mem::take(&mut self.pending).replay()
    }

    fn poll(&mut self) -> Result<bool, CUresult> {
        if self.replay.as_ref().is_some_and(|job| !job.is_finished()) {
            return Ok(false);
        }
        self.finish_replay()?;
        if self.pending.pending_q4_gemm.is_none()
            && self.pending.pending_dequant.is_none()
            && self.pending.pending_f32_to_f16.is_none()
        {
            return Ok(true);
        }

        // Replay can block in the launch path (e.g. profiling or a full ring).
        // Submit at most one job per stream, and retain the batch if spawn fails.
        let batch = self.pending.clone();
        let job = std::thread::Builder::new()
            .name("amda-stream-replay".into())
            .spawn(move || batch.replay())
            .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        self.pending = DeferredStreamFusion::default();
        self.replay = Some(job);
        Ok(false)
    }
}

type DeferredStreams = HashMap<usize, Arc<Mutex<DeferredStream>>>;
static DEFERRED_FUSION: OnceLock<Mutex<DeferredStreams>> = OnceLock::new();

fn deferred_fusion_map() -> &'static Mutex<DeferredStreams> {
    DEFERRED_FUSION.get_or_init(|| Mutex::new(HashMap::new()))
}

fn deferred_stream(key: usize) -> Option<Arc<Mutex<DeferredStream>>> {
    deferred_fusion_map().lock().expect("deferred fusion lock").get(&key).cloned()
}

fn deferred_entry(key: usize) -> Arc<Mutex<DeferredStream>> {
    deferred_fusion_map().lock().expect("deferred fusion lock").entry(key).or_default().clone()
}

fn q4_cublas_fusion_enabled() -> bool {
    std::env::var("AMDA_DISABLE_Q4_CUBLAS_FUSION").as_deref() != Ok("1")
}

fn canonical_stream_key(hStream: CUstream) -> usize {
    if is_default_stream(hStream) {
        // Context and stream handles share one allocator. Default-stream aliases
        // share a queue within a context, never across unrelated contexts.
        current_ctx_id().unwrap_or(0)
    } else {
        hStream as usize
    }
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    bytes
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(i32::from_le_bytes)
}

fn read_i64_le(bytes: &[u8], off: usize) -> Option<i64> {
    bytes
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(i64::from_le_bytes)
}

fn launch_kernel_with_packed_args(
    f: CUfunction,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem: c_uint,
    hStream: CUstream,
    packed_kernargs: &[u8],
) -> Result<(), CUresult> {
    if f.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let (ctx_id, ctx, func, stream, capturing) = {
        let g = global().lock().expect("global lock");
        let sf = g
            .functions
            .get(&(f as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&sf.ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (stream, capturing) = if is_default_stream(hStream) {
            (None, g.default_stream_captures.contains_key(&sf.ctx_id))
        } else {
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if st.ctx_id != sf.ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
            (Some(st.stream), st.capture.is_some())
        };
        (sf.ctx_id, ctx, sf.func.clone(), stream, capturing)
    };

    if capturing {
        let cap_ka = if packed_kernargs.len() >= func.metadata.kernarg_segment_size as usize {
            packed_kernargs[..func.metadata.kernarg_segment_size as usize].to_vec()
        } else {
            let mut buf = vec![0u8; func.metadata.kernarg_segment_size as usize];
            buf[..packed_kernargs.len()].copy_from_slice(packed_kernargs);
            buf
        };
        let mut g = global().lock().expect("global lock");
        let cap = if is_default_stream(hStream) {
            g.default_stream_captures.get_mut(&ctx_id)
        } else {
            g.streams
                .get_mut(&(hStream as usize))
                .and_then(|st| st.capture.as_mut())
        }
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if cap.invalidated {
            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
        }
        let deps: [usize; 1];
        let deps_slice: &[usize] = match cap.last_node {
            Some(prev) => {
                deps = [prev];
                &deps
            }
            None => &[],
        };
        let node_idx = cap
            .graph
            .add_kernel_node(&func, grid, block, shared_mem, cap_ka, deps_slice)
            .map_err(map_runtime_err)?;
        cap.last_node = Some(node_idx);
        return Ok(());
    }

    let mut refs: Vec<&[u8]> = Vec::with_capacity(func.metadata.args.len());
    for arg in &func.metadata.args {
        let start = arg.offset as usize;
        let end = start + arg.size as usize;
        let slice = packed_kernargs
            .get(start..end)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        refs.push(slice);
    }
    ctx.launch_kernel(&func, grid, block, shared_mem, stream, &refs)
        .map_err(map_runtime_err)
}

fn replay_pending_raw(p: PendingRawLaunch) -> Result<(), CUresult> {
    launch_kernel_with_packed_args(
        p.func as CUfunction,
        p.grid,
        p.block,
        p.shared_mem,
        p.stream as CUstream,
        &p.packed_kernargs,
    )
}

fn replay_pending_q4_gemm(p: PendingQ4GemmLaunch) -> Result<(), CUresult> {
    launch_kernel_with_packed_args(
        p.func as CUfunction,
        p.grid,
        p.block,
        0,
        p.stream as CUstream,
        &p.kernargs,
    )
}

pub(crate) fn flush_deferred_stream(hStream: CUstream) -> Result<(), CUresult> {
    if let Some(state) = deferred_stream(canonical_stream_key(hStream)) {
        state.lock().expect("deferred stream lock").flush()?;
    }
    Ok(())
}

// A query may have started replay while these handles were still live. Join
// outside the handle-table lock: the worker resolves its function and stream.
fn flush_deferred_context(id: usize, retire: bool) -> Result<(), CUresult> {
    let keys = {
        let g = global().lock().expect("global lock");
        if !g.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        std::iter::once(id)
            .chain(g.streams.iter().filter_map(|(&key, s)| (s.ctx_id == id).then_some(key)))
            .collect::<Vec<_>>()
    };
    for key in keys {
        if let Some(state) = deferred_stream(key) {
            state.lock().expect("deferred stream lock").flush()?;
            if retire {
                deferred_fusion_map().lock().expect("deferred fusion lock").remove(&key);
            }
        }
    }
    Ok(())
}

pub(crate) fn flush_current_context() -> Result<(), CUresult> {
    flush_deferred_context(current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?, false)
}

pub(crate) fn flush_all_deferred_streams() -> Result<(), CUresult> {
    let streams: Vec<_> = deferred_fusion_map()
        .lock()
        .expect("deferred fusion lock")
        .values()
        .cloned()
        .collect();
    for state in streams {
        state.lock().expect("deferred stream lock").flush()?;
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn amda_take_deferred_q4_0_gemm_inputs(
    stream: CUstream,
    a_f16: u64,
    b_f16: u64,
    a_elems: u64,
    b_elems: u64,
    out_q4_src: *mut u64,
    out_b_f32_src: *mut u64,
) -> c_int {
    let key = canonical_stream_key(stream);
    let mut flush_list: (
        Option<PendingQ4GemmLaunch>,
        Option<PendingRawLaunch>,
        Option<PendingRawLaunch>,
    ) = (None, None, None);
    let mut matched = false;
    let mut q4_src = 0u64;
    let mut b_f32_src = 0u64;

    let state = deferred_stream(key);
    let mut guard = state.as_ref().map(|s| s.lock().expect("deferred stream lock"));
    if let Some(state) = guard.as_mut() {
        if let Err(error) = state.finish_replay() {
            // This fusion hook only returns a boolean. Let the next CUDA call
            // report the launch error rather than treating it as a cache miss.
            state.replay_error = Some(error);
            return 0;
        }
        let entry = &mut state.pending;
        flush_list.0 = entry.pending_q4_gemm.take();
        if q4_cublas_fusion_enabled() && a_f16 != 0 && a_elems != 0 {
            if let Some(deq) = entry.pending_dequant.take() {
                if deq.dst_ptr == a_f16 && deq.elem_count == a_elems {
                    q4_src = deq.src_ptr;
                    matched = true;
                    if let Some(conv) = entry.pending_f32_to_f16.take() {
                        if b_f16 != 0 && conv.dst_ptr == b_f16 && conv.elem_count == b_elems {
                            b_f32_src = conv.src_ptr;
                        } else {
                            flush_list.2 = Some(conv);
                        }
                    }
                } else {
                    flush_list.1 = Some(deq);
                    flush_list.2 = entry.pending_f32_to_f16.take();
                }
            } else {
                flush_list.2 = entry.pending_f32_to_f16.take();
            }
        } else {
            flush_list.1 = entry.pending_dequant.take();
            flush_list.2 = entry.pending_f32_to_f16.take();
        }
    }

    if let Some(p) = flush_list.0 {
        if replay_pending_q4_gemm(p).is_err() {
            return 0;
        }
    }
    if let Some(p) = flush_list.1 {
        if replay_pending_raw(p).is_err() {
            return 0;
        }
    }
    if let Some(p) = flush_list.2 {
        if replay_pending_raw(p).is_err() {
            return 0;
        }
    }
    unsafe {
        if !out_q4_src.is_null() {
            *out_q4_src = q4_src;
        }
        if !out_b_f32_src.is_null() {
            *out_b_f32_src = b_f32_src;
        }
    }
    i32::from(matched)
}

#[no_mangle]
pub extern "C" fn amda_submit_deferred_q4_0_gemm(
    stream: CUstream,
    fn_handle: CUfunction,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    ka_ptr: *const u8,
    ka_len: usize,
    c_f16: u64,
    c_elems: u64,
) -> c_int {
    if fn_handle.is_null() || ka_ptr.is_null() || ka_len < 80 {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    let mut kernargs = [0u8; 80];
    unsafe {
        core::ptr::copy_nonoverlapping(ka_ptr, kernargs.as_mut_ptr(), 80);
    }
    if !q4_cublas_fusion_enabled() {
        return match replay_pending_q4_gemm(PendingQ4GemmLaunch {
            func: fn_handle as usize,
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            stream: stream as usize,
            kernargs,
            c_f16_ptr: c_f16,
            c_elems,
        }) {
            Ok(()) => CUresult::CUDA_SUCCESS as c_int,
            Err(e) => e as c_int,
        };
    }
    let state = deferred_entry(canonical_stream_key(stream));
    let mut state = state.lock().expect("deferred stream lock");
    if let Err(e) = state.finish_replay() {
        return e as c_int;
    }
    let prev = state.pending.pending_q4_gemm.replace(PendingQ4GemmLaunch {
        func: fn_handle as usize,
        grid: [gx, gy, gz],
        block: [bx, by, bz],
        stream: stream as usize,
        kernargs,
        c_f16_ptr: c_f16,
        c_elems,
    });
    if let Some(old) = prev {
        if let Err(e) = replay_pending_q4_gemm(old) {
            return e as c_int;
        }
    }
    CUresult::CUDA_SUCCESS as c_int
}

#[no_mangle]
pub extern "C" fn amda_alloc_coherent_peer_vram(
    out_ptr: *mut *mut c_void,
    bytes: usize,
) -> c_int {
    if out_ptr.is_null() || bytes == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.alloc_coherent_vram(bytes, true)
            .map_err(map_runtime_err)
    }) {
        Ok(ptr) => {
            unsafe {
                *out_ptr = ptr as *mut c_void;
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_free_coherent_peer_vram(ptr: *mut c_void) -> c_int {
    if ptr.is_null() {
        return CUresult::CUDA_SUCCESS as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.free_coherent_vram(ptr as u64)
            .map_err(map_runtime_err)
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS as c_int,
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_ensure_peer_mapped(
    ptr: *const c_void,
    bytes: usize,
    out_mapped: *mut c_int,
) -> c_int {
    if ptr.is_null() || out_mapped.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.ensure_peer_mapped(ptr as u64, bytes)
            .map_err(map_runtime_err)
    }) {
        Ok(mapped) => {
            unsafe {
                *out_mapped = i32::from(mapped);
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_is_hardware_backend(out_is_hw: *mut c_int) -> c_int {
    if out_is_hw.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context() {
        Ok((_, ctx)) => {
            unsafe {
                *out_is_hw = i32::from(ctx.is_hardware_backend());
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

thread_local! {
    static CTX_STACK: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn current_ctx_id() -> Option<usize> {
    CTX_STACK.with(|st| st.borrow().last().copied())
}

fn push_ctx_id(id: usize) {
    CTX_STACK.with(|st| st.borrow_mut().push(id));
}

fn pop_ctx_id() -> Option<usize> {
    CTX_STACK.with(|st| st.borrow_mut().pop())
}

fn set_current_ctx_id(id: Option<usize>) {
    CTX_STACK.with(|st| {
        let mut v = st.borrow_mut();
        match id {
            Some(ctx) => {
                if let Some(last) = v.last_mut() {
                    *last = ctx;
                } else {
                    v.push(ctx);
                }
            }
            None => {
                v.pop();
            }
        }
    });
}

fn remove_ctx_from_stack(id: usize) {
    CTX_STACK.with(|st| st.borrow_mut().retain(|&x| x != id));
}

fn global() -> &'static Mutex<GlobalState> {
    GLOBAL.get_or_init(|| Mutex::new(GlobalState::new()))
}

pub(crate) fn ffi_try<F>(f: F) -> CUresult
where
    F: FnOnce() -> Result<(), CUresult>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => CUresult::CUDA_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => CUresult::CUDA_ERROR_UNKNOWN,
    }
}

pub(crate) fn map_runtime_err(err: RuntimeError) -> CUresult {
    match err {
        RuntimeError::Hal(HalError::DeviceNotFound(_)) => CUresult::CUDA_ERROR_INVALID_VALUE,
        RuntimeError::Hal(HalError::OutOfMemory(_)) => CUresult::CUDA_ERROR_OUT_OF_MEMORY,
        RuntimeError::Hal(HalError::InvalidHandle(_)) => CUresult::CUDA_ERROR_INVALID_HANDLE,
        RuntimeError::Hal(HalError::KernelNotFound(_)) => CUresult::CUDA_ERROR_NOT_FOUND,
        RuntimeError::Hal(HalError::InvalidCodeObject(_)) => CUresult::CUDA_ERROR_INVALID_IMAGE,
        RuntimeError::Hal(HalError::PeerAccessAlreadyEnabled) => {
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        }
        RuntimeError::Hal(HalError::PeerAccessNotEnabled) => {
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED
        }
        RuntimeError::Hal(HalError::ExecutionError(_))
        | RuntimeError::Hal(HalError::MemoryAccessFault { .. }) => CUresult::CUDA_ERROR_LAUNCH_FAILED,
        RuntimeError::Compile(_) | RuntimeError::Elf(_) => CUresult::CUDA_ERROR_INVALID_IMAGE,
        RuntimeError::InvalidArgument(_) => CUresult::CUDA_ERROR_INVALID_VALUE,
        RuntimeError::InvalidHandle(_) => CUresult::CUDA_ERROR_INVALID_HANDLE,
        RuntimeError::KernelNotFound(_) => CUresult::CUDA_ERROR_NOT_FOUND,
        RuntimeError::NotReady => CUresult::CUDA_ERROR_NOT_READY,
        RuntimeError::Hal(_) => CUresult::CUDA_ERROR_UNKNOWN,
    }
}

/// Replaces the active process-wide CUDA `Runtime` (clearing cached contexts/modules) for
/// deterministic multi-GPU cluster tests (e.g. `8× Gfx942` virtual MI300X `amda-nccl` tests).
pub fn install_cuda_runtime_override(custom_runtime: Option<Arc<Runtime>>) {
    let states = std::mem::take(&mut *deferred_fusion_map().lock().expect("deferred fusion lock"));
    for state in states.into_values() {
        let _ = state.lock().expect("deferred stream lock").finish_replay();
    }
    let mut g = global().lock().expect("global lock");
    *g = GlobalState::new();
    g.runtime = custom_runtime;
    CTX_STACK.with(|st| st.borrow_mut().clear());
}

pub(crate) fn get_or_init_runtime() -> Result<Arc<Runtime>, CUresult> {
    let mut g = global().lock().expect("global lock");
    if let Some(rt) = &g.runtime {
        return Ok(Arc::clone(rt));
    }
    let rt = Arc::new(Runtime::new().map_err(map_runtime_err)?);
    g.runtime = Some(Arc::clone(&rt));
    Ok(rt)
}

fn get_runtime() -> Result<Arc<Runtime>, CUresult> {
    let g = global().lock().expect("global lock");
    g.runtime
        .clone()
        .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

fn try_poll_lock<T>(lock: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, CUresult> {
    lock.try_lock().map_err(|err| match err {
        std::sync::TryLockError::WouldBlock => CUresult::CUDA_ERROR_NOT_READY,
        std::sync::TryLockError::Poisoned(_) => CUresult::CUDA_ERROR_UNKNOWN,
    })
}

pub(crate) fn ensure_initialized_and_context(device: usize) -> Result<Arc<Context>, CUresult> {
    let mut g = global().lock().expect("global lock");
    ensure_context_locked(&mut g, device)
}

pub(crate) fn ensure_query_context(device: usize) -> Result<(), CUresult> {
    let mut g = try_poll_lock(global())?;
    ensure_context_locked(&mut g, device).map(|_| ())
}

fn ensure_context_locked(g: &mut GlobalState, device: usize) -> Result<Arc<Context>, CUresult> {
    if g.runtime.is_none() {
        g.runtime = Some(Arc::new(Runtime::new().map_err(map_runtime_err)?));
    }

    if let Some(ctx_id) = current_ctx_id() {
        if let Some(ctx) = g.contexts.get(&ctx_id) {
            if ctx.device_index() == device {
                return Ok(Arc::clone(ctx));
            }
        }
    }

    if let Some(&ctx_id) = g.primary_contexts.get(&device) {
        if let Some(ctx) = g.contexts.get(&ctx_id).cloned() {
            set_current_ctx_id(Some(ctx_id));
            return Ok(ctx);
        }
    }
    let rt = g
        .runtime
        .clone()
        .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
    let ctx = rt.create_context(device).map_err(map_runtime_err)?;
    let ctx_id = g.alloc_handle();
    g.contexts.insert(ctx_id, Arc::clone(&ctx));
    g.primary_contexts.insert(device, ctx_id);
    g.primary_ctx_refcounts.entry(device).or_insert(1);
    set_current_ctx_id(Some(ctx_id));
    Ok(ctx)
}

pub(crate) fn current_context() -> Result<(usize, Arc<Context>), CUresult> {
    let ctx_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
    let g = global().lock().expect("global lock");
    let ctx = g
        .contexts
        .get(&ctx_id)
        .cloned()
        .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
    Ok((ctx_id, ctx))
}

pub(crate) fn get_device_info(dev: usize) -> Result<DeviceInfo, CUresult> {
    let rt = get_runtime()?;
    rt.devices()
        .get(dev)
        .cloned()
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)
}

pub(crate) fn is_device_ptr(ptr: u64) -> Option<(usize, usize)> {
    if ptr == 0 {
        return None;
    }
    let managed_dev = crate::runtime::lookup_managed_device_ptr(ptr);
    let g = GLOBAL.get()?.lock().ok()?;
    for (&ctx_id, ctx) in &g.contexts {
        if ctx.contains_device_ptr(ptr).is_some()
            || ctx.vmm().contains_va(ptr)
            || managed_dev == Some(ctx.device_index())
        {
            return Some((ctx_id, ctx.device_index()));
        }
    }
    managed_dev.map(|dev| (0, dev))
}

pub(crate) fn default_limit_value(limit: c_int) -> Result<usize, CUresult> {
    match limit {
        0 => Ok(1024),            // StackSize
        1 => Ok(1_048_576),       // PrintfFifoSize
        2 => Ok(8_388_608),       // MallocHeapSize
        3 => Ok(2),               // DevRuntimeSyncDepth
        4 => Ok(2048),            // DevRuntimePendingLaunchCount
        5 => Ok(128),             // MaxL2FetchGranularity
        6 => Ok(0),               // PersistingL2CacheSize
        _ => Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    }
}

pub(crate) fn set_device_limit_for(dev: usize, limit: c_int, value: usize) -> Result<(), CUresult> {
    let _ = default_limit_value(limit)?;
    let mut g = global().lock().expect("global lock");
    g.device_limits.insert((dev, limit), value);
    Ok(())
}

pub(crate) fn get_device_limit_for(dev: usize, limit: c_int) -> Result<usize, CUresult> {
    let def = default_limit_value(limit)?;
    let g = global().lock().expect("global lock");
    Ok(g.device_limits.get(&(dev, limit)).copied().unwrap_or(def))
}

pub(crate) fn set_device_cache_config_for(dev: usize, config: c_int) -> Result<(), CUresult> {
    if !(0..=3).contains(&config) {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut g = global().lock().expect("global lock");
    g.device_cache_configs.insert(dev, config);
    Ok(())
}

pub(crate) fn get_device_cache_config_for(dev: usize) -> c_int {
    let g = global().lock().expect("global lock");
    g.device_cache_configs.get(&dev).copied().unwrap_or(0)
}

pub(crate) fn format_pci_bus_id(dev: usize) -> String {
    format!("0000:00:{dev:02x}.0")
}

pub(crate) fn parse_pci_bus_id_ordinal(pci_str: &str, device_count: usize) -> Option<usize> {
    let trimmed = pci_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (addr_part, func_part) = match trimmed.split_once('.') {
        Some((a, f)) => (a, Some(f)),
        None => (trimmed, None),
    };
    if let Some(f) = func_part {
        if u32::from_str_radix(f, 16).ok()? != 0 {
            return None;
        }
    }
    let cols: Vec<&str> = addr_part.split(':').collect();
    let (domain, bus, slot) = match cols.as_slice() {
        [dom, b, s] => (
            u32::from_str_radix(dom, 16).ok()?,
            u32::from_str_radix(b, 16).ok()?,
            usize::from_str_radix(s, 16).ok()?,
        ),
        [b, s] => (
            0u32,
            u32::from_str_radix(b, 16).ok()?,
            usize::from_str_radix(s, 16).ok()?,
        ),
        _ => return None,
    };
    if domain == 0 && bus == 0 && slot < device_count {
        Some(slot)
    } else {
        None
    }
}

/// Returns [`AliasStats`] for an instantiated [`CUgraphExec`] handle, if valid.
pub fn graph_exec_alias_stats(hGraphExec: CUgraphExec) -> Option<AliasStats> {
    if hGraphExec.is_null() {
        return None;
    }
    let g = GLOBAL.get()?.lock().ok()?;
    g.graph_execs
        .get(&(hGraphExec as usize))
        .map(|sge| sge.exec.alias_stats())
}

pub(crate) fn reset_device_contexts(dev: usize) -> Result<(), CUresult> {
    let mod_ids: Vec<CUmodule> = {
        let g = global().lock().expect("global lock");
        g.modules
            .iter()
            .filter_map(|(&id, m)| {
                g.contexts
                    .get(&m.ctx_id)
                    .filter(|ctx| ctx.device_index() == dev)
                    .map(|_| id as CUmodule)
            })
            .collect()
    };
    for hmod in mod_ids {
        let rc = cuModuleUnload(hmod);
        if rc != CUresult::CUDA_SUCCESS {
            return Err(rc);
        }
    }
    Ok(())
}

/// Returns `true` for the CUDA default stream (`NULL` / `0`) and built-in pseudo-stream
/// sentinels (`CU_STREAM_LEGACY = 0x1`, `CU_STREAM_PER_THREAD = 0x2`,
/// `CU_STREAM_FIRE_AND_FORGET = 0x3`, `CU_STREAM_TAIL_LAUNCH = 0x4`).
#[inline]
pub(crate) fn is_default_stream(hStream: CUstream) -> bool {
    (hStream as usize) <= 4
}

pub(crate) fn validate_stream(hStream: CUstream) -> Result<(), CUresult> {
    if is_default_stream(hStream) {
        return Ok(());
    }
    let g = global().lock().expect("global lock");
    if g.streams.contains_key(&(hStream as usize)) {
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_HANDLE)
    }
}

pub(crate) unsafe fn read_module_image_bytes<'a>(image: *const c_void) -> Result<&'a [u8], CUresult> {
    if image.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let ptr = image as *const u8;
    let mut first4 = [0u8; 4];
    for i in 0..4 {
        let b = *ptr.add(i);
        first4[i] = b;
        if b == 0 && i == 0 {
            return Ok(&[]);
        }
        // Only fatbin (starts with 0x50) or ELF (starts with 0x7F) can safely contain NULs in bytes 1..3.
        if b == 0 && first4[0] != 0x50 && first4[0] != 0x7F {
            let cstr = CStr::from_ptr(image as *const c_char);
            return Ok(cstr.to_bytes());
        }
    }

    // 1. Fatbin container (`0xBA55ED50`)
    if u32::from_le_bytes(first4) == FATBIN_MAGIC {
        let head16 = std::slice::from_raw_parts(ptr, 16);
        let hdr_size = usize::from(u16::from_le_bytes([head16[6], head16[7]]));
        let fat_size = u64::from_le_bytes([
            head16[8], head16[9], head16[10], head16[11], head16[12], head16[13], head16[14],
            head16[15],
        ]) as usize;
        let total = hdr_size
            .checked_add(fat_size)
            .ok_or(CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        return Ok(std::slice::from_raw_parts(ptr, total));
    }

    // 2. ELF64 HSACO image (`\x7FELF`)
    if first4 == [0x7F, b'E', b'L', b'F'] {
        let head64 = std::slice::from_raw_parts(ptr, 64);
        let e_shoff = u64::from_le_bytes([
            head64[40], head64[41], head64[42], head64[43], head64[44], head64[45], head64[46],
            head64[47],
        ]) as usize;
        let e_shentsize = usize::from(u16::from_le_bytes([head64[58], head64[59]]));
        let e_shnum = usize::from(u16::from_le_bytes([head64[60], head64[61]]));
        let total = e_shoff
            .checked_add(e_shentsize.saturating_mul(e_shnum))
            .ok_or(CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        if total < 64 {
            return Err(CUresult::CUDA_ERROR_INVALID_IMAGE);
        }
        return Ok(std::slice::from_raw_parts(ptr, total));
    }

    // 3. NUL-terminated UTF-8 PTX text
    let cstr = CStr::from_ptr(image as *const c_char);
    Ok(cstr.to_bytes())
}

unsafe fn with_borrowed_launch_arg_slices<R>(
    meta: &KernelMetadata,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    f: impl FnOnce(&[&[u8]]) -> Result<R, CUresult>,
) -> Result<R, CUresult> {
    if !kernel_params.is_null() && !extra.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if !extra.is_null() {
        let mut buf_ptr: Option<*const u8> = None;
        let mut buf_size: Option<usize> = None;
        let mut idx = 0usize;
        loop {
            if idx >= 64 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let tag = *extra.add(idx) as usize;
            match tag {
                0 => break, // CU_LAUNCH_PARAM_END
                1 => {
                    buf_ptr = Some((*extra.add(idx + 1)) as *const u8);
                    idx += 2;
                }
                2 => {
                    let sz_ptr = (*extra.add(idx + 1)) as *const usize;
                    if sz_ptr.is_null() {
                        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                    }
                    buf_size = Some(*sz_ptr);
                    idx += 2;
                }
                _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
            }
        }
        if meta.args.is_empty() {
            return f(&[]);
        }
        let Some(ptr) = buf_ptr.filter(|p| !p.is_null()) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        let avail = buf_size.unwrap_or(meta.kernarg_segment_size as usize);
        if avail > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut needed = 0usize;
        for arg_meta in &meta.args {
            let end = (arg_meta.offset as usize)
                .checked_add(arg_meta.size as usize)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            needed = needed.max(end);
        }
        if avail < needed {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let raw_buf = std::slice::from_raw_parts(ptr, avail);
        if meta.args.len() <= 32 {
            let mut stack_refs: [&[u8]; 32] = [&[]; 32];
            for (i, arg_meta) in meta.args.iter().enumerate() {
                let s = arg_meta.offset as usize;
                let e = s + arg_meta.size as usize;
                stack_refs[i] = &raw_buf[s..e];
            }
            return f(&stack_refs[..meta.args.len()]);
        }
        let mut heap_refs = Vec::with_capacity(meta.args.len());
        for arg_meta in &meta.args {
            let s = arg_meta.offset as usize;
            let e = s + arg_meta.size as usize;
            heap_refs.push(&raw_buf[s..e]);
        }
        return f(&heap_refs);
    }

    if meta.args.is_empty() {
        return f(&[]);
    }
    if kernel_params.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if meta.args.len() <= 32 {
        let mut stack_refs: [&[u8]; 32] = [&[]; 32];
        for (i, arg_meta) in meta.args.iter().enumerate() {
            let ptr = *kernel_params.add(i);
            if ptr.is_null() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            stack_refs[i] = std::slice::from_raw_parts(ptr as *const u8, arg_meta.size as usize);
        }
        return f(&stack_refs[..meta.args.len()]);
    }
    let mut heap_refs = Vec::with_capacity(meta.args.len());
    for (i, arg_meta) in meta.args.iter().enumerate() {
        let ptr = *kernel_params.add(i);
        if ptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        heap_refs.push(std::slice::from_raw_parts(
            ptr as *const u8,
            arg_meta.size as usize,
        ));
    }
    f(&heap_refs)
}

unsafe fn extract_packed_kernargs(
    meta: &KernelMetadata,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Result<Vec<u8>, CUresult> {
    with_borrowed_launch_arg_slices(meta, kernel_params, extra, |refs| {
        pack_kernargs(meta, refs).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuInit(flags: c_uint) -> CUresult {
    ffi_try(|| {
        if flags != 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        if g.runtime.is_none() {
            let rt = Arc::new(Runtime::new().map_err(map_runtime_err)?);
            g.runtime = Some(rt);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDriverGetVersion(driverVersion: *mut c_int) -> CUresult {
    ffi_try(|| {
        if driverVersion.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *driverVersion = CUDA_DRIVER_VERSION;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    ffi_try(|| {
        if count.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        unsafe {
            *count = rt.devices().len() as c_int;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
    ffi_try(|| {
        if device.is_null() || ordinal < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (ordinal as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *device = ordinal;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if name.is_null() || len <= 0 || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let bytes = info.name.as_bytes();
        let copy_len = bytes.len().min((len as usize) - 1);
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), name as *mut u8, copy_len);
            *name.add(copy_len) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if bytes.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        unsafe {
            *bytes = info.vram_bytes as usize;
        }
        Ok(())
    })
}

pub(crate) fn isa_hw_metrics(isa: IsaTarget) -> (c_int, c_int, c_int, c_int) {
    // Returns (core_clock_khz, mem_clock_khz, bus_width_bits, l2_cache_bytes).
    match isa {
        IsaTarget::Gfx950 => (2_200_000, 1_600_000, 8192, 256 * 1024 * 1024),
        IsaTarget::Gfx942 => (2_100_000, 1_300_000, 8192, 256 * 1024 * 1024),
        IsaTarget::Gfx90a | IsaTarget::Gfx908 => (1_700_000, 1_600_000, 4096, 8 * 1024 * 1024),
        IsaTarget::Gfx1201 => (2_970_000, 2_500_000, 256, 64 * 1024 * 1024),
        IsaTarget::Gfx1200 => (3_130_000, 2_518_000, 128, 32 * 1024 * 1024),
        IsaTarget::Gfx1151 => (2_900_000, 4_000_000, 256, 32 * 1024 * 1024),
        IsaTarget::Gfx1150 => (2_900_000, 3_750_000, 128, 8 * 1024 * 1024),
        IsaTarget::Gfx1100 => (2_500_000, 2_500_000, 384, 96 * 1024 * 1024),
        IsaTarget::Gfx1101 => (2_430_000, 2_438_000, 256, 64 * 1024 * 1024),
        IsaTarget::Gfx1102 => (2_655_000, 2_250_000, 128, 32 * 1024 * 1024),
        IsaTarget::Gfx1103 => (2_700_000, 2_800_000, 128, 4 * 1024 * 1024),
        IsaTarget::Gfx1030 => (2_250_000, 2_000_000, 256, 128 * 1024 * 1024),
    }
}

#[no_mangle]
pub extern "C" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pi.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let (core_khz, mem_khz, bus_bits, l2_bytes) = isa_hw_metrics(info.isa);
        let lds = info.features.lds_bytes_per_cu as c_int;
        let unified = c_int::from(info.features.unified_memory);
        let val = match attrib {
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => 64,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => 2_147_483_647,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => 65_535,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => 65_535,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => lds,
            CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY => 65_536,
            CU_DEVICE_ATTRIBUTE_WARP_SIZE => cuda_warp_size(info),
            CU_DEVICE_ATTRIBUTE_MAX_PITCH => 2_147_483_647,
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK => 65_536,
            CU_DEVICE_ATTRIBUTE_CLOCK_RATE => core_khz,
            CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT => 512,
            CU_DEVICE_ATTRIBUTE_GPU_OVERLAP => 1,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => info.features.compute_units as c_int,
            CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT => 0,
            CU_DEVICE_ATTRIBUTE_INTEGRATED => unified,
            CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_MODE => 0,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS => 1,
            CU_DEVICE_ATTRIBUTE_ECC_ENABLED => 0,
            CU_DEVICE_ATTRIBUTE_PCI_BUS_ID => 0,
            CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID => dev,
            CU_DEVICE_ATTRIBUTE_TCC_DRIVER => 0,
            CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE => mem_khz,
            CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH => bus_bits,
            CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => l2_bytes,
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR => 2048,
            CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT => 2,
            CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING => 1,
            CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID => 0,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => 8,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => 0,
            CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => lds,
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR => 65_536,
            CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY => 1,
            CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD => 0,
            CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID => 0,
            CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO => 2,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS => unified,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM => 1,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => lds,
            CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES => 0,
            CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES => unified,
            CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST => unified,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED => {
                c_int::from(std::env::var("AMDA_DISABLE_VMM").as_deref() != Ok("1"))
            }
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR => 32,
            CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE => 0,
            CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE => 0,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => 0,
            CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED => 0,
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        unsafe {
            *pi = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGetErrorName(error: CUresult, pStr: *mut *const c_char) -> CUresult {
    ffi_try(|| {
        if pStr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let name: &'static [u8] = match error {
            CUresult::CUDA_SUCCESS => b"CUDA_SUCCESS\0",
            CUresult::CUDA_ERROR_INVALID_VALUE => b"CUDA_ERROR_INVALID_VALUE\0",
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => b"CUDA_ERROR_OUT_OF_MEMORY\0",
            CUresult::CUDA_ERROR_NOT_INITIALIZED => b"CUDA_ERROR_NOT_INITIALIZED\0",
            CUresult::CUDA_ERROR_INVALID_IMAGE => b"CUDA_ERROR_INVALID_IMAGE\0",
            CUresult::CUDA_ERROR_INVALID_CONTEXT => b"CUDA_ERROR_INVALID_CONTEXT\0",
            CUresult::CUDA_ERROR_INVALID_HANDLE => b"CUDA_ERROR_INVALID_HANDLE\0",
            CUresult::CUDA_ERROR_NOT_FOUND => b"CUDA_ERROR_NOT_FOUND\0",
            CUresult::CUDA_ERROR_NOT_READY => b"CUDA_ERROR_NOT_READY\0",
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                b"CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED\0"
            }
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => {
                b"CUDA_ERROR_PEER_ACCESS_NOT_ENABLED\0"
            }
            CUresult::CUDA_ERROR_LAUNCH_FAILED => b"CUDA_ERROR_LAUNCH_FAILED\0",
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
                b"CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED\0"
            }
            CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
                b"CUDA_ERROR_STREAM_CAPTURE_INVALIDATED\0"
            }
            CUresult::CUDA_ERROR_UNKNOWN => b"CUDA_ERROR_UNKNOWN\0",
        };
        unsafe {
            *pStr = name.as_ptr() as *const c_char;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGetErrorString(error: CUresult, pStr: *mut *const c_char) -> CUresult {
    ffi_try(|| {
        if pStr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let desc: &'static [u8] = match error {
            CUresult::CUDA_SUCCESS => b"no error\0",
            CUresult::CUDA_ERROR_INVALID_VALUE => b"invalid argument\0",
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => b"out of memory\0",
            CUresult::CUDA_ERROR_NOT_INITIALIZED => b"initialization error\0",
            CUresult::CUDA_ERROR_INVALID_IMAGE => b"device kernel image is invalid\0",
            CUresult::CUDA_ERROR_INVALID_CONTEXT => b"invalid device context\0",
            CUresult::CUDA_ERROR_INVALID_HANDLE => b"invalid resource handle\0",
            CUresult::CUDA_ERROR_NOT_FOUND => b"named symbol not found\0",
            CUresult::CUDA_ERROR_NOT_READY => b"device not ready\0",
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                b"peer access is already enabled\0"
            }
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => {
                b"peer access has not been enabled\0"
            }
            CUresult::CUDA_ERROR_LAUNCH_FAILED => b"unspecified launch failure\0",
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
                b"operation not permitted when stream is capturing\0"
            }
            CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
                b"operation failed due to a previous error during capture\0"
            }
            CUresult::CUDA_ERROR_UNKNOWN => b"unknown error\0",
        };
        unsafe {
            *pStr = desc.as_ptr() as *const c_char;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetProperties(prop: *mut CUdevprop, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if prop.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let info = get_device_info(dev as usize)?;
        let (core_khz, _, _, _) = isa_hw_metrics(info.isa);
        let out = CUdevprop {
            maxThreadsPerBlock: 1024,
            maxThreadsDim: [1024, 1024, 64],
            maxGridSize: [2_147_483_647, 65_535, 65_535],
            sharedMemPerBlock: info.features.lds_bytes_per_cu as c_int,
            totalConstantMemory: 65_536,
            SIMDWidth: info.isa.native_wave_size() as c_int,
            memPitch: 2_147_483_647,
            regsPerBlock: 65_536,
            clockRate: core_khz,
            textureAlign: 512,
        };
        unsafe {
            *prop = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetPCIBusId(
    pciBusId: *mut c_char,
    len: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pciBusId.is_null() || len <= 0 || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (dev as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let formatted = format_pci_bus_id(dev as usize);
        let bytes = formatted.as_bytes();
        if (len as usize) <= bytes.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pciBusId as *mut u8, bytes.len());
            *pciBusId.add(bytes.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetByPCIBusId(dev: *mut CUdevice, pciBusId: *const c_char) -> CUresult {
    ffi_try(|| {
        if dev.is_null() || pciBusId.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let s = unsafe {
            CStr::from_ptr(pciBusId)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let ord = parse_pci_bus_id_ordinal(s, rt.devices().len())
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        unsafe {
            *dev = ord as CUdevice;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetUuid(uuid: *mut CUuuid, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if uuid.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let info = get_device_info(dev as usize)?;
        let mut out = CUuuid::default();
        let isa_str = info.isa.to_string();
        for (i, &b) in isa_str.as_bytes().iter().take(12).enumerate() {
            out.bytes[i] = b as c_char;
        }
        out.bytes[15] = (dev as u8) as c_char;
        unsafe {
            *uuid = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetUuid_v2(uuid: *mut CUuuid, dev: CUdevice) -> CUresult {
    cuDeviceGetUuid(uuid, dev)
}

#[no_mangle]
pub extern "C" fn cuCtxCreate_v2(
    pctx: *mut CUcontext,
    _flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let ctx = rt.create_context(dev as usize).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.contexts.insert(id, ctx);
        push_ctx_id(id);
        unsafe {
            *pctx = id as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let id = ctx as usize;
        flush_deferred_context(id, true)?;
        let mut g = global().lock().expect("global lock");
        if g.contexts.remove(&id).is_none() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let primary_devs: Vec<usize> = g
            .primary_contexts
            .iter()
            .filter_map(|(&dev, &cid)| (cid == id).then_some(dev))
            .collect();
        for dev in primary_devs {
            g.primary_contexts.remove(&dev);
            g.primary_ctx_refcounts.remove(&dev);
        }
        remove_ctx_from_stack(id);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxPushCurrent_v2(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let id = ctx as usize;
        let g = global().lock().expect("global lock");
        if !g.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        push_ctx_id(id);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxPopCurrent_v2(pctx: *mut CUcontext) -> CUresult {
    ffi_try(|| {
        if !pctx.is_null() {
            unsafe {
                *pctx = core::ptr::null_mut();
            }
        }
        let Some(id) = pop_ctx_id() else {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        };
        if !pctx.is_null() {
            unsafe {
                *pctx = id as CUcontext;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            set_current_ctx_id(None);
            return Ok(());
        }
        let id = ctx as usize;
        let g = global().lock().expect("global lock");
        if !g.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        set_current_ctx_id(Some(id));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *pctx = current_ctx_id().unwrap_or(0) as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult {
    ffi_try(|| {
        if device.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        unsafe {
            *device = ctx.device_index() as CUdevice;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetApiVersion(ctx: CUcontext, version: *mut c_uint) -> CUresult {
    ffi_try(|| {
        if version.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if ctx.is_null() {
            let _ = current_context()?;
        } else {
            let g = global().lock().expect("global lock");
            if !g.contexts.contains_key(&(ctx as usize)) {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
        }
        unsafe {
            *version = CUDA_CONTEXT_API_VERSION;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetStreamPriorityRange(
    leastPriority: *mut c_int,
    greatestPriority: *mut c_int,
) -> CUresult {
    ffi_try(|| {
        let _ = current_context()?;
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
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetLimit(limit: c_int, value: usize) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        set_device_limit_for(ctx.device_index(), limit, value)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetLimit(pvalue: *mut usize, limit: c_int) -> CUresult {
    ffi_try(|| {
        if pvalue.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let val = get_device_limit_for(ctx.device_index(), limit)?;
        unsafe {
            *pvalue = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetCacheConfig(config: c_int) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        set_device_cache_config_for(ctx.device_index(), config)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetCacheConfig(pconfig: *mut c_int) -> CUresult {
    ffi_try(|| {
        if pconfig.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let cfg = get_device_cache_config_for(ctx.device_index());
        unsafe {
            *pconfig = cfg;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dev_idx = dev as usize;
        let rt = get_runtime()?;
        if dev_idx >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let ctx_id = if let Some(&existing) = g.primary_contexts.get(&dev_idx) {
            if g.contexts.contains_key(&existing) {
                let rc = g.primary_ctx_refcounts.entry(dev_idx).or_insert(0);
                *rc += 1;
                existing
            } else {
                let ctx = rt.create_context(dev_idx).map_err(map_runtime_err)?;
                let id = g.alloc_handle();
                g.contexts.insert(id, ctx);
                g.primary_contexts.insert(dev_idx, id);
                g.primary_ctx_refcounts.insert(dev_idx, 1);
                id
            }
        } else {
            let ctx = rt.create_context(dev_idx).map_err(map_runtime_err)?;
            let id = g.alloc_handle();
            g.contexts.insert(id, ctx);
            g.primary_contexts.insert(dev_idx, id);
            g.primary_ctx_refcounts.insert(dev_idx, 1);
            id
        };
        unsafe {
            *pctx = ctx_id as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dev_idx = dev as usize;
        let rt = get_runtime()?;
        if dev_idx >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        if g.primary_ctx_refcounts.get(&dev_idx) == Some(&1) {
            if let Some(&id) = g.primary_contexts.get(&dev_idx) {
                drop(g);
                flush_deferred_context(id, true)?;
                g = global().lock().expect("global lock");
            }
        }
        let Some(rc) = g.primary_ctx_refcounts.get_mut(&dev_idx) else {
            return Ok(());
        };
        *rc = rc.saturating_sub(1);
        if *rc == 0 {
            g.primary_ctx_refcounts.remove(&dev_idx);
            if let Some(ctx_id) = g.primary_contexts.remove(&dev_idx) {
                g.contexts.remove(&ctx_id);
                remove_ctx_from_stack(ctx_id);
            }
        }
        Ok(())
    })
}

pub(crate) fn invalidate_device_captures(dev: usize) -> bool {
    let global_mode = crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL as c_uint;
    let mut g = global().lock().expect("global lock");
    let dev_ctx_ids: Vec<usize> = g
        .contexts
        .iter()
        .filter_map(|(&cid, ctx)| (ctx.device_index() == dev).then_some(cid))
        .collect();
    let mut invalidated_any = false;
    for (&cid, cap) in g.default_stream_captures.iter_mut() {
        if dev_ctx_ids.contains(&cid) || cap.mode == global_mode {
            cap.invalidated = true;
            invalidated_any = true;
        }
    }
    for st in g.streams.values_mut() {
        let on_dev = dev_ctx_ids.contains(&st.ctx_id);
        if let Some(cap) = st.capture.as_mut() {
            if on_dev || cap.mode == global_mode {
                cap.invalidated = true;
                invalidated_any = true;
            }
        }
    }
    invalidated_any
}

#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> CUresult {
    ffi_try(|| {
        flush_all_deferred_streams()?;
        let (ctx_id, ctx) = current_context()?;
        let global_mode =
            crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL as c_uint;
        {
            let mut g = global().lock().expect("global lock");
            let mut blocked = false;
            if let Some(cap) = g.default_stream_captures.get_mut(&ctx_id) {
                cap.invalidated = true;
                blocked = true;
            }
            for (&cid, cap) in g.default_stream_captures.iter_mut() {
                if cid != ctx_id && cap.mode == global_mode {
                    cap.invalidated = true;
                    blocked = true;
                }
            }
            for st in g.streams.values_mut() {
                if let Some(cap) = st.capture.as_mut() {
                    if st.ctx_id == ctx_id || cap.mode == global_mode {
                        cap.invalidated = true;
                        blocked = true;
                    }
                }
            }
            if blocked {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
        }
        ctx.synchronize().map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
    ffi_try(|| {
        if free.is_null() || total.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let total_bytes = ctx.device_info().vram_bytes as usize;
        let stats = ctx.memory_stats();
        let used = stats.active_bytes.saturating_add(stats.pooled_bytes);
        unsafe {
            *total = total_bytes;
            *free = total_bytes.saturating_sub(used);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() || bytesize == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = ctx.alloc(bytesize).map_err(map_runtime_err)?;
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    ffi_try(|| {
        if dptr == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        let (_, ctx) = current_context()?;
        if let Some(managed_res) = crate::runtime::try_free_managed_zero_copy(&ctx, dptr) {
            return managed_res;
        }
        ctx.free(dptr).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocManaged(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = crate::runtime::alloc_managed_zero_copy(&ctx, bytesize, flags)?;
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostAlloc(
    pp: *mut *mut c_void,
    bytesize: usize,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if pp.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = crate::runtime::host_alloc_zero_copy(Some(&ctx), bytesize, Flags)?;
        unsafe {
            *pp = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocHost_v2(pp: *mut *mut c_void, bytesize: usize) -> CUresult {
    cuMemHostAlloc(pp, bytesize, 0)
}

#[no_mangle]
pub extern "C" fn cuMemFreeHost(p: *mut c_void) -> CUresult {
    ffi_try(|| {
        if p.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        crate::runtime::host_free_zero_copy(p)
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostRegister_v2(
    p: *mut c_void,
    bytesize: usize,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        crate::runtime::host_register_zero_copy(&ctx, p, bytesize, Flags)
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostUnregister(p: *mut c_void) -> CUresult {
    ffi_try(|| crate::runtime::host_unregister_zero_copy(p))
}

#[no_mangle]
pub extern "C" fn cuMemHostGetDevicePointer_v2(
    pdptr: *mut CUdeviceptr,
    p: *mut c_void,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if pdptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dptr = crate::runtime::host_get_device_pointer_zero_copy(&ctx, p, Flags)?;
        unsafe {
            *pdptr = dptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocAsync(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() || bytesize == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx, is_capturing) = if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            let g = global().lock().expect("global lock");
            let capturing = match g.default_stream_captures.get(&ctx_id) {
                Some(cap) if cap.invalidated => {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                Some(_) => true,
                None => false,
            };
            (ctx_id, ctx, capturing)
        } else {
            let g = global().lock().expect("global lock");
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&st.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let capturing = match st.capture.as_ref() {
                Some(cap) if cap.invalidated => {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                Some(_) => true,
                None => false,
            };
            (st.ctx_id, ctx, capturing)
        };

        let ptr = ctx.alloc(bytesize).map_err(map_runtime_err)?;
        if is_capturing {
            let mut g = global().lock().expect("global lock");
            let cap_opt = if is_default_stream(hStream) {
                g.default_stream_captures.get_mut(&ctx_id)
            } else {
                g.streams
                    .get_mut(&(hStream as usize))
                    .and_then(|st| st.capture.as_mut())
            };
            match cap_opt {
                Some(cap) if !cap.invalidated => {
                    cap.captured_allocs.push((ptr, bytesize));
                }
                Some(_) => {
                    drop(g);
                    let _ = ctx.free(ptr);
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                None => {
                    drop(g);
                    let _ = ctx.free(ptr);
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
        }
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemFreeAsync(dptr: CUdeviceptr, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let (ctx_for_capture, valid_ptr_for_capture) = if dptr != 0 {
            let ctx = if is_default_stream(hStream) {
                current_context()?.1
            } else {
                let g = global().lock().expect("global lock");
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                g.contexts
                    .get(&st.ctx_id)
                    .cloned()
                    .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            };
            let ok = ctx.contains_device_ptr(dptr).is_some() && !ctx.vmm().contains_va(dptr);
            (Some(ctx), ok)
        } else {
            (None, true)
        };

        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if dptr == 0 {
                return Ok(());
            }
            if !valid_ptr_for_capture {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            cap.deferred_frees.insert(dptr);
            Ok(())
        })?;

        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if dptr == 0 {
            return Ok(());
        }
        let target_ctx = ctx_for_capture.as_ref().unwrap_or(&ctx);
        target_ctx.free(dptr).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD8_v2(dstDevice: CUdeviceptr, uc: u8, N: usize) -> CUresult {
    ffi_try(|| {
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        flush_deferred_stream(core::ptr::null_mut())?;
        ctx.memset_d8(dstDevice, uc, N).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD32_v2(dstDevice: CUdeviceptr, ui: c_uint, N: usize) -> CUresult {
    ffi_try(|| {
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        flush_deferred_stream(core::ptr::null_mut())?;
        ctx.memset_d32(dstDevice, ui, N).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyHtoD_v2(
    dstDevice: CUdeviceptr,
    srcHost: *const c_void,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstDevice == 0 || srcHost.is_null() || byteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let src = unsafe { std::slice::from_raw_parts(srcHost as *const u8, byteCount) };
        ctx.copy_htod(dstDevice, src).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoH_v2(
    dstHost: *mut c_void,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstHost.is_null() || srcDevice == 0 || byteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dst = unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, byteCount) };
        ctx.copy_dtoh(dst, srcDevice).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoD_v2(
    dstDevice: CUdeviceptr,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        ctx.copy_dtod(dstDevice, srcDevice, byteCount)
            .map_err(map_runtime_err)
    })
}

fn try_capture_stream_op<F>(
    hStream: CUstream,
    record_fn: F,
) -> Result<Option<Arc<Context>>, CUresult>
where
    F: FnOnce(&mut ActiveStreamCapture) -> Result<(), CUresult>,
{
    if is_default_stream(hStream) {
        let (ctx_id, ctx) = current_context()?;
        let mut g = global().lock().expect("global lock");
        if let Some(cap) = g.default_stream_captures.get_mut(&ctx_id) {
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            record_fn(cap)?;
            return Ok(None);
        }
        Ok(Some(ctx))
    } else {
        let st_key = hStream as usize;
        let mut g = global().lock().expect("global lock");
        let ctx_id = g
            .streams
            .get(&st_key)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .ctx_id;
        let ctx = g
            .contexts
            .get(&ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        if let Some(st) = g.streams.get_mut(&st_key) {
            if let Some(cap) = st.capture.as_mut() {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                record_fn(cap)?;
                return Ok(None);
            }
        }
        Ok(Some(ctx))
    }
}

#[no_mangle]
pub extern "C" fn cuMemsetD8Async(
    dstDevice: CUdeviceptr,
    uc: u8,
    N: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if N == 0 {
                return Ok(());
            }
            if dstDevice == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memset_d8_node(dstDevice, uc, N, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.memset_d8_on_stream(dstDevice, uc, N, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD32Async(
    dstDevice: CUdeviceptr,
    ui: c_uint,
    N: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let _ = N
            .checked_mul(4)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if N == 0 {
                return Ok(());
            }
            if dstDevice == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memset_d32_node(dstDevice, ui, N, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.memset_d32_on_stream(dstDevice, ui, N, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyHtoDAsync_v2(
    dstDevice: CUdeviceptr,
    srcHost: *const c_void,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstDevice == 0 || srcHost.is_null() || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memcpy_htod_live_node(dstDevice, srcHost as usize, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcHost.is_null() || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let src = unsafe { std::slice::from_raw_parts(srcHost as *const u8, ByteCount) };
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.copy_htod_on_stream(dstDevice, src, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoHAsync_v2(
    dstHost: *mut c_void,
    srcDevice: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstHost.is_null() || srcDevice == 0 || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memcpy_dtoh_node(dstHost as usize, srcDevice, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstHost.is_null() || srcDevice == 0 || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, ByteCount) };
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.copy_dtoh_on_stream(dst, srcDevice, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoDAsync_v2(
    dstDevice: CUdeviceptr,
    srcDevice: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstDevice == 0 || srcDevice == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memcpy_dtod_node(dstDevice, srcDevice, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.copy_dtod_on_stream(dstDevice, srcDevice, ByteCount, stream)
            .map_err(map_runtime_err)
    })
}

pub(crate) fn cuMemcpyHtoHAsync_internal(
    dstHost: *mut c_void,
    srcHost: *const c_void,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstHost.is_null() || srcHost.is_null() || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps: Vec<usize> = cap.last_node.into_iter().collect();
            let node_idx = cap
                .graph
                .add_memcpy_htoh_node(dstHost as usize, srcHost as usize, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstHost.is_null() || srcHost.is_null() || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        ctx.flush_dirty_queues().map_err(map_runtime_err)?;
        let dst_addr = dstHost as usize;
        let src_addr = srcHost as usize;
        if dst_addr.abs_diff(src_addr) >= ByteCount {
            let src_slice = unsafe { std::slice::from_raw_parts(srcHost as *const u8, ByteCount) };
            let dst_slice =
                unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, ByteCount) };
            dst_slice.copy_from_slice(src_slice);
        } else if dst_addr != src_addr {
            unsafe {
                core::ptr::copy(srcHost as *const u8, dstHost as *mut u8, ByteCount);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyAsync(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    let dst_dev = is_device_ptr(dst).is_some();
    let src_dev = is_device_ptr(src).is_some();
    match (dst_dev, src_dev) {
        (true, true) => cuMemcpyDtoDAsync_v2(dst, src, ByteCount, hStream),
        (true, false) => cuMemcpyHtoDAsync_v2(dst, src as *const c_void, ByteCount, hStream),
        (false, true) => cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, ByteCount, hStream),
        (false, false) => {
            cuMemcpyHtoHAsync_internal(dst as *mut c_void, src as *const c_void, ByteCount, hStream)
        }
    }
}

// ============================================================================
// Virtual Memory Management (VMM) Driver Entry Points
// ============================================================================

fn vmm_context_for_reserve() -> Result<Arc<Context>, CUresult> {
    if let Ok((_, ctx)) = current_context() {
        Ok(ctx)
    } else {
        let _ = get_runtime()?;
        ensure_initialized_and_context(0)
    }
}

fn vmm_context_for_device(dev: usize) -> Result<Arc<Context>, CUresult> {
    if let Ok((_, ctx)) = current_context() {
        if ctx.device_index() == dev {
            return Ok(ctx);
        }
    }
    let _ = get_runtime()?;
    ensure_initialized_and_context(dev)
}

fn vmm_context_for_va(va: u64) -> Result<Arc<Context>, CUresult> {
    if va == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    {
        let g = global().lock().expect("global lock");
        for ctx in g.contexts.values() {
            if ctx.vmm().contains_va(va) {
                return Ok(Arc::clone(ctx));
            }
        }
    }
    let _ = get_runtime()?;
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

fn vmm_context_for_handle(handle: u64) -> Result<Arc<Context>, CUresult> {
    if handle == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    {
        let g = global().lock().expect("global lock");
        for ctx in g.contexts.values() {
            if ctx.vmm().contains_physical_handle(handle) {
                return Ok(Arc::clone(ctx));
            }
        }
    }
    let _ = get_runtime()?;
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

#[no_mangle]
pub extern "C" fn cuMemGetAllocationGranularity(
    granularity: *mut usize,
    prop: *const CUmemAllocationProp,
    option: CUmemAllocationGranularity_flags,
) -> CUresult {
    ffi_try(|| {
        if granularity.is_null() || prop.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if !matches!(
            option,
            CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM
                | CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        ) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = unsafe { &*prop };
        if p.type_ != CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED
            || p.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
            || p.location.id < 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (p.location.id as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *granularity = VMM_GRANULARITY;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAddressReserve(
    ptr: *mut CUdeviceptr,
    size: usize,
    alignment: usize,
    _addr: CUdeviceptr,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if ptr.is_null() || flags != 0 || size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if alignment != 0 && !alignment.is_power_of_two() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_reserve()?;
        let va = ctx
            .vmm_address_reserve(size, alignment)
            .map_err(map_runtime_err)?;
        unsafe {
            *ptr = va;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAddressFree(ptr: CUdeviceptr, size: usize) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_address_free(ptr, size).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemCreate(
    handle: *mut CUmemGenericAllocationHandle,
    size: usize,
    prop: *const CUmemAllocationProp,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if handle.is_null()
            || prop.is_null()
            || flags != 0
            || size == 0
            || !size.is_multiple_of(VMM_GRANULARITY)
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = unsafe { &*prop };
        if p.type_ != CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED
            || p.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
            || p.location.id < 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let dev = p.location.id as usize;
        if dev >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_device(dev)?;
        let h = ctx.vmm_create_physical(size).map_err(map_runtime_err)?;
        unsafe {
            *handle = h;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemRelease(handle: CUmemGenericAllocationHandle) -> CUresult {
    ffi_try(|| {
        let ctx = vmm_context_for_handle(handle)?;
        ctx.vmm_release_physical(handle).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemMap(
    ptr: CUdeviceptr,
    size: usize,
    offset: usize,
    handle: CUmemGenericAllocationHandle,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if flags != 0 || ptr == 0 || size == 0 || handle == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_map(ptr, size, offset, handle)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemUnmap(ptr: CUdeviceptr, size: usize) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_unmap(ptr, size).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemSetAccess(
    ptr: CUdeviceptr,
    size: usize,
    desc: *const CUmemAccessDesc,
    count: usize,
) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 || desc.is_null() || count == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let ctx = vmm_context_for_va(ptr)?;
        let descs = unsafe { std::slice::from_raw_parts(desc, count) };
        let mut prot = VmmAccessProt::None;
        for d in descs {
            if d.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
                || d.location.id < 0
                || (d.location.id as usize) >= rt.devices().len()
            {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            prot = match d.flags {
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE => VmmAccessProt::None,
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ => VmmAccessProt::Read,
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE => VmmAccessProt::ReadWrite,
                _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
            };
        }
        ctx.vmm_set_access(ptr, size, prot).map_err(map_runtime_err)
    })
}

fn pointer_get_attribute_impl(
    data: *mut c_void,
    attribute: c_int,
    ptr: CUdeviceptr,
) -> Result<(), CUresult> {
    if data.is_null() || ptr == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let dev_match = is_device_ptr(ptr);
    let pinned_host = dev_match.is_none() && crate::runtime::is_pinned_host_ptr(ptr as usize);
    if dev_match.is_none() && !pinned_host {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    unsafe {
        match attribute {
            CU_POINTER_ATTRIBUTE_CONTEXT => {
                let ctx_val = dev_match
                    .map(|(cid, _)| cid)
                    .or_else(current_ctx_id)
                    .unwrap_or(0);
                *(data as *mut usize) = ctx_val;
            }
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE => {
                *(data as *mut c_int) = if dev_match.is_some() {
                    CU_MEMORYTYPE_DEVICE
                } else {
                    CU_MEMORYTYPE_HOST
                };
            }
            CU_POINTER_ATTRIBUTE_DEVICE_POINTER => {
                *(data as *mut CUdeviceptr) = if dev_match.is_some() { ptr } else { 0 };
            }
            CU_POINTER_ATTRIBUTE_HOST_POINTER => {
                *(data as *mut usize) = if pinned_host { ptr as usize } else { 0 };
            }
            CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL => {
                *(data as *mut c_int) = dev_match
                    .map(|(_, dev)| dev as c_int)
                    .unwrap_or(-2); // CU_DEVICE_CPU
            }
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        }
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuPointerGetAttribute(
    data: *mut c_void,
    attribute: c_int,
    ptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| pointer_get_attribute_impl(data, attribute, ptr))
}

#[no_mangle]
pub extern "C" fn cuPointerGetAttributes(
    numAttributes: c_uint,
    attributes: *mut c_int,
    data: *mut *mut c_void,
    ptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| {
        if numAttributes == 0 {
            return Ok(());
        }
        if attributes.is_null() || data.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let n = numAttributes as usize;
        for i in 0..n {
            let attr = unsafe { *attributes.add(i) };
            let slot = unsafe { *data.add(i) };
            pointer_get_attribute_impl(slot, attr, ptr)?;
        }
        Ok(())
    })
}

pub(crate) fn load_module_from_slice(bytes: &[u8]) -> Result<CUmodule, CUresult> {
    let (ctx_id, ctx) = current_context()?;
    trace_log(
        "cuda-driver",
        &format!("cuModuleLoadData ctx=0x{ctx_id:x} bytes={}", bytes.len()),
    );
    let loaded = ctx.load_module(bytes).map_err(map_runtime_err)?;

    let mut g = global().lock().expect("global lock");
    let mod_id = g.alloc_handle();
    g.modules.insert(
        mod_id,
        StoredModule {
            ctx_id,
            module: Arc::new(loaded),
            func_handles: Vec::new(),
        },
    );
    Ok(mod_id as CUmodule)
}

#[no_mangle]
pub extern "C" fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult {
    ffi_try(|| {
        if module.is_null() || image.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let bytes = unsafe { read_module_image_bytes(image)? };
        let hmod = load_module_from_slice(bytes)?;
        unsafe {
            *module = hmod;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleLoadDataEx(
    module: *mut CUmodule,
    image: *const c_void,
    _numOptions: c_uint,
    _options: *mut c_void,
    _optionValues: *mut *mut c_void,
) -> CUresult {
    cuModuleLoadData(module, image)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLibraryLoadData(
    library: *mut CUlibrary,
    code: *const c_void,
    _jitOptions: *mut c_int,
    _jitOptionsValues: *mut *mut c_void,
    _numJitOptions: c_uint,
    _libraryOptions: *mut c_int,
    _libraryOptionValues: *mut *mut c_void,
    _numLibraryOptions: c_uint,
) -> CUresult {
    cuModuleLoadData(library, code)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLibraryLoadFromFile(
    library: *mut CUlibrary,
    fileName: *const c_char,
    _jitOptions: *mut c_int,
    _jitOptionsValues: *mut *mut c_void,
    _numJitOptions: c_uint,
    _libraryOptions: *mut c_int,
    _libraryOptionValues: *mut *mut c_void,
    _numLibraryOptions: c_uint,
) -> CUresult {
    ffi_try(|| {
        if library.is_null() || fileName.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let path = unsafe {
            CStr::from_ptr(fileName)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let bytes = std::fs::read(path).map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let hlib = load_module_from_slice(&bytes)?;
        unsafe {
            *library = hlib;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLibraryUnload(library: CUlibrary) -> CUresult {
    cuModuleUnload(library)
}

#[no_mangle]
pub extern "C" fn cuLibraryGetKernel(
    pKernel: *mut CUkernel,
    library: CUlibrary,
    name: *const c_char,
) -> CUresult {
    cuModuleGetFunction(pKernel, library, name)
}

#[no_mangle]
pub extern "C" fn cuKernelGetFunction(pFunc: *mut CUfunction, kernel: CUkernel) -> CUresult {
    ffi_try(|| {
        if pFunc.is_null() || kernel.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let kid = kernel as usize;
        let exists = {
            let g = global().lock().expect("global lock");
            g.functions.contains_key(&kid)
        };
        if !exists {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        unsafe {
            *pFunc = kernel;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLibraryGetModule(pMod: *mut CUmodule, library: CUlibrary) -> CUresult {
    ffi_try(|| {
        if pMod.is_null() || library.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let lid = library as usize;
        let exists = {
            let g = global().lock().expect("global lock");
            g.modules.contains_key(&lid)
        };
        if !exists {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        unsafe {
            *pMod = library;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleUnload(hmod: CUmodule) -> CUresult {
    ffi_try(|| {
        if hmod.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let mod_id = hmod as usize;
        let ctx_id = global()
            .lock()
            .expect("global lock")
            .modules
            .get(&mod_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .ctx_id;
        flush_deferred_context(ctx_id, false)?;
        let stored = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .modules
                .remove(&mod_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            for fid in &stored.func_handles {
                g.functions.remove(fid);
            }
            stored
        };

        let ctx = {
            let g = global().lock().expect("global lock");
            g.contexts.get(&stored.ctx_id).cloned()
        };
        if let Some(c) = ctx {
            if let Ok(owned_mod) = Arc::try_unwrap(stored.module) {
                c.unload_module(owned_mod).map_err(map_runtime_err)?;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleGetFunction(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    ffi_try(|| {
        if hfunc.is_null() || hmod.is_null() || name.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let kname = unsafe {
            CStr::from_ptr(name)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let mod_id = hmod as usize;
        let (ctx_id, ctx_opt, mod_arc) = {
            let g = global().lock().expect("global lock");
            let m = g
                .modules
                .get(&mod_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            (m.ctx_id, g.contexts.get(&m.ctx_id).cloned(), Arc::clone(&m.module))
        };
        if !mod_arc.is_function_compiled(kname) {
            if let Some(ctx) = &ctx_opt {
                if ctx.device_info().backend_name == "kfd" {
                    ctx.flush_dirty_queues().map_err(map_runtime_err)?;
                }
            }
        }
        let func = match mod_arc.get_function(kname) {
            Ok(f) => f,
            Err(e) => {
                amda_runtime::trace_log(
                    "cuda-driver",
                    &format!("cuModuleGetFunction FAILED kname={kname}: {e}"),
                );
                return Err(map_runtime_err(e));
            }
        };
        let mut g = global().lock().expect("global lock");
        if !g.modules.contains_key(&mod_id) {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let fid = g.alloc_handle();
        g.functions.insert(fid, StoredFunction { ctx_id, func });
        if let Some(m) = g.modules.get_mut(&mod_id) {
            m.func_handles.push(fid);
        }
        unsafe {
            *hfunc = fid as CUfunction;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLaunchKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ffi_try(|| {
        if f.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (ctx_id, ctx, func, stream, capturing) = {
            let g = global().lock().expect("global lock");
            let sf = g
                .functions
                .get(&(f as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&sf.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let (stream, capturing) = if is_default_stream(hStream) {
                (None, g.default_stream_captures.contains_key(&sf.ctx_id))
            } else {
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                if st.ctx_id != sf.ctx_id {
                    return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
                }
                (Some(st.stream), st.capture.is_some())
            };
            (sf.ctx_id, ctx, sf.func.clone(), stream, capturing)
        };

        if q4_cublas_fusion_enabled() && extra.is_null() {
            let skey = if is_default_stream(hStream) { ctx_id } else { hStream as usize };
            if func.name == "_Z21dequantize_block_q4_0I6__halfEvPKvPT_i" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_q4), Some(dst_f16), Some(nb_blocks)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i32_le(&packed, 16),
                ) {
                    if nb_blocks > 0 {
                        let state = deferred_entry(skey);
                        let mut state = state.lock().expect("deferred stream lock");
                        state.finish_replay()?;
                        let (prev_q4, prev_deq) = {
                            let entry = &mut state.pending;
                            (
                                entry.pending_q4_gemm.take(),
                                entry.pending_dequant.replace(PendingRawLaunch {
                                    func: f as usize,
                                    grid: [gridDimX, gridDimY, gridDimZ],
                                    block: [blockDimX, blockDimY, blockDimZ],
                                    shared_mem: sharedMemBytes,
                                    stream: hStream as usize,
                                    packed_kernargs: packed,
                                    src_ptr: src_q4,
                                    dst_ptr: dst_f16,
                                    elem_count: (nb_blocks as u64) * 32,
                                }),
                            )
                        };
                        if let Some(p) = prev_q4 {
                            replay_pending_q4_gemm(p)?;
                        }
                        if let Some(p) = prev_deq {
                            replay_pending_raw(p)?;
                        }
                        return Ok(());
                    }
                }
            } else if func.name == "_Z23convert_unary_cont_vec4If6__halfEvPKvPT0_l" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_f32), Some(dst_f16), Some(n_vec4)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i64_le(&packed, 16),
                ) {
                    if n_vec4 > 0 {
                        let state = deferred_entry(skey);
                        let mut state = state.lock().expect("deferred stream lock");
                        state.finish_replay()?;
                        let (prev_q4, prev_conv) = {
                            let entry = &mut state.pending;
                            (
                                entry.pending_q4_gemm.take(),
                                entry.pending_f32_to_f16.replace(PendingRawLaunch {
                                    func: f as usize,
                                    grid: [gridDimX, gridDimY, gridDimZ],
                                    block: [blockDimX, blockDimY, blockDimZ],
                                    shared_mem: sharedMemBytes,
                                    stream: hStream as usize,
                                    packed_kernargs: packed,
                                    src_ptr: src_f32,
                                    dst_ptr: dst_f16,
                                    elem_count: (n_vec4 as u64) * 4,
                                }),
                            )
                        };
                        if let Some(p) = prev_q4 {
                            replay_pending_q4_gemm(p)?;
                        }
                        if let Some(p) = prev_conv {
                            replay_pending_raw(p)?;
                        }
                        return Ok(());
                    }
                }
            } else if func.name == "_Z23convert_unary_cont_vec4I6__halffEvPKvPT0_l" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_f16), Some(dst_f32), Some(n_vec4)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i64_le(&packed, 16),
                ) {
                    if n_vec4 > 0 {
                        let n_elems = (n_vec4 as u64) * 4;
                        if let Some(state) = deferred_stream(skey) {
                            let mut state = state.lock().expect("deferred stream lock");
                            state.finish_replay()?;
                            let slot = &mut state.pending.pending_q4_gemm;
                            if slot.as_ref().is_some_and(|p| {
                                p.c_f16_ptr == src_f16 && p.c_elems == n_elems
                            }) {
                                let mut gemm = slot.take().expect("matched deferred GEMM");
                                gemm.kernargs[16..24].copy_from_slice(&dst_f32.to_le_bytes());
                                gemm.kernargs[56..60].copy_from_slice(&1u32.to_le_bytes());
                                return replay_pending_q4_gemm(gemm);
                            }
                        }
                    }
                }
                flush_deferred_stream(hStream)?;
            } else {
                flush_deferred_stream(hStream)?;
            }
        } else {
            flush_deferred_stream(hStream)?;
        }

        if capturing {
            let kernarg_bytes =
                unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
            if trace_enabled() {
                trace_log(
                    "cuda-driver",
                    &format!(
                        "cuLaunchKernel [captured] func={} grid=({gridDimX},{gridDimY},{gridDimZ}) block=({blockDimX},{blockDimY},{blockDimZ}) shared={sharedMemBytes}",
                        func.name
                    ),
                );
            }
            let mut g = global().lock().expect("global lock");
            let cap = if is_default_stream(hStream) {
                g.default_stream_captures.get_mut(&ctx_id)
            } else {
                g.streams
                    .get_mut(&(hStream as usize))
                    .and_then(|st| st.capture.as_mut())
            }
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            let deps: [usize; 1];
            let deps_slice: &[usize] = match cap.last_node {
                Some(prev) => {
                    deps = [prev];
                    &deps
                }
                None => &[],
            };
            let node_idx = cap
                .graph
                .add_kernel_node(
                    &func,
                    [gridDimX, gridDimY, gridDimZ],
                    [blockDimX, blockDimY, blockDimZ],
                    sharedMemBytes,
                    kernarg_bytes,
                    deps_slice,
                )
                .map_err(map_runtime_err)?;
            cap.last_node = Some(node_idx);
            return Ok(());
        }

        if trace_enabled() {
            trace_log(
                "cuda-driver",
                &format!(
                    "cuLaunchKernel func={} grid=({gridDimX},{gridDimY},{gridDimZ}) block=({blockDimX},{blockDimY},{blockDimZ}) shared={sharedMemBytes}",
                    func.name
                ),
            );
        }
        unsafe {
            with_borrowed_launch_arg_slices(&func.metadata, kernelParams, extra, |refs| {
                ctx.launch_kernel(
                    &func,
                    [gridDimX, gridDimY, gridDimZ],
                    [blockDimX, blockDimY, blockDimZ],
                    sharedMemBytes,
                    stream,
                    refs,
                )
                .map_err(map_runtime_err)
            })
        }
    })
}

#[no_mangle]
pub extern "C" fn cuStreamCreate(phStream: *mut CUstream, flags: c_uint) -> CUresult {
    cuStreamCreateWithPriority(phStream, flags, 0)
}

#[no_mangle]
pub extern "C" fn cuStreamCreateWithPriority(
    phStream: *mut CUstream,
    flags: c_uint,
    priority: c_int,
) -> CUresult {
    ffi_try(|| {
        if phStream.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx) = current_context()?;
        let stream = ctx.create_stream(flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.streams.insert(
            id,
            StoredStream {
                ctx_id,
                stream,
                priority,
                capture: None,
            },
        );
        unsafe {
            *phStream = id as CUstream;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamBeginCapture(
    hStream: CUstream,
    mode: crate::types::CUstreamCaptureMode,
) -> CUresult {
    cuStreamBeginCapture_v2(hStream, mode)
}

#[no_mangle]
pub extern "C" fn cuStreamBeginCapture_v2(
    hStream: CUstream,
    mode: crate::types::CUstreamCaptureMode,
) -> CUresult {
    ffi_try(|| {
        let mode_raw = mode as c_uint;
        if mode_raw > crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED as c_uint {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // Work issued before capture belongs to the live stream.
        flush_deferred_stream(hStream)?;
        let capture = ActiveStreamCapture {
            graph: ExecutionGraph::new(),
            last_node: None,
            mode: mode_raw,
            invalidated: false,
            captured_allocs: Vec::new(),
            deferred_frees: HashSet::new(),
        };
        if is_default_stream(hStream) {
            let (ctx_id, _) = current_context()?;
            let mut g = global().lock().expect("global lock");
            if g.default_stream_captures.contains_key(&ctx_id) {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            g.default_stream_captures.insert(ctx_id, capture);
        } else {
            let mut g = global().lock().expect("global lock");
            let st = g
                .streams
                .get_mut(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if st.capture.is_some() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            st.capture = Some(capture);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamEndCapture(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult {
    ffi_try(|| {
        if phGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // A query may invalidate capture while a Q4 launch is still deferred.
        // Finish invalidation and release the capture even if replay observes it.
        match flush_deferred_stream(hStream) {
            Ok(()) | Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED) => {}
            Err(e) => return Err(e),
        }
        let (ctx_id, ctx, mut cap) = if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            let mut g = global().lock().expect("global lock");
            let cap = g
                .default_stream_captures
                .remove(&ctx_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            (ctx_id, Some(ctx), cap)
        } else {
            let mut g = global().lock().expect("global lock");
            let st = g
                .streams
                .get_mut(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx_id = st.ctx_id;
            let cap = st.capture.take().ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            let ctx = g.contexts.get(&ctx_id).cloned();
            (ctx_id, ctx, cap)
        };
        let _ = cap.mode;
        if cap.invalidated {
            if let Some(c) = ctx {
                for (ptr, _) in cap.captured_allocs.drain(..) {
                    let _ = c.free(ptr);
                }
            }
            unsafe {
                *phGraph = core::ptr::null_mut();
            }
            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
        }
        if !cap.captured_allocs.is_empty() {
            let mut persistent_ptrs = Vec::new();
            for (ptr, size) in cap.captured_allocs.drain(..) {
                if cap.deferred_frees.contains(&ptr) {
                    if let Err(e) = cap.graph.add_transient_alloc(ptr, size) {
                        if let Some(c) = &ctx {
                            let _ = c.free(ptr);
                            for p in persistent_ptrs {
                                let _ = c.free(p);
                            }
                        }
                        return Err(map_runtime_err(e));
                    }
                    if let Some(c) = &ctx {
                        let _ = c.free(ptr);
                    }
                } else {
                    persistent_ptrs.push(ptr);
                }
            }
            if !persistent_ptrs.is_empty() {
                if let Some(c) = &ctx {
                    c.attach_captured_allocs(&mut cap.graph, persistent_ptrs);
                }
            }
        }
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graphs.insert(
            id,
            StoredGraph {
                ctx_id,
                graph: Arc::new(cap.graph),
            },
        );
        unsafe {
            *phGraph = id as CUgraph;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamIsCapturing(
    hStream: CUstream,
    captureStatus: *mut crate::types::CUstreamCaptureStatus,
) -> CUresult {
    ffi_try(|| {
        if captureStatus.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let status = if is_default_stream(hStream) {
            let (ctx_id, _) = current_context()?;
            let g = global().lock().expect("global lock");
            match g.default_stream_captures.get(&ctx_id) {
                None => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                Some(cap) if cap.invalidated => {
                    crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED
                }
                Some(_) => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
            }
        } else {
            let g = global().lock().expect("global lock");
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            match st.capture.as_ref() {
                None => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                Some(cap) if cap.invalidated => {
                    crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED
                }
                Some(_) => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
            }
        };
        unsafe {
            *captureStatus = status;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamDestroy_v2(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hStream.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let id = hStream as usize;
        flush_deferred_stream(hStream)?;
        deferred_fusion_map().lock().expect("deferred fusion lock").remove(&id);
        let (mut stored, ctx) = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .streams
                .remove(&id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx)
        };
        if let Some(c) = ctx {
            if let Some(mut cap) = stored.capture.take() {
                for (ptr, _) in cap.captured_allocs.drain(..) {
                    let _ = c.free(ptr);
                }
            }
            c.destroy_stream(stored.stream).map_err(map_runtime_err)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamSynchronize(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            {
                let mut g = global().lock().expect("global lock");
                if let Some(cap) = g.default_stream_captures.get_mut(&ctx_id) {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
            }
            return ctx.synchronize().map_err(map_runtime_err);
        }
        let (ctx, stream) = {
            let mut g = global().lock().expect("global lock");
            let st = g
                .streams
                .get_mut(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if let Some(cap) = st.capture.as_mut() {
                cap.invalidated = true;
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
            let ctx_id = st.ctx_id;
            let stream = st.stream;
            let ctx = g
                .contexts
                .get(&ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (ctx, stream)
        };
        ctx.synchronize_stream(stream).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuStreamWaitEvent(
    hStream: CUstream,
    hEvent: CUevent,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if flags != 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let g = global().lock().expect("global lock");
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let (ctx, stream) = if is_default_stream(hStream) {
            if let Some(cap) = g.default_stream_captures.get(&ev.ctx_id) {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                return Ok(());
            }
            let ctx = g
                .contexts
                .get(&ev.ctx_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (ctx, None)
        } else {
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if let Some(cap) = st.capture.as_ref() {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                return Ok(());
            }
            let ctx = g
                .contexts
                .get(&st.ctx_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (ctx, Some(st.stream))
        };
        ctx.stream_wait_event(stream, &ev.event)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventCreate(phEvent: *mut CUevent, flags: c_uint) -> CUresult {
    ffi_try(|| {
        if phEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if (flags & !0x7) != 0 || ((flags & 0x4) != 0 && (flags & 0x2) == 0) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx) = current_context()?;
        let event = ctx.create_event(flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.events.insert(id, StoredEvent { ctx_id, event });
        unsafe {
            *phEvent = id as CUevent;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuEventDestroy_v2(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let id = hEvent as usize;
        let (stored, ctx) = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .events
                .remove(&id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx)
        };
        if let Some(c) = ctx {
            c.destroy_event(stored.event).map_err(map_runtime_err)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuEventRecord(hEvent: CUevent, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let g = global().lock().expect("global lock");
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&ev.ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let stream = if is_default_stream(hStream) {
            if let Some(cap) = g.default_stream_captures.get(&ev.ctx_id) {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                ev.event.record_captured_noop();
                return Ok(());
            }
            None
        } else {
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if let Some(cap) = st.capture.as_ref() {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                ev.event.record_captured_noop();
                return Ok(());
            }
            Some(st.stream)
        };
        ctx.record_event(&ev.event, stream).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventSynchronize(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let g = global().lock().expect("global lock");
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&ev.ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        ctx.synchronize_event(&ev.event).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventQuery(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let g = global().lock().expect("global lock");
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&ev.ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ready = ctx.query_event(&ev.event).map_err(map_runtime_err)?;
        if ready {
            Ok(())
        } else {
            Err(CUresult::CUDA_ERROR_NOT_READY)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuEventElapsedTime(
    pMilliseconds: *mut f32,
    hStart: CUevent,
    hEnd: CUevent,
) -> CUresult {
    ffi_try(|| {
        if pMilliseconds.is_null() || hStart.is_null() || hEnd.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let g = global().lock().expect("global lock");
        let start = g
            .events
            .get(&(hStart as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let end = g
            .events
            .get(&(hEnd as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if start.ctx_id != end.ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let ctx = g
            .contexts
            .get(&start.ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ms = ctx
            .event_elapsed_ms(&start.event, &end.event)
            .map_err(map_runtime_err)?;
        unsafe {
            *pMilliseconds = ms;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphCreate(phGraph: *mut CUgraph, _flags: c_uint) -> CUresult {
    ffi_try(|| {
        if phGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, _) = current_context()?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graphs.insert(
            id,
            StoredGraph {
                ctx_id,
                graph: Arc::new(ExecutionGraph::new()),
            },
        );
        unsafe {
            *phGraph = id as CUgraph;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphAddKernelNode(
    phGraphNode: *mut CUgraphNode,
    hGraph: CUgraph,
    dependencies: *const CUgraphNode,
    numDependencies: usize,
    nodeParams: *const CudaKernelNodeParams,
) -> CUresult {
    ffi_try(|| {
        if phGraphNode.is_null() || hGraph.is_null() || nodeParams.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let params = unsafe { &*nodeParams };
        if params.func.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }

        let mut deps = Vec::with_capacity(numDependencies);
        if numDependencies > 0 {
            if dependencies.is_null() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let raw_deps = unsafe { std::slice::from_raw_parts(dependencies, numDependencies) };
            for &d in raw_deps {
                // Node handles encode `((graph_id & 0xFFFF_FFFF) << 32) | (node_idx + 1)`
                // (or legacy `node_idx + 1` in the low 32 bits).
                let raw_low = (d as usize) & 0xFFFF_FFFF;
                let idx = raw_low
                    .checked_sub(1)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                deps.push(idx);
            }
        }

        let mut g = global().lock().expect("global lock");
        let func = g
            .functions
            .get(&(params.func as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .func
            .clone();

        let kernarg_bytes =
            unsafe { extract_packed_kernargs(&func.metadata, params.kernel_params, params.extra)? };

        let graph_id = hGraph as usize;
        let sg = g
            .graphs
            .get_mut(&graph_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let node_idx = Arc::make_mut(&mut sg.graph)
            .add_kernel_node(
                &func,
                [params.grid_dim_x, params.grid_dim_y, params.grid_dim_z],
                [params.block_dim_x, params.block_dim_y, params.block_dim_z],
                params.shared_mem_bytes,
                kernarg_bytes,
                &deps,
            )
            .map_err(map_runtime_err)?;

        unsafe {
            *phGraphNode = encode_graph_node_handle(graph_id, node_idx);
        }
        Ok(())
    })
}

pub(crate) fn cuda_warp_size(info: &amda_hal::DeviceInfo) -> c_int {
    if std::env::var("AMDA_EXPOSE_NATIVE_WAVE_SIZE").as_deref() == Ok("1") {
        info.isa.native_wave_size() as c_int
    } else {
        // CUDA PTX defines a 32-lane logical warp; AMDA lowers 32-lane PTX warps onto
        // native Wave32/Wave64 hardware wavefronts transparently.
        32
    }
}

pub(crate) fn encode_graph_node_handle(graph_id: usize, node_idx: usize) -> CUgraphNode {
    (((graph_id & 0xFFFF_FFFF) << 32) | ((node_idx + 1) & 0xFFFF_FFFF)) as CUgraphNode
}

pub(crate) fn graph_get_nodes_internal(
    hGraph: CUgraph,
    nodes: *mut CUgraphNode,
    numNodes: *mut usize,
) -> CUresult {
    ffi_try(|| {
        if numNodes.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let graph_id = hGraph as usize;
        let count = {
            let g = global().lock().expect("global lock");
            let sg = g
                .graphs
                .get(&graph_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            sg.graph.node_count()
        };
        if nodes.is_null() {
            unsafe {
                *numNodes = count;
            }
            return Ok(());
        }
        let capacity = unsafe { *numNodes };
        let to_write = capacity.min(count);
        for idx in 0..to_write {
            unsafe {
                *nodes.add(idx) = encode_graph_node_handle(graph_id, idx);
            }
        }
        if capacity >= count {
            unsafe {
                *numNodes = count;
            }
        }
        Ok(())
    })
}

pub(crate) fn graph_node_get_type_internal(
    hNode: CUgraphNode,
) -> Result<crate::types::CudaGraphNodeType, CUresult> {
    use crate::types::CudaGraphNodeType as NT;
    use amda_runtime::GraphNode;

    if hNode.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let raw = hNode as usize;
    let graph_id = raw >> 32;
    let low = raw & 0xFFFF_FFFF;
    let node_idx = low
        .checked_sub(1)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if graph_id == 0 {
        return Ok(NT::cudaGraphNodeTypeKernel);
    }
    let g = global().lock().expect("global lock");
    let sg = g
        .graphs
        .get(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let node = sg
        .graph
        .nodes()
        .get(node_idx)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok(match node {
        GraphNode::KernelLaunch { .. } => NT::cudaGraphNodeTypeKernel,
        GraphNode::MemcpyDtoD { .. }
        | GraphNode::MemcpyHtoD { .. }
        | GraphNode::MemcpyHtoDLive { .. }
        | GraphNode::MemcpyDtoH { .. }
        | GraphNode::MemcpyHtoH { .. } => NT::cudaGraphNodeTypeMemcpy,
        GraphNode::MemsetD8 { .. } | GraphNode::MemsetD32 { .. } => NT::cudaGraphNodeTypeMemset,
        GraphNode::Barrier => NT::cudaGraphNodeTypeEmpty,
    })
}

#[no_mangle]
pub extern "C" fn cuGraphInstantiate(
    phGraphExec: *mut CUgraphExec,
    hGraph: CUgraph,
    _flags: u64,
) -> CUresult {
    ffi_try(|| {
        if phGraphExec.is_null() || hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx, graph_arc) = {
            let g = global().lock().expect("global lock");
            let sg = g
                .graphs
                .get(&(hGraph as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&sg.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (sg.ctx_id, ctx, Arc::clone(&sg.graph))
        };
        let exec = Arc::new(ctx.instantiate_graph(&graph_arc).map_err(map_runtime_err)?);
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graph_execs.insert(id, StoredGraphExec { ctx_id, exec });
        unsafe {
            *phGraphExec = id as CUgraphExec;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphInstantiateWithFlags(
    phGraphExec: *mut CUgraphExec,
    hGraph: CUgraph,
    flags: u64,
) -> CUresult {
    cuGraphInstantiate(phGraphExec, hGraph, flags)
}

#[no_mangle]
pub extern "C" fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hGraphExec.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let (ctx, exec, stream) = {
            let mut g = global().lock().expect("global lock");
            let (ctx_id, exec) = {
                let stored = g
                    .graph_execs
                    .get(&(hGraphExec as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (stored.ctx_id, Arc::clone(&stored.exec))
            };
            let ctx = g
                .contexts
                .get(&ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let stream = if is_default_stream(hStream) {
                if let Some(cap) = g.default_stream_captures.get_mut(&ctx_id) {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                None
            } else {
                let st = g
                    .streams
                    .get_mut(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                if let Some(cap) = st.capture.as_mut() {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                Some(st.stream)
            };
            (ctx, exec, stream)
        };
        ctx.launch_graph(&exec, stream).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuGraphDestroy(hGraph: CUgraph) -> CUresult {
    ffi_try(|| {
        if hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let removed = {
            let mut g = global().lock().expect("global lock");
            g.graphs.remove(&(hGraph as usize))
        };
        if removed.is_none() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        drop(removed);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphExecDestroy(hGraphExec: CUgraphExec) -> CUresult {
    ffi_try(|| {
        if hGraphExec.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (stored, ctx) = {
            let mut g = global().lock().expect("global lock");
            let Some(stored) = g.graph_execs.remove(&(hGraphExec as usize)) else {
                return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
            };
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx)
        };
        if let Some(c) = ctx {
            c.flush_dirty_queues().map_err(map_runtime_err)?;
        }
        drop(stored);
        Ok(())
    })
}

fn graph_exec_update_impl(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
) -> Result<(), (CUresult, crate::types::CUgraphExecUpdateResult)> {
    use crate::types::CUgraphExecUpdateResult as Res;
    if hGraphExec.is_null() || hGraph.is_null() {
        return Err((
            CUresult::CUDA_ERROR_INVALID_HANDLE,
            Res::CU_GRAPH_EXEC_UPDATE_ERROR,
        ));
    }
    let (ctx, sg_ctx_id, exec_arc, graph_clone, need_blocking_try) = {
        let g = global().lock().expect("global lock");
        let sge = g
            .graph_execs
            .get(&(hGraphExec as usize))
            .ok_or((CUresult::CUDA_ERROR_INVALID_HANDLE, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        let sg = g
            .graphs
            .get(&(hGraph as usize))
            .ok_or((CUresult::CUDA_ERROR_INVALID_HANDLE, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        if sge.ctx_id != sg.ctx_id {
            return Err((
                CUresult::CUDA_ERROR_INVALID_CONTEXT,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED,
            ));
        }
        let ctx = g
            .contexts
            .get(&sg.ctx_id)
            .cloned()
            .ok_or((CUresult::CUDA_ERROR_INVALID_CONTEXT, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        match ctx
            .try_update_graph_in_place_nonblocking(&sge.exec, &sg.graph)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?
        {
            Some(true) => return Ok(()),
            Some(false) => (ctx, sg.ctx_id, Arc::clone(&sge.exec), Arc::clone(&sg.graph), false),
            None => (ctx, sg.ctx_id, Arc::clone(&sge.exec), Arc::clone(&sg.graph), true),
        }
    };
    if need_blocking_try
        && ctx
            .try_update_graph_in_place(&exec_arc, &graph_clone)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?
    {
        return Ok(());
    }
    ctx.flush_dirty_queues()
        .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
    let new_exec = Arc::new(
        ctx.instantiate_graph(&graph_clone)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?,
    );
    let old_exec = {
        let mut g = global().lock().expect("global lock");
        let Some(sge) = g.graph_execs.get_mut(&(hGraphExec as usize)) else {
            return Err((
                CUresult::CUDA_ERROR_INVALID_HANDLE,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR,
            ));
        };
        if sge.ctx_id != sg_ctx_id {
            return Err((
                CUresult::CUDA_ERROR_INVALID_CONTEXT,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED,
            ));
        }
        core::mem::replace(&mut sge.exec, new_exec)
    };
    let _ = ctx.flush_dirty_queues();
    drop(old_exec);
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuGraphExecUpdate(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
    hErrorNode_out: *mut CUgraphNode,
    updateResult_out: *mut crate::types::CUgraphExecUpdateResult,
) -> CUresult {
    ffi_try(|| {
        if !hErrorNode_out.is_null() {
            unsafe {
                *hErrorNode_out = core::ptr::null_mut();
            }
        }
        match graph_exec_update_impl(hGraphExec, hGraph) {
            Ok(()) => {
                if !updateResult_out.is_null() {
                    unsafe {
                        *updateResult_out =
                            crate::types::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS;
                    }
                }
                Ok(())
            }
            Err((rc, status)) => {
                if !updateResult_out.is_null() {
                    unsafe {
                        *updateResult_out = status;
                    }
                }
                Err(rc)
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn cuGraphExecUpdate_v2(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
    resultInfo: *mut crate::types::CUgraphExecUpdateResultInfo,
) -> CUresult {
    ffi_try(|| match graph_exec_update_impl(hGraphExec, hGraph) {
        Ok(()) => {
            if !resultInfo.is_null() {
                unsafe {
                    *resultInfo = crate::types::CUgraphExecUpdateResultInfo {
                        result:
                            crate::types::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS,
                        errorNode: core::ptr::null_mut(),
                        errorFromNode: core::ptr::null_mut(),
                    };
                }
            }
            Ok(())
        }
        Err((rc, status)) => {
            if !resultInfo.is_null() {
                unsafe {
                    *resultInfo = crate::types::CUgraphExecUpdateResultInfo {
                        result: status,
                        errorNode: core::ptr::null_mut(),
                        errorFromNode: core::ptr::null_mut(),
                    };
                }
            }
            Err(rc)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuStreamQuery(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        let (ctx, stream) = {
            let mut g = try_poll_lock(global())?;
            let (id, stream) = if is_default_stream(hStream) {
                let id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
                if let Some(cap) = g.default_stream_captures.get_mut(&id) {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                (id, None)
            } else {
                let st = g
                    .streams
                    .get_mut(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                if let Some(cap) = st.capture.as_mut() {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                (st.ctx_id, Some(st.stream))
            };
            let ctx = g.contexts.get(&id).cloned().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let stream = stream.unwrap_or_else(|| ctx.default_stream());
            (ctx, stream)
        };
        let state = try_poll_lock(deferred_fusion_map())?
            .get(&canonical_stream_key(hStream))
            .cloned();
        if let Some(state) = state {
            let mut state = try_poll_lock(&state)?;
            if !state.poll()? {
                return Err(CUresult::CUDA_ERROR_NOT_READY);
            }
        }
        if ctx.backend().query_queue(stream.queue_id).map_err(|e| map_runtime_err(e.into()))? {
            Ok(())
        } else {
            Err(CUresult::CUDA_ERROR_NOT_READY)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuFuncGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    hfunc: CUfunction,
) -> CUresult {
    ffi_try(|| {
        if pi.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hfunc.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (meta, lds_limit) = {
            let g = global().lock().expect("global lock");
            let sf = g
                .functions
                .get(&(hfunc as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let lds = g
                .contexts
                .get(&sf.ctx_id)
                .map_or(65_536, |c| c.device_info().features.lds_bytes_per_cu as c_int);
            (sf.func.metadata.clone(), lds)
        };
        let val = match attrib {
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK => meta.max_flat_workgroup_size as c_int,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES => meta.group_segment_fixed_size as c_int,
            CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES => 0,
            CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES => meta.private_segment_fixed_size as c_int,
            CU_FUNC_ATTRIBUTE_NUM_REGS => 32,
            CU_FUNC_ATTRIBUTE_PTX_VERSION => 90,
            CU_FUNC_ATTRIBUTE_BINARY_VERSION => 90,
            CU_FUNC_ATTRIBUTE_CACHE_MODE_CA => 0,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
                lds_limit.saturating_sub(meta.group_segment_fixed_size as c_int)
            }
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => -1,
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        unsafe {
            *pi = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuFuncSetAttribute(
    hfunc: CUfunction,
    attrib: c_int,
    value: c_int,
) -> CUresult {
    ffi_try(|| {
        if hfunc.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let lds_limit = {
            let g = global().lock().expect("global lock");
            let sf = g
                .functions
                .get(&(hfunc as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            g.contexts
                .get(&sf.ctx_id)
                .map_or(65_536usize, |c| c.device_info().features.lds_bytes_per_cu as usize)
        };
        match attrib {
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
                if value < 0 || (value as usize) > lds_limit {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => {
                if !(-1..=100).contains(&value) {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
            10..=15 => {
                if value < 0 {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        }
        Ok(())
    })
}

fn driver_occupancy_context_and_static_smem(
    func: CUfunction,
) -> Result<(Arc<Context>, usize), CUresult> {
    if !func.is_null() {
        let g = global().lock().expect("global lock");
        if let Some(sf) = g.functions.get(&(func as usize)) {
            let ctx = g
                .contexts
                .get(&sf.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            return Ok((ctx, sf.func.metadata.group_segment_fixed_size as usize));
        }
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let (_, ctx) = current_context()?;
    Ok((ctx, 0))
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    numBlocks: *mut c_int,
    func: CUfunction,
    blockSize: c_int,
    dynamicSMemSize: usize,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if numBlocks.is_null()
            || blockSize <= 0
            || blockSize > 1024
            || (flags & !CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE) != 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx, static_smem) = driver_occupancy_context_and_static_smem(func)?;
        let lds_per_cu = ctx.device_info().features.lds_bytes_per_cu as usize;
        let total_smem = static_smem.saturating_add(dynamicSMemSize);
        if total_smem > lds_per_cu {
            unsafe {
                *numBlocks = 0;
            }
            return Ok(());
        }
        let by_threads = (2048usize / (blockSize as usize)).max(1);
        let by_lds = if total_smem > 0 {
            lds_per_cu / total_smem
        } else {
            32
        };
        let active = by_threads.min(by_lds).min(32) as c_int;
        unsafe {
            *numBlocks = active;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
    numBlocks: *mut c_int,
    func: CUfunction,
    blockSize: c_int,
    dynamicSMemSize: usize,
) -> CUresult {
    cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks,
        func,
        blockSize,
        dynamicSMemSize,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxPotentialBlockSizeWithFlags(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: CUfunction,
    blockSizeToDynamicSMemSize: CUoccupancyB2DSize,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if minGridSize.is_null()
            || blockSize.is_null()
            || (flags & !CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE) != 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx, static_smem) = driver_occupancy_context_and_static_smem(func)?;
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
        let cb_smem = blockSizeToDynamicSMemSize.map_or(0usize, |cb| cb(chosen_block));
        let total_smem = static_smem
            .saturating_add(dynamicSMemSize)
            .saturating_add(cb_smem);
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        let by_threads = (2048usize / (chosen_block as usize)).max(1);
        let by_lds = if total_smem > 0 {
            lds_per_cu / total_smem
        } else {
            32
        };
        let blocks_per_cu = by_threads.min(by_lds).clamp(1, 32);
        let grid = (info.features.compute_units as usize).saturating_mul(blocks_per_cu) as c_int;
        unsafe {
            *blockSize = chosen_block;
            *minGridSize = grid;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxPotentialBlockSize(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: CUfunction,
    blockSizeToDynamicSMemSize: CUoccupancyB2DSize,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
) -> CUresult {
    cuOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize,
        blockSize,
        func,
        blockSizeToDynamicSMemSize,
        dynamicSMemSize,
        blockSizeLimit,
        0,
    )
}

fn resolve_driver_symbol(symbol: &str) -> Option<*mut c_void> {
    let ptr: *const c_void = match symbol {
        "cuInit" => cuInit as *const c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *const c_void,
        "cuGetErrorName" => cuGetErrorName as *const c_void,
        "cuGetErrorString" => cuGetErrorString as *const c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *const c_void,
        "cuDeviceGet" => cuDeviceGet as *const c_void,
        "cuDeviceGetName" => cuDeviceGetName as *const c_void,
        "cuDeviceTotalMem" | "cuDeviceTotalMem_v2" => cuDeviceTotalMem_v2 as *const c_void,
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *const c_void,
        "cuDeviceGetProperties" => cuDeviceGetProperties as *const c_void,
        "cuDeviceGetPCIBusId" => cuDeviceGetPCIBusId as *const c_void,
        "cuDeviceGetByPCIBusId" => cuDeviceGetByPCIBusId as *const c_void,
        "cuDeviceGetUuid" => cuDeviceGetUuid as *const c_void,
        "cuDeviceGetUuid_v2" => cuDeviceGetUuid_v2 as *const c_void,
        "cuDevicePrimaryCtxRetain" => cuDevicePrimaryCtxRetain as *const c_void,
        "cuDevicePrimaryCtxRelease" | "cuDevicePrimaryCtxRelease_v2" => {
            cuDevicePrimaryCtxRelease_v2 as *const c_void
        }
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *const c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *const c_void,
        "cuCtxPushCurrent" | "cuCtxPushCurrent_v2" => cuCtxPushCurrent_v2 as *const c_void,
        "cuCtxPopCurrent" | "cuCtxPopCurrent_v2" => cuCtxPopCurrent_v2 as *const c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *const c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *const c_void,
        "cuCtxGetDevice" => cuCtxGetDevice as *const c_void,
        "cuCtxGetApiVersion" => cuCtxGetApiVersion as *const c_void,
        "cuCtxGetStreamPriorityRange" => cuCtxGetStreamPriorityRange as *const c_void,
        "cuCtxSetLimit" => cuCtxSetLimit as *const c_void,
        "cuCtxGetLimit" => cuCtxGetLimit as *const c_void,
        "cuCtxSetCacheConfig" => cuCtxSetCacheConfig as *const c_void,
        "cuCtxGetCacheConfig" => cuCtxGetCacheConfig as *const c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *const c_void,
        "cuDeviceCanAccessPeer" => cuDeviceCanAccessPeer as *const c_void,
        "cuCtxEnablePeerAccess" => cuCtxEnablePeerAccess as *const c_void,
        "cuCtxDisablePeerAccess" => cuCtxDisablePeerAccess as *const c_void,
        "cuMemcpyPeer" => cuMemcpyPeer as *const c_void,
        "cuMemcpyPeerAsync" => cuMemcpyPeerAsync as *const c_void,
        "cuMemGetInfo" | "cuMemGetInfo_v2" => cuMemGetInfo_v2 as *const c_void,
        "cuMemAlloc" | "cuMemAlloc_v2" => cuMemAlloc_v2 as *const c_void,
        "cuMemFree" | "cuMemFree_v2" => cuMemFree_v2 as *const c_void,
        "cuMemAllocManaged" => cuMemAllocManaged as *const c_void,
        "cuMemHostAlloc" => cuMemHostAlloc as *const c_void,
        "cuMemAllocHost" | "cuMemAllocHost_v2" => cuMemAllocHost_v2 as *const c_void,
        "cuMemFreeHost" => cuMemFreeHost as *const c_void,
        "cuMemHostRegister" | "cuMemHostRegister_v2" => cuMemHostRegister_v2 as *const c_void,
        "cuMemHostUnregister" => cuMemHostUnregister as *const c_void,
        "cuMemHostGetDevicePointer" | "cuMemHostGetDevicePointer_v2" => {
            cuMemHostGetDevicePointer_v2 as *const c_void
        }
        "cuMemAllocAsync" => cuMemAllocAsync as *const c_void,
        "cuMemFreeAsync" => cuMemFreeAsync as *const c_void,
        "cuMemsetD8" | "cuMemsetD8_v2" => cuMemsetD8_v2 as *const c_void,
        "cuMemsetD32" | "cuMemsetD32_v2" => cuMemsetD32_v2 as *const c_void,
        "cuMemsetD8Async" => cuMemsetD8Async as *const c_void,
        "cuMemsetD32Async" => cuMemsetD32Async as *const c_void,
        "cuMemcpyHtoD" | "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *const c_void,
        "cuMemcpyDtoH" | "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *const c_void,
        "cuMemcpyDtoD" | "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *const c_void,
        "cuMemcpyAsync" => cuMemcpyAsync as *const c_void,
        "cuMemcpyHtoDAsync" | "cuMemcpyHtoDAsync_v2" => cuMemcpyHtoDAsync_v2 as *const c_void,
        "cuMemcpyDtoHAsync" | "cuMemcpyDtoHAsync_v2" => cuMemcpyDtoHAsync_v2 as *const c_void,
        "cuMemcpyDtoDAsync" | "cuMemcpyDtoDAsync_v2" => cuMemcpyDtoDAsync_v2 as *const c_void,
        "cuMemAddressReserve" => cuMemAddressReserve as *const c_void,
        "cuMemAddressFree" => cuMemAddressFree as *const c_void,
        "cuMemCreate" => cuMemCreate as *const c_void,
        "cuMemRelease" => cuMemRelease as *const c_void,
        "cuMemMap" => cuMemMap as *const c_void,
        "cuMemUnmap" => cuMemUnmap as *const c_void,
        "cuMemSetAccess" => cuMemSetAccess as *const c_void,
        "cuMemGetAllocationGranularity" => cuMemGetAllocationGranularity as *const c_void,
        "cuPointerGetAttribute" => cuPointerGetAttribute as *const c_void,
        "cuPointerGetAttributes" => cuPointerGetAttributes as *const c_void,
        "cuModuleLoadData" => cuModuleLoadData as *const c_void,
        "cuModuleLoadDataEx" => cuModuleLoadDataEx as *const c_void,
        "cuModuleUnload" => cuModuleUnload as *const c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *const c_void,
        "cuLibraryLoadData" => cuLibraryLoadData as *const c_void,
        "cuLibraryLoadFromFile" => cuLibraryLoadFromFile as *const c_void,
        "cuLibraryUnload" => cuLibraryUnload as *const c_void,
        "cuLibraryGetKernel" => cuLibraryGetKernel as *const c_void,
        "cuKernelGetFunction" => cuKernelGetFunction as *const c_void,
        "cuLibraryGetModule" => cuLibraryGetModule as *const c_void,
        "cuFuncGetAttribute" => cuFuncGetAttribute as *const c_void,
        "cuFuncSetAttribute" => cuFuncSetAttribute as *const c_void,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor" => {
            cuOccupancyMaxActiveBlocksPerMultiprocessor as *const c_void
        }
        "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags" => {
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags as *const c_void
        }
        "cuOccupancyMaxPotentialBlockSize" => cuOccupancyMaxPotentialBlockSize as *const c_void,
        "cuOccupancyMaxPotentialBlockSizeWithFlags" => {
            cuOccupancyMaxPotentialBlockSizeWithFlags as *const c_void
        }
        "cuLaunchKernel" => cuLaunchKernel as *const c_void,
        "cuStreamCreate" => cuStreamCreate as *const c_void,
        "cuStreamCreateWithPriority" => cuStreamCreateWithPriority as *const c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *const c_void,
        "cuStreamQuery" => cuStreamQuery as *const c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *const c_void,
        "cuStreamWaitEvent" => cuStreamWaitEvent as *const c_void,
        "cuStreamBeginCapture" => cuStreamBeginCapture as *const c_void,
        "cuStreamBeginCapture_v2" => cuStreamBeginCapture_v2 as *const c_void,
        "cuStreamEndCapture" => cuStreamEndCapture as *const c_void,
        "cuStreamIsCapturing" => cuStreamIsCapturing as *const c_void,
        "cuEventCreate" => cuEventCreate as *const c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *const c_void,
        "cuEventRecord" => cuEventRecord as *const c_void,
        "cuEventSynchronize" => cuEventSynchronize as *const c_void,
        "cuEventQuery" => cuEventQuery as *const c_void,
        "cuEventElapsedTime" => cuEventElapsedTime as *const c_void,
        "cuGraphCreate" => cuGraphCreate as *const c_void,
        "cuGraphAddKernelNode" => cuGraphAddKernelNode as *const c_void,
        "cuGraphInstantiate" => cuGraphInstantiate as *const c_void,
        "cuGraphInstantiateWithFlags" => cuGraphInstantiateWithFlags as *const c_void,
        "cuGraphLaunch" => cuGraphLaunch as *const c_void,
        "cuGraphExecUpdate" => cuGraphExecUpdate as *const c_void,
        "cuGraphExecUpdate_v2" => cuGraphExecUpdate_v2 as *const c_void,
        "cuGraphDestroy" => cuGraphDestroy as *const c_void,
        "cuGraphExecDestroy" => cuGraphExecDestroy as *const c_void,
        "cuGetProcAddress" => cuGetProcAddress as *const c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *const c_void,
        _ => return None,
    };
    Some(ptr as *mut c_void)
}

#[no_mangle]
pub extern "C" fn cuDeviceCanAccessPeer(
    canAccessPeer: *mut c_int,
    dev: CUdevice,
    peerDev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if canAccessPeer.is_null() || dev < 0 || peerDev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_or_init_runtime()?;
        let can = rt
            .can_access_peer(dev as usize, peerDev as usize)
            .map_err(map_runtime_err)?;
        unsafe {
            *canAccessPeer = c_int::from(can);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxEnablePeerAccess(peerContext: CUcontext, flags: c_uint) -> CUresult {
    ffi_try(|| {
        if flags != 0 || peerContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let cur_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (rt, cur_dev, peer_dev) = {
            let g = global().lock().expect("global lock");
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let cur_ctx = g
                .contexts
                .get(&cur_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let peer_ctx = g
                .contexts
                .get(&(peerContext as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (rt, cur_ctx.device_index(), peer_ctx.device_index())
        };
        rt.enable_peer_access(cur_dev, peer_dev)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxDisablePeerAccess(peerContext: CUcontext) -> CUresult {
    ffi_try(|| {
        if peerContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let cur_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (rt, cur_dev, peer_dev) = {
            let g = global().lock().expect("global lock");
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let cur_ctx = g
                .contexts
                .get(&cur_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let peer_ctx = g
                .contexts
                .get(&(peerContext as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (rt, cur_ctx.device_index(), peer_ctx.device_index())
        };
        rt.disable_peer_access(cur_dev, peer_dev)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyPeer(
    dstDevice: CUdeviceptr,
    dstContext: CUcontext,
    srcDevice: CUdeviceptr,
    srcContext: CUcontext,
    ByteCount: usize,
) -> CUresult {
    cuMemcpyPeerAsync(
        dstDevice,
        dstContext,
        srcDevice,
        srcContext,
        ByteCount,
        core::ptr::null_mut(),
    )
}

#[no_mangle]
pub extern "C" fn cuMemcpyPeerAsync(
    dstDevice: CUdeviceptr,
    dstContext: CUcontext,
    srcDevice: CUdeviceptr,
    srcContext: CUcontext,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        if dstContext.is_null() || srcContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (rt, dst_ctx, src_ctx, stream_opt) = {
            let g = global().lock().expect("global lock");
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let d_ctx = g
                .contexts
                .get(&(dstContext as usize))
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let s_ctx = g
                .contexts
                .get(&(srcContext as usize))
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let st = if hStream.is_null() || (hStream as usize) <= 2 {
                None
            } else {
                Some(
                    g.streams
                        .get(&(hStream as usize))
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
                        .stream,
                )
            };
            (rt, d_ctx, s_ctx, st)
        };
        if let Some(st) = stream_opt {
            src_ctx.synchronize_stream(st).map_err(map_runtime_err)?;
        } else {
            src_ctx.synchronize().map_err(map_runtime_err)?;
        }
        dst_ctx.synchronize().map_err(map_runtime_err)?;
        rt.copy_peer(
            dst_ctx.device_index(),
            dstDevice,
            src_ctx.device_index(),
            srcDevice,
            ByteCount,
        )
        .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cudaVersion: c_int,
    _flags: u64,
) -> CUresult {
    cuGetProcAddress_v2(symbol, pfn, _cudaVersion, _flags, core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cudaVersion: c_int,
    _flags: u64,
    symbolStatus: *mut c_int,
) -> CUresult {
    ffi_try(|| {
        if symbol.is_null() || pfn.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let name = unsafe {
            CStr::from_ptr(symbol)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        if let Some(addr) = resolve_driver_symbol(name) {
            unsafe {
                *pfn = addr;
                if !symbolStatus.is_null() {
                    *symbolStatus = 0; // CU_GET_PROC_ADDRESS_SUCCESS
                }
            }
            Ok(())
        } else {
            unsafe {
                *pfn = core::ptr::null_mut();
                if !symbolStatus.is_null() {
                    *symbolStatus = 1; // CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
                }
            }
            Err(CUresult::CUDA_ERROR_NOT_FOUND)
        }
    })
}
