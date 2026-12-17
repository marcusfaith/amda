//! Clean-room drop-in NCCL 2.x (`libnccl.so.2`) collective communication library backed by AMDA.
//!
//! Executes intra-node multi-GPU collectives (`AllReduce`, `Reduce`, `Broadcast`/`Bcast`,
//! `AllGather`, `ReduceScatter`) and matched `Send`/`Recv` point-to-point transfers over AMDA's
//! Infinity Fabric xGMI / PCIe P2P engine (`cudaDeviceEnablePeerAccess` + `cudaMemcpyPeer`) and
//! real AQL-dispatched GPU reduction kernels (`amda_nccl_reduce_*` / `amda_nccl_avg_*`).
//!
//! Supports both single-thread grouped launches (`ncclGroupStart` .. `ncclGroupEnd` /
//! `ncclCommInitAll`) and multi-thread per-rank communicators (`ncclCommInitRank` across `N`
//! worker threads sharing a `ncclUniqueId`).

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

pub mod kernels;

use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const NCCL_VERSION_CODE: c_int = 22105;
pub const NCCL_UNIQUE_ID_BYTES: usize = 128;

pub type NcclCommT = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CudaStreamT = *mut c_void;
pub type CUdeviceptr = u64;

const CUDA_SUCCESS: c_int = 0;
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NcclUniqueId {
    pub internal: [c_char; NCCL_UNIQUE_ID_BYTES],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self {
            internal: [0; NCCL_UNIQUE_ID_BYTES],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NcclResultT {
    ncclSuccess = 0,
    ncclUnhandledCudaError = 1,
    ncclSystemError = 2,
    ncclInternalError = 3,
    ncclInvalidArgument = 4,
    ncclInvalidUsage = 5,
    ncclRemoteError = 6,
    ncclInProgress = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NcclRedOpT {
    ncclSum = 0,
    ncclProd = 1,
    ncclMax = 2,
    ncclMin = 3,
    ncclAvg = 4,
}

impl NcclRedOpT {
    fn from_raw(v: c_int) -> Option<Self> {
        match v {
            0 => Some(Self::ncclSum),
            1 => Some(Self::ncclProd),
            2 => Some(Self::ncclMax),
            3 => Some(Self::ncclMin),
            4 => Some(Self::ncclAvg),
            _ => None,
        }
    }

    const fn reduce_op_code(self) -> u32 {
        match self {
            Self::ncclSum | Self::ncclAvg => 0,
            Self::ncclProd => 1,
            Self::ncclMax => 2,
            Self::ncclMin => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NcclDataTypeT {
    ncclInt8 = 0,
    ncclUint8 = 1,
    ncclInt32 = 2,
    ncclUint32 = 3,
    ncclInt64 = 4,
    ncclUint64 = 5,
    ncclFloat16 = 6,
    ncclFloat32 = 7,
    ncclFloat64 = 8,
    ncclBfloat16 = 9,
}

impl NcclDataTypeT {
    fn from_raw(v: c_int) -> Option<Self> {
        match v {
            0 => Some(Self::ncclInt8),
            1 => Some(Self::ncclUint8),
            2 => Some(Self::ncclInt32),
            3 => Some(Self::ncclUint32),
            4 => Some(Self::ncclInt64),
            5 => Some(Self::ncclUint64),
            6 => Some(Self::ncclFloat16),
            7 => Some(Self::ncclFloat32),
            8 => Some(Self::ncclFloat64),
            9 => Some(Self::ncclBfloat16),
            _ => None,
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::ncclInt8 | Self::ncclUint8 => 1,
            Self::ncclFloat16 | Self::ncclBfloat16 => 2,
            Self::ncclInt32 | Self::ncclUint32 | Self::ncclFloat32 => 4,
            Self::ncclInt64 | Self::ncclUint64 | Self::ncclFloat64 => 8,
        }
    }

    const fn kernel_idx(self) -> usize {
        self as usize
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::ncclInt8 => "i8",
            Self::ncclUint8 => "u8",
            Self::ncclInt32 => "i32",
            Self::ncclUint32 => "u32",
            Self::ncclInt64 => "i64",
            Self::ncclUint64 => "u64",
            Self::ncclFloat16 => "f16",
            Self::ncclFloat32 => "f32",
            Self::ncclFloat64 => "f64",
            Self::ncclBfloat16 => "bf16",
        }
    }
}

/// Explicit CUDA dispatch table for static Rust binaries without `-rdynamic`.
#[derive(Clone, Copy)]
pub struct NcclCudaDispatchTable {
    pub cuda_get_device_count: extern "C" fn(*mut c_int) -> c_int,
    pub cuda_get_device: extern "C" fn(*mut c_int) -> c_int,
    pub cuda_set_device: extern "C" fn(c_int) -> c_int,
    pub cuda_malloc: extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub cuda_free: extern "C" fn(*mut c_void) -> c_int,
    pub cuda_memcpy: extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    pub cuda_memcpy_peer: extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize) -> c_int,
    pub cuda_stream_synchronize: extern "C" fn(CudaStreamT) -> c_int,
    pub cuda_device_can_access_peer: extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub cuda_device_enable_peer_access: extern "C" fn(c_int, c_uint) -> c_int,
    pub cu_module_load_data: extern "C" fn(*mut CUmodule, *const c_void) -> c_int,
    pub cu_module_get_function:
        extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int,
    pub cu_module_unload: extern "C" fn(CUmodule) -> c_int,
    pub cu_launch_kernel: extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    pub cuda_stream_is_capturing: Option<extern "C" fn(CudaStreamT, *mut c_int) -> c_int>,
    pub amda_alloc_coherent_peer_vram: Option<extern "C" fn(*mut *mut c_void, usize) -> c_int>,
    pub amda_free_coherent_peer_vram: Option<extern "C" fn(*mut c_void) -> c_int>,
    pub amda_ensure_peer_mapped: Option<extern "C" fn(*const c_void, usize, *mut c_int) -> c_int>,
    pub amda_is_hardware_backend: Option<extern "C" fn(*mut c_int) -> c_int>,
}

static NCCL_CUDA_DISPATCH: OnceLock<NcclCudaDispatchTable> = OnceLock::new();

/// Registers CUDA entrypoints explicitly when linking statically inside Rust binaries.
pub fn register_nccl_cuda_dispatch(table: NcclCudaDispatchTable) {
    let _ = NCCL_CUDA_DISPATCH.set(table);
}

#[cfg(unix)]
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "macos")]
const RTLD_DEFAULT_PTR: *mut c_void = (-2isize) as *mut c_void;
#[cfg(not(target_os = "macos"))]
const RTLD_DEFAULT_PTR: *mut c_void = core::ptr::null_mut();

#[cfg(unix)]
unsafe fn resolve_dyn_symbol<T: Copy>(name: &CStr) -> Option<T> {
    let ptr = dlsym(RTLD_DEFAULT_PTR, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(core::mem::transmute_copy(&ptr))
    }
}

#[cfg(not(unix))]
unsafe fn resolve_dyn_symbol<T: Copy>(_name: &CStr) -> Option<T> {
    None
}

fn resolve_cuda() -> Result<&'static NcclCudaDispatchTable, NcclResultT> {
    if let Some(tbl) = NCCL_CUDA_DISPATCH.get() {
        return Ok(tbl);
    }
    unsafe {
        if let (
            Some(gcnt),
            Some(gdev),
            Some(sdev),
            Some(mal),
            Some(fre),
            Some(mcpy),
            Some(mpeer),
            Some(ssync),
            Some(canp),
            Some(enap),
            Some(mload),
            Some(mget),
            Some(munld),
            Some(lnch),
        ) = (
            resolve_dyn_symbol::<extern "C" fn(*mut c_int) -> c_int>(c"cudaGetDeviceCount"),
            resolve_dyn_symbol::<extern "C" fn(*mut c_int) -> c_int>(c"cudaGetDevice"),
            resolve_dyn_symbol::<extern "C" fn(c_int) -> c_int>(c"cudaSetDevice"),
            resolve_dyn_symbol::<extern "C" fn(*mut *mut c_void, usize) -> c_int>(c"cudaMalloc"),
            resolve_dyn_symbol::<extern "C" fn(*mut c_void) -> c_int>(c"cudaFree"),
            resolve_dyn_symbol::<extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int>(
                c"cudaMemcpy",
            ),
            resolve_dyn_symbol::<
                extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize) -> c_int,
            >(c"cudaMemcpyPeer"),
            resolve_dyn_symbol::<extern "C" fn(CudaStreamT) -> c_int>(c"cudaStreamSynchronize"),
            resolve_dyn_symbol::<extern "C" fn(*mut c_int, c_int, c_int) -> c_int>(
                c"cudaDeviceCanAccessPeer",
            ),
            resolve_dyn_symbol::<extern "C" fn(c_int, c_uint) -> c_int>(
                c"cudaDeviceEnablePeerAccess",
            ),
            resolve_dyn_symbol::<extern "C" fn(*mut CUmodule, *const c_void) -> c_int>(
                c"cuModuleLoadData",
            ),
            resolve_dyn_symbol::<
                extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int,
            >(c"cuModuleGetFunction"),
            resolve_dyn_symbol::<extern "C" fn(CUmodule) -> c_int>(c"cuModuleUnload"),
            resolve_dyn_symbol::<
                extern "C" fn(
                    CUfunction,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    CUstream,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> c_int,
            >(c"cuLaunchKernel"),
        ) {
            let _ = NCCL_CUDA_DISPATCH.set(NcclCudaDispatchTable {
                cuda_get_device_count: gcnt,
                cuda_get_device: gdev,
                cuda_set_device: sdev,
                cuda_malloc: mal,
                cuda_free: fre,
                cuda_memcpy: mcpy,
                cuda_memcpy_peer: mpeer,
                cuda_stream_synchronize: ssync,
                cuda_device_can_access_peer: canp,
                cuda_device_enable_peer_access: enap,
                cu_module_load_data: mload,
                cu_module_get_function: mget,
                cu_module_unload: munld,
                cu_launch_kernel: lnch,
                cuda_stream_is_capturing: resolve_dyn_symbol::<
                    extern "C" fn(CudaStreamT, *mut c_int) -> c_int,
                >(c"cudaStreamIsCapturing"),
                amda_alloc_coherent_peer_vram: resolve_dyn_symbol::<
                    extern "C" fn(*mut *mut c_void, usize) -> c_int,
                >(c"amda_alloc_coherent_peer_vram"),
                amda_free_coherent_peer_vram: resolve_dyn_symbol::<
                    extern "C" fn(*mut c_void) -> c_int,
                >(c"amda_free_coherent_peer_vram"),
                amda_ensure_peer_mapped: resolve_dyn_symbol::<
                    extern "C" fn(*const c_void, usize, *mut c_int) -> c_int,
                >(c"amda_ensure_peer_mapped"),
                amda_is_hardware_backend: resolve_dyn_symbol::<
                    extern "C" fn(*mut c_int) -> c_int,
                >(c"amda_is_hardware_backend"),
            });
            return NCCL_CUDA_DISPATCH
                .get()
                .ok_or(NcclResultT::ncclUnhandledCudaError);
        }
    }

    #[cfg(test)]
    {
        extern "C" fn w_cnt(c: *mut c_int) -> c_int {
            amda_cuda::cudaGetDeviceCount(c) as c_int
        }
        extern "C" fn w_gdev(d: *mut c_int) -> c_int {
            amda_cuda::cudaGetDevice(d) as c_int
        }
        extern "C" fn w_sdev(d: c_int) -> c_int {
            amda_cuda::cudaSetDevice(d) as c_int
        }
        extern "C" fn w_mal(p: *mut *mut c_void, s: usize) -> c_int {
            amda_cuda::cudaMalloc(p, s) as c_int
        }
        extern "C" fn w_fre(p: *mut c_void) -> c_int {
            amda_cuda::cudaFree(p) as c_int
        }
        extern "C" fn w_mcpy(d: *mut c_void, s: *const c_void, n: usize, k: c_int) -> c_int {
            let kind = match k {
                0 => amda_cuda::CudaMemcpyKind::HostToHost,
                1 => amda_cuda::CudaMemcpyKind::HostToDevice,
                2 => amda_cuda::CudaMemcpyKind::DeviceToHost,
                3 => amda_cuda::CudaMemcpyKind::DeviceToDevice,
                _ => amda_cuda::CudaMemcpyKind::Default,
            };
            amda_cuda::cudaMemcpy(d, s, n, kind) as c_int
        }
        extern "C" fn w_mpeer(
            d: *mut c_void,
            dd: c_int,
            s: *const c_void,
            sd: c_int,
            n: usize,
        ) -> c_int {
            amda_cuda::cudaMemcpyPeer(d, dd, s, sd, n) as c_int
        }
        extern "C" fn w_ssync(st: CudaStreamT) -> c_int {
            amda_cuda::cudaStreamSynchronize(st) as c_int
        }
        extern "C" fn w_canp(can: *mut c_int, d: c_int, pd: c_int) -> c_int {
            amda_cuda::cudaDeviceCanAccessPeer(can, d, pd) as c_int
        }
        extern "C" fn w_enap(pd: c_int, fl: c_uint) -> c_int {
            amda_cuda::cudaDeviceEnablePeerAccess(pd, fl) as c_int
        }
        extern "C" fn w_mload(m: *mut CUmodule, img: *const c_void) -> c_int {
            amda_cuda::cuModuleLoadData(m, img) as c_int
        }
        extern "C" fn w_mget(f: *mut CUfunction, m: CUmodule, n: *const c_char) -> c_int {
            amda_cuda::cuModuleGetFunction(f, m, n) as c_int
        }
        extern "C" fn w_munld(m: CUmodule) -> c_int {
            amda_cuda::cuModuleUnload(m) as c_int
        }
        extern "C" fn w_lnch(
            f: CUfunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: CUstream,
            kp: *mut *mut c_void,
            ex: *mut *mut c_void,
        ) -> c_int {
            amda_cuda::cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, st, kp, ex) as c_int
        }
        extern "C" fn w_iscap(st: CudaStreamT, status: *mut c_int) -> c_int {
            let mut drv = amda_cuda::CudaStreamCaptureStatus::cudaStreamCaptureStatusNone;
            let rc = amda_cuda::cudaStreamIsCapturing(st, &mut drv);
            if rc == amda_cuda::CudaErrorT::CudaSuccess && !status.is_null() {
                unsafe {
                    *status = drv as c_int;
                }
            }
            rc as c_int
        }
        extern "C" fn w_alloc_coh(p: *mut *mut c_void, bytes: usize) -> c_int {
            amda_cuda::amda_alloc_coherent_peer_vram(p, bytes)
        }
        extern "C" fn w_free_coh(p: *mut c_void) -> c_int {
            amda_cuda::amda_free_coherent_peer_vram(p)
        }
        extern "C" fn w_ensure_peer(p: *const c_void, bytes: usize, out: *mut c_int) -> c_int {
            amda_cuda::amda_ensure_peer_mapped(p, bytes, out)
        }
        extern "C" fn w_is_hw(out: *mut c_int) -> c_int {
            amda_cuda::amda_is_hardware_backend(out)
        }
        let _ = NCCL_CUDA_DISPATCH.set(NcclCudaDispatchTable {
            cuda_get_device_count: w_cnt,
            cuda_get_device: w_gdev,
            cuda_set_device: w_sdev,
            cuda_malloc: w_mal,
            cuda_free: w_fre,
            cuda_memcpy: w_mcpy,
            cuda_memcpy_peer: w_mpeer,
            cuda_stream_synchronize: w_ssync,
            cuda_device_can_access_peer: w_canp,
            cuda_device_enable_peer_access: w_enap,
            cu_module_load_data: w_mload,
            cu_module_get_function: w_mget,
            cu_module_unload: w_munld,
            cu_launch_kernel: w_lnch,
            cuda_stream_is_capturing: Some(w_iscap),
            amda_alloc_coherent_peer_vram: Some(w_alloc_coh),
            amda_free_coherent_peer_vram: Some(w_free_coh),
            amda_ensure_peer_mapped: Some(w_ensure_peer),
            amda_is_hardware_backend: Some(w_is_hw),
        });
        NCCL_CUDA_DISPATCH
            .get()
            .ok_or(NcclResultT::ncclUnhandledCudaError)
    }

    #[cfg(not(test))]
    {
        Err(NcclResultT::ncclUnhandledCudaError)
    }
}

static UNIQUE_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
struct DeviceNcclKernels {
    module: usize,
    reduce_fns: [usize; 10],
    avg_fns: [usize; 10],
}

impl DeviceNcclKernels {
    fn load_on_current_device(api: &NcclCudaDispatchTable) -> Result<Self, NcclResultT> {
        let mut module: CUmodule = core::ptr::null_mut();
        let ptx = kernels::nccl_kernels_ptx();
        if (api.cu_module_load_data)(&mut module, ptx.as_ptr().cast()) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let mut reduce_fns = [0usize; 10];
        let mut avg_fns = [0usize; 10];
        for code in 0..10 {
            let dt = NcclDataTypeT::from_raw(code).expect("0..10 valid");
            let r_name = CString::new(format!("amda_nccl_reduce_{}", dt.suffix())).unwrap();
            let a_name = CString::new(format!("amda_nccl_avg_{}", dt.suffix())).unwrap();
            let mut rf: CUfunction = core::ptr::null_mut();
            let mut af: CUfunction = core::ptr::null_mut();
            if (api.cu_module_get_function)(&mut rf, module, r_name.as_ptr()) != CUDA_SUCCESS
                || (api.cu_module_get_function)(&mut af, module, a_name.as_ptr()) != CUDA_SUCCESS
            {
                let _ = (api.cu_module_unload)(module);
                return Err(NcclResultT::ncclInternalError);
            }
            reduce_fns[code as usize] = rf as usize;
            avg_fns[code as usize] = af as usize;
        }
        Ok(Self {
            module: module as usize,
            reduce_fns,
            avg_fns,
        })
    }
}

struct DeviceScratch {
    ptr: u64,
    cap: usize,
}

struct CliqueMember {
    comm_id: usize,
    cuda_dev: c_int,
    kernels: Mutex<Option<DeviceNcclKernels>>,
    scratch: Mutex<DeviceScratch>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CollectiveKind {
    AllReduce { op: NcclRedOpT },
    Reduce { op: NcclRedOpT, root: usize },
    Broadcast { root: usize },
    AllGather,
    ReduceScatter { op: NcclRedOpT },
}

#[derive(Clone, Copy)]
struct RankSubmission {
    rank: usize,
    send_ptr: u64,
    recv_ptr: u64,
    count: usize,
    dtype: NcclDataTypeT,
    stream: usize,
    kind: CollectiveKind,
}

struct MultiThreadRound {
    epoch: u64,
    submissions: Vec<Option<RankSubmission>>,
    arrived: usize,
    completed_epoch: u64,
    last_status: NcclResultT,
}

const XGMI_MODULE_REQUEST: &[u8] = b"; AMDA_NCCL_XGMI_MODULE v1\0";
const XGMI_ONESHOT_WGS: u32 = 64;
const XGMI_BLOCK_THREADS: u32 = 256;
const XGMI_DEFAULT_TWOSHOT_WGS: u32 = 240;
const XGMI_CTRL_BYTES: usize = 64 * 1024;
const XGMI_DEFAULT_ONESHOT_MAX_BYTES: usize = 2 * 1024 * 1024;
const AVG_STAGE_MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct XgmiRankFuncs {
    cuda_dev: c_int,
    module: usize,
    oneshot: [usize; 3],       // f32, f16, bf16
    twoshot: [usize; 3],       // f32, f16, bf16
    allgather: usize,          // b128
    reducescatter: [usize; 3], // f32, f16, bf16
}

struct XgmiCliqueState {
    oneshot_max_bytes: usize,
    sym_ptrs: [u64; 8],
    ctrl_ptrs: [u64; 8],
    rank_fns: Vec<XgmiRankFuncs>,
}

enum XgmiStateSlot {
    Ready(Arc<XgmiCliqueState>),
    Disabled,
}

impl XgmiCliqueState {
    fn teardown(&self, api: &NcclCudaDispatchTable) {
        let _dev_guard = SavedDeviceGuard::capture(api);
        for (r, rf) in self.rank_fns.iter().enumerate() {
            let _ = (api.cuda_set_device)(rf.cuda_dev);
            if rf.module != 0 {
                let _ = (api.cu_module_unload)(rf.module as CUmodule);
            }
            if let Some(free_fn) = api.amda_free_coherent_peer_vram {
                if self.sym_ptrs[r] != 0 {
                    let _ = free_fn(self.sym_ptrs[r] as *mut c_void);
                }
                if self.ctrl_ptrs[r] != 0 {
                    let _ = free_fn(self.ctrl_ptrs[r] as *mut c_void);
                }
            }
        }
    }
}

struct Clique {
    nranks: usize,
    members: Mutex<Vec<Option<Arc<CliqueMember>>>>,
    init_cv: Condvar,
    mt_round: Mutex<MultiThreadRound>,
    mt_cv: Condvar,
    xgmi: Mutex<Option<XgmiStateSlot>>,
}

impl Clique {
    fn new(nranks: usize) -> Arc<Self> {
        let mut init_members = Vec::with_capacity(nranks);
        init_members.resize_with(nranks, || None);
        Arc::new(Self {
            nranks,
            members: Mutex::new(init_members),
            init_cv: Condvar::new(),
            mt_round: Mutex::new(MultiThreadRound {
                epoch: 1,
                submissions: vec![None; nranks],
                arrived: 0,
                completed_epoch: 0,
                last_status: NcclResultT::ncclSuccess,
            }),
            mt_cv: Condvar::new(),
            xgmi: Mutex::new(None),
        })
    }

    fn member(&self, rank: usize) -> Result<Arc<CliqueMember>, NcclResultT> {
        let g = self.members.lock().expect("clique members lock");
        g.get(rank)
            .and_then(Clone::clone)
            .ok_or(NcclResultT::ncclInvalidUsage)
    }
}

struct CommEntry {
    clique_key: [u8; 32],
    clique: Arc<Clique>,
    rank: usize,
    nranks: usize,
    cuda_dev: c_int,
    async_err: NcclResultT,
}

struct GlobalNcclState {
    next_comm_handle: usize,
    comms: HashMap<usize, CommEntry>,
    pending_cliques: HashMap<[u8; 32], Arc<Clique>>,
}

impl GlobalNcclState {
    fn new() -> Self {
        Self {
            next_comm_handle: 0x9001,
            comms: HashMap::new(),
            pending_cliques: HashMap::new(),
        }
    }

    fn alloc_handle(&mut self) -> usize {
        let h = self.next_comm_handle;
        self.next_comm_handle = self.next_comm_handle.wrapping_add(1).max(0x9001);
        h
    }
}

static NCCL_STATE: OnceLock<Mutex<GlobalNcclState>> = OnceLock::new();

fn nccl_state() -> &'static Mutex<GlobalNcclState> {
    NCCL_STATE.get_or_init(|| Mutex::new(GlobalNcclState::new()))
}

enum GroupedOp {
    InitRank {
        out_comm: usize,
        nranks: usize,
        key: [u8; 32],
        rank: usize,
        cuda_dev: c_int,
    },
    Collective {
        comm_handle: usize,
        sub: RankSubmission,
    },
    Send {
        comm_handle: usize,
        send_ptr: u64,
        bytes: usize,
        peer: usize,
        stream: usize,
    },
    Recv {
        comm_handle: usize,
        recv_ptr: u64,
        bytes: usize,
        peer: usize,
        stream: usize,
    },
}

thread_local! {
    static GROUP_DEPTH: Cell<u32> = const { Cell::new(0) };
    static GROUP_QUEUE: RefCell<Vec<GroupedOp>> = const { RefCell::new(Vec::new()) };
}

fn nccl_try<F>(f: F) -> NcclResultT
where
    F: FnOnce() -> Result<(), NcclResultT>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NcclResultT::ncclSuccess,
        Ok(Err(e)) => e,
        Err(_) => NcclResultT::ncclInternalError,
    }
}

fn unique_id_key(id: &NcclUniqueId) -> [u8; 32] {
    let mut k = [0u8; 32];
    for (dst, &src) in k.iter_mut().zip(id.internal.iter()) {
        *dst = src as u8;
    }
    k
}

struct SavedDeviceGuard<'a> {
    api: &'a NcclCudaDispatchTable,
    prev_dev: c_int,
}

impl<'a> SavedDeviceGuard<'a> {
    fn capture(api: &'a NcclCudaDispatchTable) -> Self {
        let mut d: c_int = 0;
        let _ = (api.cuda_get_device)(&mut d);
        Self { api, prev_dev: d }
    }
}

impl Drop for SavedDeviceGuard<'_> {
    fn drop(&mut self) {
        let _ = (self.api.cuda_set_device)(self.prev_dev);
    }
}

fn ensure_member_kernels(
    api: &NcclCudaDispatchTable,
    member: &CliqueMember,
) -> Result<DeviceNcclKernels, NcclResultT> {
    let mut g = member.kernels.lock().expect("member kernels lock");
    if let Some(k) = *g {
        return Ok(k);
    }
    if (api.cuda_set_device)(member.cuda_dev) != CUDA_SUCCESS {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    let loaded = DeviceNcclKernels::load_on_current_device(api)?;
    *g = Some(loaded);
    Ok(loaded)
}

fn ensure_member_scratch(
    api: &NcclCudaDispatchTable,
    member: &CliqueMember,
    min_bytes: usize,
) -> Result<u64, NcclResultT> {
    let req = min_bytes.max(256);
    let mut g = member.scratch.lock().expect("member scratch lock");
    if g.ptr != 0 && g.cap >= req {
        return Ok(g.ptr);
    }
    if (api.cuda_set_device)(member.cuda_dev) != CUDA_SUCCESS {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    if g.ptr != 0 {
        let _ = (api.cuda_free)(g.ptr as *mut c_void);
        g.ptr = 0;
        g.cap = 0;
    }
    let mut p: *mut c_void = core::ptr::null_mut();
    if (api.cuda_malloc)(&mut p, req) != CUDA_SUCCESS {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    g.ptr = p as u64;
    g.cap = req;
    Ok(g.ptr)
}

#[allow(clippy::too_many_arguments)]
fn launch_reduce2(
    api: &NcclCudaDispatchTable,
    member: &CliqueMember,
    dst: u64,
    lhs: u64,
    rhs: u64,
    count: usize,
    dtype: NcclDataTypeT,
    op: NcclRedOpT,
    stream: CudaStreamT,
) -> Result<(), NcclResultT> {
    if count == 0 {
        return Ok(());
    }
    let kernels = ensure_member_kernels(api, member)?;
    if (api.cuda_set_device)(member.cuda_dev) != CUDA_SUCCESS {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    let func = kernels.reduce_fns[dtype.kernel_idx()] as CUfunction;
    let mut d_dst = dst;
    let mut d_lhs = lhs;
    let mut d_rhs = rhs;
    let mut cnt = count as u64;
    let mut op_code = op.reduce_op_code();
    let mut params: [*mut c_void; 5] = [
        (&mut d_dst as *mut u64).cast(),
        (&mut d_lhs as *mut u64).cast(),
        (&mut d_rhs as *mut u64).cast(),
        (&mut cnt as *mut u64).cast(),
        (&mut op_code as *mut u32).cast(),
    ];
    let block = 256u32;
    let grid = count.div_ceil(block as usize).clamp(1, 1024) as u32;
    if (api.cu_launch_kernel)(
        func,
        grid,
        1,
        1,
        block,
        1,
        1,
        0,
        stream as CUstream,
        params.as_mut_ptr(),
        core::ptr::null_mut(),
    ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

// For multiple ranks, src is a rank-major staging buffer. A single rank uses
// its send buffer directly so the same kernel remains capturable.
#[allow(clippy::too_many_arguments)]
fn launch_avg_scale(
    api: &NcclCudaDispatchTable,
    member: &CliqueMember,
    dst: u64,
    src: u64,
    count: usize,
    dtype: NcclDataTypeT,
    nranks: usize,
    stream: CudaStreamT,
) -> Result<(), NcclResultT> {
    if count == 0 {
        return Ok(());
    }
    let kernels = ensure_member_kernels(api, member)?;
    if (api.cuda_set_device)(member.cuda_dev) != CUDA_SUCCESS {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    let func = kernels.avg_fns[dtype.kernel_idx()] as CUfunction;
    let mut d_dst = dst;
    let mut d_src = src;
    let mut cnt = count as u64;
    let mut nr = nranks as u32;
    let block = 256u32;
    let grid = count.div_ceil(block as usize).clamp(1, 1024) as u32;
    let mut grid_blocks = grid;
    let mut params: [*mut c_void; 5] = [
        (&mut d_dst as *mut u64).cast(),
        (&mut d_src as *mut u64).cast(),
        (&mut cnt as *mut u64).cast(),
        (&mut nr as *mut u32).cast(),
        (&mut grid_blocks as *mut u32).cast(),
    ];
    if (api.cu_launch_kernel)(
        func,
        grid,
        1,
        1,
        block,
        1,
        1,
        0,
        stream as CUstream,
        params.as_mut_ptr(),
        core::ptr::null_mut(),
    ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

// Stage every rank's input before writing a chunk of the destination. The
// rank-major buffer avoids destination-type overflow and retains the source
// values when send and receive alias. Bound staging memory for large tensors.
fn launch_staged_average(
    api: &NcclCudaDispatchTable,
    members: &[Arc<CliqueMember>],
    subs: &[RankSubmission],
    dst_rank: usize,
    elem_bytes_total: usize,
    chunk_offset: usize,
) -> Result<(), NcclResultT> {
    let dst_member = members
        .get(dst_rank)
        .ok_or(NcclResultT::ncclInvalidArgument)?;
    let dst_sub = subs.get(dst_rank).ok_or(NcclResultT::ncclInvalidArgument)?;
    let count = dst_sub.count;
    if count == 0 {
        return Ok(());
    }
    let elem_bytes = dst_sub.dtype.elem_bytes();
    if count.checked_mul(elem_bytes) != Some(elem_bytes_total) {
        return Err(NcclResultT::ncclInvalidArgument);
    }
    let bytes_per_element = members
        .len()
        .checked_mul(elem_bytes)
        .ok_or(NcclResultT::ncclInvalidArgument)?;
    let chunk_elems = count.min((AVG_STAGE_MAX_BYTES / bytes_per_element).max(1));
    let stream = dst_sub.stream as CudaStreamT;
    let mut start = 0usize;
    while start < count {
        let this_count = (count - start).min(chunk_elems);
        let this_bytes = this_count
            .checked_mul(elem_bytes)
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        let staging_bytes = this_count
            .checked_mul(bytes_per_element)
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        let staged = ensure_member_scratch(api, dst_member, staging_bytes)?;
        let offset = chunk_offset
            .checked_add(
                start
                    .checked_mul(elem_bytes)
                    .ok_or(NcclResultT::ncclInvalidArgument)?,
            )
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(NcclResultT::ncclInvalidArgument)?;

        for (rank, member) in members.iter().enumerate() {
            let src = subs.get(rank).ok_or(NcclResultT::ncclInvalidArgument)?;
            let staged_offset = rank
                .checked_mul(this_bytes)
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or(NcclResultT::ncclInvalidArgument)?;
            let staged_ptr = staged
                .checked_add(staged_offset)
                .ok_or(NcclResultT::ncclInvalidArgument)?;
            let src_ptr = src
                .send_ptr
                .checked_add(offset)
                .ok_or(NcclResultT::ncclInvalidArgument)?;
            copy_gpu_any(
                api,
                dst_member.cuda_dev,
                staged_ptr,
                member.cuda_dev,
                src_ptr,
                this_bytes,
            )?;
        }

        let dst_offset = start
            .checked_mul(elem_bytes)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        let dst_ptr = dst_sub
            .recv_ptr
            .checked_add(dst_offset)
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        launch_avg_scale(
            api,
            dst_member,
            dst_ptr,
            staged,
            this_count,
            dst_sub.dtype,
            members.len(),
            stream,
        )?;
        start += this_count;
        if start < count
            && ((api.cuda_set_device)(dst_member.cuda_dev) != CUDA_SUCCESS
                || (api.cuda_stream_synchronize)(stream) != CUDA_SUCCESS)
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
    }
    Ok(())
}

fn copy_gpu_any(
    api: &NcclCudaDispatchTable,
    dst_dev: c_int,
    dst_ptr: u64,
    src_dev: c_int,
    src_ptr: u64,
    bytes: usize,
) -> Result<(), NcclResultT> {
    if bytes == 0 || (dst_dev == src_dev && dst_ptr == src_ptr) {
        return Ok(());
    }
    if dst_dev == src_dev {
        if (api.cuda_set_device)(dst_dev) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        if (api.cuda_memcpy)(
            dst_ptr as *mut c_void,
            src_ptr as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_DEVICE,
        ) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        return Ok(());
    }
    if (api.cuda_memcpy_peer)(
        dst_ptr as *mut c_void,
        dst_dev,
        src_ptr as *const c_void,
        src_dev,
        bytes,
    ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

fn enable_clique_p2p(api: &NcclCudaDispatchTable, clique: &Clique) {
    let _guard = SavedDeviceGuard::capture(api);
    let members: Vec<Arc<CliqueMember>> = {
        let g = clique.members.lock().expect("members lock");
        g.iter().filter_map(Clone::clone).collect()
    };
    for m_i in &members {
        for m_j in &members {
            if m_i.cuda_dev == m_j.cuda_dev {
                continue;
            }
            let mut can: c_int = 0;
            if (api.cuda_device_can_access_peer)(&mut can, m_i.cuda_dev, m_j.cuda_dev)
                == CUDA_SUCCESS
                && can != 0
                && (api.cuda_set_device)(m_i.cuda_dev) == CUDA_SUCCESS
            {
                let rc = (api.cuda_device_enable_peer_access)(m_j.cuda_dev, 0);
                let _ = rc == CUDA_SUCCESS || rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
            }
        }
    }
}

fn xgmi_env_disabled() -> bool {
    std::env::var("AMDA_NCCL_DISABLE_XGMI").as_deref() == Ok("1")
}

fn xgmi_oneshot_max_bytes() -> usize {
    let parsed = std::env::var("AMDA_NCCL_ONESHOT_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(XGMI_DEFAULT_ONESHOT_MAX_BYTES);
    parsed
        .clamp(64 * 1024, 16 * 1024 * 1024)
        .div_ceil(4096)
        * 4096
}

fn xgmi_twoshot_wgs() -> u32 {
    std::env::var("AMDA_NCCL_TWOSHOT_WGS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(XGMI_DEFAULT_TWOSHOT_WGS, |v| v.clamp(16, 512))
}

fn xgmi_twoshot_mode_flag() -> u32 {
    match std::env::var("AMDA_NCCL_TWOSHOT_MODE").as_deref() {
        Ok("1") => 2,
        _ => 0,
    }
}

fn xgmi_dtype_index(dt: NcclDataTypeT) -> Option<usize> {
    match dt {
        NcclDataTypeT::ncclFloat32 => Some(0),
        NcclDataTypeT::ncclFloat16 => Some(1),
        NcclDataTypeT::ncclBfloat16 => Some(2),
        _ => None,
    }
}

fn get_fn_sym(
    api: &NcclCudaDispatchTable,
    module: CUmodule,
    name: &CStr,
) -> Option<usize> {
    let mut f: CUfunction = core::ptr::null_mut();
    if (api.cu_module_get_function)(&mut f, module, name.as_ptr()) == CUDA_SUCCESS && !f.is_null()
    {
        Some(f as usize)
    } else {
        None
    }
}

fn ensure_xgmi_state(
    api: &NcclCudaDispatchTable,
    clique: &Clique,
    members: &[Arc<CliqueMember>],
) -> Option<Arc<XgmiCliqueState>> {
    let nranks = members.len();
    if !(2..=8).contains(&nranks) || xgmi_env_disabled() {
        return None;
    }
    {
        let g = clique.xgmi.lock().expect("xgmi lock");
        match &*g {
            Some(XgmiStateSlot::Ready(st)) => return Some(Arc::clone(st)),
            Some(XgmiStateSlot::Disabled) => return None,
            None => {}
        }
    }

    let (Some(is_hw_fn), Some(alloc_coh), Some(free_coh)) = (
        api.amda_is_hardware_backend,
        api.amda_alloc_coherent_peer_vram,
        api.amda_free_coherent_peer_vram,
    ) else {
        *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
        return None;
    };

    let mut is_hw: c_int = 0;
    if (is_hw_fn)(&mut is_hw) != CUDA_SUCCESS || is_hw == 0 {
        *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
        return None;
    }

    let oneshot_max_bytes = xgmi_oneshot_max_bytes();
    let sym_alloc_bytes = oneshot_max_bytes.saturating_mul(4);
    let mut sym_ptrs = [0u64; 8];
    let mut ctrl_ptrs = [0u64; 8];
    let mut rank_fns = Vec::with_capacity(nranks);

    let cleanup = |rank_fns: &[XgmiRankFuncs], sym_ptrs: &[u64; 8], ctrl_ptrs: &[u64; 8]| {
        for (idx, rf) in rank_fns.iter().enumerate() {
            let _ = (api.cuda_set_device)(rf.cuda_dev);
            if rf.module != 0 {
                let _ = (api.cu_module_unload)(rf.module as CUmodule);
            }
            if sym_ptrs[idx] != 0 {
                let _ = (free_coh)(sym_ptrs[idx] as *mut c_void);
            }
            if ctrl_ptrs[idx] != 0 {
                let _ = (free_coh)(ctrl_ptrs[idx] as *mut c_void);
            }
        }
    };

    for (r, m) in members.iter().enumerate() {
        if (api.cuda_set_device)(m.cuda_dev) != CUDA_SUCCESS {
            cleanup(&rank_fns, &sym_ptrs, &ctrl_ptrs);
            *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
            return None;
        }
        let mut s_ptr: *mut c_void = core::ptr::null_mut();
        let mut c_ptr: *mut c_void = core::ptr::null_mut();
        if (alloc_coh)(&mut s_ptr, sym_alloc_bytes) != CUDA_SUCCESS || s_ptr.is_null() {
            cleanup(&rank_fns, &sym_ptrs, &ctrl_ptrs);
            *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
            return None;
        }
        sym_ptrs[r] = s_ptr as u64;
        if (alloc_coh)(&mut c_ptr, XGMI_CTRL_BYTES) != CUDA_SUCCESS || c_ptr.is_null() {
            let _ = (free_coh)(s_ptr);
            sym_ptrs[r] = 0;
            cleanup(&rank_fns, &sym_ptrs, &ctrl_ptrs);
            *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
            return None;
        }
        ctrl_ptrs[r] = c_ptr as u64;

        let mut module: CUmodule = core::ptr::null_mut();
        if (api.cu_module_load_data)(&mut module, XGMI_MODULE_REQUEST.as_ptr().cast()) != CUDA_SUCCESS
            || module.is_null()
        {
            let _ = (free_coh)(s_ptr);
            let _ = (free_coh)(c_ptr);
            sym_ptrs[r] = 0;
            ctrl_ptrs[r] = 0;
            cleanup(&rank_fns, &sym_ptrs, &ctrl_ptrs);
            *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
            return None;
        }

        let Some((os0, os1, os2, ts0, ts1, ts2, ag, rs0, rs1, rs2)) = (|| {
            Some((
                get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_f32")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_f16")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_bf16")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_f32")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_f16")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_bf16")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_allgather_b128")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_f32")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_f16")?,
                get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_bf16")?,
            ))
        })() else {
            let _ = (api.cu_module_unload)(module);
            let _ = (free_coh)(s_ptr);
            let _ = (free_coh)(c_ptr);
            sym_ptrs[r] = 0;
            ctrl_ptrs[r] = 0;
            cleanup(&rank_fns, &sym_ptrs, &ctrl_ptrs);
            *clique.xgmi.lock().expect("xgmi lock") = Some(XgmiStateSlot::Disabled);
            return None;
        };

        rank_fns.push(XgmiRankFuncs {
            cuda_dev: m.cuda_dev,
            module: module as usize,
            oneshot: [os0, os1, os2],
            twoshot: [ts0, ts1, ts2],
            allgather: ag,
            reducescatter: [rs0, rs1, rs2],
        });
    }

    for r in nranks..8 {
        sym_ptrs[r] = sym_ptrs[0];
        ctrl_ptrs[r] = ctrl_ptrs[0];
    }

    enable_clique_p2p(api, clique);

    let state = Arc::new(XgmiCliqueState {
        oneshot_max_bytes,
        sym_ptrs,
        ctrl_ptrs,
        rank_fns,
    });
    let mut g = clique.xgmi.lock().expect("xgmi lock");
    *g = Some(XgmiStateSlot::Ready(Arc::clone(&state)));
    Some(state)
}

fn ensure_all_peers_mapped(
    api: &NcclCudaDispatchTable,
    members: &[Arc<CliqueMember>],
    ptrs: &[(u64, usize)],
) -> bool {
    let Some(ensure_fn) = api.amda_ensure_peer_mapped else {
        return false;
    };
    for (r, &(ptr, len)) in ptrs.iter().enumerate() {
        if len == 0 {
            continue;
        }
        if (api.cuda_set_device)(members[r].cuda_dev) != CUDA_SUCCESS {
            return false;
        }
        let mut mapped: c_int = 0;
        if (ensure_fn)(ptr as *const c_void, len, &mut mapped) != CUDA_SUCCESS || mapped == 0 {
            return false;
        }
    }
    true
}

fn try_execute_xgmi_collective(
    api: &NcclCudaDispatchTable,
    clique: &Clique,
    members: &[Arc<CliqueMember>],
    subs: &[RankSubmission],
    elem_bytes_total: usize,
) -> Result<bool, NcclResultT> {
    // The xGMI Avg kernels sum in the destination type before scaling. Use the
    // staged fallback to avoid overflow in that intermediate sum.
    if matches!(
        subs[0].kind,
        CollectiveKind::AllReduce {
            op: NcclRedOpT::ncclAvg
        } | CollectiveKind::Reduce {
            op: NcclRedOpT::ncclAvg,
            ..
        } | CollectiveKind::ReduceScatter {
            op: NcclRedOpT::ncclAvg
        }
    ) {
        return Ok(false);
    }
    if elem_bytes_total == 0 || (elem_bytes_total & 15) != 0 {
        return Ok(false);
    }
    if subs.iter().any(|s| ((s.send_ptr | s.recv_ptr) & 15) != 0) {
        return Ok(false);
    }
    let Some(xgmi) = ensure_xgmi_state(api, clique, members) else {
        return Ok(false);
    };

    let nranks = members.len();
    let first = subs[0];
    let nvec16 = (elem_bytes_total / 16) as u64;

    match first.kind {
        CollectiveKind::AllReduce { op }
            if matches!(op, NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg) =>
        {
            let Some(dt_idx) = xgmi_dtype_index(first.dtype) else {
                return Ok(false);
            };
            let is_avg_flag = u32::from(op == NcclRedOpT::ncclAvg);
            if elem_bytes_total <= xgmi.oneshot_max_bytes {
                let mut nr_u32 = nranks as u32;
                let mut nv = nvec16;
                let mut opf = is_avg_flag;
                let mut stride = xgmi.oneshot_max_bytes as u64;
                for (r, sub) in subs.iter().enumerate().take(nranks) {
                    let rf = &xgmi.rank_fns[r];
                    if (api.cuda_set_device)(rf.cuda_dev) != CUDA_SUCCESS {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    let mut s_ptr = sub.send_ptr;
                    let mut r_ptr = sub.recv_ptr;
                    let mut syms = xgmi.sym_ptrs;
                    let mut ctrls = xgmi.ctrl_ptrs;
                    let mut rank_u32 = r as u32;
                    let mut params: [*mut c_void; 23] = [
                        (&mut s_ptr as *mut u64).cast(),
                        (&mut r_ptr as *mut u64).cast(),
                        (&mut syms[0] as *mut u64).cast(),
                        (&mut syms[1] as *mut u64).cast(),
                        (&mut syms[2] as *mut u64).cast(),
                        (&mut syms[3] as *mut u64).cast(),
                        (&mut syms[4] as *mut u64).cast(),
                        (&mut syms[5] as *mut u64).cast(),
                        (&mut syms[6] as *mut u64).cast(),
                        (&mut syms[7] as *mut u64).cast(),
                        (&mut ctrls[0] as *mut u64).cast(),
                        (&mut ctrls[1] as *mut u64).cast(),
                        (&mut ctrls[2] as *mut u64).cast(),
                        (&mut ctrls[3] as *mut u64).cast(),
                        (&mut ctrls[4] as *mut u64).cast(),
                        (&mut ctrls[5] as *mut u64).cast(),
                        (&mut ctrls[6] as *mut u64).cast(),
                        (&mut ctrls[7] as *mut u64).cast(),
                        (&mut rank_u32 as *mut u32).cast(),
                        (&mut nr_u32 as *mut u32).cast(),
                        (&mut nv as *mut u64).cast(),
                        (&mut opf as *mut u32).cast(),
                        (&mut stride as *mut u64).cast(),
                    ];
                    if (api.cu_launch_kernel)(
                        rf.oneshot[dt_idx] as CUfunction,
                        XGMI_ONESHOT_WGS,
                        1,
                        1,
                        XGMI_BLOCK_THREADS,
                        1,
                        1,
                        0,
                        sub.stream as CUstream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                }
                return Ok(true);
            }

            // Two-Shot (`> oneshot_max_bytes`): requires direct peer visibility to user `send` & `recv`.
            let mut send_checks = Vec::with_capacity(nranks);
            let mut recv_checks = Vec::with_capacity(nranks);
            for s in subs.iter().take(nranks) {
                send_checks.push((s.send_ptr, elem_bytes_total));
                recv_checks.push((s.recv_ptr, elem_bytes_total));
            }
            if !ensure_all_peers_mapped(api, members, &send_checks)
                || !ensure_all_peers_mapped(api, members, &recv_checks)
            {
                return Ok(false);
            }

            let mut send_arr = [subs[0].send_ptr; 8];
            let mut recv_arr = [subs[0].recv_ptr; 8];
            for r in 0..nranks {
                send_arr[r] = subs[r].send_ptr;
                recv_arr[r] = subs[r].recv_ptr;
            }
            let twoshot_wgs = xgmi_twoshot_wgs();
            let mut opf = is_avg_flag | xgmi_twoshot_mode_flag();
            let mut nr_u32 = nranks as u32;
            let mut nv = nvec16;
            for (r, sub) in subs.iter().enumerate().take(nranks) {
                let rf = &xgmi.rank_fns[r];
                if (api.cuda_set_device)(rf.cuda_dev) != CUDA_SUCCESS {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
                let mut s_a = send_arr;
                let mut r_a = recv_arr;
                let mut ctrls = xgmi.ctrl_ptrs;
                let mut rank_u32 = r as u32;
                let mut params: [*mut c_void; 28] = [
                    (&mut s_a[0] as *mut u64).cast(),
                    (&mut s_a[1] as *mut u64).cast(),
                    (&mut s_a[2] as *mut u64).cast(),
                    (&mut s_a[3] as *mut u64).cast(),
                    (&mut s_a[4] as *mut u64).cast(),
                    (&mut s_a[5] as *mut u64).cast(),
                    (&mut s_a[6] as *mut u64).cast(),
                    (&mut s_a[7] as *mut u64).cast(),
                    (&mut r_a[0] as *mut u64).cast(),
                    (&mut r_a[1] as *mut u64).cast(),
                    (&mut r_a[2] as *mut u64).cast(),
                    (&mut r_a[3] as *mut u64).cast(),
                    (&mut r_a[4] as *mut u64).cast(),
                    (&mut r_a[5] as *mut u64).cast(),
                    (&mut r_a[6] as *mut u64).cast(),
                    (&mut r_a[7] as *mut u64).cast(),
                    (&mut ctrls[0] as *mut u64).cast(),
                    (&mut ctrls[1] as *mut u64).cast(),
                    (&mut ctrls[2] as *mut u64).cast(),
                    (&mut ctrls[3] as *mut u64).cast(),
                    (&mut ctrls[4] as *mut u64).cast(),
                    (&mut ctrls[5] as *mut u64).cast(),
                    (&mut ctrls[6] as *mut u64).cast(),
                    (&mut ctrls[7] as *mut u64).cast(),
                    (&mut rank_u32 as *mut u32).cast(),
                    (&mut nr_u32 as *mut u32).cast(),
                    (&mut nv as *mut u64).cast(),
                    (&mut opf as *mut u32).cast(),
                ];
                if (api.cu_launch_kernel)(
                    rf.twoshot[dt_idx] as CUfunction,
                    twoshot_wgs,
                    1,
                    1,
                    XGMI_BLOCK_THREADS,
                    1,
                    1,
                    0,
                    sub.stream as CUstream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
            }
            Ok(true)
        }
        CollectiveKind::AllGather => {
            let mut send_checks = Vec::with_capacity(nranks);
            let recv_total = elem_bytes_total.saturating_mul(nranks);
            let mut recv_checks = Vec::with_capacity(nranks);
            for s in subs.iter().take(nranks) {
                send_checks.push((s.send_ptr, elem_bytes_total));
                recv_checks.push((s.recv_ptr, recv_total));
            }
            if !ensure_all_peers_mapped(api, members, &send_checks)
                || !ensure_all_peers_mapped(api, members, &recv_checks)
            {
                return Ok(false);
            }
            let mut send_arr = [subs[0].send_ptr; 8];
            let mut recv_arr = [subs[0].recv_ptr; 8];
            for r in 0..nranks {
                send_arr[r] = subs[r].send_ptr;
                recv_arr[r] = subs[r].recv_ptr;
            }
            let twoshot_wgs = xgmi_twoshot_wgs();
            let mut nr_u32 = nranks as u32;
            let mut slice_nv = nvec16;
            let mut opf = 0u32;
            for (r, sub) in subs.iter().enumerate().take(nranks) {
                let rf = &xgmi.rank_fns[r];
                if (api.cuda_set_device)(rf.cuda_dev) != CUDA_SUCCESS {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
                let mut s_a = send_arr;
                let mut r_a = recv_arr;
                let mut ctrls = xgmi.ctrl_ptrs;
                let mut rank_u32 = r as u32;
                let mut params: [*mut c_void; 28] = [
                    (&mut s_a[0] as *mut u64).cast(),
                    (&mut s_a[1] as *mut u64).cast(),
                    (&mut s_a[2] as *mut u64).cast(),
                    (&mut s_a[3] as *mut u64).cast(),
                    (&mut s_a[4] as *mut u64).cast(),
                    (&mut s_a[5] as *mut u64).cast(),
                    (&mut s_a[6] as *mut u64).cast(),
                    (&mut s_a[7] as *mut u64).cast(),
                    (&mut r_a[0] as *mut u64).cast(),
                    (&mut r_a[1] as *mut u64).cast(),
                    (&mut r_a[2] as *mut u64).cast(),
                    (&mut r_a[3] as *mut u64).cast(),
                    (&mut r_a[4] as *mut u64).cast(),
                    (&mut r_a[5] as *mut u64).cast(),
                    (&mut r_a[6] as *mut u64).cast(),
                    (&mut r_a[7] as *mut u64).cast(),
                    (&mut ctrls[0] as *mut u64).cast(),
                    (&mut ctrls[1] as *mut u64).cast(),
                    (&mut ctrls[2] as *mut u64).cast(),
                    (&mut ctrls[3] as *mut u64).cast(),
                    (&mut ctrls[4] as *mut u64).cast(),
                    (&mut ctrls[5] as *mut u64).cast(),
                    (&mut ctrls[6] as *mut u64).cast(),
                    (&mut ctrls[7] as *mut u64).cast(),
                    (&mut rank_u32 as *mut u32).cast(),
                    (&mut nr_u32 as *mut u32).cast(),
                    (&mut slice_nv as *mut u64).cast(),
                    (&mut opf as *mut u32).cast(),
                ];
                if (api.cu_launch_kernel)(
                    rf.allgather as CUfunction,
                    twoshot_wgs,
                    1,
                    1,
                    XGMI_BLOCK_THREADS,
                    1,
                    1,
                    0,
                    sub.stream as CUstream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
            }
            Ok(true)
        }
        CollectiveKind::ReduceScatter { op }
            if matches!(op, NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg) =>
        {
            let Some(dt_idx) = xgmi_dtype_index(first.dtype) else {
                return Ok(false);
            };
            let send_total = elem_bytes_total.saturating_mul(nranks);
            let mut send_checks = Vec::with_capacity(nranks);
            let mut recv_checks = Vec::with_capacity(nranks);
            for s in subs.iter().take(nranks) {
                send_checks.push((s.send_ptr, send_total));
                recv_checks.push((s.recv_ptr, elem_bytes_total));
            }
            if !ensure_all_peers_mapped(api, members, &send_checks)
                || !ensure_all_peers_mapped(api, members, &recv_checks)
            {
                return Ok(false);
            }
            let mut send_arr = [subs[0].send_ptr; 8];
            let mut recv_arr = [subs[0].recv_ptr; 8];
            for r in 0..nranks {
                send_arr[r] = subs[r].send_ptr;
                recv_arr[r] = subs[r].recv_ptr;
            }
            let twoshot_wgs = xgmi_twoshot_wgs();
            let mut nr_u32 = nranks as u32;
            let mut slice_nv = nvec16;
            let mut opf = u32::from(op == NcclRedOpT::ncclAvg);
            for (r, sub) in subs.iter().enumerate().take(nranks) {
                let rf = &xgmi.rank_fns[r];
                if (api.cuda_set_device)(rf.cuda_dev) != CUDA_SUCCESS {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
                let mut s_a = send_arr;
                let mut r_a = recv_arr;
                let mut ctrls = xgmi.ctrl_ptrs;
                let mut rank_u32 = r as u32;
                let mut params: [*mut c_void; 28] = [
                    (&mut s_a[0] as *mut u64).cast(),
                    (&mut s_a[1] as *mut u64).cast(),
                    (&mut s_a[2] as *mut u64).cast(),
                    (&mut s_a[3] as *mut u64).cast(),
                    (&mut s_a[4] as *mut u64).cast(),
                    (&mut s_a[5] as *mut u64).cast(),
                    (&mut s_a[6] as *mut u64).cast(),
                    (&mut s_a[7] as *mut u64).cast(),
                    (&mut r_a[0] as *mut u64).cast(),
                    (&mut r_a[1] as *mut u64).cast(),
                    (&mut r_a[2] as *mut u64).cast(),
                    (&mut r_a[3] as *mut u64).cast(),
                    (&mut r_a[4] as *mut u64).cast(),
                    (&mut r_a[5] as *mut u64).cast(),
                    (&mut r_a[6] as *mut u64).cast(),
                    (&mut r_a[7] as *mut u64).cast(),
                    (&mut ctrls[0] as *mut u64).cast(),
                    (&mut ctrls[1] as *mut u64).cast(),
                    (&mut ctrls[2] as *mut u64).cast(),
                    (&mut ctrls[3] as *mut u64).cast(),
                    (&mut ctrls[4] as *mut u64).cast(),
                    (&mut ctrls[5] as *mut u64).cast(),
                    (&mut ctrls[6] as *mut u64).cast(),
                    (&mut ctrls[7] as *mut u64).cast(),
                    (&mut rank_u32 as *mut u32).cast(),
                    (&mut nr_u32 as *mut u32).cast(),
                    (&mut slice_nv as *mut u64).cast(),
                    (&mut opf as *mut u32).cast(),
                ];
                if (api.cu_launch_kernel)(
                    rf.reducescatter[dt_idx] as CUfunction,
                    twoshot_wgs,
                    1,
                    1,
                    XGMI_BLOCK_THREADS,
                    1,
                    1,
                    0,
                    sub.stream as CUstream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn is_stream_capturing(api: &NcclCudaDispatchTable, dev: c_int, stream: CudaStreamT) -> bool {
    let Some(is_cap) = api.cuda_stream_is_capturing else {
        return false;
    };
    if (api.cuda_set_device)(dev) != CUDA_SUCCESS {
        return false;
    }
    let mut status: c_int = 0;
    (is_cap)(stream, &mut status) == CUDA_SUCCESS && status == 1
}

fn execute_collective_batch(
    api: &NcclCudaDispatchTable,
    clique: &Clique,
    subs: &[RankSubmission],
) -> Result<(), NcclResultT> {
    if subs.len() != clique.nranks || subs.is_empty() {
        return Err(NcclResultT::ncclInvalidUsage);
    }
    let _dev_guard = SavedDeviceGuard::capture(api);

    let first = subs[0];
    for s in subs {
        if s.count != first.count || s.dtype != first.dtype || s.kind != first.kind {
            return Err(NcclResultT::ncclInvalidArgument);
        }
    }
    let nranks = clique.nranks;
    let count = first.count;
    let dtype = first.dtype;
    let elem_sz = dtype.elem_bytes();
    let elem_bytes_total = count
        .checked_mul(elem_sz)
        .ok_or(NcclResultT::ncclInvalidArgument)?;

    let mut members = Vec::with_capacity(nranks);
    for r in 0..nranks {
        members.push(clique.member(r)?);
    }

    if count == 0 {
        return Ok(());
    }

    if try_execute_xgmi_collective(api, clique, &members, subs, elem_bytes_total)? {
        return Ok(());
    }

    // Fallback: synchronize non-capturing streams before P2P copies; for single-GPU stream-capture
    // tests (`nranks == 1`), `amda_nccl_avg_*` with `nranks = 1` performs a capturable GPU copy.
    let mut any_capturing = false;
    for (r, sub) in subs.iter().enumerate().take(nranks) {
        let dev = members[r].cuda_dev;
        if is_stream_capturing(api, dev, sub.stream as CudaStreamT) {
            any_capturing = true;
            continue;
        }
        if (api.cuda_set_device)(dev) != CUDA_SUCCESS
            || (api.cuda_stream_synchronize)(sub.stream as CudaStreamT) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
    }

    if any_capturing && nranks == 1 {
        if subs[0].send_ptr != subs[0].recv_ptr {
            launch_avg_scale(
                api,
                &members[0],
                subs[0].recv_ptr,
                subs[0].send_ptr,
                count,
                dtype,
                1,
                subs[0].stream as CudaStreamT,
            )?;
        }
        return Ok(());
    }

    match first.kind {
        CollectiveKind::Broadcast { root } => {
            if root >= nranks {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            let root_src = subs[root].send_ptr;
            let root_dev = members[root].cuda_dev;
            for r in 0..nranks {
                copy_gpu_any(
                    api,
                    members[r].cuda_dev,
                    subs[r].recv_ptr,
                    root_dev,
                    root_src,
                    elem_bytes_total,
                )?;
            }
        }
        CollectiveKind::AllGather => {
            for src_r in 0..nranks {
                let src_ptr = subs[src_r].send_ptr;
                let src_dev = members[src_r].cuda_dev;
                let slice_off = (src_r * elem_bytes_total) as u64;
                for dst_r in 0..nranks {
                    copy_gpu_any(
                        api,
                        members[dst_r].cuda_dev,
                        subs[dst_r].recv_ptr + slice_off,
                        src_dev,
                        src_ptr,
                        elem_bytes_total,
                    )?;
                }
            }
        }
        CollectiveKind::Reduce { op, root } => {
            if root >= nranks {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            let root_mem = &members[root];
            let root_dst = subs[root].recv_ptr;
            let root_stream = subs[root].stream as CudaStreamT;
            if op == NcclRedOpT::ncclAvg && nranks > 1 {
                launch_staged_average(api, &members, subs, root, elem_bytes_total, 0)?;
            } else {
                copy_gpu_any(
                    api,
                    root_mem.cuda_dev,
                    root_dst,
                    root_mem.cuda_dev,
                    subs[root].send_ptr,
                    elem_bytes_total,
                )?;
                if nranks > 1 {
                    let scratch = ensure_member_scratch(api, root_mem, elem_bytes_total)?;
                    for r in 0..nranks {
                        if r == root {
                            continue;
                        }
                        copy_gpu_any(
                            api,
                            root_mem.cuda_dev,
                            scratch,
                            members[r].cuda_dev,
                            subs[r].send_ptr,
                            elem_bytes_total,
                        )?;
                        launch_reduce2(
                            api,
                            root_mem,
                            root_dst,
                            root_dst,
                            scratch,
                            count,
                            dtype,
                            op,
                            root_stream,
                        )?;
                    }
                }
                if op == NcclRedOpT::ncclAvg {
                    launch_avg_scale(
                        api,
                        root_mem,
                        root_dst,
                        root_dst,
                        count,
                        dtype,
                        nranks,
                        root_stream,
                    )?;
                }
            }
            if (api.cuda_set_device)(root_mem.cuda_dev) != CUDA_SUCCESS
                || (api.cuda_stream_synchronize)(root_stream) != CUDA_SUCCESS
            {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
        }
        CollectiveKind::AllReduce { op } => {
            let root_mem = &members[0];
            let root_dst = subs[0].recv_ptr;
            let root_stream = subs[0].stream as CudaStreamT;
            if op == NcclRedOpT::ncclAvg && nranks > 1 {
                launch_staged_average(api, &members, subs, 0, elem_bytes_total, 0)?;
            } else {
                copy_gpu_any(
                    api,
                    root_mem.cuda_dev,
                    root_dst,
                    root_mem.cuda_dev,
                    subs[0].send_ptr,
                    elem_bytes_total,
                )?;
                if nranks > 1 {
                    let scratch = ensure_member_scratch(api, root_mem, elem_bytes_total)?;
                    for r in 1..nranks {
                        copy_gpu_any(
                            api,
                            root_mem.cuda_dev,
                            scratch,
                            members[r].cuda_dev,
                            subs[r].send_ptr,
                            elem_bytes_total,
                        )?;
                        launch_reduce2(
                            api,
                            root_mem,
                            root_dst,
                            root_dst,
                            scratch,
                            count,
                            dtype,
                            op,
                            root_stream,
                        )?;
                    }
                }
                if op == NcclRedOpT::ncclAvg {
                    launch_avg_scale(
                        api,
                        root_mem,
                        root_dst,
                        root_dst,
                        count,
                        dtype,
                        nranks,
                        root_stream,
                    )?;
                }
            }
            if (api.cuda_set_device)(root_mem.cuda_dev) != CUDA_SUCCESS
                || (api.cuda_stream_synchronize)(root_stream) != CUDA_SUCCESS
            {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            for r in 1..nranks {
                copy_gpu_any(
                    api,
                    members[r].cuda_dev,
                    subs[r].recv_ptr,
                    root_mem.cuda_dev,
                    root_dst,
                    elem_bytes_total,
                )?;
            }
        }
        CollectiveKind::ReduceScatter { op } => {
            // Each rank `dst_r` receives reduced chunk `[dst_r * count .. (dst_r + 1) * count]`.
            for dst_r in 0..nranks {
                let dst_mem = &members[dst_r];
                let dst_ptr = subs[dst_r].recv_ptr;
                let dst_stream = subs[dst_r].stream as CudaStreamT;
                let chunk_off = dst_r
                    .checked_mul(elem_bytes_total)
                    .ok_or(NcclResultT::ncclInvalidArgument)?;

                if op == NcclRedOpT::ncclAvg && nranks > 1 {
                    launch_staged_average(api, &members, subs, dst_r, elem_bytes_total, chunk_off)?;
                } else {
                    let chunk_off =
                        u64::try_from(chunk_off).map_err(|_| NcclResultT::ncclInvalidArgument)?;
                    let own_src = subs[dst_r]
                        .send_ptr
                        .checked_add(chunk_off)
                        .ok_or(NcclResultT::ncclInvalidArgument)?;
                    copy_gpu_any(
                        api,
                        dst_mem.cuda_dev,
                        dst_ptr,
                        dst_mem.cuda_dev,
                        own_src,
                        elem_bytes_total,
                    )?;
                    if nranks > 1 {
                        let scratch = ensure_member_scratch(api, dst_mem, elem_bytes_total)?;
                        for src_r in 0..nranks {
                            if src_r == dst_r {
                                continue;
                            }
                            let src_ptr = subs[src_r]
                                .send_ptr
                                .checked_add(chunk_off)
                                .ok_or(NcclResultT::ncclInvalidArgument)?;
                            copy_gpu_any(
                                api,
                                dst_mem.cuda_dev,
                                scratch,
                                members[src_r].cuda_dev,
                                src_ptr,
                                elem_bytes_total,
                            )?;
                            launch_reduce2(
                                api, dst_mem, dst_ptr, dst_ptr, scratch, count, dtype, op,
                                dst_stream,
                            )?;
                        }
                    }
                    if op == NcclRedOpT::ncclAvg {
                        launch_avg_scale(
                            api, dst_mem, dst_ptr, dst_ptr, count, dtype, nranks, dst_stream,
                        )?;
                    }
                }
                if (api.cuda_set_device)(dst_mem.cuda_dev) != CUDA_SUCCESS
                    || (api.cuda_stream_synchronize)(dst_stream) != CUDA_SUCCESS
                {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
            }
        }
    }

    Ok(())
}

fn submit_collective_op(
    comm: NcclCommT,
    send_ptr: u64,
    recv_ptr: u64,
    count: usize,
    dtype: NcclDataTypeT,
    stream: CudaStreamT,
    kind: CollectiveKind,
) -> Result<(), NcclResultT> {
    if comm.is_null() {
        return Err(NcclResultT::ncclInvalidArgument);
    }
    let comm_handle = comm as usize;
    let (clique, rank, nranks) = {
        let st = nccl_state().lock().expect("nccl state lock");
        let entry = st
            .comms
            .get(&comm_handle)
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        (Arc::clone(&entry.clique), entry.rank, entry.nranks)
    };

    let sub = RankSubmission {
        rank,
        send_ptr,
        recv_ptr,
        count,
        dtype,
        stream: stream as usize,
        kind,
    };

    if GROUP_DEPTH.with(Cell::get) > 0 {
        GROUP_QUEUE.with(|q| {
            q.borrow_mut().push(GroupedOp::Collective { comm_handle, sub });
        });
        return Ok(());
    }

    let api = resolve_cuda()?;
    if nranks == 1 {
        return execute_collective_batch(api, &clique, &[sub]);
    }

    // Multi-threaded per-rank execution (`group_depth == 0`, `nranks > 1`): rendezvous all ranks!
    let mut round = clique.mt_round.lock().expect("mt_round lock");
    let my_epoch = round.epoch;
    if round.submissions[rank].is_some() {
        return Err(NcclResultT::ncclInvalidUsage);
    }
    round.submissions[rank] = Some(sub);
    round.arrived += 1;

    if round.arrived < nranks {
        while round.completed_epoch < my_epoch {
            round = clique.mt_cv.wait(round).expect("mt_cv wait");
        }
        let status = round.last_status;
        return if status == NcclResultT::ncclSuccess {
            Ok(())
        } else {
            Err(status)
        };
    }

    let ordered: Vec<RankSubmission> = (0..nranks)
        .map(|r| round.submissions[r].take().expect("all ranks arrived"))
        .collect();
    round.arrived = 0;
    round.epoch += 1;
    drop(round);

    let status = match execute_collective_batch(api, &clique, &ordered) {
        Ok(()) => NcclResultT::ncclSuccess,
        Err(e) => e,
    };

    let mut round = clique.mt_round.lock().expect("mt_round lock");
    round.last_status = status;
    round.completed_epoch = my_epoch;
    clique.mt_cv.notify_all();
    if status == NcclResultT::ncclSuccess {
        Ok(())
    } else {
        Err(status)
    }
}

fn register_rank_in_clique(
    api: &NcclCudaDispatchTable,
    out_comm: *mut NcclCommT,
    nranks: usize,
    key: [u8; 32],
    rank: usize,
    cuda_dev: c_int,
    wait_for_peers: bool,
) -> Result<(), NcclResultT> {
    let (clique, comm_handle) = {
        let mut st = nccl_state().lock().expect("nccl state lock");
        let clique = st
            .pending_cliques
            .entry(key)
            .or_insert_with(|| Clique::new(nranks))
            .clone();
        if clique.nranks != nranks {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let comm_handle = st.alloc_handle();
        let member = Arc::new(CliqueMember {
            comm_id: comm_handle,
            cuda_dev,
            kernels: Mutex::new(None),
            scratch: Mutex::new(DeviceScratch { ptr: 0, cap: 0 }),
        });
        let mut mg = clique.members.lock().expect("clique members lock");
        if mg[rank].is_some() {
            return Err(NcclResultT::ncclInvalidUsage);
        }
        mg[rank] = Some(member);
        let all_ready = mg.iter().all(Option::is_some);
        drop(mg);
        if all_ready {
            st.pending_cliques.remove(&key);
            clique.init_cv.notify_all();
        }
        st.comms.insert(
            comm_handle,
            CommEntry {
                clique_key: key,
                clique: Arc::clone(&clique),
                rank,
                nranks,
                cuda_dev,
                async_err: NcclResultT::ncclSuccess,
            },
        );
        (clique, comm_handle)
    };

    if wait_for_peers && nranks > 1 {
        let mut mg = clique.members.lock().expect("clique members lock");
        while !mg.iter().all(Option::is_some) {
            mg = clique.init_cv.wait(mg).expect("init_cv wait");
        }
    }

    if rank == 0 && clique.members.lock().expect("members").iter().all(Option::is_some) {
        enable_clique_p2p(api, &clique);
    }

    unsafe {
        *out_comm = comm_handle as NcclCommT;
    }
    Ok(())
}

fn flush_grouped_ops() -> Result<(), NcclResultT> {
    let ops = GROUP_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()));
    if ops.is_empty() {
        return Ok(());
    }
    let api = resolve_cuda()?;

    let mut init_keys = Vec::new();
    let mut collective_batches: Vec<(usize, Vec<Option<RankSubmission>>, Arc<Clique>)> =
        Vec::new();
    let mut sends = Vec::new();
    let mut recvs = Vec::new();

    for op in ops {
        match op {
            GroupedOp::InitRank {
                out_comm,
                nranks,
                key,
                rank,
                cuda_dev,
            } => {
                register_rank_in_clique(
                    api,
                    out_comm as *mut NcclCommT,
                    nranks,
                    key,
                    rank,
                    cuda_dev,
                    false,
                )?;
                if !init_keys.contains(&key) {
                    init_keys.push(key);
                }
            }
            GroupedOp::Collective { comm_handle, sub } => {
                let clique = {
                    let st = nccl_state().lock().expect("nccl state lock");
                    let entry = st
                        .comms
                        .get(&comm_handle)
                        .ok_or(NcclResultT::ncclInvalidArgument)?;
                    Arc::clone(&entry.clique)
                };
                let clique_id = Arc::as_ptr(&clique) as usize;
                let pos = collective_batches
                    .iter()
                    .position(|(cid, slots, _)| *cid == clique_id && slots[sub.rank].is_none());
                let idx = if let Some(p) = pos {
                    p
                } else {
                    let n = clique.nranks;
                    collective_batches.push((clique_id, vec![None; n], clique));
                    collective_batches.len() - 1
                };
                collective_batches[idx].1[sub.rank] = Some(sub);
            }
            GroupedOp::Send {
                comm_handle,
                send_ptr,
                bytes,
                peer,
                stream,
            } => sends.push((comm_handle, send_ptr, bytes, peer, stream)),
            GroupedOp::Recv {
                comm_handle,
                recv_ptr,
                bytes,
                peer,
                stream,
            } => recvs.push((comm_handle, recv_ptr, bytes, peer, stream)),
        }
    }

    // Verify any grouped `ncclCommInitRank` cliques are complete and enable xGMI/PCIe P2P.
    for key in init_keys {
        let maybe_clique = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.comms
                .values()
                .find(|c| c.clique_key == key)
                .map(|c| Arc::clone(&c.clique))
        };
        if let Some(clique) = maybe_clique {
            if !clique.members.lock().expect("members").iter().all(Option::is_some) {
                return Err(NcclResultT::ncclInvalidUsage);
            }
            enable_clique_p2p(api, &clique);
        }
    }

    // Execute all queued collective batches in submission order.
    for (_, slots, clique) in collective_batches {
        if slots.iter().any(Option::is_none) {
            return Err(NcclResultT::ncclInvalidUsage);
        }
        let ordered: Vec<RankSubmission> = slots.into_iter().map(|s| s.unwrap()).collect();
        execute_collective_batch(api, &clique, &ordered)?;
    }

    // Match and execute queued `ncclSend` / `ncclRecv` point-to-point operations.
    if sends.len() != recvs.len() {
        return Err(NcclResultT::ncclInvalidUsage);
    }
    let _dev_guard = SavedDeviceGuard::capture(api);
    let mut used_recv = vec![false; recvs.len()];
    for (s_comm, s_ptr, s_bytes, dst_rank, s_stream) in sends {
        let (clique, src_rank, src_dev) = {
            let st = nccl_state().lock().expect("nccl state lock");
            let e = st.comms.get(&s_comm).ok_or(NcclResultT::ncclInvalidArgument)?;
            (Arc::clone(&e.clique), e.rank, e.cuda_dev)
        };
        let clique_ptr = Arc::as_ptr(&clique) as usize;
        let mut matched = None;
        for (ri, &(r_comm, r_ptr, r_bytes, peer_rank, r_stream)) in recvs.iter().enumerate() {
            if used_recv[ri] || peer_rank != src_rank || r_bytes != s_bytes {
                continue;
            }
            let (r_clique_ptr, r_rank, r_dev) = {
                let st = nccl_state().lock().expect("nccl state lock");
                let Some(re) = st.comms.get(&r_comm) else {
                    continue;
                };
                (Arc::as_ptr(&re.clique) as usize, re.rank, re.cuda_dev)
            };
            if r_clique_ptr == clique_ptr && r_rank == dst_rank {
                used_recv[ri] = true;
                matched = Some((r_dev, r_ptr, r_stream));
                break;
            }
        }
        let Some((dst_dev, dst_ptr, r_stream)) = matched else {
            return Err(NcclResultT::ncclInvalidUsage);
        };
        if (api.cuda_set_device)(src_dev) != CUDA_SUCCESS
            || (api.cuda_stream_synchronize)(s_stream as CudaStreamT) != CUDA_SUCCESS
            || (api.cuda_set_device)(dst_dev) != CUDA_SUCCESS
            || (api.cuda_stream_synchronize)(r_stream as CudaStreamT) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        copy_gpu_any(api, dst_dev, dst_ptr, src_dev, s_ptr, s_bytes)?;
    }

    Ok(())
}

#[no_mangle]
pub extern "C" fn ncclGetVersion(version: *mut c_int) -> NcclResultT {
    nccl_try(|| {
        if version.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        unsafe {
            *version = NCCL_VERSION_CODE;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclGetUniqueId(uniqueId: *mut NcclUniqueId) -> NcclResultT {
    nccl_try(|| {
        if uniqueId.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let seq = UNIQUE_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = u64::from(std::process::id());
        let mut raw = [0u8; NCCL_UNIQUE_ID_BYTES];
        raw[0..8].copy_from_slice(b"AMDANCCL");
        raw[8..16].copy_from_slice(&pid.to_le_bytes());
        raw[16..24].copy_from_slice(&seq.to_le_bytes());
        raw[24..32].copy_from_slice(&0xA55A_6464_2215_0001u64.to_le_bytes());
        unsafe {
            for (i, &b) in raw.iter().enumerate() {
                (*uniqueId).internal[i] = b as c_char;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommInitRank(
    comm: *mut NcclCommT,
    nranks: c_int,
    commId: NcclUniqueId,
    rank: c_int,
) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let api = resolve_cuda()?;
        let mut dev_count: c_int = 0;
        if (api.cuda_get_device_count)(&mut dev_count) != CUDA_SUCCESS || dev_count <= 0 {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let mut cur_dev: c_int = 0;
        if (api.cuda_get_device)(&mut cur_dev) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let key = unique_id_key(&commId);
        if GROUP_DEPTH.with(Cell::get) > 0 {
            GROUP_QUEUE.with(|q| {
                q.borrow_mut().push(GroupedOp::InitRank {
                    out_comm: comm as usize,
                    nranks: nranks as usize,
                    key,
                    rank: rank as usize,
                    cuda_dev: cur_dev,
                });
            });
            return Ok(());
        }
        register_rank_in_clique(
            api,
            comm,
            nranks as usize,
            key,
            rank as usize,
            cur_dev,
            true,
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclCommInitAll(
    comm: *mut NcclCommT,
    ndev: c_int,
    devlist: *const c_int,
) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || ndev <= 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let api = resolve_cuda()?;
        let _dev_guard = SavedDeviceGuard::capture(api);
        let mut total_devs: c_int = 0;
        if (api.cuda_get_device_count)(&mut total_devs) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let n = ndev as usize;
        let mut chosen_devs = Vec::with_capacity(n);
        for r in 0..n {
            let d = if devlist.is_null() {
                r as c_int
            } else {
                unsafe { *devlist.add(r) }
            };
            if d < 0 || d >= total_devs {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            chosen_devs.push(d);
        }

        let mut uid = NcclUniqueId::default();
        if ncclGetUniqueId(&mut uid) != NcclResultT::ncclSuccess {
            return Err(NcclResultT::ncclInternalError);
        }
        let key = unique_id_key(&uid);
        for (r, &d) in chosen_devs.iter().enumerate() {
            if (api.cuda_set_device)(d) != CUDA_SUCCESS {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            register_rank_in_clique(api, unsafe { comm.add(r) }, n, key, r, d, false)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommFinalize(comm: NcclCommT) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let st = nccl_state().lock().expect("nccl state lock");
        if !st.comms.contains_key(&(comm as usize)) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommDestroy(comm: NcclCommT) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() {
            return Ok(());
        }
        let (removed, teardown_xgmi) = {
            let mut st = nccl_state().lock().expect("nccl state lock");
            let removed = st
                .comms
                .remove(&(comm as usize))
                .ok_or(NcclResultT::ncclInvalidArgument)?;
            let still_used = st
                .comms
                .values()
                .any(|c| Arc::ptr_eq(&c.clique, &removed.clique));
            (removed, !still_used)
        };

        if let Ok(api) = resolve_cuda() {
            let _dev_guard = SavedDeviceGuard::capture(api);
            if teardown_xgmi {
                if let Some(XgmiStateSlot::Ready(xg)) = removed.clique.xgmi.lock().expect("xgmi lock").take() {
                    xg.teardown(api);
                }
            }
            if let Ok(member) = removed.clique.member(removed.rank) {
                if member.comm_id == comm as usize {
                    let _ = (api.cuda_set_device)(removed.cuda_dev);
                    if let Some(k) = member.kernels.lock().expect("kernels lock").take() {
                        if k.module != 0 {
                            let _ = (api.cu_module_unload)(k.module as CUmodule);
                        }
                    }
                    let mut sc = member.scratch.lock().expect("scratch lock");
                    if sc.ptr != 0 {
                        let _ = (api.cuda_free)(sc.ptr as *mut c_void);
                        sc.ptr = 0;
                        sc.cap = 0;
                    }
                }
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommAbort(comm: NcclCommT) -> NcclResultT {
    ncclCommDestroy(comm)
}

#[no_mangle]
pub extern "C" fn ncclCommGetAsyncError(
    comm: NcclCommT,
    asyncError: *mut NcclResultT,
) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || asyncError.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let st = nccl_state().lock().expect("nccl state lock");
        let e = st
            .comms
            .get(&(comm as usize))
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        unsafe {
            *asyncError = e.async_err;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclGetErrorString(result: NcclResultT) -> *const c_char {
    match result {
        NcclResultT::ncclSuccess => c"no error".as_ptr(),
        NcclResultT::ncclUnhandledCudaError => c"unhandled cuda error".as_ptr(),
        NcclResultT::ncclSystemError => c"system error".as_ptr(),
        NcclResultT::ncclInternalError => c"internal error".as_ptr(),
        NcclResultT::ncclInvalidArgument => c"invalid argument".as_ptr(),
        NcclResultT::ncclInvalidUsage => c"invalid usage".as_ptr(),
        NcclResultT::ncclRemoteError => c"remote process exited or error".as_ptr(),
        NcclResultT::ncclInProgress => c"NCCL operation in progress".as_ptr(),
    }
}

#[no_mangle]
pub extern "C" fn ncclGetLastError(_comm: NcclCommT) -> *const c_char {
    c"".as_ptr()
}

#[no_mangle]
pub extern "C" fn ncclCommCount(comm: NcclCommT, count: *mut c_int) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || count.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let st = nccl_state().lock().expect("nccl state lock");
        let e = st
            .comms
            .get(&(comm as usize))
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        unsafe {
            *count = e.nranks as c_int;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommCuDevice(comm: NcclCommT, device: *mut c_int) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || device.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let st = nccl_state().lock().expect("nccl state lock");
        let e = st
            .comms
            .get(&(comm as usize))
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        unsafe {
            *device = e.cuda_dev;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclCommUserRank(comm: NcclCommT, rank: *mut c_int) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || rank.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let st = nccl_state().lock().expect("nccl state lock");
        let e = st
            .comms
            .get(&(comm as usize))
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        unsafe {
            *rank = e.rank as c_int;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclGroupStart() -> NcclResultT {
    GROUP_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    NcclResultT::ncclSuccess
}

#[no_mangle]
pub extern "C" fn ncclGroupEnd() -> NcclResultT {
    nccl_try(|| {
        let depth = GROUP_DEPTH.with(Cell::get);
        if depth == 0 {
            return Err(NcclResultT::ncclInvalidUsage);
        }
        let next = depth - 1;
        GROUP_DEPTH.with(|d| d.set(next));
        if next == 0 {
            if let Err(e) = flush_grouped_ops() {
                GROUP_QUEUE.with(|q| q.borrow_mut().clear());
                return Err(e);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclAllReduce(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    op: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let rop = NcclRedOpT::from_raw(op).ok_or(NcclResultT::ncclInvalidArgument)?;
        if count > 0 && (sendbuff.is_null() || recvbuff.is_null()) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        submit_collective_op(
            comm,
            sendbuff as u64,
            recvbuff as u64,
            count,
            dt,
            stream,
            CollectiveKind::AllReduce { op: rop },
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclReduce(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    op: c_int,
    root: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        if root < 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let rop = NcclRedOpT::from_raw(op).ok_or(NcclResultT::ncclInvalidArgument)?;
        let is_root = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.comms
                .get(&(comm as usize))
                .ok_or(NcclResultT::ncclInvalidArgument)?
                .rank
                == root as usize
        };
        if count > 0 && (sendbuff.is_null() || (is_root && recvbuff.is_null())) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        submit_collective_op(
            comm,
            sendbuff as u64,
            recvbuff as u64,
            count,
            dt,
            stream,
            CollectiveKind::Reduce {
                op: rop,
                root: root as usize,
            },
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclBroadcast(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    root: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        if root < 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let is_root = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.comms
                .get(&(comm as usize))
                .ok_or(NcclResultT::ncclInvalidArgument)?
                .rank
                == root as usize
        };
        if count > 0 && (recvbuff.is_null() || (is_root && sendbuff.is_null())) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        submit_collective_op(
            comm,
            sendbuff as u64,
            recvbuff as u64,
            count,
            dt,
            stream,
            CollectiveKind::Broadcast {
                root: root as usize,
            },
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclBcast(
    buff: *mut c_void,
    count: usize,
    datatype: c_int,
    root: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    ncclBroadcast(buff as *const c_void, buff, count, datatype, root, comm, stream)
}

#[no_mangle]
pub extern "C" fn ncclAllGather(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        if sendcount > 0 && (sendbuff.is_null() || recvbuff.is_null()) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        submit_collective_op(
            comm,
            sendbuff as u64,
            recvbuff as u64,
            sendcount,
            dt,
            stream,
            CollectiveKind::AllGather,
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclReduceScatter(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: c_int,
    op: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let rop = NcclRedOpT::from_raw(op).ok_or(NcclResultT::ncclInvalidArgument)?;
        if recvcount > 0 && (sendbuff.is_null() || recvbuff.is_null()) {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        submit_collective_op(
            comm,
            sendbuff as u64,
            recvbuff as u64,
            recvcount,
            dt,
            stream,
            CollectiveKind::ReduceScatter { op: rop },
        )
    })
}

#[no_mangle]
pub extern "C" fn ncclSend(
    sendbuff: *const c_void,
    count: usize,
    datatype: c_int,
    peer: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || peer < 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let bytes = count
            .checked_mul(dt.elem_bytes())
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        if bytes > 0 && sendbuff.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let nranks = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.comms
                .get(&(comm as usize))
                .ok_or(NcclResultT::ncclInvalidArgument)?
                .nranks
        };
        if (peer as usize) >= nranks {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        if GROUP_DEPTH.with(Cell::get) == 0 {
            return Err(NcclResultT::ncclInvalidUsage);
        }
        GROUP_QUEUE.with(|q| {
            q.borrow_mut().push(GroupedOp::Send {
                comm_handle: comm as usize,
                send_ptr: sendbuff as u64,
                bytes,
                peer: peer as usize,
                stream: stream as usize,
            });
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ncclRecv(
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    peer: c_int,
    comm: NcclCommT,
    stream: CudaStreamT,
) -> NcclResultT {
    nccl_try(|| {
        if comm.is_null() || peer < 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let dt = NcclDataTypeT::from_raw(datatype).ok_or(NcclResultT::ncclInvalidArgument)?;
        let bytes = count
            .checked_mul(dt.elem_bytes())
            .ok_or(NcclResultT::ncclInvalidArgument)?;
        if bytes > 0 && recvbuff.is_null() {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let nranks = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.comms
                .get(&(comm as usize))
                .ok_or(NcclResultT::ncclInvalidArgument)?
                .nranks
        };
        if (peer as usize) >= nranks {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        if GROUP_DEPTH.with(Cell::get) == 0 {
            return Err(NcclResultT::ncclInvalidUsage);
        }
        GROUP_QUEUE.with(|q| {
            q.borrow_mut().push(GroupedOp::Recv {
                comm_handle: comm as usize,
                recv_ptr: recvbuff as u64,
                bytes,
                peer: peer as usize,
                stream: stream as usize,
            });
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_cuda::{
        cudaDeviceCanAccessPeer, cudaFree, cudaGetDeviceCount, cudaMalloc, cudaMemcpy,
        cudaSetDevice, install_cuda_runtime_override, CudaErrorT, CudaMemcpyKind,
    };
    use amda_elf::IsaTarget;
    use amda_hal::{DeviceBackend, MockBackend};
    use amda_runtime::Runtime;

    static NCCL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn eight_gpu_mi300x_1536gb_cluster_nccl_collectives_and_p2p() {
        let _guard = NCCL_TEST_LOCK.lock().expect("nccl test lock");

        // Spin up an 8x MI300X (`gfx942`, 8 * 192 GiB = 1,536 GiB = 1.5 TiB) virtual xGMI4 cluster!
        let backend = Arc::new(MockBackend::with_device_count(8, IsaTarget::Gfx942));
        let total_vram_gib: u64 = backend
            .devices()
            .iter()
            .map(|d| d.vram_bytes / (1024 * 1024 * 1024))
            .sum();
        assert_eq!(total_vram_gib, 1536);
        assert_eq!(backend.peer_interconnect_summary().len(), 56);

        let rt = Arc::new(Runtime::with_backend(backend));
        install_cuda_runtime_override(Some(rt));

        let mut ndev: c_int = 0;
        assert_eq!(cudaGetDeviceCount(&mut ndev), CudaErrorT::CudaSuccess);
        assert_eq!(ndev, 8);

        let mut can_p2p: c_int = 0;
        assert_eq!(
            cudaDeviceCanAccessPeer(&mut can_p2p, 0, 7),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(can_p2p, 1);

        let mut ver: c_int = 0;
        assert_eq!(ncclGetVersion(&mut ver), NcclResultT::ncclSuccess);
        assert_eq!(ver, NCCL_VERSION_CODE);

        let mut comms = [core::ptr::null_mut(); 8];
        let devs = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            ncclCommInitAll(comms.as_mut_ptr(), 8, devs.as_ptr()),
            NcclResultT::ncclSuccess
        );

        let elems = 64usize;
        let mut send_ptrs = [core::ptr::null_mut(); 8];
        let mut recv_ptrs = [core::ptr::null_mut(); 8];
        let mut gather_ptrs = [core::ptr::null_mut(); 8];
        let mut rs_ptrs = [core::ptr::null_mut(); 8];

        for r in 0..8 {
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            let mut cnt: c_int = 0;
            let mut u_rank: c_int = -1;
            let mut cu_dev: c_int = -1;
            assert_eq!(ncclCommCount(comms[r], &mut cnt), NcclResultT::ncclSuccess);
            assert_eq!(ncclCommUserRank(comms[r], &mut u_rank), NcclResultT::ncclSuccess);
            assert_eq!(ncclCommCuDevice(comms[r], &mut cu_dev), NcclResultT::ncclSuccess);
            assert_eq!((cnt, u_rank, cu_dev), (8, r as c_int, r as c_int));

            assert_eq!(cudaMalloc(&mut send_ptrs[r], elems * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut recv_ptrs[r], elems * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMalloc(&mut gather_ptrs[r], 8 * 8 * 4),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMalloc(&mut rs_ptrs[r], (elems / 8) * 4),
                CudaErrorT::CudaSuccess
            );

            let host: Vec<f32> = (0..elems)
                .map(|i| ((r + 1) as f32) * 10.0 + (i as f32))
                .collect();
            assert_eq!(
                cudaMemcpy(
                    send_ptrs[r],
                    host.as_ptr().cast(),
                    elems * 4,
                    CudaMemcpyKind::HostToDevice
                ),
                CudaErrorT::CudaSuccess
            );
        }

        // 1. AllReduce (Sum & Avg) across all 8 MI300X GPUs
        assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
        for r in 0..8 {
            assert_eq!(
                ncclAllReduce(
                    send_ptrs[r],
                    recv_ptrs[r],
                    elems,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    NcclRedOpT::ncclSum as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
        }
        assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);

        for (r, &recv_ptr) in recv_ptrs.iter().enumerate() {
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            let mut got = vec![0.0f32; elems];
            assert_eq!(
                cudaMemcpy(
                    got.as_mut_ptr().cast(),
                    recv_ptr,
                    elems * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for (i, &val) in got.iter().enumerate() {
                // sum_{r=0..7} ((r+1)*10 + i) = 360 + 8*i
                let expected = 360.0 + 8.0 * (i as f32);
                assert!((val - expected).abs() < 1e-4, "rank {r} idx {i}: {val} != {expected}");
            }
        }

        // 2. AllReduce (Avg)
        assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
        for r in 0..8 {
            assert_eq!(
                ncclAllReduce(
                    send_ptrs[r],
                    recv_ptrs[r],
                    elems,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    NcclRedOpT::ncclAvg as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
        }
        assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);
        assert_eq!(cudaSetDevice(7), CudaErrorT::CudaSuccess);
        let mut avg_out = vec![0.0f32; elems];
        assert_eq!(
            cudaMemcpy(
                avg_out.as_mut_ptr().cast(),
                recv_ptrs[7],
                elems * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for (i, &val) in avg_out.iter().enumerate() {
            let expected = 45.0 + (i as f32);
            assert!((val - expected).abs() < 1e-4);
        }

        // 3. AllGather (8 floats per rank -> 64 floats on every GPU) + ReduceScatter (64 -> 8 floats/rank)
        assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
        for r in 0..8 {
            assert_eq!(
                ncclAllGather(
                    send_ptrs[r],
                    gather_ptrs[r],
                    8,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
            assert_eq!(
                ncclReduceScatter(
                    send_ptrs[r],
                    rs_ptrs[r],
                    8,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    NcclRedOpT::ncclMax as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
        }
        assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);

        for r in 0..8 {
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            let mut g_host = vec![0.0f32; 64];
            let mut rs_host = vec![0.0f32; 8];
            assert_eq!(
                cudaMemcpy(
                    g_host.as_mut_ptr().cast(),
                    gather_ptrs[r],
                    64 * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(
                    rs_host.as_mut_ptr().cast(),
                    rs_ptrs[r],
                    8 * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for src_r in 0..8 {
                for j in 0..8 {
                    assert_eq!(g_host[src_r * 8 + j], ((src_r + 1) as f32) * 10.0 + (j as f32));
                }
            }
            for (j, &rs_val) in rs_host.iter().enumerate() {
                // Max across ranks 0..7 is rank 7 (`80.0 + chunk_elem`)
                let elem_idx = r * 8 + j;
                assert_eq!(rs_val, 80.0 + (elem_idx as f32));
            }
        }

        // 4. Ring Point-to-Point `ncclSend` / `ncclRecv` (`r -> (r + 1) % 8`)
        assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
        for r in 0..8 {
            let next = ((r + 1) % 8) as c_int;
            let prev = ((r + 7) % 8) as c_int;
            assert_eq!(
                ncclSend(
                    send_ptrs[r],
                    elems,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    next,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
            assert_eq!(
                ncclRecv(
                    recv_ptrs[r],
                    elems,
                    NcclDataTypeT::ncclFloat32 as c_int,
                    prev,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
        }
        assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);

        for (r, &recv_ptr) in recv_ptrs.iter().enumerate() {
            let prev = (r + 7) % 8;
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            let mut p2p_out = vec![0.0f32; elems];
            assert_eq!(
                cudaMemcpy(
                    p2p_out.as_mut_ptr().cast(),
                    recv_ptr,
                    elems * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(p2p_out[0], ((prev + 1) as f32) * 10.0);
        }

        // 5. Multi-thread per-rank `ncclCommInitRank` + ungrouped `ncclAllReduce` across 4 worker threads!
        let mut mt_uid = NcclUniqueId::default();
        assert_eq!(ncclGetUniqueId(&mut mt_uid), NcclResultT::ncclSuccess);
        std::thread::scope(|s| {
            let mut joins = Vec::new();
            for r in 0..4usize {
                let s_ptr = send_ptrs[r] as usize;
                let r_ptr = recv_ptrs[r] as usize;
                joins.push(s.spawn(move || {
                    assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
                    let mut c: NcclCommT = core::ptr::null_mut();
                    assert_eq!(
                        ncclCommInitRank(&mut c, 4, mt_uid, r as c_int),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        ncclAllReduce(
                            s_ptr as *const c_void,
                            r_ptr as *mut c_void,
                            elems,
                            NcclDataTypeT::ncclFloat32 as c_int,
                            NcclRedOpT::ncclSum as c_int,
                            c,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(ncclCommFinalize(c), NcclResultT::ncclSuccess);
                    assert_eq!(ncclCommDestroy(c), NcclResultT::ncclSuccess);
                }));
            }
            for j in joins {
                j.join().expect("worker rank thread");
            }
        });

        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut mt_out = vec![0.0f32; elems];
        assert_eq!(
            cudaMemcpy(
                mt_out.as_mut_ptr().cast(),
                recv_ptrs[0],
                elems * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        // sum_{r=0..3} ((r+1)*10 + 0) = 100
        assert!((mt_out[0] - 100.0).abs() < 1e-4);

        for r in 0..8 {
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            for p in [send_ptrs[r], recv_ptrs[r], gather_ptrs[r], rs_ptrs[r]] {
                assert_eq!(cudaFree(p), CudaErrorT::CudaSuccess);
            }
            assert_eq!(ncclCommDestroy(comms[r]), NcclResultT::ncclSuccess);
        }

        // Restore default single-GPU runtime for subsequent tests in the same process.
        install_cuda_runtime_override(None);
    }

    #[test]
    fn nccl_f16_bf16_collectives_and_stream_capture() {
        use amda_cuda::{
            cudaGraphDestroy, cudaGraphExecDestroy, cudaGraphInstantiate, cudaGraphLaunch,
            cudaStreamBeginCapture, cudaStreamCreate, cudaStreamDestroy, cudaStreamEndCapture,
            cudaStreamSynchronize, CudaGraphExecT, CudaGraphT, CudaStreamCaptureMode,
        };

        let _guard = NCCL_TEST_LOCK.lock().expect("nccl test lock");
        let backend = Arc::new(MockBackend::with_device_count(2, IsaTarget::Gfx942));
        let rt = Arc::new(Runtime::with_backend(backend));
        install_cuda_runtime_override(Some(rt));

        let mut comms = [core::ptr::null_mut(); 2];
        let devs = [0, 1];
        assert_eq!(ncclCommInitAll(comms.as_mut_ptr(), 2, devs.as_ptr()), NcclResultT::ncclSuccess);

        let elems = 32usize;
        let mut s_f16 = [core::ptr::null_mut(); 2];
        let mut r_f16 = [core::ptr::null_mut(); 2];
        let mut s_bf16 = [core::ptr::null_mut(); 2];
        let mut r_bf16 = [core::ptr::null_mut(); 2];
        // f16(1.0)=0x3C00, f16(2.0)=0x4000; bf16(1.5)=0x3FC0, bf16(2.5)=0x4020
        let h_f16_0 = vec![0x3C00u16; elems];
        let h_f16_1 = vec![0x4000u16; elems];
        let h_bf16_0 = vec![0x3FC0u16; elems];
        let h_bf16_1 = vec![0x4020u16; elems];
        for r in 0..2 {
            assert_eq!(cudaSetDevice(r as c_int), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut s_f16[r], elems * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut r_f16[r], elems * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut s_bf16[r], elems * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut r_bf16[r], elems * 2), CudaErrorT::CudaSuccess);
            let src16 = if r == 0 { &h_f16_0 } else { &h_f16_1 };
            let srcb = if r == 0 { &h_bf16_0 } else { &h_bf16_1 };
            assert_eq!(
                cudaMemcpy(s_f16[r], src16.as_ptr().cast(), elems * 2, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(s_bf16[r], srcb.as_ptr().cast(), elems * 2, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
        }

        assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
        for r in 0..2 {
            assert_eq!(
                ncclAllReduce(
                    s_f16[r],
                    r_f16[r],
                    elems,
                    NcclDataTypeT::ncclFloat16 as c_int,
                    NcclRedOpT::ncclSum as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
            assert_eq!(
                ncclAllReduce(
                    s_bf16[r],
                    r_bf16[r],
                    elems,
                    NcclDataTypeT::ncclBfloat16 as c_int,
                    NcclRedOpT::ncclAvg as c_int,
                    comms[r],
                    core::ptr::null_mut(),
                ),
                NcclResultT::ncclSuccess
            );
        }
        assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);

        assert_eq!(cudaSetDevice(1), CudaErrorT::CudaSuccess);
        let mut out_f16 = vec![0u16; elems];
        let mut out_bf16 = vec![0u16; elems];
        assert_eq!(
            cudaMemcpy(out_f16.as_mut_ptr().cast(), r_f16[1], elems * 2, CudaMemcpyKind::DeviceToHost),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(out_bf16.as_mut_ptr().cast(), r_bf16[1], elems * 2, CudaMemcpyKind::DeviceToHost),
            CudaErrorT::CudaSuccess
        );
        // 1.0 + 2.0 = 3.0 -> 0x4200 (f16); (1.5 + 2.5)/2 = 2.0 -> 0x4000 (bf16)
        assert_eq!(out_f16[0], 0x4200);
        assert_eq!(out_bf16[0], 0x4000);

        // Clean 1-rank stream-capture test
        let mut c1: NcclCommT = core::ptr::null_mut();
        let dev0 = [0];
        assert_eq!(ncclCommInitAll(&mut c1, 1, dev0.as_ptr()), NcclResultT::ncclSuccess);
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut st: amda_cuda::CudaStreamT = core::ptr::null_mut();
        assert_eq!(cudaStreamCreate(&mut st), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaStreamBeginCapture(st, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            ncclAllReduce(
                s_f16[0],
                r_f16[0],
                elems,
                NcclDataTypeT::ncclFloat16 as c_int,
                NcclRedOpT::ncclSum as c_int,
                c1,
                st.cast(),
            ),
            NcclResultT::ncclSuccess
        );
        let mut g: CudaGraphT = core::ptr::null_mut();
        assert_eq!(cudaStreamEndCapture(st, &mut g), CudaErrorT::CudaSuccess);
        let mut ge: CudaGraphExecT = core::ptr::null_mut();
        assert_eq!(cudaGraphInstantiate(&mut ge, g, 0), CudaErrorT::CudaSuccess);
        assert_eq!(cudaGraphLaunch(ge, st), CudaErrorT::CudaSuccess);
        assert_eq!(cudaStreamSynchronize(st), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(out_f16.as_mut_ptr().cast(), r_f16[0], elems * 2, CudaMemcpyKind::DeviceToHost),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(out_f16[0], 0x3C00);

        let _ = cudaGraphExecDestroy(ge);
        let _ = cudaGraphDestroy(g);
        let _ = cudaStreamDestroy(st);
        let _ = ncclCommDestroy(c1);
        for r in 0..2 {
            let _ = cudaSetDevice(r as c_int);
            let _ = cudaFree(s_f16[r]);
            let _ = cudaFree(r_f16[r]);
            let _ = cudaFree(s_bf16[r]);
            let _ = cudaFree(r_bf16[r]);
            let _ = ncclCommDestroy(comms[r]);
        }
        install_cuda_runtime_override(None);
    }
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));
