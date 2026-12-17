//! End-to-end average reductions across virtual devices.

use amda_cuda::{
    cudaFree, cudaMalloc, cudaMemcpy, cudaSetDevice, install_cuda_runtime_override, CudaErrorT,
    CudaMemcpyKind,
};
use amda_elf::IsaTarget;
use amda_hal::MockBackend;
use amda_nccl::{
    ncclAllReduce, ncclCommDestroy, ncclCommInitAll, ncclGroupEnd, ncclGroupStart, ncclReduce,
    ncclReduceScatter, register_nccl_cuda_dispatch, CUfunction, CUmodule, CUstream, CudaStreamT,
    NcclCommT, NcclCudaDispatchTable, NcclDataTypeT, NcclRedOpT, NcclResultT,
};
use amda_runtime::Runtime;
use core::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex};

static TEST_LOCK: Mutex<()> = Mutex::new(());

extern "C" fn get_device_count(p: *mut c_int) -> c_int {
    amda_cuda::cudaGetDeviceCount(p) as c_int
}
extern "C" fn get_device(p: *mut c_int) -> c_int {
    amda_cuda::cudaGetDevice(p) as c_int
}
extern "C" fn set_device(d: c_int) -> c_int {
    cudaSetDevice(d) as c_int
}
extern "C" fn malloc(p: *mut *mut c_void, bytes: usize) -> c_int {
    cudaMalloc(p, bytes) as c_int
}
extern "C" fn free(p: *mut c_void) -> c_int {
    cudaFree(p) as c_int
}
extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int {
    let kind = match kind {
        0 => CudaMemcpyKind::HostToHost,
        1 => CudaMemcpyKind::HostToDevice,
        2 => CudaMemcpyKind::DeviceToHost,
        3 => CudaMemcpyKind::DeviceToDevice,
        _ => CudaMemcpyKind::Default,
    };
    cudaMemcpy(dst, src, bytes, kind) as c_int
}
extern "C" fn memcpy_peer(
    dst: *mut c_void,
    dst_device: c_int,
    src: *const c_void,
    src_device: c_int,
    bytes: usize,
) -> c_int {
    amda_cuda::cudaMemcpyPeer(dst, dst_device, src, src_device, bytes) as c_int
}
extern "C" fn synchronize(stream: CudaStreamT) -> c_int {
    amda_cuda::cudaStreamSynchronize(stream) as c_int
}
extern "C" fn can_access_peer(out: *mut c_int, device: c_int, peer: c_int) -> c_int {
    amda_cuda::cudaDeviceCanAccessPeer(out, device, peer) as c_int
}
extern "C" fn enable_peer(peer: c_int, flags: c_uint) -> c_int {
    amda_cuda::cudaDeviceEnablePeerAccess(peer, flags) as c_int
}
extern "C" fn load_module(out: *mut CUmodule, image: *const c_void) -> c_int {
    amda_cuda::cuModuleLoadData(out, image) as c_int
}
extern "C" fn get_function(out: *mut CUfunction, module: CUmodule, name: *const c_char) -> c_int {
    amda_cuda::cuModuleGetFunction(out, module, name) as c_int
}
extern "C" fn unload_module(module: CUmodule) -> c_int {
    amda_cuda::cuModuleUnload(module) as c_int
}
#[allow(clippy::too_many_arguments)]
extern "C" fn launch_kernel(
    function: CUfunction,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    shared: c_uint,
    stream: CUstream,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> c_int {
    amda_cuda::cuLaunchKernel(
        function, gx, gy, gz, bx, by, bz, shared, stream, params, extra,
    ) as c_int
}

fn register_dispatch() {
    register_nccl_cuda_dispatch(NcclCudaDispatchTable {
        cuda_get_device_count: get_device_count,
        cuda_get_device: get_device,
        cuda_set_device: set_device,
        cuda_malloc: malloc,
        cuda_free: free,
        cuda_memcpy: memcpy,
        cuda_memcpy_peer: memcpy_peer,
        cuda_stream_synchronize: synchronize,
        cuda_device_can_access_peer: can_access_peer,
        cuda_device_enable_peer_access: enable_peer,
        cu_module_load_data: load_module,
        cu_module_get_function: get_function,
        cu_module_unload: unload_module,
        cu_launch_kernel: launch_kernel,
        cuda_stream_is_capturing: None,
        amda_alloc_coherent_peer_vram: None,
        amda_free_coherent_peer_vram: None,
        amda_ensure_peer_mapped: None,
        amda_is_hardware_backend: None,
    });
}

fn run_average<T: Copy + Default>(
    inputs: &[Vec<T>],
    datatype: NcclDataTypeT,
    output_len: usize,
    submit: impl Fn(usize, *mut c_void, *mut c_void, NcclCommT) -> NcclResultT,
) -> Vec<Vec<T>> {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    assert_eq!(std::mem::size_of::<T>(), datatype.elem_bytes());
    assert!(inputs.len() >= 2);
    assert!(inputs.iter().all(|input| !input.is_empty()));
    let runtime = Arc::new(Runtime::with_backend(Arc::new(
        MockBackend::with_device_count(inputs.len(), IsaTarget::Gfx942),
    )));
    install_cuda_runtime_override(Some(runtime));
    register_dispatch();

    let devices: Vec<i32> = (0..inputs.len() as i32).collect();
    let mut comms = vec![core::ptr::null_mut(); inputs.len()];
    assert_eq!(
        ncclCommInitAll(comms.as_mut_ptr(), devices.len() as i32, devices.as_ptr()),
        NcclResultT::ncclSuccess
    );

    let mut sends: Vec<*mut c_void> = vec![core::ptr::null_mut(); inputs.len()];
    let mut recvs: Vec<*mut c_void> = vec![core::ptr::null_mut(); inputs.len()];
    for (rank, input) in inputs.iter().enumerate() {
        assert_eq!(cudaSetDevice(rank as i32), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMalloc(&mut sends[rank], input.len() * datatype.elem_bytes()),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMalloc(&mut recvs[rank], output_len * datatype.elem_bytes()),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                sends[rank],
                input.as_ptr().cast(),
                std::mem::size_of_val(input.as_slice()),
                CudaMemcpyKind::HostToDevice,
            ),
            CudaErrorT::CudaSuccess
        );
    }

    assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
    for rank in 0..inputs.len() {
        assert_eq!(
            submit(rank, sends[rank], recvs[rank], comms[rank]),
            NcclResultT::ncclSuccess
        );
    }
    assert_eq!(ncclGroupEnd(), NcclResultT::ncclSuccess);

    let mut outputs = vec![vec![T::default(); output_len]; inputs.len()];
    for (rank, output) in outputs.iter_mut().enumerate() {
        assert_eq!(cudaSetDevice(rank as i32), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(
                output.as_mut_ptr().cast(),
                recvs[rank],
                output_len * datatype.elem_bytes(),
                CudaMemcpyKind::DeviceToHost,
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(cudaFree(sends[rank]), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(recvs[rank]), CudaErrorT::CudaSuccess);
        assert_eq!(ncclCommDestroy(comms[rank]), NcclResultT::ncclSuccess);
    }
    install_cuda_runtime_override(None);
    outputs
}

fn allreduce_one<T: Copy + Default>(inputs: &[T], datatype: NcclDataTypeT) -> Vec<T> {
    let per_rank: Vec<Vec<T>> = inputs.iter().map(|&value| vec![value]).collect();
    run_average(&per_rank, datatype, 1, |_, send, recv, comm| {
        ncclAllReduce(
            send,
            recv,
            1,
            datatype as c_int,
            NcclRedOpT::ncclAvg as c_int,
            comm,
            core::ptr::null_mut(),
        )
    })
    .into_iter()
    .map(|rank| rank[0])
    .collect()
}

#[test]
fn u8_average_does_not_wrap_before_division() {
    assert_eq!(
        allreduce_one(&[200u8, 200], NcclDataTypeT::ncclUint8),
        [200, 200]
    );
}

#[test]
fn f16_average_does_not_overflow_before_division() {
    // 0x78e2 is exactly 40000 in IEEE binary16; 40000 + 40000 overflows binary16.
    assert_eq!(
        allreduce_one(&[0x78e2u16, 0x78e2], NcclDataTypeT::ncclFloat16),
        [0x78e2, 0x78e2]
    );
}

#[test]
fn f32_average_does_not_overflow_before_division() {
    let outputs = allreduce_one(&[2e38f32, 2e38], NcclDataTypeT::ncclFloat32);
    for value in outputs {
        assert!(value.is_finite());
        assert!((value / 2e38f32 - 1.0).abs() < 1e-6, "observed {value}");
    }
}

#[test]
fn small_f32_average_remains_accurate() {
    assert_eq!(
        allreduce_one(&[2.0f32, 4.0], NcclDataTypeT::ncclFloat32),
        [3.0, 3.0]
    );
}

#[test]
fn integer_average_preserves_remainders() {
    assert_eq!(allreduce_one(&[1u8, 1], NcclDataTypeT::ncclUint8), [1, 1]);
}

#[test]
fn integer_average_preserves_three_rank_remainders() {
    assert_eq!(
        allreduce_one(&[1u8, 1, 1], NcclDataTypeT::ncclUint8),
        [1; 3]
    );
}

#[test]
fn other_integer_widths_do_not_wrap_before_division() {
    assert_eq!(
        allreduce_one(&[i8::MIN; 2], NcclDataTypeT::ncclInt8),
        [i8::MIN; 2]
    );
    assert_eq!(
        allreduce_one(&[u32::MAX; 2], NcclDataTypeT::ncclUint32),
        [u32::MAX; 2]
    );
    assert_eq!(
        allreduce_one(&[i32::MAX; 2], NcclDataTypeT::ncclInt32),
        [i32::MAX; 2]
    );
    assert_eq!(
        allreduce_one(&[u64::MAX; 2], NcclDataTypeT::ncclUint64),
        [u64::MAX; 2]
    );
    assert_eq!(
        allreduce_one(&[i64::MAX; 2], NcclDataTypeT::ncclInt64),
        [i64::MAX; 2]
    );
}

#[test]
fn other_float_widths_do_not_overflow_before_division() {
    // BF16(about 2e38) remains finite, but its two-rank sum does not.
    assert_eq!(
        allreduce_one(&[0x7f16u16; 2], NcclDataTypeT::ncclBfloat16),
        [0x7f16; 2]
    );
    assert_eq!(
        allreduce_one(&[1e308f64; 2], NcclDataTypeT::ncclFloat64),
        [1e308; 2]
    );
}

#[test]
fn f64_minimum_subnormal_average_preserves_nonzero_value() {
    let tiny = f64::from_bits(1);
    assert_eq!(
        allreduce_one(&[tiny, tiny], NcclDataTypeT::ncclFloat64),
        [tiny, tiny]
    );
}

#[test]
fn f64_three_rank_average_avoids_raw_sum_overflow() {
    let value = f64::MAX / 3.0;
    for got in allreduce_one(&[value; 3], NcclDataTypeT::ncclFloat64) {
        assert!(got.is_finite(), "observed {got}");
        assert!((got / value - 1.0).abs() < 1e-15, "observed {got}");
    }
}

#[test]
fn f64_nonfinite_inputs_keep_ieee_results() {
    for got in allreduce_one(&[f64::INFINITY; 2], NcclDataTypeT::ncclFloat64) {
        assert_eq!(got, f64::INFINITY);
    }
    for got in allreduce_one(
        &[f64::INFINITY, f64::NEG_INFINITY],
        NcclDataTypeT::ncclFloat64,
    ) {
        assert!(got.is_nan(), "observed {got}");
    }
}

#[test]
fn signed_i64_mixed_inputs_truncate_average_toward_zero() {
    assert_eq!(allreduce_one(&[2i64, -1], NcclDataTypeT::ncclInt64), [0; 2]);
    assert_eq!(allreduce_one(&[-2i64, 1], NcclDataTypeT::ncclInt64), [0; 2]);
}

#[test]
fn reduce_average_avoids_signed_overflow_at_nonzero_root() {
    let inputs = [vec![i8::MIN], vec![i8::MIN]];
    let got = run_average(
        &inputs,
        NcclDataTypeT::ncclInt8,
        1,
        |_, send, recv, comm| {
            ncclReduce(
                send,
                recv,
                1,
                NcclDataTypeT::ncclInt8 as c_int,
                NcclRedOpT::ncclAvg as c_int,
                1,
                comm,
                core::ptr::null_mut(),
            )
        },
    );
    assert_eq!(got[1], [i8::MIN]);
}

#[test]
fn reduce_scatter_average_avoids_unsigned_overflow() {
    let inputs = [vec![200u8, 200], vec![200, 200]];
    let got = run_average(
        &inputs,
        NcclDataTypeT::ncclUint8,
        1,
        |_, send, recv, comm| {
            ncclReduceScatter(
                send,
                recv,
                1,
                NcclDataTypeT::ncclUint8 as c_int,
                NcclRedOpT::ncclAvg as c_int,
                comm,
                core::ptr::null_mut(),
            )
        },
    );
    assert_eq!(got, [vec![200u8], vec![200]]);
}
