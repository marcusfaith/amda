//! End-to-end SGEMV zero-alpha regression on the virtual CUDA backend.

use amda_cublas::{
    cublasCreate_v2, cublasDestroy_v2, cublasSgemv_v2, register_cuda_dispatch, CUcontext,
    CUfunction, CUmodule, CUstream, CublasHandleT, CublasOperationT, CublasStatusT,
    CudaDispatchTable,
};
use amda_cuda::{cudaFree, cudaMalloc, cudaMemcpy, cudaSetDevice, CudaErrorT, CudaMemcpyKind};
use core::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::Mutex;

static SGEMV_TEST_LOCK: Mutex<()> = Mutex::new(());

extern "C" fn set_device(device: c_int) -> c_int {
    cudaSetDevice(device) as c_int
}
extern "C" fn get_context(context: *mut CUcontext) -> c_int {
    amda_cuda::cuCtxGetCurrent(context) as c_int
}
extern "C" fn load_module(module: *mut CUmodule, image: *const c_void) -> c_int {
    amda_cuda::cuModuleLoadData(module, image) as c_int
}
extern "C" fn get_function(
    function: *mut CUfunction,
    module: CUmodule,
    name: *const c_char,
) -> c_int {
    amda_cuda::cuModuleGetFunction(function, module, name) as c_int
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

fn setup() -> CublasHandleT {
    register_cuda_dispatch(CudaDispatchTable {
        cuda_set_device: set_device,
        cu_ctx_get_current: get_context,
        cu_module_load_data: load_module,
        cu_module_get_function: get_function,
        cu_module_unload: unload_module,
        cu_launch_kernel: launch_kernel,
    });
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let mut handle = core::ptr::null_mut();
    assert_eq!(
        cublasCreate_v2(&mut handle),
        CublasStatusT::CUBLAS_STATUS_SUCCESS
    );
    handle
}

fn upload(data: &[f32]) -> *mut c_void {
    let mut ptr = core::ptr::null_mut();
    assert_eq!(
        cudaMalloc(&mut ptr, data.len().max(1) * 4),
        CudaErrorT::CudaSuccess
    );
    if !data.is_empty() {
        assert_eq!(
            cudaMemcpy(
                ptr,
                data.as_ptr().cast(),
                std::mem::size_of_val(data),
                CudaMemcpyKind::HostToDevice,
            ),
            CudaErrorT::CudaSuccess
        );
    }
    ptr
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    op: CublasOperationT,
    m: i32,
    n: i32,
    lda: i32,
    alpha: f32,
    a: &[f32],
    x: &[f32],
    incx: i32,
    beta: f32,
    y: &[f32],
    incy: i32,
) -> Vec<f32> {
    let _guard = SGEMV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let handle = setup();
    let d_a = upload(a);
    let d_x = upload(x);
    let d_y = upload(y);
    assert_eq!(
        cublasSgemv_v2(
            handle,
            op,
            m,
            n,
            &alpha,
            d_a.cast(),
            lda,
            d_x.cast(),
            incx,
            &beta,
            d_y.cast(),
            incy,
        ),
        CublasStatusT::CUBLAS_STATUS_SUCCESS,
    );
    let mut result = vec![0.0f32; y.len()];
    assert_eq!(
        cudaMemcpy(
            result.as_mut_ptr().cast(),
            d_y,
            std::mem::size_of_val(y),
            CudaMemcpyKind::DeviceToHost,
        ),
        CudaErrorT::CudaSuccess,
    );
    for ptr in [d_a, d_x, d_y] {
        assert_eq!(cudaFree(ptr), CudaErrorT::CudaSuccess);
    }
    assert_eq!(
        cublasDestroy_v2(handle),
        CublasStatusT::CUBLAS_STATUS_SUCCESS
    );
    result
}

#[test]
fn zero_alpha_unit_stride_skips_nonfinite_operands() {
    for op in [
        CublasOperationT::CUBLAS_OP_N,
        CublasOperationT::CUBLAS_OP_T,
        CublasOperationT::CUBLAS_OP_C,
    ] {
        let got = run_case(
            op,
            1,
            1,
            1,
            0.0,
            &[f32::INFINITY],
            &[1.0],
            1,
            2.0,
            &[5.0],
            1,
        );
        assert_eq!(got, [10.0], "op={op:?}");
    }
}

#[test]
fn zero_alpha_negative_x_stride_scales_only_y_elements() {
    let got = run_case(
        CublasOperationT::CUBLAS_OP_N,
        2,
        2,
        2,
        -0.0,
        &[f32::INFINITY; 4],
        &[1.0, 99.0, 1.0],
        -2,
        2.0,
        &[5.0, -777.0, 7.0],
        2,
    );
    assert_eq!(got, [10.0, -777.0, 14.0]);
}

#[test]
fn zero_alpha_transpose_negative_y_stride_skips_nan_operands() {
    for op in [CublasOperationT::CUBLAS_OP_T, CublasOperationT::CUBLAS_OP_C] {
        let got = run_case(
            op,
            2,
            2,
            2,
            0.0,
            &[f32::NAN; 4],
            &[1.0, 99.0, 1.0],
            2,
            2.0,
            &[4.0, -777.0, 3.0],
            -2,
        );
        assert_eq!(got, [8.0, -777.0, 6.0], "op={op:?}");
    }
}

#[test]
fn zero_alpha_and_zero_beta_never_read_nan_y() {
    let got = run_case(
        CublasOperationT::CUBLAS_OP_N,
        2,
        2,
        2,
        -0.0,
        &[f32::INFINITY; 4],
        &[1.0, 99.0, 1.0],
        2,
        0.0,
        &[f32::NAN, -777.0, f32::NAN],
        2,
    );
    assert_eq!(got, [0.0, -777.0, 0.0]);
}

#[test]
fn nonzero_alpha_strided_dot_product_still_runs() {
    let got = run_case(
        CublasOperationT::CUBLAS_OP_N,
        2,
        2,
        2,
        2.0,
        &[1.0, 2.0, 3.0, 4.0],
        &[5.0, 99.0, 6.0],
        2,
        1.0,
        &[1.0, -777.0, 1.0],
        2,
    );
    assert_eq!(got, [47.0, -777.0, 69.0]);
}
