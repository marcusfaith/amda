//! Exercise driver and registered runtime functions against the same mock device.
use amda_cuda::{CUresult::*, CudaErrorT::*, *};
use amda_elf::IsaTarget::Gfx1151;
use amda_hal::MockBackend;
use amda_runtime::Runtime;
use std::ffi::{c_void, CString};
use std::ptr::{from_mut, null_mut};
use std::sync::Arc;

extern "C" fn stub() {}

#[test]
fn shared_memory_is_consistent_across_cuda_interfaces() {
    let backend = Arc::new(MockBackend::with_isa(Gfx1151));
    let rt = Arc::new(Runtime::with_backend(backend.clone()));
    let limit = rt.devices()[0].features.lds_bytes_per_cu as i32;
    let compute_units = rt.devices()[0].features.compute_units as i32;
    install_cuda_runtime_override(Some(rt));
    let ptx = CString::new(
        r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry dynamic(.param .u64 dst) {
            .shared .align 16 .b8 fixed[17];
            .extern .shared .align 4 .b32 first[];
            .extern .shared .align 64 .b8 second[];
            .reg .b32 %r<4>;
            .reg .b64 %rd<2>;
            ld.param.u64 %rd1, [dst];
            mov.u32 %r0, first;
            mov.u32 %r1, second;
            st.shared.b32 [%r0], %r1;
            bar.sync 0;
            ld.shared.b32 %r2, [%r1];
            st.global.u32 [%rd1], %r2;
            ret;
        }
    "#,
    )
    .unwrap();
    let name = c"dynamic";
    let mut ctx = null_mut();
    let mut module = null_mut();
    let mut func = null_mut();
    assert_eq!(cuInit(0), CUDA_SUCCESS);
    assert_eq!(cuCtxCreate_v2(&mut ctx, 0, 0), CUDA_SUCCESS);
    assert_eq!(
        cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
        CUDA_SUCCESS
    );
    assert_eq!(
        cuModuleGetFunction(&mut func, module, name.as_ptr()),
        CUDA_SUCCESS
    );
    let max = limit - 64;
    let attr = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
    let mut value = 0;
    assert_eq!(cuFuncGetAttribute(&mut value, attr, func), CUDA_SUCCESS);
    assert_eq!(value, max);
    assert_eq!(cuFuncSetAttribute(func, attr, max), CUDA_SUCCESS);
    assert_eq!(
        cuFuncSetAttribute(func, attr, max + 1),
        CUDA_ERROR_INVALID_VALUE
    );

    let fat = __cudaRegisterFatBinary(ptx.as_ptr().cast_mut().cast());
    assert!(!fat.is_null());
    __cudaRegisterFatBinaryEnd(fat);
    let host = stub as *const c_void;
    __cudaRegisterFunction(
        fat,
        host.cast(),
        name.as_ptr().cast_mut(),
        name.as_ptr(),
        -1,
        null_mut(),
        null_mut(),
        null_mut(),
        null_mut(),
        null_mut(),
    );
    let mut info = CudaFuncAttributes::default();
    assert_eq!(cudaFuncGetAttributes(&mut info, host), CudaSuccess);
    assert_eq!(info.sharedSizeBytes, 64);
    assert_eq!(info.maxDynamicSharedSizeBytes, max);
    let attr = CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize;
    assert_eq!(cudaFuncSetAttribute(host, attr, max), CudaSuccess);
    assert_eq!(
        cudaFuncSetAttribute(host, attr, max + 1),
        CudaErrorInvalidValue
    );
    for (dynamic, expected) in [(limit / 2, 1), (max, 1), (max + 1, 0)] {
        let mut blocks = -1;
        assert_eq!(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mut blocks, host, 32, dynamic as usize),
            CudaSuccess
        );
        assert_eq!(blocks, expected);
        let (mut grid, mut block) = (0, 0);
        assert_eq!(
            cudaOccupancyMaxPotentialBlockSize(&mut grid, &mut block, host, dynamic as usize, 256),
            CudaSuccess
        );
        assert_eq!(grid, expected * compute_units);
    }

    let mut dst = 0;
    assert_eq!(cuMemAlloc_v2(&mut dst, 4), CUDA_SUCCESS);
    let args = &mut [from_mut(&mut dst).cast()];
    // Reject oversized explicit graph nodes before they can become part of a graph.
    let (mut graph, mut node) = (null_mut(), null_mut());
    assert_eq!(cuGraphCreate(&mut graph, 0), CUDA_SUCCESS);
    let mut params = CudaKernelNodeParams {
        func,
        grid_dim_x: 1,
        grid_dim_y: 1,
        grid_dim_z: 1,
        block_dim_x: 1,
        block_dim_y: 1,
        block_dim_z: 1,
        shared_mem_bytes: max as u32 + 1,
        kernel_params: args.as_mut_ptr(),
        extra: null_mut(),
    };
    assert_eq!(
        cuGraphAddKernelNode(&mut node, graph, std::ptr::null(), 0, &params),
        CUDA_ERROR_INVALID_VALUE
    );
    assert!(node.is_null());
    params.shared_mem_bytes -= 1;
    assert_eq!(
        cuGraphAddKernelNode(&mut node, graph, std::ptr::null(), 0, &params),
        CUDA_SUCCESS
    );
    assert_eq!(cuGraphDestroy(graph), CUDA_SUCCESS);

    let one = Dim3 { x: 1, y: 1, z: 1 };
    let mut launch = |n| cudaLaunchKernel(host, one, one, args.as_mut_ptr(), n, null_mut());
    let before = backend.stats().kernels_dispatched;
    for n in [(max + 1) as usize, u32::MAX as usize, usize::MAX] {
        assert_eq!(launch(n), CudaErrorInvalidValue);
    }
    assert_eq!(backend.stats().kernels_dispatched, before);
    // A four-byte tail at offset 64 must hold a value shared by both aliases.
    for n in [4, max as usize] {
        assert_eq!(launch(n), CudaSuccess);
        let mut out = 0u32;
        assert_eq!(
            cuMemcpyDtoH_v2(from_mut(&mut out).cast(), dst, 4),
            CUDA_SUCCESS
        );
        assert_eq!(out, 64);
    }
    assert_eq!(cuMemFree_v2(dst), CUDA_SUCCESS);
    __cudaUnregisterFatBinary(fat);
    assert_eq!(cuModuleUnload(module), CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUDA_SUCCESS);
}
