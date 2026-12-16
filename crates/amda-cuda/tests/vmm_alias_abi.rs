//! The CUDA entry point must reject a second live mapping to the same bytes.
//! Sequential remapping remains usable while backend aliases are unsupported.
use amda_cuda::{CUresult::*, *};
use amda_elf::IsaTarget::Gfx1151;
use amda_hal::MockBackend;
use amda_runtime::{Runtime, VMM_GRANULARITY};
use core::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

#[track_caller]
fn ok(result: CUresult) {
    assert_eq!(result, CUDA_SUCCESS);
}

#[test]
fn duplicate_physical_mapping_fails_without_disturbing_first_and_can_remap() {
    let backend = Arc::new(MockBackend::with_isa(Gfx1151));
    install_cuda_runtime_override(Some(Arc::new(Runtime::with_backend(backend))));
    ok(cuInit(0));
    let mut context = null_mut();
    ok(cuCtxCreate_v2(&mut context, 0, 0));

    let prop = CUmemAllocationProp {
        type_: CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        win32HandleMetaData: null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };
    let page = VMM_GRANULARITY;
    let mut base: CUdeviceptr = 0;
    ok(cuMemAddressReserve(&mut base, 2 * page, page, 0, 0));
    let second = base + page as u64;
    let mut handle: CUmemGenericAllocationHandle = 0;
    ok(cuMemCreate(&mut handle, page, &prop, 0));
    ok(cuMemMap(base, page, 0, handle, 0));

    let access = CUmemAccessDesc {
        location: prop.location,
        flags: CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    ok(cuMemSetAccess(base, page, &access, 1));
    let written = [0x6d_u8; 8];
    ok(cuMemcpyHtoD_v2(
        base + 13,
        written.as_ptr().cast::<c_void>(),
        written.len(),
    ));
    ok(cuCtxSynchronize());

    assert_eq!(
        cuMemMap(second, page, 0, handle, 0),
        CUDA_ERROR_INVALID_VALUE
    );
    let mut got = [0_u8; 8];
    ok(cuMemcpyDtoH_v2(
        got.as_mut_ptr().cast::<c_void>(),
        base + 13,
        got.len(),
    ));
    assert_eq!(got, written);

    ok(cuMemUnmap(base, page));
    ok(cuMemMap(second, page, 0, handle, 0));
    ok(cuMemSetAccess(second, page, &access, 1));
    got.fill(0);
    ok(cuMemcpyDtoH_v2(
        got.as_mut_ptr().cast::<c_void>(),
        second + 13,
        got.len(),
    ));
    assert_eq!(got, written);

    ok(cuMemUnmap(second, page));
    ok(cuMemRelease(handle));
    ok(cuMemAddressFree(base, 2 * page));
    ok(cuCtxDestroy_v2(context));
    install_cuda_runtime_override(None);
}
