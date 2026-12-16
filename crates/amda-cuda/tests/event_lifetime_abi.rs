//! Exercise context ownership using the CUDA entry points and a single virtual device.
use amda_cuda::{CUresult::*, CudaErrorT::*, *};
use amda_elf::IsaTarget::Gfx1151;
use amda_hal::MockBackend;
use amda_runtime::Runtime;
use std::ptr::null_mut;
use std::sync::Arc;

#[track_caller]
fn ok(rc: CUresult) {
    assert_eq!(rc, CUDA_SUCCESS);
}

#[test]
fn event_records_belong_to_the_producer_and_waits_to_the_consumer() {
    let mock = Arc::new(MockBackend::with_isa(Gfx1151));
    install_cuda_runtime_override(Some(Arc::new(Runtime::with_backend(mock.clone()))));
    let (mut producer, mut consumer, mut stream, mut event) =
        (null_mut(), null_mut(), null_mut(), null_mut());
    ok(cuInit(0));
    ok(cuCtxCreate_v2(&mut producer, 0, 0));
    ok(cuEventCreate(&mut event, 0));
    ok(cuEventRecord(event, null_mut()));
    ok(cuEventQuery(event));

    ok(cuCtxCreate_v2(&mut consumer, 0, 0));
    ok(cuStreamCreate(&mut stream, 0));
    for target in [stream, null_mut()] {
        assert_eq!(cuEventRecord(event, target), CUDA_ERROR_INVALID_CONTEXT);
        ok(cuStreamWaitEvent(target, event, 0));
        ok(cuStreamSynchronize(target));
    }

    // Capture on the consumer's default stream must not enqueue a live wait on the producer.
    ok(cuStreamBeginCapture_v2(
        null_mut(),
        CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
    ));
    let before = mock.stats().barriers_processed;
    ok(cuStreamWaitEvent(null_mut(), event, 0));
    assert_eq!(mock.stats().barriers_processed, before);
    let mut graph = null_mut();
    ok(cuStreamEndCapture(null_mut(), &mut graph));
    ok(cuGraphDestroy(graph));

    ok(cuCtxDestroy_v2(producer));
    assert_eq!(cuEventQuery(event), CUDA_ERROR_INVALID_HANDLE);
    assert_eq!(
        cuStreamWaitEvent(stream, event, 0),
        CUDA_ERROR_INVALID_HANDLE
    );
    assert_eq!(cuEventDestroy_v2(event), CUDA_ERROR_INVALID_HANDLE);
    ok(cuStreamDestroy_v2(stream));

    ok(cuEventCreate(&mut event, 0));
    ok(cuEventRecord(event, null_mut()));
    ok(cuEventSynchronize(event));
    assert_eq!(cudaEventQuery(event), CudaSuccess);
    assert_eq!(cudaDeviceReset(), CudaSuccess);
    assert_eq!(cudaEventQuery(event), CudaErrorInvalidResourceHandle);
    ok(cuCtxDestroy_v2(consumer));

    // Only the final primary-context release should invalidate its events.
    let mut primary = null_mut();
    ok(cuDevicePrimaryCtxRetain(&mut primary, 0));
    ok(cuDevicePrimaryCtxRetain(&mut primary, 0));
    ok(cuCtxSetCurrent(primary));
    ok(cuEventCreate(&mut event, 0));
    ok(cuEventRecord(event, null_mut()));
    ok(cuDevicePrimaryCtxRelease_v2(0));
    ok(cuEventQuery(event));
    ok(cuDevicePrimaryCtxRelease_v2(0));
    assert_eq!(cuEventQuery(event), CUDA_ERROR_INVALID_HANDLE);
}
