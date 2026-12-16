use amda_cuda::{CUresult::*, CudaErrorT::*, *};
use amda_elf::IsaTarget::Gfx1151;
use amda_hal::MockBackend;
use amda_runtime::Runtime;
use std::ffi::CString;
use std::ptr::{from_mut, null_mut};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[track_caller]
fn ok(status: CUresult) {
    assert_eq!(status, CUDA_SUCCESS);
}

#[test]
fn query_completes_deferred_launch() {
    // Keep process-wide CUDA state and fusion settings independent of the caller.
    if std::env::var_os("AMDA_QUERY_CHILD").is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .env_clear()
            .envs([
                ("AMDA_QUERY_CHILD", "1"),
                ("AMDA_BACKEND", "mock"),
                ("AMDA_DISABLE_EXTERNAL_LLVM", "1"),
                ("AMDA_DISABLE_AOT", "1"),
            ])
            .args(["--exact", "query_completes_deferred_launch", "--nocapture"])
            .output()
            .unwrap();
        assert!(child.status.success(), "{child:?}");
        return;
    }

    // The Q4 symbol and parameter layout select deferred fusion. Only write a marker.
    let name = c"_Z21dequantize_block_q4_0I6__halfEvPKvPT_i";
    let ptx = CString::new(format!(
        ".version 7.8\n.target sm_80\n.address_size 64\n\
         .visible .entry {}(.param .u64 src, .param .u64 dst, .param .u32 n) {{\n\
         .reg .b64 %rd<2>; .reg .b32 %r<2>;\n\
         ld.param.u64 %rd1, [dst]; ld.param.u32 %r1, [n];\n\
         st.global.u32 [%rd1], %r1; ret; }}\n",
        name.to_str().unwrap()
    ))
    .unwrap();
    let mock = Arc::new(MockBackend::with_isa(Gfx1151));
    install_cuda_runtime_override(Some(Arc::new(Runtime::with_backend(mock.clone()))));
    let (mut ctx, mut stream, mut module, mut func) =
        (null_mut(), null_mut(), null_mut(), null_mut());
    ok(cuInit(0));
    ok(cuCtxCreate_v2(&mut ctx, 0, 0));
    ok(cuStreamCreate(&mut stream, 0));
    ok(cuModuleLoadData(&mut module, ptx.as_ptr().cast()));
    ok(cuModuleGetFunction(&mut func, module, name.as_ptr()));
    let mut src = 0;
    ok(cuMemAlloc_v2(&mut src, 64));

    for s in [stream, null_mut()] {
        for runtime in [false, true] {
            // Observe mapped memory directly. A synchronous copy could flush the pending work.
            let mut marker = 0u32;
            let host = from_mut(&mut marker).cast();
            ok(cuMemHostRegister_v2(host, size_of::<u32>(), 2));
            let mut dst = 0;
            ok(cuMemHostGetDevicePointer_v2(&mut dst, host, 0));
            let mut n = 1u32;
            let mut args = [
                from_mut(&mut src).cast(),
                from_mut(&mut dst).cast(),
                from_mut(&mut n).cast(),
            ];
            let before = mock.stats().kernels_dispatched;
            let status =
                cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s, args.as_mut_ptr(), null_mut());
            ok(status);
            assert_eq!(
                mock.stats().kernels_dispatched,
                before,
                "expected deferred launch"
            );
            let start = Instant::now();
            loop {
                let result = if runtime {
                    cudaStreamQuery(s) as i32
                } else {
                    cuStreamQuery(s) as i32
                };
                if result == CUDA_SUCCESS as i32 {
                    break;
                }
                assert_eq!(result, CUDA_ERROR_NOT_READY as i32);
                assert!(
                    start.elapsed() < Duration::from_secs(2),
                    "query made no progress"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                marker, 1,
                "premature success (runtime={runtime}, stream={s:p})"
            );
            assert_eq!(mock.stats().kernels_dispatched, before + 1);
            ok(cuMemHostUnregister(host));
        }
    }

    let mut dst = 0;
    ok(cuMemAlloc_v2(&mut dst, 64));
    let mut n = 1u32;
    let mut args = [
        from_mut(&mut src).cast(),
        from_mut(&mut dst).cast(),
        from_mut(&mut n).cast(),
    ];
    let mut launch = |s| {
        ok(cuLaunchKernel(
            func,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            s,
            args.as_mut_ptr(),
            null_mut(),
        ));
    };
    let before = mock.stats().kernels_dispatched;
    launch(null_mut());
    let mut other = null_mut();
    ok(cuCtxCreate_v2(&mut other, 0, 0));
    ok(cuStreamQuery(null_mut()));
    ok(cuCtxDestroy_v2(other));
    assert_eq!(mock.stats().kernels_dispatched, before);
    // Default aliases must see work in the original context.
    assert_eq!(
        cuStreamQuery(std::ptr::without_provenance_mut(1)),
        CUDA_ERROR_NOT_READY
    );
    assert_eq!(cudaDeviceSynchronize(), CudaSuccess);
    assert_eq!(mock.stats().kernels_dispatched, before + 1);
    ok(cuStreamQuery(null_mut()));

    for s in [stream, null_mut()] {
        ok(cuStreamBeginCapture_v2(
            s,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
        ));
        launch(s);
        assert_eq!(cuStreamQuery(s), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
        let mut graph = null_mut();
        assert_eq!(
            cuStreamEndCapture(s, &mut graph),
            CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
        );
        assert!(graph.is_null());
        ok(cuStreamQuery(s));
    }
    assert_eq!(mock.stats().kernels_dispatched, before + 1);

    // Replacing a deferred job and then synchronizing cannot overtake its replay.
    launch(stream);
    assert_eq!(cuStreamQuery(stream), CUDA_ERROR_NOT_READY);
    launch(stream);
    ok(cuStreamSynchronize(stream));
    assert_eq!(mock.stats().kernels_dispatched, before + 3);
    ok(cuStreamQuery(stream));
    // Later writes and reads cannot pass a deferred batch, including when
    // a query has transferred submission to the replay worker.
    let read_word = |ptr| {
        let mut word = 0u32;
        ok(cuMemcpyDtoH_v2(from_mut(&mut word).cast(), ptr, 4));
        word
    };
    for query in [false, true] {
        for fill in 0..3 {
            launch(null_mut());
            if query {
                assert_eq!(cuStreamQuery(null_mut()), CUDA_ERROR_NOT_READY);
            }
            match fill {
                0 => ok(cuMemsetD8_v2(dst, 2, 4)),
                1 => ok(cuMemsetD32_v2(dst, 0x02020202, 1)),
                _ => assert_eq!(cudaMemset(dst as *mut _, 2, 4), CudaSuccess),
            }
            assert_eq!(read_word(dst), 0x02020202, "fill {fill}, query={query}");
        }

        // Use two buffers on the same mock device to test the runtime peer API.
        launch(stream);
        if query {
            assert_eq!(cudaStreamQuery(stream), CudaErrorNotReady);
        }
        assert_eq!(
            cudaMemcpyPeerAsync(src as *mut _, 0, dst as *const _, 0, 4, stream),
            CudaSuccess
        );
        assert_eq!(read_word(src), 1, "peer copy, query={query}");
    }
    ok(cuMemFree_v2(dst));
    ok(cuStreamDestroy_v2(stream));
    assert_eq!(cuStreamQuery(stream), CUDA_ERROR_INVALID_HANDLE);
    assert_eq!(cudaStreamQuery(stream), CudaErrorInvalidResourceHandle);
    ok(cuMemFree_v2(src));
    ok(cuModuleUnload(module));
    ok(cuCtxDestroy_v2(ctx));
}
