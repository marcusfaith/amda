//! Check emitted AQL packets, including the in-place graph patch path.
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::*;
use amda_runtime::{pack_kernargs, Context, ExecutionGraph, KernelFunction, Runtime, RuntimeError};
use std::sync::{Arc, Mutex};

struct Recorder {
    mock: MockBackend,
    sizes: Mutex<Vec<u32>>,
}

macro_rules! delegate {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        fn $name(&self, $($arg: $ty),*) -> Result<$ret, HalError> {
            self.mock.$name($($arg),*)
        }
    )*};
}

impl DeviceBackend for Recorder {
    fn devices(&self) -> &[DeviceInfo] {
        self.mock.devices()
    }

    delegate! {
        alloc_vram(d: usize, n: usize, a: usize) -> u64;
        free_vram(d: usize, p: u64) -> ();
        copy_htod(d: usize, dst: u64, src: &[u8]) -> ();
        copy_dtoh(d: usize, dst: &mut [u8], src: u64) -> ();
        copy_dtod(d: usize, dst: u64, src: u64, n: usize) -> ();
        create_queue(d: usize, n: usize) -> QueueId;
        destroy_queue(q: QueueId) -> ();
        create_signal(v: i64) -> SignalId;
        destroy_signal(s: SignalId) -> ();
        signal_store(s: SignalId, v: i64) -> ();
        signal_load(s: SignalId) -> i64;
        signal_wait(s: SignalId, v: i64) -> ();
        load_code_object(d: usize, bytes: &[u8]) -> CodeObjectId;
        unload_code_object(obj: CodeObjectId) -> ();
        get_kernel(obj: CodeObjectId, name: &str) -> (KernelHandle, KernelMetadata);
    }

    fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
        if packet[0] == AqlPacketType::KernelDispatch as u8 {
            // Read the wire field independently of the runtime's packet encoder.
            let bytes = u32::from_le_bytes(packet[28..32].try_into().unwrap());
            self.sizes.lock().unwrap().push(bytes);
            // A regression must not let the mock allocate u32::MAX bytes.
            assert!(bytes <= self.devices()[0].features.lds_bytes_per_cu);
        }
        self.mock.submit_aql_packet(queue, packet)
    }
}

fn with_kernel(test: impl FnOnce(&Context, &KernelFunction, &Recorder, u64)) {
    let backend = Arc::new(Recorder {
        mock: MockBackend::with_isa(IsaTarget::Gfx1151),
        sizes: Mutex::default(),
    });
    let ctx = Runtime::with_backend(backend.clone())
        .create_context(0)
        .unwrap();
    let ptx = br#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry shared_test(.param .u64 dst, .param .u32 offset) {
            .shared .align 16 .b8 buf[1024];
            .reg .b32 %r<4>;
            .reg .b64 %rd<2>;
            ld.param.u64 %rd1, [dst];
            ld.param.u32 %r0, [offset];
            mov.u32 %r1, buf;
            add.u32 %r1, %r1, %r0;
            mov.u32 %r2, 5;
            st.shared.b32 [%r1], %r2;
            bar.sync 0;
            ld.shared.b32 %r3, [%r1];
            st.global.u32 [%rd1], %r3;
            ret;
        }
    "#;
    let module = ctx.load_module(ptx).unwrap();
    let f = module.get_function("shared_test").unwrap();
    assert_eq!(f.metadata.group_segment_fixed_size, 1024);
    let dst = ctx.alloc(4).unwrap();
    test(&ctx, &f, &backend, dst);
    ctx.free(dst).unwrap();
    ctx.unload_module(module).unwrap();
}

#[test]
fn blocking_and_async_packets_include_static_and_dynamic_storage() {
    with_kernel(|ctx, f, backend, dst| {
        let limit = backend.devices()[0].features.lds_bytes_per_cu;
        let args: &[&[u8]] = &[&dst.to_le_bytes(), &[0; 4]];
        for sync in [true, false] {
            ctx.set_sync_launch(sync);
            for dynamic in [0, 4, 1024, 2048, limit - 1024] {
                ctx.launch_kernel(f, [1; 3], [1; 3], dynamic, None, args)
                    .unwrap();
            }
            if !amda_runtime::profile_enabled() {
                assert_eq!(ctx.dirty_queue_count(), usize::from(!sync));
            }
            ctx.synchronize().unwrap();
        }
        let expected = [1024, 1028, 2048, 3072, limit];
        assert_eq!(*backend.sizes.lock().unwrap(), expected.repeat(2));
    });
}

#[test]
fn last_word_of_dynamic_storage_is_addressable() {
    with_kernel(|ctx, f, _, dst| {
        // The mock interprets shared addresses as offsets into the packet allocation.
        let args: &[&[u8]] = &[&dst.to_le_bytes(), &2044u32.to_le_bytes()];
        ctx.launch_kernel(f, [1; 3], [1; 3], 1024, None, args)
            .unwrap();
        let mut word = [0; 4];
        ctx.copy_dtoh(&mut word, dst).unwrap();
        assert_eq!(u32::from_le_bytes(word), 5);
    });
}

fn graph(f: &KernelFunction, dst: u64, dynamic: u32) -> Result<ExecutionGraph, RuntimeError> {
    let mut g = ExecutionGraph::new();
    let ka = pack_kernargs(&f.metadata, &[&dst.to_le_bytes(), &[0; 4]])?;
    g.add_kernel_node(f, [1; 3], [1; 3], dynamic, ka, &[])?;
    Ok(g)
}

#[test]
fn graph_replays_and_updates_the_combined_size() {
    with_kernel(|ctx, f, backend, dst| {
        let exec = ctx
            .instantiate_graph(&graph(f, dst, 1024).unwrap())
            .unwrap();
        for _ in 0..2 {
            ctx.launch_graph(&exec, None).unwrap();
        }
        ctx.synchronize().unwrap();
        let limit = backend.devices()[0].features.lds_bytes_per_cu;
        for dynamic in [2048, 0, 4, limit - 1024] {
            let updated = graph(f, dst, dynamic).unwrap();
            assert!(ctx.try_update_graph_in_place(&exec, &updated).unwrap());
            ctx.launch_graph(&exec, None).unwrap();
            ctx.synchronize().unwrap();
        }
        assert_eq!(
            *backend.sizes.lock().unwrap(),
            [2048, 2048, 3072, 1024, 1028, limit]
        );
    });
}

#[test]
fn invalid_sizes_are_rejected_before_dispatch() {
    with_kernel(|ctx, f, backend, dst| {
        let args: &[&[u8]] = &[&dst.to_le_bytes(), &[0; 4]];
        let limit = backend.devices()[0].features.lds_bytes_per_cu;
        for dynamic in [limit - 1024 + 1, u32::MAX] {
            for sync in [true, false] {
                ctx.set_sync_launch(sync);
                let launch = ctx.launch_kernel(f, [1; 3], [1; 3], dynamic, None, args);
                assert!(matches!(launch, Err(RuntimeError::InvalidArgument(_))));
            }
        }
        assert!(backend.sizes.lock().unwrap().is_empty());
    });
}

#[test]
fn invalid_graph_sizes_leave_the_previous_executable_intact() {
    with_kernel(|ctx, f, backend, dst| {
        let exec = ctx
            .instantiate_graph(&graph(f, dst, 1024).unwrap())
            .unwrap();
        let limit = backend.devices()[0].features.lds_bytes_per_cu;
        for dynamic in [limit - 1024 + 1, u32::MAX] {
            let build = graph(f, dst, dynamic).and_then(|g| ctx.instantiate_graph(&g));
            assert!(matches!(build, Err(RuntimeError::InvalidArgument(_))));
            let update =
                graph(f, dst, dynamic).and_then(|g| ctx.try_update_graph_in_place(&exec, &g));
            assert!(matches!(update, Err(RuntimeError::InvalidArgument(_))));
        }
        assert!(backend.sizes.lock().unwrap().is_empty());
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(*backend.sizes.lock().unwrap(), [2048]);
    });
}
