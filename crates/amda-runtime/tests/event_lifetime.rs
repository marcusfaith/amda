//! Hold AQL barriers until the test advances a particular queue. The mock
//! executes each real packet, so a reset or freed dependency fails immediately.
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::*;
use amda_runtime::{Context, Runtime, Stream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

struct HostWait {
    entered: mpsc::Sender<SignalId>,
    release: mpsc::Receiver<()>,
}

struct Delayed {
    inner: MockBackend,
    packets: Mutex<Vec<(QueueId, BarrierAndPacket)>>,
    reject_next: AtomicBool,
    live: AtomicUsize,
    unreadable: Mutex<Option<SignalId>>,
    host_wait: Mutex<Option<HostWait>>,
}

fn setup() -> (Arc<Delayed>, Arc<Context>) {
    let backend = Arc::new(Delayed {
        inner: MockBackend::with_isa(IsaTarget::Gfx1151),
        packets: Mutex::default(),
        reject_next: AtomicBool::new(false),
        live: AtomicUsize::new(0),
        unreadable: Mutex::default(),
        host_wait: Mutex::default(),
    });
    let ctx = Runtime::with_backend(backend.clone())
        .create_context(0)
        .unwrap();
    (backend, ctx)
}

impl Delayed {
    #[track_caller]
    fn advance(&self, stream: Stream) -> BarrierAndPacket {
        let mut pending = self.packets.lock().unwrap();
        let i = pending
            .iter()
            .position(|(q, _)| *q == stream.queue_id)
            .unwrap();
        let (queue, packet) = pending.remove(i);
        drop(pending);
        self.inner
            .submit_aql_packet(queue, &packet.to_bytes())
            .unwrap();
        packet
    }
}

macro_rules! delegate {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        fn $name(&self, $($arg: $ty),*) -> Result<$ret, HalError> {
            self.inner.$name($($arg),*)
        }
    )*};
}

impl DeviceBackend for Delayed {
    fn devices(&self) -> &[DeviceInfo] {
        self.inner.devices()
    }

    delegate! {
        alloc_vram(d: usize, n: usize, a: usize) -> u64;
        free_vram(d: usize, p: u64) -> ();
        copy_htod(d: usize, dst: u64, src: &[u8]) -> ();
        copy_dtoh(d: usize, dst: &mut [u8], src: u64) -> ();
        copy_dtod(d: usize, dst: u64, src: u64, n: usize) -> ();
        create_queue(d: usize, n: usize) -> QueueId;
        destroy_queue(q: QueueId) -> ();
        signal_store(s: SignalId, v: i64) -> ();
        load_code_object(d: usize, bytes: &[u8]) -> CodeObjectId;
        unload_code_object(obj: CodeObjectId) -> ();
        get_kernel(obj: CodeObjectId, name: &str) -> (KernelHandle, KernelMetadata);
    }

    fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
        if *self.unreadable.lock().unwrap() == Some(signal) {
            return Err(HalError::ExecutionError("signal read failed".into()));
        }
        self.inner.signal_load(signal)
    }

    fn signal_wait(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
        let gate = self.host_wait.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.entered.send(signal).unwrap();
            gate.release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        self.inner.signal_wait(signal, value)
    }

    fn create_signal(&self, value: i64) -> Result<SignalId, HalError> {
        let signal = self.inner.create_signal(value)?;
        self.live.fetch_add(1, Relaxed);
        Ok(signal)
    }

    fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
        self.inner.destroy_signal(signal)?;
        self.live.fetch_sub(1, Relaxed);
        Ok(())
    }

    fn submit_aql_packet(&self, q: QueueId, raw: &[u8; 64]) -> Result<(), HalError> {
        if self.reject_next.swap(false, Relaxed) {
            return Err(HalError::ExecutionError(
                "rejected before publication".into(),
            ));
        }
        assert_eq!(raw[0], AqlPacketType::BarrierAnd as u8);
        self.packets
            .lock()
            .unwrap()
            .push((q, BarrierAndPacket::from_bytes(raw)));
        Ok(())
    }
}

#[test]
fn rerecord_on_waiting_queue_cannot_create_a_self_dependency() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    let event = ctx.create_event(0).unwrap();
    ctx.record_event(&event, None).unwrap();
    waiter.wait_event(&*b, &event).unwrap();
    let old = b.advance(ctx.default_stream()).completion_signal;
    ctx.record_event(&event, Some(waiter)).unwrap();
    let new = event.current_signal_id().unwrap();
    assert_ne!(new.0, old);
    assert_eq!(b.signal_load(SignalId(old)), Ok(0));
    let wait = b.advance(waiter);
    assert_eq!(wait.dep_signal[0], old);
    assert_ne!(wait.completion_signal, 0);
    assert_ne!(wait.completion_signal, new.0);
    assert!(!ctx.query_event(&event).unwrap());
    assert_eq!(b.advance(waiter).completion_signal, new.0);
    assert!(ctx.query_event(&event).unwrap());
    ctx.destroy_event(event).unwrap();
}

#[test]
fn destroy_preserves_all_waiters_until_the_last_barrier_completes() {
    let (b, ctx) = setup();
    let first = ctx.create_stream(0).unwrap();
    let second = ctx.create_stream(0).unwrap();
    for i in 0..64 {
        let event = ctx.create_event(0).unwrap();
        ctx.record_event(&event, None).unwrap();
        ctx.stream_wait_event(Some(first), &event).unwrap();
        ctx.stream_wait_event(Some(second), &event).unwrap();
        let producer = event.current_signal_id().unwrap();
        if i % 2 == 0 {
            b.advance(ctx.default_stream());
            ctx.destroy_event(event).unwrap();
        } else {
            ctx.destroy_event(event).unwrap();
            b.advance(ctx.default_stream());
        }
        assert_eq!(b.signal_load(producer), Ok(0));
        let later = b.advance(second);
        // Force a pool lookup while the first reader still needs the producer.
        let other = ctx.create_event(0).unwrap();
        ctx.record_event(&other, None).unwrap();
        assert_eq!(b.signal_load(producer), Ok(0));
        let earlier = b.advance(first);
        assert_eq!(earlier.dep_signal[0], producer.0);
        assert_eq!(later.dep_signal[0], producer.0);
        assert_ne!(earlier.completion_signal, later.completion_signal);
        b.advance(ctx.default_stream());
        ctx.destroy_event(other).unwrap();
    }
    // Reclamation must not require tearing down the context.
    assert!(b.live.load(Relaxed) < 16);
}

#[test]
fn replacing_an_in_flight_producer_keeps_the_old_wait_alive() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    let event = ctx.create_event(0).unwrap();
    ctx.record_event(&event, None).unwrap();
    ctx.stream_wait_event(Some(waiter), &event).unwrap();
    ctx.record_event(&event, None).unwrap();
    let old = b.advance(ctx.default_stream()).completion_signal;
    assert!(!ctx.query_event(&event).unwrap());
    // A second replacement exercises retirement after the first record finishes.
    ctx.record_event(&event, None).unwrap();
    assert_eq!(b.signal_load(SignalId(old)), Ok(0));
    assert_eq!(b.advance(waiter).dep_signal[0], old);
    b.advance(ctx.default_stream());
    b.advance(ctx.default_stream());
    ctx.destroy_event(event).unwrap();
}

#[test]
fn rejected_packets_preserve_the_previous_record() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    let event = ctx.create_event(0).unwrap();
    ctx.record_event(&event, None).unwrap();
    let old = event.current_signal_id();
    for completed in [false, true] {
        if completed {
            b.advance(ctx.default_stream());
        }
        b.reject_next.store(true, Relaxed);
        assert!(ctx.record_event(&event, None).is_err());
        assert_eq!(event.current_signal_id(), old);
        assert_eq!(ctx.query_event(&event).unwrap(), completed);
    }
    for _ in 0..64 {
        b.reject_next.store(true, Relaxed);
        assert!(ctx.stream_wait_event(Some(waiter), &event).is_err());
    }
    assert!(b.packets.lock().unwrap().is_empty());
    ctx.destroy_event(event).unwrap();
    assert!(b.live.load(Relaxed) < 16);
}

#[test]
fn unrecorded_and_captured_events_submit_no_live_wait() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    let event = ctx.create_event(0).unwrap();
    ctx.stream_wait_event(Some(waiter), &event).unwrap();
    assert!(b.packets.lock().unwrap().is_empty());
    ctx.record_event(&event, None).unwrap();
    ctx.stream_wait_event(Some(waiter), &event).unwrap();
    event.record_captured_noop();
    assert!(ctx.query_event(&event).unwrap());
    ctx.stream_wait_event(Some(waiter), &event).unwrap();
    ctx.destroy_event(event).unwrap();
    let producer = b.advance(ctx.default_stream());
    assert_eq!(b.advance(waiter).dep_signal[0], producer.completion_signal);
    assert!(b.packets.lock().unwrap().is_empty());
}

#[test]
fn a_blocked_host_wait_keeps_the_recording_it_started_with() {
    let (b, ctx) = setup();
    let event = ctx.create_event(0).unwrap();
    ctx.record_event(&event, None).unwrap();
    let old = event.current_signal_id().unwrap();
    let (entered, waiting) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    *b.host_wait.lock().unwrap() = Some(HostWait { entered, release });
    std::thread::scope(|scope| {
        let host = scope.spawn(|| ctx.synchronize_event(&event));
        assert_eq!(waiting.recv_timeout(Duration::from_secs(5)).unwrap(), old);
        b.advance(ctx.default_stream());
        ctx.record_event(&event, None).unwrap();
        ctx.record_event(&event, None).unwrap();
        assert_eq!(b.signal_load(old), Ok(0));
        resume.send(()).unwrap();
        host.join().unwrap().unwrap();
    });
    assert!(!ctx.query_event(&event).unwrap());
    b.advance(ctx.default_stream());
    b.advance(ctx.default_stream());
    ctx.destroy_event(event).unwrap();
}

#[test]
fn a_failed_signal_read_does_not_authorize_recycling() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    for i in 0..64 {
        let event = ctx.create_event(0).unwrap();
        ctx.record_event(&event, None).unwrap();
        ctx.stream_wait_event(Some(waiter), &event).unwrap();
        let old = SignalId(b.advance(ctx.default_stream()).completion_signal);
        let marker = SignalId(b.advance(waiter).completion_signal);
        *b.unreadable.lock().unwrap() = Some(if i % 2 == 0 { old } else { marker });
        ctx.destroy_event(event).unwrap();
        let next = ctx.create_event(0).unwrap();
        ctx.record_event(&next, None).unwrap();
        assert_eq!(b.inner.signal_load(old), Ok(0));
        if i % 2 != 0 {
            assert_eq!(b.inner.signal_load(marker), Ok(0));
        }
        *b.unreadable.lock().unwrap() = None;
        b.advance(ctx.default_stream());
        ctx.destroy_event(next).unwrap();
    }
    assert!(b.live.load(Relaxed) < 16);
}

#[test]
fn identical_signal_ids_on_independent_backends_do_not_alias() {
    let (a, owner) = setup();
    let (b, other) = setup();
    let event = owner.create_event(0).unwrap();
    let local = other.create_event(0).unwrap();
    owner.record_event(&event, None).unwrap();
    other.record_event(&local, None).unwrap();
    let id = event.current_signal_id().unwrap();
    assert_eq!(local.current_signal_id(), Some(id));
    // The foreign backend has a valid, already completed signal with this ID.
    b.advance(other.default_stream());
    assert_eq!(b.signal_load(id), Ok(0));
    assert_eq!(a.signal_load(id), Ok(1));

    let target = other.default_stream();
    assert!(event.query(&*b).is_err());
    assert!(event.synchronize(&*b).is_err());
    assert!(event.snapshot().unwrap().synchronize(&*b).is_err());
    assert!(target.wait_event(&*b, &event).is_err());
    assert!(event.record(&*b, target).is_err());
    assert!(other.query_event(&event).is_err());
    assert!(other.synchronize_event(&event).is_err());
    assert!(other.stream_wait_event(None, &event).is_err());
    assert!(other.record_event(&event, None).is_err());
    assert!(other.event_elapsed_ms(&local, &event).is_err());
    assert!(b.packets.lock().unwrap().is_empty());
    assert_eq!(b.live.load(Relaxed), 1);
    assert!(!owner.query_event(&event).unwrap());
    a.advance(owner.default_stream());
    assert!(owner.query_event(&event).unwrap());
    assert!(other.destroy_event(event).is_err());
    assert!(other.query_event(&local).unwrap());
    assert_eq!(other.pooled_signal_count(), 0);
    other.destroy_event(local).unwrap();
}

#[test]
fn pending_wait_outlives_producer_context_in_same_runtime() {
    let (b, unused) = setup();
    drop(unused);
    let runtime = Runtime::with_backend(b.clone());
    let producer = runtime.create_context(0).unwrap();
    let consumer = runtime.create_context(0).unwrap();
    let event = producer.create_event(0).unwrap();
    event.record(&*b, producer.default_stream()).unwrap();
    consumer.stream_wait_event(None, &event).unwrap();
    let id = SignalId(b.advance(producer.default_stream()).completion_signal);
    producer.destroy_event(event).unwrap();
    drop(producer);
    assert_eq!(b.signal_load(id), Ok(0));
    assert_eq!(b.advance(consumer.default_stream()).dep_signal[0], id.0);
    consumer
        .destroy_event(consumer.create_event(0).unwrap())
        .unwrap();
    assert_eq!(consumer.pooled_signal_count(), 2);
}

#[test]
fn destroying_standalone_event_transfers_pending_wait_to_context() {
    let (b, ctx) = setup();
    let waiter = ctx.create_stream(0).unwrap();
    let event = amda_runtime::Event::new_unrecorded(0);
    event.record(&*b, ctx.default_stream()).unwrap();
    waiter.wait_event(&*b, &event).unwrap();
    let id = SignalId(b.advance(ctx.default_stream()).completion_signal);
    ctx.destroy_event(event).unwrap();
    assert_eq!(ctx.pooled_signal_count(), 0);
    assert_eq!(b.signal_load(id), Ok(0));
    assert_eq!(b.advance(waiter).dep_signal[0], id.0);
    // Trigger reclamation after both queue references have gone away.
    ctx.destroy_event(ctx.create_event(0).unwrap()).unwrap();
    assert_eq!(ctx.pooled_signal_count(), 2);
    drop(ctx);
    assert_eq!(b.live.load(Relaxed), 0);
}

#[test]
fn a_concurrent_record_survives_an_earlier_stream_fence() {
    let (b, ctx) = setup();
    let stream = ctx.create_stream(0).unwrap();
    let event = ctx.create_event(0).unwrap();
    ctx.record_event(&event, Some(stream)).unwrap();
    b.advance(stream);

    let (entered, waiting) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    *b.host_wait.lock().unwrap() = Some(HostWait { entered, release });
    std::thread::scope(|scope| {
        let fence = scope.spawn(|| ctx.synchronize_stream(stream));
        let id = waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        ctx.record_event(&event, Some(stream)).unwrap();
        assert_eq!(b.advance(stream).completion_signal, id.0);
        resume.send(()).unwrap();
        fence.join().unwrap().unwrap();
    });
    // A failed submission must preserve the mark for the next full flush.
    b.reject_next.store(true, Relaxed);
    assert!(ctx.flush_dirty_queues().is_err());
    assert!(!ctx.query_event(&event).unwrap());
    let (entered, waiting) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    *b.host_wait.lock().unwrap() = Some(HostWait { entered, release });
    std::thread::scope(|scope| {
        let fence = scope.spawn(|| ctx.flush_dirty_queues());
        let id = waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        b.advance(stream);
        assert_eq!(b.advance(stream).completion_signal, id.0);
        resume.send(()).unwrap();
        fence.join().unwrap().unwrap();
    });
    assert!(ctx.query_event(&event).unwrap());
    ctx.destroy_event(event).unwrap();
}
