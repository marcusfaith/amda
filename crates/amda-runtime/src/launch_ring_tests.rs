//! Fault-injection checks for the kernarg ring's segment ownership.
//! Include this file as a child module of launch.rs for access to KernargRing.

use super::*;
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{CodeObjectId, DeviceInfo, HalError, KernelHandle, MockBackend};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

struct FaultBackend {
    inner: MockBackend,
    reject_submit: AtomicBool,
    reject_after_submit: AtomicBool,
    reject_signal: AtomicBool,
    packets: Mutex<Vec<BarrierAndPacket>>,
}

impl FaultBackend {
    fn new() -> Self {
        Self {
            inner: MockBackend::with_isa(IsaTarget::Gfx1151),
            reject_submit: AtomicBool::new(false),
            reject_after_submit: AtomicBool::new(false),
            reject_signal: AtomicBool::new(false),
            packets: Mutex::new(Vec::new()),
        }
    }
}

impl DeviceBackend for FaultBackend {
    fn devices(&self) -> &[DeviceInfo] {
        self.inner.devices()
    }

    fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
        self.inner.alloc_vram(device, size, align)
    }

    fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
        self.inner.free_vram(device, ptr)
    }

    fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
        self.inner.copy_htod(device, dst, src)
    }

    fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
        self.inner.copy_dtoh(device, dst, src)
    }

    fn copy_dtod(&self, device: usize, dst: u64, src: u64, size: usize) -> Result<(), HalError> {
        self.inner.copy_dtod(device, dst, src, size)
    }

    fn create_queue(&self, device: usize, size: usize) -> Result<QueueId, HalError> {
        self.inner.create_queue(device, size)
    }

    fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
        self.inner.destroy_queue(queue)
    }

    fn create_signal(&self, value: i64) -> Result<SignalId, HalError> {
        if self.reject_signal.swap(false, SeqCst) {
            return Err(HalError::ExecutionError(
                "injected signal allocation failure".into(),
            ));
        }
        self.inner.create_signal(value)
    }

    fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
        self.inner.destroy_signal(signal)
    }

    fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
        self.inner.signal_store(signal, value)
    }

    fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
        self.inner.signal_load(signal)
    }

    fn signal_wait(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
        if self.inner.signal_load(signal)? == value {
            Ok(())
        } else {
            Err(HalError::ExecutionError(
                "injected pending fence timeout".into(),
            ))
        }
    }

    fn load_code_object(&self, device: usize, code: &[u8]) -> Result<CodeObjectId, HalError> {
        self.inner.load_code_object(device, code)
    }

    fn unload_code_object(&self, object: CodeObjectId) -> Result<(), HalError> {
        self.inner.unload_code_object(object)
    }

    fn get_kernel(
        &self,
        object: CodeObjectId,
        name: &str,
    ) -> Result<(KernelHandle, KernelMetadata), HalError> {
        self.inner.get_kernel(object, name)
    }

    fn submit_aql_packet(&self, _queue: QueueId, bytes: &[u8; 64]) -> Result<(), HalError> {
        if self.reject_submit.swap(false, SeqCst) {
            return Err(HalError::ExecutionError(
                "injected fence submission failure".into(),
            ));
        }
        self.packets
            .lock()
            .unwrap()
            .push(BarrierAndPacket::from_bytes(bytes));
        if self.reject_after_submit.swap(false, SeqCst) {
            return Err(HalError::ExecutionError(
                "injected error after publication".into(),
            ));
        }
        Ok(())
    }
}

fn setup() -> (
    FaultBackend,
    Mutex<Vec<SignalId>>,
    QueueId,
    KernargRing,
    u64,
) {
    let backend = FaultBackend::new();
    let pool = Mutex::new(Vec::new());
    let queue = backend.create_queue(0, 64).unwrap();
    let capacity = KERNARG_RING_SEGMENTS * 1024;
    let base = backend.alloc_vram(0, capacity, 256).unwrap();
    let ring = KernargRing::new(base, capacity);
    (backend, pool, queue, ring, base)
}

fn fill_one_lap(
    backend: &FaultBackend,
    pool: &Mutex<Vec<SignalId>>,
    queue: QueueId,
    ring: &mut KernargRing,
    base: u64,
) {
    for i in 0..KERNARG_RING_SEGMENTS {
        let addr = ring.reserve(backend, pool, 1024, queue).unwrap().unwrap().0;
        assert_eq!(addr, base + 1024 * i as u64);
    }
}

#[test]
fn timeout_retains_the_original_fence_across_retries() {
    let (backend, pool, queue, mut ring, base) = setup();
    fill_one_lap(&backend, &pool, queue, &mut ring, base);
    let original = SignalId(backend.packets.lock().unwrap()[0].completion_signal);
    assert_eq!(backend.signal_load(original), Ok(1));

    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    assert_eq!(backend.signal_load(original), Ok(1));
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    assert_eq!(backend.signal_load(original), Ok(1));

    backend.signal_store(original, 0).unwrap();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
}

#[test]
fn rejected_fence_submission_keeps_the_segment_pending() {
    let (backend, pool, queue, mut ring, base) = setup();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
    backend.reject_submit.store(true, SeqCst);

    // The segment transition cannot forget the queue that used the first block.
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    assert_eq!(backend.packets.lock().unwrap().len(), 0);
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base + 1024
    );
    let first_fence = SignalId(backend.packets.lock().unwrap()[0].completion_signal);
    assert_eq!(backend.signal_load(first_fence), Ok(1));

    for i in 2..KERNARG_RING_SEGMENTS {
        assert_eq!(
            ring.reserve(&backend, &pool, 1024, queue)
                .unwrap()
                .unwrap()
                .0,
            base + 1024 * i as u64
        );
    }
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    assert_eq!(backend.signal_load(first_fence), Ok(1));
    backend.signal_store(first_fence, 0).unwrap();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
}

#[test]
fn failed_signal_allocation_retries_the_segment_fence() {
    let (backend, pool, queue, mut ring, base) = setup();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
    backend.reject_signal.store(true, SeqCst);

    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    assert_eq!(backend.packets.lock().unwrap().len(), 0);
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base + 1024
    );
    let first_fence = SignalId(backend.packets.lock().unwrap()[0].completion_signal);
    assert_eq!(backend.signal_load(first_fence), Ok(1));
}

#[test]
fn ambiguous_submission_keeps_the_queue_and_quarantines_its_marker() {
    let (backend, pool, queue, mut ring, base) = setup();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
    backend.reject_after_submit.store(true, SeqCst);
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    let first = SignalId(backend.packets.lock().unwrap()[0].completion_signal);
    assert_eq!(backend.signal_load(first), Ok(1));
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base + 1024
    );
    let second = SignalId(backend.packets.lock().unwrap()[1].completion_signal);
    assert_ne!(first, second);
    for _ in 2..KERNARG_RING_SEGMENTS {
        ring.reserve(&backend, &pool, 1024, queue).unwrap();
    }
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    backend.signal_store(first, 0).unwrap();
    assert!(ring.reserve(&backend, &pool, 1024, queue).is_err());
    backend.signal_store(second, 0).unwrap();
    assert_eq!(
        ring.reserve(&backend, &pool, 1024, queue)
            .unwrap()
            .unwrap()
            .0,
        base
    );
    // A marker from an ambiguous submission was never put back into the pool.
    assert_eq!(backend.signal_load(first), Ok(0));
}

#[test]
fn drain_keeps_fences_when_completion_cannot_be_confirmed() {
    let (backend, pool, queue, mut ring, base) = setup();
    fill_one_lap(&backend, &pool, queue, &mut ring, base);
    let first = SignalId(backend.packets.lock().unwrap()[0].completion_signal);
    assert!(ring.drain(&backend, &pool).is_err());
    assert_eq!(backend.signal_load(first), Ok(1));
    assert!(ring.outstanding_fences() > 0);
    assert!(ring.drain(&backend, &pool).is_err());
    assert_eq!(backend.signal_load(first), Ok(1));
}
