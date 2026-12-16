//! Constructor failures must release resources allocated before the default queue.
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{
    CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, MockBackend, QueueId, SignalId,
};
use amda_runtime::{Runtime, RuntimeError};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const RING_BYTES: usize = 4 << 20;

#[derive(Default)]
struct LiveResources {
    allocations: HashMap<u64, usize>,
    signals: HashSet<SignalId>,
    queues: HashSet<QueueId>,
}

struct FaultBackend {
    inner: MockBackend,
    devices: Vec<DeviceInfo>,
    live: Mutex<LiveResources>,
    reject_queue: AtomicBool,
    reject_ring: AtomicBool,
    reject_signal_attempt: AtomicUsize,
    signal_attempts: AtomicUsize,
    queue_attempts: AtomicUsize,
    ring_allocated: AtomicUsize,
    ring_freed: AtomicUsize,
}

impl FaultBackend {
    fn new() -> Self {
        let inner = MockBackend::with_isa(IsaTarget::Gfx1151);
        let mut devices = inner.devices().to_vec();
        devices[0].backend_name = "kfd";
        Self {
            inner,
            devices,
            live: Mutex::new(LiveResources::default()),
            reject_queue: AtomicBool::new(false),
            reject_ring: AtomicBool::new(false),
            reject_signal_attempt: AtomicUsize::new(usize::MAX),
            signal_attempts: AtomicUsize::new(0),
            queue_attempts: AtomicUsize::new(0),
            ring_allocated: AtomicUsize::new(0),
            ring_freed: AtomicUsize::new(0),
        }
    }

    fn live_counts(&self) -> (usize, usize, usize) {
        let live = self.live.lock().unwrap();
        (
            live.allocations.len(),
            live.signals.len(),
            live.queues.len(),
        )
    }

    fn ring_count(&self) -> usize {
        self.live
            .lock()
            .unwrap()
            .allocations
            .values()
            .filter(|&&size| size == RING_BYTES)
            .count()
    }
}

impl DeviceBackend for FaultBackend {
    fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
        if size == RING_BYTES && self.reject_ring.load(Ordering::SeqCst) {
            return Err(HalError::OutOfMemory(
                "injected ring allocation failure".into(),
            ));
        }
        let ptr = self.inner.alloc_vram(device, size, align)?;
        self.live.lock().unwrap().allocations.insert(ptr, size);
        if size == RING_BYTES {
            self.ring_allocated.fetch_add(1, Ordering::SeqCst);
        }
        Ok(ptr)
    }

    fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
        self.inner.free_vram(device, ptr)?;
        let size = self
            .live
            .lock()
            .unwrap()
            .allocations
            .remove(&ptr)
            .expect("tracked allocation");
        if size == RING_BYTES {
            self.ring_freed.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
        self.inner.copy_htod(device, dst, src)
    }

    fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
        self.inner.copy_dtoh(device, dst, src)
    }

    fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
        self.inner.copy_dtod(device, dst, src, len)
    }

    fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
        self.queue_attempts.fetch_add(1, Ordering::SeqCst);
        if self.reject_queue.load(Ordering::SeqCst) {
            return Err(HalError::ExecutionError(
                "injected queue creation failure".into(),
            ));
        }
        let queue = self.inner.create_queue(device, ring_size)?;
        self.live.lock().unwrap().queues.insert(queue);
        Ok(queue)
    }

    fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
        self.inner.destroy_queue(queue)?;
        assert!(self.live.lock().unwrap().queues.remove(&queue));
        Ok(())
    }

    fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
        let attempt = self.signal_attempts.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt == self.reject_signal_attempt.load(Ordering::SeqCst) {
            return Err(HalError::ExecutionError(
                "injected signal creation failure".into(),
            ));
        }
        let signal = self.inner.create_signal(initial_value)?;
        self.live.lock().unwrap().signals.insert(signal);
        Ok(signal)
    }

    fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
        self.inner.destroy_signal(signal)?;
        assert!(self.live.lock().unwrap().signals.remove(&signal));
        Ok(())
    }

    fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
        self.inner.signal_store(signal, value)
    }

    fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
        self.inner.signal_load(signal)
    }

    fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError> {
        self.inner.signal_wait(signal, expected)
    }

    fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
        self.inner.load_code_object(device, hsaco)
    }

    fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
        self.inner.unload_code_object(obj)
    }

    fn get_kernel(
        &self,
        obj: CodeObjectId,
        name: &str,
    ) -> Result<(KernelHandle, KernelMetadata), HalError> {
        self.inner.get_kernel(obj, name)
    }

    fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
        self.inner.submit_aql_packet(queue, packet)
    }
}

fn failed_context(backend: &Arc<FaultBackend>) {
    let runtime = Runtime::with_backend(Arc::clone(backend) as Arc<dyn DeviceBackend>);
    let err = match runtime.create_context(0) {
        Ok(_) => panic!("injected queue creation failure unexpectedly succeeded"),
        Err(err) => err,
    };
    let queue_error = match &err {
        RuntimeError::Hal(HalError::ExecutionError(message)) => {
            message.contains("queue creation failure")
        }
        _ => false,
    };
    assert!(queue_error, "{err:?}");
    assert_eq!(backend.queue_attempts.load(Ordering::SeqCst), 1);
}

#[test]
fn rejected_queue_releases_full_preallocation() {
    let backend = Arc::new(FaultBackend::new());
    backend.reject_queue.store(true, Ordering::SeqCst);
    failed_context(&backend);
    assert_eq!(backend.signal_attempts.load(Ordering::SeqCst), 16);
    assert_eq!(backend.ring_allocated.load(Ordering::SeqCst), 1);
    assert_eq!(backend.ring_freed.load(Ordering::SeqCst), 1);
    assert_eq!(backend.live_counts(), (0, 0, 0));
}

#[test]
fn rejected_queue_releases_partial_signal_preallocation() {
    let backend = Arc::new(FaultBackend::new());
    backend.reject_signal_attempt.store(4, Ordering::SeqCst);
    backend.reject_queue.store(true, Ordering::SeqCst);
    failed_context(&backend);
    assert_eq!(backend.signal_attempts.load(Ordering::SeqCst), 4);
    assert_eq!(backend.ring_allocated.load(Ordering::SeqCst), 1);
    assert_eq!(backend.ring_freed.load(Ordering::SeqCst), 1);
    assert_eq!(backend.live_counts(), (0, 0, 0));
}

#[test]
fn rejected_queue_after_ring_allocation_failure_releases_signals() {
    let backend = Arc::new(FaultBackend::new());
    backend.reject_ring.store(true, Ordering::SeqCst);
    backend.reject_queue.store(true, Ordering::SeqCst);
    failed_context(&backend);
    assert_eq!(backend.signal_attempts.load(Ordering::SeqCst), 16);
    assert_eq!(backend.ring_allocated.load(Ordering::SeqCst), 0);
    assert_eq!(backend.ring_freed.load(Ordering::SeqCst), 0);
    assert_eq!(backend.live_counts(), (0, 0, 0));
}

#[test]
fn successful_context_still_owns_and_releases_preallocation() {
    let backend = Arc::new(FaultBackend::new());
    let context = Runtime::with_backend(Arc::clone(&backend) as Arc<dyn DeviceBackend>)
        .create_context(0)
        .unwrap();
    assert_eq!(backend.signal_attempts.load(Ordering::SeqCst), 16);
    assert_eq!(backend.queue_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(backend.ring_allocated.load(Ordering::SeqCst), 1);
    assert_eq!(backend.ring_freed.load(Ordering::SeqCst), 0);
    assert_eq!(backend.ring_count(), 1);
    assert_eq!(backend.live_counts().1, 16);
    assert_eq!(backend.live_counts().2, 1);
    drop(context);
    assert_eq!(backend.ring_freed.load(Ordering::SeqCst), 1);
    assert_eq!(backend.live_counts(), (0, 0, 0));
}
