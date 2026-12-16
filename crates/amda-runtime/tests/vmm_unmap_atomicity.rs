//! A failed snapshot must leave every VMM mapping available for a retry.
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{
    CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, MockBackend, QueueId, SignalId,
};
use amda_runtime::{Runtime, RuntimeError, VMM_GRANULARITY as PAGE, VmmAccessProt};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

struct FailingSnapshotBackend {
    inner: MockBackend,
    fail_address: AtomicU64,
    fail_once: AtomicBool,
    page_reads: AtomicUsize,
}

impl FailingSnapshotBackend {
    fn new() -> Self {
        Self {
            inner: MockBackend::with_isa(IsaTarget::Gfx1151),
            fail_address: AtomicU64::new(0),
            fail_once: AtomicBool::new(false),
            page_reads: AtomicUsize::new(0),
        }
    }

    fn fail_next_snapshot_at(&self, address: u64) {
        self.fail_address.store(address, Ordering::SeqCst);
        self.fail_once.store(true, Ordering::SeqCst);
    }
}

impl DeviceBackend for FailingSnapshotBackend {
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
        if dst.len() == PAGE {
            self.page_reads.fetch_add(1, Ordering::SeqCst);
            if self.fail_address.load(Ordering::SeqCst) == src
                && self.fail_once.swap(false, Ordering::SeqCst)
            {
                return Err(HalError::ExecutionError(
                    "injected second VMM snapshot failure".into(),
                ));
            }
        }
        self.inner.copy_dtoh(device, dst, src)
    }

    fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
        self.inner.copy_dtod(device, dst, src, len)
    }

    fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
        self.inner.create_queue(device, ring_size)
    }

    fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
        self.inner.destroy_queue(queue)
    }

    fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
        self.inner.create_signal(initial_value)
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

fn read_eight(ctx: &amda_runtime::Context, address: u64) -> [u8; 8] {
    let mut out = [0; 8];
    ctx.copy_dtoh(&mut out, address).unwrap();
    out
}

#[test]
fn failed_second_snapshot_keeps_both_pages_mapped_and_retryable() {
    let backend = Arc::new(FailingSnapshotBackend::new());
    let ctx = Runtime::with_backend(Arc::clone(&backend) as Arc<dyn DeviceBackend>)
        .create_context(0)
        .unwrap();
    let base = ctx.vmm_address_reserve(2 * PAGE, 0).unwrap();
    let second = base + PAGE as u64;
    let handle = ctx.vmm_create_physical(2 * PAGE).unwrap();

    ctx.vmm_map(base, 2 * PAGE, 0, handle).unwrap();
    ctx.vmm_set_access(second, PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    ctx.vmm_set_access(base, PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    ctx.copy_htod(base + 11, &[0x41; 8]).unwrap();
    ctx.copy_htod(second + 29, &[0xb6; 8]).unwrap();
    ctx.synchronize().unwrap();

    backend.fail_next_snapshot_at(second);
    let err = ctx.vmm_unmap(base, 2 * PAGE).unwrap_err();
    assert!(
        matches!(err, RuntimeError::Hal(HalError::ExecutionError(_))),
        "{err:?}"
    );
    assert_eq!(backend.page_reads.load(Ordering::SeqCst), 2);

    // The failed operation must not discard either mapping or its live bytes.
    ctx.vmm_set_access(base, PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    ctx.vmm_set_access(second, PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    assert_eq!(read_eight(&ctx, base + 11), [0x41; 8]);
    assert_eq!(read_eight(&ctx, second + 29), [0xb6; 8]);

    ctx.vmm_unmap(base, 2 * PAGE).unwrap();
    ctx.vmm_map(base, 2 * PAGE, 0, handle).unwrap();
    ctx.vmm_set_access(base, 2 * PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    assert_eq!(read_eight(&ctx, base + 11), [0x41; 8]);
    assert_eq!(read_eight(&ctx, second + 29), [0xb6; 8]);

    ctx.vmm_unmap(base, 2 * PAGE).unwrap();
    ctx.vmm_release_physical(handle).unwrap();
    ctx.vmm_address_free(base, 2 * PAGE).unwrap();
}

#[test]
fn failed_middle_page_snapshot_preserves_original_mapping_shape() {
    let backend = Arc::new(FailingSnapshotBackend::new());
    let ctx = Runtime::with_backend(Arc::clone(&backend) as Arc<dyn DeviceBackend>)
        .create_context(0)
        .unwrap();
    let base = ctx.vmm_address_reserve(3 * PAGE, 0).unwrap();
    let middle = base + PAGE as u64;
    let last = base + 2 * PAGE as u64;
    let handle = ctx.vmm_create_physical(3 * PAGE).unwrap();
    ctx.vmm_map(base, 3 * PAGE, 0, handle).unwrap();
    ctx.vmm_set_access(base, 3 * PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    for (address, value) in [(base + 17, 0x21), (middle + 31, 0x7e), (last + 47, 0xc4)] {
        ctx.copy_htod(address, &[value; 8]).unwrap();
    }
    ctx.synchronize().unwrap();

    backend.fail_next_snapshot_at(middle);
    let err = ctx.vmm_unmap(middle, PAGE).unwrap_err();
    assert!(
        matches!(err, RuntimeError::Hal(HalError::ExecutionError(_))),
        "{err:?}"
    );
    assert_eq!(backend.page_reads.load(Ordering::SeqCst), 1);
    let mapping = ctx
        .vmm()
        .mapping_at(middle)
        .expect("mapping survives failed unmap");
    assert_eq!(mapping.va_start, base);
    assert_eq!(mapping.size, 3 * PAGE);
    assert_eq!(ctx.vmm().mapping_at(base), Some(mapping.clone()));
    assert_eq!(ctx.vmm().mapping_at(last), Some(mapping));

    ctx.vmm_unmap(middle, PAGE).unwrap();
    assert!(ctx.vmm().mapping_at(middle).is_none());
    ctx.vmm_unmap(base, PAGE).unwrap();
    ctx.vmm_unmap(last, PAGE).unwrap();
    ctx.vmm_map(base, 3 * PAGE, 0, handle).unwrap();
    ctx.vmm_set_access(base, 3 * PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    assert_eq!(read_eight(&ctx, base + 17), [0x21; 8]);
    assert_eq!(read_eight(&ctx, middle + 31), [0x7e; 8]);
    assert_eq!(read_eight(&ctx, last + 47), [0xc4; 8]);

    ctx.vmm_unmap(base, 3 * PAGE).unwrap();
    ctx.vmm_release_physical(handle).unwrap();
    ctx.vmm_address_free(base, 3 * PAGE).unwrap();
}
