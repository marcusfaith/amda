//! Pluggable hardware submission backend trait (`DeviceBackend`).

use crate::device::DeviceInfo;
use crate::error::HalError;
use amda_elf::KernelMetadata;

/// Opaque handle to a hardware AQL queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueueId(pub u64);

/// Opaque handle to an HSA hardware signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignalId(pub u64);

/// Opaque handle to a loaded HSACO code object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CodeObjectId(pub u64);

/// Opaque handle to an executable kernel object inside a loaded code object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KernelHandle(pub u64);

/// Trait implemented by physical (`/dev/kfd`) and virtual (`MockBackend`) GPU backends.
pub trait DeviceBackend: Send + Sync {
    /// Returns all discovered GPU devices managed by this backend.
    fn devices(&self) -> &[DeviceInfo];

    /// Allocates `size` bytes of device VRAM aligned to `align`, returning a GPU virtual address.
    fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError>;

    /// Allocates `size` bytes of coherent device memory (suitable for multi-GPU atomic flags &
    /// low-latency symmetric buffers), optionally mapped into all GPUs' GPUVM page tables.
    fn alloc_coherent_vram(
        &self,
        device: usize,
        size: usize,
        align: usize,
        _map_all_gpus: bool,
    ) -> Result<u64, HalError> {
        self.alloc_vram(device, size, align)
    }

    /// Frees a previously allocated VRAM buffer.
    fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError>;

    /// Ensures `[ptr .. ptr + len)` is mapped in all active peer GPUs' page tables.
    fn ensure_peer_mapped(&self, device: usize, _ptr: u64, _len: usize) -> Result<bool, HalError> {
        let _ = device;
        Ok(self.devices().len() > 1)
    }

    /// Returns `true` when backed by real GPU hardware (`/dev/kfd`) rather than `MockBackend`.
    fn is_hardware_backend(&self) -> bool {
        false
    }

    /// Maps an existing host virtual range `[host_ptr .. host_ptr + size)` directly into GPU
    /// virtual memory (`KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` on `/dev/kfd`), returning the GPU virtual
    /// address corresponding to `host_ptr`.
    fn register_userptr(
        &self,
        _device: usize,
        _host_ptr: *mut u8,
        _size: usize,
    ) -> Result<u64, HalError> {
        Err(HalError::UnsupportedOnOs(
            "USERPTR zero-copy mapping is not supported by this backend",
        ))
    }

    /// Unmaps and releases a `USERPTR` GPU virtual mapping previously created by
    /// [`DeviceBackend::register_userptr`].
    fn unregister_userptr(&self, _device: usize, _gpu_ptr: u64) -> Result<(), HalError> {
        Err(HalError::UnsupportedOnOs(
            "USERPTR zero-copy unmapping is not supported by this backend",
        ))
    }

    /// Returns a direct host-accessible pointer for `[gpu_ptr .. gpu_ptr + size)` when the GPU
    /// allocation is backed by a coherent host mapping (e.g. KFD unified SVM `host_addr == gpu_va`
    /// or `USERPTR` zero-copy region), or `None` when explicit `copy_htod`/`copy_dtoh` is required.
    fn vram_host_ptr(&self, _device: usize, _gpu_ptr: u64, _size: usize) -> Option<*mut u8> {
        None
    }

    /// Copies bytes from host memory into device VRAM.
    fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError>;

    /// Copies bytes from device VRAM into host memory.
    fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError>;

    /// Copies `len` bytes between two device VRAM buffers.
    fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError>;

    /// Submits an asynchronous device-to-device DMA copy on `device`'s SDMA engine,
    /// optionally waiting on `wait_signal` (`value == 0`) before reading `src`, and
    /// signaling `completion_signal` (`value = 0`) once all copied bytes are visible.
    fn submit_dma_copy(
        &self,
        device: usize,
        dst: u64,
        src: u64,
        len: usize,
        wait_signal: Option<SignalId>,
        completion_signal: SignalId,
    ) -> Result<(), HalError> {
        if let Some(w) = wait_signal {
            self.signal_wait(w, 0)?;
        }
        self.copy_dtod(device, dst, src, len)?;
        self.signal_store(completion_signal, 0)
    }

    /// Creates a user-mode AQL queue with at least `ring_size` packet slots.
    fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError>;

    /// Destroys a previously created AQL queue.
    fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError>;

    /// Returns true only once all prior work on this queue has completed.
    /// A backend without a nonblocking completion check must not guess readiness.
    fn query_queue(&self, _queue: QueueId) -> Result<bool, HalError> {
        Err(HalError::UnsupportedOnOs("queue completion queries unavailable"))
    }

    /// Called after a stream's private barrier has completed and before signal reuse.
    fn queue_fence_completed(&self, _queue: QueueId, _signal: SignalId) {}

    /// Creates a hardware synchronization signal initialized to `initial_value`.
    fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError>;

    /// Destroys a signal handle.
    fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError>;

    /// Sets a signal's atomic value.
    fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError>;

    /// Reads a signal's current atomic value.
    fn signal_load(&self, signal: SignalId) -> Result<i64, HalError>;

    /// Blocks until the signal reaches `expected`.
    fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError>;

    /// Returns optional `(start_ns, end_ns)` timestamps recorded on `signal` by the backend,
    /// or `Ok(None)` if hardware/backend timestamps have not been recorded for this signal.
    fn signal_timestamps_ns(&self, _signal: SignalId) -> Result<Option<(u64, u64)>, HalError> {
        Ok(None)
    }

    /// Loads an HSACO ELF64 code object onto `device`.
    fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError>;

    /// Unloads a loaded HSACO code object.
    fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError>;

    /// Looks up a kernel entry point and its AMDGPU metadata inside `obj`.
    fn get_kernel(&self, obj: CodeObjectId, name: &str) -> Result<(KernelHandle, KernelMetadata), HalError>;

    /// Publishes a 64-byte AQL packet into `queue`'s ring buffer and rings its doorbell.
    fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError>;

    /// Publishes a slice of 64-byte AQL packets in order, coalescing doorbell notifications when
    /// supported by the queue's ring capacity.
    fn submit_aql_packets(&self, queue: QueueId, packets: &[[u8; 64]]) -> Result<(), HalError> {
        for pkt in packets {
            self.submit_aql_packet(queue, pkt)?;
        }
        Ok(())
    }

    /// Queries whether `device` can directly access peer VRAM on `peer_device` over xGMI / PCIe P2P.
    fn can_access_peer(&self, device: usize, peer_device: usize) -> Result<bool, HalError> {
        let n = self.devices().len();
        if device >= n {
            return Err(HalError::DeviceNotFound(device));
        }
        if peer_device >= n {
            return Err(HalError::DeviceNotFound(peer_device));
        }
        Ok(false)
    }

    /// Enables direct peer GPUVM access from `device` to `peer_device`.
    fn enable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
        let _ = self.can_access_peer(device, peer_device)?;
        Err(HalError::UnsupportedOnOs("P2P peer access not supported"))
    }

    /// Disables direct peer GPUVM access from `device` to `peer_device`.
    fn disable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
        let _ = self.can_access_peer(device, peer_device)?;
        Err(HalError::PeerAccessNotEnabled)
    }

    /// Copies `len` bytes from `src` on `src_device` to `dst` on `dst_device`.
    fn copy_peer(
        &self,
        dst_device: usize,
        dst: u64,
        src_device: usize,
        src: u64,
        len: usize,
    ) -> Result<(), HalError> {
        if dst_device == src_device {
            return self.copy_dtod(dst_device, dst, src, len);
        }
        let mut staging = vec![0u8; len];
        self.copy_dtoh(src_device, &mut staging, src)?;
        self.copy_htod(dst_device, dst, &staging)
    }

    /// Returns `(from_dev, to_dev, link_kind, max_bandwidth_gbps)` interconnect edges discovered by the backend.
    fn peer_interconnect_summary(&self) -> Vec<(usize, usize, &'static str, u32)> {
        Vec::new()
    }
}
