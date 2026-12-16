//! Core AMDA Runtime and Context managing devices, memory, modules, streams, and graphs.

use crate::error::RuntimeError;
use crate::graph::{CapturedAllocsGuard, ExecutableGraph, ExecutionGraph, PromotedKernelMap};
use crate::launch::{
    async_launch_enabled, compute_dtod_min_bytes, KernargRing, DTOD_BLOCK_THREADS,
    DTOD_KERNEL_NAME, DTOD_KERNEL_PTX, DTOD_MAX_BLOCKS, KERNARG_RING_BYTES,
    MEMSET_D32_KERNEL_NAME,
};
use crate::memory::{MemoryPool, MemoryStats, VmmAccessProt, VmmRegistry, VMM_GRANULARITY};
use crate::module::{
    pack_kernargs, FattnNativeTable, KernelFunction, LoadedModule, MmqNativeTable, MmvqNativeTable,
};
use crate::stream::{acquire_pooled_signal, release_pooled_signal, Event, EventRetirement, Stream};
use crate::trace::{
    format_hex_preview, profile_enabled, profile_now_us, record_profile_event, trace_enabled,
    trace_log,
};
use amda_compiler::{
    decode_ggml_fattn_combine_ptrs, decode_ggml_fattn_tile_launch, decode_ggml_mmq_fixup_ptrs,
    decode_ggml_mmq_launch_for_target, decode_ggml_mmvq_launch, mmq_matrix_supported,
    patch_ggml_fattn_dst_ptr, promote_threshold_from_env, tile_mfma_supported, CompileTier,
    Compiler, DecodedGgmlFattnLaunch, IrModule, WARP_PACK64_SUFFIX,
};
use amda_elf::KernelMetadata;
use amda_hal::{
    encode_aql_header, try_open_kfd_backend, AqlPacketType, CodeObjectId, DeviceBackend,
    DeviceInfo, FenceScope, HalError, KernelDispatchPacket, KernelHandle, MockBackend, QueueId,
    SignalId,
};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const CONTEXT_MEMSET_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
struct PromotedKernel {
    handle: KernelHandle,
    warp_packed_handle: Option<KernelHandle>,
    warp_packed_lds_bytes: u32,
    metadata: KernelMetadata,
    code_object: CodeObjectId,
}

/// Cumulative tiered JIT compilation, hot-promotion, and Wave64 warp-packing counters for a [`Context`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    pub tier0_compiles: u64,
    pub tier1_compiles: u64,
    pub hot_promotions: u64,
    pub total_launches: u64,
    pub warp_packed_launches: u64,
}

/// Top-level AMDA runtime owning the selected HAL backend and compiler driver.
pub struct Runtime {
    // Cross-context waits can outlive the context that recorded the event.
    retired_signals: Arc<Mutex<EventRetirement>>,
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
}

impl Runtime {
    /// Initializes the AMDA runtime according to `AMDA_BACKEND` (`auto`, `kfd`, or `mock`).
    pub fn new() -> Result<Self, RuntimeError> {
        let mode = std::env::var("AMDA_BACKEND")
            .unwrap_or_else(|_| "auto".to_owned())
            .to_ascii_lowercase();

        let backend: Arc<dyn DeviceBackend> = match mode.as_str() {
            "kfd" => Arc::from(try_open_kfd_backend()?),
            "mock" => Arc::new(MockBackend::from_env()),
            _ => match try_open_kfd_backend() {
                Ok(b) => Arc::from(b),
                Err(_) => Arc::new(MockBackend::from_env()),
            },
        };

        let is_kfd = backend
            .devices()
            .first()
            .is_some_and(|d| d.backend_name == "kfd");
        let compiler = match std::env::var_os("AMDA_CACHE_DIR") {
            Some(val) if val.is_empty() || val == "0" || val == "off" || val == "none" => {
                Compiler::with_cache_dir(None)
            }
            Some(val) => Compiler::with_cache_dir(Some(std::path::PathBuf::from(val))),
            None if is_kfd
                && std::env::var("AMDA_DISABLE_DISK_CACHE").as_deref() != Ok("1") =>
            {
                let default_dir = std::env::var_os("XDG_CACHE_HOME")
                    .filter(|v| !v.is_empty())
                    .map(|p| std::path::PathBuf::from(p).join("amda"))
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .filter(|v| !v.is_empty())
                            .map(|h| std::path::PathBuf::from(h).join(".cache").join("amda"))
                    });
                Compiler::with_cache_dir(default_dir)
            }
            None => Compiler::new(),
        };

        Ok(Self {
            backend,
            retired_signals: Arc::default(),
            compiler: Arc::new(compiler),
        })
    }

    /// Creates a runtime explicitly backed by `backend`.
    pub fn with_backend(backend: Arc<dyn DeviceBackend>) -> Self {
        Self {
            backend,
            retired_signals: Arc::default(),
            compiler: Arc::new(Compiler::new()),
        }
    }

    /// Returns all discovered GPU devices.
    pub fn devices(&self) -> &[DeviceInfo] {
        self.backend.devices()
    }

    /// Returns a reference to the underlying HAL backend.
    pub fn backend(&self) -> &Arc<dyn DeviceBackend> {
        &self.backend
    }

    /// Returns a reference to the compiler driver.
    pub fn compiler(&self) -> &Arc<Compiler> {
        &self.compiler
    }

    /// Queries whether `device` can directly access peer VRAM on `peer_device`.
    pub fn can_access_peer(&self, device: usize, peer_device: usize) -> Result<bool, RuntimeError> {
        Ok(self.backend.can_access_peer(device, peer_device)?)
    }

    /// Enables direct peer GPUVM access from `device` to `peer_device`.
    pub fn enable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), RuntimeError> {
        Ok(self.backend.enable_peer_access(device, peer_device)?)
    }

    /// Disables direct peer GPUVM access from `device` to `peer_device`.
    pub fn disable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), RuntimeError> {
        Ok(self.backend.disable_peer_access(device, peer_device)?)
    }

    /// Copies `len` bytes from `src` on `src_device` to `dst` on `dst_device`.
    pub fn copy_peer(
        &self,
        dst_device: usize,
        dst: u64,
        src_device: usize,
        src: u64,
        len: usize,
    ) -> Result<(), RuntimeError> {
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        self.backend
            .copy_peer(dst_device, dst, src_device, src, len)?;
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "p2p",
                "cudaMemcpyPeer",
                dst_device,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("src_dev={src_device} dst_dev={dst_device} bytes={len}"),
            );
        }
        Ok(())
    }

    /// Returns `(from_dev, to_dev, link_kind, max_bandwidth_gbps)` interconnect edges discovered by the backend.
    pub fn peer_interconnect_summary(&self) -> Vec<(usize, usize, &'static str, u32)> {
        self.backend.peer_interconnect_summary()
    }

    /// Creates an execution context bound to `device_index`.
    pub fn create_context(&self, device_index: usize) -> Result<Arc<Context>, RuntimeError> {
        let info = self
            .backend
            .devices()
            .get(device_index)
            .cloned()
            .ok_or(amda_hal::HalError::DeviceNotFound(device_index))?;
        // On KFD, pre-allocate the async kernarg ring and a warm signal pool (initializing the KFD
        // signal event page) BEFORE creating the hardware AQL queue so host-side `MAP_FIXED` BO
        // mappings complete before any active queue is registered with `amdkfd`.
        let (initial_ring, initial_signals) = if info.backend_name == "kfd" {
            let ring = self
                .backend
                .alloc_vram(device_index, KERNARG_RING_BYTES, 4096)
                .ok()
                .map(|base| KernargRing::new(base, KERNARG_RING_BYTES));
            let mut sigs = Vec::with_capacity(16);
            for _ in 0..16 {
                match self.backend.create_signal(0) {
                    Ok(sig) => sigs.push(sig),
                    Err(_) => break,
                }
            }
            (ring, sigs)
        } else {
            (None, Vec::new())
        };
        let default_queue = match self.backend.create_queue(device_index, 4096) {
            Ok(queue) => queue,
            Err(err) => {
                // No queue can use these preallocations after creation fails.
                if let Some(ring) = initial_ring {
                    let _ = self.backend.free_vram(device_index, ring.base());
                }
                for signal in initial_signals {
                    let _ = self.backend.destroy_signal(signal);
                }
                return Err(err.into());
            }
        };
        let memory = Arc::new(MemoryPool::new());
        if info.backend_name == "kfd" {
            let mut warm_ptrs = Vec::with_capacity(10);
            for sz in [
                64 * 1024,
                128 * 1024,
                256 * 1024,
                512 * 1024,
                1024 * 1024,
            ] {
                for _ in 0..2 {
                    if let Ok(p) = memory.alloc(&*self.backend, device_index, sz, 4096) {
                        warm_ptrs.push(p);
                    }
                }
            }
            for p in warm_ptrs {
                let _ = memory.free(&*self.backend, device_index, p);
            }
        }
        Ok(Arc::new(Context {
            device_index,
            device_info: info,
            backend: Arc::clone(&self.backend),
            compiler: Arc::clone(&self.compiler),
            memory,
            vmm: VmmRegistry::new(),
            default_queue,
            free_queues: Mutex::new(Vec::new()),
            dirty_queues: Arc::new(Mutex::new(HashSet::new())),
            event_queues: Mutex::default(),
            signal_pool: Arc::new(Mutex::new(initial_signals)),
            retired_signals: Arc::clone(&self.retired_signals),
            kernel_tiers: Mutex::new(HashMap::new()),
            promoted_kernels: Mutex::new(HashMap::new()),
            promote_threshold: AtomicU64::new(promote_threshold_from_env()),
            tier_stats: Mutex::new(TierStats::default()),
            kernarg_ring: Mutex::new(initial_ring),
            internal_module: Mutex::new(None),
            mmvq_table: Mutex::new(None),
            force_mmvq_fastpath: AtomicBool::new(false),
            mmq_table: Mutex::new(None),
            force_mmq_fastpath: AtomicBool::new(false),
            elided_mmq_fixups: Mutex::new(HashSet::new()),
            fattn_table: Mutex::new(None),
            pending_fattn_combines: Mutex::new(HashMap::new()),
            userptr_mappings: Mutex::new(HashMap::new()),
            dtoh_staging: Mutex::new(None),
            sync_launch: AtomicBool::new(!async_launch_enabled()),
        }))
    }
}

/// Coherent host-mapped `USERPTR` staging buffer for compute-blit `DtoH` transfers.
struct DtohStagingBuf {
    host_ptr: *mut u8,
    layout: std::alloc::Layout,
    gpu_va: u64,
    size: usize,
}

// SAFETY: Ownership of `host_ptr`/`layout` is guarded exclusively by `Context::dtoh_staging`.
unsafe impl Send for DtohStagingBuf {}

const DTOH_COMPUTE_MIN_BYTES: usize = 64 * 1024;
const DTOH_STAGING_BYTES: usize = 8 << 20;
const MAX_POOLED_QUEUES: usize = 8;

/// Device-bound GPU execution context (analogous to `CUcontext`).
pub struct Context {
    device_index: usize,
    device_info: DeviceInfo,
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    memory: Arc<MemoryPool>,
    vmm: VmmRegistry,
    default_queue: QueueId,
    /// Recycled non-default hardware queues kept alive across transient `create_stream`/`destroy_stream`.
    free_queues: Mutex<Vec<QueueId>>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    // Event-only queues need a full fence before reuse, but must not cause
    // flush_dirty_queues_except to block unrelated async launches on the host.
    event_queues: Mutex<HashSet<QueueId>>,
    signal_pool: Arc<Mutex<Vec<SignalId>>>,
    retired_signals: Arc<Mutex<EventRetirement>>,
    kernel_tiers: Mutex<HashMap<KernelHandle, (u64, CompileTier)>>,
    promoted_kernels: Mutex<HashMap<KernelHandle, PromotedKernel>>,
    promote_threshold: AtomicU64,
    tier_stats: Mutex<TierStats>,
    /// Lazily allocated VRAM ring backing asynchronous eager-launch kernarg blocks.
    kernarg_ring: Mutex<Option<KernargRing>>,
    /// Lazily compiled internal kernels (vectorized device-to-device copy).
    internal_module: Mutex<Option<Arc<LoadedModule>>>,
    /// Lazily loaded native Wave64/Wave32 `ggml` `mmvq` + `qkv3` table (`Some(None)` if unavailable).
    mmvq_table: Mutex<Option<Option<Arc<MmvqNativeTable>>>>,
    /// Enables native `mmvq` interception on custom test backends without mutating process env vars.
    force_mmvq_fastpath: AtomicBool,
    /// Lazily loaded native Matrix-Core `ggml` `mmq` table (`Some(None)` if unavailable).
    mmq_table: Mutex<Option<Option<Arc<MmqNativeTable>>>>,
    /// Enables native `mmq` interception on custom test backends without mutating process env vars.
    force_mmq_fastpath: AtomicBool,
    /// Pending Stream-K fixup kernels `(queue_id, dst_ptr, tmp_fixup_ptr)` already satisfied by native MMQ.
    elided_mmq_fixups: Mutex<HashSet<(QueueId, u64, u64)>>,
    /// Lazily loaded native CDNA `ggml` FlashAttention prefill table (`Some(None)` if unavailable).
    fattn_table: Mutex<Option<Option<Arc<FattnNativeTable>>>>,
    /// Deferred split-KV `flash_attn_tile` launches `(queue_id, parts_ptr, meta_ptr)` waiting for `flash_attn_combine_results`.
    pending_fattn_combines: Mutex<HashMap<(QueueId, u64, u64), DecodedGgmlFattnLaunch>>,
    /// Active zero-copy `USERPTR` GPUVM mappings: `gpu_ptr -> (host_addr, size)`.
    userptr_mappings: Mutex<HashMap<u64, (usize, usize)>>,
    /// Persistent `1 MiB` coherent `USERPTR` staging buffer for compute-blit `DtoH`.
    dtoh_staging: Mutex<Option<DtohStagingBuf>>,
    /// Forces the legacy blocking launch path (`AMDA_SYNC_LAUNCH=1` or [`Context::set_sync_launch`]).
    sync_launch: AtomicBool,
}

impl Context {
    /// Device index this context targets.
    pub fn device_index(&self) -> usize {
        self.device_index
    }

    /// Device capabilities and ISA metadata.
    pub fn device_info(&self) -> &DeviceInfo {
        &self.device_info
    }

    /// Underlying HAL backend.
    pub fn backend(&self) -> &Arc<dyn DeviceBackend> {
        &self.backend
    }

    /// Compiler instance associated with this context.
    pub fn compiler(&self) -> &Arc<Compiler> {
        &self.compiler
    }

    /// Default execution stream for this context.
    pub fn default_stream(&self) -> Stream {
        Stream {
            queue_id: self.default_queue,
            flags: 0,
        }
    }

    /// Synchronizes pending dispatches and event queues before reuse or a full fence.
    pub fn flush_dirty_queues(&self) -> Result<(), RuntimeError> {
        let events = std::mem::take(&mut *self.event_queues.lock().expect("event queues lock"));
        let pending: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            dq.extend(events);
            if dq.is_empty() {
                return Ok(());
            }
            dq.drain().collect()
        };
        for (idx, qid) in pending.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &pending[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Synchronizes every dirty queue except `keep`, preserving the implicit cross-stream
    /// ordering that eager launches had when they were fully blocking.
    fn flush_dirty_queues_except(&self, keep: QueueId) -> Result<(), RuntimeError> {
        let pending: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            if dq.is_empty() || (dq.len() == 1 && dq.contains(&keep)) {
                return Ok(());
            }
            let others: Vec<QueueId> = dq.iter().copied().filter(|q| *q != keep).collect();
            for q in &others {
                dq.remove(q);
            }
            others
        };
        for (idx, qid) in pending.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &pending[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Selects blocking (`true`) or asynchronous (`false`, default) eager kernel launches.
    pub fn set_sync_launch(&self, sync: bool) {
        self.sync_launch.store(sync, Ordering::Relaxed);
    }

    /// Forces native `mul_mat_vec_q` interception table loading on custom non-KFD test backends.
    pub fn set_force_mmvq_fastpath(&self, force: bool) {
        self.force_mmvq_fastpath.store(force, Ordering::Relaxed);
    }

    fn mmvq_native_table(&self) -> Option<Arc<MmvqNativeTable>> {
        if std::env::var("AMDA_DISABLE_MMVQ_FASTPATH").as_deref() == Ok("1") {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmvq_fastpath.load(Ordering::Relaxed)
            || std::env::var("AMDA_FORCE_MMVQ_FASTPATH").as_deref() == Ok("1");
        if !enabled {
            return None;
        }
        let mut guard = self.mmvq_table.lock().expect("mmvq table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        let loaded = MmvqNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        *guard = Some(loaded.clone());
        loaded
    }

    /// Forces native Matrix-Core `mul_mat_q` interception table loading on custom non-KFD test backends.
    pub fn set_force_mmq_fastpath(&self, force: bool) {
        self.force_mmq_fastpath.store(force, Ordering::Relaxed);
    }

    fn mmq_native_table(&self) -> Option<Arc<MmqNativeTable>> {
        if !mmq_matrix_supported(self.device_info.isa)
            || std::env::var("AMDA_DISABLE_MMQ_FASTPATH").as_deref() == Ok("1")
        {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmq_fastpath.load(Ordering::Relaxed)
            || std::env::var("AMDA_FORCE_MMQ_FASTPATH").as_deref() == Ok("1");
        if !enabled {
            return None;
        }
        let mut guard = self.mmq_table.lock().expect("mmq table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        let loaded = MmqNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        *guard = Some(loaded.clone());
        loaded
    }

    fn fattn_native_table(&self) -> Option<Arc<FattnNativeTable>> {
        if !tile_mfma_supported(self.device_info.isa)
            || std::env::var("AMDA_DISABLE_NATIVE_FATTN").as_deref() == Ok("1")
        {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmq_fastpath.load(Ordering::Relaxed)
            || std::env::var("AMDA_FORCE_MMQ_FASTPATH").as_deref() == Ok("1");
        if !enabled {
            return None;
        }
        let mut guard = self.fattn_table.lock().expect("fattn table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        let loaded = FattnNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        *guard = Some(loaded.clone());
        loaded
    }

    /// Returns the number of queues currently marked dirty with in-flight async graph work.
    pub fn dirty_queue_count(&self) -> usize {
        self.dirty_queues.lock().expect("dirty queues lock").len()
    }

    /// Returns the number of reusable completion signals currently cached in this context's pool.
    pub fn pooled_signal_count(&self) -> usize {
        self.signal_pool.lock().expect("signal pool lock").len()
    }

    /// Attaches `allocs` (from stream-captured `cudaMallocAsync`) to `graph` using an RAII guard
    /// bound to this context's `MemoryPool` and `dirty_queues`.
    pub fn attach_captured_allocs(&self, graph: &mut ExecutionGraph, allocs: Vec<u64>) {
        if allocs.is_empty() {
            return;
        }
        let guard = Arc::new(CapturedAllocsGuard::new(
            Arc::clone(&self.backend),
            Arc::clone(&self.memory),
            Arc::clone(&self.dirty_queues),
            Arc::clone(&self.signal_pool),
            self.device_index,
            allocs,
        ));
        graph.set_captured_allocs(guard);
    }

    /// Allocates `size` bytes of GPU VRAM using the caching slab allocator.
    pub fn alloc(&self, size: usize) -> Result<u64, RuntimeError> {
        if let Some(ptr) = self.memory.try_alloc_cached(size, 256) {
            return Ok(ptr);
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        self.memory.alloc(&*self.backend, self.device_index, size, 256)
    }

    /// Frees a GPU VRAM buffer back into the slab pool (rejecting VMM reserved virtual addresses).
    pub fn free(&self, ptr: u64) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        if self.vmm.contains_va(ptr) {
            return Err(RuntimeError::InvalidArgument(
                "cannot free a VMM reserved virtual address with cuMemFree; use cuMemAddressFree"
                    .to_owned(),
            ));
        }
        self.flush_dirty_queues()?;
        self.memory.free(&*self.backend, self.device_index, ptr)
    }

    /// Allocates coherent device memory bypassing the slab allocator, optionally mapped on all GPUs.
    pub fn alloc_coherent_vram(&self, size: usize, map_all_gpus: bool) -> Result<u64, RuntimeError> {
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        Ok(self
            .backend
            .alloc_coherent_vram(self.device_index, size, 4096, map_all_gpus)?)
    }

    /// Frees a coherent device memory buffer allocated by [`Self::alloc_coherent_vram`].
    pub fn free_coherent_vram(&self, ptr: u64) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        self.flush_dirty_queues()?;
        Ok(self.backend.free_vram(self.device_index, ptr)?)
    }

    /// Ensures `[ptr .. ptr + len)` is mapped in all active peer GPUs' page tables.
    pub fn ensure_peer_mapped(&self, ptr: u64, len: usize) -> Result<bool, RuntimeError> {
        Ok(self
            .backend
            .ensure_peer_mapped(self.device_index, ptr, len)?)
    }

    /// Returns `true` when executing on physical `/dev/kfd` hardware.
    pub fn is_hardware_backend(&self) -> bool {
        self.backend.is_hardware_backend()
    }

    /// Returns slab memory pool statistics.
    pub fn memory_stats(&self) -> MemoryStats {
        self.memory.stats()
    }

    /// Checks whether `ptr` belongs to an active device allocation in this context.
    pub fn contains_device_ptr(&self, ptr: u64) -> Option<(u64, usize)> {
        self.memory.contains_ptr(ptr)
    }

    /// Maps an existing host virtual range `[host_ptr .. host_ptr + size)` directly into GPU
    /// virtual memory (`KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` on `/dev/kfd`) and returns its GPU VA.
    pub fn register_userptr(&self, host_ptr: *mut u8, size: usize) -> Result<u64, RuntimeError> {
        if host_ptr.is_null() || size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "USERPTR host pointer must be non-null and size > 0".to_owned(),
            ));
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        let gpu_ptr = self
            .backend
            .register_userptr(self.device_index, host_ptr, size)?;
        self.userptr_mappings
            .lock()
            .expect("userptr mappings lock")
            .insert(gpu_ptr, (host_ptr as usize, size));
        Ok(gpu_ptr)
    }

    /// Unmaps a previously registered `USERPTR` GPU virtual address.
    pub fn unregister_userptr(&self, gpu_ptr: u64) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let removed = self
            .userptr_mappings
            .lock()
            .expect("userptr mappings lock")
            .remove(&gpu_ptr);
        if removed.is_none() {
            return Err(RuntimeError::InvalidArgument(
                "unknown USERPTR mapping".to_owned(),
            ));
        }
        self.backend
            .unregister_userptr(self.device_index, gpu_ptr)?;
        Ok(())
    }

    /// Checks whether `ptr` lies inside a zero-copy `USERPTR` GPUVM mapping in this context,
    /// returning `(gpu_ptr, host_addr, remaining_size)`.
    pub fn contains_userptr(&self, ptr: u64) -> Option<(u64, usize, usize)> {
        let map = self.userptr_mappings.lock().expect("userptr mappings lock");
        for (&gpu_base, &(host_base, size)) in &*map {
            if ptr >= gpu_base && ptr < gpu_base.saturating_add(size as u64) {
                let off = (ptr - gpu_base) as usize;
                return Some((ptr, host_base + off, size - off));
            }
        }
        None
    }

    /// Returns a direct host-accessible pointer for `[gpu_ptr .. gpu_ptr + size)` when coherent.
    pub fn vram_host_ptr(&self, gpu_ptr: u64, size: usize) -> Option<*mut u8> {
        self.backend
            .vram_host_ptr(self.device_index, gpu_ptr, size)
    }

    /// Returns cumulative Tier 0/1 compilation and hot-promotion counters.
    pub fn tier_stats(&self) -> TierStats {
        *self.tier_stats.lock().expect("tier stats lock")
    }

    /// Overrides the launch count threshold after which a Tier 0 kernel promotes to Tier 1.
    pub fn set_promote_threshold(&self, threshold: u64) {
        self.promote_threshold
            .store(threshold.max(1), Ordering::Relaxed);
    }

    /// Returns `(launch_count, active_tier)` for `handle`, if tracked.
    pub fn kernel_tier(&self, handle: KernelHandle) -> Option<(u64, CompileTier)> {
        self.kernel_tiers
            .lock()
            .expect("kernel tiers lock")
            .get(&handle)
            .copied()
    }

    /// Returns the currently dispatched [`KernelHandle`] for `func`
    /// (its live Tier 1 handle if hot-promoted, otherwise `func.handle`).
    pub fn active_kernel_handle(&self, func: &KernelFunction) -> KernelHandle {
        self.promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .get(&func.handle)
            .map(|p| p.handle)
            .unwrap_or(func.handle)
    }

    /// Returns the currently active [`CompileTier`] for `func`.
    pub fn active_kernel_tier(&self, func: &KernelFunction) -> CompileTier {
        if self
            .promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .contains_key(&func.handle)
        {
            return CompileTier::Tier1Optimizing;
        }
        self.kernel_tiers
            .lock()
            .expect("kernel tiers lock")
            .get(&func.handle)
            .map(|&(_, tier)| tier)
            .unwrap_or(func.tier)
    }

    /// Returns the VMM registry associated with this context.
    pub fn vmm(&self) -> &VmmRegistry {
        &self.vmm
    }

    /// Reserves `size` bytes of contiguous device-backed VMM virtual address space aligned to
    /// `align.max(65536)` so kernels and copies can directly read/write mapped subranges.
    pub fn vmm_address_reserve(&self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        if size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation size must be a non-zero multiple of 64 KiB".to_owned(),
            ));
        }
        if align != 0 && !align.is_power_of_two() {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation alignment must be a power of two".to_owned(),
            ));
        }
        if (size as u64) > self.device_info.vram_bytes {
            return Err(RuntimeError::Hal(HalError::OutOfMemory(format!(
                "VMM reservation of {size} bytes exceeds device VRAM ({} bytes)",
                self.device_info.vram_bytes
            ))));
        }
        let actual_align = align.max(VMM_GRANULARITY);
        let va = self
            .memory
            .alloc(&*self.backend, self.device_index, size, actual_align)?;
        if let Err(e) = self.vmm.register_backed_reservation(va, size) {
            let _ = self.memory.free(&*self.backend, self.device_index, va);
            return Err(e);
        }
        Ok(va)
    }

    /// Frees a VMM virtual address reservation and returns its underlying device buffer.
    pub fn vmm_address_free(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let res = self.vmm.free_reservation(va, Some(size))?;
        if res.pool_backed {
            self.memory.free(&*self.backend, self.device_index, va)?;
        }
        Ok(())
    }

    /// Creates a physical VMM allocation handle on this context's device.
    pub fn vmm_create_physical(&self, size: usize) -> Result<u64, RuntimeError> {
        if size > 0 && size.is_multiple_of(VMM_GRANULARITY) && (size as u64) > self.device_info.vram_bytes {
            return Err(RuntimeError::Hal(HalError::OutOfMemory(format!(
                "VMM physical allocation of {size} bytes exceeds device VRAM ({} bytes)",
                self.device_info.vram_bytes
            ))));
        }
        self.vmm.create_physical(size, self.device_index)
    }

    /// Releases a physical VMM allocation handle.
    pub fn vmm_release_physical(&self, handle: u64) -> Result<(), RuntimeError> {
        self.vmm.release_physical(handle)
    }

    /// Maps `[offset, offset + size)` of `handle` into reserved virtual range `[va, va + size)`,
    /// restoring any previously snapshotted physical handle data via `copy_htod`.
    pub fn vmm_map(
        &self,
        va: u64,
        size: usize,
        offset: usize,
        handle: u64,
    ) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        self.vmm.map(va, size, offset, handle)?;
        if let Some(shadow_bytes) = self.vmm.read_shadow_slice(handle, offset, size) {
            self.backend
                .copy_htod(self.device_index, va, &shadow_bytes)?;
        }
        Ok(())
    }

    /// Unmaps `[va, va + size)` from the context's VMM registry, snapshotting live GPU data
    /// into each mapped physical handle's `shadow_data` via `copy_dtoh`. A failed snapshot leaves
    /// the mappings and shadows unchanged so callers can retry.
    pub fn vmm_unmap(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        self.vmm.unmap_with_snapshots(va, size, |seg_va, seg_size| {
            let mut snapshot = vec![0u8; seg_size];
            self.backend
                .copy_dtoh(self.device_index, &mut snapshot, seg_va)?;
            Ok(Some(snapshot))
        })
    }

    /// Sets access permissions across mapped VMM range `[va, va + size)`.
    pub fn vmm_set_access(
        &self,
        va: u64,
        size: usize,
        access: VmmAccessProt,
    ) -> Result<(), RuntimeError> {
        self.vmm.set_access(va, size, access)
    }

    /// Reserves a VMM virtual address range.
    pub fn vmm_reserve(&self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        let aligned_size = size.max(VMM_GRANULARITY).div_ceil(VMM_GRANULARITY) * VMM_GRANULARITY;
        self.vmm_address_reserve(aligned_size, align)
    }

    /// Frees a VMM virtual address reservation.
    pub fn vmm_free(&self, va: u64) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let res = self.vmm.free_reservation(va, None)?;
        if res.pool_backed {
            self.memory.free(&*self.backend, self.device_index, va)?;
        }
        Ok(())
    }

    /// Copies bytes from host slice to GPU buffer after synchronizing any dirty graph queues.
    pub fn copy_htod(&self, dst: u64, src: &[u8]) -> Result<(), RuntimeError> {
        self.copy_htod_on_stream(dst, src, None)
    }

    /// Copies bytes from host slice to GPU buffer on `stream`, using compute-blit out of a
    /// `USERPTR` staging buffer for large KFD transfers to bypass SR-IOV SDMA stalls.
    pub fn copy_htod_on_stream(
        &self,
        dst: u64,
        src: &[u8],
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if src.is_empty() {
            return Ok(());
        }
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let mut used_compute = false;
        if self.compute_dtoh_eligible(dst, src.len())
            && std::env::var("AMDA_DISABLE_COMPUTE_HTOD").as_deref() != Ok("1")
        {
            let mut staging_guard = self.dtoh_staging.lock().expect("dtoh staging lock");
            if let Some(staging) = self.ensure_dtoh_staging(&mut staging_guard) {
                used_compute = true;
                let target_q = stream.map_or(self.default_queue, |s| s.queue_id);
                self.flush_dirty_queues_except(target_q)?;
                let bulk_total = src.len() & !15usize;
                let mut offset = 0usize;
                while offset < bulk_total {
                    let chunk = (bulk_total - offset).min(staging.size) & !15usize;
                    // SAFETY: `staging.host_ptr` and `src` are disjoint valid buffers; queue was
                    // synchronized on previous iteration or `flush_dirty_queues_except`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src[offset..].as_ptr(),
                            staging.host_ptr,
                            chunk,
                        );
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    self.copy_dtod_compute(dst + offset as u64, staging.gpu_va, chunk, stream)?;
                    Stream {
                        queue_id: target_q,
                        flags: 0,
                    }
                    .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
                    self.dirty_queues
                        .lock()
                        .expect("dirty queues lock")
                        .remove(&target_q);
                    offset += chunk;
                }
                drop(staging_guard);
                if bulk_total < src.len() {
                    self.backend.copy_htod(
                        self.device_index,
                        dst + bulk_total as u64,
                        &src[bulk_total..],
                    )?;
                }
            }
        }
        if !used_compute {
            self.flush_dirty_queues()?;
            self.backend.copy_htod(self.device_index, dst, src)?;
        }
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "memcpy",
                "cudaMemcpyHtoD",
                self.device_index,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("bytes={}", src.len()),
            );
        }
        Ok(())
    }

    /// Copies bytes from GPU buffer into host slice after synchronizing any dirty graph queues.
    pub fn copy_dtoh(&self, dst: &mut [u8], src: u64) -> Result<(), RuntimeError> {
        self.copy_dtoh_on_stream(dst, src, None)
    }

    fn compute_dtoh_eligible(&self, src: u64, len: usize) -> bool {
        if self.device_info.backend_name != "kfd"
            || len < DTOH_COMPUTE_MIN_BYTES
            || !src.is_multiple_of(16)
            || std::env::var("AMDA_DISABLE_COMPUTE_DTOH").as_deref() == Ok("1")
        {
            return false;
        }
        if let Some((base, size)) = self.memory.contains_ptr(src) {
            return src - base + len as u64 <= size as u64;
        }
        self.vmm.contains_va(src) && self.vmm.contains_va(src + len as u64 - 1)
    }

    fn ensure_dtoh_staging<'a>(
        &self,
        guard: &'a mut Option<DtohStagingBuf>,
    ) -> Option<&'a DtohStagingBuf> {
        if guard.is_none() {
            let layout = std::alloc::Layout::from_size_align(DTOH_STAGING_BYTES, 4096).ok()?;
            // SAFETY: `layout` has non-zero size and page alignment.
            let host_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            if host_ptr.is_null() {
                return None;
            }
            match self
                .backend
                .register_userptr(self.device_index, host_ptr, DTOH_STAGING_BYTES)
            {
                Ok(gpu_va) => {
                    *guard = Some(DtohStagingBuf {
                        host_ptr,
                        layout,
                        gpu_va,
                        size: DTOH_STAGING_BYTES,
                    });
                }
                Err(_) => {
                    // SAFETY: `host_ptr` was allocated with `layout` and failed registration.
                    unsafe { std::alloc::dealloc(host_ptr, layout) };
                    return None;
                }
            }
        }
        guard.as_ref()
    }

    /// Copies bytes from GPU buffer into host slice, using compute-blit into a coherent
    /// `USERPTR` staging buffer for large KFD transfers to bypass SR-IOV SDMA stalls.
    pub fn copy_dtoh_on_stream(
        &self,
        dst: &mut [u8],
        src: u64,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if dst.is_empty() {
            return Ok(());
        }
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let mut used_compute = false;
        if self.compute_dtoh_eligible(src, dst.len()) {
            let mut staging_guard = self.dtoh_staging.lock().expect("dtoh staging lock");
            if let Some(staging) = self.ensure_dtoh_staging(&mut staging_guard) {
                used_compute = true;
                let target_q = stream.map_or(self.default_queue, |s| s.queue_id);
                self.flush_dirty_queues_except(target_q)?;
                let bulk_total = dst.len() & !15usize;
                let mut offset = 0usize;
                while offset < bulk_total {
                    let chunk = (bulk_total - offset).min(staging.size) & !15usize;
                    self.copy_dtod_compute(staging.gpu_va, src + offset as u64, chunk, stream)?;
                    Stream {
                        queue_id: target_q,
                        flags: 0,
                    }
                    .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
                    self.dirty_queues
                        .lock()
                        .expect("dirty queues lock")
                        .remove(&target_q);
                    // SAFETY: Queue wait completed; `staging.host_ptr` and `dst` are disjoint valid buffers.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            staging.host_ptr,
                            dst[offset..].as_mut_ptr(),
                            chunk,
                        );
                    }
                    offset += chunk;
                }
                drop(staging_guard);
                if bulk_total < dst.len() {
                    self.backend.copy_dtoh(
                        self.device_index,
                        &mut dst[bulk_total..],
                        src + bulk_total as u64,
                    )?;
                }
            }
        }
        if !used_compute {
            self.flush_dirty_queues()?;
            self.backend.copy_dtoh(self.device_index, dst, src)?;
        }
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "memcpy",
                "cudaMemcpyDtoH",
                self.device_index,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("bytes={}", dst.len()),
            );
        }
        Ok(())
    }

    /// Copies `len` bytes between two GPU buffers on the default stream.
    ///
    /// Large aligned non-overlapping copies on real hardware run as an asynchronous vectorized
    /// compute kernel across all compute units (CUDA permits device-to-device copies to return
    /// before completion); everything else synchronizes dirty queues and uses the HAL copy engine.
    pub fn copy_dtod(&self, dst: u64, src: u64, len: usize) -> Result<(), RuntimeError> {
        self.copy_dtod_on_stream(dst, src, len, None)
    }

    /// Copies `len` bytes between two GPU buffers, ordered on `stream` (or the default stream).
    pub fn copy_dtod_on_stream(
        &self,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if len == 0 || dst == src {
            return Ok(());
        }
        if self.compute_dtod_eligible(dst, src, len) {
            return self.copy_dtod_compute(dst, src, len, stream);
        }
        self.flush_dirty_queues()?;
        self.backend.copy_dtod(self.device_index, dst, src, len)?;
        Ok(())
    }

    fn compute_dtod_eligible(&self, dst: u64, src: u64, len: usize) -> bool {
        let forced = std::env::var("AMDA_FORCE_COMPUTE_DTOD").as_deref() == Ok("1");
        let disabled = std::env::var("AMDA_DISABLE_COMPUTE_DTOD").as_deref() == Ok("1");
        if disabled || (!forced && self.device_info.backend_name != "kfd") {
            return false;
        }
        if len < compute_dtod_min_bytes() || len < 16 {
            return false;
        }
        if !dst.is_multiple_of(16) || !src.is_multiple_of(16) || dst.abs_diff(src) < len as u64 {
            return false;
        }
        let covered = |ptr: u64| -> bool {
            if let Some((base, size)) = self.memory.contains_ptr(ptr) {
                return ptr - base + len as u64 <= size as u64;
            }
            self.vmm.contains_va(ptr) && self.vmm.contains_va(ptr + len as u64 - 1)
        };
        covered(dst) && covered(src)
    }

    /// Copies `len` bytes with the internal grid-stride `ld/st.global.v4.u32` kernel.
    ///
    /// `dst` and `src` must be 16-byte aligned and non-overlapping. Any `len % 16` tail is moved
    /// synchronously by the HAL copy engine before the asynchronous bulk kernel is enqueued.
    pub fn copy_dtod_compute(
        &self,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if !dst.is_multiple_of(16) || !src.is_multiple_of(16) || dst.abs_diff(src) < len as u64 {
            return Err(RuntimeError::InvalidArgument(
                "compute DtoD requires 16-byte aligned, non-overlapping buffers".to_owned(),
            ));
        }
        let bulk = len & !15usize;
        let tail = len - bulk;
        if tail > 0 {
            self.flush_dirty_queues()?;
            self.backend.copy_dtod(
                self.device_index,
                dst + bulk as u64,
                src + bulk as u64,
                tail,
            )?;
        }
        if bulk == 0 {
            return Ok(());
        }
        let module = self.internal_module()?;
        let func = module.kernels.get(DTOD_KERNEL_NAME).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal DtoD kernel missing".to_owned())
        })?;
        let n_vec = (bulk / 16) as u64;
        let blocks = n_vec
            .div_ceil(u64::from(DTOD_BLOCK_THREADS))
            .clamp(1, DTOD_MAX_BLOCKS) as u32;
        let dst_b = dst.to_le_bytes();
        let src_b = src.to_le_bytes();
        let n_b = n_vec.to_le_bytes();
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &src_b, &n_b],
        )
    }

    fn internal_module(&self) -> Result<Arc<LoadedModule>, RuntimeError> {
        let mut guard = self.internal_module.lock().expect("internal module lock");
        if let Some(m) = guard.as_ref() {
            return Ok(Arc::clone(m));
        }
        let module = Arc::new(LoadedModule::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
            DTOD_KERNEL_PTX.as_bytes(),
        )?);
        *guard = Some(Arc::clone(&module));
        Ok(module)
    }

    fn compute_memset_eligible(&self, dst: u64, byte_len: usize) -> bool {
        let forced = std::env::var("AMDA_FORCE_COMPUTE_MEMSET").as_deref() == Ok("1");
        let disabled = std::env::var("AMDA_DISABLE_COMPUTE_MEMSET").as_deref() == Ok("1");
        if disabled || (!forced && self.device_info.backend_name != "kfd") {
            return false;
        }
        if byte_len == 0 || !dst.is_multiple_of(4) || !byte_len.is_multiple_of(4) {
            return false;
        }
        if let Some((base, size)) = self.memory.contains_ptr(dst) {
            return dst - base + byte_len as u64 <= size as u64;
        }
        self.vmm.contains_va(dst) && self.vmm.contains_va(dst + byte_len as u64 - 1)
    }

    fn memset_d32_compute(
        &self,
        dst: u64,
        value: u32,
        n_words: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if n_words == 0 {
            return Ok(());
        }
        let module = self.internal_module()?;
        let func = module.kernels.get(MEMSET_D32_KERNEL_NAME).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal memset_d32 kernel missing".to_owned())
        })?;
        let n_u64 = n_words as u64;
        let blocks = n_u64
            .div_ceil(u64::from(DTOD_BLOCK_THREADS))
            .clamp(1, DTOD_MAX_BLOCKS) as u32;
        let dst_b = dst.to_le_bytes();
        let val_b = value.to_le_bytes();
        let n_b = n_u64.to_le_bytes();
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &val_b, &n_b],
        )
    }

    /// Fills `count` bytes starting at `dst` with `value` asynchronously on `stream` when
    /// 4-byte aligned on KFD, or synchronously via HAL `copy_htod` fallback otherwise.
    pub fn memset_d8_on_stream(
        &self,
        dst: u64,
        value: u8,
        count: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if count == 0 {
            return Ok(());
        }
        if self.compute_memset_eligible(dst, count) {
            let word = u32::from_le_bytes([value; 4]);
            return self.memset_d32_compute(dst, word, count / 4, stream);
        }
        self.flush_dirty_queues()?;
        let chunk_len = count.min(CONTEXT_MEMSET_CHUNK_BYTES);
        let buf = vec![value; chunk_len];
        let mut offset = 0usize;
        while offset < count {
            let step = (count - offset).min(CONTEXT_MEMSET_CHUNK_BYTES);
            let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                RuntimeError::InvalidArgument("memset_d8 address overflow".to_owned())
            })?;
            self.backend.copy_htod(self.device_index, addr, &buf[..step])?;
            offset += step;
        }
        Ok(())
    }

    /// Fills `count` bytes starting at `dst` with `value` on the default stream.
    pub fn memset_d8(&self, dst: u64, value: u8, count: usize) -> Result<(), RuntimeError> {
        self.memset_d8_on_stream(dst, value, count, None)
    }

    /// Fills `count` 32-bit words starting at `dst` with `value` asynchronously on `stream`
    /// when 4-byte aligned on KFD, or synchronously via HAL `copy_htod` fallback otherwise.
    pub fn memset_d32_on_stream(
        &self,
        dst: u64,
        value: u32,
        count: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        let total_bytes = count.checked_mul(4).ok_or_else(|| {
            RuntimeError::InvalidArgument("memset_d32 byte size overflow".to_owned())
        })?;
        if total_bytes == 0 {
            return Ok(());
        }
        if self.compute_memset_eligible(dst, total_bytes) {
            return self.memset_d32_compute(dst, value, count, stream);
        }
        self.flush_dirty_queues()?;
        let word = value.to_le_bytes();
        let chunk_words = count.clamp(1, CONTEXT_MEMSET_CHUNK_BYTES / 4);
        let mut buf = Vec::with_capacity(chunk_words * 4);
        for _ in 0..chunk_words {
            buf.extend_from_slice(&word);
        }
        let mut offset = 0usize;
        while offset < total_bytes {
            let step = (total_bytes - offset).min(buf.len());
            let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                RuntimeError::InvalidArgument("memset_d32 address overflow".to_owned())
            })?;
            self.backend.copy_htod(self.device_index, addr, &buf[..step])?;
            offset += step;
        }
        Ok(())
    }

    /// Fills `count` 32-bit words starting at `dst` with `value` on the default stream.
    pub fn memset_d32(&self, dst: u64, value: u32, count: usize) -> Result<(), RuntimeError> {
        self.memset_d32_on_stream(dst, value, count, None)
    }

    /// Compiles and loads a module from HSACO, fatbin, or PTX source bytes.
    pub fn load_module(&self, data: &[u8]) -> Result<LoadedModule, RuntimeError> {
        if (amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data))
            && self.device_info.backend_name != "kfd"
        {
            // Matrix-Core (MFMA/WMMA) modules are native LLVM machine code without an `.amda.ir`
            // payload, so the virtual GPU cannot execute them; callers fall back to portable PTX.
            return Err(RuntimeError::InvalidArgument(
                "Matrix-Core module requires a hardware (KFD) backend".to_owned(),
            ));
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        let t0 = trace_enabled().then(Instant::now);
        let module = LoadedModule::load_shared(
            &self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
            data,
        )?;
        {
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            for kf in module.kernels.values() {
                kt.entry(kf.handle).or_insert((0, kf.tier));
            }
        }
        {
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            match module.tier {
                CompileTier::Tier0Fast => st.tier0_compiles += 1,
                CompileTier::Tier1Optimizing => st.tier1_compiles += 1,
            }
        }
        if let Some(start) = t0 {
            let k_summary = if let Some(lazy_n) = module.lazy_kernel_count() {
                format!("lazy:{lazy_n}")
            } else {
                let k_names: Vec<&str> = module.kernels.keys().map(String::as_str).collect();
                k_names.join(",")
            };
            trace_log(
                "runtime",
                &format!(
                    "load_module dev={} isa={} tier={} input={}B kernels=[{}] dt_us={}",
                    self.device_index,
                    self.device_info.isa,
                    module.tier.as_str(),
                    data.len(),
                    k_summary,
                    start.elapsed().as_micros()
                ),
            );
        }
        Ok(module)
    }

    /// Unloads a previously loaded module from the HAL backend.
    pub fn unload_module(&self, module: LoadedModule) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let (lazy_handles, lazy_objs) = module.drain_lazy_resources();
        let promoted_objs: Vec<CodeObjectId> = {
            let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            let mut objs = Vec::new();
            for kf in module.kernels.values() {
                kt.remove(&kf.handle);
                if let Some(p) = pk.remove(&kf.handle) {
                    objs.push(p.code_object);
                }
            }
            for h in lazy_handles {
                kt.remove(&h);
                if let Some(p) = pk.remove(&h) {
                    objs.push(p.code_object);
                }
            }
            objs
        };
        for obj in promoted_objs {
            let _ = self.backend.unload_code_object(obj);
        }
        for obj in lazy_objs {
            let _ = self.backend.unload_code_object(obj);
        }
        if module.code_object.0 != 0 {
            self.backend.unload_code_object(module.code_object)?;
        }
        Ok(())
    }

    /// Creates a new stream backed by a pooled or freshly created AQL queue.
    pub fn create_stream(&self, flags: u32) -> Result<Stream, RuntimeError> {
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        let recycled = self.free_queues.lock().expect("free_queues lock").pop();
        let queue_id = match recycled {
            Some(qid) => qid,
            None => self.backend.create_queue(self.device_index, 4096)?,
        };
        Ok(Stream { queue_id, flags })
    }

    /// Destroys a stream after synchronizing any dirty queues, recycling up to `MAX_POOLED_QUEUES`
    /// hardware queues to avoid KFD queue create/destroy thrashing on transient streams.
    pub fn destroy_stream(&self, stream: Stream) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        // Completion was confirmed before this queue can be recycled.
        if let Some(ring) = self.kernarg_ring.lock().expect("kernarg ring lock").as_mut() {
            ring.retire_queue(stream.queue_id);
        }
        if stream.queue_id != self.default_queue {
            let mut fq = self.free_queues.lock().expect("free_queues lock");
            if fq.len() < MAX_POOLED_QUEUES {
                fq.push(stream.queue_id);
            } else {
                drop(fq);
                self.backend.destroy_queue(stream.queue_id)?;
            }
        }
        Ok(())
    }

    /// Synchronizes all prior work on `stream`.
    pub fn synchronize_stream(&self, stream: Stream) -> Result<(), RuntimeError> {
        // Take only the marks preceding the fence. Concurrent submitters must
        // keep their newer marks, including on a failed synchronization.
        let q = stream.queue_id;
        let had_events = self
            .event_queues
            .lock()
            .expect("event queues lock")
            .remove(&q);
        let dirty = self
            .dirty_queues
            .lock()
            .expect("dirty queues lock")
            .remove(&q);
        if let Err(e) = stream.synchronize_with_pool(&*self.backend, Some(&self.signal_pool)) {
            if had_events {
                self.event_queues
                    .lock()
                    .expect("event queues lock")
                    .insert(q);
            }
            if dirty {
                self.dirty_queues
                    .lock()
                    .expect("dirty queues lock")
                    .insert(q);
            }
            return Err(e);
        }
        self.reclaim_event_signals();
        Ok(())
    }

    /// Synchronizes all work on the context's default stream and any dirty streams.
    pub fn synchronize(&self) -> Result<(), RuntimeError> {
        self.synchronize_stream(self.default_stream())?;
        self.flush_dirty_queues()?;
        self.reclaim_event_signals();
        Ok(())
    }

    /// Creates an HSA signal-backed event lazily (no signal allocated until `record_event`).
    pub fn create_event(&self, flags: u32) -> Result<Event, RuntimeError> {
        Ok(Event::with_retirement(
            flags,
            Arc::clone(&self.retired_signals),
            Some(Arc::downgrade(&self.backend)),
        ))
    }

    fn reclaim_event_signals(&self) {
        self.retired_signals
            .lock()
            .expect("event retirement lock")
            .reclaim(&*self.backend, Some(&self.signal_pool));
    }

    /// Releases the handle immediately. Unfinished recordings and waits remain owned by the runtime.
    pub fn destroy_event(&self, event: Event) -> Result<(), RuntimeError> {
        event.check_backend(&*self.backend)?;
        event.retire_into(&self.retired_signals);
        self.reclaim_event_signals();
        Ok(())
    }

    /// Records `event` on `stream`.
    pub fn record_event(&self, event: &Event, stream: Option<Stream>) -> Result<(), RuntimeError> {
        let target = stream.unwrap_or_else(|| self.default_stream());
        event.record_with_pool(&*self.backend, target, Some(&self.signal_pool))?;
        self.event_queues
            .lock()
            .expect("event queues lock")
            .insert(target.queue_id);
        Ok(())
    }

    /// Waits for `event` completion.
    pub fn synchronize_event(&self, event: &Event) -> Result<(), RuntimeError> {
        event.synchronize(&*self.backend)
    }

    /// Non-blocking check whether `event` has completed.
    pub fn query_event(&self, event: &Event) -> Result<bool, RuntimeError> {
        event.query(&*self.backend)
    }

    /// Computes elapsed milliseconds between two completed events, preferring hardware timestamps.
    pub fn event_elapsed_ms(&self, start: &Event, end: &Event) -> Result<f32, RuntimeError> {
        Event::elapsed_ms_with_backend(start, end, &*self.backend)
    }

    /// Makes `stream` (or the context's default stream) wait for `event`.
    pub fn stream_wait_event(
        &self,
        stream: Option<Stream>,
        event: &Event,
    ) -> Result<(), RuntimeError> {
        let target = stream.unwrap_or_else(|| self.default_stream());
        if target.wait_event_with_pool(&*self.backend, event, Some(&self.signal_pool))? {
            self.event_queues
                .lock()
                .expect("event queues lock")
                .insert(target.queue_id);
        }
        Ok(())
    }

    /// Launches a kernel onto `stream` (or the default stream), converting CUDA `grid_dim`
    /// (in blocks) to HSA `grid_size` (total work-items = `grid_dim * block_dim`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_kernel(
        &self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        stream: Option<Stream>,
        arg_slices: &[&[u8]],
    ) -> Result<(), RuntimeError> {
        if grid_dim.contains(&0) || block_dim.contains(&0) {
            return Err(RuntimeError::InvalidArgument(
                "grid and block dimensions must be >= 1".to_owned(),
            ));
        }

        let target_stream = stream.unwrap_or_else(|| self.default_stream());
        let promoted = self
            .promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .get(&func.handle)
            .cloned();
        let (base_handle, wp_candidate, wp_lds, active_meta) = match &promoted {
            Some(p) => (
                p.handle,
                p.warp_packed_handle,
                p.warp_packed_lds_bytes,
                &p.metadata,
            ),
            None => (
                func.handle,
                func.warp_packed_handle,
                func.warp_packed_lds_bytes,
                &func.metadata,
            ),
        };
        let raw_kernarg_bytes = pack_kernargs(active_meta, arg_slices)?;
        if func.is_mmq_fixup {
            if let Some((dst_ptr, tmp_ptr)) =
                decode_ggml_mmq_fixup_ptrs(active_meta, &raw_kernarg_bytes)
            {
                if self
                    .elided_mmq_fixups
                    .lock()
                    .expect("elided mmq fixups lock")
                    .remove(&(target_stream.queue_id, dst_ptr, tmp_ptr))
                {
                    return Ok(());
                }
            }
        }
        let mmq_override = func.mmq_symbol.and_then(|parsed| {
            let table = self.mmq_native_table()?;
            let dec = decode_ggml_mmq_launch_for_target(
                parsed,
                active_meta,
                &raw_kernarg_bytes,
                self.device_info.features.compute_units,
                self.device_info.isa.is_cdna(),
            )?;
            let entry = table.kernels.get(&(dec.variant, dec.qtype))?.clone();
            Some((entry, dec))
        });
        if let Some((_, ref dec)) = mmq_override {
            if dec.split_k > 1 && dec.dst_clear_words > 0 {
                self.memset_d32_on_stream(
                    dec.dst_ptr,
                    0,
                    dec.dst_clear_words,
                    Some(target_stream),
                )?;
            }
            if dec.tmp_fixup_ptr != 0 {
                self.elided_mmq_fixups
                    .lock()
                    .expect("elided mmq fixups lock")
                    .insert((target_stream.queue_id, dec.dst_ptr, dec.tmp_fixup_ptr));
            }
        }
        let mmvq_override = if mmq_override.is_some() {
            None
        } else {
            func.mmvq_symbol.and_then(|parsed| {
                let table = self.mmvq_native_table()?;
                let dec = decode_ggml_mmvq_launch(
                    parsed,
                    active_meta,
                    grid_dim,
                    block_dim,
                    &raw_kernarg_bytes,
                )?;
                let entry = table.single.get(&(dec.width, dec.qtype))?.clone();
                Some((entry, dec))
            })
        };
        let mut fattn_override = None;
        if mmq_override.is_none() && mmvq_override.is_none() {
            if func.is_fattn_combine {
                if let Some((parts_ptr, meta_ptr, real_dst_ptr)) =
                    decode_ggml_fattn_combine_ptrs(active_meta, &raw_kernarg_bytes)
                {
                    if let Some(mut dec) = self
                        .pending_fattn_combines
                        .lock()
                        .expect("pending fattn combines lock")
                        .remove(&(target_stream.queue_id, parts_ptr, meta_ptr))
                    {
                        if let Some(table) = self.fattn_native_table() {
                            patch_ggml_fattn_dst_ptr(&mut dec.kernarg, real_dst_ptr);
                            fattn_override = Some((table.prefill.clone(), dec));
                        }
                    }
                }
            } else if let Some(parsed) = func.fattn_tile_symbol {
                if let Some(table) = self.fattn_native_table() {
                    if let Some(dec) =
                        decode_ggml_fattn_tile_launch(parsed, active_meta, &raw_kernarg_bytes)
                    {
                        if grid_dim[1] > 1 && dec.dst_meta_ptr != 0 {
                            self.pending_fattn_combines
                                .lock()
                                .expect("pending fattn combines lock")
                                .insert((target_stream.queue_id, dec.dst_ptr, dec.dst_meta_ptr), dec);
                            return Ok(());
                        }
                        fattn_override = Some((table.prefill.clone(), dec));
                    }
                }
            }
        }

        let (active_handle, active_meta, grid_dim, block_dim, shared_mem, was_warp_packed, kernarg_bytes) =
            if let Some((ref entry, ref dec)) = mmq_override {
                (
                    entry.handle,
                    &entry.metadata,
                    dec.grid_dim,
                    dec.block_dim,
                    0,
                    false,
                    dec.kernarg.to_vec(),
                )
            } else if let Some((ref entry, ref dec)) = mmvq_override {
                (
                    entry.handle,
                    &entry.metadata,
                    dec.grid_dim,
                    dec.block_dim,
                    0,
                    false,
                    dec.kernarg.to_vec(),
                )
            } else if let Some((ref entry, ref dec)) = fattn_override {
                (
                    entry.handle,
                    &entry.metadata,
                    dec.grid_dim,
                    dec.block_dim,
                    0,
                    false,
                    dec.kernarg.to_vec(),
                )
            } else if let Some(wp_handle) = wp_candidate.filter(|_| {
                self.device_info.isa.native_wave_size() == 64
                    && self.device_info.backend_name != "mock-virtual-gpu"
                    && shared_mem == 0
                    && block_dim == [32, 1, 1]
                    && grid_dim[0] >= 2
                    && grid_dim[0].is_multiple_of(2)
                    && std::env::var("AMDA_DISABLE_WARP_PACK").as_deref() != Ok("1")
            }) {
                (
                    wp_handle,
                    active_meta,
                    [grid_dim[0] / 2, grid_dim[1], grid_dim[2]],
                    [64, 1, 1],
                    wp_lds,
                    true,
                    raw_kernarg_bytes,
                )
            } else {
                (
                    base_handle,
                    active_meta,
                    grid_dim,
                    block_dim,
                    shared_mem,
                    false,
                    raw_kernarg_bytes,
                )
            };
        if was_warp_packed {
            if let Ok(mut st) = self.tier_stats.lock() {
                st.warp_packed_launches += 1;
            }
        }
        let setup_dims = if grid_dim[2] > 1 || block_dim[2] > 1 {
            3
        } else if grid_dim[1] > 1 || block_dim[1] > 1 {
            2
        } else {
            1
        };
        if !profile_enabled()
            && !self.sync_launch.load(Ordering::Relaxed)
            && self.launch_kernel_async(
                func,
                active_handle,
                active_meta,
                grid_dim,
                block_dim,
                setup_dims,
                shared_mem,
                target_stream,
                &kernarg_bytes,
            )?
        {
            self.record_launch_and_maybe_promote(func)?;
            return Ok(());
        }

        let kernarg_ptr = if active_meta.kernarg_segment_size > 0 {
            let ptr = self.memory.alloc(
                &*self.backend,
                self.device_index,
                active_meta.kernarg_segment_size as usize,
                64,
            )?;
            if let Err(e) = self.backend.copy_htod(self.device_index, ptr, &kernarg_bytes) {
                let _ = self.memory.free(&*self.backend, self.device_index, ptr);
                return Err(e.into());
            }
            ptr
        } else {
            0
        };

        let sig = acquire_pooled_signal(
            &*self.backend,
            Some(&self.signal_pool),
            Some(&self.retired_signals),
            1,
        )?;

        let pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: setup_dims,
            workgroup_size_x: u16::try_from(block_dim[0]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.x exceeds u16::MAX".to_owned())
            })?,
            workgroup_size_y: u16::try_from(block_dim[1]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.y exceeds u16::MAX".to_owned())
            })?,
            workgroup_size_z: u16::try_from(block_dim[2]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.z exceeds u16::MAX".to_owned())
            })?,
            reserved0: 0,
            grid_size_x: grid_dim[0]
                .checked_mul(block_dim[0])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_x overflow".to_owned()))?,
            grid_size_y: grid_dim[1]
                .checked_mul(block_dim[1])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_y overflow".to_owned()))?,
            grid_size_z: grid_dim[2]
                .checked_mul(block_dim[2])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_z overflow".to_owned()))?,
            private_segment_size: active_meta.private_segment_fixed_size,
            group_segment_size: shared_mem.max(active_meta.group_segment_fixed_size),
            kernel_object: active_handle.0,
            kernarg_address: kernarg_ptr,
            reserved2: 0,
            completion_signal: sig.0,
        };

        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let t0 = trace_enabled().then(Instant::now);
        if let Err(submit_err) = self
            .backend
            .submit_aql_packet(target_stream.queue_id, &pkt.to_bytes())
        {
            release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
            if kernarg_ptr != 0 {
                let _ = self.memory.free(&*self.backend, self.device_index, kernarg_ptr);
            }
            return Err(submit_err.into());
        }

        if let Err(wait_err) = self.backend.signal_wait(sig, 0) {
            // Quarantine/leak `sig` and `kernarg_ptr` while a hung GPU might still access them!
            return Err(wait_err.into());
        }

        if let Some((start_us, host_t0)) = prof_ts {
            let (dur_us, hw_timed) = match self.backend.signal_timestamps_ns(sig) {
                Ok(Some((s_ns, e_ns))) if e_ns >= s_ns => {
                    ((e_ns - s_ns) as f64 / 1_000.0, true)
                }
                _ => (host_t0.elapsed().as_nanos() as f64 / 1_000.0, false),
            };
            record_profile_event(
                "kernel",
                &func.name,
                self.device_index,
                start_us,
                dur_us,
                hw_timed,
                &format!(
                    "grid={:?} block={:?} lds={}B warp_packed={}",
                    grid_dim, block_dim, pkt.group_segment_size, was_warp_packed
                ),
            );
        }

        release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
        if kernarg_ptr != 0 {
            let _ = self.memory.free(&*self.backend, self.device_index, kernarg_ptr);
        }

        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_kernel name={} grid={:?} block={:?} lds={}B kernarg=[{}] wait_us={}",
                    func.name,
                    grid_dim,
                    block_dim,
                    pkt.group_segment_size,
                    format_hex_preview(&kernarg_bytes, 24),
                    start.elapsed().as_micros()
                ),
            );
        }

        self.record_launch_and_maybe_promote(func)?;
        Ok(())
    }

    /// Submits a dispatch without waiting for completion, staging kernargs in the context's
    /// kernarg ring. Returns `Ok(false)` if the kernarg block does not fit a ring segment so the
    /// caller can fall back to the blocking path.
    #[allow(clippy::too_many_arguments)]
    fn launch_kernel_async(
        &self,
        func: &KernelFunction,
        active_handle: KernelHandle,
        active_meta: &KernelMetadata,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        setup_dims: u16,
        shared_mem: u32,
        target_stream: Stream,
        kernarg_bytes: &[u8],
    ) -> Result<bool, RuntimeError> {
        let workgroup_size = |v: u32, axis: &str| {
            u16::try_from(v).map_err(|_| {
                RuntimeError::InvalidArgument(format!("block_dim.{axis} exceeds u16::MAX"))
            })
        };
        let grid_size = |g: u32, b: u32, axis: &str| {
            g.checked_mul(b).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("grid_size_{axis} overflow"))
            })
        };
        let mut pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: setup_dims,
            workgroup_size_x: workgroup_size(block_dim[0], "x")?,
            workgroup_size_y: workgroup_size(block_dim[1], "y")?,
            workgroup_size_z: workgroup_size(block_dim[2], "z")?,
            reserved0: 0,
            grid_size_x: grid_size(grid_dim[0], block_dim[0], "x")?,
            grid_size_y: grid_size(grid_dim[1], block_dim[1], "y")?,
            grid_size_z: grid_size(grid_dim[2], block_dim[2], "z")?,
            private_segment_size: active_meta.private_segment_fixed_size,
            group_segment_size: shared_mem.max(active_meta.group_segment_fixed_size),
            kernel_object: active_handle.0,
            kernarg_address: 0,
            reserved2: 0,
            completion_signal: 0,
        };

        // Preserve the old implicit cross-stream ordering: eager launches used to block, so work
        // on another queue was always complete before a launch on this queue started.
        self.flush_dirty_queues_except(target_stream.queue_id)?;

        let t0 = trace_enabled().then(Instant::now);
        let mut ring_guard = self.kernarg_ring.lock().expect("kernarg ring lock");
        let mut ring_wrapped = false;
        if active_meta.kernarg_segment_size > 0 {
            if ring_guard.is_none() {
                let base = self
                    .backend
                    .alloc_vram(self.device_index, KERNARG_RING_BYTES, 4096)?;
                *ring_guard = Some(KernargRing::new(base, KERNARG_RING_BYTES));
            }
            let Some(ring) = ring_guard.as_mut() else {
                return Ok(false);
            };
            if kernarg_bytes.len() > ring.max_block() {
                return Ok(false);
            }
            let Some((ptr, wrapped)) = ring.reserve(
                &*self.backend,
                &self.signal_pool,
                kernarg_bytes.len(),
                target_stream.queue_id,
            )?
            else {
                return Ok(false);
            };
            ring_wrapped = wrapped;
            self.backend
                .copy_htod(self.device_index, ptr, kernarg_bytes)?;
            pkt.kernarg_address = ptr;
        }

        let force_sys = std::env::var_os("AMDA_ASYNC_SYSTEM_FENCE").is_some_and(|v| v == "1");
        let already_dirty = self
            .dirty_queues
            .lock()
            .expect("dirty queues lock")
            .contains(&target_stream.queue_id);
        let acquire_scope = if force_sys || !already_dirty || ring_wrapped {
            FenceScope::System
        } else {
            FenceScope::Agent
        };
        let release_scope = if force_sys {
            FenceScope::System
        } else {
            FenceScope::Agent
        };
        pkt.header = encode_aql_header(
            AqlPacketType::KernelDispatch,
            true,
            acquire_scope,
            release_scope,
        );

        let submitted = self
            .backend
            .submit_aql_packet(target_stream.queue_id, &pkt.to_bytes());
        // An error can arrive after a packet is published. Keep the queue
        // pending until synchronization confirms whether it ran. Inserting
        // after the attempt also preserves submissions racing with a flush.
        self.dirty_queues
            .lock()
            .expect("dirty queues lock")
            .insert(target_stream.queue_id);
        submitted?;
        drop(ring_guard);

        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_kernel[async] name={} grid={:?} block={:?} lds={}B kernarg=[{}] submit_us={}",
                    func.name,
                    grid_dim,
                    block_dim,
                    pkt.group_segment_size,
                    format_hex_preview(kernarg_bytes, 24),
                    start.elapsed().as_micros()
                ),
            );
        }
        Ok(true)
    }

    fn record_launch_and_maybe_promote(&self, func: &KernelFunction) -> Result<(), RuntimeError> {
        let threshold = self.promote_threshold.load(Ordering::Relaxed);
        let should_promote = {
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            let entry = kt.entry(func.handle).or_insert((0, func.tier));
            entry.0 += 1;
            entry.1 == CompileTier::Tier0Fast && entry.0 >= threshold
        };

        {
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            st.total_launches += 1;
        }

        if should_promote {
            if let Some(ir_kernel) = &func.ir_kernel {
                if self
                    .promoted_kernels
                    .lock()
                    .expect("promoted kernels lock")
                    .contains_key(&func.handle)
                {
                    return Ok(());
                }
                let single_mod = IrModule {
                    target: self.device_info.isa,
                    kernels: vec![(**ir_kernel).clone()],
                };
                let promoted = self.compiler.compile_ir_at_tier(
                    &single_mod,
                    self.device_info.isa,
                    CompileTier::Tier1Optimizing,
                )?;
                if self.device_info.backend_name == "kfd" {
                    self.flush_dirty_queues()?;
                }
                let code_obj = self
                    .backend
                    .load_code_object(self.device_index, &promoted.hsaco)?;
                let (new_handle, new_meta) = match self.backend.get_kernel(code_obj, &func.name) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = self.backend.unload_code_object(code_obj);
                        return Err(e.into());
                    }
                };
                let wp_name = format!("{}{WARP_PACK64_SUFFIX}", func.name);
                let (new_wp_handle, new_wp_lds) = match self.backend.get_kernel(code_obj, &wp_name)
                {
                    Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
                    Err(_) => (None, 0),
                };

                let inserted = {
                    let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
                    let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
                    if let Some(kt_entry) = kt.get_mut(&func.handle) {
                        if let Entry::Vacant(slot) = pk.entry(func.handle) {
                            slot.insert(PromotedKernel {
                                handle: new_handle,
                                warp_packed_handle: new_wp_handle,
                                warp_packed_lds_bytes: new_wp_lds,
                                metadata: new_meta,
                                code_object: code_obj,
                            });
                            kt_entry.1 = CompileTier::Tier1Optimizing;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if !inserted {
                    let _ = self.backend.unload_code_object(code_obj);
                    return Ok(());
                }

                let mut st = self.tier_stats.lock().expect("tier stats lock");
                st.hot_promotions += 1;
                st.tier1_compiles += 1;
            }
        }
        Ok(())
    }

    /// Instantiates an [`ExecutionGraph`] into an [`ExecutableGraph`] tied to this context,
    /// automatically applying cross-kernel IR fusion unless `AMDA_DISABLE_FUSION=1`.
    pub fn instantiate_graph(&self, graph: &ExecutionGraph) -> Result<ExecutableGraph, RuntimeError> {
        let enable_fusion = std::env::var("AMDA_DISABLE_FUSION").as_deref() != Ok("1");
        self.instantiate_graph_with_fusion(graph, enable_fusion)
    }

    fn promoted_snapshot(&self) -> PromotedKernelMap {
        self.promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    (
                        v.handle,
                        v.warp_packed_handle.map(|h| (h, v.warp_packed_lds_bytes)),
                        v.metadata.clone(),
                    ),
                )
            })
            .collect()
    }

    /// Instantiates an [`ExecutionGraph`] with explicit control over cross-kernel fusion.
    pub fn instantiate_graph_with_fusion(
        &self,
        graph: &ExecutionGraph,
        enable_fusion: bool,
    ) -> Result<ExecutableGraph, RuntimeError> {
        // For multi-kernel replay graphs (`>= 8` nodes, e.g. LLM token decode), pre-promote any
        // remaining Tier 0 kernels to Tier 1 LLVM before baking AQL packets so steady-state replay
        // reaches peak deterministic throughput from Repetition #1 without background JIT jitter.
        if graph.node_count() >= 8
            && amda_compiler::TierPolicy::from_env() != amda_compiler::TierPolicy::ForceTier0
        {
            let mut flushed_for_promo = false;
            for (orig_handle, kname, ir_k) in graph.tier0_promotion_candidates() {
                let needs_promo = {
                    let kt = self.kernel_tiers.lock().expect("kernel tiers lock");
                    let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
                    !pk.contains_key(&orig_handle)
                        && kt
                            .get(&orig_handle)
                            .is_some_and(|&(_, tier)| tier == CompileTier::Tier0Fast)
                };
                if !needs_promo {
                    continue;
                }
                let single_mod = IrModule {
                    target: self.device_info.isa,
                    kernels: vec![(*ir_k).clone()],
                };
                let Ok(promoted) = self.compiler.compile_ir_at_tier(
                    &single_mod,
                    self.device_info.isa,
                    CompileTier::Tier1Optimizing,
                ) else {
                    // External LLVM unavailable (Core-Only mode): keep Tier 0 handle seamlessly.
                    break;
                };
                if !flushed_for_promo && self.device_info.backend_name == "kfd" {
                    self.flush_dirty_queues()?;
                    flushed_for_promo = true;
                }
                if let Ok(code_obj) = self
                    .backend
                    .load_code_object(self.device_index, &promoted.hsaco)
                {
                    if let Ok((new_handle, new_meta)) = self.backend.get_kernel(code_obj, &kname) {
                        let wp_name = format!("{kname}{WARP_PACK64_SUFFIX}");
                        let (new_wp_handle, new_wp_lds) =
                            match self.backend.get_kernel(code_obj, &wp_name) {
                                Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
                                Err(_) => (None, 0),
                            };
                        let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
                        let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
                        if let Entry::Vacant(slot) = pk.entry(orig_handle) {
                            slot.insert(PromotedKernel {
                                handle: new_handle,
                                warp_packed_handle: new_wp_handle,
                                warp_packed_lds_bytes: new_wp_lds,
                                metadata: new_meta,
                                code_object: code_obj,
                            });
                            kt.entry(orig_handle)
                                .and_modify(|e| e.1 = CompileTier::Tier1Optimizing)
                                .or_insert((1, CompileTier::Tier1Optimizing));
                            drop(kt);
                            drop(pk);
                            let mut st = self.tier_stats.lock().expect("tier stats lock");
                            st.tier1_compiles += 1;
                        } else {
                            let _ = self.backend.unload_code_object(code_obj);
                        }
                    } else {
                        let _ = self.backend.unload_code_object(code_obj);
                    }
                }
            }
        }
        let promoted_snapshot = self.promoted_snapshot();
        let mmvq_table = self.mmvq_native_table();
        let mmq_table = self.mmq_native_table();
        let fattn_table = self.fattn_native_table();
        let exec = graph.instantiate_from_context(
            Arc::clone(&self.backend),
            Arc::clone(&self.memory),
            &self.compiler,
            self.device_info.isa,
            self.device_index,
            self.device_info.features.compute_units,
            enable_fusion,
            &promoted_snapshot,
            mmvq_table,
            mmq_table,
            fattn_table,
            Arc::clone(&self.dirty_queues),
            Arc::clone(&self.signal_pool),
        )?;
        if exec.fused_pairs() > 0 {
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            st.hot_promotions += exec.fused_pairs() as u64;
            st.tier1_compiles += exec.fused_pairs() as u64;
        }
        Ok(exec)
    }

    /// Non-blocking in-place graph executable update probe (`Ok(None)` when ring-wrap sync or
    /// non-USERPTR copy is needed so callers holding outer locks can retry unlocked).
    pub fn try_update_graph_in_place_nonblocking(
        &self,
        exec: &ExecutableGraph,
        new_graph: &ExecutionGraph,
    ) -> Result<Option<bool>, RuntimeError> {
        {
            let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            if exec.try_fast_noop_update(new_graph, |kh| pk.get(&kh).map(|p| p.handle)) {
                return Ok(Some(true));
            }
        }
        let promoted = self.promoted_snapshot();
        exec.try_update_in_place_with_promoted(new_graph, Some(&promoted), true)
    }

    /// Updates `exec` in place to match `new_graph` when topology and kernel handles match.
    pub fn try_update_graph_in_place(
        &self,
        exec: &ExecutableGraph,
        new_graph: &ExecutionGraph,
    ) -> Result<bool, RuntimeError> {
        {
            let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            if exec.try_fast_noop_update(new_graph, |kh| pk.get(&kh).map(|p| p.handle)) {
                return Ok(true);
            }
        }
        let promoted = self.promoted_snapshot();
        Ok(exec
            .try_update_in_place_with_promoted(new_graph, Some(&promoted), false)?
            .unwrap_or(false))
    }

    /// Replays an [`ExecutableGraph`] on `stream` (or the context's default stream).
    pub fn launch_graph(
        &self,
        exec: &ExecutableGraph,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        let t0 = trace_enabled().then(Instant::now);
        let res = exec.launch(stream.unwrap_or_else(|| self.default_stream()));
        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_graph steps={} status={} dt_us={}",
                    exec.step_count(),
                    if res.is_ok() { "ok" } else { "err" },
                    start.elapsed().as_micros()
                ),
            );
        }
        res
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let queues_flushed = self.flush_dirty_queues().is_ok();
        if let Ok(mut ring) = self.kernarg_ring.lock() {
            if let Some(mut r) = ring.take() {
                let ring_drained = r.drain(&*self.backend, &self.signal_pool).is_ok();
                // A failed fence does not prove that the GPU has stopped
                // reading this allocation. Quarantine its VRAM in that case.
                if queues_flushed && ring_drained {
                    let _ = self.backend.free_vram(self.device_index, r.base());
                }
            }
        }
        if let Ok(mut im) = self.internal_module.lock() {
            if let Some(m) = im.take() {
                if let Ok(module) = Arc::try_unwrap(m) {
                    let (_, lazy_objs) = module.drain_lazy_resources();
                    for obj in lazy_objs {
                        let _ = self.backend.unload_code_object(obj);
                    }
                    if module.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(module.code_object);
                    }
                }
            }
        }
        if let Ok(mut mt) = self.mmvq_table.lock() {
            if let Some(Some(table)) = mt.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        if let Ok(mut mt) = self.mmq_table.lock() {
            if let Some(Some(table)) = mt.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        if let Ok(mut ft) = self.fattn_table.lock() {
            if let Some(Some(table)) = ft.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        if let Ok(mut pk) = self.promoted_kernels.lock() {
            for (_, promoted) in pk.drain() {
                let _ = self.backend.unload_code_object(promoted.code_object);
            }
        }
        for va in self.vmm.drain_pool_backed_vas() {
            let _ = self.memory.free(&*self.backend, self.device_index, va);
        }
        if let Ok(mut ds) = self.dtoh_staging.lock() {
            if let Some(staging) = ds.take() {
                let _ = self
                    .backend
                    .unregister_userptr(self.device_index, staging.gpu_va);
                // SAFETY: `staging.host_ptr` was allocated with `staging.layout` and just unregistered.
                unsafe { std::alloc::dealloc(staging.host_ptr, staging.layout) };
            }
        }
        if let Ok(mut umap) = self.userptr_mappings.lock() {
            for (gpu_ptr, _) in umap.drain() {
                let _ = self.backend.unregister_userptr(self.device_index, gpu_ptr);
            }
        }
        let _ = self.memory.trim(&*self.backend, self.device_index);
        if let Ok(mut pool) = self.signal_pool.lock() {
            for sig in pool.drain(..) {
                let _ = self.backend.destroy_signal(sig);
            }
        }
        if let Ok(mut retired) = self.retired_signals.lock() {
            // A different context may still own a wait. Never drain unresolved dependencies.
            retired.reclaim(&*self.backend, None);
        }
        if let Ok(mut fq) = self.free_queues.lock() {
            for qid in fq.drain(..) {
                let _ = self.backend.destroy_queue(qid);
            }
        }
        let _ = self.backend.destroy_queue(self.default_queue);
    }
}
