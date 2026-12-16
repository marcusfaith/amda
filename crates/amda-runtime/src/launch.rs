//! Asynchronous eager kernel dispatch support: a pre-allocated GPU kernarg ring and the
//! internal vectorized device-to-device copy kernel.
//!
//! Eager `cuLaunchKernel` calls used to block on a per-launch completion signal and allocate,
//! upload, and free a kernarg buffer for every dispatch. The ring below hands out kernarg space
//! from a single VRAM allocation instead, so launches can be submitted with
//! `completion_signal = 0` (valid per HSA System Architecture spec: a null signal means no
//! completion notification) and left in flight; the queue is then tracked in the context's
//! `dirty_queues` set and synchronized lazily before any host-visible operation.
//!
//! Reuse safety: the ring is split into [`KERNARG_RING_SEGMENTS`] segments. When allocation
//! moves past a segment, a barrier-AND packet carrying a fresh completion signal is enqueued on
//! every queue that dispatched from that segment. Before a segment is handed out again on the
//! next lap, those fence signals are awaited, guaranteeing the GPU has consumed every kernarg
//! block that previously lived there. With 8 segments the fences are almost always complete
//! long before they are checked, so the steady state never stalls the host.

use crate::error::RuntimeError;
use crate::stream::{acquire_pooled_signal, release_pooled_signal};
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, DeviceBackend, FenceScope, QueueId,
    SignalId,
};
use std::sync::Mutex;

/// Total bytes of VRAM reserved per context for asynchronous kernarg blocks.
pub(crate) const KERNARG_RING_BYTES: usize = 4 << 20;
/// Number of independently fenced segments in the kernarg ring.
pub(crate) const KERNARG_RING_SEGMENTS: usize = 8;
/// Alignment of each kernarg block (HSA requires 16 bytes; 64 keeps blocks cache-line aligned).
pub(crate) const KERNARG_ALIGN: usize = 64;

/// Minimum size for routing device-to-device copies through the vectorized compute kernel.
pub(crate) const COMPUTE_DTOD_MIN_BYTES: usize = 1 << 20;
/// Threads per workgroup used by the internal copy kernel.
pub(crate) const DTOD_BLOCK_THREADS: u32 = 256;
/// Upper bound on workgroups launched by the copy kernel (grid-stride loop covers the rest).
pub(crate) const DTOD_MAX_BLOCKS: u64 = 4096;

/// Name of the internal grid-stride 128-bit copy kernel.
pub(crate) const DTOD_KERNEL_NAME: &str = "amda_dtod_v4_u32";
/// Name of the internal grid-stride 32-bit copy kernel (used for 4B-aligned graph copies).
pub(crate) const DTOD_U32_KERNEL_NAME: &str = "amda_dtod_u32";
/// Name of the internal grid-stride 32-bit fill kernel (used for graph MemsetD32 and 4B-aligned MemsetD8).
pub(crate) const MEMSET_D32_KERNEL_NAME: &str = "amda_memset_d32";

/// Internal PTX module implementing grid-stride device copy and memset kernels.
///
/// All three kernels stay within Tier 0's zero-LLVM AMDGPU ISA fast path so internal module load
/// completes in ~100 µs with no external compiler process.
pub(crate) const DTOD_KERNEL_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry amda_dtod_v4_u32(
    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 n_vec
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u64 %rd3, [n_vec];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

$L_COPY:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE;
    shl.b64 %rd7, %rd4, 4;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd8];
    st.global.v4.u32 [%rd9], {%r5, %r6, %r7, %r8};
    add.u64 %rd4, %rd4, %rd6;
    bra $L_COPY;

$L_DONE:
    ret;
}

.visible .entry amda_dtod_u32(
    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 n_words
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u64 %rd3, [n_words];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

$L_COPY_W:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE_W;
    shl.b64 %rd7, %rd4, 2;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.u32 %r5, [%rd8];
    st.global.u32 [%rd9], %r5;
    add.u64 %rd4, %rd4, %rd6;
    bra $L_COPY_W;

$L_DONE_W:
    ret;
}

.visible .entry amda_memset_d32(
    .param .u64 dst_ptr,
    .param .u32 fill_val,
    .param .u64 n_words
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<9>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u32 %r5, [fill_val];
    ld.param.u64 %rd3, [n_words];
    cvta.to.global.u64 %rd1, %rd1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

$L_FILL:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE_F;
    shl.b64 %rd7, %rd4, 2;
    add.u64 %rd8, %rd1, %rd7;
    st.global.u32 [%rd8], %r5;
    add.u64 %rd4, %rd4, %rd6;
    bra $L_FILL;

$L_DONE_F:
    ret;
}
"#;

/// Returns `true` unless `AMDA_SYNC_LAUNCH=1` forces the legacy blocking launch path.
pub(crate) fn async_launch_enabled() -> bool {
    std::env::var("AMDA_SYNC_LAUNCH").as_deref() != Ok("1")
}

/// Minimum byte count for the compute DtoD path (`AMDA_COMPUTE_DTOD_MIN` overrides).
pub(crate) fn compute_dtod_min_bytes() -> usize {
    std::env::var("AMDA_COMPUTE_DTOD_MIN")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(COMPUTE_DTOD_MIN_BYTES)
}

/// Rounds `len` up to a whole number of kernarg blocks (minimum one block).
pub(crate) const fn kernarg_block_len(len: usize) -> usize {
    let blocks = if len == 0 {
        1
    } else {
        len.div_ceil(KERNARG_ALIGN)
    };
    blocks * KERNARG_ALIGN
}

/// Ring allocator over a single VRAM buffer used for asynchronous kernarg blocks.
pub(crate) struct KernargRing {
    base: u64,
    capacity: usize,
    seg_size: usize,
    /// Segment currently being filled.
    cur_seg: usize,
    /// Bytes already handed out from `cur_seg`.
    seg_used: usize,
    /// Queues that dispatched from each segment since that segment was last fenced.
    seg_queues: Vec<Vec<QueueId>>,
    /// Outstanding fence signals guarding each segment's previous lap.
    seg_fences: Vec<Vec<SignalId>>,
}

impl KernargRing {
    /// Wraps an existing device allocation of `capacity` bytes starting at `base`.
    pub(crate) fn new(base: u64, capacity: usize) -> Self {
        let seg_size = (capacity / KERNARG_RING_SEGMENTS) / KERNARG_ALIGN * KERNARG_ALIGN;
        Self {
            base,
            capacity,
            seg_size,
            cur_seg: 0,
            seg_used: 0,
            seg_queues: vec![Vec::new(); KERNARG_RING_SEGMENTS],
            seg_fences: vec![Vec::new(); KERNARG_RING_SEGMENTS],
        }
    }

    /// Device address of the ring allocation.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// Total ring capacity in bytes.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Largest kernarg block the ring can serve (one segment).
    pub(crate) fn max_block(&self) -> usize {
        self.seg_size
    }

    /// Number of fence signals still held by the ring (test/diagnostic aid).
    #[cfg(test)]
    pub(crate) fn outstanding_fences(&self) -> usize {
        self.seg_fences.iter().map(Vec::len).sum()
    }

    /// Reserves a kernarg block of `len` bytes for a dispatch on `queue`, returning `(addr, wrapped)`
    /// where `wrapped` is `true` when advancing segments reclaimed a previously fenced segment.
    ///
    /// Returns `Ok(None)` when `len` exceeds one segment (callers fall back to the blocking path).
    /// The caller must keep the ring locked until the dispatch packet has been submitted so that
    /// a concurrent segment transition cannot fence `queue` before the packet is enqueued.
    pub(crate) fn reserve(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
        len: usize,
        queue: QueueId,
    ) -> Result<Option<(u64, bool)>, RuntimeError> {
        let need = kernarg_block_len(len);
        if self.seg_size == 0 || need > self.seg_size {
            return Ok(None);
        }
        let mut wrapped = false;
        if self.seg_used + need > self.seg_size {
            let next = (self.cur_seg + 1) % KERNARG_RING_SEGMENTS;
            self.fence_segment(backend, pool, self.cur_seg)?;
            wrapped = !self.seg_fences[next].is_empty();
            self.reclaim_segment(backend, pool, next)?;
            self.cur_seg = next;
            self.seg_used = 0;
        }
        let seg = self.cur_seg;
        if !self.seg_queues[seg].contains(&queue) {
            self.seg_queues[seg].push(queue);
        }
        let offset = seg * self.seg_size + self.seg_used;
        self.seg_used += need;
        debug_assert!(offset + need <= self.capacity);
        Ok(Some((self.base + offset as u64, wrapped)))
    }

    /// Enqueues a signalled barrier on every queue that used segment `seg`.
    fn fence_segment(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
        seg: usize,
    ) -> Result<(), RuntimeError> {
        // Remove a queue only after its marker has been accepted. A full queue,
        // failed allocation or transient submission error gives no proof that
        // the kernels which read this segment have finished.
        while let Some(&queue) = self.seg_queues[seg].last() {
            let sig = acquire_pooled_signal(backend, Some(pool), None, 1)?;
            let pkt = BarrierAndPacket {
                header: encode_aql_header(
                    AqlPacketType::BarrierAnd,
                    true,
                    FenceScope::None,
                    FenceScope::None,
                ),
                reserved0: 0,
                reserved1: 0,
                dep_signal: [0; 5],
                reserved2: 0,
                completion_signal: sig.0,
            };
            if let Err(e) = backend.submit_aql_packet(queue, &pkt.to_bytes()) {
                // A backend may report failure after publishing the packet.
                // This marker might still be written by the device, so leave
                // it allocated and keep the queue for a later successful fence.
                return Err(e.into());
            }
            self.seg_fences[seg].push(sig);
            self.seg_queues[seg].pop();
        }
        Ok(())
    }

    /// A successfully synchronized queue has consumed every kernarg it used.
    /// Call before recycling or destroying that queue.
    pub(crate) fn retire_queue(&mut self, queue: QueueId) {
        for queues in &mut self.seg_queues {
            queues.retain(|&id| id != queue);
        }
    }

    /// Waits until every dispatch that referenced segment `seg` on its previous lap has retired.
    fn reclaim_segment(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
        seg: usize,
    ) -> Result<(), RuntimeError> {
        while let Some(&sig) = self.seg_fences[seg].last() {
            // Keep the signal attached to this segment when waiting fails. A
            // later reservation must retry the same fence before reusing bytes.
            backend.signal_wait(sig, 0)?;
            self.seg_fences[seg].pop();
            release_pooled_signal(backend, Some(pool), sig);
        }
        Ok(())
    }

    /// Fences every queue still using the allocation, then waits for every
    /// fence. An error leaves unresolved work tracked by this ring.
    pub(crate) fn drain(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
    ) -> Result<(), RuntimeError> {
        for seg in 0..KERNARG_RING_SEGMENTS {
            self.fence_segment(backend, pool, seg)?;
            self.reclaim_segment(backend, pool, seg)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;

    #[test]
    fn kernarg_block_len_rounds_to_cache_lines() {
        assert_eq!(kernarg_block_len(0), 64);
        assert_eq!(kernarg_block_len(1), 64);
        assert_eq!(kernarg_block_len(64), 64);
        assert_eq!(kernarg_block_len(65), 128);
        assert_eq!(kernarg_block_len(116), 128);
    }

    #[test]
    fn kernarg_ring_wraps_fences_and_reclaims_segments() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx942);
        let pool = Mutex::new(Vec::new());
        let queue = backend.create_queue(0, 64).expect("queue");
        let capacity = KERNARG_RING_SEGMENTS * 1024;
        let base = backend.alloc_vram(0, capacity, 256).expect("ring alloc");
        let mut ring = KernargRing::new(base, capacity);
        assert_eq!(ring.capacity(), capacity);
        assert_eq!(ring.max_block(), 1024);

        // Oversized blocks are rejected so callers can fall back to the blocking path.
        assert!(ring
            .reserve(&backend, &pool, 2048, queue)
            .expect("reserve")
            .is_none());

        let mut seen = Vec::new();
        for _ in 0..(KERNARG_RING_SEGMENTS * 3) {
            for _ in 0..4 {
                let (addr, _wrapped) = ring
                    .reserve(&backend, &pool, 200, queue)
                    .expect("reserve")
                    .expect("fits");
                assert_eq!((addr - base) % KERNARG_ALIGN as u64, 0);
                assert!(addr + 256 <= base + capacity as u64);
                seen.push(addr);
            }
        }
        // Every segment boundary crossing fenced the previous segment; at most one lap of
        // fences is outstanding at any time.
        assert!(ring.outstanding_fences() <= KERNARG_RING_SEGMENTS);
        assert!(seen.contains(&base));
        ring.drain(&backend, &pool).unwrap();
        assert_eq!(ring.outstanding_fences(), 0);
        assert!(!pool.lock().expect("pool").is_empty());
    }
}

#[cfg(test)]
#[path = "launch_ring_tests.rs"]
mod ring_lifetime_tests;
