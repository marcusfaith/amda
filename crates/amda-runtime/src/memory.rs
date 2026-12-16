//! Caching power-of-two slab allocator and Virtual Memory Management (VMM) registry.

use crate::error::RuntimeError;
use amda_hal::DeviceBackend;
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

const MIN_BUCKET_SIZE: usize = 256;
const MAX_POOL_BUCKET_SIZE: usize = 16 * 1024 * 1024; // 16 MiB

/// Required byte alignment (`256` bytes) for aliased transient activation buffers in VRAM.
pub const ALIAS_ALIGNMENT: usize = 256;

/// Rounds `size` up to a non-zero multiple of [`ALIAS_ALIGNMENT`] (`256` bytes).
pub const fn align_up_alias(size: usize) -> usize {
    let non_zero = if size == 0 { ALIAS_ALIGNMENT } else { size };
    let rem = non_zero % ALIAS_ALIGNMENT;
    if rem == 0 {
        non_zero
    } else {
        non_zero.saturating_add(ALIAS_ALIGNMENT - rem)
    }
}

/// Graph-scoped transient activation buffer registered on an [`crate::ExecutionGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientAlloc {
    pub logical_ptr: u64,
    pub size: usize,
}

/// Inclusive topological step liveness interval `[birth_step, death_step]` for a transient buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LivenessInterval {
    pub logical_ptr: u64,
    pub size: usize,
    /// `Some((birth_step, death_step))` when referenced by at least one step, or `None` if unused.
    pub span: Option<(usize, usize)>,
}

/// Static graph activation lifetime aliasing summary exposed by [`crate::ExecutableGraph::alias_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AliasStats {
    pub transient_buffers: usize,
    pub aliased_buffers: usize,
    pub logical_bytes: usize,
    pub physical_bytes: usize,
    pub saved_bytes: usize,
}

/// Planned offset assignment for a single transient buffer inside a compacted physical VRAM block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AliasedBufferPlacement {
    pub logical_ptr: u64,
    pub size: usize,
    pub aligned_size: usize,
    /// Assigned 256-byte-aligned byte offset in the compacted pool (`None` if never referenced).
    pub physical_offset: Option<usize>,
}

/// Result of [`plan_activation_aliasing`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActivationAliasPlan {
    pub placements: Vec<AliasedBufferPlacement>,
    pub stats: AliasStats,
}

/// Deterministic greedy best-fit interval coloring / offset-packing static memory planner.
///
/// Maps non-overlapping `[birth_step, death_step]` transient activation buffers onto shared
/// `256`-byte-aligned physical VRAM offsets, minimizing peak physical arena footprint.
pub fn plan_activation_aliasing(
    intervals: &[LivenessInterval],
    enable_aliasing: bool,
) -> ActivationAliasPlan {
    if intervals.is_empty() {
        return ActivationAliasPlan::default();
    }

    let mut placements: Vec<AliasedBufferPlacement> = intervals
        .iter()
        .map(|iv| AliasedBufferPlacement {
            logical_ptr: iv.logical_ptr,
            size: iv.size,
            aligned_size: align_up_alias(iv.size),
            physical_offset: None,
        })
        .collect();

    let logical_bytes: usize = placements
        .iter()
        .fold(0usize, |acc, p| acc.saturating_add(p.aligned_size));

    if !enable_aliasing {
        let mut cursor = 0usize;
        for p in &mut placements {
            p.physical_offset = Some(cursor);
            cursor = cursor.saturating_add(p.aligned_size);
        }
        return ActivationAliasPlan {
            placements,
            stats: AliasStats {
                transient_buffers: intervals.len(),
                aliased_buffers: 0,
                logical_bytes,
                physical_bytes: cursor,
                saved_bytes: 0,
            },
        };
    }

    #[derive(Clone, Copy)]
    struct PlacedRegion {
        birth: usize,
        death: usize,
        offset: usize,
        end: usize,
    }

    let mut active_indices: Vec<(usize, usize, usize)> = Vec::with_capacity(intervals.len());
    let mut aliased_buffers = 0usize;

    for (idx, iv) in intervals.iter().enumerate() {
        match iv.span {
            Some((b, d)) => {
                let (birth, death) = if b <= d { (b, d) } else { (d, b) };
                active_indices.push((idx, birth, death));
            }
            None => {
                // Dead / fused-away transient buffer consumes zero physical bytes.
                aliased_buffers += 1;
            }
        }
    }

    // Place largest buffers first, breaking ties deterministically by (birth, death, index).
    active_indices.sort_by(|&(ia, ba, da), &(ib, bb, db)| {
        placements[ib]
            .aligned_size
            .cmp(&placements[ia].aligned_size)
            .then_with(|| ba.cmp(&bb))
            .then_with(|| da.cmp(&db))
            .then_with(|| ia.cmp(&ib))
    });

    let mut placed: Vec<PlacedRegion> = Vec::with_capacity(active_indices.len());
    let mut high_water = 0usize;
    let mut forbidden: Vec<(usize, usize)> = Vec::new();

    for (orig_idx, birth, death) in active_indices {
        let aligned_size = placements[orig_idx].aligned_size;
        forbidden.clear();
        for p in &placed {
            if p.birth <= death && birth <= p.death {
                forbidden.push((p.offset, p.end));
            }
        }
        forbidden.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Coalesce overlapping or contiguous forbidden physical intervals.
        let mut merged_len = 0usize;
        for i in 0..forbidden.len() {
            let seg = forbidden[i];
            if merged_len == 0 {
                forbidden[0] = seg;
                merged_len = 1;
            } else {
                let prev = &mut forbidden[merged_len - 1];
                if seg.0 <= prev.1 {
                    prev.1 = prev.1.max(seg.1);
                } else {
                    forbidden[merged_len] = seg;
                    merged_len += 1;
                }
            }
        }
        forbidden.truncate(merged_len);

        // Find smallest fitting free gap within `[0, high_water)`.
        let mut prev_end = 0usize;
        let mut best_gap: Option<(usize, usize)> = None; // (gap_len, gap_start)
        for &(f_start, f_end) in &forbidden {
            if f_start > prev_end {
                let gap_len = f_start - prev_end;
                if gap_len >= aligned_size {
                    let cand = (gap_len, prev_end);
                    if best_gap.is_none_or(|b| cand < b) {
                        best_gap = Some(cand);
                    }
                }
            }
            prev_end = prev_end.max(f_end);
        }
        if high_water > prev_end {
            let gap_len = high_water - prev_end;
            if gap_len >= aligned_size {
                let cand = (gap_len, prev_end);
                if best_gap.is_none_or(|b| cand < b) {
                    best_gap = Some(cand);
                }
            }
        }

        let offset = best_gap.map_or(prev_end, |(_, start)| start);
        let end = offset.saturating_add(aligned_size);
        if placed.iter().any(|p| offset < p.end && p.offset < end) {
            aliased_buffers += 1;
        }
        high_water = high_water.max(end);
        placed.push(PlacedRegion {
            birth,
            death,
            offset,
            end,
        });
        placements[orig_idx].physical_offset = Some(offset);
    }

    let physical_bytes = high_water;
    let saved_bytes = logical_bytes.saturating_sub(physical_bytes);
    ActivationAliasPlan {
        placements,
        stats: AliasStats {
            transient_buffers: intervals.len(),
            aliased_buffers,
            logical_bytes,
            physical_bytes,
            saved_bytes,
        },
    }
}

/// Allocation statistics exposed by [`MemoryPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub active_allocations: usize,
    pub active_bytes: usize,
    pub pooled_bytes: usize,
}

#[derive(Default)]
struct PoolState {
    live: HashMap<u64, usize>,
    free_buckets: HashMap<usize, Vec<u64>>,
    stats: MemoryStats,
}

/// Caching power-of-two slab sub-allocator layered over `DeviceBackend::alloc_vram`.
pub struct MemoryPool {
    state: Mutex<PoolState>,
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryPool {
    /// Creates an empty device memory pool.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(PoolState::default()),
        }
    }

    fn pool_bucket(size: usize) -> usize {
        if size == 0 {
            MIN_BUCKET_SIZE
        } else if size <= MAX_POOL_BUCKET_SIZE {
            size.max(MIN_BUCKET_SIZE).next_power_of_two()
        } else {
            size
        }
    }

    /// Fast-path allocation from an already-cached slab bucket without calling `backend.alloc_vram`.
    pub fn try_alloc_cached(&self, size: usize, align: usize) -> Option<u64> {
        let bucket = Self::pool_bucket(size);
        if bucket > MAX_POOL_BUCKET_SIZE {
            return None;
        }
        let align_u64 = u64::try_from(align.max(1)).ok()?;
        let mut st = self.state.lock().expect("memory pool lock");
        let list = st.free_buckets.get_mut(&bucket)?;
        let pos = list.iter().rposition(|&p| p % align_u64 == 0)?;
        let ptr = list.swap_remove(pos);
        st.stats.pool_hits += 1;
        st.stats.pooled_bytes = st.stats.pooled_bytes.saturating_sub(bucket);
        st.stats.active_allocations += 1;
        st.stats.active_bytes += bucket;
        st.live.insert(ptr, bucket);
        Some(ptr)
    }

    /// Allocates at least `size` bytes, reusing a pooled slab when available.
    pub fn alloc(
        &self,
        backend: &dyn DeviceBackend,
        device: usize,
        size: usize,
        align: usize,
    ) -> Result<u64, RuntimeError> {
        if let Some(ptr) = self.try_alloc_cached(size, align) {
            return Ok(ptr);
        }

        let bucket = Self::pool_bucket(size);
        let ptr = backend.alloc_vram(device, bucket, align.max(MIN_BUCKET_SIZE))?;
        let mut st = self.state.lock().expect("memory pool lock");
        st.stats.pool_misses += 1;
        st.stats.active_allocations += 1;
        st.stats.active_bytes += bucket;
        st.live.insert(ptr, bucket);
        Ok(ptr)
    }

    /// Returns a buffer to the slab pool (or frees directly if larger than 16 MiB).
    pub fn free(
        &self,
        backend: &dyn DeviceBackend,
        device: usize,
        ptr: u64,
    ) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        let bucket = {
            let mut st = self.state.lock().expect("memory pool lock");
            let bucket = st
                .live
                .remove(&ptr)
                .ok_or(RuntimeError::InvalidHandle("device pointer"))?;
            st.stats.active_allocations = st.stats.active_allocations.saturating_sub(1);
            st.stats.active_bytes = st.stats.active_bytes.saturating_sub(bucket);
            if bucket <= MAX_POOL_BUCKET_SIZE {
                st.stats.pooled_bytes += bucket;
                st.free_buckets.entry(bucket).or_default().push(ptr);
                return Ok(());
            }
            bucket
        };

        let _ = bucket;
        backend.free_vram(device, ptr)?;
        Ok(())
    }

    /// Releases all cached free slabs back to the HAL backend.
    pub fn trim(&self, backend: &dyn DeviceBackend, device: usize) -> Result<(), RuntimeError> {
        let to_free: Vec<u64> = {
            let mut st = self.state.lock().expect("memory pool lock");
            st.stats.pooled_bytes = 0;
            st.free_buckets.drain().flat_map(|(_, v)| v).collect()
        };
        for ptr in to_free {
            backend.free_vram(device, ptr)?;
        }
        Ok(())
    }

    /// Returns a snapshot of allocator statistics.
    pub fn stats(&self) -> MemoryStats {
        self.state.lock().expect("memory pool lock").stats
    }

    /// Returns `(alloc_base, alloc_size)` if `ptr` is the base of or falls within a live allocation.
    pub fn allocation_bounds(&self, ptr: u64) -> Option<(u64, usize)> {
        if ptr == 0 {
            return None;
        }
        let st = self.state.lock().expect("memory pool lock");
        if let Some(&size) = st.live.get(&ptr) {
            return Some((ptr, size));
        }
        for (&base, &size) in &st.live {
            if ptr >= base && ptr < base.saturating_add(size as u64) {
                return Some((base, size));
            }
        }
        None
    }

    /// Checks whether `ptr` falls inside any live allocation, returning `(base, size)`.
    pub fn contains_ptr(&self, ptr: u64) -> Option<(u64, usize)> {
        self.allocation_bounds(ptr)
    }
}

/// Standard 64 KiB allocation and mapping granularity for AMDA VMM (`65536` bytes).
pub const VMM_GRANULARITY: usize = 65_536;

/// Access protection flags for mapped VMM virtual address ranges (`cuMemSetAccess`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmmAccessProt {
    None,
    Read,
    ReadWrite,
}

/// Physical allocation handle tracked by [`VmmRegistry`] (`cuMemCreate`).
#[derive(Debug)]
pub struct VmmPhysicalHandle {
    pub handle: u64,
    pub size: usize,
    pub device: usize,
    pub active_mappings: usize,
    pub released: bool,
    pub shadow_data: Mutex<Vec<u8>>,
}

/// Active virtual-to-physical mapping inside a [`VmmReservation`] (`cuMemMap`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmMapping {
    pub va_start: u64,
    pub size: usize,
    pub handle: u64,
    pub offset: usize,
    pub access: VmmAccessProt,
}

/// Reserved virtual address range entry for CUDA-style VMM (`cuMemAddressReserve` / `cuMemMap`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmReservation {
    pub va_base: u64,
    pub size: usize,
    pub mapped_backing: Option<u64>,
    /// True when backed by a live `MemoryPool` allocation managed by `Context`.
    pub pool_backed: bool,
}

struct VmmState {
    next_va: u64,
    next_handle: u64,
    reservations: BTreeMap<u64, VmmReservation>,
    physical_handles: HashMap<u64, VmmPhysicalHandle>,
    mappings: BTreeMap<u64, VmmMapping>,
}

/// Virtual Memory Management address reservation, physical handle, and mapping registry.
pub struct VmmRegistry {
    state: Mutex<VmmState>,
}

impl Default for VmmRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl VmmRegistry {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(VmmState {
                next_va: 0x0000_4000_0000_0000,
                next_handle: 0x7000_0001,
                reservations: BTreeMap::new(),
                physical_handles: HashMap::new(),
                mappings: BTreeMap::new(),
            }),
        }
    }

    /// Reserves a synthetic virtual address range aligned to `align` (without backing VRAM).
    pub fn reserve_va(&self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        if size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation size must be non-zero".to_owned(),
            ));
        }
        if align != 0 && !align.is_power_of_two() {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation alignment must be a power of two".to_owned(),
            ));
        }
        let align_u64 = align.max(VMM_GRANULARITY).next_power_of_two() as u64;
        let mut st = self.state.lock().expect("vmm registry lock");
        let va = (st.next_va + align_u64 - 1) & !(align_u64 - 1);
        st.next_va = va
            .checked_add(size as u64)
            .and_then(|v| v.checked_add(VMM_GRANULARITY as u64))
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM address overflow".to_owned()))?;
        st.reservations.insert(
            va,
            VmmReservation {
                va_base: va,
                size,
                mapped_backing: None,
                pool_backed: false,
            },
        );
        Ok(va)
    }

    /// Registers a device-backed virtual address range allocated via [`MemoryPool`].
    pub fn register_backed_reservation(&self, va_base: u64, size: usize) -> Result<(), RuntimeError> {
        if va_base == 0 || size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation size must be a non-zero multiple of 64 KiB".to_owned(),
            ));
        }
        let end = va_base
            .checked_add(size as u64)
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM address overflow".to_owned()))?;
        let mut st = self.state.lock().expect("vmm registry lock");
        if let Some((_, prev)) = st.reservations.range(..=va_base).next_back() {
            if prev.va_base.saturating_add(prev.size as u64) > va_base {
                return Err(RuntimeError::InvalidArgument(
                    "overlapping VMM address reservation".to_owned(),
                ));
            }
        }
        if let Some((&next_base, _)) = st.reservations.range(va_base..).next() {
            if next_base < end {
                return Err(RuntimeError::InvalidArgument(
                    "overlapping VMM address reservation".to_owned(),
                ));
            }
        }
        st.reservations.insert(
            va_base,
            VmmReservation {
                va_base,
                size,
                mapped_backing: None,
                pool_backed: true,
            },
        );
        Ok(())
    }

    /// Creates a physical allocation handle of `size` bytes on `device`.
    pub fn create_physical(&self, size: usize, device: usize) -> Result<u64, RuntimeError> {
        if size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM physical allocation size must be a non-zero multiple of 64 KiB".to_owned(),
            ));
        }
        let mut st = self.state.lock().expect("vmm registry lock");
        let handle = st.next_handle;
        st.next_handle = st.next_handle.wrapping_add(1).max(1);
        st.physical_handles.insert(
            handle,
            VmmPhysicalHandle {
                handle,
                size,
                device,
                active_mappings: 0,
                released: false,
                shadow_data: Mutex::new(Vec::new()),
            },
        );
        Ok(handle)
    }

    /// Releases a physical allocation handle created with [`Self::create_physical`].
    pub fn release_physical(&self, handle: u64) -> Result<(), RuntimeError> {
        let mut st = self.state.lock().expect("vmm registry lock");
        let Some(phys) = st.physical_handles.get_mut(&handle) else {
            return Err(RuntimeError::InvalidArgument(
                "unknown VMM physical allocation handle".to_owned(),
            ));
        };
        if phys.released {
            return Err(RuntimeError::InvalidArgument(
                "VMM physical allocation handle already released".to_owned(),
            ));
        }
        if phys.active_mappings == 0 {
            st.physical_handles.remove(&handle);
        } else {
            phys.released = true;
        }
        Ok(())
    }

    /// Maps `[offset, offset + size)` of `handle` onto `[va, va + size)`.
    pub fn map(
        &self,
        va: u64,
        size: usize,
        offset: usize,
        handle: u64,
    ) -> Result<(), RuntimeError> {
        let gran_u64 = VMM_GRANULARITY as u64;
        if size == 0
            || !va.is_multiple_of(gran_u64)
            || !size.is_multiple_of(VMM_GRANULARITY)
            || !offset.is_multiple_of(VMM_GRANULARITY)
        {
            return Err(RuntimeError::InvalidArgument(
                "VMM map address, size, and offset must be aligned to 64 KiB".to_owned(),
            ));
        }
        let map_end = va
            .checked_add(size as u64)
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM map address overflow".to_owned()))?;
        let phys_end = offset
            .checked_add(size)
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM map offset overflow".to_owned()))?;

        let mut st = self.state.lock().expect("vmm registry lock");
        let res_base = {
            let Some((&base, res)) = st.reservations.range(..=va).next_back() else {
                return Err(RuntimeError::InvalidArgument(
                    "VMM virtual address not within a reserved range".to_owned(),
                ));
            };
            let res_end = base.saturating_add(res.size as u64);
            if map_end > res_end {
                return Err(RuntimeError::InvalidArgument(
                    "VMM mapping exceeds reserved virtual range".to_owned(),
                ));
            }
            base
        };

        if let Some((_, prev_map)) = st.mappings.range(..=va).next_back() {
            if prev_map.va_start.saturating_add(prev_map.size as u64) > va {
                return Err(RuntimeError::InvalidArgument(
                    "VMM mapping overlaps existing mapped range".to_owned(),
                ));
            }
        }
        if let Some((&next_start, _)) = st.mappings.range(va..).next() {
            if next_start < map_end {
                return Err(RuntimeError::InvalidArgument(
                    "VMM mapping overlaps existing mapped range".to_owned(),
                ));
            }
        }

        // Each reserved VA currently owns independent backend storage. Until
        // DeviceBackend can map one physical allocation at multiple addresses,
        // accepting overlapping physical ranges would return incoherent data.
        // Adjacent, disjoint ranges of the same handle remain valid.
        if st.mappings.values().any(|existing| {
            existing.handle == handle
                && existing.offset < phys_end
                && offset < existing.offset.saturating_add(existing.size)
        }) {
            return Err(RuntimeError::InvalidArgument(
                "overlapping VMM physical mappings are unsupported".to_owned(),
            ));
        }

        {
            let Some(phys) = st.physical_handles.get_mut(&handle) else {
                return Err(RuntimeError::InvalidArgument(
                    "unknown VMM physical allocation handle".to_owned(),
                ));
            };
            if phys.released {
                return Err(RuntimeError::InvalidArgument(
                    "cannot map released VMM physical allocation handle".to_owned(),
                ));
            }
            if phys_end > phys.size {
                return Err(RuntimeError::InvalidArgument(
                    "VMM mapping exceeds physical allocation size".to_owned(),
                ));
            }
            phys.active_mappings += 1;
        }

        if let Some(res) = st.reservations.get_mut(&res_base) {
            if va == res_base {
                res.mapped_backing = Some(handle);
            }
        }

        st.mappings.insert(
            va,
            VmmMapping {
                va_start: va,
                size,
                handle,
                offset,
                access: VmmAccessProt::None,
            },
        );
        Ok(())
    }

    /// Updates access permissions across mapped subrange `[va, va + size)`.
    pub fn set_access(
        &self,
        va: u64,
        size: usize,
        access: VmmAccessProt,
    ) -> Result<(), RuntimeError> {
        let gran_u64 = VMM_GRANULARITY as u64;
        if size == 0 || !va.is_multiple_of(gran_u64) || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM set_access address and size must be aligned to 64 KiB".to_owned(),
            ));
        }
        let target_end = va
            .checked_add(size as u64)
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM address overflow".to_owned()))?;

        let mut st = self.state.lock().expect("vmm registry lock");
        Self::split_mapping_boundary(&mut st, va);
        Self::split_mapping_boundary(&mut st, target_end);

        let keys: Vec<u64> = st.mappings.range(va..target_end).map(|(&k, _)| k).collect();
        if keys.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "VMM set_access range is not mapped".to_owned(),
            ));
        }
        let mut cursor = va;
        for &k in &keys {
            let m = &st.mappings[&k];
            if m.va_start != cursor {
                return Err(RuntimeError::InvalidArgument(
                    "VMM set_access range contains unmapped gap".to_owned(),
                ));
            }
            cursor = m.va_start + m.size as u64;
        }
        if cursor != target_end {
            return Err(RuntimeError::InvalidArgument(
                "VMM set_access range is only partially mapped".to_owned(),
            ));
        }

        for k in keys {
            if let Some(m) = st.mappings.get_mut(&k) {
                m.access = access;
            }
        }
        Ok(())
    }

    /// Unmaps `[va, va + size)` from the virtual address space.
    pub fn unmap(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        self.unmap_with_snapshots(va, size, |_, _| Ok(None))
    }

    /// Runs `snapshot` for every live segment before changing mappings or physical shadows. The
    /// state lock is held during reads so concurrent map, access, and release calls cannot
    /// invalidate the segments before commit. The callback must not reenter this registry.
    pub(crate) fn unmap_with_snapshots<F>(
        &self,
        va: u64,
        size: usize,
        mut snapshot: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(u64, usize) -> Result<Option<Vec<u8>>, RuntimeError>,
    {
        let gran_u64 = VMM_GRANULARITY as u64;
        if size == 0 || !va.is_multiple_of(gran_u64) || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM unmap address and size must be aligned to 64 KiB".to_owned(),
            ));
        }
        let target_end = va
            .checked_add(size as u64)
            .ok_or_else(|| RuntimeError::InvalidArgument("VMM address overflow".to_owned()))?;

        let mut st = self.state.lock().expect("vmm registry lock");
        let mut segments = Vec::new();
        let mut cursor = va;
        while cursor < target_end {
            let Some((_, m)) = st.mappings.range(..=cursor).next_back() else {
                return Err(RuntimeError::InvalidArgument(
                    "VMM unmap range is not mapped".to_owned(),
                ));
            };
            let map_end = m.va_start.saturating_add(m.size as u64);
            if cursor >= map_end {
                return Err(RuntimeError::InvalidArgument(
                    "VMM unmap range contains unmapped gap".to_owned(),
                ));
            }
            let seg_end = map_end.min(target_end);
            let seg_size = (seg_end - cursor) as usize;
            let seg_offset = m.offset + (cursor - m.va_start) as usize;
            segments.push((cursor, seg_size, m.handle, seg_offset));
            cursor = seg_end;
        }

        // A failed read leaves even the original mapping boundaries and reference counts intact.
        let mut shadows = Vec::new();
        for &(seg_va, seg_size, handle, seg_offset) in &segments {
            if st.physical_handles.get(&handle).is_some_and(|phys| !phys.released) {
                if let Some(bytes) = snapshot(seg_va, seg_size)? {
                    if bytes.len() != seg_size {
                        return Err(RuntimeError::InvalidArgument(
                            "VMM snapshot size does not match mapped segment".to_owned(),
                        ));
                    }
                    shadows.push((handle, seg_offset, bytes));
                }
            }
        }

        Self::split_mapping_boundary(&mut st, va);
        Self::split_mapping_boundary(&mut st, target_end);
        let keys: Vec<u64> = st.mappings.range(va..target_end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(removed) = st.mappings.remove(&k) {
                let mut should_remove_phys = false;
                if let Some(phys) = st.physical_handles.get_mut(&removed.handle) {
                    phys.active_mappings = phys.active_mappings.saturating_sub(1);
                    if phys.released && phys.active_mappings == 0 {
                        should_remove_phys = true;
                    }
                }
                if should_remove_phys {
                    st.physical_handles.remove(&removed.handle);
                }
            }
        }

        if let Some((_, res)) = st.reservations.range_mut(..=va).next_back() {
            if va == res.va_base {
                res.mapped_backing = None;
            }
        }
        for (handle, offset, bytes) in shadows {
            if let Some(phys) = st.physical_handles.get(&handle) {
                let mut shadow = phys.shadow_data.lock().expect("vmm shadow lock");
                if shadow.len() < phys.size {
                    shadow.resize(phys.size, 0u8);
                }
                if let Some(end) = offset.checked_add(bytes.len()) {
                    if let Some(dst) = shadow.get_mut(offset..end) {
                        dst.copy_from_slice(&bytes);
                    }
                }
            }
        }
        Ok(())
    }

    /// Reads previously snapshotted bytes for `[offset, offset + size)` of `handle`, if any.
    pub(crate) fn read_shadow_slice(
        &self,
        handle: u64,
        offset: usize,
        size: usize,
    ) -> Option<Vec<u8>> {
        let st = self.state.lock().expect("vmm registry lock");
        let phys = st.physical_handles.get(&handle)?;
        let shadow = phys.shadow_data.lock().expect("vmm shadow lock");
        if shadow.is_empty() {
            return None;
        }
        let end = offset.checked_add(size)?;
        shadow.get(offset..end).map(|s| s.to_vec())
    }

    fn split_mapping_boundary(st: &mut VmmState, boundary: u64) {
        let Some((&start, existing)) = st.mappings.range(..boundary).next_back() else {
            return;
        };
        let end = start.saturating_add(existing.size as u64);
        if boundary <= start || boundary >= end {
            return;
        }
        let left_size = (boundary - start) as usize;
        let right_size = (end - boundary) as usize;
        let handle = existing.handle;
        let right_offset = existing.offset + left_size;
        let access = existing.access;

        if let Some(left) = st.mappings.get_mut(&start) {
            left.size = left_size;
        }
        if let Some(phys) = st.physical_handles.get_mut(&handle) {
            phys.active_mappings += 1;
        }
        st.mappings.insert(
            boundary,
            VmmMapping {
                va_start: boundary,
                size: right_size,
                handle,
                offset: right_offset,
                access,
            },
        );
    }

    /// Associates a physical allocation handle/pointer with a reserved VA range (legacy helper).
    pub fn map_va(&self, va: u64, backing_ptr: u64) -> Result<(), RuntimeError> {
        let mut st = self.state.lock().expect("vmm registry lock");
        let entry = st
            .reservations
            .get_mut(&va)
            .ok_or(RuntimeError::InvalidHandle("VMM virtual address"))?;
        entry.mapped_backing = Some(backing_ptr);
        Ok(())
    }

    /// Clears any backing mapping from `va` (legacy helper).
    pub fn unmap_va(&self, va: u64) -> Result<(), RuntimeError> {
        let mut st = self.state.lock().expect("vmm registry lock");
        let entry = st
            .reservations
            .get_mut(&va)
            .ok_or(RuntimeError::InvalidHandle("VMM virtual address"))?;
        entry.mapped_backing = None;
        Ok(())
    }

    /// Releases a virtual address reservation, returning the removed [`VmmReservation`].
    pub fn free_reservation(
        &self,
        va: u64,
        expected_size: Option<usize>,
    ) -> Result<VmmReservation, RuntimeError> {
        let mut st = self.state.lock().expect("vmm registry lock");
        let Some(res) = st.reservations.get(&va) else {
            return Err(RuntimeError::InvalidArgument(
                "unknown VMM virtual address reservation".to_owned(),
            ));
        };
        if let Some(sz) = expected_size {
            if sz == 0 || res.size != sz {
                return Err(RuntimeError::InvalidArgument(
                    "VMM address free size does not match reservation".to_owned(),
                ));
            }
        }
        let res_end = va.saturating_add(res.size as u64);
        if st.mappings.range(va..res_end).next().is_some() {
            return Err(RuntimeError::InvalidArgument(
                "cannot free VMM reservation with active mappings".to_owned(),
            ));
        }
        Ok(st.reservations.remove(&va).expect("verified present"))
    }

    /// Releases a virtual address reservation by base address.
    pub fn free_va(&self, va: u64) -> Result<(), RuntimeError> {
        let mut st = self.state.lock().expect("vmm registry lock");
        if st.reservations.remove(&va).is_none() {
            return Err(RuntimeError::InvalidHandle("VMM virtual address"));
        }
        Ok(())
    }

    /// Returns a cloned reservation record by base address.
    pub fn get(&self, va: u64) -> Option<VmmReservation> {
        self.state
            .lock()
            .expect("vmm registry lock")
            .reservations
            .get(&va)
            .cloned()
    }

    /// Checks whether `addr` falls within any reserved VA range in this registry.
    pub fn contains_va(&self, addr: u64) -> bool {
        if addr == 0 {
            return false;
        }
        let st = self.state.lock().expect("vmm registry lock");
        if let Some((&base, res)) = st.reservations.range(..=addr).next_back() {
            return addr < base.saturating_add(res.size as u64);
        }
        false
    }

    /// Checks whether `handle` is a live (unreleased) physical allocation in this registry.
    pub fn contains_physical_handle(&self, handle: u64) -> bool {
        self.state
            .lock()
            .expect("vmm registry lock")
            .physical_handles
            .get(&handle)
            .is_some_and(|p| !p.released)
    }

    /// Returns a cloned mapping covering `va`, if mapped.
    pub fn mapping_at(&self, va: u64) -> Option<VmmMapping> {
        let st = self.state.lock().expect("vmm registry lock");
        let (&start, m) = st.mappings.range(..=va).next_back()?;
        (va < start.saturating_add(m.size as u64)).then(|| m.clone())
    }

    /// Drains all pool-backed reservation base addresses for context teardown.
    pub(crate) fn drain_pool_backed_vas(&self) -> Vec<u64> {
        let mut st = self.state.lock().expect("vmm registry lock");
        st.mappings.clear();
        st.physical_handles.clear();
        std::mem::take(&mut st.reservations)
            .into_values()
            .filter_map(|r| r.pool_backed.then_some(r.va_base))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::MemoryPool;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;

    #[test]
    fn pool_reuses_page_aligned_slabs() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx942);
        let pool = MemoryPool::new();
        let size = 256 * 1024;
        let p1 = pool.alloc(&backend, 0, size, 4096).unwrap();
        assert_eq!(p1 % 4096, 0);
        pool.free(&backend, 0, p1).unwrap();
        let p2 = pool.alloc(&backend, 0, size, 4096).unwrap();
        assert_eq!(p2, p1);
        assert_eq!(pool.stats().pool_hits, 1);
        pool.free(&backend, 0, p2).unwrap();
    }
}
