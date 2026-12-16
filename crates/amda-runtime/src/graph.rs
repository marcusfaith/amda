//! Execution Graphs: pre-baked AQL packet replay and cross-kernel fusion hooks.

use crate::error::RuntimeError;
use crate::launch::checked_group_segment_size;
use crate::memory::{
    align_up_alias, plan_activation_aliasing, ActivationAliasPlan, AliasStats, LivenessInterval,
    MemoryPool, TransientAlloc, ALIAS_ALIGNMENT,
};
use crate::module::{
    pack_kernargs, FattnNativeTable, KernelFunction, MmqNativeTable, MmvqNativeTable,
};
use crate::stream::Stream;
use amda_compiler::{
    analyze_kernel_fusion, decode_ggml_fattn_combine_ptrs, decode_ggml_fattn_tile_launch,
    decode_ggml_mmq_fixup_ptrs, decode_ggml_mmq_launch, decode_ggml_mmq_launch_for_target,
    decode_ggml_mmvq_launch, detect_readonly_global_ptr_params, emit_portable_gemm_lt_ptx,
    find_fusible_buffer_params, fuse_elementwise_kernels, match_gemm_epilogue_consumer,
    pack_fused_kernargs, pack_ggml_fattn_combine_q8_1_kernargs, pack_ggml_mmq_kernargs,
    pack_ggml_mmvq_glu_q8_1_kernargs, pack_ggml_mmvq_qkv3_kernargs,
    pack_ggml_rms_norm_q8_1_kernargs, pack_ggml_rope_qk_set_rows_v_kernargs,
    patch_ggml_fattn_dst_ptr, CompileTier, Compiler, DecodedGgmlMmqLaunch,
    DecodedGgmlMmvqLaunch, FusionCandidate, GgmlMmQuantType, IrKernel, IrModule, IrType,
    MmqTileVariant, MmvqWaveWidth, ParsedGgmlFattnTileSymbol, ParsedGgmlMmqSymbol,
    ParsedGgmlMmvqSymbol,
};
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{
    decode_aql_header, encode_aql_header, AqlPacketType, BarrierAndPacket, CodeObjectId,
    DeviceBackend, FenceScope, KernelDispatchPacket, KernelHandle, QueueId, SignalId,
};
use core::cmp::Reverse;
use core::ptr::NonNull;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{fence, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) type PromotedKernelMap =
    HashMap<KernelHandle, (KernelHandle, Option<(KernelHandle, u32)>, KernelMetadata)>;

const GRAPH_KERNARG_RING_SLOTS: usize = 4;
const GRAPH_KERNARG_PAGE_ALIGN: usize = 4096;
const GRAPH_KERNARG_SLOT_ALIGN: usize = 64;

/// Shared RAII guard freeing stream-captured `cudaMallocAsync` buffers once both the
/// [`ExecutionGraph`] and any instantiated [`ExecutableGraph`]s have been dropped.
pub struct CapturedAllocsGuard {
    backend: Arc<dyn DeviceBackend>,
    memory: Arc<MemoryPool>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    signal_pool: Arc<Mutex<Vec<SignalId>>>,
    device: usize,
    ptrs: Mutex<Vec<u64>>,
}

impl fmt::Debug for CapturedAllocsGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.ptrs.lock().map(|v| v.len()).unwrap_or(0);
        f.debug_struct("CapturedAllocsGuard")
            .field("device", &self.device)
            .field("count", &count)
            .finish()
    }
}

impl CapturedAllocsGuard {
    pub(crate) fn new(
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Arc<Mutex<Vec<SignalId>>>,
        device: usize,
        ptrs: Vec<u64>,
    ) -> Self {
        Self {
            backend,
            memory,
            dirty_queues,
            signal_pool,
            device,
            ptrs: Mutex::new(ptrs),
        }
    }

    pub fn len(&self) -> usize {
        self.ptrs.lock().expect("captured allocs lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for CapturedAllocsGuard {
    fn drop(&mut self) {
        let ptrs = std::mem::take(self.ptrs.get_mut().expect("captured allocs lock"));
        if ptrs.is_empty() {
            return;
        }
        let pending: Vec<QueueId> = self
            .dirty_queues
            .lock()
            .map(|mut dq| dq.drain().collect())
            .unwrap_or_default();
        for qid in pending {
            let _ = Stream {
                queue_id: qid,
                flags: 0,
            }
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool));
        }
        for ptr in ptrs {
            let _ = self.memory.free(&*self.backend, self.device, ptr);
        }
    }
}

/// Node inside a staged [`ExecutionGraph`].
#[derive(Debug, Clone)]
// Most graph nodes are `KernelLaunch`; keep its fields inline rather than boxing.
#[allow(clippy::large_enum_variant)]
pub enum GraphNode {
    KernelLaunch {
        kernel_handle: KernelHandle,
        warp_packed: Option<(KernelHandle, u32)>,
        mmvq_symbol: Option<ParsedGgmlMmvqSymbol>,
        mmq_symbol: Option<ParsedGgmlMmqSymbol>,
        is_mmq_fixup: bool,
        fattn_tile_symbol: Option<ParsedGgmlFattnTileSymbol>,
        is_fattn_combine: bool,
        metadata: KernelMetadata,
        ir_kernel: Option<Arc<IrKernel>>,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Option<Vec<Vec<u8>>>,
    },
    MemcpyDtoD {
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        dst: u64,
        value: u32,
        count: usize,
    },
    MemcpyHtoD {
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
    Barrier,
}

/// Type alias for [`GraphNode`].
pub type GraphNodeKind = GraphNode;

const SYNTHETIC_TRANSIENT_BASE: u64 = 0x0000_7A00_0000_0000;

/// Directed acyclic GPU computation graph capturing kernel launches and copies.
#[derive(Debug, Default, Clone)]
pub struct ExecutionGraph {
    nodes: Vec<GraphNode>,
    edges: Vec<(usize, usize)>,
    not_linear_chain: bool,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
    transient_allocs: Vec<TransientAlloc>,
    next_synthetic_transient_va: u64,
    force_gpu_memops: bool,
}

#[derive(Clone, Copy)]
struct GraphFusionFlags {
    dup_quant_elision: bool,
    mmq_glu_fusion: bool,
    mmvq_qkv_fusion: bool,
    quantize_mmvq_fusion: bool,
    rope_qk_set_rows_fusion: bool,
    tp_collective_fusion: bool,
}

impl GraphFusionFlags {
    fn from_env() -> Self {
        Self {
            dup_quant_elision: std::env::var("AMDA_DISABLE_DUP_QUANT_ELISION").as_deref()
                != Ok("1"),
            mmq_glu_fusion: std::env::var("AMDA_DISABLE_MMQ_GLU_FUSION").as_deref() != Ok("1"),
            mmvq_qkv_fusion: std::env::var("AMDA_DISABLE_MMVQ_QKV_FUSION").as_deref() != Ok("1"),
            quantize_mmvq_fusion: std::env::var("AMDA_DISABLE_QUANTIZE_MMVQ_FUSION").as_deref()
                != Ok("1"),
            rope_qk_set_rows_fusion: std::env::var("AMDA_DISABLE_ROPE_QK_SET_ROWS_FUSION")
                .as_deref()
                != Ok("1"),
            tp_collective_fusion: std::env::var("AMDA_DISABLE_TP_FUSION").as_deref() != Ok("1"),
        }
    }
}

type StagedFattnCombineMatch = Option<(
    Vec<StagedStep>,
    usize,
    usize,
    Option<(usize, usize, DecodedQuantizeQ8_1)>,
)>;

impl ExecutionGraph {
    /// Creates an empty [`ExecutionGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Forces aligned `MemcpyDtoD`, `MemsetD8`, and `MemsetD32` nodes to bake into in-graph GPU AQL
    /// packets even on non-KFD backends (used by tests to exercise the KFD GPU memop path).
    pub fn set_force_gpu_memops(&mut self, force: bool) {
        self.force_gpu_memops = force;
    }

    /// Attaches stream-captured `cudaMallocAsync` allocations so they stay alive until this
    /// graph and all instantiated [`ExecutableGraph`]s derived from it are dropped.
    pub(crate) fn set_captured_allocs(&mut self, guard: Arc<CapturedAllocsGuard>) {
        self.captured_allocs = Some(guard);
    }

    /// Returns how many captured `cudaMallocAsync` buffers are owned by this graph.
    pub fn captured_alloc_count(&self) -> usize {
        self.captured_allocs.as_ref().map_or(0, |g| g.len())
    }

    /// Registers a graph-scoped transient activation buffer `[logical_ptr, logical_ptr + size)`
    /// eligible for static lifetime aliasing across non-overlapping graph steps.
    pub fn add_transient_alloc(
        &mut self,
        logical_ptr: u64,
        size: usize,
    ) -> Result<(), RuntimeError> {
        if logical_ptr == 0 || size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "transient allocation logical_ptr and size must be non-zero".to_owned(),
            ));
        }
        let new_end = logical_ptr.checked_add(size as u64).ok_or_else(|| {
            RuntimeError::InvalidArgument("transient allocation range overflow".to_owned())
        })?;

        for existing in &mut self.transient_allocs {
            if existing.logical_ptr == logical_ptr {
                existing.size = existing.size.max(size);
                return Ok(());
            }
            let ex_end = existing.logical_ptr.saturating_add(existing.size as u64);
            if logical_ptr < ex_end && existing.logical_ptr < new_end {
                return Err(RuntimeError::InvalidArgument(
                    "overlapping transient logical buffer ranges".to_owned(),
                ));
            }
        }

        self.transient_allocs
            .push(TransientAlloc { logical_ptr, size });
        Ok(())
    }

    /// Mints a unique synthetic 256-byte-aligned logical address and registers it as a
    /// graph-scoped transient activation buffer of `size` bytes without touching VRAM eagerly.
    pub fn alloc_transient(&mut self, size: usize) -> Result<u64, RuntimeError> {
        if size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "transient allocation size must be non-zero".to_owned(),
            ));
        }
        if self.next_synthetic_transient_va == 0 {
            self.next_synthetic_transient_va = SYNTHETIC_TRANSIENT_BASE;
        }
        let aligned = align_up_alias(size) as u64;
        let ptr = self.next_synthetic_transient_va;
        self.next_synthetic_transient_va = ptr
            .checked_add(aligned)
            .and_then(|v| v.checked_add(ALIAS_ALIGNMENT as u64))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("synthetic transient VA overflow".to_owned())
            })?;
        self.add_transient_alloc(ptr, size)?;
        Ok(ptr)
    }

    /// Returns all transient allocations registered on this graph.
    pub fn transient_allocs(&self) -> &[TransientAlloc] {
        &self.transient_allocs
    }

    /// Computes a deterministic topological step ordering of `0..self.nodes.len()`.
    pub fn topological_order(&self) -> Result<Vec<usize>, RuntimeError> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if !self.not_linear_chain || self.edges.is_empty() {
            return Ok((0..n).collect());
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_deg: Vec<usize> = vec![0usize; n];
        let mut unique_edges: HashSet<(usize, usize)> = HashSet::with_capacity(self.edges.len());

        for &(u, v) in &self.edges {
            if u >= n || v >= n || u == v {
                return Err(RuntimeError::InvalidArgument(
                    "invalid graph dependency edge".to_owned(),
                ));
            }
            if unique_edges.insert((u, v)) {
                adj[u].push(v);
                in_deg[v] += 1;
            }
        }

        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (idx, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(idx));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(u)) = ready.pop() {
            order.push(u);
            for &v in &adj[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }

        if order.len() != n {
            return Err(RuntimeError::InvalidArgument(
                "cycle detected in execution graph".to_owned(),
            ));
        }
        Ok(order)
    }

    /// Collects distinct non-`mmvq` kernel handles with attached IR for eager Tier 1 promotion
    /// before baking multi-node CUDA Graphs.
    pub(crate) fn tier0_promotion_candidates(
        &self,
    ) -> Vec<(KernelHandle, String, Arc<IrKernel>)> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for node in &self.nodes {
            if let GraphNode::KernelLaunch {
                kernel_handle,
                mmvq_symbol: None,
                mmq_symbol: None,
                is_mmq_fixup: false,
                fattn_tile_symbol: None,
                is_fattn_combine: false,
                metadata,
                ir_kernel: Some(ir_k),
                ..
            } = node
            {
                if ir_k.insts.len() <= 2048 && seen.insert(*kernel_handle) {
                    out.push((*kernel_handle, metadata.name.clone(), Arc::clone(ir_k)));
                }
            }
        }
        out
    }

    /// Appends a kernel launch node and returns its node index.
    /// `shared_mem` specifies additional dynamic bytes, excluding the kernel's fixed storage.
    pub fn add_kernel_node(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.add_kernel_node_internal(func, grid_dim, block_dim, shared_mem, kernarg_bytes, None, deps)
    }

    /// Appends a kernel launch node along with raw argument byte vectors for Tier 1 repacking.
    #[allow(clippy::too_many_arguments)]
    pub fn add_kernel_node_with_args(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Vec<Vec<u8>>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.add_kernel_node_internal(
            func,
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            Some(raw_args),
            deps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_kernel_node_internal(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Option<Vec<Vec<u8>>>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if grid_dim.contains(&0) || block_dim.contains(&0) {
            return Err(RuntimeError::InvalidArgument(
                "grid and block dimensions must be >= 1".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::KernelLaunch {
                kernel_handle: func.handle,
                warp_packed: func
                    .warp_packed_handle
                    .map(|h| (h, func.warp_packed_lds_bytes)),
                mmvq_symbol: func.mmvq_symbol,
                mmq_symbol: func.mmq_symbol,
                is_mmq_fixup: func.is_mmq_fixup,
                fattn_tile_symbol: func.fattn_tile_symbol,
                is_fattn_combine: func.is_fattn_combine,
                metadata: func.metadata.clone(),
                ir_kernel: func.ir_kernel.clone(),
                grid_dim,
                block_dim,
                shared_mem,
                kernarg_bytes,
                raw_args,
            },
            deps,
        )
    }

    /// Appends a device-to-device copy node and returns its node index.
    pub fn add_memcpy_dtod_node(
        &mut self,
        dst: u64,
        src: u64,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemcpyDtoD { dst, src, len }, deps)
    }

    /// Appends an 8-bit device memset node and returns its node index.
    pub fn add_memset_d8_node(
        &mut self,
        dst: u64,
        value: u8,
        count: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemsetD8 { dst, value, count }, deps)
    }

    /// Appends a 32-bit device memset node and returns its node index.
    pub fn add_memset_d32_node(
        &mut self,
        dst: u64,
        value: u32,
        count: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        let _ = count.checked_mul(4).ok_or_else(|| {
            RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
        })?;
        self.push_node(GraphNode::MemsetD32 { dst, value, count }, deps)
    }

    /// Appends a snapshot host-to-device copy node and returns its node index.
    pub fn add_memcpy_htod_node(
        &mut self,
        dst: u64,
        data: Vec<u8>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemcpyHtoD { dst, data }, deps)
    }

    /// Appends a live-host-buffer host-to-device copy node read on every replay.
    pub fn add_memcpy_htod_live_node(
        &mut self,
        dst: u64,
        src_host_addr: usize,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyHtoDLive length exceeds isize::MAX".to_owned(),
            ));
        }
        if len > 0 && (dst == 0 || src_host_addr == 0) {
            return Err(RuntimeError::InvalidArgument(
                "null pointer in MemcpyHtoDLive graph node".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyHtoDLive {
                dst,
                src_host_addr,
                len,
            },
            deps,
        )
    }

    /// Appends a device-to-host copy node and returns its node index.
    pub fn add_memcpy_dtoh_node(
        &mut self,
        dst_host_addr: usize,
        src: u64,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyDtoH length exceeds isize::MAX".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyDtoH {
                dst_host_addr,
                src,
                len,
            },
            deps,
        )
    }

    /// Appends a host-to-host copy node and returns its node index.
    pub fn add_memcpy_htoh_node(
        &mut self,
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyHtoH length exceeds isize::MAX".to_owned(),
            ));
        }
        if len > 0 && (dst_host_addr == 0 || src_host_addr == 0) {
            return Err(RuntimeError::InvalidArgument(
                "null pointer in MemcpyHtoH graph node".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyHtoH {
                dst_host_addr,
                src_host_addr,
                len,
            },
            deps,
        )
    }

    /// Appends an explicit barrier node.
    pub fn add_barrier_node(&mut self, deps: &[usize]) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::Barrier, deps)
    }

    fn push_node(&mut self, node: GraphNode, deps: &[usize]) -> Result<usize, RuntimeError> {
        let idx = self.nodes.len();
        if (idx == 0 && !deps.is_empty()) || (idx > 0 && deps != [idx - 1]) {
            self.not_linear_chain = true;
        }
        self.nodes.push(node);
        for &dep in deps {
            if dep >= idx {
                return Err(RuntimeError::InvalidArgument(
                    "graph dependency index out of bounds".to_owned(),
                ));
            }
            self.edges.push((dep, idx));
        }
        Ok(idx)
    }

    /// Returns the number of nodes in the graph.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the slice of staged nodes in topological insertion order.
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Inspects consecutive kernel launches for cross-kernel JIT fusion opportunities.
    pub fn analyze_fusion_opportunities(&self) -> Vec<FusionCandidate> {
        let ir_refs: Vec<&IrKernel> = self
            .nodes
            .iter()
            .filter_map(|n| match n {
                GraphNode::KernelLaunch { ir_kernel, .. } => ir_kernel.as_deref(),
                _ => None,
            })
            .collect();
        analyze_kernel_fusion(&ir_refs)
    }

    /// Compiles this graph into an [`ExecutableGraph`] with pre-uploaded kernarg buffers
    /// and pre-baked 64-byte AQL dispatch packets (no automatic fusion without compiler).
    pub fn instantiate(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        device: usize,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            None,
            IsaTarget::Gfx1100,
            device,
            0,
            false,
            None,
            None,
            None,
            None,
            Arc::new(Mutex::new(HashSet::new())),
            None,
        )
    }

    /// Compiles this graph into an [`ExecutableGraph`], optionally fusing consecutive compatible
    /// elementwise kernels into single AQL dispatch packets via `compiler`.
    pub fn instantiate_with_compiler(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        enable_fusion: bool,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            Some(compiler),
            isa,
            device,
            0,
            enable_fusion,
            None,
            None,
            None,
            None,
            Arc::new(Mutex::new(HashSet::new())),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn instantiate_from_context(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        compute_units: u32,
        enable_fusion: bool,
        promoted_kernels: &PromotedKernelMap,
        mmvq_table: Option<Arc<MmvqNativeTable>>,
        mmq_table: Option<Arc<MmqNativeTable>>,
        fattn_table: Option<Arc<FattnNativeTable>>,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Arc<Mutex<Vec<SignalId>>>,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            Some(compiler),
            isa,
            device,
            compute_units,
            enable_fusion,
            Some(promoted_kernels),
            mmvq_table,
            mmq_table,
            fattn_table,
            dirty_queues,
            Some(signal_pool),
        )
    }

    /// Returns `true` if `ptr` (written by node `idx_a`, read by `idx_b`) is referenced by any node
    /// outside the contiguous fusion chain `chain_first..=idx_b`. Nodes inside the chain are
    /// covered by the fused kernel's own aliasing checks.
    fn pointer_used_outside_chain(
        &self,
        memory: &MemoryPool,
        ptr: u64,
        chain_first: usize,
        idx_a: usize,
        idx_b: usize,
    ) -> bool {
        if self.edges.iter().any(|&(src, dst)| src == idx_a && dst != idx_b) {
            return true;
        }
        let (alloc_base, alloc_size) = self
            .transient_allocs
            .iter()
            .find(|ta| {
                ptr >= ta.logical_ptr && ptr < ta.logical_ptr.saturating_add(ta.size as u64)
            })
            .map(|ta| (ta.logical_ptr, ta.size))
            .or_else(|| memory.allocation_bounds(ptr))
            .unwrap_or((ptr, 1));
        let alloc_end = alloc_base.saturating_add((alloc_size.max(1)) as u64);

        let ptr_in_alloc = |val: u64| -> bool {
            val == ptr || (val >= alloc_base && val < alloc_end)
        };
        let range_overlaps_alloc = |op_base: u64, op_len: usize| -> bool {
            if op_len == 0 {
                return false;
            }
            let op_end = op_base.saturating_add(op_len as u64);
            alloc_base < op_end && op_base < alloc_end
        };

        for (idx, node) in self.nodes.iter().enumerate() {
            if (chain_first..=idx_b).contains(&idx) {
                continue;
            }
            match node {
                GraphNode::MemcpyDtoD { dst, src, len } => {
                    if range_overlaps_alloc(*dst, *len) || range_overlaps_alloc(*src, *len) {
                        return true;
                    }
                }
                GraphNode::MemsetD8 { dst, count, .. } => {
                    if range_overlaps_alloc(*dst, *count) {
                        return true;
                    }
                }
                GraphNode::MemsetD32 { dst, count, .. } => {
                    if range_overlaps_alloc(*dst, count.saturating_mul(4)) {
                        return true;
                    }
                }
                GraphNode::MemcpyHtoD { dst, data } => {
                    if range_overlaps_alloc(*dst, data.len()) {
                        return true;
                    }
                }
                GraphNode::MemcpyHtoDLive { dst, len, .. } => {
                    if range_overlaps_alloc(*dst, *len) {
                        return true;
                    }
                }
                GraphNode::MemcpyDtoH { src, len, .. } => {
                    if range_overlaps_alloc(*src, *len) {
                        return true;
                    }
                }
                GraphNode::KernelLaunch {
                    metadata,
                    kernarg_bytes,
                    raw_args,
                    ..
                } => {
                    for arg in &metadata.args {
                        if arg.size >= 8 {
                            let start = arg.offset as usize;
                            let end = start.saturating_add(arg.size as usize);
                            if let Some(arg_slice) = kernarg_bytes.get(start..end) {
                                for chunk in arg_slice.chunks_exact(8) {
                                    let val = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4],
                                        chunk[5], chunk[6], chunk[7],
                                    ]);
                                    if ptr_in_alloc(val) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(raw) = raw_args {
                        for bytes in raw {
                            if bytes.len() == 8 {
                                let val = u64::from_le_bytes([
                                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                    bytes[6], bytes[7],
                                ]);
                                if ptr_in_alloc(val) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                GraphNode::MemcpyHtoH { .. } | GraphNode::Barrier => {}
            }
        }
        false
    }

    /// Plans fusing the running chain kernel (`cur_ir` / `cur_ka`, whose last original node is
    /// `idx_a`, starting at `chain_first`) with consumer node `idx_b`, without compiling.
    #[allow(clippy::too_many_arguments)]
    fn plan_chain_link(
        &self,
        memory: &MemoryPool,
        chain_first: usize,
        idx_a: usize,
        idx_b: usize,
        cur_ir: &IrKernel,
        cur_ka: &[u8],
        cur_grid: [u32; 3],
        cur_block: [u32; 3],
    ) -> Option<(IrKernel, Vec<u8>)> {
        if !self.edges.is_empty()
            && (!self.edges.contains(&(idx_a, idx_b))
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| dst == idx_b && src != idx_a)
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| src == idx_a && dst != idx_b))
        {
            return None;
        }
        let GraphNode::KernelLaunch {
            ir_kernel: Some(cons_ir),
            grid_dim: c_grid,
            block_dim: c_block,
            shared_mem: c_smem,
            kernarg_bytes: cons_ka,
            ..
        } = &self.nodes[idx_b]
        else {
            return None;
        };
        if cur_grid != *c_grid || cur_block != *c_block || *c_smem != 0 {
            return None;
        }
        let (prod_out, cons_in, shared_ptr) =
            find_fusible_buffer_params(cur_ir, cons_ir, cur_ka, cons_ka)?;
        if self.pointer_used_outside_chain(memory, shared_ptr, chain_first, idx_a, idx_b) {
            return None;
        }
        let plan = fuse_elementwise_kernels(cur_ir, cons_ir, prod_out, cons_in).ok()?;
        let fused_ka = pack_fused_kernargs(&plan, cur_ir, cons_ir, cur_ka, cons_ka).ok()?;
        Some((plan.kernel, fused_ka))
    }

    /// Greedily fuses the longest chain of consecutive elementwise kernels starting at
    /// `topo[pos]` (`A -> B -> C -> ...`, each link eliminating one intermediate HBM buffer) and
    /// compiles the result once. Returns the staged step and the number of nodes consumed.
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_chain_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<(StagedStep, usize)>, RuntimeError> {
        const MAX_CHAIN: usize = 8;
        let first = topo[pos];
        let GraphNode::KernelLaunch {
            mmvq_symbol,
            mmq_symbol,
            is_mmq_fixup,
            fattn_tile_symbol,
            is_fattn_combine,
            ir_kernel: Some(first_ir),
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            ..
        } = &self.nodes[first]
        else {
            return Ok(None);
        };
        if *shared_mem != 0
            || first_ir.shared_bytes != 0
            || mmvq_symbol.is_some()
            || mmq_symbol.is_some()
            || *is_mmq_fixup
            || fattn_tile_symbol.is_some()
            || *is_fattn_combine
            || first_ir.insts.len() > 512
        {
            return Ok(None);
        }
        // Fast-peek the second node before cloning `first_ir` or `kernarg_bytes` so
        // non-fusible adjacent kernels inside large LLM replay graphs cost O(1).
        if !(pos + 1 < topo.len() && topo[pos + 1] == first + 1) {
            return Ok(None);
        }
        let Some(GraphNode::KernelLaunch {
            shared_mem: next_sm,
            mmvq_symbol: None,
            mmq_symbol: None,
            is_mmq_fixup: false,
            fattn_tile_symbol: None,
            is_fattn_combine: false,
            grid_dim: next_grid,
            block_dim: next_block,
            ir_kernel: Some(next_ir),
            ..
        }) = self.nodes.get(first + 1)
        else {
            return Ok(None);
        };
        if *next_sm != 0
            || next_ir.shared_bytes != 0
            || next_ir.insts.len() > 512
            || *next_grid != *grid_dim
            || *next_block != *block_dim
        {
            return Ok(None);
        }
        let mut cur_ir: IrKernel = (**first_ir).clone();
        let mut cur_ka: Vec<u8> = kernarg_bytes.clone();
        let mut len = 1usize;
        while len < MAX_CHAIN && pos + len < topo.len() && topo[pos + len] == first + len {
            let idx_a = first + len - 1;
            let idx_b = first + len;
            let Some((ir, ka)) = self.plan_chain_link(
                memory, first, idx_a, idx_b, &cur_ir, &cur_ka, *grid_dim, *block_dim,
            ) else {
                break;
            };
            cur_ir = ir;
            cur_ka = ka;
            len += 1;
        }
        if len < 2 {
            return Ok(None);
        }

        let fused_mod = IrModule {
            target: isa,
            kernels: vec![cur_ir],
        };
        let art = compiler.compile_ir_at_tier(&fused_mod, isa, CompileTier::Tier1Optimizing)?;
        let code_obj = backend.load_code_object(device, &art.hsaco)?;
        let (fused_handle, fused_meta) = match backend.get_kernel(code_obj, &fused_mod.kernels[0].name)
        {
            Ok(v) => v,
            Err(e) => {
                let _ = backend.unload_code_object(code_obj);
                return Err(e.into());
            }
        };
        fused_code_objects.push(code_obj);

        let snapshots = (0..len)
            .map(|k| self.snapshot_kernel_node(first + k))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        let access = compute_ir_kernel_access(
            memory,
            &fused_meta,
            Some(&fused_mod.kernels[0]),
            &cur_ka,
            None,
        );

        Ok(Some((
            StagedStep::Kernel {
                kernel_handle: fused_handle,
                metadata: fused_meta,
                grid_dim: *grid_dim,
                block_dim: *block_dim,
                shared_mem: 0,
                kernarg_bytes: cur_ka.clone(),
                access,
                recipe: Box::new(PacketRecipeKind::FrozenFusedNodes {
                    snapshots,
                    fused_kernargs: cur_ka,
                }),
            },
            len,
        )))
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn try_fuse_tp_collective_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        flags: &GraphFusionFlags,
        xgmi_cache: &mut Option<HashMap<String, (KernelHandle, KernelMetadata)>>,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<(StagedStep, usize)>, RuntimeError> {
        if !flags.tp_collective_fusion || pos + 2 >= topo.len() {
            return Ok(None);
        }

        let ensure_kernel = |kname: &str,
                             xgmi_cache: &mut Option<HashMap<String, (KernelHandle, KernelMetadata)>>,
                             fused_code_objects: &mut Vec<CodeObjectId>|
         -> Result<Option<(KernelHandle, KernelMetadata)>, RuntimeError> {
            if xgmi_cache.is_none() {
                let Ok(art) = compiler.compile_nccl_xgmi_module(isa) else {
                    return Ok(None);
                };
                let parsed = amda_elf::parse_hsaco(&art.hsaco).map_err(|e| {
                    RuntimeError::InvalidArgument(format!("parse nccl_xgmi hsaco: {e}"))
                })?;
                let Ok(code_obj) = backend.load_code_object(device, &art.hsaco) else {
                    return Ok(None);
                };
                fused_code_objects.push(code_obj);
                let mut map = HashMap::new();
                for k in &parsed.kernels {
                    if let Ok(entry) = backend.get_kernel(code_obj, &k.name) {
                        map.insert(k.name.clone(), entry);
                    }
                }
                *xgmi_cache = Some(map);
            }
            Ok(xgmi_cache.as_ref().and_then(|m| m.get(kname).cloned()))
        };

        let is_interval_read_after = |after_pos: usize, ptr: u64, bytes: u64| -> bool {
            if bytes == 0 || ptr == 0 {
                return true;
            }
            let iv = ByteInterval::from_base_len(ptr, bytes);
            for &nidx in &topo[after_pos..] {
                match &self.nodes[nidx] {
                    GraphNode::KernelLaunch {
                        metadata,
                        kernarg_bytes,
                        ..
                    } => {
                        for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                            if let Some(val) = read_ka_u64(kernarg_bytes, off) {
                                if val >= iv.start && val < iv.end {
                                    return true;
                                }
                            }
                        }
                    }
                    GraphNode::MemcpyDtoD { src, len, .. }
                    | GraphNode::MemcpyDtoH { src, len, .. } => {
                        if ByteInterval::from_base_len(*src, *len as u64).overlaps(iv) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        };

        #[derive(Clone, Copy)]
        struct OneShotArgs {
            send_ptr: u64,
            recv_ptr: u64,
            syms: [u64; 8],
            ctrls: [u64; 8],
            rank: u32,
            nranks: u32,
            nvec16: u64,
            op_flags: u32,
            slot_stride: u64,
        }

        let decode_oneshot = |idx: usize| -> Option<(&'static str, u32, OneShotArgs)> {
            let GraphNode::KernelLaunch {
                metadata,
                kernarg_bytes,
                ..
            } = self.nodes.get(idx)?
            else {
                return None;
            };
            let (suf, elem_bytes) = match metadata.name.as_str() {
                "amda_nccl_xgmi_oneshot_f16" => ("f16", 2u32),
                "amda_nccl_xgmi_oneshot_bf16" => ("bf16", 2u32),
                "amda_nccl_xgmi_oneshot_f32" => ("f32", 4u32),
                _ => return None,
            };
            if kernarg_bytes.len() < 176 {
                return None;
            }
            let send_ptr = read_ka_u64(kernarg_bytes, 0)?;
            let recv_ptr = read_ka_u64(kernarg_bytes, 8)?;
            let mut syms = [0u64; 8];
            let mut ctrls = [0u64; 8];
            for i in 0..8 {
                syms[i] = read_ka_u64(kernarg_bytes, 16 + i * 8)?;
                ctrls[i] = read_ka_u64(kernarg_bytes, 80 + i * 8)?;
            }
            let rank = read_ka_u32(kernarg_bytes, 144)?;
            let nranks = read_ka_u32(kernarg_bytes, 148)?;
            let nvec16 = read_ka_u64(kernarg_bytes, 152)?;
            let op_flags = read_ka_u32(kernarg_bytes, 160)?;
            let slot_stride = read_ka_u64(kernarg_bytes, 168)?;
            Some((
                suf,
                elem_bytes,
                OneShotArgs {
                    send_ptr,
                    recv_ptr,
                    syms,
                    ctrls,
                    rank,
                    nranks,
                    nvec16,
                    op_flags,
                    slot_stride,
                },
            ))
        };

        let decode_res_add = |idx: usize, expected_suf: &str| -> Option<(u64, u64, u64, u64)> {
            let GraphNode::KernelLaunch {
                metadata,
                kernarg_bytes,
                ..
            } = self.nodes.get(idx)?
            else {
                return None;
            };
            let suffix = metadata.name.strip_prefix("amda_tp_residual_add_")?;
            if suffix != expected_suf || kernarg_bytes.len() < 32 {
                return None;
            }
            Some((
                read_ka_u64(kernarg_bytes, 0)?,
                read_ka_u64(kernarg_bytes, 8)?,
                read_ka_u64(kernarg_bytes, 16)?,
                read_ka_u64(kernarg_bytes, 24)?,
            ))
        };

        let decode_rmsnorm = |idx: usize, expected_suf: &str| -> Option<(u64, u64, u64, u64, u32)> {
            let GraphNode::KernelLaunch {
                metadata,
                kernarg_bytes,
                ..
            } = self.nodes.get(idx)?
            else {
                return None;
            };
            let suffix = metadata.name.strip_prefix("amda_tp_rmsnorm_")?;
            if suffix != expected_suf || kernarg_bytes.len() < 36 {
                return None;
            }
            Some((
                read_ka_u64(kernarg_bytes, 0)?,
                read_ka_u64(kernarg_bytes, 8)?,
                read_ka_u64(kernarg_bytes, 16)?,
                read_ka_u64(kernarg_bytes, 24)?,
                read_ka_u32(kernarg_bytes, 32)?,
            ))
        };

        // Pattern A (4 -> 1): GEMV + OneShot AllReduce + ResidualAdd + RMSNorm -> 1 dispatch
        if pos + 3 < topo.len()
            && topo[pos + 1] == topo[pos] + 1
            && topo[pos + 2] == topo[pos] + 2
            && topo[pos + 3] == topo[pos] + 3
            && self.is_linear_span(topo[pos], topo[pos + 3])
        {
            if let Some(GraphNode::KernelLaunch {
                metadata: g_meta,
                grid_dim: g_grid,
                kernarg_bytes: g_ka,
                ..
            }) = self.nodes.get(topo[pos])
            {
                let gemv_suf = match g_meta.name.as_str() {
                    "amda_tile_gemv_tn_f16" | "amda_gemv_tn_f16" => Some("f16"),
                    "amda_tile_gemv_tn_bf16" | "amda_gemv_tn_bf16" => Some("bf16"),
                    _ => None,
                };
                if let (Some(gsuf), true) = (gemv_suf, g_grid[2] == 1 && g_ka.len() >= 92) {
                    let w_ptr = read_ka_u64(g_ka, 0).unwrap_or(0);
                    let x_ptr = read_ka_u64(g_ka, 8).unwrap_or(0);
                    let c_ptr = read_ka_u64(g_ka, 16).unwrap_or(0);
                    let m_val = read_ka_u32(g_ka, 24).unwrap_or(0);
                    let n_val = read_ka_u32(g_ka, 28).unwrap_or(0);
                    let k_val = read_ka_u32(g_ka, 32).unwrap_or(0);
                    let lda = read_ka_u32(g_ka, 36).unwrap_or(0);
                    let ta = read_ka_u32(g_ka, 72).unwrap_or(0);
                    let tb = read_ka_u32(g_ka, 76).unwrap_or(0);
                    let alpha_b = read_ka_u32(g_ka, 80).unwrap_or(0);
                    let beta_b = read_ka_u32(g_ka, 84).unwrap_or(0);
                    let out_f32 = read_ka_u32(g_ka, 88).unwrap_or(1);

                    let gemv_ok = w_ptr != 0
                        && x_ptr != 0
                        && c_ptr != 0
                        && n_val == 1
                        && ta == 1
                        && tb == 0
                        && lda == k_val
                        && alpha_b == 1.0_f32.to_bits()
                        && beta_b == 0.0_f32.to_bits()
                        && out_f32 == 0
                        && (64..=16384).contains(&m_val)
                        && k_val >= 64
                        && k_val.is_multiple_of(8);

                    if gemv_ok {
                        if let (
                            Some((osuf, eb, os)),
                            Some((hidden_out, ar_in, res_in, ra_cnt)),
                            Some((norm_out, hidden_in, weight_ptr, rn_cnt, eps_bits)),
                        ) = (
                            decode_oneshot(topo[pos + 1]),
                            decode_res_add(topo[pos + 2], gsuf),
                            decode_rmsnorm(topo[pos + 3], gsuf),
                        ) {
                            let elems_per_v16 = u64::from(16 / eb);
                            let partial_bytes = u64::from(m_val) * u64::from(eb);
                            let chain_ok = osuf == gsuf
                                && os.send_ptr == c_ptr
                                && os.nvec16.saturating_mul(elems_per_v16) == u64::from(m_val)
                                && ar_in == os.recv_ptr
                                && ra_cnt == u64::from(m_val)
                                && hidden_in == hidden_out
                                && rn_cnt == u64::from(m_val)
                                && !is_interval_read_after(pos + 4, c_ptr, partial_bytes);
                            if chain_ok {
                                let kname = format!("amda_nccl_xgmi_gemv_ar_res_rmsnorm_{gsuf}");
                                if let Some((handle, meta)) =
                                    ensure_kernel(&kname, xgmi_cache, fused_code_objects)?
                                {
                                    let ar_out_ptr = if is_interval_read_after(
                                        pos + 4,
                                        os.recv_ptr,
                                        partial_bytes,
                                    ) {
                                        os.recv_ptr
                                    } else {
                                        0
                                    };
                                    let ka_size =
                                        (meta.kernarg_segment_size as usize).max(220);
                                    let mut ka = vec![0u8; ka_size];
                                    ka[0..8].copy_from_slice(&w_ptr.to_le_bytes());
                                    ka[8..16].copy_from_slice(&x_ptr.to_le_bytes());
                                    ka[16..24].copy_from_slice(&ar_out_ptr.to_le_bytes());
                                    ka[24..32].copy_from_slice(&res_in.to_le_bytes());
                                    ka[32..40].copy_from_slice(&hidden_out.to_le_bytes());
                                    ka[40..48].copy_from_slice(&weight_ptr.to_le_bytes());
                                    ka[48..56].copy_from_slice(&norm_out.to_le_bytes());
                                    for i in 0..8 {
                                        let so = 56 + i * 8;
                                        let co = 120 + i * 8;
                                        ka[so..so + 8].copy_from_slice(&os.syms[i].to_le_bytes());
                                        ka[co..co + 8].copy_from_slice(&os.ctrls[i].to_le_bytes());
                                    }
                                    ka[184..188].copy_from_slice(&os.rank.to_le_bytes());
                                    ka[188..192].copy_from_slice(&os.nranks.to_le_bytes());
                                    ka[192..196].copy_from_slice(&m_val.to_le_bytes());
                                    ka[196..200].copy_from_slice(&k_val.to_le_bytes());
                                    ka[200..204].copy_from_slice(&os.op_flags.to_le_bytes());
                                    ka[208..216].copy_from_slice(&os.slot_stride.to_le_bytes());
                                    ka[216..220].copy_from_slice(&eps_bits.to_le_bytes());

                                    let mut snapshots = Vec::with_capacity(4);
                                    for &nidx in &topo[pos..pos + 4] {
                                        let Some(snap) = self.snapshot_kernel_node(nidx) else {
                                            return Ok(None);
                                        };
                                        snapshots.push(snap);
                                    }
                                    return Ok(Some((
                                        StagedStep::Kernel {
                                            kernel_handle: handle,
                                            metadata: meta,
                                            grid_dim: [64, 1, 1],
                                            block_dim: [256, 1, 1],
                                            shared_mem: 0,
                                            kernarg_bytes: ka.clone(),
                                            access: StepAccessProfile::system_collective(),
                                            recipe: Box::new(PacketRecipeKind::FrozenFusedNodes {
                                                snapshots,
                                                fused_kernargs: ka,
                                            }),
                                        },
                                        4,
                                    )));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern B (3 -> 1): OneShot AllReduce + ResidualAdd + RMSNorm -> 1 dispatch
        if topo[pos + 1] == topo[pos] + 1
            && topo[pos + 2] == topo[pos] + 2
            && self.is_linear_span(topo[pos], topo[pos + 2])
        {
            if let Some((suf, eb, os)) = decode_oneshot(topo[pos]) {
                if let (
                    Some((hidden_out, ar_in, res_in, ra_cnt)),
                    Some((norm_out, hidden_in, weight_ptr, rn_cnt, eps_bits)),
                ) = (
                    decode_res_add(topo[pos + 1], suf),
                    decode_rmsnorm(topo[pos + 2], suf),
                ) {
                    let elems_per_v16 = u64::from(16 / eb);
                    let chain_ok = ra_cnt > 0
                        && ar_in == os.recv_ptr
                        && os.nvec16.saturating_mul(elems_per_v16) == ra_cnt
                        && hidden_in == hidden_out
                        && rn_cnt == ra_cnt;
                    if chain_ok {
                        let kname = format!("amda_nccl_xgmi_oneshot_res_rmsnorm_{suf}");
                        if let Some((handle, meta)) =
                            ensure_kernel(&kname, xgmi_cache, fused_code_objects)?
                        {
                            let total_bytes = ra_cnt.saturating_mul(u64::from(eb));
                            let ar_out_ptr = if is_interval_read_after(pos + 3, os.recv_ptr, total_bytes) {
                                os.recv_ptr
                            } else {
                                0
                            };
                            let ka_size = (meta.kernarg_segment_size as usize).max(212);
                            let mut ka = vec![0u8; ka_size];
                            ka[0..8].copy_from_slice(&os.send_ptr.to_le_bytes());
                            ka[8..16].copy_from_slice(&ar_out_ptr.to_le_bytes());
                            ka[16..24].copy_from_slice(&res_in.to_le_bytes());
                            ka[24..32].copy_from_slice(&hidden_out.to_le_bytes());
                            ka[32..40].copy_from_slice(&weight_ptr.to_le_bytes());
                            ka[40..48].copy_from_slice(&norm_out.to_le_bytes());
                            for i in 0..8 {
                                let so = 48 + i * 8;
                                let co = 112 + i * 8;
                                ka[so..so + 8].copy_from_slice(&os.syms[i].to_le_bytes());
                                ka[co..co + 8].copy_from_slice(&os.ctrls[i].to_le_bytes());
                            }
                            ka[176..180].copy_from_slice(&os.rank.to_le_bytes());
                            ka[180..184].copy_from_slice(&os.nranks.to_le_bytes());
                            ka[184..192].copy_from_slice(&ra_cnt.to_le_bytes());
                            ka[192..196].copy_from_slice(&os.op_flags.to_le_bytes());
                            ka[200..208].copy_from_slice(&os.slot_stride.to_le_bytes());
                            ka[208..212].copy_from_slice(&eps_bits.to_le_bytes());

                            let mut snapshots = Vec::with_capacity(3);
                            for &nidx in &topo[pos..pos + 3] {
                                let Some(snap) = self.snapshot_kernel_node(nidx) else {
                                    return Ok(None);
                                };
                                snapshots.push(snap);
                            }
                            return Ok(Some((
                                StagedStep::Kernel {
                                    kernel_handle: handle,
                                    metadata: meta,
                                    grid_dim: [64, 1, 1],
                                    block_dim: [256, 1, 1],
                                    shared_mem: 0,
                                    kernarg_bytes: ka.clone(),
                                    access: StepAccessProfile::system_collective(),
                                    recipe: Box::new(PacketRecipeKind::FrozenFusedNodes {
                                        snapshots,
                                        fused_kernargs: ka,
                                    }),
                                },
                                3,
                            )));
                        }
                    }
                }
            }
        }

        Ok(None)
    }

    /// Fuses a cuBLAS GEMM producer node (`amda_gemm_*` / `amda_tile*_gemm_*`) with an immediately
    /// following elementwise `ReLU` / `Bias` / `Bias + ReLU` consumer node into a single 21-arg
    /// `cublasLt` Matrix-Core (`amda_tile{128,}_gemm_lt_*`) or portable PTX (`amda_gemm_lt_fused_*`)
    /// kernel launch, eliminating the intermediate `M x N` HBM write + read.
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_gemm_epilogue_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<(StagedStep, usize)>, RuntimeError> {
        let idx_a = topo[pos];
        let idx_b = topo[pos + 1];
        if idx_b != idx_a + 1 {
            return Ok(None);
        }

        let GraphNode::KernelLaunch {
            metadata: prod_meta,
            grid_dim: prod_grid,
            kernarg_bytes: prod_ka,
            ..
        } = &self.nodes[idx_a]
        else {
            return Ok(None);
        };
        if prod_grid[2] != 1 {
            return Ok(None);
        }

        let (op_ty, has_out_flag) = match prod_meta.name.as_str() {
            "amda_gemm_f32" | "amda_gemm_tiled_f32" => (IrType::F32, false),
            "amda_gemm_f16" | "amda_gemm_tiled_f16" | "amda_tile_gemm_f16"
            | "amda_tile128_gemm_f16" => (IrType::F16, true),
            "amda_gemm_bf16" | "amda_gemm_tiled_bf16" | "amda_tile_gemm_bf16"
            | "amda_tile128_gemm_bf16" => (IrType::Bf16, true),
            _ => return Ok(None),
        };
        if self.not_linear_chain
            && !self.edges.is_empty()
            && (!self.edges.contains(&(idx_a, idx_b))
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| dst == idx_b && src != idx_a)
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| src == idx_a && dst != idx_b))
        {
            return Ok(None);
        }
        let min_ka = if has_out_flag { 92usize } else { 88usize };
        if prod_ka.len() < min_ka {
            return Ok(None);
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([
                prod_ka[off],
                prod_ka[off + 1],
                prod_ka[off + 2],
                prod_ka[off + 3],
            ])
        };
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                prod_ka[off],
                prod_ka[off + 1],
                prod_ka[off + 2],
                prod_ka[off + 3],
                prod_ka[off + 4],
                prod_ka[off + 5],
                prod_ka[off + 6],
                prod_ka[off + 7],
            ])
        };

        let a_ptr = read_u64(0);
        let b_ptr = read_u64(8);
        let c_ptr = read_u64(16);
        let m = read_u32(24);
        let n = read_u32(28);
        let k = read_u32(32);
        let lda = read_u32(36);
        let ldb = read_u32(40);
        let ldc = read_u32(44);
        let sa = read_u64(48);
        let sb = read_u64(56);
        let sc = read_u64(64);
        let ta = read_u32(72);
        let tb = read_u32(76);
        let alpha_bits = read_u32(80);
        let beta = f32::from_bits(read_u32(84));
        let out_is_f32 = if has_out_flag { read_u32(88) } else { 1 };

        if m == 0 || n == 0 || ldc != m || c_ptr == 0 || c_ptr == a_ptr || c_ptr == b_ptr {
            return Ok(None);
        }
        let (gemm_out_ty, lt_out_kind) = if out_is_f32 != 0 {
            (IrType::F32, 1u32)
        } else if op_ty == IrType::F16 {
            (IrType::F16, 0u32)
        } else {
            (IrType::Bf16, 2u32)
        };

        let GraphNode::KernelLaunch {
            ir_kernel: Some(cons_ir),
            grid_dim: cons_grid,
            block_dim: cons_block,
            shared_mem: cons_smem,
            kernarg_bytes: cons_ka,
            ..
        } = &self.nodes[idx_b]
        else {
            return Ok(None);
        };
        if *cons_smem != 0 {
            return Ok(None);
        }

        let Some(epi) = match_gemm_epilogue_consumer(
            cons_ir,
            cons_ka,
            *cons_grid,
            *cons_block,
            c_ptr,
            m,
            n,
            gemm_out_ty,
        ) else {
            return Ok(None);
        };
        if epi.out_ptr == a_ptr || epi.out_ptr == b_ptr {
            return Ok(None);
        }
        if epi.out_ptr != c_ptr
            && (beta != 0.0 || self.pointer_used_outside_chain(memory, c_ptr, idx_a, idx_a, idx_b))
        {
            return Ok(None);
        }

        // Prefer CDNA Matrix-Core `amda_tile{128,}_gemm_lt_*` when available on KFD hardware;
        // otherwise compile the Tier-0-compatible portable 21-arg PTX kernel (`MockBackend` / RDNA / F32).
        let is_kfd = backend
            .devices()
            .get(device)
            .is_some_and(|d| d.backend_name == "kfd");
        let mut selected: Option<(KernelHandle, KernelMetadata, [u32; 3], [u32; 3])> = None;
        if is_kfd && matches!(op_ty, IrType::F16 | IrType::Bf16) {
            if let Ok(tile_art) = compiler.compile_tile_gemm_module(isa) {
                if let Ok(code_obj) = backend.load_code_object(device, &tile_art.hsaco) {
                    let use_128 = prod_meta.name.starts_with("amda_tile128_")
                        || (m >= 128
                            && n >= 128
                            && u64::from(m.div_ceil(128)) * u64::from(n.div_ceil(128)) >= 256);
                    let sfx = if op_ty == IrType::F16 {
                        "f16_f16"
                    } else {
                        "bf16_bf16"
                    };
                    let cand128 = format!("amda_tile128_gemm_lt_{sfx}");
                    let cand64 = format!("amda_tile_gemm_lt_{sfx}");
                    let got = if use_128 {
                        backend
                            .get_kernel(code_obj, &cand128)
                            .map(|(h, meta)| (h, meta, 128u32))
                            .or_else(|_| {
                                backend
                                    .get_kernel(code_obj, &cand64)
                                    .map(|(h, meta)| (h, meta, 64u32))
                            })
                    } else {
                        backend
                            .get_kernel(code_obj, &cand64)
                            .map(|(h, meta)| (h, meta, 64u32))
                    };
                    match got {
                        Ok((kh, km, te)) => {
                            fused_code_objects.push(code_obj);
                            selected = Some((
                                kh,
                                km,
                                [m.div_ceil(te), n.div_ceil(te), 1],
                                [256, 1, 1],
                            ));
                        }
                        Err(_) => {
                            let _ = backend.unload_code_object(code_obj);
                        }
                    }
                }
            }
        }

        if selected.is_none() {
            let Some((ptx, kname)) = emit_portable_gemm_lt_ptx(op_ty) else {
                return Ok(None);
            };
            let art = compiler.compile_ptx(&ptx, isa)?;
            let code_obj = backend.load_code_object(device, &art.hsaco)?;
            let (kh, km) = match backend.get_kernel(code_obj, kname) {
                Ok(v) => v,
                Err(e) => {
                    let _ = backend.unload_code_object(code_obj);
                    return Err(e.into());
                }
            };
            fused_code_objects.push(code_obj);
            selected = Some((kh, km, [m.div_ceil(16), n.div_ceil(16), 1], [16, 16, 1]));
        }

        let (fused_handle, fused_meta, fused_grid, fused_block) = selected.expect("selected set");
        let zero_u64 = 0u64.to_le_bytes();
        let a_b = a_ptr.to_le_bytes();
        let b_b = b_ptr.to_le_bytes();
        let d_b = epi.out_ptr.to_le_bytes();
        let m_b = m.to_le_bytes();
        let n_b = n.to_le_bytes();
        let k_b = k.to_le_bytes();
        let lda_b = lda.to_le_bytes();
        let ldb_b = ldb.to_le_bytes();
        let ldc_b = ldc.to_le_bytes();
        let sa_b = sa.to_le_bytes();
        let sb_b = sb.to_le_bytes();
        let sc_b = sc.to_le_bytes();
        let ta_b = ta.to_le_bytes();
        let tb_b = tb.to_le_bytes();
        let al_b = alpha_bits.to_le_bytes();
        let be_b = beta.to_bits().to_le_bytes();
        let ok_b = lt_out_kind.to_le_bytes();
        let bi_b = epi.bias_ptr.to_le_bytes();
        let fl_b = epi.lt_flags.to_le_bytes();
        let fused_ka = pack_kernargs(
            &fused_meta,
            &[
                &a_b, &b_b, &d_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b, &sc_b,
                &ta_b, &tb_b, &al_b, &be_b, &ok_b, &bi_b, &zero_u64, &zero_u64, &fl_b,
            ],
        )?;

        let snapshots: Vec<FrozenKernelSnapshot> = [
            self.snapshot_kernel_node(idx_a),
            self.snapshot_kernel_node(idx_b),
        ]
        .into_iter()
        .flatten()
        .collect();

        Ok(Some((
            StagedStep::Kernel {
                kernel_handle: fused_handle,
                metadata: fused_meta,
                grid_dim: fused_grid,
                block_dim: fused_block,
                shared_mem: 0,
                kernarg_bytes: fused_ka.clone(),
                access: StepAccessProfile::unknown(),
                recipe: Box::new(PacketRecipeKind::FrozenFusedNodes {
                    snapshots,
                    fused_kernargs: fused_ka,
                }),
            },
            2,
        )))
    }

    fn snapshot_kernel_node(&self, idx: usize) -> Option<FrozenKernelSnapshot> {
        let GraphNode::KernelLaunch {
            kernel_handle,
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            ..
        } = self.nodes.get(idx)?
        else {
            return None;
        };
        Some(FrozenKernelSnapshot {
            node_idx: idx,
            handle: *kernel_handle,
            grid_dim: *grid_dim,
            block_dim: *block_dim,
            shared_mem: *shared_mem,
            kernarg_bytes: kernarg_bytes.clone(),
        })
    }

    /// Horizontally fuses 2 or 3 sibling 1D `mul_mat_vec_q` projections sharing `(qtype,
    /// vy_ptr, ncols_x)` (`Q + K + V`, `V + K`, or `Gate + Up`) into a single native
    /// `amda_ggml_mmvq_qkv3_*` Wave64/Wave32 dispatch — optionally absorbing a leading
    /// `quantize_q8_1` (`flags = 1`) or eliding redundant duplicate `quantize_q8_1` nodes when
    /// `live_quant` is already resident in `vy_ptr`, and deferring an interleaved 1D `rope_neox(Q)`
    /// node immediately after `qkv3` (de-aliasing `Q`'s pre-RoPE buffer via `alt_q_scratch_ptr`
    /// when `ggml_gallocr` reuses `Q`'s temporary output for `K` or `V`).
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_mmvq_qkv_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        device: usize,
        mmvq_table: &MmvqNativeTable,
        promoted_kernels: Option<&PromotedKernelMap>,
        warp_pack_allowed: bool,
        live_quant: Option<(usize, usize, DecodedQuantizeQ8_1)>,
        elided_quants_out: &mut Vec<ElidedQuantizeRule>,
        alt_q_scratch_ptr: &mut Option<u64>,
        flags: &GraphFusionFlags,
        ro_cache: &mut HashMap<usize, Vec<bool>>,
    ) -> Result<Option<(Vec<StagedStep>, usize, usize)>, RuntimeError> {
        if !flags.mmvq_qkv_fusion {
            return Ok(None);
        }
        let allow_quant_fuse = flags.quantize_mmvq_fusion;
        let start_idx = topo[pos];
        let mut cur = pos;

        let mut q0_opt: Option<(usize, DecodedQuantizeQ8_1)> = None;
        if allow_quant_fuse {
            if let Some(q0) = decode_ggml_quantize_q8_1_node(&self.nodes[start_idx]) {
                if q0.ne00 <= MAX_FUSED_QUANTIZE_NCOLS {
                    if cur + 1 >= topo.len() || topo[cur + 1] != start_idx + 1 {
                        return Ok(None);
                    }
                    q0_opt = Some((start_idx, q0));
                    cur += 1;
                }
            }
        }

        let q_idx = topo[cur];
        let Some((h0, parsed0, dec0)) = decode_graph_node_mmvq(&self.nodes[q_idx]) else {
            return Ok(None);
        };
        if !dec0.is_simple_1d {
            return Ok(None);
        }
        if let Some((_, ref q0)) = q0_opt {
            if dec0.vy_ptr != q0.vy_ptr || dec0.ncols_x != q0.ne00 {
                return Ok(None);
            }
        }
        cur += 1;

        let mut rope_opt: Option<(usize, DecodedGgmlRope)> = None;
        if cur < topo.len() && topo[cur] == topo[cur - 1] + 1 {
            if let Some(rdec) = decode_ggml_rope_node(&self.nodes[topo[cur]]) {
                if rdec.x_ptr == dec0.dst_ptr && !rdec.has_set_rows {
                    rope_opt = Some((topo[cur], rdec));
                    cur += 1;
                }
            }
        }

        let mut q1_opt: Option<(usize, KernelHandle)> = None;
        let mut live_elided_q1: Option<ElidedQuantizeRule> = None;
        if let Some((_, ref q0)) = q0_opt {
            if cur < topo.len() && topo[cur] == topo[cur - 1] + 1 {
                if let Some(q1) = decode_ggml_quantize_q8_1_node(&self.nodes[topo[cur]]) {
                    if q1.same_operation(q0) {
                        q1_opt = Some((topo[cur], q1.orig_handle));
                        cur += 1;
                    }
                }
            }
        } else if allow_quant_fuse {
            if let Some((src_q_idx, prod_after_pos, ref qlive)) = live_quant {
                if cur < topo.len() && topo[cur] == topo[cur - 1] + 1 {
                    if let Some(q1) = decode_ggml_quantize_q8_1_node(&self.nodes[topo[cur]]) {
                        if self.is_redundant_live_quantize(
                            topo,
                            prod_after_pos,
                            qlive,
                            cur,
                            &q1,
                        ) {
                            live_elided_q1 = Some(ElidedQuantizeRule {
                                src_quant_idx: src_q_idx,
                                prod_after_pos,
                                dup_pos: cur,
                                dup_idx: topo[cur],
                                dup_handle: q1.orig_handle,
                                kind: ElidedQuantizeKind::DecodeQ8_1,
                            });
                            cur += 1;
                        }
                    }
                }
            }
        }

        if cur >= topo.len() || topo[cur] != topo[cur - 1] + 1 {
            return Ok(None);
        }
        let k_idx = topo[cur];
        let Some((h1, parsed1, dec1)) = decode_graph_node_mmvq(&self.nodes[k_idx]) else {
            return Ok(None);
        };
        if parsed1 != parsed0 {
            return Ok(None);
        }
        let orig_q_dst = dec0.dst_ptr;
        let q_raw_bytes = u64::from(dec0.nrows_dst).saturating_mul(4);
        let q_raw_iv = ByteInterval::from_base_len(orig_q_dst, q_raw_bytes);
        let mut need_q_redirect = false;
        if !can_merge_mmvq_siblings(&[&dec0, &dec1]) {
            let can_try_redirect = rope_opt.as_ref().is_some_and(|(_, rdec)| {
                !rdec.has_set_rows
                    && rdec.x_ptr == orig_q_dst
                    && q_raw_bytes <= ALT_Q_SCRATCH_BYTES as u64
                    && !ByteInterval::from_base_len(rdec.dst_ptr, rdec.dst_bytes_1d)
                        .overlaps(q_raw_iv)
            });
            if !can_try_redirect {
                return Ok(None);
            }
            let mut probe0 = dec0.clone();
            probe0.dst_ptr = SYNTHETIC_TRANSIENT_BASE;
            if !can_merge_mmvq_siblings(&[&probe0, &dec1]) {
                return Ok(None);
            }
            need_q_redirect = true;
        }
        cur += 1;

        let mut count = 2usize;
        let mut v_idx = 0usize;
        let mut h2_opt = KernelHandle(0);
        let mut dec2_opt: Option<DecodedGgmlMmvqLaunch> = None;
        let mut q2_opt: Option<(usize, KernelHandle)> = None;
        let mut live_elided_q2: Option<ElidedQuantizeRule> = None;
        {
            let mut try_cur = cur;
            let mut q2_cand: Option<(usize, KernelHandle)> = None;
            let mut lq2_cand: Option<ElidedQuantizeRule> = None;
            if let Some((_, ref q0)) = q0_opt {
                if try_cur < topo.len() && topo[try_cur] == topo[try_cur - 1] + 1 {
                    if let Some(q2) = decode_ggml_quantize_q8_1_node(&self.nodes[topo[try_cur]]) {
                        if q2.same_operation(q0) {
                            q2_cand = Some((topo[try_cur], q2.orig_handle));
                            try_cur += 1;
                        }
                    }
                }
            } else if allow_quant_fuse {
                if let Some((src_q_idx, prod_after_pos, ref qlive)) = live_quant {
                    if try_cur < topo.len() && topo[try_cur] == topo[try_cur - 1] + 1 {
                        if let Some(q2) =
                            decode_ggml_quantize_q8_1_node(&self.nodes[topo[try_cur]])
                        {
                            if self.is_redundant_live_quantize(
                                topo,
                                prod_after_pos,
                                qlive,
                                try_cur,
                                &q2,
                            ) {
                                lq2_cand = Some(ElidedQuantizeRule {
                                    src_quant_idx: src_q_idx,
                                    prod_after_pos,
                                    dup_pos: try_cur,
                                    dup_idx: topo[try_cur],
                                    dup_handle: q2.orig_handle,
                                    kind: ElidedQuantizeKind::DecodeQ8_1,
                                });
                                try_cur += 1;
                            }
                        }
                    }
                }
            }
            if try_cur < topo.len() && topo[try_cur] == topo[try_cur - 1] + 1 {
                if let Some((h2, parsed2, dec2)) =
                    decode_graph_node_mmvq(&self.nodes[topo[try_cur]])
                {
                    if parsed2 == parsed0 {
                        let mut merged3 = !need_q_redirect
                            && can_merge_mmvq_siblings(&[&dec0, &dec1, &dec2]);
                        let mut redir3 = false;
                        if !merged3 {
                            let can_redir = rope_opt.as_ref().is_some_and(|(_, rdec)| {
                                !rdec.has_set_rows
                                    && rdec.x_ptr == orig_q_dst
                                    && q_raw_bytes <= ALT_Q_SCRATCH_BYTES as u64
                                    && !ByteInterval::from_base_len(
                                        rdec.dst_ptr,
                                        rdec.dst_bytes_1d,
                                    )
                                    .overlaps(q_raw_iv)
                            });
                            if can_redir {
                                let mut probe0 = dec0.clone();
                                probe0.dst_ptr = SYNTHETIC_TRANSIENT_BASE;
                                if can_merge_mmvq_siblings(&[&probe0, &dec1, &dec2]) {
                                    merged3 = true;
                                    redir3 = true;
                                }
                            }
                        }
                        if merged3 {
                            if redir3 {
                                need_q_redirect = true;
                            }
                            count = 3;
                            v_idx = topo[try_cur];
                            h2_opt = h2;
                            dec2_opt = Some(dec2);
                            q2_opt = q2_cand;
                            live_elided_q2 = lq2_cand;
                            cur = try_cur + 1;
                        }
                    }
                }
            }
        }

        let end_idx = topo[cur - 1];
        if !self.is_linear_span(start_idx, end_idx) {
            return Ok(None);
        }

        let Some(total_rows) = dec0
            .nrows_dst
            .checked_add(dec1.nrows_dst)
            .and_then(|r| r.checked_add(dec2_opt.as_ref().map_or(0, |d| d.nrows_dst)))
        else {
            return Ok(None);
        };

        let mut dec0_eff = dec0;
        let mut q_dst_override: Option<(u64, usize)> = None;
        let mut rope_arg0_override: Option<(u64, u64)> = None;
        if need_q_redirect {
            let mut overwritten = [ByteInterval::from_base_len(0, 0); 2];
            let mut n_ov = 0usize;
            overwritten[n_ov] = ByteInterval::from_base_len(
                dec1.dst_ptr,
                u64::from(dec1.nrows_dst).saturating_mul(4),
            );
            n_ov += 1;
            if let Some(ref d2) = dec2_opt {
                overwritten[n_ov] = ByteInterval::from_base_len(
                    d2.dst_ptr,
                    u64::from(d2.nrows_dst).saturating_mul(4),
                );
                n_ov += 1;
            }
            if !self.is_f32_temp_dead_after(topo, cur, q_raw_iv, &overwritten[..n_ov]) {
                return Ok(None);
            }
            let alt_q = match *alt_q_scratch_ptr {
                Some(p) => p,
                None => {
                    let p = memory.alloc(backend, device, ALT_Q_SCRATCH_BYTES, 256)?;
                    *alt_q_scratch_ptr = Some(p);
                    p
                }
            };
            dec0_eff.dst_ptr = alt_q;
            let ok_redir = match dec2_opt.as_ref() {
                Some(d2) => can_merge_mmvq_siblings(&[&dec0_eff, &dec1, d2]),
                None => can_merge_mmvq_siblings(&[&dec0_eff, &dec1]),
            };
            if !ok_redir {
                return Ok(None);
            }
            if let Some((_, ref mut rdec)) = rope_opt {
                rdec.x_ptr = alt_q;
            }
            q_dst_override = Some((alt_q, cur));
            rope_arg0_override = Some((orig_q_dst, alt_q));
        }

        let mut fused_x_src: Option<u64> = None;
        let mut fused_quant_recipe: Option<FusedQkvQuantizeRecipe> = None;
        if let Some((q0_idx, ref q0)) = q0_opt {
            if total_rows > MAX_FUSED_QUANTIZE_ROWS
                || q0.ne00 > MAX_FUSED_QUANTIZE_NCOLS
                || !validate_qkv_quantize_no_alias(
                    q0,
                    &dec0_eff,
                    &dec1,
                    dec2_opt.as_ref(),
                    rope_opt.as_ref().map(|(_, r)| r),
                )
                || !self.is_vy_dead_after(topo, cur, q0.vy_ptr, q0.vy_written_bytes())
            {
                return Ok(None);
            }
            let mut quant_nodes = Vec::with_capacity(3);
            quant_nodes.push((q0_idx, q0.orig_handle));
            if let Some(q1) = q1_opt {
                quant_nodes.push(q1);
            }
            if let Some(q2) = q2_opt {
                quant_nodes.push(q2);
            }
            fused_x_src = Some(q0.x_ptr);
            fused_quant_recipe = Some(FusedQkvQuantizeRecipe {
                quant_nodes,
                after_pos: cur,
            });
        }

        if let Some((_, ref rdec)) = rope_opt {
            let kv_access = mmvq_kv_tail_access_profile(
                &dec1,
                dec2_opt.as_ref(),
                fused_x_src,
                dec0_eff.vy_ptr,
            );
            let rope_access = rdec.access_profile(memory);
            if rope_access.unknown || rope_access.conflicts_with(&kv_access) {
                return Ok(None);
            }
        }

        let merged_width = MmvqWaveWidth::select_for_shape(dec0_eff.ncols_x, total_rows);
        if fused_x_src.is_some() && merged_width != MmvqWaveWidth::W64 {
            return Ok(None);
        }
        let Some(entry) = mmvq_table.qkv3.get(&(merged_width, dec0_eff.qtype)) else {
            return Ok(None);
        };
        if let Some(eq1) = live_elided_q1 {
            elided_quants_out.push(eq1);
        }
        if let Some(eq2) = live_elided_q2 {
            elided_quants_out.push(eq2);
        }
        let mut ka = pack_ggml_mmvq_qkv3_kernargs(&dec0_eff, &dec1, dec2_opt.as_ref());
        let qkv_smem = if let Some(x_ptr) = fused_x_src {
            ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
            ka[108..112].copy_from_slice(&1u32.to_le_bytes());
            dyn_lds_vy_bytes(merged_width, dec0_eff.ncols_x)
        } else {
            0
        };
        let access =
            mmvq_qkv_access_profile_with_src(&dec0_eff, &dec1, dec2_opt.as_ref(), fused_x_src);

        let mut emitted = Vec::with_capacity(2);
        emitted.push(StagedStep::Kernel {
            kernel_handle: entry.handle,
            metadata: entry.metadata.clone(),
            grid_dim: [merged_width.grid_x_for_rows(total_rows), 1, 1],
            block_dim: [merged_width.threads(), 1, 1],
            shared_mem: qkv_smem,
            kernarg_bytes: ka.to_vec(),
            access,
            recipe: Box::new(PacketRecipeKind::NativeMmvqQkv {
                node_indices: [q_idx, k_idx, v_idx],
                count,
                orig_handles: [h0, h1, h2_opt],
                parsed: parsed0,
                width: merged_width,
                native_meta: entry.metadata.clone(),
                fused_quantize: fused_quant_recipe,
                interleaved_rope_idx: rope_opt.as_ref().map(|(ri, _)| *ri),
                q_dst_override,
            }),
        });
        if let Some((rope_idx, ref rdec_q)) = rope_opt {
            if let Some(fused_rk) = self.try_fuse_rope_tail_after_qkv(
                topo,
                cur,
                end_idx,
                rope_idx,
                rdec_q,
                rope_arg0_override,
                mmvq_table,
                memory,
                flags,
            ) {
                emitted.push(fused_rk);
                cur += 2;
            } else {
                emitted.push(self.stage_regular_kernel_node_ext(
                    rope_idx,
                    memory,
                    promoted_kernels,
                    warp_pack_allowed,
                    rope_arg0_override,
                    Some(ro_cache),
                )?);
            }
        }

        let consumed = cur - pos;
        let fused_eliminated = consumed.saturating_sub(emitted.len());
        Ok(Some((emitted, consumed, fused_eliminated)))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_fuse_rope_tail_after_qkv(
        &self,
        topo: &[usize],
        cur: usize,
        qkv_end_idx: usize,
        q_rope_idx: usize,
        rdec_q: &DecodedGgmlRope,
        q_src_override: Option<(u64, u64)>,
        mmvq_table: &MmvqNativeTable,
        memory: &MemoryPool,
        flags: &GraphFusionFlags,
    ) -> Option<StagedStep> {
        if !flags.rope_qk_set_rows_fusion || cur + 1 >= topo.len() {
            return None;
        }
        let n_a = topo[cur];
        let n_b = topo[cur + 1];
        if n_a != qkv_end_idx + 1 || n_b != n_a + 1 || !self.is_linear_span(qkv_end_idx, n_b) {
            return None;
        }
        let (k_rope_idx, v_set_idx, rdec_k, vdec) =
            if let (Some(rk), Some(vs)) = (
                decode_ggml_rope_node(&self.nodes[n_a]),
                decode_ggml_set_rows_node(&self.nodes[n_b]),
            ) {
                (n_a, n_b, rk, vs)
            } else if let (Some(vs), Some(rk)) = (
                decode_ggml_set_rows_node(&self.nodes[n_a]),
                decode_ggml_rope_node(&self.nodes[n_b]),
            ) {
                (n_b, n_a, rk, vs)
            } else {
                return None;
            };
        let (grid, block, ka, access) = build_rope_qk_set_rows_v_step(
            rdec_q,
            &rdec_k,
            &vdec,
            q_src_override.map(|(_, alt)| alt),
            memory,
        )?;
        let entry = &mmvq_table.rope_qk_set_rows_v;
        Some(StagedStep::Kernel {
            kernel_handle: entry.handle,
            metadata: entry.metadata.clone(),
            grid_dim: grid,
            block_dim: block,
            shared_mem: 0,
            kernarg_bytes: ka.to_vec(),
            access,
            recipe: Box::new(PacketRecipeKind::NativeRopeQkSetRowsV {
                q_rope_idx,
                q_rope_orig_handle: rdec_q.orig_handle,
                k_rope_idx,
                k_rope_orig_handle: rdec_k.orig_handle,
                v_set_idx,
                v_set_orig_handle: vdec.orig_handle,
                q_src_override,
                native_meta: entry.metadata.clone(),
            }),
        })
    }

    fn try_fuse_rope_qk_set_rows_v_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        memory: &MemoryPool,
        flags: &GraphFusionFlags,
    ) -> Option<(StagedStep, usize)> {
        if !flags.rope_qk_set_rows_fusion || pos + 2 >= topo.len() {
            return None;
        }
        let q_idx = topo[pos];
        let n_a = topo[pos + 1];
        let n_b = topo[pos + 2];
        if n_a != q_idx + 1 || n_b != n_a + 1 || !self.is_linear_span(q_idx, n_b) {
            return None;
        }
        let rdec_q = decode_ggml_rope_node(&self.nodes[q_idx])?;
        let (k_rope_idx, v_set_idx, rdec_k, vdec) =
            if let (Some(rk), Some(vs)) = (
                decode_ggml_rope_node(&self.nodes[n_a]),
                decode_ggml_set_rows_node(&self.nodes[n_b]),
            ) {
                (n_a, n_b, rk, vs)
            } else if let (Some(vs), Some(rk)) = (
                decode_ggml_set_rows_node(&self.nodes[n_a]),
                decode_ggml_rope_node(&self.nodes[n_b]),
            ) {
                (n_b, n_a, rk, vs)
            } else {
                return None;
            };
        let (grid, block, ka, access) =
            build_rope_qk_set_rows_v_step(&rdec_q, &rdec_k, &vdec, None, memory)?;
        let entry = &mmvq_table.rope_qk_set_rows_v;
        Some((
            StagedStep::Kernel {
                kernel_handle: entry.handle,
                metadata: entry.metadata.clone(),
                grid_dim: grid,
                block_dim: block,
                shared_mem: 0,
                kernarg_bytes: ka.to_vec(),
                access,
                recipe: Box::new(PacketRecipeKind::NativeRopeQkSetRowsV {
                    q_rope_idx: q_idx,
                    q_rope_orig_handle: rdec_q.orig_handle,
                    k_rope_idx,
                    k_rope_orig_handle: rdec_k.orig_handle,
                    v_set_idx,
                    v_set_orig_handle: vdec.orig_handle,
                    q_src_override: None,
                    native_meta: entry.metadata.clone(),
                }),
            },
            3,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_fuse_mmvq_glu_quantize_q8_1_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        device: usize,
        alt_vy_scratch_ptr: &mut Option<u64>,
        flags: &GraphFusionFlags,
    ) -> Result<StagedFattnCombineMatch, RuntimeError> {
        if !flags.quantize_mmvq_fusion {
            return Ok(None);
        }
        let m_idx = topo[pos];
        if pos + 1 >= topo.len() || topo[pos + 1] != m_idx + 1 {
            return Ok(None);
        }
        let q_idx = topo[pos + 1];
        if !self.is_linear_span(m_idx, q_idx) {
            return Ok(None);
        }
        let Some((orig_h, parsed_mmvq, dec)) = decode_graph_node_mmvq(&self.nodes[m_idx]) else {
            return Ok(None);
        };
        let Some(q0) = decode_ggml_quantize_q8_1_node(&self.nodes[q_idx]) else {
            return Ok(None);
        };
        if !validate_mmvq_glu_quantize_pair(&dec, &q0) {
            return Ok(None);
        }
        let dst_iv = ByteInterval::from_base_len(dec.dst_ptr, u64::from(dec.nrows_dst).saturating_mul(4));
        let skip_dst_f32 = self.is_f32_temp_dead_after(topo, pos + 2, dst_iv, &[]);
        let entry = &mmvq_table.mmvq_glu_q8_1;
        if !mmvq_glu_vy_aliases_inputs(&dec, &q0) {
            let ka = pack_ggml_mmvq_glu_q8_1_kernargs(
                dec.vx_ptr,
                dec.vy_ptr,
                dec.gate_ptr,
                if skip_dst_f32 { 0 } else { dec.dst_ptr },
                q0.vy_ptr,
                dec.ncols_x,
                dec.stride_row_x,
                dec.nrows_dst,
                dec.glu_op,
                dec.glu_limit,
                q0.ne0 as u32,
            );
            let access = mmvq_glu_q8_1_access_profile(&dec, &q0, None, skip_dst_f32);
            return Ok(Some((
                vec![StagedStep::Kernel {
                    kernel_handle: entry.handle,
                    metadata: entry.metadata.clone(),
                    grid_dim: [dec.nrows_dst / 32, 1, 1],
                    block_dim: [amda_compiler::GGML_MMVQ_GLU_Q8_1_THREADS, 1, 1],
                    shared_mem: 0,
                    kernarg_bytes: ka.to_vec(),
                    access,
                    recipe: Box::new(PacketRecipeKind::NativeMmvqGluQ8_1 {
                        mmvq_idx: m_idx,
                        mmvq_orig_handle: orig_h,
                        parsed: parsed_mmvq,
                        quant_idx: q_idx,
                        quant_orig_handle: q0.orig_handle,
                        native_meta: entry.metadata.clone(),
                        vy_override: None,
                        dst_dead_after_pos: pos + 2,
                    }),
                }],
                2,
                1,
                Some((q_idx, pos + 2, q0)),
            )));
        }

        if pos + 2 >= topo.len()
            || topo[pos + 2] != q_idx + 1
            || !self.is_linear_span(m_idx, q_idx + 1)
            || q0.vy_written_bytes() > ALT_VY_SCRATCH_BYTES as u64
        {
            return Ok(None);
        }
        let d_idx = topo[pos + 2];
        let Some((down_orig_h, down_parsed, down_dec)) = decode_graph_node_mmvq(&self.nodes[d_idx]) else {
            return Ok(None);
        };
        if down_dec.grid_dim[1] != 1
            || down_dec.grid_dim[2] != 1
            || down_dec.vy_ptr != q0.vy_ptr
            || down_dec.ncols_x != q0.ne00
            || !self.is_vy_dead_after(topo, pos + 3, q0.vy_ptr, q0.vy_written_bytes())
        {
            return Ok(None);
        }
        let Some(down_entry) = mmvq_table.single.get(&(down_dec.width, down_dec.qtype)) else {
            return Ok(None);
        };
        let alt_ptr = match *alt_vy_scratch_ptr {
            Some(p) => p,
            None => {
                let p = memory.alloc(backend, device, ALT_VY_SCRATCH_BYTES, 256)?;
                if let Err(e) = backend.copy_htod(device, p, &[0u8; ALT_VY_SCRATCH_BYTES]) {
                    let _ = memory.free(backend, device, p);
                    return Err(e.into());
                }
                *alt_vy_scratch_ptr = Some(p);
                p
            }
        };
        let glu_ka = pack_ggml_mmvq_glu_q8_1_kernargs(
            dec.vx_ptr,
            dec.vy_ptr,
            dec.gate_ptr,
            if skip_dst_f32 { 0 } else { dec.dst_ptr },
            alt_ptr,
            dec.ncols_x,
            dec.stride_row_x,
            dec.nrows_dst,
            dec.glu_op,
            dec.glu_limit,
            q0.ne0 as u32,
        );
        let glu_access = mmvq_glu_q8_1_access_profile(&dec, &q0, Some(alt_ptr), skip_dst_f32);
        let mut down_dec_alt = down_dec;
        down_dec_alt.vy_ptr = alt_ptr;
        let mut down_ka = down_dec_alt.kernarg;
        down_ka[8..16].copy_from_slice(&alt_ptr.to_le_bytes());
        let down_access = mmvq_1d_access_profile_with_src(&down_dec_alt, None);
        Ok(Some((
            vec![
                StagedStep::Kernel {
                    kernel_handle: entry.handle,
                    metadata: entry.metadata.clone(),
                    grid_dim: [dec.nrows_dst / 32, 1, 1],
                    block_dim: [amda_compiler::GGML_MMVQ_GLU_Q8_1_THREADS, 1, 1],
                    shared_mem: 0,
                    kernarg_bytes: glu_ka.to_vec(),
                    access: glu_access,
                    recipe: Box::new(PacketRecipeKind::NativeMmvqGluQ8_1 {
                        mmvq_idx: m_idx,
                        mmvq_orig_handle: orig_h,
                        parsed: parsed_mmvq,
                        quant_idx: q_idx,
                        quant_orig_handle: q0.orig_handle,
                        native_meta: entry.metadata.clone(),
                        vy_override: Some(alt_ptr),
                        dst_dead_after_pos: pos + 2,
                    }),
                },
                StagedStep::Kernel {
                    kernel_handle: down_entry.handle,
                    metadata: down_entry.metadata.clone(),
                    grid_dim: down_dec_alt.grid_dim,
                    block_dim: down_dec_alt.block_dim,
                    shared_mem: 0,
                    kernarg_bytes: down_ka.to_vec(),
                    access: down_access,
                    recipe: Box::new(PacketRecipeKind::NativeMmvqSingle {
                        node_idx: d_idx,
                        orig_handle: down_orig_h,
                        parsed: down_parsed,
                        width: down_dec_alt.width,
                        native_meta: down_entry.metadata.clone(),
                        fused_quantize: None,
                        vy_override: Some((alt_ptr, q_idx, q0.orig_handle, pos + 3)),
                    }),
                },
            ],
            3,
            1,
            None,
        )))
    }

    /// Replaces a single `e1d0e16+` `rms_norm_f32<..., block_q8_1>` 1D node directly with native
    /// `amda_ggml_rms_norm_q8_1` (`dst_f32_ptr = rms.dst_ptr`, `vy_q8_1_ptr = rms.convert_q8_1_ptr`).
    fn try_replace_rms_norm_q8_1_direct_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        flags: &GraphFusionFlags,
    ) -> Option<StagedStep> {
        if !flags.quantize_mmvq_fusion {
            return None;
        }
        let r_idx = topo[pos];
        let rms = decode_ggml_rms_norm_f32_node(&self.nodes[r_idx])?;
        if rms.convert_q8_1_ptr == 0 || !validate_rms_norm_q8_1_direct(&rms) {
            return None;
        }
        let entry = &mmvq_table.rms_norm_q8_1;
        let ka = pack_ggml_rms_norm_q8_1_kernargs(
            rms.x_ptr,
            rms.mul_ptr,
            rms.add_ptr,
            rms.dst_ptr,
            rms.convert_q8_1_ptr,
            rms.ncols,
            rms.ncols,
            rms.eps,
            rms.scale_out,
        );
        let access = rms_norm_q8_1_direct_access_profile(&rms);
        Some(StagedStep::Kernel {
            kernel_handle: entry.handle,
            metadata: entry.metadata.clone(),
            grid_dim: [1, 1, 1],
            block_dim: [amda_compiler::q4_gemv::GGML_RMS_NORM_Q8_1_THREADS, 1, 1],
            shared_mem: 0,
            kernarg_bytes: ka.to_vec(),
            access,
            recipe: Box::new(PacketRecipeKind::NativeRmsNormQ8_1Direct {
                rms_idx: r_idx,
                rms_orig_handle: rms.orig_handle,
                native_meta: entry.metadata.clone(),
            }),
        })
    }

    /// Fuses a 1D `rms_norm_f32` launch immediately followed by `quantize_q8_1` into a single
    /// `1,024`-thread `amda_ggml_rms_norm_q8_1` dispatch producing both `dst_f32` and `vy_q8_1`.
    fn try_fuse_rms_norm_quantize_q8_1_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        flags: &GraphFusionFlags,
    ) -> Option<(StagedStep, usize, usize, DecodedQuantizeQ8_1)> {
        if !flags.quantize_mmvq_fusion {
            return None;
        }
        let r_idx = topo[pos];
        if pos + 1 >= topo.len() || topo[pos + 1] != r_idx + 1 {
            return None;
        }
        let q_idx = topo[pos + 1];
        if !self.is_linear_span(r_idx, q_idx) {
            return None;
        }
        let rms = decode_ggml_rms_norm_f32_node(&self.nodes[r_idx])?;
        if rms.convert_q8_1_ptr != 0 {
            return None;
        }
        let q0 = decode_ggml_quantize_q8_1_node(&self.nodes[q_idx])?;
        if !validate_rms_norm_quantize_pair(&rms, &q0) {
            return None;
        }
        let entry = &mmvq_table.rms_norm_q8_1;
        let ka = pack_ggml_rms_norm_q8_1_kernargs(
            rms.x_ptr,
            rms.mul_ptr,
            rms.add_ptr,
            rms.dst_ptr,
            q0.vy_ptr,
            rms.ncols,
            q0.ne0 as u32,
            rms.eps,
            rms.scale_out,
        );
        let access = rms_norm_q8_1_access_profile(&rms, &q0);
        Some((
            StagedStep::Kernel {
                kernel_handle: entry.handle,
                metadata: entry.metadata.clone(),
                grid_dim: [1, 1, 1],
                block_dim: [amda_compiler::q4_gemv::GGML_RMS_NORM_Q8_1_THREADS, 1, 1],
                shared_mem: 0,
                kernarg_bytes: ka.to_vec(),
                access,
                recipe: Box::new(PacketRecipeKind::NativeRmsNormQ8_1 {
                    rms_idx: r_idx,
                    rms_orig_handle: rms.orig_handle,
                    quant_idx: q_idx,
                    quant_orig_handle: q0.orig_handle,
                    native_meta: entry.metadata.clone(),
                }),
            },
            2,
            q_idx,
            q0,
        ))
    }

    /// Fuses a 1D `flash_attn_combine_results<D>` launch immediately followed by `quantize_q8_1`
    /// into a multi-CU (`grid = [n_heads, 1, 1]`, `block = [128, 1, 1]`) `amda_ggml_fattn_combine_q8_1`
    /// dispatch. When `vkq_parts_ptr` aliases `vy_q8_1_ptr` in `ggml`'s VMM pool and the following
    /// `Wo` `mmvq` projection is the sole consumer of `vy_q8_1_ptr`, redirects both to a dedicated
    /// `16 KiB` scratch VRAM buffer so all `n_heads` CUs execute concurrently without aliasing.
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_fattn_combine_quantize_q8_1_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        device: usize,
        alt_vy_scratch_ptr: &mut Option<u64>,
        flags: &GraphFusionFlags,
    ) -> Result<StagedFattnCombineMatch, RuntimeError> {
        if !flags.quantize_mmvq_fusion {
            return Ok(None);
        }
        let fc_idx = topo[pos];
        if pos + 1 >= topo.len() || topo[pos + 1] != fc_idx + 1 {
            return Ok(None);
        }
        let q_idx = topo[pos + 1];
        if !self.is_linear_span(fc_idx, q_idx) {
            return Ok(None);
        }
        let Some(fc) = decode_ggml_fattn_combine_node(&self.nodes[fc_idx]) else {
            return Ok(None);
        };
        let Some(q0) = decode_ggml_quantize_q8_1_node(&self.nodes[q_idx]) else {
            return Ok(None);
        };
        if !validate_fattn_combine_quantize_pair(&fc, &q0) {
            return Ok(None);
        }
        let entry = &mmvq_table.fattn_combine_q8_1;
        if !fattn_combine_vy_aliases_inputs(&fc, &q0) {
            let ka = pack_ggml_fattn_combine_q8_1_kernargs(
                fc.vkq_parts_ptr,
                fc.vkq_meta_ptr,
                fc.dst_ptr,
                q0.vy_ptr,
                fc.d_head,
                fc.n_heads,
                fc.parallel_blocks,
                q0.ne0 as u32,
            );
            let access = fattn_combine_q8_1_access_profile(&fc, &q0, None);
            return Ok(Some((
                vec![StagedStep::Kernel {
                    kernel_handle: entry.handle,
                    metadata: entry.metadata.clone(),
                    grid_dim: [fc.n_heads, 1, 1],
                    block_dim: [amda_compiler::q4_gemv::GGML_FATTN_COMBINE_Q8_1_THREADS, 1, 1],
                    shared_mem: 0,
                    kernarg_bytes: ka.to_vec(),
                    access,
                    recipe: Box::new(PacketRecipeKind::NativeFattnCombineQ8_1 {
                        fc_idx,
                        fc_orig_handle: fc.orig_handle,
                        quant_idx: q_idx,
                        quant_orig_handle: q0.orig_handle,
                        native_meta: entry.metadata.clone(),
                        vy_override: None,
                    }),
                }],
                2,
                1,
                Some((q_idx, pos + 2, q0)),
            )));
        }

        // `vy_q8_1` aliases `vkq_parts`/`vkq_meta`: redirect `(fattn_combine_q8_1 -> Wo)` through
        // `alt_vy_scratch_ptr` when `Wo` at `pos + 2` is the sole live reader of `q0.vy_ptr`.
        if pos + 2 >= topo.len()
            || topo[pos + 2] != q_idx + 1
            || !self.is_linear_span(fc_idx, q_idx + 1)
            || q0.vy_written_bytes() > ALT_VY_SCRATCH_BYTES as u64
        {
            return Ok(None);
        }
        let m_idx = topo[pos + 2];
        let Some((wo_orig_h, wo_parsed, wo_dec)) = decode_graph_node_mmvq(&self.nodes[m_idx])
        else {
            return Ok(None);
        };
        if !validate_fattn_wo_alt_vy_redirect(&fc, &q0, &wo_dec)
            || !self.is_vy_dead_after(topo, pos + 3, q0.vy_ptr, q0.vy_written_bytes())
        {
            return Ok(None);
        }
        let Some(wo_entry) = mmvq_table.single.get(&(wo_dec.width, wo_dec.qtype)) else {
            return Ok(None);
        };
        let alt_ptr = match *alt_vy_scratch_ptr {
            Some(p) => p,
            None => {
                let p = memory.alloc(backend, device, ALT_VY_SCRATCH_BYTES, 256)?;
                if let Err(e) = backend.copy_htod(device, p, &[0u8; ALT_VY_SCRATCH_BYTES]) {
                    let _ = memory.free(backend, device, p);
                    return Err(e.into());
                }
                *alt_vy_scratch_ptr = Some(p);
                p
            }
        };

        let fc_ka = pack_ggml_fattn_combine_q8_1_kernargs(
            fc.vkq_parts_ptr,
            fc.vkq_meta_ptr,
            fc.dst_ptr,
            alt_ptr,
            fc.d_head,
            fc.n_heads,
            fc.parallel_blocks,
            q0.ne0 as u32,
        );
        let fc_access = fattn_combine_q8_1_access_profile(&fc, &q0, Some(alt_ptr));

        let mut wo_dec_alt = wo_dec;
        wo_dec_alt.vy_ptr = alt_ptr;
        wo_dec_alt.kernarg[8..16].copy_from_slice(&alt_ptr.to_le_bytes());
        let wo_access = mmvq_1d_access_profile(&wo_dec_alt);

        Ok(Some((
            vec![
                StagedStep::Kernel {
                    kernel_handle: entry.handle,
                    metadata: entry.metadata.clone(),
                    grid_dim: [fc.n_heads, 1, 1],
                    block_dim: [amda_compiler::q4_gemv::GGML_FATTN_COMBINE_Q8_1_THREADS, 1, 1],
                    shared_mem: 0,
                    kernarg_bytes: fc_ka.to_vec(),
                    access: fc_access,
                    recipe: Box::new(PacketRecipeKind::NativeFattnCombineQ8_1 {
                        fc_idx,
                        fc_orig_handle: fc.orig_handle,
                        quant_idx: q_idx,
                        quant_orig_handle: q0.orig_handle,
                        native_meta: entry.metadata.clone(),
                        vy_override: Some(alt_ptr),
                    }),
                },
                StagedStep::Kernel {
                    kernel_handle: wo_entry.handle,
                    metadata: wo_entry.metadata.clone(),
                    grid_dim: wo_dec_alt.grid_dim,
                    block_dim: wo_dec_alt.block_dim,
                    shared_mem: 0,
                    kernarg_bytes: wo_dec_alt.kernarg.to_vec(),
                    access: wo_access,
                    recipe: Box::new(PacketRecipeKind::NativeMmvqSingle {
                        node_idx: m_idx,
                        orig_handle: wo_orig_h,
                        parsed: wo_parsed,
                        width: wo_dec_alt.width,
                        native_meta: wo_entry.metadata.clone(),
                        fused_quantize: None,
                        vy_override: Some((alt_ptr, q_idx, q0.orig_handle, pos + 3)),
                    }),
                },
            ],
            3,
            1,
            None,
        )))
    }

    fn is_redundant_live_quantize(
        &self,
        topo: &[usize],
        prod_after_pos: usize,
        qlive: &DecodedQuantizeQ8_1,
        cand_pos: usize,
        qcand: &DecodedQuantizeQ8_1,
    ) -> bool {
        if prod_after_pos == 0
            || cand_pos < prod_after_pos
            || !qcand.same_operation(qlive)
            || !self.is_linear_span(topo[prod_after_pos - 1], topo[cand_pos])
        {
            return false;
        }
        let x_iv = qlive.x_interval();
        let vy_iv = qlive.vy_interval();
        for &nidx in &topo[prod_after_pos..cand_pos] {
            if node_may_clobber_intervals(&self.nodes[nidx], qlive, x_iv, vy_iv) {
                return false;
            }
        }
        true
    }

    fn is_redundant_live_quantize_mmq(
        &self,
        topo: &[usize],
        prod_after_pos: usize,
        qlive: &DecodedQuantizeMmq,
        cand_pos: usize,
        qcand: &DecodedQuantizeMmq,
    ) -> bool {
        if prod_after_pos == 0
            || cand_pos < prod_after_pos
            || !qcand.same_operation(qlive)
            || !self.is_linear_span(topo[prod_after_pos - 1], topo[cand_pos])
        {
            return false;
        }
        let x_iv = qlive.x_interval();
        let vy_iv = qlive.vy_interval();
        for &nidx in &topo[prod_after_pos..cand_pos] {
            if node_may_clobber_qmmq_intervals(&self.nodes[nidx], qlive, x_iv, vy_iv) {
                return false;
            }
        }
        true
    }

    /// Fuses `mul_mat_q(A) + [optional fixup] + [optional redundant quantize_mmq_q8_1] +
    /// mul_mat_q(B) + [optional fixup] + unary_gated_op_kernel(op_silu)` into a single native
    /// `amda_ggml_mmq_glu_t64x64_*` (`glu_op = 2`) dispatch when both `A.dst` and `B.dst` are dead
    /// afterwards.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn try_fuse_mmq_glu_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmq_table: &MmqNativeTable,
        live_qmmq: Option<&(usize, usize, DecodedQuantizeMmq)>,
        compute_units: u32,
        is_cdna: bool,
        flags: &GraphFusionFlags,
    ) -> Option<(
        StagedStep,
        usize,
        Option<ElidedQuantizeRule>,
        Option<ElidedMmqFixupRule>,
        Option<ElidedMmqFixupRule>,
    )> {
        if !flags.mmq_glu_fusion {
            return None;
        }
        let idx_a = topo[pos];
        let (handle_a, parsed_a, dec_a) =
            decode_graph_node_mmq(&self.nodes[idx_a], compute_units, is_cdna)?;
        if parsed_a.has_fusion || dec_a.nchannels_y != 1 || dec_a.nsamples_y != 1 {
            return None;
        }
        let mut cur = pos + 1;
        if cur >= topo.len() {
            return None;
        }
        let mut fixup_a_rule: Option<ElidedMmqFixupRule> = None;
        if dec_a.tmp_fixup_ptr != 0 {
            if let Some(fh) =
                match_mmq_fixup_node(&self.nodes[topo[cur]], dec_a.dst_ptr, dec_a.tmp_fixup_ptr)
            {
                fixup_a_rule = Some(ElidedMmqFixupRule {
                    mmq_idx: idx_a,
                    fixup_idx: topo[cur],
                    fixup_handle: fh,
                });
                cur += 1;
            }
        }
        if cur >= topo.len() {
            return None;
        }
        let mut dup_q_rule: Option<ElidedQuantizeRule> = None;
        let mut dup_q_match: Option<(usize, KernelHandle, usize)> = None;
        if flags.dup_quant_elision {
            if let Some(qcand) = decode_ggml_quantize_mmq_node(&self.nodes[topo[cur]]) {
                let (src_q_idx, prod_after_pos, qlive) = live_qmmq?;
                if !self.is_redundant_live_quantize_mmq(topo, *prod_after_pos, qlive, cur, &qcand)
                {
                    return None;
                }
                dup_q_rule = Some(ElidedQuantizeRule {
                    src_quant_idx: *src_q_idx,
                    prod_after_pos: *prod_after_pos,
                    dup_pos: cur,
                    dup_idx: topo[cur],
                    dup_handle: qcand.orig_handle,
                    kind: ElidedQuantizeKind::PrefillMmqQ8_1,
                });
                dup_q_match = Some((topo[cur], qcand.orig_handle, *prod_after_pos));
                cur += 1;
            }
        }
        if cur >= topo.len() {
            return None;
        }
        let idx_b = topo[cur];
        let (handle_b, parsed_b, dec_b) =
            decode_graph_node_mmq(&self.nodes[idx_b], compute_units, is_cdna)?;
        if parsed_b.has_fusion
            || parsed_b.qtype != parsed_a.qtype
            || dec_b.nchannels_y != 1
            || dec_b.nsamples_y != 1
            || dec_b.ncols_x != dec_a.ncols_x
            || dec_b.nrows_x != dec_a.nrows_x
            || dec_b.ncols_dst != dec_a.ncols_dst
            || dec_b.stride_row_x != dec_a.stride_row_x
            || dec_b.y_ptr != dec_a.y_ptr
            || dec_b.ncols_y != dec_a.ncols_y
            || dec_b.stride_col_dst != dec_a.stride_col_dst
            || dec_a.stride_col_dst != dec_a.nrows_x
            || dec_a.dst_ptr == dec_b.dst_ptr
        {
            return None;
        }
        cur += 1;
        if cur >= topo.len() {
            return None;
        }
        let mut fixup_b_rule: Option<ElidedMmqFixupRule> = None;
        if dec_b.tmp_fixup_ptr != 0 {
            if let Some(fh) =
                match_mmq_fixup_node(&self.nodes[topo[cur]], dec_b.dst_ptr, dec_b.tmp_fixup_ptr)
            {
                fixup_b_rule = Some(ElidedMmqFixupRule {
                    mmq_idx: idx_b,
                    fixup_idx: topo[cur],
                    fixup_handle: fh,
                });
                cur += 1;
            }
        }
        if cur >= topo.len() {
            return None;
        }
        let idx_s = topo[cur];
        let swiglu = decode_ggml_unary_gated_silu_node(&self.nodes[idx_s])?;
        if swiglu.n != u64::from(dec_a.nrows_x)
            || swiglu.k != u64::from(dec_a.nrows_x).saturating_mul(u64::from(dec_a.ncols_dst))
            || swiglu.o0 != swiglu.n
            || swiglu.o1 != swiglu.n
        {
            return None;
        }
        let (gate_dec, up_dec, a_is_gate) =
            if swiglu.x_ptr == dec_a.dst_ptr && swiglu.g_ptr == dec_b.dst_ptr {
                (&dec_a, &dec_b, true)
            } else if swiglu.x_ptr == dec_b.dst_ptr && swiglu.g_ptr == dec_a.dst_ptr {
                (&dec_b, &dec_a, false)
            } else {
                return None;
            };
        cur += 1;
        if !self.is_linear_span(topo[pos], topo[cur - 1]) {
            return None;
        }
        let ab_bytes = u64::from(dec_a.ncols_dst)
            .saturating_mul(u64::from(dec_a.stride_col_dst))
            .saturating_mul(4);
        let swiglu_iv = ByteInterval::from_base_len(swiglu.dst_ptr, ab_bytes);
        if dec_a.dst_ptr != swiglu.dst_ptr
            && !self.is_f32_temp_dead_after(
                topo,
                cur,
                ByteInterval::from_base_len(dec_a.dst_ptr, ab_bytes),
                &[swiglu_iv],
            )
        {
            return None;
        }
        if dec_b.dst_ptr != swiglu.dst_ptr
            && !self.is_f32_temp_dead_after(
                topo,
                cur,
                ByteInterval::from_base_len(dec_b.dst_ptr, ab_bytes),
                &[swiglu_iv],
            )
        {
            return None;
        }
        let entry = mmq_table
            .kernels
            .get(&(MmqTileVariant::GluT64x64, dec_a.qtype))?;
        let (glu_ka, grid_dim, glu_dec) =
            build_mmq_glu_kernargs_and_dec(gate_dec, up_dec, swiglu.dst_ptr);
        let access = mmq_access_profile(&glu_dec);
        let consumed = cur - pos;
        Some((
            StagedStep::Kernel {
                kernel_handle: entry.handle,
                metadata: entry.metadata.clone(),
                grid_dim,
                block_dim: [amda_compiler::GGML_MMQ_THREADS, 1, 1],
                shared_mem: 0,
                kernarg_bytes: glu_ka.to_vec(),
                access,
                recipe: Box::new(PacketRecipeKind::NativeMmqGlu {
                    node_a_idx: idx_a,
                    node_b_idx: idx_b,
                    swiglu_idx: idx_s,
                    handle_a,
                    handle_b,
                    swiglu_handle: swiglu.orig_handle,
                    parsed_a,
                    parsed_b,
                    a_is_gate,
                    dup_quant: dup_q_match,
                    src_quant_idx: dup_q_rule.map(|r| r.src_quant_idx),
                    fixup_a: fixup_a_rule.map(|r| (r.fixup_idx, r.fixup_handle)),
                    fixup_b: fixup_b_rule.map(|r| (r.fixup_idx, r.fixup_handle)),
                    dst_dead_after_pos: cur,
                    native_meta: entry.metadata.clone(),
                }),
            },
            consumed,
            dup_q_rule,
            fixup_a_rule,
            fixup_b_rule,
        ))
    }

    /// Fuses a 1D `quantize_q8_1(x_f32 -> vy_q8_1)` launch immediately followed by a single or
    /// GLU-fused `mul_mat_vec_q` launch into one native `amda_ggml_mmvq_*` dispatch (`flags = 1`)
    /// when `vy_q8_1` is dead after the `mmvq` node.
    fn try_fuse_quantize_mmvq_single_staged(
        &self,
        topo: &[usize],
        pos: usize,
        mmvq_table: &MmvqNativeTable,
        flags: &GraphFusionFlags,
    ) -> Option<(StagedStep, usize)> {
        if !flags.quantize_mmvq_fusion {
            return None;
        }
        let q_idx = topo[pos];
        if pos + 1 >= topo.len() || topo[pos + 1] != q_idx + 1 {
            return None;
        }
        let m_idx = topo[pos + 1];
        if !self.is_linear_span(q_idx, m_idx) {
            return None;
        }
        let q0 = decode_ggml_quantize_q8_1_node(&self.nodes[q_idx])?;
        let (orig_handle, parsed_mmvq, dec) = decode_graph_node_mmvq(&self.nodes[m_idx])?;
        if !validate_single_quantize_mmvq_pair(&q0, &dec)
            || !self.is_vy_dead_after(topo, pos + 2, q0.vy_ptr, q0.vy_written_bytes())
        {
            return None;
        }
        let entry = mmvq_table.single.get(&(dec.width, dec.qtype))?;
        if dec.width != MmvqWaveWidth::W64 {
            return None;
        }
        let mut ka = dec.kernarg;
        ka[8..16].copy_from_slice(&q0.x_ptr.to_le_bytes());
        ka[108..112].copy_from_slice(&1u32.to_le_bytes());
        let smem = dyn_lds_vy_bytes(dec.width, dec.ncols_x);
        let access = mmvq_1d_access_profile_with_src(&dec, Some(q0.x_ptr));
        Some((
            StagedStep::Kernel {
                kernel_handle: entry.handle,
                metadata: entry.metadata.clone(),
                grid_dim: dec.grid_dim,
                block_dim: dec.block_dim,
                shared_mem: smem,
                kernarg_bytes: ka.to_vec(),
                access,
                recipe: Box::new(PacketRecipeKind::NativeMmvqSingle {
                    node_idx: m_idx,
                    orig_handle,
                    parsed: parsed_mmvq,
                    width: dec.width,
                    native_meta: entry.metadata.clone(),
                    fused_quantize: Some((q_idx, q0.orig_handle, pos + 2)),
                    vy_override: None,
                }),
            },
            2,
        ))
    }

    fn stage_regular_kernel_node(
        &self,
        idx: usize,
        memory: &MemoryPool,
        promoted_kernels: Option<&PromotedKernelMap>,
        warp_pack_allowed: bool,
        ro_cache: Option<&mut HashMap<usize, Vec<bool>>>,
    ) -> Result<StagedStep, RuntimeError> {
        self.stage_regular_kernel_node_ext(
            idx,
            memory,
            promoted_kernels,
            warp_pack_allowed,
            None,
            ro_cache,
        )
    }

    fn stage_regular_kernel_node_ext(
        &self,
        idx: usize,
        memory: &MemoryPool,
        promoted_kernels: Option<&PromotedKernelMap>,
        warp_pack_allowed: bool,
        arg0_ptr_override: Option<(u64, u64)>,
        ro_cache: Option<&mut HashMap<usize, Vec<bool>>>,
    ) -> Result<StagedStep, RuntimeError> {
        let GraphNode::KernelLaunch {
            kernel_handle,
            warp_packed,
            metadata,
            ir_kernel,
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            raw_args,
            ..
        } = &self.nodes[idx]
        else {
            return Err(RuntimeError::InvalidArgument(
                "expected KernelLaunch graph node".to_owned(),
            ));
        };
        let (base_handle, wp_cand, active_meta, mut active_ka);
        if let Some((prom_handle, prom_wp, prom_meta)) =
            promoted_kernels.and_then(|m| m.get(kernel_handle))
        {
            base_handle = *prom_handle;
            wp_cand = *prom_wp;
            active_meta = prom_meta.clone();
            active_ka =
                repack_kernargs_if_needed(metadata, prom_meta, kernarg_bytes, raw_args.as_deref())?;
        } else {
            base_handle = *kernel_handle;
            wp_cand = *warp_packed;
            active_meta = metadata.clone();
            active_ka = kernarg_bytes.clone();
        }
        if let Some((expected_orig, new_ptr)) = arg0_ptr_override {
            let Some(a0) = active_meta.args.first().filter(|a| a.size == 8) else {
                return Err(RuntimeError::InvalidArgument(
                    "arg0_ptr_override target lacks 8-byte arg 0".to_owned(),
                ));
            };
            let off = a0.offset as usize;
            if read_ka_u64(&active_ka, off) != Some(expected_orig) {
                return Err(RuntimeError::InvalidArgument(
                    "arg0_ptr_override original pointer mismatch".to_owned(),
                ));
            }
            active_ka[off..off + 8].copy_from_slice(&new_ptr.to_le_bytes());
        }
        let (final_handle, final_grid, final_block, packed_fixed) = apply_graph_warp_pack(
            warp_pack_allowed,
            base_handle,
            wp_cand,
            *grid_dim,
            *block_dim,
            *shared_mem,
        );
        let access = compute_node_kernel_access(
            memory,
            &active_meta,
            ir_kernel.as_deref(),
            final_grid,
            final_block,
            &active_ka,
            ro_cache,
        );
        // Keep base metadata in the recipe. A later update may disable packing.
        let mut packet_meta = active_meta.clone();
        if let Some(fixed) = packed_fixed {
            packet_meta.group_segment_fixed_size = fixed;
        }
        Ok(StagedStep::Kernel {
            kernel_handle: final_handle,
            metadata: packet_meta,
            grid_dim: final_grid,
            block_dim: final_block,
            shared_mem: *shared_mem,
            kernarg_bytes: active_ka,
            access,
            recipe: Box::new(PacketRecipeKind::RegularKernel {
                node_idx: idx,
                orig_handle: *kernel_handle,
                dispatched_base_handle: base_handle,
                wp_candidate: wp_cand,
                active_meta,
                arg0_ptr_override,
            }),
        })
    }

    fn is_linear_span(&self, first_idx: usize, last_idx: usize) -> bool {
        if first_idx >= last_idx
            || self.edges.is_empty()
            || (!self.not_linear_chain && last_idx < self.nodes.len())
        {
            return true;
        }
        for &(src, dst) in &self.edges {
            if dst > first_idx && dst <= last_idx && src != dst - 1 {
                return false;
            }
            if src >= first_idx && src < last_idx && dst != src + 1 {
                return false;
            }
        }
        (first_idx..last_idx).all(|k| self.edges.contains(&(k, k + 1)))
    }

    fn is_vy_dead_after(
        &self,
        topo: &[usize],
        after_pos: usize,
        vy_ptr: u64,
        vy_written_bytes: u64,
    ) -> bool {
        let vy_iv = ByteInterval::from_base_len(vy_ptr, vy_written_bytes);
        let mut live = vec![vy_iv];
        let overlaps_live =
            |r: ByteInterval, live: &[ByteInterval]| live.iter().any(|iv| iv.overlaps(r));
        for &nidx in &topo[after_pos..] {
            let node = &self.nodes[nidx];
            if let Some(qm) = decode_ggml_quantize_mmq_node(node) {
                if overlaps_live(qm.x_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, qm.vy_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some((_, _, dec)) = decode_graph_node_mmq(node, 0, false) {
                let prof = mmq_access_profile(&dec);
                if prof.unknown || prof.reads.into_iter().any(|r| overlaps_live(r, &live)) {
                    return false;
                }
                for w in prof.writes {
                    live = Self::subtract_byte_interval(live, w);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(ug) = decode_ggml_unary_gated_silu_node(node) {
                if overlaps_live(ug.x_interval(), &live) || overlaps_live(ug.g_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, ug.dst_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(qn) = decode_ggml_quantize_q8_1_node(node) {
                if overlaps_live(qn.x_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, qn.vy_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some((_, _, dec)) = decode_graph_node_mmvq(node) {
                let prof = mmvq_1d_access_profile(&dec);
                if prof.unknown || prof.reads.into_iter().any(|r| overlaps_live(r, &live)) {
                    return false;
                }
                for w in prof.writes {
                    live = Self::subtract_byte_interval(live, w);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(rms) = decode_ggml_rms_norm_f32_multi_node(node) {
                if overlaps_live(rms.x_interval(), &live)
                    || rms.mul_interval().is_some_and(|m| overlaps_live(m, &live))
                    || rms.add_interval().is_some_and(|ad| overlaps_live(ad, &live))
                {
                    return false;
                }
                live = Self::subtract_byte_interval(live, rms.dst_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(bb) = decode_ggml_bin_bcast_f32_node(node) {
                if bb.src0_interval().is_some_and(|s0| overlaps_live(s0, &live))
                    || bb
                        .all_src1_intervals()
                        .into_iter()
                        .flatten()
                        .any(|s1| overlaps_live(s1, &live))
                {
                    return false;
                }
                if bb.dst_contiguous {
                    live = Self::subtract_byte_interval(live, bb.dst_interval());
                    if live.is_empty() {
                        return true;
                    }
                }
                continue;
            }
            if let Some(ft) = decode_ggml_fattn_tile_node(node) {
                if overlaps_live(ft.q_interval(), &live)
                    || ft.non_q_read_ptrs().into_iter().any(|p| {
                        p != 0 && live.iter().any(|iv| p >= iv.start && p < iv.end)
                    })
                {
                    return false;
                }
                if let Some(dst_iv) = ft.dst_write_interval() {
                    live = Self::subtract_byte_interval(live, dst_iv);
                }
                if let Some(meta_iv) = ft.dst_meta_write_interval() {
                    live = Self::subtract_byte_interval(live, meta_iv);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(fc) = decode_ggml_fattn_combine_node(node) {
                let parts_iv = ByteInterval::from_base_len(
                    fc.vkq_parts_ptr,
                    u64::from(fc.ncols)
                        .saturating_mul(u64::from(fc.parallel_blocks))
                        .saturating_mul(4),
                );
                let meta_iv = ByteInterval::from_base_len(
                    fc.vkq_meta_ptr,
                    u64::from(fc.n_heads)
                        .saturating_mul(u64::from(fc.parallel_blocks))
                        .saturating_mul(8),
                );
                if overlaps_live(parts_iv, &live) || overlaps_live(meta_iv, &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(
                    live,
                    ByteInterval::from_base_len(fc.dst_ptr, u64::from(fc.ncols).saturating_mul(4)),
                );
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(rdec) = decode_ggml_rope_node(node) {
                if overlaps_live(ByteInterval::from_base_len(rdec.x_ptr, rdec.src_bytes), &live)
                    || (rdec.pos_ptr != 0
                        && overlaps_live(
                            ByteInterval::from_base_len(
                                rdec.pos_ptr,
                                u64::from(rdec.ne02).saturating_mul(4),
                            ),
                            &live,
                        ))
                    || (rdec.freq_factors_ptr != 0
                        && overlaps_live(
                            ByteInterval::from_base_len(
                                rdec.freq_factors_ptr,
                                u64::from(rdec.ne00).div_ceil(2).saturating_mul(4),
                            ),
                            &live,
                        ))
                    || (rdec.row_indices_ptr != 0
                        && overlaps_live(
                            ByteInterval::from_base_len(
                                rdec.row_indices_ptr,
                                u64::from(rdec.ne02).saturating_mul(8),
                            ),
                            &live,
                        ))
                {
                    return false;
                }
                if !rdec.has_set_rows {
                    live = Self::subtract_byte_interval(
                        live,
                        ByteInterval::from_base_len(rdec.dst_ptr, rdec.dst_bytes_1d),
                    );
                    if live.is_empty() {
                        return true;
                    }
                }
                continue;
            }
            match node {
                GraphNode::MemcpyDtoD { dst, src, len } => {
                    if *len > 0
                        && (overlaps_live(ByteInterval::from_base_len(*dst, *len as u64), &live)
                            || overlaps_live(
                                ByteInterval::from_base_len(*src, *len as u64),
                                &live,
                            ))
                    {
                        return false;
                    }
                }
                GraphNode::MemsetD8 { dst, count, .. } => {
                    if *count > 0
                        && overlaps_live(ByteInterval::from_base_len(*dst, *count as u64), &live)
                    {
                        return false;
                    }
                }
                GraphNode::MemsetD32 { dst, count, .. } => {
                    if *count > 0
                        && overlaps_live(
                            ByteInterval::from_base_len(*dst, (*count as u64).saturating_mul(4)),
                            &live,
                        )
                    {
                        return false;
                    }
                }
                GraphNode::MemcpyHtoD { dst, data } => {
                    if !data.is_empty()
                        && overlaps_live(
                            ByteInterval::from_base_len(*dst, data.len() as u64),
                            &live,
                        )
                    {
                        return false;
                    }
                }
                GraphNode::MemcpyHtoDLive { dst, len, .. } => {
                    if *len > 0
                        && overlaps_live(ByteInterval::from_base_len(*dst, *len as u64), &live)
                    {
                        return false;
                    }
                }
                GraphNode::MemcpyDtoH { src, len, .. } => {
                    if *len > 0
                        && overlaps_live(ByteInterval::from_base_len(*src, *len as u64), &live)
                    {
                        return false;
                    }
                }
                GraphNode::KernelLaunch {
                    metadata,
                    kernarg_bytes,
                    raw_args,
                    ..
                } => {
                    if let Some((_dst_ptr, r_src0, r_src1)) =
                        decode_ggml_set_rows_raw(metadata, kernarg_bytes)
                    {
                        if overlaps_live(r_src0, &live) || overlaps_live(r_src1, &live) {
                            return false;
                        }
                        continue;
                    }
                    for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                        let s = &kernarg_bytes[off..off + 8];
                        let val =
                            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                        if live.iter().any(|iv| val >= iv.start && val < iv.end) {
                            return false;
                        }
                    }
                    if let Some(raw) = raw_args {
                        for bytes in raw {
                            if bytes.len() == 8 {
                                let val = u64::from_le_bytes([
                                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                    bytes[6], bytes[7],
                                ]);
                                if live.iter().any(|iv| val >= iv.start && val < iv.end) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                GraphNode::MemcpyHtoH { .. } | GraphNode::Barrier => {}
            }
        }
        true
    }

    fn subtract_byte_interval(ivs: Vec<ByteInterval>, sub: ByteInterval) -> Vec<ByteInterval> {
        if sub.end <= sub.start {
            return ivs;
        }
        let mut next = Vec::with_capacity(ivs.len());
        for iv in ivs {
            if !iv.overlaps(sub) {
                next.push(iv);
                continue;
            }
            if iv.start < sub.start {
                next.push(ByteInterval {
                    start: iv.start,
                    end: sub.start,
                });
            }
            if sub.end < iv.end {
                next.push(ByteInterval {
                    start: sub.end,
                    end: iv.end,
                });
            }
        }
        next
    }

    fn is_f32_temp_dead_after(
        &self,
        topo: &[usize],
        after_pos: usize,
        buf_iv: ByteInterval,
        overwritten: &[ByteInterval],
    ) -> bool {
        let mut live = vec![buf_iv];
        for &ov in overwritten {
            live = Self::subtract_byte_interval(live, ov);
            if live.is_empty() {
                return true;
            }
        }
        let overlaps_live = |r: ByteInterval, live: &[ByteInterval]| live.iter().any(|iv| iv.overlaps(r));
        for &nidx in &topo[after_pos..] {
            let node = &self.nodes[nidx];
            if let Some(qm) = decode_ggml_quantize_mmq_node(node) {
                if overlaps_live(qm.x_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, qm.vy_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some((_, _, dec)) = decode_graph_node_mmq(node, 0, false) {
                let prof = mmq_access_profile(&dec);
                if prof.unknown || prof.reads.into_iter().any(|r| overlaps_live(r, &live)) {
                    return false;
                }
                for w in prof.writes {
                    live = Self::subtract_byte_interval(live, w);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(ug) = decode_ggml_unary_gated_silu_node(node) {
                if overlaps_live(ug.x_interval(), &live) || overlaps_live(ug.g_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, ug.dst_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some((_, _, dec)) = decode_graph_node_mmvq(node) {
                let prof = mmvq_1d_access_profile(&dec);
                if prof.unknown || prof.reads.into_iter().any(|r| overlaps_live(r, &live)) {
                    return false;
                }
                for w in prof.writes {
                    live = Self::subtract_byte_interval(live, w);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(rms) = decode_ggml_rms_norm_f32_multi_node(node) {
                if overlaps_live(rms.x_interval(), &live)
                    || rms.mul_interval().is_some_and(|m| overlaps_live(m, &live))
                    || rms.add_interval().is_some_and(|ad| overlaps_live(ad, &live))
                {
                    return false;
                }
                live = Self::subtract_byte_interval(live, rms.dst_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(bb) = decode_ggml_bin_bcast_f32_node(node) {
                if bb.src0_interval().is_some_and(|s0| overlaps_live(s0, &live))
                    || bb
                        .all_src1_intervals()
                        .into_iter()
                        .flatten()
                        .any(|s1| overlaps_live(s1, &live))
                {
                    return false;
                }
                if bb.dst_contiguous {
                    live = Self::subtract_byte_interval(live, bb.dst_interval());
                    if live.is_empty() {
                        return true;
                    }
                }
                continue;
            }
            if let Some(ft) = decode_ggml_fattn_tile_node(node) {
                if overlaps_live(ft.q_interval(), &live)
                    || ft.non_q_read_ptrs().into_iter().any(|p| {
                        p != 0 && live.iter().any(|iv| p >= iv.start && p < iv.end)
                    })
                {
                    return false;
                }
                if let Some(dst_iv) = ft.dst_write_interval() {
                    live = Self::subtract_byte_interval(live, dst_iv);
                }
                if let Some(meta_iv) = ft.dst_meta_write_interval() {
                    live = Self::subtract_byte_interval(live, meta_iv);
                }
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(fc) = decode_ggml_fattn_combine_node(node) {
                let parts_iv = ByteInterval::from_base_len(
                    fc.vkq_parts_ptr,
                    u64::from(fc.ncols)
                        .saturating_mul(u64::from(fc.parallel_blocks))
                        .saturating_mul(4),
                );
                let meta_iv = ByteInterval::from_base_len(
                    fc.vkq_meta_ptr,
                    u64::from(fc.n_heads)
                        .saturating_mul(u64::from(fc.parallel_blocks))
                        .saturating_mul(8),
                );
                if overlaps_live(parts_iv, &live) || overlaps_live(meta_iv, &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(
                    live,
                    ByteInterval::from_base_len(fc.dst_ptr, u64::from(fc.ncols).saturating_mul(4)),
                );
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(qn) = decode_ggml_quantize_q8_1_node(node) {
                if overlaps_live(qn.x_interval(), &live) {
                    return false;
                }
                live = Self::subtract_byte_interval(live, qn.vy_interval());
                if live.is_empty() {
                    return true;
                }
                continue;
            }
            if let Some(rdec) = decode_ggml_rope_node(node) {
                if overlaps_live(ByteInterval::from_base_len(rdec.x_ptr, rdec.src_bytes), &live)
                    || (rdec.pos_ptr != 0
                        && overlaps_live(
                            ByteInterval::from_base_len(
                                rdec.pos_ptr,
                                u64::from(rdec.ne02).saturating_mul(4),
                            ),
                            &live,
                        ))
                {
                    return false;
                }
                if !rdec.has_set_rows {
                    live = Self::subtract_byte_interval(
                        live,
                        ByteInterval::from_base_len(rdec.dst_ptr, rdec.dst_bytes_1d),
                    );
                    if live.is_empty() {
                        return true;
                    }
                }
                continue;
            }
            match node {
                GraphNode::KernelLaunch {
                    metadata,
                    kernarg_bytes,
                    ..
                } => {
                    if let Some((_dst_ptr, r_src0, r_src1)) =
                        decode_ggml_set_rows_raw(metadata, kernarg_bytes)
                    {
                        if overlaps_live(r_src0, &live) || overlaps_live(r_src1, &live) {
                            return false;
                        }
                        continue;
                    }
                    for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                        let s = &kernarg_bytes[off..off + 8];
                        let val =
                            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                        if val >= buf_iv.start && val < buf_iv.end {
                            return false;
                        }
                    }
                }
                GraphNode::MemcpyDtoD { dst, src, len } => {
                    if *len > 0
                        && overlaps_live(ByteInterval::from_base_len(*src, *len as u64), &live)
                    {
                        return false;
                    }
                    if *len > 0 {
                        live = Self::subtract_byte_interval(
                            live,
                            ByteInterval::from_base_len(*dst, *len as u64),
                        );
                        if live.is_empty() {
                            return true;
                        }
                    }
                }
                GraphNode::MemsetD8 { dst, count, .. } => {
                    if *count > 0 {
                        live = Self::subtract_byte_interval(
                            live,
                            ByteInterval::from_base_len(*dst, *count as u64),
                        );
                        if live.is_empty() {
                            return true;
                        }
                    }
                }
                GraphNode::MemsetD32 { dst, count, .. } => {
                    let b = (*count as u64).saturating_mul(4);
                    if b > 0 {
                        live =
                            Self::subtract_byte_interval(live, ByteInterval::from_base_len(*dst, b));
                        if live.is_empty() {
                            return true;
                        }
                    }
                }
                GraphNode::MemcpyDtoH { src, len, .. } => {
                    if *len > 0
                        && overlaps_live(ByteInterval::from_base_len(*src, *len as u64), &live)
                    {
                        return false;
                    }
                }
                GraphNode::MemcpyHtoD { dst, data } => {
                    if !data.is_empty() {
                        live = Self::subtract_byte_interval(
                            live,
                            ByteInterval::from_base_len(*dst, data.len() as u64),
                        );
                        if live.is_empty() {
                            return true;
                        }
                    }
                }
                GraphNode::MemcpyHtoDLive { dst, len, .. } => {
                    if *len > 0 {
                        live = Self::subtract_byte_interval(
                            live,
                            ByteInterval::from_base_len(*dst, *len as u64),
                        );
                        if live.is_empty() {
                            return true;
                        }
                    }
                }
                GraphNode::MemcpyHtoH { .. } | GraphNode::Barrier => {}
            }
        }
        true
    }

    // Validate the source nodes before fusion can replace or elide their launches.
    fn validate_group_segments(&self, limit: u32) -> Result<(), RuntimeError> {
        for node in &self.nodes {
            if let GraphNode::KernelLaunch { metadata, shared_mem, .. } = node {
                checked_group_segment_size(metadata.group_segment_fixed_size, *shared_mem, limit)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn instantiate_internal(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: Option<&Compiler>,
        isa: IsaTarget,
        device: usize,
        compute_units: u32,
        enable_fusion: bool,
        promoted_kernels: Option<&PromotedKernelMap>,
        mmvq_table: Option<Arc<MmvqNativeTable>>,
        mmq_table: Option<Arc<MmqNativeTable>>,
        fattn_table: Option<Arc<FattnNativeTable>>,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Option<Arc<Mutex<Vec<SignalId>>>>,
    ) -> Result<ExecutableGraph, RuntimeError> {
        let topo = self.topological_order()?;
        let device_info = backend.devices().get(device).ok_or_else(|| {
            RuntimeError::InvalidArgument("unknown graph device".to_owned())
        })?;
        let lds_limit = device_info.features.lds_bytes_per_cu;
        self.validate_group_segments(lds_limit)?;
        let is_mock_backend = device_info.backend_name == "mock-virtual-gpu";
        let warp_pack_allowed = isa.native_wave_size() == 64
            && !is_mock_backend
            && std::env::var("AMDA_DISABLE_WARP_PACK").as_deref() != Ok("1");
        let force_system_fence =
            std::env::var("AMDA_GRAPH_SYSTEM_FENCE").as_deref() == Ok("1");
        let allow_concurrent =
            std::env::var("AMDA_DISABLE_CONCURRENT_GRAPH").as_deref() != Ok("1");
        let fusion_flags = GraphFusionFlags::from_env();
        let mut ro_cache: HashMap<usize, Vec<bool>> = HashMap::new();

        let mut staged_steps = Vec::with_capacity(topo.len());
        let mut steps: Vec<BakedStep> = Vec::with_capacity(topo.len());
        let mut step_recipes: Vec<BakedStepRecipe> = Vec::with_capacity(topo.len());
        let mut batch_accesses_saved: Vec<Vec<StepAccessProfile>> = Vec::new();
        let mut batch_reorder_guards: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut pending_ka_blobs: Vec<Option<(usize, usize, Vec<u8>)>> = Vec::new();
        let mut kernarg_arena: Option<KernargRingArena> = None;
        let mut transient_pool_ptr: Option<u64> = None;
        let mut alt_vy_scratch_ptr: Option<u64> = None;
        let mut alt_q_scratch_ptr: Option<u64> = None;
        let mut alias_stats = AliasStats::default();
        let mut fused_code_objects = Vec::new();
        let mut fused_pairs = 0usize;
        let mut elided_quants: Vec<ElidedQuantizeRule> = Vec::new();
        let mut elided_mmq_fixups: Vec<ElidedMmqFixupRule> = Vec::new();
        let mut pending_mmq_fixups: HashMap<(u64, u64), usize> = HashMap::new();
        let mut elided_fattn_combines: Vec<ElidedFattnCombineRule> = Vec::new();
        let mut elided_fattn_combine_nodes: HashSet<usize> = HashSet::new();
        let mut xgmi_tp_cache: Option<HashMap<String, (KernelHandle, KernelMetadata)>> = None;

        let build_res = (|| -> Result<(), RuntimeError> {
            let mut pos = 0usize;
            let mut live_quant: Option<(usize, usize, DecodedQuantizeQ8_1)> = None;
            let mut live_qmmq: Option<(usize, usize, DecodedQuantizeMmq)> = None;
            while pos < topo.len() {
                let idx = topo[pos];
                if elided_fattn_combine_nodes.remove(&idx) {
                    fused_pairs += 1;
                    pos += 1;
                    continue;
                }
                if enable_fusion && fusion_flags.dup_quant_elision {
                    if let Some((src_q_idx, prod_after_pos, ref qlive)) = live_quant {
                        if let Some(qcand) = decode_ggml_quantize_q8_1_node(&self.nodes[idx]) {
                            if self.is_redundant_live_quantize(
                                &topo,
                                prod_after_pos,
                                qlive,
                                pos,
                                &qcand,
                            ) {
                                elided_quants.push(ElidedQuantizeRule {
                                    src_quant_idx: src_q_idx,
                                    prod_after_pos,
                                    dup_pos: pos,
                                    dup_idx: idx,
                                    dup_handle: qcand.orig_handle,
                                    kind: ElidedQuantizeKind::DecodeQ8_1,
                                });
                                fused_pairs += 1;
                                pos += 1;
                                continue;
                            }
                        }
                    }
                    if let Some((src_q_idx, prod_after_pos, ref qmmq_live)) = live_qmmq {
                        if let Some(qcand) = decode_ggml_quantize_mmq_node(&self.nodes[idx]) {
                            if self.is_redundant_live_quantize_mmq(
                                &topo,
                                prod_after_pos,
                                qmmq_live,
                                pos,
                                &qcand,
                            ) {
                                elided_quants.push(ElidedQuantizeRule {
                                    src_quant_idx: src_q_idx,
                                    prod_after_pos,
                                    dup_pos: pos,
                                    dup_idx: idx,
                                    dup_handle: qcand.orig_handle,
                                    kind: ElidedQuantizeKind::PrefillMmqQ8_1,
                                });
                                fused_pairs += 1;
                                pos += 1;
                                continue;
                            }
                        }
                    }
                }
                if enable_fusion && pos + 1 < topo.len() && topo[pos + 1] == idx + 1 {
                    if let Some(table) = mmq_table.as_deref() {
                        if let Some((
                            fused_glu_mmq,
                            consumed,
                            _dup_q_rule,
                            fix_a,
                            fix_b,
                        )) = self.try_fuse_mmq_glu_staged(
                            &topo,
                            pos,
                            table,
                            live_qmmq.as_ref(),
                            compute_units,
                            isa.is_cdna(),
                            &fusion_flags,
                        ) {
                            let _ = (fix_a, fix_b);
                            staged_steps.push(fused_glu_mmq);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                    }
                    if let Some(table) = mmvq_table.as_deref() {
                        if let Some(fused_rms) = self.try_replace_rms_norm_q8_1_direct_staged(
                            &topo,
                            pos,
                            table,
                            &fusion_flags,
                        ) {
                            staged_steps.push(fused_rms);
                            pos += 1;
                            continue;
                        }
                        if let Some((fused_rms, consumed, q_src_idx, q0_live)) =
                            self.try_fuse_rms_norm_quantize_q8_1_staged(
                                &topo,
                                pos,
                                table,
                                &fusion_flags,
                            )
                        {
                            staged_steps.push(fused_rms);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            live_quant = Some((q_src_idx, pos, q0_live));
                            continue;
                        }
                        if let Some((fused_fc_steps, consumed, fused_elim, next_live_q)) = self
                            .try_fuse_fattn_combine_quantize_q8_1_staged(
                                &topo,
                                pos,
                                table,
                                &*backend,
                                &memory,
                                device,
                                &mut alt_vy_scratch_ptr,
                                &fusion_flags,
                            )?
                        {
                            staged_steps.extend(fused_fc_steps);
                            fused_pairs += fused_elim;
                            pos += consumed;
                            live_quant = next_live_q;
                            continue;
                        }
                        if let Some((emitted, consumed, fused_elim)) = self
                            .try_fuse_mmvq_qkv_staged(
                                &topo,
                                pos,
                                &*backend,
                                &memory,
                                device,
                                table,
                                promoted_kernels,
                                warp_pack_allowed,
                                live_quant,
                                &mut elided_quants,
                                &mut alt_q_scratch_ptr,
                                &fusion_flags,
                                &mut ro_cache,
                            )?
                        {
                            staged_steps.extend(emitted);
                            fused_pairs += fused_elim;
                            pos += consumed;
                            continue;
                        }
                        if let Some((fused_glu_steps, consumed, fused_elim, next_live_q)) = self
                            .try_fuse_mmvq_glu_quantize_q8_1_staged(
                                &topo,
                                pos,
                                table,
                                &*backend,
                                &memory,
                                device,
                                &mut alt_vy_scratch_ptr,
                                &fusion_flags,
                            )?
                        {
                            staged_steps.extend(fused_glu_steps);
                            fused_pairs += fused_elim;
                            pos += consumed;
                            live_quant = next_live_q;
                            continue;
                        }
                        if let Some((fused_rope, consumed)) = self
                            .try_fuse_rope_qk_set_rows_v_staged(
                                &topo,
                                pos,
                                table,
                                &memory,
                                &fusion_flags,
                            )
                        {
                            staged_steps.push(fused_rope);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                        if let Some((fused_mmvq, consumed)) = self
                            .try_fuse_quantize_mmvq_single_staged(
                                &topo,
                                pos,
                                table,
                                &fusion_flags,
                            )
                        {
                            staged_steps.push(fused_mmvq);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                    }
                    if let Some(comp) = compiler {
                        if let Some((fused_tp, consumed)) = self.try_fuse_tp_collective_staged(
                            &topo,
                            pos,
                            &*backend,
                            comp,
                            isa,
                            device,
                            &fusion_flags,
                            &mut xgmi_tp_cache,
                            &mut fused_code_objects,
                        )? {
                            staged_steps.push(fused_tp);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                        if let Some((fused_staged, consumed)) = self.try_fuse_gemm_epilogue_staged(
                            &topo,
                            pos,
                            &*backend,
                            &memory,
                            comp,
                            isa,
                            device,
                            &mut fused_code_objects,
                        )? {
                            staged_steps.push(fused_staged);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                        if let Some((fused_staged, consumed)) = self.try_fuse_chain_staged(
                            &topo,
                            pos,
                            &*backend,
                            &memory,
                            comp,
                            isa,
                            device,
                            &mut fused_code_objects,
                        )? {
                            staged_steps.push(fused_staged);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                    }
                }

                match &self.nodes[idx] {
                    GraphNode::KernelLaunch {
                        kernel_handle,
                        mmvq_symbol,
                        mmq_symbol,
                        is_mmq_fixup,
                        fattn_tile_symbol,
                        metadata,
                        grid_dim,
                        block_dim,
                        kernarg_bytes,
                        ..
                    } => {
                        if *is_mmq_fixup {
                            if let Some((dst_ptr, tmp_ptr)) =
                                decode_ggml_mmq_fixup_ptrs(metadata, kernarg_bytes)
                            {
                                if let Some(mmq_idx) =
                                    pending_mmq_fixups.remove(&(dst_ptr, tmp_ptr))
                                {
                                    elided_mmq_fixups.push(ElidedMmqFixupRule {
                                        mmq_idx,
                                        fixup_idx: idx,
                                        fixup_handle: *kernel_handle,
                                    });
                                    fused_pairs += 1;
                                    pos += 1;
                                    continue;
                                }
                            }
                        }

                        if let (Some(parsed_ft), Some(table)) =
                            (*fattn_tile_symbol, fattn_table.as_deref())
                        {
                            if let Some(mut dec) =
                                decode_ggml_fattn_tile_launch(parsed_ft, metadata, kernarg_bytes)
                            {
                                let entry = &table.prefill;
                                if grid_dim[1] > 1 && dec.dst_meta_ptr != 0 {
                                    if let Some((comb_pos, comb_idx, comb_handle, real_dst_ptr)) =
                                        (pos + 1..topo.len()).find_map(|cpos| {
                                            let cidx = topo[cpos];
                                            if elided_fattn_combine_nodes.contains(&cidx) {
                                                return None;
                                            }
                                            let GraphNode::KernelLaunch {
                                                kernel_handle: ch,
                                                is_fattn_combine: true,
                                                metadata: cmeta,
                                                kernarg_bytes: cka,
                                                ..
                                            } = &self.nodes[cidx]
                                            else {
                                                return None;
                                            };
                                            let (parts_ptr, meta_ptr, real_dst_ptr) =
                                                decode_ggml_fattn_combine_ptrs(cmeta, cka)?;
                                            if parts_ptr == dec.dst_ptr
                                                && meta_ptr == dec.dst_meta_ptr
                                                && fattn_combine_gap_safe(
                                                    &self.nodes,
                                                    &topo[(pos + 1)..cpos],
                                                    parts_ptr,
                                                    meta_ptr,
                                                    real_dst_ptr,
                                                )
                                            {
                                                Some((cpos, cidx, *ch, real_dst_ptr))
                                            } else {
                                                None
                                            }
                                        })
                                    {
                                        patch_ggml_fattn_dst_ptr(&mut dec.kernarg, real_dst_ptr);
                                        elided_fattn_combine_nodes.insert(comb_idx);
                                        elided_fattn_combines.push(ElidedFattnCombineRule {
                                            tile_idx: idx,
                                            tile_handle: *kernel_handle,
                                            tile_parsed: parsed_ft,
                                            tile_pos: pos,
                                            combine_pos: comb_pos,
                                            combine_idx: comb_idx,
                                            combine_handle: comb_handle,
                                        });
                                        staged_steps.push(StagedStep::Kernel {
                                            kernel_handle: entry.handle,
                                            metadata: entry.metadata.clone(),
                                            grid_dim: dec.grid_dim,
                                            block_dim: dec.block_dim,
                                            shared_mem: 0,
                                            kernarg_bytes: dec.kernarg.to_vec(),
                                            access: StepAccessProfile::unknown(),
                                            recipe: Box::new(PacketRecipeKind::NativeGgmlFattn {
                                                tile_idx: idx,
                                                tile_handle: *kernel_handle,
                                                tile_parsed: parsed_ft,
                                                combine_idx: Some(comb_idx),
                                                combine_handle: Some(comb_handle),
                                                native_meta: entry.metadata.clone(),
                                            }),
                                        });
                                        pos += 1;
                                        continue;
                                    }
                                } else {
                                    staged_steps.push(StagedStep::Kernel {
                                        kernel_handle: entry.handle,
                                        metadata: entry.metadata.clone(),
                                        grid_dim: dec.grid_dim,
                                        block_dim: dec.block_dim,
                                        shared_mem: 0,
                                        kernarg_bytes: dec.kernarg.to_vec(),
                                        access: StepAccessProfile::unknown(),
                                        recipe: Box::new(PacketRecipeKind::NativeGgmlFattn {
                                            tile_idx: idx,
                                            tile_handle: *kernel_handle,
                                            tile_parsed: parsed_ft,
                                            combine_idx: None,
                                            combine_handle: None,
                                            native_meta: entry.metadata.clone(),
                                        }),
                                    });
                                    pos += 1;
                                    continue;
                                }
                            }
                        }

                        if let (Some(parsed_mmq), Some(table)) = (*mmq_symbol, mmq_table.as_deref())
                        {
                            let decoded_mmq = if compute_units > 0 || isa.is_cdna() {
                                decode_ggml_mmq_launch_for_target(
                                    parsed_mmq,
                                    metadata,
                                    kernarg_bytes,
                                    compute_units,
                                    isa.is_cdna(),
                                )
                            } else {
                                decode_ggml_mmq_launch(parsed_mmq, metadata, kernarg_bytes)
                            };
                            if let Some(dec) = decoded_mmq {
                                if let Some(entry) = table.kernels.get(&(dec.variant, dec.qtype)) {
                                    let needs_clear = dec.split_k > 1 && dec.dst_clear_words > 0;
                                    if needs_clear {
                                        staged_steps.push(StagedStep::NativeMmqClear {
                                            node_idx: idx,
                                            orig_handle: *kernel_handle,
                                            parsed: parsed_mmq,
                                            dst: dec.dst_ptr,
                                            count: dec.dst_clear_words,
                                        });
                                    }
                                    if dec.tmp_fixup_ptr != 0 {
                                        pending_mmq_fixups
                                            .insert((dec.dst_ptr, dec.tmp_fixup_ptr), idx);
                                    }
                                    let access = mmq_access_profile(&dec);
                                    staged_steps.push(StagedStep::Kernel {
                                        kernel_handle: entry.handle,
                                        metadata: entry.metadata.clone(),
                                        grid_dim: dec.grid_dim,
                                        block_dim: dec.block_dim,
                                        shared_mem: 0,
                                        kernarg_bytes: dec.kernarg.to_vec(),
                                        access,
                                        recipe: Box::new(PacketRecipeKind::NativeMmq {
                                            node_idx: idx,
                                            orig_handle: *kernel_handle,
                                            parsed: parsed_mmq,
                                            variant: dec.variant,
                                            had_split_k: needs_clear,
                                            native_meta: entry.metadata.clone(),
                                        }),
                                    });
                                    pos += 1;
                                    continue;
                                }
                            }
                        }

                        if let (Some(parsed_mmvq), Some(table)) =
                            (*mmvq_symbol, mmvq_table.as_deref())
                        {
                            if let Some(dec) = decode_ggml_mmvq_launch(
                                parsed_mmvq,
                                metadata,
                                *grid_dim,
                                *block_dim,
                                kernarg_bytes,
                            ) {
                                if let Some(entry) = table.single.get(&(dec.width, dec.qtype)) {
                                    let access = mmvq_1d_access_profile(&dec);
                                    staged_steps.push(StagedStep::Kernel {
                                        kernel_handle: entry.handle,
                                        metadata: entry.metadata.clone(),
                                        grid_dim: dec.grid_dim,
                                        block_dim: dec.block_dim,
                                        shared_mem: 0,
                                        kernarg_bytes: dec.kernarg.to_vec(),
                                        access,
                                        recipe: Box::new(PacketRecipeKind::NativeMmvqSingle {
                                            node_idx: idx,
                                            orig_handle: *kernel_handle,
                                            parsed: parsed_mmvq,
                                            width: dec.width,
                                            native_meta: entry.metadata.clone(),
                                            fused_quantize: None,
                                            vy_override: None,
                                        }),
                                    });
                                    pos += 1;
                                    continue;
                                }
                            }
                        }

                        if let Some(q_unfused) = decode_ggml_quantize_q8_1_node(&self.nodes[idx]) {
                            live_quant = Some((idx, pos + 1, q_unfused));
                        } else if let Some(q_mmq) = decode_ggml_quantize_mmq_node(&self.nodes[idx]) {
                            live_qmmq = Some((idx, pos + 1, q_mmq));
                        }
                        staged_steps.push(self.stage_regular_kernel_node(
                            idx,
                            &memory,
                            promoted_kernels,
                            warp_pack_allowed,
                            Some(&mut ro_cache),
                        )?);
                    }
                    GraphNode::MemcpyDtoD { dst, src, len } => {
                        staged_steps.push(StagedStep::MemcpyDtoD {
                            node_idx: idx,
                            dst: *dst,
                            src: *src,
                            len: *len,
                        });
                    }
                    GraphNode::MemsetD8 { dst, value, count } => {
                        staged_steps.push(StagedStep::MemsetD8 {
                            node_idx: idx,
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemsetD32 { dst, value, count } => {
                        let _ = count.checked_mul(4).ok_or_else(|| {
                            RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
                        })?;
                        staged_steps.push(StagedStep::MemsetD32 {
                            node_idx: idx,
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemcpyHtoD { dst, data } => {
                        staged_steps.push(StagedStep::MemcpyHtoD {
                            node_idx: idx,
                            dst: *dst,
                            data: data.clone(),
                        });
                    }
                    GraphNode::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyHtoDLive length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        staged_steps.push(StagedStep::MemcpyHtoDLive {
                            node_idx: idx,
                            dst: *dst,
                            src_host_addr: *src_host_addr,
                            len: *len,
                        });
                    }
                    GraphNode::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyDtoH length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        staged_steps.push(StagedStep::MemcpyDtoH {
                            node_idx: idx,
                            dst_host_addr: *dst_host_addr,
                            src: *src,
                            len: *len,
                        });
                    }
                    GraphNode::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyHtoH length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        staged_steps.push(StagedStep::MemcpyHtoH {
                            node_idx: idx,
                            dst_host_addr: *dst_host_addr,
                            src_host_addr: *src_host_addr,
                            len: *len,
                        });
                    }
                    GraphNode::Barrier => {
                        staged_steps.push(StagedStep::Barrier { node_idx: idx });
                    }
                }
                pos += 1;
            }

            // Static activation lifetime liveness analysis & offset-packing planner
            if !self.transient_allocs.is_empty() {
                let enable_aliasing =
                    std::env::var("AMDA_DISABLE_ALIASING").as_deref() != Ok("1");
                let intervals =
                    compute_transient_liveness(&staged_steps, &self.transient_allocs);
                let plan: ActivationAliasPlan =
                    plan_activation_aliasing(&intervals, enable_aliasing);
                alias_stats = plan.stats;

                if plan.stats.physical_bytes > 0 {
                    let pool_base = memory.alloc(
                        &*backend,
                        device,
                        plan.stats.physical_bytes,
                        ALIAS_ALIGNMENT,
                    )?;
                    transient_pool_ptr = Some(pool_base);
                    rewrite_staged_transient_pointers(
                        &mut staged_steps,
                        &self.transient_allocs,
                        &plan,
                        pool_base,
                    )?;
                    // Recompute conservatism after pointer aliasing rewrite on synthetic transient pools.
                    for st in &mut staged_steps {
                        if let StagedStep::Kernel { access, .. } = st {
                            *access = StepAccessProfile::unknown();
                        }
                    }
                }
            }

            let gpu_memops_enabled = self.force_gpu_memops
                || backend
                    .devices()
                    .get(device)
                    .is_some_and(|d| d.backend_name == "kfd")
                || std::env::var("AMDA_GRAPH_GPU_MEMOPS").as_deref() == Ok("1");
            let mut memop_code_obj: Option<CodeObjectId> = None;
            let ensure_memop_kernel = |comp: &Compiler,
                                       obj_slot: &mut Option<CodeObjectId>,
                                       code_objs: &mut Vec<CodeObjectId>,
                                       kname: &str|
             -> Result<(KernelHandle, KernelMetadata), RuntimeError> {
                let obj = match *obj_slot {
                    Some(o) => o,
                    None => {
                        let hsaco = comp.compile_module_bytes(
                            crate::launch::DTOD_KERNEL_PTX.as_bytes(),
                            isa,
                        )?;
                        let loaded = backend.load_code_object(device, &hsaco)?;
                        code_objs.push(loaded);
                        *obj_slot = Some(loaded);
                        loaded
                    }
                };
                Ok(backend.get_kernel(obj, kname)?)
            };

            let mut slot_cursor = 0usize;
            let mut batch_accesses: Vec<Vec<StepAccessProfile>> = Vec::new();
            let mut reserve_ka_slot = |cap: usize| -> usize {
                if cap == 0 {
                    return 0;
                }
                let aligned_off =
                    slot_cursor.div_ceil(GRAPH_KERNARG_SLOT_ALIGN) * GRAPH_KERNARG_SLOT_ALIGN;
                slot_cursor = aligned_off + cap;
                aligned_off
            };

            for staged in staged_steps {
                match staged {
                    StagedStep::Kernel {
                        kernel_handle,
                        metadata,
                        grid_dim,
                        block_dim,
                        shared_mem,
                        kernarg_bytes,
                        access,
                        recipe,
                    } => {
                        let cap = (metadata.kernarg_segment_size as usize).max(kernarg_bytes.len());
                        let ka_off = reserve_ka_slot(cap);
                        let pkt = encode_kernel_dispatch_packet_no_ka(
                            kernel_handle,
                            &metadata,
                            grid_dim,
                            block_dim,
                            shared_mem,
                            lds_limit,
                        )?;
                        let (b_idx, p_idx) = push_baked_aql_packet_with_recipe(
                            &mut steps,
                            &mut step_recipes,
                            &mut batch_accesses,
                            pkt,
                            access,
                            PacketRecipe {
                                ka_offset: ka_off,
                                ka_capacity: cap,
                                kind: *recipe,
                            },
                        );
                        if cap > 0 {
                            pending_ka_blobs.push(Some((b_idx, p_idx, kernarg_bytes)));
                        }
                    }
                    StagedStep::MemcpyDtoD {
                        node_idx,
                        dst,
                        src,
                        len,
                    } => {
                        if len == 0 || dst == src {
                            continue;
                        }
                        if gpu_memops_enabled && dst.abs_diff(src) >= len as u64 {
                            if let Some(comp) = compiler {
                                let chosen = if dst.is_multiple_of(16)
                                    && src.is_multiple_of(16)
                                    && len.is_multiple_of(16)
                                {
                                    Some((crate::launch::DTOD_KERNEL_NAME, 16usize, (len / 16) as u64))
                                } else if dst.is_multiple_of(4)
                                    && src.is_multiple_of(4)
                                    && len.is_multiple_of(4)
                                {
                                    Some((crate::launch::DTOD_U32_KERNEL_NAME, 4usize, (len / 4) as u64))
                                } else {
                                    None
                                };
                                if let Some((kname, elem_bytes, n_items)) = chosen {
                                    if let Ok((kh, km)) = ensure_memop_kernel(
                                        comp,
                                        &mut memop_code_obj,
                                        &mut fused_code_objects,
                                        kname,
                                    ) {
                                        let blocks = n_items
                                            .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                            .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                            as u32;
                                        let d_b = dst.to_le_bytes();
                                        let s_b = src.to_le_bytes();
                                        let n_b = n_items.to_le_bytes();
                                        let ka = pack_kernargs(&km, &[&d_b, &s_b, &n_b])?;
                                        let cap = (km.kernarg_segment_size as usize).max(ka.len());
                                        let ka_off = reserve_ka_slot(cap);
                                        let pkt = encode_kernel_dispatch_packet_no_ka(
                                            kh,
                                            &km,
                                            [blocks, 1, 1],
                                            [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                            0,
                                            lds_limit,
                                        )?;
                                        let acc = StepAccessProfile::exact(
                                            vec![ByteInterval::from_base_len(src, len as u64)],
                                            vec![ByteInterval::from_base_len(dst, len as u64)],
                                        );
                                        let (b_idx, p_idx) = push_baked_aql_packet_with_recipe(
                                            &mut steps,
                                            &mut step_recipes,
                                            &mut batch_accesses,
                                            pkt,
                                            acc,
                                            PacketRecipe {
                                                ka_offset: ka_off,
                                                ka_capacity: cap,
                                                kind: PacketRecipeKind::GpuMemopDtoD {
                                                    node_idx,
                                                    elem_bytes,
                                                    memop_meta: km,
                                                },
                                            },
                                        );
                                        if cap > 0 {
                                            pending_ka_blobs.push(Some((b_idx, p_idx, ka)));
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                        steps.push(BakedStep::MemcpyDtoD { dst, src, len });
                        step_recipes.push(BakedStepRecipe::HostMemcpyDtoD { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemsetD8 {
                        node_idx,
                        dst,
                        value,
                        count,
                    } => {
                        if count == 0 {
                            continue;
                        }
                        if gpu_memops_enabled && dst.is_multiple_of(4) && count.is_multiple_of(4) {
                            if let Some(comp) = compiler {
                                if let Ok((kh, km)) = ensure_memop_kernel(
                                    comp,
                                    &mut memop_code_obj,
                                    &mut fused_code_objects,
                                    crate::launch::MEMSET_D32_KERNEL_NAME,
                                ) {
                                    let n_words = (count / 4) as u64;
                                    let word = u32::from_le_bytes([value; 4]);
                                    let blocks = n_words
                                        .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                        .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                        as u32;
                                    let d_b = dst.to_le_bytes();
                                    let v_b = word.to_le_bytes();
                                    let n_b = n_words.to_le_bytes();
                                    let ka = pack_kernargs(&km, &[&d_b, &v_b, &n_b])?;
                                    let cap = (km.kernarg_segment_size as usize).max(ka.len());
                                    let ka_off = reserve_ka_slot(cap);
                                    let pkt = encode_kernel_dispatch_packet_no_ka(
                                        kh,
                                        &km,
                                        [blocks, 1, 1],
                                        [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                        0,
                                        lds_limit,
                                    )?;
                                    let acc = StepAccessProfile::exact(
                                        Vec::new(),
                                        vec![ByteInterval::from_base_len(dst, count as u64)],
                                    );
                                    let (b_idx, p_idx) = push_baked_aql_packet_with_recipe(
                                        &mut steps,
                                        &mut step_recipes,
                                        &mut batch_accesses,
                                        pkt,
                                        acc,
                                        PacketRecipe {
                                            ka_offset: ka_off,
                                            ka_capacity: cap,
                                            kind: PacketRecipeKind::GpuMemopMemset {
                                                node_idx,
                                                is_d8: true,
                                                memop_meta: km,
                                            },
                                        },
                                    );
                                    if cap > 0 {
                                        pending_ka_blobs.push(Some((b_idx, p_idx, ka)));
                                    }
                                    continue;
                                }
                            }
                        }
                        steps.push(BakedStep::MemsetD8 { dst, value, count });
                        step_recipes.push(BakedStepRecipe::HostMemsetD8 { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemsetD32 {
                        node_idx,
                        dst,
                        value,
                        count,
                    } => {
                        if count == 0 {
                            continue;
                        }
                        if gpu_memops_enabled && dst.is_multiple_of(4) {
                            if let Some(comp) = compiler {
                                if let Ok((kh, km)) = ensure_memop_kernel(
                                    comp,
                                    &mut memop_code_obj,
                                    &mut fused_code_objects,
                                    crate::launch::MEMSET_D32_KERNEL_NAME,
                                ) {
                                    let n_words = count as u64;
                                    let blocks = n_words
                                        .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                        .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                        as u32;
                                    let d_b = dst.to_le_bytes();
                                    let v_b = value.to_le_bytes();
                                    let n_b = n_words.to_le_bytes();
                                    let ka = pack_kernargs(&km, &[&d_b, &v_b, &n_b])?;
                                    let cap = (km.kernarg_segment_size as usize).max(ka.len());
                                    let ka_off = reserve_ka_slot(cap);
                                    let pkt = encode_kernel_dispatch_packet_no_ka(
                                        kh,
                                        &km,
                                        [blocks, 1, 1],
                                        [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                        0,
                                        lds_limit,
                                    )?;
                                    let acc = StepAccessProfile::exact(
                                        Vec::new(),
                                        vec![ByteInterval::from_base_len(
                                            dst,
                                            (count as u64).saturating_mul(4),
                                        )],
                                    );
                                    let (b_idx, p_idx) = push_baked_aql_packet_with_recipe(
                                        &mut steps,
                                        &mut step_recipes,
                                        &mut batch_accesses,
                                        pkt,
                                        acc,
                                        PacketRecipe {
                                            ka_offset: ka_off,
                                            ka_capacity: cap,
                                            kind: PacketRecipeKind::GpuMemopMemset {
                                                node_idx,
                                                is_d8: false,
                                                memop_meta: km,
                                            },
                                        },
                                    );
                                    if cap > 0 {
                                        pending_ka_blobs.push(Some((b_idx, p_idx, ka)));
                                    }
                                    continue;
                                }
                            }
                        }
                        steps.push(BakedStep::MemsetD32 { dst, value, count });
                        step_recipes.push(BakedStepRecipe::HostMemsetD32 { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::NativeMmqClear {
                        node_idx,
                        orig_handle,
                        parsed,
                        dst,
                        count,
                    } => {
                        if count == 0 {
                            continue;
                        }
                        if gpu_memops_enabled && dst.is_multiple_of(4) {
                            if let Some(comp) = compiler {
                                if let Ok((kh, km)) = ensure_memop_kernel(
                                    comp,
                                    &mut memop_code_obj,
                                    &mut fused_code_objects,
                                    crate::launch::MEMSET_D32_KERNEL_NAME,
                                ) {
                                    let n_words = count as u64;
                                    let blocks = n_words
                                        .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                        .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                        as u32;
                                    let d_b = dst.to_le_bytes();
                                    let v_b = 0u32.to_le_bytes();
                                    let n_b = n_words.to_le_bytes();
                                    let ka = pack_kernargs(&km, &[&d_b, &v_b, &n_b])?;
                                    let cap = (km.kernarg_segment_size as usize).max(ka.len());
                                    let ka_off = reserve_ka_slot(cap);
                                    let pkt = encode_kernel_dispatch_packet_no_ka(
                                        kh,
                                        &km,
                                        [blocks, 1, 1],
                                        [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                        0,
                                        lds_limit,
                                    )?;
                                    let acc = StepAccessProfile::exact(
                                        Vec::new(),
                                        vec![ByteInterval::from_base_len(
                                            dst,
                                            (count as u64).saturating_mul(4),
                                        )],
                                    );
                                    let (b_idx, p_idx) = push_baked_aql_packet_with_recipe(
                                        &mut steps,
                                        &mut step_recipes,
                                        &mut batch_accesses,
                                        pkt,
                                        acc,
                                        PacketRecipe {
                                            ka_offset: ka_off,
                                            ka_capacity: cap,
                                            kind: PacketRecipeKind::NativeMmqClear {
                                                node_idx,
                                                orig_handle,
                                                parsed,
                                                memop_meta: km,
                                            },
                                        },
                                    );
                                    if cap > 0 {
                                        pending_ka_blobs.push(Some((b_idx, p_idx, ka)));
                                    }
                                    continue;
                                }
                            }
                        }
                        steps.push(BakedStep::MemsetD32 {
                            dst,
                            value: 0,
                            count,
                        });
                        step_recipes.push(BakedStepRecipe::HostNativeMmqClear {
                            node_idx,
                            orig_handle,
                            parsed,
                        });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemcpyHtoD {
                        node_idx,
                        dst,
                        data,
                    } => {
                        steps.push(BakedStep::MemcpyHtoD { dst, data });
                        step_recipes.push(BakedStepRecipe::HostMemcpyHtoD { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemcpyHtoDLive {
                        node_idx,
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyHtoDLive {
                            dst,
                            src_host_addr,
                            len,
                        });
                        step_recipes.push(BakedStepRecipe::HostMemcpyHtoDLive { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemcpyDtoH {
                        node_idx,
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyDtoH {
                            dst_host_addr,
                            src,
                            len,
                        });
                        step_recipes.push(BakedStepRecipe::HostMemcpyDtoH { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::MemcpyHtoH {
                        node_idx,
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyHtoH {
                            dst_host_addr,
                            src_host_addr,
                            len,
                        });
                        step_recipes.push(BakedStepRecipe::HostMemcpyHtoH { node_idx });
                        batch_accesses.push(Vec::new());
                    }
                    StagedStep::Barrier { node_idx } => {
                        let pkt = BarrierAndPacket {
                            header: encode_aql_header(
                                AqlPacketType::BarrierAnd,
                                true,
                                FenceScope::System,
                                FenceScope::System,
                            ),
                            reserved0: 0,
                            reserved1: 0,
                            dep_signal: [0; 5],
                            reserved2: 0,
                            completion_signal: 0,
                        };
                        let _ = push_baked_aql_packet_with_recipe(
                            &mut steps,
                            &mut step_recipes,
                            &mut batch_accesses,
                            pkt.to_bytes(),
                            StepAccessProfile::barrier(),
                            PacketRecipe {
                                ka_offset: 0,
                                ka_capacity: 0,
                                kind: PacketRecipeKind::Barrier { node_idx },
                            },
                        );
                    }
                }
            }

            // Allocate single 4-slot ring-buffered coherent USERPTR kernarg arena (with VRAM slab fallback)
            // and populate slot 0 + patch `kernarg_address` across all baked AQL packets.
            if slot_cursor > 0 {
                let arena = KernargRingArena::allocate(&*backend, &memory, device, slot_cursor)?;
                let slot0_gpu = arena.slot_gpu_base(0);
                {
                    let slot0_slice = unsafe { arena.slot_host_slice_mut(0) };
                    slot0_slice.fill(0);
                    for (b_idx, p_idx, ka_bytes) in pending_ka_blobs.into_iter().flatten() {
                        let BakedStepRecipe::AqlBatch(recipes) = &step_recipes[b_idx] else {
                            continue;
                        };
                        let rec = &recipes[p_idx];
                        slot0_slice[rec.ka_offset..rec.ka_offset + ka_bytes.len()]
                            .copy_from_slice(&ka_bytes);
                        if let BakedStep::AqlBatch(batch) = &mut steps[b_idx] {
                            let ka_va = slot0_gpu + rec.ka_offset as u64;
                            batch[p_idx][40..48].copy_from_slice(&ka_va.to_le_bytes());
                        }
                    }
                }
                arena.publish_slot(&*backend, device, 0)?;
                kernarg_arena = Some(arena);
            }

            // Wavefront list-schedule hazard-free independent sibling dispatches (e.g., Q||K||V,
            // bcast(Q)||bcast(K)||bcast(V), rope/set_rows) within contiguous known-access runs,
            // then assign `FenceScope::Agent` coherency + hazard-verified `barrier = false` headers.
            let sched_on = allow_concurrent
                && std::env::var("AMDA_DISABLE_WAVEFRONT_SCHED").as_deref() != Ok("1");
            let mut reorder_guards: Vec<Vec<(usize, usize)>> = Vec::with_capacity(steps.len());
            for ((step, recipe_step), accesses) in steps
                .iter_mut()
                .zip(step_recipes.iter_mut())
                .zip(batch_accesses.iter_mut())
            {
                if let (BakedStep::AqlBatch(batch), BakedStepRecipe::AqlBatch(recipes)) =
                    (step, recipe_step)
                {
                    let guards = if sched_on {
                        wavefront_schedule_aql_batch(batch, accesses, recipes)
                    } else {
                        Vec::new()
                    };
                    reorder_guards.push(guards);
                    assign_aql_batch_fences_and_barriers(
                        batch,
                        accesses,
                        force_system_fence,
                        allow_concurrent,
                    );
                } else {
                    reorder_guards.push(Vec::new());
                }
            }
            batch_reorder_guards = reorder_guards;
            batch_accesses_saved = batch_accesses;
            Ok(())
        })();

        if let Err(err) = build_res {
            if let Some(mut arena) = kernarg_arena.take() {
                arena.release(&*backend, &memory, device);
            }
            if let Some(pool_ptr) = transient_pool_ptr {
                let _ = memory.free(&*backend, device, pool_ptr);
            }
            if let Some(alt_ptr) = alt_vy_scratch_ptr {
                let _ = memory.free(&*backend, device, alt_ptr);
            }
            if let Some(alt_q) = alt_q_scratch_ptr {
                let _ = memory.free(&*backend, device, alt_q);
            }
            for obj in fused_code_objects {
                let _ = backend.unload_code_object(obj);
            }
            return Err(err);
        }

        let fusion_candidates = if enable_fusion && self.nodes.len() <= 64 {
            self.analyze_fusion_opportunities()
        } else {
            Vec::new()
        };
        let initial_node_keys: Vec<NodeUpdateKey> = self
            .nodes
            .iter()
            .map(|n| NodeUpdateKey::from_node(n, |kh| promoted_kernels.and_then(|m| m.get(&kh)).map(|(ph, _, _)| *ph)))
            .collect();

        Ok(ExecutableGraph {
            backend,
            memory,
            dirty_queues,
            signal_pool,
            device,
            isa,
            compute_units,
            is_mock_backend,
            lds_limit,
            warp_pack_allowed,
            force_system_fence,
            allow_concurrent,
            expected_node_count: self.nodes.len(),
            expected_edges: self.edges.clone(),
            expected_topo: topo,
            elided_quants,
            elided_mmq_fixups,
            elided_fattn_combines,
            has_transients: !self.transient_allocs.is_empty(),
            mmvq_table,
            mmq_table,
            fattn_table,
            step_recipes,
            batch_reorder_guards,
            kernarg_arena,
            state: Mutex::new(ExecGraphState {
                steps,
                last_node_keys: initial_node_keys,
                last_batch_accesses: batch_accesses_saved,
                active_slot: 0,
                slot_busy: [false; GRAPH_KERNARG_RING_SLOTS],
                in_place_updates: 0,
                launches: 0,
            }),
            transient_pool_ptr,
            alt_vy_scratch_ptr,
            alt_q_scratch_ptr,
            alias_stats,
            captured_allocs: self.captured_allocs.clone(),
            fused_code_objects,
            fused_pairs,
            fusion_candidates,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ByteInterval {
    start: u64,
    end: u64,
}

impl ByteInterval {
    fn from_base_len(base: u64, len: u64) -> Self {
        Self {
            start: base,
            end: base.saturating_add(len.max(1)),
        }
    }

    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KvWriteHint {
    pool_base: u64,
    dst_ptr: u64,
    row_stride_elems: u64,
    row_bytes: u64,
    row_indices_ptr: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StepAccessProfile {
    unknown: bool,
    is_explicit_barrier: bool,
    is_system_collective: bool,
    reads: Vec<ByteInterval>,
    writes: Vec<ByteInterval>,
    kv_write_hint: Option<Box<KvWriteHint>>,
}

impl StepAccessProfile {
    fn unknown() -> Self {
        Self {
            unknown: true,
            is_explicit_barrier: false,
            is_system_collective: false,
            reads: Vec::new(),
            writes: Vec::new(),
            kv_write_hint: None,
        }
    }

    fn system_collective() -> Self {
        Self {
            unknown: true,
            is_explicit_barrier: false,
            is_system_collective: true,
            reads: Vec::new(),
            writes: Vec::new(),
            kv_write_hint: None,
        }
    }

    fn barrier() -> Self {
        Self {
            unknown: true,
            is_explicit_barrier: true,
            is_system_collective: false,
            reads: Vec::new(),
            writes: Vec::new(),
            kv_write_hint: None,
        }
    }

    fn exact(reads: Vec<ByteInterval>, writes: Vec<ByteInterval>) -> Self {
        Self {
            unknown: false,
            is_explicit_barrier: false,
            is_system_collective: false,
            reads,
            writes,
            kv_write_hint: None,
        }
    }

    fn exact_with_kv_hint(
        reads: Vec<ByteInterval>,
        writes: Vec<ByteInterval>,
        kv_write_hint: KvWriteHint,
    ) -> Self {
        Self {
            unknown: false,
            is_explicit_barrier: false,
            is_system_collective: false,
            reads,
            writes,
            kv_write_hint: Some(Box::new(kv_write_hint)),
        }
    }

    fn conflicts_with(&self, earlier: &Self) -> bool {
        if self.unknown || earlier.unknown {
            return true;
        }
        let disjoint_kv_ww = matches!(
            (self.kv_write_hint.as_deref(), earlier.kv_write_hint.as_deref()),
            (Some(a), Some(b))
                if self.writes.len() == 1
                    && earlier.writes.len() == 1
                    && a.pool_base == b.pool_base
                    && a.row_indices_ptr != 0
                    && a.row_indices_ptr == b.row_indices_ptr
                    && a.row_stride_elems != 0
                    && a.row_stride_elems == b.row_stride_elems
                    && a.dst_ptr != b.dst_ptr
                    && a.dst_ptr.abs_diff(b.dst_ptr) >= a.row_bytes.max(b.row_bytes).max(4096)
        );
        // RAW (`self.reads` vs `earlier.writes`), WAW (`self.writes` vs `earlier.writes`),
        // WAR (`self.writes` vs `earlier.reads`).
        for r in &self.reads {
            if earlier.writes.iter().any(|w| r.overlaps(*w)) {
                return true;
            }
        }
        for w in &self.writes {
            if (!disjoint_kv_ww && earlier.writes.iter().any(|ew| w.overlaps(*ew)))
                || earlier.reads.iter().any(|er| w.overlaps(*er))
            {
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrozenKernelSnapshot {
    node_idx: usize,
    handle: KernelHandle,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
    kernarg_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
struct ElidedMmqFixupRule {
    mmq_idx: usize,
    fixup_idx: usize,
    fixup_handle: KernelHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElidedQuantizeKind {
    DecodeQ8_1,
    PrefillMmqQ8_1,
}

#[derive(Debug, Clone, Copy)]
struct ElidedQuantizeRule {
    src_quant_idx: usize,
    prod_after_pos: usize,
    dup_pos: usize,
    dup_idx: usize,
    dup_handle: KernelHandle,
    kind: ElidedQuantizeKind,
}

#[derive(Debug, Clone, Copy)]
struct ElidedFattnCombineRule {
    tile_idx: usize,
    tile_handle: KernelHandle,
    tile_parsed: ParsedGgmlFattnTileSymbol,
    tile_pos: usize,
    combine_pos: usize,
    combine_idx: usize,
    combine_handle: KernelHandle,
}

#[derive(Debug, Clone)]
struct FusedQkvQuantizeRecipe {
    quant_nodes: Vec<(usize, KernelHandle)>,
    after_pos: usize,
}

#[derive(Debug, Clone)]
enum PacketRecipeKind {
    RegularKernel {
        node_idx: usize,
        orig_handle: KernelHandle,
        dispatched_base_handle: KernelHandle,
        wp_candidate: Option<(KernelHandle, u32)>,
        active_meta: KernelMetadata,
        arg0_ptr_override: Option<(u64, u64)>,
    },
    NativeRmsNormQ8_1 {
        rms_idx: usize,
        rms_orig_handle: KernelHandle,
        quant_idx: usize,
        quant_orig_handle: KernelHandle,
        native_meta: KernelMetadata,
    },
    NativeRmsNormQ8_1Direct {
        rms_idx: usize,
        rms_orig_handle: KernelHandle,
        native_meta: KernelMetadata,
    },
    NativeFattnCombineQ8_1 {
        fc_idx: usize,
        fc_orig_handle: KernelHandle,
        quant_idx: usize,
        quant_orig_handle: KernelHandle,
        native_meta: KernelMetadata,
        vy_override: Option<u64>,
    },
    NativeMmvqGluQ8_1 {
        mmvq_idx: usize,
        mmvq_orig_handle: KernelHandle,
        parsed: ParsedGgmlMmvqSymbol,
        quant_idx: usize,
        quant_orig_handle: KernelHandle,
        native_meta: KernelMetadata,
        vy_override: Option<u64>,
        dst_dead_after_pos: usize,
    },
    NativeRopeQkSetRowsV {
        q_rope_idx: usize,
        q_rope_orig_handle: KernelHandle,
        k_rope_idx: usize,
        k_rope_orig_handle: KernelHandle,
        v_set_idx: usize,
        v_set_orig_handle: KernelHandle,
        q_src_override: Option<(u64, u64)>,
        native_meta: KernelMetadata,
    },
    NativeMmq {
        node_idx: usize,
        orig_handle: KernelHandle,
        parsed: ParsedGgmlMmqSymbol,
        variant: MmqTileVariant,
        had_split_k: bool,
        native_meta: KernelMetadata,
    },
    NativeMmqClear {
        node_idx: usize,
        orig_handle: KernelHandle,
        parsed: ParsedGgmlMmqSymbol,
        memop_meta: KernelMetadata,
    },
    NativeMmqGlu {
        node_a_idx: usize,
        node_b_idx: usize,
        swiglu_idx: usize,
        handle_a: KernelHandle,
        handle_b: KernelHandle,
        swiglu_handle: KernelHandle,
        parsed_a: ParsedGgmlMmqSymbol,
        parsed_b: ParsedGgmlMmqSymbol,
        a_is_gate: bool,
        dup_quant: Option<(usize, KernelHandle, usize)>,
        src_quant_idx: Option<usize>,
        fixup_a: Option<(usize, KernelHandle)>,
        fixup_b: Option<(usize, KernelHandle)>,
        dst_dead_after_pos: usize,
        native_meta: KernelMetadata,
    },
    NativeGgmlFattn {
        tile_idx: usize,
        tile_handle: KernelHandle,
        tile_parsed: ParsedGgmlFattnTileSymbol,
        combine_idx: Option<usize>,
        combine_handle: Option<KernelHandle>,
        native_meta: KernelMetadata,
    },
    NativeMmvqSingle {
        node_idx: usize,
        orig_handle: KernelHandle,
        parsed: ParsedGgmlMmvqSymbol,
        width: MmvqWaveWidth,
        native_meta: KernelMetadata,
        fused_quantize: Option<(usize, KernelHandle, usize)>,
        vy_override: Option<(u64, usize, KernelHandle, usize)>,
    },
    NativeMmvqQkv {
        node_indices: [usize; 3],
        count: usize,
        orig_handles: [KernelHandle; 3],
        parsed: ParsedGgmlMmvqSymbol,
        width: MmvqWaveWidth,
        native_meta: KernelMetadata,
        fused_quantize: Option<FusedQkvQuantizeRecipe>,
        interleaved_rope_idx: Option<usize>,
        q_dst_override: Option<(u64, usize)>,
    },
    GpuMemopDtoD {
        node_idx: usize,
        elem_bytes: usize,
        memop_meta: KernelMetadata,
    },
    GpuMemopMemset {
        node_idx: usize,
        is_d8: bool,
        memop_meta: KernelMetadata,
    },
    FrozenFusedNodes {
        snapshots: Vec<FrozenKernelSnapshot>,
        fused_kernargs: Vec<u8>,
    },
    Barrier {
        node_idx: usize,
    },
}

#[derive(Debug, Clone)]
struct PacketRecipe {
    ka_offset: usize,
    ka_capacity: usize,
    kind: PacketRecipeKind,
}

#[derive(Debug, Clone)]
enum BakedStepRecipe {
    AqlBatch(Vec<PacketRecipe>),
    HostMemcpyDtoD { node_idx: usize },
    HostMemsetD8 { node_idx: usize },
    HostMemsetD32 { node_idx: usize },
    HostNativeMmqClear {
        node_idx: usize,
        orig_handle: KernelHandle,
        parsed: ParsedGgmlMmqSymbol,
    },
    HostMemcpyHtoD { node_idx: usize },
    HostMemcpyHtoDLive { node_idx: usize },
    HostMemcpyDtoH { node_idx: usize },
    HostMemcpyHtoH { node_idx: usize },
}

enum StagedStep {
    Kernel {
        kernel_handle: KernelHandle,
        metadata: KernelMetadata,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        access: StepAccessProfile,
        recipe: Box<PacketRecipeKind>,
    },
    MemcpyDtoD {
        node_idx: usize,
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        node_idx: usize,
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        node_idx: usize,
        dst: u64,
        value: u32,
        count: usize,
    },
    NativeMmqClear {
        node_idx: usize,
        orig_handle: KernelHandle,
        parsed: ParsedGgmlMmqSymbol,
        dst: u64,
        count: usize,
    },
    MemcpyHtoD {
        node_idx: usize,
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        node_idx: usize,
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        node_idx: usize,
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        node_idx: usize,
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
    Barrier {
        node_idx: usize,
    },
}

fn match_transient_alloc(val: u64, transients: &[TransientAlloc]) -> Option<(usize, u64)> {
    if val == 0 {
        return None;
    }
    for (idx, ta) in transients.iter().enumerate() {
        let end = ta.logical_ptr.saturating_add(ta.size as u64);
        if val >= ta.logical_ptr && val < end {
            return Some((idx, val - ta.logical_ptr));
        }
    }
    None
}

fn kernarg_pointer_slot_offsets(meta: &KernelMetadata, kernarg_len: usize) -> Vec<usize> {
    let mut offsets = Vec::new();
    if !meta.args.is_empty() {
        for arg in &meta.args {
            if arg.size >= 8 {
                let start = arg.offset as usize;
                let end = start.saturating_add(arg.size as usize).min(kernarg_len);
                if end < start.saturating_add(8) {
                    continue;
                }
                if arg.size == 8 {
                    offsets.push(start);
                } else {
                    for off in start..=(end - 8) {
                        if off % 8 == 0 || off == start {
                            offsets.push(off);
                        }
                    }
                }
            }
        }
    } else if kernarg_len >= 8 {
        offsets.extend((0..=(kernarg_len - 8)).step_by(8));
    }
    offsets
}

fn compute_transient_liveness(
    staged_steps: &[StagedStep],
    transients: &[TransientAlloc],
) -> Vec<LivenessInterval> {
    let mut spans: Vec<Option<(usize, usize)>> = vec![None; transients.len()];
    let mut record_touch = |step_idx: usize, addr: u64| {
        if let Some((buf_idx, _)) = match_transient_alloc(addr, transients) {
            spans[buf_idx] = Some(match spans[buf_idx] {
                Some((b, d)) => (b.min(step_idx), d.max(step_idx)),
                None => (step_idx, step_idx),
            });
        }
    };

    for (step_idx, step) in staged_steps.iter().enumerate() {
        match step {
            StagedStep::Kernel {
                metadata,
                kernarg_bytes,
                ..
            } => {
                for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                    let s = &kernarg_bytes[off..off + 8];
                    let val =
                        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    record_touch(step_idx, val);
                }
            }
            StagedStep::MemcpyDtoD { dst, src, .. } => {
                record_touch(step_idx, *dst);
                record_touch(step_idx, *src);
            }
            StagedStep::MemsetD8 { dst, .. }
            | StagedStep::MemsetD32 { dst, .. }
            | StagedStep::NativeMmqClear { dst, .. }
            | StagedStep::MemcpyHtoD { dst, .. }
            | StagedStep::MemcpyHtoDLive { dst, .. } => {
                record_touch(step_idx, *dst);
            }
            StagedStep::MemcpyDtoH { src, .. } => {
                record_touch(step_idx, *src);
            }
            StagedStep::MemcpyHtoH { .. } | StagedStep::Barrier { .. } => {}
        }
    }

    transients
        .iter()
        .zip(spans)
        .map(|(ta, span)| LivenessInterval {
            logical_ptr: ta.logical_ptr,
            size: ta.size,
            span,
        })
        .collect()
}

fn rewrite_staged_transient_pointers(
    staged_steps: &mut [StagedStep],
    transients: &[TransientAlloc],
    plan: &ActivationAliasPlan,
    pool_base: u64,
) -> Result<(), RuntimeError> {
    let translate = |addr: u64| -> Result<u64, RuntimeError> {
        let Some((buf_idx, intra_off)) = match_transient_alloc(addr, transients) else {
            return Ok(addr);
        };
        let phys_off = plan.placements[buf_idx].physical_offset.ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "referenced transient buffer missing physical offset assignment".to_owned(),
            )
        })?;
        pool_base
            .checked_add(phys_off as u64)
            .and_then(|p| p.checked_add(intra_off))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("aliased physical address overflow".to_owned())
            })
    };

    for step in staged_steps {
        match step {
            StagedStep::Kernel {
                metadata,
                kernarg_bytes,
                ..
            } => {
                for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                    let s = &kernarg_bytes[off..off + 8];
                    let val =
                        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    let new_val = translate(val)?;
                    if new_val != val {
                        kernarg_bytes[off..off + 8].copy_from_slice(&new_val.to_le_bytes());
                    }
                }
            }
            StagedStep::MemcpyDtoD { dst, src, .. } => {
                *dst = translate(*dst)?;
                *src = translate(*src)?;
            }
            StagedStep::MemsetD8 { dst, .. }
            | StagedStep::MemsetD32 { dst, .. }
            | StagedStep::NativeMmqClear { dst, .. }
            | StagedStep::MemcpyHtoD { dst, .. }
            | StagedStep::MemcpyHtoDLive { dst, .. } => {
                *dst = translate(*dst)?;
            }
            StagedStep::MemcpyDtoH { src, .. } => {
                *src = translate(*src)?;
            }
            StagedStep::MemcpyHtoH { .. } | StagedStep::Barrier { .. } => {}
        }
    }
    Ok(())
}

fn apply_graph_warp_pack(
    warp_pack_allowed: bool,
    base_handle: KernelHandle,
    wp_cand: Option<(KernelHandle, u32)>,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
) -> (KernelHandle, [u32; 3], [u32; 3], Option<u32>) {
    if warp_pack_allowed
        && shared_mem == 0
        && block_dim == [32, 1, 1]
        && grid_dim[0] >= 2
        && grid_dim[0].is_multiple_of(2)
    {
        if let Some((wp_handle, wp_lds)) = wp_cand {
            return (
                wp_handle,
                [grid_dim[0] / 2, grid_dim[1], grid_dim[2]],
                [64, 1, 1],
                Some(wp_lds),
            );
        }
    }
    (base_handle, grid_dim, block_dim, None)
}

fn repack_kernargs_if_needed(
    orig_meta: &KernelMetadata,
    target_meta: &KernelMetadata,
    kernarg_bytes: &[u8],
    raw_args: Option<&[Vec<u8>]>,
) -> Result<Vec<u8>, RuntimeError> {
    if let Some(raw) = raw_args {
        if target_meta.args != orig_meta.args
            || target_meta.kernarg_segment_size != orig_meta.kernarg_segment_size
        {
            let refs: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
            return pack_kernargs(target_meta, &refs);
        }
    } else if target_meta.args != orig_meta.args
        || target_meta.kernarg_segment_size != orig_meta.kernarg_segment_size
    {
        let mut extracted: Vec<&[u8]> = Vec::with_capacity(orig_meta.args.len());
        for arg_meta in &orig_meta.args {
            let s = arg_meta.offset as usize;
            let e = s.saturating_add(arg_meta.size as usize);
            let slice = kernarg_bytes.get(s..e).ok_or_else(|| {
                RuntimeError::InvalidArgument(
                    "kernarg slice out of bounds during Tier 1 repack".to_owned(),
                )
            })?;
            extracted.push(slice);
        }
        return pack_kernargs(target_meta, &extracted);
    }
    Ok(kernarg_bytes.to_vec())
}

const MAX_FUSED_QUANTIZE_ROWS: u32 = 1_216;
const MAX_FUSED_QUANTIZE_NCOLS: u32 = 5_120;
const ALT_VY_SCRATCH_BYTES: usize = 32_768;
const ALT_Q_SCRATCH_BYTES: usize = 32_768;

const fn dyn_lds_vy_bytes(width: MmvqWaveWidth, ncols_x: u32) -> u32 {
    match width {
        // The reduction scratch (16 bytes on Wave32) is already in kernel metadata.
        MmvqWaveWidth::W64 => ncols_x.div_ceil(32) * 36,
        MmvqWaveWidth::W256 => 0,
    }
}

#[derive(Clone, PartialEq, Eq)]
enum NodeUpdateKey {
    Kernel {
        orig_handle: KernelHandle,
        promoted_handle: Option<KernelHandle>,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Option<Vec<Vec<u8>>>,
    },
    MemcpyDtoD {
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        dst: u64,
        value: u32,
        count: usize,
    },
    MemcpyHtoD {
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
    Barrier,
}

impl NodeUpdateKey {
    fn from_node(
        node: &GraphNode,
        mut lookup_promoted: impl FnMut(KernelHandle) -> Option<KernelHandle>,
    ) -> Self {
        match node {
            GraphNode::KernelLaunch {
                kernel_handle,
                grid_dim,
                block_dim,
                shared_mem,
                kernarg_bytes,
                raw_args,
                ..
            } => Self::Kernel {
                orig_handle: *kernel_handle,
                promoted_handle: lookup_promoted(*kernel_handle),
                grid_dim: *grid_dim,
                block_dim: *block_dim,
                shared_mem: *shared_mem,
                kernarg_bytes: kernarg_bytes.clone(),
                raw_args: raw_args.clone(),
            },
            GraphNode::MemcpyDtoD { dst, src, len } => Self::MemcpyDtoD {
                dst: *dst,
                src: *src,
                len: *len,
            },
            GraphNode::MemsetD8 { dst, value, count } => Self::MemsetD8 {
                dst: *dst,
                value: *value,
                count: *count,
            },
            GraphNode::MemsetD32 { dst, value, count } => Self::MemsetD32 {
                dst: *dst,
                value: *value,
                count: *count,
            },
            GraphNode::MemcpyHtoD { dst, data } => Self::MemcpyHtoD {
                dst: *dst,
                data: data.clone(),
            },
            GraphNode::MemcpyHtoDLive {
                dst,
                src_host_addr,
                len,
            } => Self::MemcpyHtoDLive {
                dst: *dst,
                src_host_addr: *src_host_addr,
                len: *len,
            },
            GraphNode::MemcpyDtoH {
                dst_host_addr,
                src,
                len,
            } => Self::MemcpyDtoH {
                dst_host_addr: *dst_host_addr,
                src: *src,
                len: *len,
            },
            GraphNode::MemcpyHtoH {
                dst_host_addr,
                src_host_addr,
                len,
            } => Self::MemcpyHtoH {
                dst_host_addr: *dst_host_addr,
                src_host_addr: *src_host_addr,
                len: *len,
            },
            GraphNode::Barrier => Self::Barrier,
        }
    }

    fn matches_node(
        &self,
        node: &GraphNode,
        mut lookup_promoted: impl FnMut(KernelHandle) -> Option<KernelHandle>,
    ) -> bool {
        match (self, node) {
            (
                Self::Kernel {
                    orig_handle,
                    promoted_handle,
                    grid_dim,
                    block_dim,
                    shared_mem,
                    kernarg_bytes,
                    raw_args,
                },
                GraphNode::KernelLaunch {
                    kernel_handle,
                    grid_dim: ng,
                    block_dim: nb,
                    shared_mem: ns,
                    kernarg_bytes: nka,
                    raw_args: nra,
                    ..
                },
            ) => {
                orig_handle == kernel_handle
                    && grid_dim == ng
                    && block_dim == nb
                    && shared_mem == ns
                    && kernarg_bytes == nka
                    && raw_args == nra
                    && *promoted_handle == lookup_promoted(*kernel_handle)
            }
            (
                Self::MemcpyDtoD { dst, src, len },
                GraphNode::MemcpyDtoD {
                    dst: nd,
                    src: ns,
                    len: nl,
                },
            ) => dst == nd && src == ns && len == nl,
            (
                Self::MemsetD8 { dst, value, count },
                GraphNode::MemsetD8 {
                    dst: nd,
                    value: nv,
                    count: nc,
                },
            ) => dst == nd && value == nv && count == nc,
            (
                Self::MemsetD32 { dst, value, count },
                GraphNode::MemsetD32 {
                    dst: nd,
                    value: nv,
                    count: nc,
                },
            ) => dst == nd && value == nv && count == nc,
            (Self::MemcpyHtoD { dst, data }, GraphNode::MemcpyHtoD { dst: nd, data: ndt }) => {
                dst == nd && data == ndt
            }
            (
                Self::MemcpyHtoDLive {
                    dst,
                    src_host_addr,
                    len,
                },
                GraphNode::MemcpyHtoDLive {
                    dst: nd,
                    src_host_addr: ns,
                    len: nl,
                },
            ) => dst == nd && src_host_addr == ns && len == nl,
            (
                Self::MemcpyDtoH {
                    dst_host_addr,
                    src,
                    len,
                },
                GraphNode::MemcpyDtoH {
                    dst_host_addr: nd,
                    src: ns,
                    len: nl,
                },
            ) => dst_host_addr == nd && src == ns && len == nl,
            (
                Self::MemcpyHtoH {
                    dst_host_addr,
                    src_host_addr,
                    len,
                },
                GraphNode::MemcpyHtoH {
                    dst_host_addr: nd,
                    src_host_addr: ns,
                    len: nl,
                },
            ) => dst_host_addr == nd && src_host_addr == ns && len == nl,
            (Self::Barrier, GraphNode::Barrier) => true,
            _ => false,
        }
    }
}

fn packet_recipe_unchanged(
    kind: &PacketRecipeKind,
    expected_topo: &[usize],
    changed_nodes: &[bool],
) -> bool {
    match kind {
        PacketRecipeKind::RegularKernel { node_idx, .. }
        | PacketRecipeKind::GpuMemopDtoD { node_idx, .. }
        | PacketRecipeKind::GpuMemopMemset { node_idx, .. }
        | PacketRecipeKind::NativeRmsNormQ8_1Direct {
            rms_idx: node_idx, ..
        }
        | PacketRecipeKind::Barrier { node_idx } => !changed_nodes[*node_idx],
        PacketRecipeKind::NativeRmsNormQ8_1 {
            rms_idx, quant_idx, ..
        }
        | PacketRecipeKind::NativeFattnCombineQ8_1 {
            fc_idx: rms_idx,
            quant_idx,
            ..
        }
        | PacketRecipeKind::NativeMmvqGluQ8_1 {
            mmvq_idx: rms_idx,
            quant_idx,
            ..
        } => !changed_nodes[*rms_idx] && !changed_nodes[*quant_idx],
        PacketRecipeKind::NativeRopeQkSetRowsV {
            q_rope_idx,
            k_rope_idx,
            v_set_idx,
            ..
        } => !changed_nodes[*q_rope_idx] && !changed_nodes[*k_rope_idx] && !changed_nodes[*v_set_idx],
        PacketRecipeKind::NativeMmq { node_idx, .. }
        | PacketRecipeKind::NativeMmqClear { node_idx, .. } => !changed_nodes[*node_idx],
        PacketRecipeKind::NativeGgmlFattn {
            tile_idx,
            combine_idx,
            ..
        } => {
            !changed_nodes[*tile_idx] && combine_idx.is_none_or(|cidx| !changed_nodes[cidx])
        }
        PacketRecipeKind::NativeMmqGlu {
            node_a_idx,
            node_b_idx,
            swiglu_idx,
            dup_quant,
            src_quant_idx,
            fixup_a,
            fixup_b,
            dst_dead_after_pos,
            ..
        } => {
            if changed_nodes[*node_a_idx]
                || changed_nodes[*node_b_idx]
                || changed_nodes[*swiglu_idx]
                || expected_topo[*dst_dead_after_pos..]
                    .iter()
                    .any(|&i| changed_nodes[i])
            {
                return false;
            }
            if fixup_a.is_some_and(|(fi, _)| changed_nodes[fi])
                || fixup_b.is_some_and(|(fi, _)| changed_nodes[fi])
            {
                return false;
            }
            if let Some((_, _, prod_after_pos)) = *dup_quant {
                if src_quant_idx.is_some_and(|si| changed_nodes[si])
                    || expected_topo[prod_after_pos.saturating_sub(1)..]
                        .iter()
                        .any(|&i| changed_nodes[i])
                {
                    return false;
                }
            }
            true
        }
        PacketRecipeKind::NativeMmvqSingle {
            node_idx,
            fused_quantize,
            vy_override,
            ..
        } => {
            if changed_nodes[*node_idx] {
                return false;
            }
            if let Some((q_idx, _, after_pos)) = *fused_quantize {
                if changed_nodes[q_idx]
                    || expected_topo[after_pos..].iter().any(|&i| changed_nodes[i])
                {
                    return false;
                }
            }
            if let Some((_, q_idx, _, after_pos)) = *vy_override {
                if changed_nodes[q_idx]
                    || expected_topo[after_pos..].iter().any(|&i| changed_nodes[i])
                {
                    return false;
                }
            }
            true
        }
        PacketRecipeKind::NativeMmvqQkv {
            node_indices,
            count,
            fused_quantize,
            interleaved_rope_idx,
            q_dst_override,
            ..
        } => {
            if node_indices[..*count].iter().any(|&i| changed_nodes[i]) {
                return false;
            }
            if interleaved_rope_idx.is_some_and(|ri| changed_nodes[ri]) {
                return false;
            }
            if let Some((_, after_pos)) = *q_dst_override {
                if expected_topo[after_pos..].iter().any(|&i| changed_nodes[i]) {
                    return false;
                }
            }
            if let Some(qr) = fused_quantize {
                if qr.quant_nodes.iter().any(|&(qi, _)| changed_nodes[qi])
                    || expected_topo[qr.after_pos..]
                        .iter()
                        .any(|&i| changed_nodes[i])
                {
                    return false;
                }
            }
            true
        }
        PacketRecipeKind::FrozenFusedNodes { snapshots, .. } => {
            snapshots.iter().all(|s| !changed_nodes[s.node_idx])
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DecodedRmsNormF32MultiRow {
    orig_handle: KernelHandle,
    x_ptr: u64,
    dst_ptr: u64,
    mul_ptr: u64,
    add_ptr: u64,
    ncols: u32,
    nrows: u32,
    x_bytes: u64,
    dst_bytes: u64,
    mul_bytes: u64,
    add_bytes: u64,
    eps: f32,
    scale_out: f32,
    convert_q8_1_ptr: u64,
    convert_q8_1_bytes: u64,
}

impl DecodedRmsNormF32MultiRow {
    fn x_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.x_ptr, self.x_bytes)
    }

    fn dst_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.dst_ptr, self.dst_bytes)
    }

    fn mul_interval(self) -> Option<ByteInterval> {
        (self.mul_ptr != 0).then(|| ByteInterval::from_base_len(self.mul_ptr, self.mul_bytes))
    }

    fn add_interval(self) -> Option<ByteInterval> {
        (self.add_ptr != 0).then(|| ByteInterval::from_base_len(self.add_ptr, self.add_bytes))
    }

    fn access_profile(self) -> StepAccessProfile {
        let mut reads = Vec::with_capacity(3);
        reads.push(self.x_interval());
        if let Some(m) = self.mul_interval() {
            reads.push(m);
        }
        if let Some(ad) = self.add_interval() {
            reads.push(ad);
        }
        let mut writes = Vec::with_capacity(2);
        writes.push(self.dst_interval());
        if self.convert_q8_1_ptr != 0 {
            writes.push(ByteInterval::from_base_len(
                self.convert_q8_1_ptr,
                self.convert_q8_1_bytes,
            ));
        }
        StepAccessProfile::exact(reads, writes)
    }
}

#[derive(Debug, Clone, Copy)]
struct DecodedRmsNormF32 {
    orig_handle: KernelHandle,
    x_ptr: u64,
    dst_ptr: u64,
    mul_ptr: u64,
    add_ptr: u64,
    ncols: u32,
    eps: f32,
    scale_out: f32,
    convert_q8_1_ptr: u64,
}

fn decode_ggml_rms_norm_f32_params(
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    ir_kernel: Option<&IrKernel>,
    grid_dim: [u32; 3],
    kernarg_bytes: &[u8],
) -> Option<DecodedRmsNormF32MultiRow> {
    if grid_dim[0] == 0 || grid_dim[1] != 1 || grid_dim[2] != 1 {
        return None;
    }
    let map = amda_compiler::fingerprint_ggml_rms_norm_f32(&metadata.name, metadata, ir_kernel)?;
    let a = &metadata.args;
    let x_ptr = read_ka_u64(kernarg_bytes, a[map.x_idx].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[map.dst_idx].offset as usize)?;
    let ncols = read_ka_u32(kernarg_bytes, a[map.ncols_idx].offset as usize)?;
    let nchannels = read_ka_u32(kernarg_bytes, a[map.nchannels_idx].offset as usize)?;
    let nsamples = read_ka_u32(kernarg_bytes, a[map.nsamples_idx].offset as usize)?;
    let stride_row = read_ka_u64(kernarg_bytes, a[map.stride_row_idx].offset as usize)? as i64;
    let eps = f32::from_bits(read_ka_u32(kernarg_bytes, a[map.eps_idx].offset as usize)?);
    let nrows = grid_dim[0];
    if x_ptr == 0
        || dst_ptr == 0
        || ncols == 0
        || !ncols.is_multiple_of(32)
        || nchannels != 1
        || nsamples != 1
        || stride_row < 0
        || (nrows > 1 && stride_row < i64::from(ncols))
    {
        return None;
    }
    let (mul_ptr, mul_bytes) = if map.do_mul {
        let p = read_ka_u64(kernarg_bytes, a[map.mul_ptr_idx].offset as usize)?;
        let mul_stride_row =
            read_ka_u64(kernarg_bytes, a[map.mul_stride_row_idx].offset as usize)? as i64;
        let mul_ncols = read_ka_u32(kernarg_bytes, a[map.mul_ncols_u3_idx].offset as usize + 8)?;
        let mul_nrows = read_ka_u32(kernarg_bytes, a[map.mul_nrows_u3_idx].offset as usize + 8)?;
        if p == 0 || mul_ncols < ncols || mul_nrows == 0 || mul_stride_row < 0 {
            return None;
        }
        let span = u64::from(mul_nrows.min(nrows).saturating_sub(1))
            .saturating_mul(mul_stride_row as u64)
            .saturating_add(u64::from(ncols))
            .saturating_mul(4);
        (p, span)
    } else {
        (0, 0)
    };
    let (add_ptr, add_bytes) = if map.do_add {
        let p = read_ka_u64(kernarg_bytes, a[map.add_ptr_idx].offset as usize)?;
        let add_stride_row =
            read_ka_u64(kernarg_bytes, a[map.add_stride_row_idx].offset as usize)? as i64;
        let add_ncols = read_ka_u32(kernarg_bytes, a[map.add_ncols_u3_idx].offset as usize + 8)?;
        let add_nrows = read_ka_u32(kernarg_bytes, a[map.add_nrows_u3_idx].offset as usize + 8)?;
        if p == 0 || add_ncols < ncols || add_nrows == 0 || add_stride_row < 0 {
            return None;
        }
        let span = u64::from(add_nrows.min(nrows).saturating_sub(1))
            .saturating_mul(add_stride_row as u64)
            .saturating_add(u64::from(ncols))
            .saturating_mul(4);
        (p, span)
    } else {
        (0, 0)
    };
    let scale_out = if map.do_scale {
        f32::from_bits(read_ka_u32(kernarg_bytes, a[map.scale_out_idx].offset as usize)?)
    } else {
        1.0
    };
    let x_bytes = u64::from(nrows.saturating_sub(1))
        .saturating_mul(stride_row as u64)
        .saturating_add(u64::from(ncols))
        .saturating_mul(4);
    let dst_bytes = u64::from(nrows)
        .saturating_mul(u64::from(ncols))
        .saturating_mul(4);
    let (convert_q8_1_ptr, convert_q8_1_bytes) = if let Some(c_idx) = map.convert_dst_idx {
        let c_ptr = read_ka_u64(kernarg_bytes, a[c_idx].offset as usize)?;
        let c_stride_row = read_ka_u64(kernarg_bytes, a[c_idx].offset as usize + 8)? as i64;
        if c_ptr == 0
            || c_stride_row < 0
            || (nrows > 1 && c_stride_row < i64::from(ncols / 32))
        {
            return None;
        }
        let c_bytes = u64::from(nrows.saturating_sub(1))
            .saturating_mul(c_stride_row as u64)
            .saturating_add(u64::from(ncols / 32))
            .saturating_mul(36);
        (c_ptr, c_bytes)
    } else {
        (0, 0)
    };
    Some(DecodedRmsNormF32MultiRow {
        orig_handle: kernel_handle,
        x_ptr,
        dst_ptr,
        mul_ptr,
        add_ptr,
        ncols,
        nrows,
        x_bytes,
        dst_bytes,
        mul_bytes,
        add_bytes,
        eps,
        scale_out,
        convert_q8_1_ptr,
        convert_q8_1_bytes,
    })
}

fn decode_ggml_rms_norm_f32_multi_node(node: &GraphNode) -> Option<DecodedRmsNormF32MultiRow> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        ir_kernel,
        grid_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_rms_norm_f32_params(
        *kernel_handle,
        metadata,
        ir_kernel.as_deref(),
        *grid_dim,
        kernarg_bytes,
    )
}

fn decode_ggml_rms_norm_f32_node(node: &GraphNode) -> Option<DecodedRmsNormF32> {
    let dec = decode_ggml_rms_norm_f32_multi_node(node)?;
    if dec.nrows != 1 {
        return None;
    }
    Some(DecodedRmsNormF32 {
        orig_handle: dec.orig_handle,
        x_ptr: dec.x_ptr,
        dst_ptr: dec.dst_ptr,
        mul_ptr: dec.mul_ptr,
        add_ptr: dec.add_ptr,
        ncols: dec.ncols,
        eps: dec.eps,
        scale_out: dec.scale_out,
        convert_q8_1_ptr: dec.convert_q8_1_ptr,
    })
}

fn validate_rms_norm_q8_1_direct(rms: &DecodedRmsNormF32) -> bool {
    if rms.convert_q8_1_ptr == 0 {
        return false;
    }
    let f32_bytes = u64::from(rms.ncols).saturating_mul(4);
    let q8_bytes = u64::from(rms.ncols / 32).saturating_mul(36);
    let vy_iv = ByteInterval::from_base_len(rms.convert_q8_1_ptr, q8_bytes);
    if ByteInterval::from_base_len(rms.x_ptr, f32_bytes).overlaps(vy_iv)
        || ByteInterval::from_base_len(rms.dst_ptr, f32_bytes).overlaps(vy_iv)
    {
        return false;
    }
    if rms.mul_ptr != 0 && ByteInterval::from_base_len(rms.mul_ptr, f32_bytes).overlaps(vy_iv) {
        return false;
    }
    if rms.add_ptr != 0 && ByteInterval::from_base_len(rms.add_ptr, f32_bytes).overlaps(vy_iv) {
        return false;
    }
    if rms.dst_ptr != rms.x_ptr
        && ByteInterval::from_base_len(rms.dst_ptr, f32_bytes)
            .overlaps(ByteInterval::from_base_len(rms.x_ptr, f32_bytes))
    {
        return false;
    }
    true
}

fn rms_norm_q8_1_direct_access_profile(rms: &DecodedRmsNormF32) -> StepAccessProfile {
    let f32_bytes = u64::from(rms.ncols).saturating_mul(4);
    let q8_bytes = u64::from(rms.ncols / 32).saturating_mul(36);
    let mut reads = Vec::with_capacity(3);
    reads.push(ByteInterval::from_base_len(rms.x_ptr, f32_bytes));
    if rms.mul_ptr != 0 {
        reads.push(ByteInterval::from_base_len(rms.mul_ptr, f32_bytes));
    }
    if rms.add_ptr != 0 {
        reads.push(ByteInterval::from_base_len(rms.add_ptr, f32_bytes));
    }
    let writes = vec![
        ByteInterval::from_base_len(rms.dst_ptr, f32_bytes),
        ByteInterval::from_base_len(rms.convert_q8_1_ptr, q8_bytes),
    ];
    StepAccessProfile::exact(reads, writes)
}

fn validate_rms_norm_quantize_pair(rms: &DecodedRmsNormF32, q0: &DecodedQuantizeQ8_1) -> bool {
    if q0.x_ptr != rms.dst_ptr || q0.ne00 != rms.ncols || q0.ne0 > u64::from(u32::MAX) {
        return false;
    }
    let f32_bytes = u64::from(rms.ncols).saturating_mul(4);
    let vy_iv = q0.vy_interval();
    if ByteInterval::from_base_len(rms.x_ptr, f32_bytes).overlaps(vy_iv)
        || ByteInterval::from_base_len(rms.dst_ptr, f32_bytes).overlaps(vy_iv)
    {
        return false;
    }
    if rms.mul_ptr != 0 && ByteInterval::from_base_len(rms.mul_ptr, f32_bytes).overlaps(vy_iv) {
        return false;
    }
    if rms.add_ptr != 0 && ByteInterval::from_base_len(rms.add_ptr, f32_bytes).overlaps(vy_iv) {
        return false;
    }
    if rms.dst_ptr != rms.x_ptr
        && ByteInterval::from_base_len(rms.dst_ptr, f32_bytes)
            .overlaps(ByteInterval::from_base_len(rms.x_ptr, f32_bytes))
    {
        return false;
    }
    true
}

fn rms_norm_q8_1_access_profile(
    rms: &DecodedRmsNormF32,
    q0: &DecodedQuantizeQ8_1,
) -> StepAccessProfile {
    let f32_bytes = u64::from(rms.ncols).saturating_mul(4);
    let mut reads = Vec::with_capacity(3);
    reads.push(ByteInterval::from_base_len(rms.x_ptr, f32_bytes));
    if rms.mul_ptr != 0 {
        reads.push(ByteInterval::from_base_len(rms.mul_ptr, f32_bytes));
    }
    if rms.add_ptr != 0 {
        reads.push(ByteInterval::from_base_len(rms.add_ptr, f32_bytes));
    }
    let writes = vec![
        ByteInterval::from_base_len(rms.dst_ptr, f32_bytes),
        q0.vy_interval(),
    ];
    StepAccessProfile::exact(reads, writes)
}

#[derive(Debug, Clone, Copy)]
struct DecodedFattnCombine {
    orig_handle: KernelHandle,
    vkq_parts_ptr: u64,
    vkq_meta_ptr: u64,
    dst_ptr: u64,
    d_head: u32,
    n_heads: u32,
    ncols: u32,
    parallel_blocks: u32,
}

#[derive(Debug, Clone, Copy)]
struct DecodedFattnTile {
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    mask_ptr: u64,
    sinks_ptr: u64,
    kv_max_ptr: u64,
    kv_rows_ptr: u64,
    dst_ptr: u64,
    dst_meta_ptr: u64,
    d_v: u32,
    ne00: u32,
    ne01_z: u32,
    ne02: u32,
    ne03: u32,
    parallel_blocks: u32,
}

impl DecodedFattnTile {
    fn q_interval(self) -> ByteInterval {
        let len = u64::from(self.ne00)
            .saturating_mul(u64::from(self.ne01_z))
            .saturating_mul(u64::from(self.ne02))
            .saturating_mul(u64::from(self.ne03))
            .saturating_mul(4);
        ByteInterval::from_base_len(self.q_ptr, len)
    }

    fn non_q_read_ptrs(self) -> [u64; 6] {
        [
            self.k_ptr,
            self.v_ptr,
            self.mask_ptr,
            self.sinks_ptr,
            self.kv_max_ptr,
            self.kv_rows_ptr,
        ]
    }

    fn dst_write_interval(self) -> Option<ByteInterval> {
        if self.dst_ptr == 0 || self.ne01_z == 0 || self.ne03 != 1 || self.parallel_blocks == 0 {
            return None;
        }
        let len = u64::from(self.d_v)
            .saturating_mul(u64::from(self.ne01_z))
            .saturating_mul(u64::from(self.ne02))
            .saturating_mul(u64::from(self.parallel_blocks))
            .saturating_mul(4);
        Some(ByteInterval::from_base_len(self.dst_ptr, len))
    }

    fn dst_meta_write_interval(self) -> Option<ByteInterval> {
        if self.dst_meta_ptr == 0
            || self.parallel_blocks <= 1
            || self.ne01_z == 0
            || self.ne03 != 1
        {
            return None;
        }
        let len = u64::from(self.ne01_z)
            .saturating_mul(u64::from(self.ne02))
            .saturating_mul(u64::from(self.parallel_blocks))
            .saturating_mul(8);
        Some(ByteInterval::from_base_len(self.dst_meta_ptr, len))
    }
}

fn decode_ggml_fattn_tile_node(node: &GraphNode) -> Option<DecodedFattnTile> {
    let GraphNode::KernelLaunch {
        metadata,
        grid_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    let rest = metadata.name.strip_prefix("_Z15flash_attn_tileILi")?;
    let dkq_digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if dkq_digits == 0 {
        return None;
    }
    let after_dkq = rest.get(dkq_digits..)?.strip_prefix("ELi")?;
    let dv_digits = after_dkq.bytes().take_while(u8::is_ascii_digit).count();
    if dv_digits == 0 || !after_dkq.get(dv_digits..).is_some_and(|s| s.starts_with('E')) {
        return None;
    }
    let d_v: u32 = after_dkq[..dv_digits].parse().ok()?;
    let a = &metadata.args;
    if a.len() < 19
        || a[0..9].iter().any(|arg| arg.size != 8)
        || a[15].size != 4
        || a[16].size != 12
        || a[17].size != 4
        || a[18].size != 4
    {
        return None;
    }
    let q_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let k_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let v_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let mask_ptr = read_ka_u64(kernarg_bytes, a[3].offset as usize)?;
    let sinks_ptr = read_ka_u64(kernarg_bytes, a[4].offset as usize)?;
    let kv_max_ptr = read_ka_u64(kernarg_bytes, a[5].offset as usize)?;
    let kv_rows_ptr = read_ka_u64(kernarg_bytes, a[6].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[7].offset as usize)?;
    let dst_meta_ptr = read_ka_u64(kernarg_bytes, a[8].offset as usize)?;
    let ne00 = read_ka_u32(kernarg_bytes, a[15].offset as usize)?;
    let ne01_z = read_ka_u32(kernarg_bytes, a[16].offset as usize + 8)?;
    let ne02 = read_ka_u32(kernarg_bytes, a[17].offset as usize)?;
    let ne03 = read_ka_u32(kernarg_bytes, a[18].offset as usize)?;
    if q_ptr == 0 || dst_ptr == 0 || ne00 == 0 || ne01_z == 0 || ne02 == 0 || ne03 == 0 {
        return None;
    }
    Some(DecodedFattnTile {
        q_ptr,
        k_ptr,
        v_ptr,
        mask_ptr,
        sinks_ptr,
        kv_max_ptr,
        kv_rows_ptr,
        dst_ptr,
        dst_meta_ptr,
        d_v,
        ne00,
        ne01_z,
        ne02,
        ne03,
        parallel_blocks: grid_dim[1],
    })
}

fn decode_ggml_fattn_combine_params(
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg_bytes: &[u8],
) -> Option<DecodedFattnCombine> {
    if grid_dim[0] != 1 || grid_dim[2] != 1 || grid_dim[1] == 0 || metadata.args.len() != 4 {
        return None;
    }
    let rest = metadata
        .name
        .strip_prefix("_Z26flash_attn_combine_resultsILi")?;
    let d_digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if d_digits == 0 {
        return None;
    }
    let d_head: u32 = rest[..d_digits].parse().ok()?;
    let _ = rest.get(d_digits..)?.strip_prefix("EEvPKfPK6float2Pfi")?;
    if d_head == 0 || d_head > 256 || !d_head.is_multiple_of(32) || block_dim != [d_head, 1, 1] {
        return None;
    }
    let n_heads = grid_dim[1];
    let ncols = d_head.checked_mul(n_heads)?;
    if ncols == 0 || ncols > 4096 || !ncols.is_multiple_of(32) {
        return None;
    }
    let a = &metadata.args;
    if a[0].size != 8 || a[1].size != 8 || a[2].size != 8 || a[3].size != 4 {
        return None;
    }
    let vkq_parts_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let vkq_meta_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let pb_i32 = read_ka_u32(kernarg_bytes, a[3].offset as usize)? as i32;
    if vkq_parts_ptr == 0 || vkq_meta_ptr == 0 || dst_ptr == 0 || pb_i32 <= 0 {
        return None;
    }
    Some(DecodedFattnCombine {
        orig_handle: kernel_handle,
        vkq_parts_ptr,
        vkq_meta_ptr,
        dst_ptr,
        d_head,
        n_heads,
        ncols,
        parallel_blocks: pb_i32 as u32,
    })
}

fn decode_ggml_fattn_combine_node(node: &GraphNode) -> Option<DecodedFattnCombine> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        grid_dim,
        block_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_fattn_combine_params(*kernel_handle, metadata, *grid_dim, *block_dim, kernarg_bytes)
}

fn validate_fattn_combine_quantize_pair(
    fc: &DecodedFattnCombine,
    q0: &DecodedQuantizeQ8_1,
) -> bool {
    if q0.x_ptr != fc.dst_ptr || q0.ne00 != fc.ncols || q0.ne0 > u64::from(u32::MAX) {
        return false;
    }
    let dst_iv = ByteInterval::from_base_len(fc.dst_ptr, u64::from(fc.ncols).saturating_mul(4));
    let parts_iv = ByteInterval::from_base_len(
        fc.vkq_parts_ptr,
        u64::from(fc.ncols)
            .saturating_mul(u64::from(fc.parallel_blocks))
            .saturating_mul(4),
    );
    let meta_iv = ByteInterval::from_base_len(
        fc.vkq_meta_ptr,
        u64::from(fc.n_heads)
            .saturating_mul(u64::from(fc.parallel_blocks))
            .saturating_mul(8),
    );
    let vy_iv = q0.vy_interval();
    !dst_iv.overlaps(parts_iv) && !dst_iv.overlaps(meta_iv) && !dst_iv.overlaps(vy_iv)
}

fn fattn_combine_vy_aliases_inputs(
    fc: &DecodedFattnCombine,
    q0: &DecodedQuantizeQ8_1,
) -> bool {
    let parts_iv = ByteInterval::from_base_len(
        fc.vkq_parts_ptr,
        u64::from(fc.ncols)
            .saturating_mul(u64::from(fc.parallel_blocks))
            .saturating_mul(4),
    );
    let meta_iv = ByteInterval::from_base_len(
        fc.vkq_meta_ptr,
        u64::from(fc.n_heads)
            .saturating_mul(u64::from(fc.parallel_blocks))
            .saturating_mul(8),
    );
    let vy_iv = q0.vy_interval();
    vy_iv.overlaps(parts_iv) || vy_iv.overlaps(meta_iv)
}

fn validate_fattn_wo_alt_vy_redirect(
    _fc: &DecodedFattnCombine,
    q0: &DecodedQuantizeQ8_1,
    wo_dec: &DecodedGgmlMmvqLaunch,
) -> bool {
    wo_dec.grid_dim[1] == 1
        && wo_dec.grid_dim[2] == 1
        && wo_dec.vy_ptr == q0.vy_ptr
        && wo_dec.ncols_x == q0.ne00
}

fn fattn_combine_q8_1_access_profile(
    fc: &DecodedFattnCombine,
    q0: &DecodedQuantizeQ8_1,
    vy_override: Option<u64>,
) -> StepAccessProfile {
    let reads = vec![
        ByteInterval::from_base_len(
            fc.vkq_parts_ptr,
            u64::from(fc.ncols)
                .saturating_mul(u64::from(fc.parallel_blocks))
                .saturating_mul(4),
        ),
        ByteInterval::from_base_len(
            fc.vkq_meta_ptr,
            u64::from(fc.n_heads)
                .saturating_mul(u64::from(fc.parallel_blocks))
                .saturating_mul(8),
        ),
    ];
    let vy_iv = ByteInterval::from_base_len(
        vy_override.unwrap_or(q0.vy_ptr),
        q0.vy_written_bytes(),
    );
    let writes = vec![
        ByteInterval::from_base_len(fc.dst_ptr, u64::from(fc.ncols).saturating_mul(4)),
        vy_iv,
    ];
    StepAccessProfile::exact(reads, writes)
}

fn node_may_clobber_intervals(
    node: &GraphNode,
    qlive: &DecodedQuantizeQ8_1,
    iv0: ByteInterval,
    iv1: ByteInterval,
) -> bool {
    let hits = |w: ByteInterval| -> bool { w.overlaps(iv0) || w.overlaps(iv1) };
    if let Some((_, _, dec)) = decode_graph_node_mmvq(node) {
        let prof = mmvq_1d_access_profile(&dec);
        return prof.unknown || prof.writes.into_iter().any(hits);
    }
    if let Some(rdec) = decode_ggml_rope_node(node) {
        if !rdec.has_set_rows {
            return hits(ByteInterval::from_base_len(rdec.dst_ptr, rdec.dst_bytes_1d));
        }
        return true;
    }
    if let Some(qn) = decode_ggml_quantize_q8_1_node(node) {
        if qn.same_operation(qlive) {
            return false;
        }
        return hits(qn.vy_interval());
    }
    if let Some(rms) = decode_ggml_rms_norm_f32_node(node) {
        return hits(ByteInterval::from_base_len(
            rms.dst_ptr,
            u64::from(rms.ncols).saturating_mul(4),
        ));
    }
    if let Some(fc) = decode_ggml_fattn_combine_node(node) {
        return hits(ByteInterval::from_base_len(
            fc.dst_ptr,
            u64::from(fc.ncols).saturating_mul(4),
        ));
    }
    true
}

#[derive(Debug, Clone, Copy)]
struct DecodedQuantizeQ8_1 {
    orig_handle: KernelHandle,
    x_ptr: u64,
    vy_ptr: u64,
    ne00: u32,
    ne0: u64,
}

impl DecodedQuantizeQ8_1 {
    fn x_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.x_ptr, u64::from(self.ne00).saturating_mul(4))
    }

    fn vy_written_bytes(self) -> u64 {
        self.ne0.div_ceil(32).saturating_mul(36)
    }

    fn vy_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.vy_ptr, self.vy_written_bytes())
    }

    fn same_operation(self, other: &Self) -> bool {
        self.orig_handle == other.orig_handle
            && self.x_ptr == other.x_ptr
            && self.vy_ptr == other.vy_ptr
            && self.ne00 == other.ne00
            && self.ne0 == other.ne0
    }
}

fn read_ka_u32(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_ka_u64(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn decode_ggml_quantize_q8_1_node(node: &GraphNode) -> Option<DecodedQuantizeQ8_1> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        ir_kernel,
        grid_dim,
        block_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    if grid_dim[1] != 1 || grid_dim[2] != 1 || *block_dim != [256, 1, 1] {
        return None;
    }
    let map = amda_compiler::fingerprint_ggml_quantize_q8_1(
        &metadata.name,
        metadata,
        ir_kernel.as_deref(),
    )?;
    let a = &metadata.args;
    let x_ptr = read_ka_u64(kernarg_bytes, a[map.x_idx].offset as usize)?;
    let vy_ptr = read_ka_u64(kernarg_bytes, a[map.vy_idx].offset as usize)?;
    let ne00_i64 = read_ka_u64(kernarg_bytes, a[map.ne00_idx].offset as usize)? as i64;
    let ne0_i64 = read_ka_u64(kernarg_bytes, a[map.ne0_idx].offset as usize)? as i64;
    let ne1 = read_ka_u32(kernarg_bytes, a[map.ne1_idx].offset as usize)?;
    let ne2_z = read_ka_u32(kernarg_bytes, a[map.ne2_u3_idx].offset as usize + 8)?;
    if x_ptr == 0
        || vy_ptr == 0
        || x_ptr == vy_ptr
        || ne00_i64 <= 0
        || ne00_i64 > i64::from(amda_compiler::q4_gemv::GGML_MMVQ_MAX_LDS_NCOLS)
        || ne0_i64 < ne00_i64
        || ne1 != 1
        || ne2_z == 0
    {
        return None;
    }
    let ne00 = ne00_i64 as u32;
    if !ne00.is_multiple_of(32)
        || u64::from(grid_dim[0]).saturating_mul(256) < u64::from(ne00)
    {
        return None;
    }
    Some(DecodedQuantizeQ8_1 {
        orig_handle: *kernel_handle,
        x_ptr,
        vy_ptr,
        ne00,
        ne0: ne0_i64 as u64,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodedQuantizeMmq {
    orig_handle: KernelHandle,
    x_ptr: u64,
    vy_ptr: u64,
    x_bytes: u64,
    vy_bytes: u64,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg: Vec<u8>,
}

impl DecodedQuantizeMmq {
    fn x_interval(&self) -> ByteInterval {
        ByteInterval::from_base_len(self.x_ptr, self.x_bytes)
    }

    fn vy_interval(&self) -> ByteInterval {
        ByteInterval::from_base_len(self.vy_ptr, self.vy_bytes)
    }

    fn same_operation(&self, other: &Self) -> bool {
        self.orig_handle == other.orig_handle
            && self.grid_dim == other.grid_dim
            && self.block_dim == other.block_dim
            && self.kernarg == other.kernarg
    }
    fn access_profile(&self) -> StepAccessProfile {
        StepAccessProfile::exact(vec![self.x_interval()], vec![self.vy_interval()])
    }
}

fn decode_ggml_quantize_mmq_params(
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg_bytes: &[u8],
) -> Option<DecodedQuantizeMmq> {
    if !metadata.name.starts_with("_Z17quantize_mmq_q8_1I")
        || !(metadata.args.len() == 10 || metadata.args.len() == 11)
    {
        return None;
    }
    let a = &metadata.args;
    if a[0..8].iter().any(|arg| arg.size != 8) || a[8..].iter().any(|arg| arg.size != 4) {
        return None;
    }
    let x_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let ids_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let vy_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let ne00 = read_ka_u64(kernarg_bytes, a[3].offset as usize)? as i64;
    let s01 = read_ka_u64(kernarg_bytes, a[4].offset as usize)? as i64;
    let s02 = read_ka_u64(kernarg_bytes, a[5].offset as usize)? as i64;
    let s03 = read_ka_u64(kernarg_bytes, a[6].offset as usize)? as i64;
    let ne0 = read_ka_u64(kernarg_bytes, a[7].offset as usize)? as i64;
    let ne1 = read_ka_u32(kernarg_bytes, a[8].offset as usize)? as i32;
    let ne2 = read_ka_u32(kernarg_bytes, a[9].offset as usize)? as i32;
    if x_ptr == 0
        || ids_ptr != 0
        || vy_ptr == 0
        || x_ptr == vy_ptr
        || ne00 <= 0
        || s01 < 0
        || s02 < 0
        || s03 < 0
        || ne0 <= 0
        || ne1 <= 0
        || ne2 <= 0
    {
        return None;
    }
    let span_elems = ((ne2 as u64).saturating_sub(1).saturating_mul(s02 as u64))
        .saturating_add((ne1 as u64).saturating_sub(1).saturating_mul(s01 as u64))
        .saturating_add(ne00 as u64);
    let x_bytes = span_elems.saturating_mul(4);
    let vy_bytes = (ne0 as u64)
        .div_ceil(128)
        .saturating_mul(144)
        .saturating_mul(ne1 as u64)
        .saturating_mul(ne2 as u64);
    Some(DecodedQuantizeMmq {
        orig_handle: kernel_handle,
        x_ptr,
        vy_ptr,
        x_bytes,
        vy_bytes,
        grid_dim,
        block_dim,
        kernarg: kernarg_bytes.to_vec(),
    })
}

fn decode_ggml_quantize_mmq_node(node: &GraphNode) -> Option<DecodedQuantizeMmq> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        grid_dim,
        block_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_quantize_mmq_params(*kernel_handle, metadata, *grid_dim, *block_dim, kernarg_bytes)
}

#[derive(Debug, Clone, Copy)]
struct DecodedBinBcastF32 {
    src0_ptr: u64,
    src1_ptr: u64,
    extra_src1_ptrs: [u64; 4],
    extra_src1_len: u8,
    dst_ptr: u64,
    src0_bytes: u64,
    src1_bytes: u64,
    dst_bytes: u64,
    dst_contiguous: bool,
}

impl DecodedBinBcastF32 {
    fn src0_interval(self) -> Option<ByteInterval> {
        (self.src0_ptr != 0).then(|| ByteInterval::from_base_len(self.src0_ptr, self.src0_bytes))
    }

    fn all_src1_intervals(self) -> [Option<ByteInterval>; 5] {
        let mut out = [None; 5];
        if self.src1_ptr != 0 {
            out[0] = Some(ByteInterval::from_base_len(self.src1_ptr, self.src1_bytes));
        }
        let n = usize::from(self.extra_src1_len).min(4);
        for (i, &ptr) in self.extra_src1_ptrs[..n].iter().enumerate() {
            if ptr != 0 {
                out[1 + i] = Some(ByteInterval::from_base_len(ptr, self.src1_bytes));
            }
        }
        out
    }

    fn dst_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.dst_ptr, self.dst_bytes)
    }

    fn access_profile(self) -> StepAccessProfile {
        let mut reads = Vec::with_capacity(6);
        if let Some(s0) = self.src0_interval() {
            reads.push(s0);
        }
        for iv in self.all_src1_intervals().into_iter().flatten() {
            reads.push(iv);
        }
        StepAccessProfile::exact(reads, vec![self.dst_interval()])
    }
}

fn decode_ggml_bin_bcast_f32_params(
    metadata: &KernelMetadata,
    kernarg_bytes: &[u8],
) -> Option<DecodedBinBcastF32> {
    if !metadata.name.starts_with("_Z11k_bin_bcastI")
        || metadata.name.contains("half")
        || metadata.name.contains("bf16")
        || !(22..=26).contains(&metadata.args.len())
    {
        return None;
    }
    let a = &metadata.args;
    if a[0..3].iter().any(|arg| arg.size != 8)
        || a[3..6].iter().any(|arg| arg.size != 4)
        || a[6..11].iter().any(|arg| arg.size != 12)
        || a[11..22].iter().any(|arg| arg.size != 4)
        || a[22..].iter().any(|arg| arg.size != 8)
    {
        return None;
    }
    let src0_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let src1_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let ne0 = read_ka_u32(kernarg_bytes, a[3].offset as usize)?;
    let ne1 = read_ka_u32(kernarg_bytes, a[4].offset as usize)?;
    let ne2 = read_ka_u32(kernarg_bytes, a[5].offset as usize)?;
    let ne3 = read_ka_u32(kernarg_bytes, a[6].offset as usize + 8)?;
    let ne10 = read_ka_u32(kernarg_bytes, a[7].offset as usize + 8)?;
    let ne11 = read_ka_u32(kernarg_bytes, a[8].offset as usize + 8)?;
    let ne12 = read_ka_u32(kernarg_bytes, a[9].offset as usize + 8)?;
    let ne13 = read_ka_u32(kernarg_bytes, a[10].offset as usize + 8)?;
    let s1 = read_ka_u32(kernarg_bytes, a[11].offset as usize)?;
    let s2 = read_ka_u32(kernarg_bytes, a[12].offset as usize)?;
    let s3 = read_ka_u32(kernarg_bytes, a[13].offset as usize)?;
    let s00 = read_ka_u32(kernarg_bytes, a[14].offset as usize)?;
    let s01 = read_ka_u32(kernarg_bytes, a[15].offset as usize)?;
    let s02 = read_ka_u32(kernarg_bytes, a[16].offset as usize)?;
    let s03 = read_ka_u32(kernarg_bytes, a[17].offset as usize)?;
    let s10 = read_ka_u32(kernarg_bytes, a[18].offset as usize)?;
    let s11 = read_ka_u32(kernarg_bytes, a[19].offset as usize)?;
    let s12 = read_ka_u32(kernarg_bytes, a[20].offset as usize)?;
    let s13 = read_ka_u32(kernarg_bytes, a[21].offset as usize)?;
    if dst_ptr == 0
        || ne0 == 0
        || ne1 == 0
        || ne2 == 0
        || ne3 == 0
        || ne10 == 0
        || ne11 == 0
        || ne12 == 0
        || ne13 == 0
    {
        return None;
    }
    let dst_elems = u64::from(ne3 - 1)
        .saturating_mul(u64::from(s3))
        .saturating_add(u64::from(ne2 - 1).saturating_mul(u64::from(s2)))
        .saturating_add(u64::from(ne1 - 1).saturating_mul(u64::from(s1)))
        .saturating_add(u64::from(ne0));
    let ne01_u64 = u64::from(ne0).saturating_mul(u64::from(ne1));
    let ne012_u64 = ne01_u64.saturating_mul(u64::from(ne2));
    let dst_contiguous = (ne1 <= 1 || s1 == ne0)
        && (ne2 <= 1 || u64::from(s2) == ne01_u64)
        && (ne3 <= 1 || u64::from(s3) == ne012_u64);
    let src0_bytes = if src0_ptr != 0 {
        u64::from(ne3 - 1)
            .saturating_mul(u64::from(s03))
            .saturating_add(u64::from(ne2 - 1).saturating_mul(u64::from(s02)))
            .saturating_add(u64::from(ne1 - 1).saturating_mul(u64::from(s01)))
            .saturating_add(u64::from(ne0 - 1).saturating_mul(u64::from(s00)))
            .saturating_add(1)
            .saturating_mul(4)
    } else {
        0
    };
    let mut extra_src1_ptrs = [0u64; 4];
    let extra_len = a.len() - 22;
    for (i, slot) in extra_src1_ptrs[..extra_len].iter_mut().enumerate() {
        *slot = read_ka_u64(kernarg_bytes, a[22 + i].offset as usize)?;
    }
    let src1_bytes = if src1_ptr != 0 || extra_len > 0 {
        u64::from(ne13 - 1)
            .saturating_mul(u64::from(s13))
            .saturating_add(u64::from(ne12 - 1).saturating_mul(u64::from(s12)))
            .saturating_add(u64::from(ne11 - 1).saturating_mul(u64::from(s11)))
            .saturating_add(u64::from(ne10 - 1).saturating_mul(u64::from(s10)))
            .saturating_add(1)
            .saturating_mul(4)
    } else {
        0
    };
    Some(DecodedBinBcastF32 {
        src0_ptr,
        src1_ptr,
        extra_src1_ptrs,
        extra_src1_len: extra_len as u8,
        dst_ptr,
        src0_bytes,
        src1_bytes,
        dst_bytes: dst_elems.saturating_mul(4),
        dst_contiguous,
    })
}

fn decode_ggml_bin_bcast_f32_node(node: &GraphNode) -> Option<DecodedBinBcastF32> {
    let GraphNode::KernelLaunch {
        metadata,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_bin_bcast_f32_params(metadata, kernarg_bytes)
}

fn node_may_clobber_qmmq_intervals(
    node: &GraphNode,
    qlive: &DecodedQuantizeMmq,
    iv0: ByteInterval,
    iv1: ByteInterval,
) -> bool {
    let hits = |w: ByteInterval| -> bool { w.overlaps(iv0) || w.overlaps(iv1) };
    if let Some((_, _, dec)) = decode_graph_node_mmq(node, 0, false) {
        let prof = mmq_access_profile(&dec);
        return prof.unknown || prof.writes.into_iter().any(hits);
    }
    if let Some(qn) = decode_ggml_quantize_mmq_node(node) {
        if qn.same_operation(qlive) {
            return false;
        }
        return hits(qn.vy_interval());
    }
    if let Some(bb) = decode_ggml_bin_bcast_f32_node(node) {
        return hits(bb.dst_interval());
    }
    if let Some(rdec) = decode_ggml_rope_node(node) {
        if !rdec.has_set_rows {
            return hits(ByteInterval::from_base_len(rdec.dst_ptr, rdec.dst_bytes_1d));
        }
        return true;
    }
    if let Some(rms) = decode_ggml_rms_norm_f32_multi_node(node) {
        return hits(rms.dst_interval());
    }
    true
}

#[derive(Debug, Clone, Copy)]
struct DecodedUnaryGatedSilu {
    orig_handle: KernelHandle,
    x_ptr: u64,
    g_ptr: u64,
    dst_ptr: u64,
    k: u64,
    n: u64,
    o0: u64,
    o1: u64,
}

impl DecodedUnaryGatedSilu {
    fn x_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.x_ptr, self.k.saturating_mul(4))
    }

    fn g_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.g_ptr, self.k.saturating_mul(4))
    }

    fn dst_interval(self) -> ByteInterval {
        ByteInterval::from_base_len(self.dst_ptr, self.k.saturating_mul(4))
    }

    fn access_profile(self) -> StepAccessProfile {
        StepAccessProfile::exact(
            vec![self.x_interval(), self.g_interval()],
            vec![self.dst_interval()],
        )
    }
}

fn decode_ggml_unary_gated_silu_params(
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    kernarg_bytes: &[u8],
) -> Option<DecodedUnaryGatedSilu> {
    if !metadata.name.starts_with("_Z21unary_gated_op_kernelI")
        || !metadata.name.contains("op_silu")
        || metadata.name.contains("half")
        || metadata.args.len() != 7
        || metadata.args.iter().any(|arg| arg.size != 8)
    {
        return None;
    }
    let a = &metadata.args;
    let x_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let g_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let k = read_ka_u64(kernarg_bytes, a[3].offset as usize)? as i64;
    let n = read_ka_u64(kernarg_bytes, a[4].offset as usize)? as i64;
    let o0 = read_ka_u64(kernarg_bytes, a[5].offset as usize)? as i64;
    let o1 = read_ka_u64(kernarg_bytes, a[6].offset as usize)? as i64;
    if x_ptr == 0 || g_ptr == 0 || dst_ptr == 0 || k <= 0 || n <= 0 || o0 != n || o1 != n {
        return None;
    }
    let (k, n, o0, o1) = (k as u64, n as u64, o0 as u64, o1 as u64);
    if !k.is_multiple_of(n) {
        return None;
    }
    Some(DecodedUnaryGatedSilu {
        orig_handle: kernel_handle,
        x_ptr,
        g_ptr,
        dst_ptr,
        k,
        n,
        o0,
        o1,
    })
}

fn decode_ggml_unary_gated_silu_node(node: &GraphNode) -> Option<DecodedUnaryGatedSilu> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_unary_gated_silu_params(*kernel_handle, metadata, kernarg_bytes)
}

fn decode_graph_node_mmq(
    node: &GraphNode,
    compute_units: u32,
    is_cdna: bool,
) -> Option<(KernelHandle, ParsedGgmlMmqSymbol, DecodedGgmlMmqLaunch)> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        mmq_symbol: Some(parsed),
        metadata,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    let dec = if compute_units > 0 || is_cdna {
        decode_ggml_mmq_launch_for_target(
            *parsed,
            metadata,
            kernarg_bytes,
            compute_units,
            is_cdna,
        )?
    } else {
        decode_ggml_mmq_launch(*parsed, metadata, kernarg_bytes)?
    };
    Some((*kernel_handle, *parsed, dec))
}

fn match_mmq_fixup_node(node: &GraphNode, mmq_dst: u64, mmq_tmp: u64) -> Option<KernelHandle> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        is_mmq_fixup: true,
        metadata,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    let (f_dst, f_tmp) = decode_ggml_mmq_fixup_ptrs(metadata, kernarg_bytes)?;
    if f_dst == mmq_dst && f_tmp == mmq_tmp {
        Some(*kernel_handle)
    } else {
        None
    }
}

fn build_mmq_glu_kernargs_and_dec(
    gate_dec: &DecodedGgmlMmqLaunch,
    up_dec: &DecodedGgmlMmqLaunch,
    dst_ptr: u64,
) -> (
    [u8; amda_compiler::GGML_MMQ_KERNARG_BYTES as usize],
    [u32; 3],
    DecodedGgmlMmqLaunch,
) {
    let n_tiles_m = up_dec.nrows_x.div_ceil(MmqTileVariant::GluT64x64.bm());
    let n_tiles_n = up_dec.ncols_dst.div_ceil(MmqTileVariant::GluT64x64.bn());
    let mut ka = up_dec.kernarg;
    ka[0..8].copy_from_slice(&up_dec.x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&gate_dec.x_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&up_dec.y_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_ptr.to_le_bytes());
    let tile_mn_pack = (n_tiles_m & 0xFFFF) | ((n_tiles_n & 0xFFFF) << 16);
    ka[92..96].copy_from_slice(&tile_mn_pack.to_le_bytes());
    ka[96..100].copy_from_slice(&2u32.to_le_bytes());
    ka[100..104].copy_from_slice(&0.0f32.to_bits().to_le_bytes());
    let grid_dim = [n_tiles_m, n_tiles_n, 1];
    let mut dec = up_dec.clone();
    dec.variant = MmqTileVariant::GluT64x64;
    dec.grid_dim = grid_dim;
    dec.block_dim = [amda_compiler::GGML_MMQ_THREADS, 1, 1];
    dec.dst_ptr = dst_ptr;
    dec.tmp_fixup_ptr = 0;
    dec.x_gate_ptr = gate_dec.x_ptr;
    dec.split_k = 1;
    dec.dst_clear_words = 0;
    dec.kernarg = ka;
    let _ = pack_ggml_mmq_kernargs;
    (ka, grid_dim, dec)
}

fn fattn_combine_gap_safe(
    nodes: &[GraphNode],
    gap: &[usize],
    parts_ptr: u64,
    meta_ptr: u64,
    real_dst_ptr: u64,
) -> bool {
    for &gidx in gap {
        match &nodes[gidx] {
            GraphNode::KernelLaunch {
                metadata,
                kernarg_bytes,
                raw_args,
                ..
            } => {
                for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                    let s = &kernarg_bytes[off..off + 8];
                    let val =
                        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    if val == parts_ptr || val == meta_ptr || val == real_dst_ptr {
                        return false;
                    }
                }
                if let Some(raw) = raw_args {
                    for bytes in raw {
                        if bytes.len() == 8 {
                            let val = u64::from_le_bytes([
                                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                bytes[6], bytes[7],
                            ]);
                            if val == parts_ptr || val == meta_ptr || val == real_dst_ptr {
                                return false;
                            }
                        }
                    }
                }
            }
            GraphNode::MemcpyDtoD { dst, src, .. } => {
                if [*dst, *src]
                    .iter()
                    .any(|&p| p == parts_ptr || p == meta_ptr || p == real_dst_ptr)
                {
                    return false;
                }
            }
            GraphNode::MemsetD8 { dst, .. }
            | GraphNode::MemsetD32 { dst, .. }
            | GraphNode::MemcpyHtoD { dst, .. }
            | GraphNode::MemcpyHtoDLive { dst, .. } => {
                if *dst == parts_ptr || *dst == meta_ptr || *dst == real_dst_ptr {
                    return false;
                }
            }
            GraphNode::MemcpyDtoH { src, .. } => {
                if *src == parts_ptr || *src == meta_ptr || *src == real_dst_ptr {
                    return false;
                }
            }
            GraphNode::MemcpyHtoH { .. } | GraphNode::Barrier => {}
        }
    }
    true
}

#[derive(Debug, Clone, Copy)]
struct DecodedGgmlRope {
    orig_handle: KernelHandle,
    x_ptr: u64,
    dst_ptr: u64,
    pos_ptr: u64,
    freq_factors_ptr: u64,
    row_indices_ptr: u64,
    src_bytes: u64,
    dst_bytes_1d: u64,
    ne00: u32,
    ne01: u32,
    ne02: u32,
    s01: u32,
    s1: u32,
    n_dims: u32,
    n_offs: u32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    theta_scale: f32,
    set_rows_stride: u32,
    src_elem_bytes: u64,
    dst_elem_bytes: u64,
    is_neox: bool,
    is_forward: bool,
    has_set_rows: bool,
}

impl DecodedGgmlRope {
    fn access_profile(&self, memory: &MemoryPool) -> StepAccessProfile {
        let mut reads = Vec::with_capacity(4);
        reads.push(ByteInterval::from_base_len(self.x_ptr, self.src_bytes));
        if self.pos_ptr != 0 {
            reads.push(ByteInterval::from_base_len(
                self.pos_ptr,
                u64::from(self.ne02).saturating_mul(4),
            ));
        }
        if self.freq_factors_ptr != 0 {
            reads.push(ByteInterval::from_base_len(
                self.freq_factors_ptr,
                u64::from(self.ne00).div_ceil(2).saturating_mul(4),
            ));
        }
        if self.row_indices_ptr != 0 {
            reads.push(ByteInterval::from_base_len(
                self.row_indices_ptr,
                u64::from(self.ne02).saturating_mul(8),
            ));
        }
        if !self.has_set_rows {
            return StepAccessProfile::exact(
                reads,
                vec![ByteInterval::from_base_len(self.dst_ptr, self.dst_bytes_1d)],
            );
        }
        let Some((base, sz)) = memory.allocation_bounds(self.dst_ptr) else {
            return StepAccessProfile::unknown();
        };
        let writes = vec![ByteInterval::from_base_len(base, sz as u64)];
        if self.row_indices_ptr != 0 && self.set_rows_stride != 0 {
            let row_bytes = u64::from(self.ne01.saturating_sub(1))
                .saturating_mul(u64::from(self.s1))
                .saturating_add(u64::from(self.ne00))
                .saturating_mul(self.dst_elem_bytes);
            StepAccessProfile::exact_with_kv_hint(
                reads,
                writes,
                KvWriteHint {
                    pool_base: base,
                    dst_ptr: self.dst_ptr,
                    row_stride_elems: u64::from(self.set_rows_stride),
                    row_bytes,
                    row_indices_ptr: self.row_indices_ptr,
                },
            )
        } else {
            StepAccessProfile::exact(reads, writes)
        }
    }
}

fn decode_ggml_rope_params(
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg_bytes: &[u8],
) -> Option<DecodedGgmlRope> {
    let is_neox = metadata.name.starts_with("_Z9rope_neox");
    if !(is_neox || metadata.name.starts_with("_Z9rope_norm")) || metadata.args.len() != 23 {
        return None;
    }
    let a = &metadata.args;
    if a[0].size != 8
        || a[1].size != 8
        || a[2].size != 4
        || a[3].size != 4
        || a[4].size != 4
        || a[5].size != 4
        || a[8].size != 4
        || a[11].size != 4
        || a[12].size != 4
        || a[13].size != 8
        || a[14].size != 4
        || a[15].size != 4
        || a[16].size != 4
        || a[18].size != 4
        || a[19].size != 8
        || a[20].size != 8
        || a[21].size != 4
    {
        return None;
    }
    let x_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let ne00 = read_ka_u32(kernarg_bytes, a[2].offset as usize)?;
    let ne01 = read_ka_u32(kernarg_bytes, a[3].offset as usize)?;
    let ne02 = read_ka_u32(kernarg_bytes, a[4].offset as usize)?;
    let s01 = read_ka_u32(kernarg_bytes, a[5].offset as usize)?;
    let s1 = read_ka_u32(kernarg_bytes, a[8].offset as usize)?;
    let n_dims = read_ka_u32(kernarg_bytes, a[11].offset as usize)?;
    let n_offs = read_ka_u32(kernarg_bytes, a[12].offset as usize)?;
    let pos_ptr = read_ka_u64(kernarg_bytes, a[13].offset as usize)?;
    let freq_scale = f32::from_bits(read_ka_u32(kernarg_bytes, a[14].offset as usize)?);
    let ext_factor = f32::from_bits(read_ka_u32(kernarg_bytes, a[15].offset as usize)?);
    let attn_factor = f32::from_bits(read_ka_u32(kernarg_bytes, a[16].offset as usize)?);
    let theta_scale = f32::from_bits(read_ka_u32(kernarg_bytes, a[18].offset as usize)?);
    let freq_factors_ptr = read_ka_u64(kernarg_bytes, a[19].offset as usize)?;
    let row_indices_ptr = read_ka_u64(kernarg_bytes, a[20].offset as usize)?;
    let set_rows_stride = read_ka_u32(kernarg_bytes, a[21].offset as usize)?;
    if x_ptr == 0 || dst_ptr == 0 || ne00 == 0 || ne01 == 0 || ne02 == 0 {
        return None;
    }
    let launched_rows = u64::from(grid_dim[0]).saturating_mul(u64::from(block_dim[0]));
    let logical_rows = u64::from(ne01).saturating_mul(u64::from(ne02));
    let nrows = launched_rows.max(logical_rows).max(1);
    let dst_elem_bytes: u64 = if metadata.name.contains("6__halfEv") {
        2
    } else {
        4
    };
    let src_elem_bytes: u64 = if metadata.name.contains("6__half6__halfEv")
        || metadata.name.contains("6__halffEv")
    {
        2
    } else {
        4
    };
    let src_bytes = nrows
        .saturating_mul(u64::from(s01.max(ne00)))
        .saturating_mul(src_elem_bytes);
    let dst_bytes_1d = nrows
        .saturating_mul(u64::from(s1.max(ne00)))
        .saturating_mul(dst_elem_bytes);
    let is_forward = metadata.name.contains("rope_neoxILb1E") || metadata.name.contains("rope_normILb1E");
    Some(DecodedGgmlRope {
        orig_handle: KernelHandle(0),
        x_ptr,
        dst_ptr,
        pos_ptr,
        freq_factors_ptr,
        row_indices_ptr,
        src_bytes,
        dst_bytes_1d,
        ne00,
        ne01,
        ne02,
        s01,
        s1,
        n_dims,
        n_offs,
        freq_scale,
        ext_factor,
        attn_factor,
        theta_scale,
        set_rows_stride,
        src_elem_bytes,
        dst_elem_bytes,
        is_neox,
        is_forward,
        has_set_rows: set_rows_stride != 0 || row_indices_ptr != 0,
    })
}

fn decode_ggml_rope_node(node: &GraphNode) -> Option<DecodedGgmlRope> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        grid_dim,
        block_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    let mut dec = decode_ggml_rope_params(metadata, *grid_dim, *block_dim, kernarg_bytes)?;
    dec.orig_handle = *kernel_handle;
    Some(dec)
}

fn validate_single_quantize_mmvq_pair(
    q0: &DecodedQuantizeQ8_1,
    dec: &DecodedGgmlMmvqLaunch,
) -> bool {
    if dec.grid_dim[1] != 1
        || dec.grid_dim[2] != 1
        || dec.vy_ptr != q0.vy_ptr
        || dec.ncols_x != q0.ne00
        || dec.nrows_dst > MAX_FUSED_QUANTIZE_ROWS
        || q0.ne00 > MAX_FUSED_QUANTIZE_NCOLS
    {
        return false;
    }
    let x_iv = q0.x_interval();
    if x_iv.overlaps(q0.vy_interval()) {
        return false;
    }
    let dst_iv = ByteInterval::from_base_len(dec.dst_ptr, u64::from(dec.nrows_dst).saturating_mul(4));
    !x_iv.overlaps(dst_iv)
}

fn validate_mmvq_glu_quantize_pair(
    dec: &DecodedGgmlMmvqLaunch,
    q0: &DecodedQuantizeQ8_1,
) -> bool {
    if dec.qtype != GgmlMmQuantType::Q4_0
        || dec.gate_ptr == 0
        || dec.x_bias_ptr != 0
        || dec.gate_bias_ptr != 0
        || dec.grid_dim[1] != 1
        || dec.grid_dim[2] != 1
        || !dec.nrows_dst.is_multiple_of(32)
        || !dec.ncols_x.is_multiple_of(32)
        || q0.x_ptr != dec.dst_ptr
        || q0.ne00 != dec.nrows_dst
        || q0.ne0 < u64::from(dec.nrows_dst)
        || !q0.ne0.is_multiple_of(32)
        || q0.ne0 > u64::from(u32::MAX)
    {
        return false;
    }
    let vy_out_iv = q0.vy_interval();
    let dst_iv = ByteInterval::from_base_len(dec.dst_ptr, u64::from(dec.nrows_dst).saturating_mul(4));
    let vy_in_iv =
        ByteInterval::from_base_len(dec.vy_ptr, u64::from(dec.ncols_x / 32).saturating_mul(36));
    !dst_iv.overlaps(vy_out_iv) && !dst_iv.overlaps(vy_in_iv)
}

fn mmvq_glu_vy_aliases_inputs(
    dec: &DecodedGgmlMmvqLaunch,
    q0: &DecodedQuantizeQ8_1,
) -> bool {
    let vy_in_iv =
        ByteInterval::from_base_len(dec.vy_ptr, u64::from(dec.ncols_x / 32).saturating_mul(36));
    let vy_out_iv = q0.vy_interval();
    if vy_out_iv.overlaps(vy_in_iv) {
        return true;
    }
    let w_bytes = u64::from(dec.nrows_dst)
        .saturating_mul(u64::from(dec.stride_row_x))
        .saturating_mul(u64::from(dec.qtype.block_bytes()));
    vy_out_iv.overlaps(ByteInterval::from_base_len(dec.vx_ptr, w_bytes))
        || vy_out_iv.overlaps(ByteInterval::from_base_len(dec.gate_ptr, w_bytes))
}

fn mmvq_glu_q8_1_access_profile(
    dec: &DecodedGgmlMmvqLaunch,
    q0: &DecodedQuantizeQ8_1,
    vy_out_override: Option<u64>,
    skip_dst_f32: bool,
) -> StepAccessProfile {
    let w_bytes = u64::from(dec.nrows_dst)
        .saturating_mul(u64::from(dec.stride_row_x))
        .saturating_mul(u64::from(dec.qtype.block_bytes()));
    let vy_in_bytes = u64::from(dec.ncols_x / 32).saturating_mul(36);
    let reads = vec![
        ByteInterval::from_base_len(dec.vx_ptr, w_bytes),
        ByteInterval::from_base_len(dec.gate_ptr, w_bytes),
        ByteInterval::from_base_len(dec.vy_ptr, vy_in_bytes),
    ];
    let mut writes = Vec::with_capacity(2);
    if !skip_dst_f32 {
        writes.push(ByteInterval::from_base_len(
            dec.dst_ptr,
            u64::from(dec.nrows_dst).saturating_mul(4),
        ));
    }
    writes.push(ByteInterval::from_base_len(
        vy_out_override.unwrap_or(q0.vy_ptr),
        q0.vy_written_bytes(),
    ));
    StepAccessProfile::exact(reads, writes)
}

#[derive(Debug, Clone, Copy)]
struct DecodedGgmlSetRows {
    orig_handle: KernelHandle,
    src0_ptr: u64,
    src1_ptr: u64,
    dst_ptr: u64,
    ne_total: u64,
    ne00: Option<u32>,
    ne01: Option<u32>,
    ne10: u64,
    ne11: u64,
    ne12: u64,
    ne13: u64,
    s01: u64,
    s1: u64,
    is_f32_i64_f16: bool,
}

fn decode_ggml_set_rows_struct(
    meta: &KernelMetadata,
    kernarg_bytes: &[u8],
    orig_handle: KernelHandle,
) -> Option<DecodedGgmlSetRows> {
    if !meta.name.starts_with("_Z10k_set_rowsI") || meta.args.len() != 22 {
        return None;
    }
    let a = &meta.args;
    if a[0].size != 8
        || a[1].size != 8
        || a[2].size != 8
        || a[3].size != 8
        || a[4].size != 8
        || a[5].size != 8
        || a[6].size != 8
        || a[7].size != 8
        || a[8].size != 8
        || a[14].size != 8
    {
        return None;
    }
    let src0_ptr = read_ka_u64(kernarg_bytes, a[0].offset as usize)?;
    let src1_ptr = read_ka_u64(kernarg_bytes, a[1].offset as usize)?;
    let dst_ptr = read_ka_u64(kernarg_bytes, a[2].offset as usize)?;
    let ne_total = read_ka_u64(kernarg_bytes, a[3].offset as usize)?;
    let ne10 = read_ka_u64(kernarg_bytes, a[4].offset as usize)?;
    let ne11 = read_ka_u64(kernarg_bytes, a[5].offset as usize)?.max(1);
    let ne12 = read_ka_u64(kernarg_bytes, a[6].offset as usize)?.max(1);
    let ne13 = read_ka_u64(kernarg_bytes, a[7].offset as usize)?;
    let s01 = read_ka_u64(kernarg_bytes, a[8].offset as usize)?;
    let s1 = read_ka_u64(kernarg_bytes, a[14].offset as usize)?;
    let ne00 = if a[17].size == 12 {
        read_ka_u32(kernarg_bytes, a[17].offset as usize + 8)
    } else {
        None
    };
    let ne01 = if a[18].size == 12 {
        read_ka_u32(kernarg_bytes, a[18].offset as usize + 8)
    } else {
        None
    };
    if src0_ptr == 0 || src1_ptr == 0 || dst_ptr == 0 || ne_total == 0 {
        return None;
    }
    Some(DecodedGgmlSetRows {
        orig_handle,
        src0_ptr,
        src1_ptr,
        dst_ptr,
        ne_total,
        ne00,
        ne01,
        ne10,
        ne11,
        ne12,
        ne13,
        s01,
        s1,
        is_f32_i64_f16: meta.name.starts_with("_Z10k_set_rowsIfl6__halfE"),
    })
}

fn decode_ggml_set_rows_node(node: &GraphNode) -> Option<DecodedGgmlSetRows> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        metadata,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    decode_ggml_set_rows_struct(metadata, kernarg_bytes, *kernel_handle)
}

type RopeQkSetRowsVStep = (
    [u32; 3],
    [u32; 3],
    [u8; amda_compiler::GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES as usize],
    StepAccessProfile,
);

#[allow(clippy::too_many_arguments)]
fn build_rope_qk_set_rows_v_step(
    rq: &DecodedGgmlRope,
    rk: &DecodedGgmlRope,
    vs: &DecodedGgmlSetRows,
    q_src_override: Option<u64>,
    memory: &MemoryPool,
) -> Option<RopeQkSetRowsVStep> {
    if !rq.is_neox
        || !rq.is_forward
        || rq.has_set_rows
        || rq.src_elem_bytes != 4
        || rq.dst_elem_bytes != 4
        || rq.freq_factors_ptr != 0
        || rq.ne02 != 1
        || rq.n_offs != 0
        || rq.n_dims != rq.ne00
        || !rq.ne00.is_multiple_of(2)
        || (rq.freq_scale - 1.0).abs() > 1e-6
        || rq.ext_factor.abs() > 1e-6
        || (rq.attn_factor - 1.0).abs() > 1e-6
        || rq.pos_ptr == 0
    {
        return None;
    }
    if !rk.is_neox
        || !rk.is_forward
        || !rk.has_set_rows
        || rk.src_elem_bytes != 4
        || rk.dst_elem_bytes != 2
        || rk.freq_factors_ptr != 0
        || rk.ne02 != 1
        || rk.n_offs != 0
        || rk.n_dims != rk.ne00
        || rk.ne00 != rq.ne00
        || (rk.freq_scale - 1.0).abs() > 1e-6
        || rk.ext_factor.abs() > 1e-6
        || (rk.attn_factor - 1.0).abs() > 1e-6
        || rk.pos_ptr != rq.pos_ptr
        || (rk.theta_scale - rq.theta_scale).abs() > 1e-6
        || rk.row_indices_ptr == 0
        || rk.set_rows_stride == 0
    {
        return None;
    }
    let v_src0_contiguous = match (vs.ne00, vs.ne01) {
        (Some(n00), _) if u64::from(n00) == vs.ne_total => true,
        (Some(n00), Some(n01))
            if vs.s01 == u64::from(n00)
                && u64::from(n00).saturating_mul(u64::from(n01)) == vs.ne_total =>
        {
            true
        }
        _ => vs.s01 == vs.ne_total,
    };
    if !vs.is_f32_i64_f16
        || vs.ne10 > 1
        || vs.ne11 > 1
        || vs.ne12 > 1
        || vs.ne13 > 1
        || !v_src0_contiguous
        || vs.ne_total != u64::from(rk.ne01).saturating_mul(u64::from(rk.ne00))
        || vs.ne_total > u64::from(u32::MAX)
        || vs.s1 > u64::from(u32::MAX)
    {
        return None;
    }
    let q_src_ptr = q_src_override.unwrap_or(rq.x_ptr);
    let mut rq_eff = *rq;
    rq_eff.x_ptr = q_src_ptr;
    let qp = rq_eff.access_profile(memory);
    let kp = rk.access_profile(memory);
    let (v_base, v_sz) = memory.allocation_bounds(vs.dst_ptr)?;
    let vp = StepAccessProfile::exact(
        vec![
            ByteInterval::from_base_len(vs.src0_ptr, vs.ne_total.saturating_mul(4)),
            ByteInterval::from_base_len(vs.src1_ptr, 8),
        ],
        vec![ByteInterval::from_base_len(v_base, v_sz as u64)],
    );
    if qp.unknown || kp.unknown {
        return None;
    }
    let k_row_bytes = u64::from(rk.ne01.saturating_sub(1))
        .saturating_mul(u64::from(rk.s1))
        .saturating_add(u64::from(rk.ne00))
        .saturating_mul(2);
    let v_row_bytes = vs.ne_total.saturating_mul(2);
    let kv_rows_disjoint_in_shared_pool = u64::from(rk.set_rows_stride) == vs.s1
        && (rk.row_indices_ptr == vs.src1_ptr || rk.dst_ptr.abs_diff(vs.dst_ptr) >= 4096)
        && !ByteInterval::from_base_len(rk.dst_ptr, k_row_bytes)
            .overlaps(ByteInterval::from_base_len(vs.dst_ptr, v_row_bytes));
    // Q, K, and V outputs must not clobber any other stream's inputs or outputs inside the single kernel.
    let pairs = [(&qp, &kp, true), (&qp, &vp, true), (&kp, &vp, false)];
    for (pa, pb, check_ww) in pairs {
        for wa in &pa.writes {
            if (check_ww || !kv_rows_disjoint_in_shared_pool)
                && pb.writes.iter().any(|wb| wa.overlaps(*wb))
            {
                return None;
            }
            if pb.reads.iter().any(|rb| wa.overlaps(*rb)) {
                return None;
            }
        }
        for wb in &pb.writes {
            if pa.reads.iter().any(|ra| wb.overlaps(*ra)) {
                return None;
            }
        }
    }
    let ka = pack_ggml_rope_qk_set_rows_v_kernargs(
        q_src_ptr,
        rq.dst_ptr,
        rk.x_ptr,
        rk.dst_ptr,
        vs.src0_ptr,
        vs.dst_ptr,
        rq.pos_ptr,
        rk.row_indices_ptr,
        vs.src1_ptr,
        rq.ne00,
        rq.ne01,
        rk.ne01,
        rq.s01,
        rq.s1,
        rk.s01,
        rk.s1,
        rk.set_rows_stride,
        vs.ne_total as u32,
        vs.s1 as u32,
        rq.theta_scale,
    );
    let mut reads = Vec::with_capacity(6);
    reads.extend(qp.reads);
    reads.extend(kp.reads);
    reads.extend(vp.reads);
    let mut writes = Vec::with_capacity(3);
    writes.extend(qp.writes);
    writes.extend(kp.writes);
    writes.extend(vp.writes);
    let total_wg = rq.ne01.checked_add(rk.ne01)?.checked_add(1)?;
    Some((
        [total_wg, 1, 1],
        [amda_compiler::GGML_ROPE_QK_SET_ROWS_V_THREADS, 1, 1],
        ka,
        StepAccessProfile::exact(reads, writes),
    ))
}

fn validate_qkv_quantize_no_alias(
    q0: &DecodedQuantizeQ8_1,
    d0: &DecodedGgmlMmvqLaunch,
    d1: &DecodedGgmlMmvqLaunch,
    d2: Option<&DecodedGgmlMmvqLaunch>,
    rope: Option<&DecodedGgmlRope>,
) -> bool {
    let x_iv = q0.x_interval();
    let vy_iv = q0.vy_interval();
    if x_iv.overlaps(vy_iv) {
        return false;
    }
    for d in [Some(d0), Some(d1), d2].into_iter().flatten() {
        let dst_iv = ByteInterval::from_base_len(d.dst_ptr, u64::from(d.nrows_dst).saturating_mul(4));
        if x_iv.overlaps(dst_iv) || vy_iv.overlaps(dst_iv) {
            return false;
        }
    }
    if let Some(r) = rope {
        if r.has_set_rows {
            return false;
        }
        let r_dst = ByteInterval::from_base_len(r.dst_ptr, r.dst_bytes_1d);
        if x_iv.overlaps(r_dst) || vy_iv.overlaps(r_dst) {
            return false;
        }
    }
    true
}

fn decode_graph_node_mmvq(
    node: &GraphNode,
) -> Option<(KernelHandle, ParsedGgmlMmvqSymbol, DecodedGgmlMmvqLaunch)> {
    let GraphNode::KernelLaunch {
        kernel_handle,
        mmvq_symbol: Some(parsed),
        metadata,
        grid_dim,
        block_dim,
        kernarg_bytes,
        ..
    } = node
    else {
        return None;
    };
    let dec = decode_ggml_mmvq_launch(*parsed, metadata, *grid_dim, *block_dim, kernarg_bytes)?;
    Some((*kernel_handle, *parsed, dec))
}

fn mmq_access_profile(dec: &DecodedGgmlMmqLaunch) -> StepAccessProfile {
    if dec.nchannels_y != 1 || dec.nsamples_y != 1 {
        return StepAccessProfile::unknown();
    }
    let w_bytes = u64::from(dec.nrows_x)
        .saturating_mul(u64::from(dec.stride_row_x))
        .saturating_mul(u64::from(dec.qtype.block_bytes()));
    let y_bytes = (u64::from(dec.ncols_x) / 128)
        .saturating_mul(u64::from(dec.ncols_y))
        .saturating_mul(144);
    let out_bytes = u64::from(dec.ncols_dst)
        .saturating_mul(u64::from(dec.stride_col_dst))
        .saturating_mul(4);
    if w_bytes == 0 || y_bytes == 0 || out_bytes == 0 {
        return StepAccessProfile::unknown();
    }
    let mut reads = vec![
        ByteInterval::from_base_len(dec.x_ptr, w_bytes),
        ByteInterval::from_base_len(dec.y_ptr, y_bytes),
    ];
    if dec.x_gate_ptr != 0 {
        reads.push(ByteInterval::from_base_len(dec.x_gate_ptr, w_bytes));
    }
    let writes = vec![ByteInterval::from_base_len(dec.dst_ptr, out_bytes)];
    StepAccessProfile::exact(reads, writes)
}

fn mmvq_1d_access_profile(dec: &DecodedGgmlMmvqLaunch) -> StepAccessProfile {
    mmvq_1d_access_profile_with_src(dec, None)
}

fn mmvq_1d_access_profile_with_src(
    dec: &DecodedGgmlMmvqLaunch,
    f32_src_ptr: Option<u64>,
) -> StepAccessProfile {
    if dec.grid_dim[1] != 1 || dec.grid_dim[2] != 1 {
        return StepAccessProfile::unknown();
    }
    let w_bytes = u64::from(dec.nrows_dst)
        .saturating_mul(u64::from(dec.stride_row_x))
        .saturating_mul(u64::from(dec.qtype.block_bytes()));
    let out_bytes = u64::from(dec.nrows_dst).saturating_mul(4);
    let mut reads = Vec::with_capacity(5);
    if let Some(x_ptr) = f32_src_ptr {
        reads.push(ByteInterval::from_base_len(
            x_ptr,
            u64::from(dec.ncols_x).saturating_mul(4),
        ));
    } else {
        let vy_bytes = (u64::from(dec.ncols_x) / 32).saturating_mul(36);
        reads.push(ByteInterval::from_base_len(dec.vy_ptr, vy_bytes));
    }
    reads.push(ByteInterval::from_base_len(dec.vx_ptr, w_bytes));
    if dec.x_bias_ptr != 0 {
        reads.push(ByteInterval::from_base_len(dec.x_bias_ptr, out_bytes));
    }
    if dec.gate_ptr != 0 {
        reads.push(ByteInterval::from_base_len(dec.gate_ptr, w_bytes));
    }
    if dec.gate_bias_ptr != 0 {
        reads.push(ByteInterval::from_base_len(dec.gate_bias_ptr, out_bytes));
    }
    let writes = vec![ByteInterval::from_base_len(dec.dst_ptr, out_bytes)];
    StepAccessProfile::exact(reads, writes)
}

fn mmvq_qkv_access_profile_with_src(
    d0: &DecodedGgmlMmvqLaunch,
    d1: &DecodedGgmlMmvqLaunch,
    d2: Option<&DecodedGgmlMmvqLaunch>,
    f32_src_ptr: Option<u64>,
) -> StepAccessProfile {
    let mut reads = Vec::with_capacity(8);
    let mut writes = Vec::with_capacity(3);
    for d in [Some(d0), Some(d1), d2].into_iter().flatten() {
        let p = mmvq_1d_access_profile_with_src(d, f32_src_ptr);
        if p.unknown {
            return StepAccessProfile::unknown();
        }
        for r in p.reads {
            if !reads.contains(&r) {
                reads.push(r);
            }
        }
        writes.extend(p.writes);
    }
    StepAccessProfile::exact(reads, writes)
}

fn mmvq_kv_tail_access_profile(
    d1: &DecodedGgmlMmvqLaunch,
    d2: Option<&DecodedGgmlMmvqLaunch>,
    f32_src_ptr: Option<u64>,
    orig_vy_ptr: u64,
) -> StepAccessProfile {
    let mut reads = Vec::with_capacity(7);
    let mut writes = Vec::with_capacity(2);
    let vy_bytes = (u64::from(d1.ncols_x) / 32).saturating_mul(36);
    reads.push(ByteInterval::from_base_len(orig_vy_ptr, vy_bytes));
    for d in [Some(d1), d2].into_iter().flatten() {
        let p = mmvq_1d_access_profile_with_src(d, f32_src_ptr);
        if p.unknown {
            return StepAccessProfile::unknown();
        }
        for r in p.reads {
            if !reads.contains(&r) {
                reads.push(r);
            }
        }
        writes.extend(p.writes);
    }
    StepAccessProfile::exact(reads, writes)
}

fn can_merge_mmvq_siblings(decs: &[&DecodedGgmlMmvqLaunch]) -> bool {
    if !(2..=3).contains(&decs.len()) {
        return false;
    }
    let first = decs[0];
    if !first.is_simple_1d {
        return false;
    }
    let mut total_rows = 0u32;
    let mut profiles = Vec::with_capacity(decs.len());
    for &d in decs {
        if !d.is_simple_1d
            || d.qtype != first.qtype
            || d.vy_ptr != first.vy_ptr
            || d.ncols_x != first.ncols_x
        {
            return false;
        }
        let Some(sum) = total_rows.checked_add(d.nrows_dst) else {
            return false;
        };
        total_rows = sum;
        let prof = mmvq_1d_access_profile(d);
        if prof.unknown || prof.writes.len() != 1 {
            return false;
        }
        profiles.push(prof);
    }
    for i in 0..profiles.len() {
        let wi = profiles[i].writes[0];
        for (j, pj) in profiles.iter().enumerate() {
            if i != j && wi.overlaps(pj.writes[0]) {
                return false;
            }
            if pj.reads.iter().any(|r| wi.overlaps(*r)) {
                return false;
            }
        }
    }
    true
}

fn decode_ggml_set_rows_raw(
    meta: &KernelMetadata,
    kernarg_bytes: &[u8],
) -> Option<(u64, ByteInterval, ByteInterval)> {
    let dec = decode_ggml_set_rows_struct(meta, kernarg_bytes, KernelHandle(0))?;
    Some((
        dec.dst_ptr,
        ByteInterval::from_base_len(dec.src0_ptr, dec.ne_total.saturating_mul(4)),
        ByteInterval::from_base_len(
            dec.src1_ptr,
            dec.ne11.saturating_mul(dec.ne12).saturating_mul(8),
        ),
    ))
}

fn decode_ggml_set_rows_access(
    memory: &MemoryPool,
    meta: &KernelMetadata,
    kernarg_bytes: &[u8],
) -> Option<StepAccessProfile> {
    let dec = decode_ggml_set_rows_struct(meta, kernarg_bytes, KernelHandle(0))?;
    let (dst_base, dst_sz) = memory.allocation_bounds(dec.dst_ptr)?;
    let reads = vec![
        ByteInterval::from_base_len(dec.src0_ptr, dec.ne_total.saturating_mul(4)),
        ByteInterval::from_base_len(
            dec.src1_ptr,
            dec.ne11.saturating_mul(dec.ne12).saturating_mul(8),
        ),
    ];
    let writes = vec![ByteInterval::from_base_len(dst_base, dst_sz as u64)];
    if dec.src1_ptr != 0 && dec.s1 != 0 {
        let elem_bytes = if dec.is_f32_i64_f16 { 2u64 } else { 4u64 };
        Some(StepAccessProfile::exact_with_kv_hint(
            reads,
            writes,
            KvWriteHint {
                pool_base: dst_base,
                dst_ptr: dec.dst_ptr,
                row_stride_elems: dec.s1,
                row_bytes: dec.s1.saturating_mul(elem_bytes),
                row_indices_ptr: dec.src1_ptr,
            },
        ))
    } else {
        Some(StepAccessProfile::exact(reads, writes))
    }
}

fn decode_amda_q4_0_access(
    meta: &KernelMetadata,
    kernarg_bytes: &[u8],
) -> Option<StepAccessProfile> {
    let rd_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = kernarg_bytes.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let rd_u64 = |off: usize| -> Option<u64> {
        let bytes: [u8; 8] = kernarg_bytes.get(off..off + 8)?.try_into().ok()?;
        Some(u64::from_le_bytes(bytes))
    };
    const Q4_SK_WS_BYTES: u64 = 48 * 1024 * 1024;
    match meta.name.as_str() {
        "amda_q4_0_f32_mfma_gemm"
        | "amda_q4_0_tile128_mfma_gemm"
        | "amda_q4_0_tile256_mfma_gemm" => {
            if kernarg_bytes.len() < 72 {
                return None;
            }
            let a_q4 = rd_u64(0)?;
            let b_ptr = rd_u64(8)?;
            let c_ptr = rd_u64(16)?;
            let m = rd_u32(24)?;
            let n = rd_u32(28)?;
            let k = rd_u32(32)?;
            let ldb = rd_u32(36)?;
            let ldc = rd_u32(40)?;
            let b_is_f32 = rd_u32(52)?;
            let out_f32 = rd_u32(56)?;
            let split_k = rd_u32(60)?;
            let ws_partial = rd_u64(64)?;
            let a_bytes = u64::from(m)
                .saturating_mul(u64::from(k / 32).max(1))
                .saturating_mul(18);
            let b_elem = if b_is_f32 != 0 { 4u64 } else { 2u64 };
            let b_bytes = u64::from(n)
                .saturating_mul(u64::from(ldb))
                .saturating_mul(b_elem);
            let c_elem = if out_f32 != 0 { 4u64 } else { 2u64 };
            let c_bytes = u64::from(n)
                .saturating_mul(u64::from(ldc))
                .saturating_mul(c_elem);
            let reads = vec![
                ByteInterval::from_base_len(a_q4, a_bytes),
                ByteInterval::from_base_len(b_ptr, b_bytes),
            ];
            let writes = if split_k > 1 && ws_partial != 0 {
                vec![ByteInterval::from_base_len(ws_partial, Q4_SK_WS_BYTES)]
            } else {
                vec![ByteInterval::from_base_len(c_ptr, c_bytes)]
            };
            Some(StepAccessProfile::exact(reads, writes))
        }
        "amda_q4_0_splitk_reduce" => {
            if kernarg_bytes.len() < 64 {
                return None;
            }
            let ws_partial = rd_u64(0)?;
            let c_ptr = rd_u64(16)?;
            let n = rd_u32(28)?;
            let ldc = rd_u32(40)?;
            let out_f32 = rd_u32(56)?;
            let c_elem = if out_f32 != 0 { 4u64 } else { 2u64 };
            let c_bytes = u64::from(n)
                .saturating_mul(u64::from(ldc))
                .saturating_mul(c_elem);
            let reads = vec![ByteInterval::from_base_len(ws_partial, Q4_SK_WS_BYTES)];
            let writes = vec![ByteInterval::from_base_len(c_ptr, c_bytes)];
            Some(StepAccessProfile::exact(reads, writes))
        }
        _ => None,
    }
}

fn compute_node_kernel_access(
    memory: &MemoryPool,
    meta: &KernelMetadata,
    ir_kernel: Option<&IrKernel>,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg_bytes: &[u8],
    ro_cache: Option<&mut HashMap<usize, Vec<bool>>>,
) -> StepAccessProfile {
    if meta.name.starts_with("amda_nccl_xgmi_") {
        return StepAccessProfile::system_collective();
    }
    if let Some(q4_prof) = decode_amda_q4_0_access(meta, kernarg_bytes) {
        return q4_prof;
    }
    if let Some(bb) = decode_ggml_bin_bcast_f32_params(meta, kernarg_bytes) {
        return bb.access_profile();
    }
    if let Some(rms) = decode_ggml_rms_norm_f32_params(
        KernelHandle(0),
        meta,
        ir_kernel,
        grid_dim,
        kernarg_bytes,
    ) {
        return rms.access_profile();
    }
    if let Some(qm) =
        decode_ggml_quantize_mmq_params(KernelHandle(0), meta, grid_dim, block_dim, kernarg_bytes)
    {
        return qm.access_profile();
    }
    if let Some(ug) = decode_ggml_unary_gated_silu_params(KernelHandle(0), meta, kernarg_bytes) {
        return ug.access_profile();
    }
    if let Some(fc) =
        decode_ggml_fattn_combine_params(KernelHandle(0), meta, grid_dim, block_dim, kernarg_bytes)
    {
        let reads = vec![
            ByteInterval::from_base_len(
                fc.vkq_parts_ptr,
                u64::from(fc.ncols)
                    .saturating_mul(u64::from(fc.parallel_blocks))
                    .saturating_mul(4),
            ),
            ByteInterval::from_base_len(
                fc.vkq_meta_ptr,
                u64::from(fc.n_heads)
                    .saturating_mul(u64::from(fc.parallel_blocks))
                    .saturating_mul(8),
            ),
        ];
        let writes = vec![ByteInterval::from_base_len(
            fc.dst_ptr,
            u64::from(fc.ncols).saturating_mul(4),
        )];
        return StepAccessProfile::exact(reads, writes);
    }
    if let Some(rdec) = decode_ggml_rope_params(meta, grid_dim, block_dim, kernarg_bytes) {
        let prof = rdec.access_profile(memory);
        if !prof.unknown {
            return prof;
        }
    }
    if let Some(sprof) = decode_ggml_set_rows_access(memory, meta, kernarg_bytes) {
        return sprof;
    }
    compute_ir_kernel_access(memory, meta, ir_kernel, kernarg_bytes, ro_cache)
}

fn compute_ir_kernel_access(
    memory: &MemoryPool,
    meta: &KernelMetadata,
    ir_kernel: Option<&IrKernel>,
    kernarg_bytes: &[u8],
    ro_cache: Option<&mut HashMap<usize, Vec<bool>>>,
) -> StepAccessProfile {
    let Some(ir_k) = ir_kernel else {
        return StepAccessProfile::unknown();
    };
    if meta.args.len() != ir_k.params.len() {
        return StepAccessProfile::unknown();
    }
    let cached_ro;
    let ro_flags: &[bool] = if let Some(cache) = ro_cache {
        let key = ir_k as *const IrKernel as usize;
        cache
            .entry(key)
            .or_insert_with(|| detect_readonly_global_ptr_params(ir_k))
    } else {
        cached_ro = detect_readonly_global_ptr_params(ir_k);
        &cached_ro
    };
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (idx, arg_meta) in meta.args.iter().enumerate() {
        if arg_meta.size > 8 {
            if ir_k.params[idx].align < 8 {
                continue;
            }
            return StepAccessProfile::unknown();
        }
        if arg_meta.size < 8 {
            continue;
        }
        let s = arg_meta.offset as usize;
        let Some(slice) = kernarg_bytes.get(s..s + 8) else {
            return StepAccessProfile::unknown();
        };
        let val = u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]);
        if val == 0 {
            continue;
        }
        if let Some((alloc_base, alloc_size)) = memory.allocation_bounds(val) {
            let iv = ByteInterval::from_base_len(alloc_base, alloc_size as u64);
            if !reads.contains(&iv) {
                reads.push(iv);
            }
            if ro_flags.get(idx).copied() != Some(true) && !writes.contains(&iv) {
                writes.push(iv);
            }
        } else if val >= 0x1_0000 && matches!(ir_k.params[idx].ty, IrType::U64 | IrType::I64) {
            // Could be a `USERPTR` / external virtual address not tracked by `MemoryPool`.
            return StepAccessProfile::unknown();
        }
    }
    StepAccessProfile::exact(reads, writes)
}

fn encode_kernel_dispatch_packet_no_ka(
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
    lds_limit: u32,
) -> Result<[u8; 64], RuntimeError> {
    let setup = if grid_dim[2] > 1 || block_dim[2] > 1 {
        3
    } else if grid_dim[1] > 1 || block_dim[1] > 1 {
        2
    } else {
        1
    };
    let pkt = KernelDispatchPacket {
        header: encode_aql_header(
            AqlPacketType::KernelDispatch,
            true,
            FenceScope::System,
            FenceScope::System,
        ),
        setup,
        workgroup_size_x: u16::try_from(block_dim[0])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.x exceeds u16".to_owned()))?,
        workgroup_size_y: u16::try_from(block_dim[1])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.y exceeds u16".to_owned()))?,
        workgroup_size_z: u16::try_from(block_dim[2])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.z exceeds u16".to_owned()))?,
        reserved0: 0,
        grid_size_x: grid_dim[0].saturating_mul(block_dim[0]),
        grid_size_y: grid_dim[1].saturating_mul(block_dim[1]),
        grid_size_z: grid_dim[2].saturating_mul(block_dim[2]),
        private_segment_size: metadata.private_segment_fixed_size,
        group_segment_size: checked_group_segment_size(
            metadata.group_segment_fixed_size,
            shared_mem,
            lds_limit,
        )?,
        kernel_object: kernel_handle.0,
        kernarg_address: 0,
        reserved2: 0,
        completion_signal: 0,
    };
    Ok(pkt.to_bytes())
}

fn patch_packet_geometry_and_ka(
    pkt: &mut [u8; 64],
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    group_bytes: u32,
    kernarg_va: u64,
) -> Result<(), RuntimeError> {
    let setup: u16 = if grid_dim[2] > 1 || block_dim[2] > 1 {
        3
    } else if grid_dim[1] > 1 || block_dim[1] > 1 {
        2
    } else {
        1
    };
    let wx = u16::try_from(block_dim[0])
        .map_err(|_| RuntimeError::InvalidArgument("block_dim.x exceeds u16".to_owned()))?;
    let wy = u16::try_from(block_dim[1])
        .map_err(|_| RuntimeError::InvalidArgument("block_dim.y exceeds u16".to_owned()))?;
    let wz = u16::try_from(block_dim[2])
        .map_err(|_| RuntimeError::InvalidArgument("block_dim.z exceeds u16".to_owned()))?;
    let gx = grid_dim[0].saturating_mul(block_dim[0]);
    let gy = grid_dim[1].saturating_mul(block_dim[1]);
    let gz = grid_dim[2].saturating_mul(block_dim[2]);

    pkt[2..4].copy_from_slice(&setup.to_le_bytes());
    pkt[4..6].copy_from_slice(&wx.to_le_bytes());
    pkt[6..8].copy_from_slice(&wy.to_le_bytes());
    pkt[8..10].copy_from_slice(&wz.to_le_bytes());
    pkt[12..16].copy_from_slice(&gx.to_le_bytes());
    pkt[16..20].copy_from_slice(&gy.to_le_bytes());
    pkt[20..24].copy_from_slice(&gz.to_le_bytes());
    pkt[24..28].copy_from_slice(&metadata.private_segment_fixed_size.to_le_bytes());
    pkt[28..32].copy_from_slice(&group_bytes.to_le_bytes());
    pkt[32..40].copy_from_slice(&kernel_handle.0.to_le_bytes());
    pkt[40..48].copy_from_slice(&kernarg_va.to_le_bytes());
    Ok(())
}

fn push_baked_aql_packet_with_recipe(
    steps: &mut Vec<BakedStep>,
    step_recipes: &mut Vec<BakedStepRecipe>,
    batch_accesses: &mut Vec<Vec<StepAccessProfile>>,
    pkt: [u8; 64],
    access: StepAccessProfile,
    recipe: PacketRecipe,
) -> (usize, usize) {
    if let (
        Some(BakedStep::AqlBatch(batch)),
        Some(BakedStepRecipe::AqlBatch(recipes)),
        Some(accesses),
    ) = (
        steps.last_mut(),
        step_recipes.last_mut(),
        batch_accesses.last_mut(),
    ) {
        let p_idx = batch.len();
        batch.push(pkt);
        recipes.push(recipe);
        accesses.push(access);
        (steps.len() - 1, p_idx)
    } else {
        let b_idx = steps.len();
        steps.push(BakedStep::AqlBatch(vec![pkt]));
        step_recipes.push(BakedStepRecipe::AqlBatch(vec![recipe]));
        batch_accesses.push(vec![access]);
        (b_idx, 0)
    }
}

/// Reorders maximal contiguous runs of known-access kernel dispatches inside an AQL batch
/// by hazard-level wavefront `(level, orig_idx)`, grouping concurrent siblings (`Q || K || V`,
/// `bcast(Q) || bcast(K) || bcast(V)`, `rope || set_rows`, `quantize_mmq || clear`) so hardware
/// runs every wave with `barrier = false` until the wave boundary. Returns flipped `(a, b)`
/// reordered-index pairs that must remain non-conflicting during in-place updates.
fn wavefront_schedule_aql_batch(
    batch: &mut [[u8; 64]],
    accesses: &mut [StepAccessProfile],
    recipes: &mut [PacketRecipe],
) -> Vec<(usize, usize)> {
    let n = batch.len();
    if n < 3 || accesses.len() != n || recipes.len() != n {
        return Vec::new();
    }
    fn is_movable(pkt: &[u8; 64], acc: &StepAccessProfile) -> bool {
        if acc.unknown || acc.is_explicit_barrier {
            return false;
        }
        let hdr = u16::from_le_bytes([pkt[0], pkt[1]]);
        let (pkt_type, _, _, _) = decode_aql_header(hdr);
        pkt_type == AqlPacketType::KernelDispatch as u8
    }

    let mut guards = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !is_movable(&batch[i], &accesses[i]) {
            i += 1;
            continue;
        }
        let lo = i;
        while i < n && is_movable(&batch[i], &accesses[i]) {
            i += 1;
        }
        let hi = i;
        let len = hi - lo;
        if len < 3 {
            continue;
        }
        let mut level = vec![0u32; len];
        for r in 0..len {
            let mut lv = 0u32;
            for l in 0..r {
                if accesses[lo + r].conflicts_with(&accesses[lo + l]) {
                    lv = lv.max(level[l].saturating_add(1));
                }
            }
            level[r] = lv;
        }
        let mut perm: Vec<usize> = (0..len).collect();
        perm.sort_by_key(|&orig| (level[orig], orig));
        if perm.iter().enumerate().all(|(new_i, &old_i)| new_i == old_i) {
            continue;
        }
        for p1 in 0..len {
            for p2 in (p1 + 1)..len {
                if perm[p1] > perm[p2] {
                    guards.push((lo + p1, lo + p2));
                }
            }
        }
        let old_batch = batch[lo..hi].to_vec();
        let old_accesses = accesses[lo..hi].to_vec();
        let old_recipes = recipes[lo..hi].to_vec();
        for (dst, &old_off) in perm.iter().enumerate() {
            batch[lo + dst] = old_batch[old_off];
            accesses[lo + dst] = old_accesses[old_off].clone();
            recipes[lo + dst] = old_recipes[old_off].clone();
        }
    }
    guards
}

fn assign_aql_batch_fences_and_barriers(
    batch: &mut [[u8; 64]],
    accesses: &[StepAccessProfile],
    force_system_fence: bool,
    allow_concurrent: bool,
) {
    let n = batch.len();
    if n == 0 || accesses.len() != n {
        return;
    }
    let mut barriers = vec![true; n];
    let mut is_dispatch = vec![false; n];
    let mut sys_coll = vec![false; n];
    let mut wave_start = 0usize;

    for i in 0..n {
        let hdr = u16::from_le_bytes([batch[i][0], batch[i][1]]);
        let (pkt_type, _, _, _) = decode_aql_header(hdr);
        let kd = pkt_type == AqlPacketType::KernelDispatch as u8;
        is_dispatch[i] = kd;
        sys_coll[i] = kd && accesses[i].is_system_collective;
        if i == 0 || !allow_concurrent || !kd || accesses[i].is_explicit_barrier || accesses[i].unknown {
            barriers[i] = true;
            wave_start = i;
        } else {
            let conflict = (wave_start..i)
                .any(|prev| !is_dispatch[prev] || accesses[i].conflicts_with(&accesses[prev]));
            if conflict {
                barriers[i] = true;
                wave_start = i;
            } else {
                barriers[i] = false;
            }
        }
    }

    for i in 0..n {
        if sys_coll[i] {
            barriers[i] = true;
            if i + 1 < n && is_dispatch[i + 1] {
                barriers[i + 1] = true;
            }
        }
    }

    // Mark every dispatch in the wave immediately preceding a system collective as needing System release.
    let mut next_wave_sys = vec![false; n];
    for (i, &is_sys) in sys_coll.iter().enumerate().take(n) {
        if is_sys && i > 0 {
            let mut j = i - 1;
            loop {
                next_wave_sys[j] = true;
                if barriers[j] || j == 0 {
                    break;
                }
                j -= 1;
            }
        }
    }

    let final_wave_start = barriers.iter().rposition(|&b| b).unwrap_or(0);
    for i in 0..n {
        if !is_dispatch[i] {
            continue;
        }
        let acquire = if force_system_fence
            || i == 0
            || sys_coll[i]
            || (i > 0 && sys_coll[i - 1])
        {
            FenceScope::System
        } else if !barriers[i] {
            FenceScope::None
        } else {
            FenceScope::Agent
        };
        let release = if force_system_fence
            || i >= final_wave_start
            || sys_coll[i]
            || next_wave_sys[i]
        {
            FenceScope::System
        } else {
            FenceScope::Agent
        };
        let new_hdr = encode_aql_header(AqlPacketType::KernelDispatch, barriers[i], acquire, release);
        batch[i][0..2].copy_from_slice(&new_hdr.to_le_bytes());
    }
}

struct PageAlignedHostBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: Exclusively owned page-aligned byte buffer with no thread-local state.
unsafe impl Send for PageAlignedHostBuf {}
unsafe impl Sync for PageAlignedHostBuf {}

impl PageAlignedHostBuf {
    fn new_zeroed(total_bytes: usize) -> Result<Self, RuntimeError> {
        let alloc_bytes = total_bytes.max(GRAPH_KERNARG_PAGE_ALIGN);
        let layout =
            Layout::from_size_align(alloc_bytes, GRAPH_KERNARG_PAGE_ALIGN).map_err(|_| {
                RuntimeError::InvalidArgument("invalid page-aligned kernarg layout".to_owned())
            })?;
        // SAFETY: `alloc_bytes >= 4096 > 0` and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            RuntimeError::InvalidArgument("host memory allocation failed for kernarg ring".to_owned())
        })?;
        Ok(Self { ptr, layout })
    }
}

impl Drop for PageAlignedHostBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `PageAlignedHostBuf::new_zeroed`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

struct KernargRingArena {
    host_buf: PageAlignedHostBuf,
    gpu_base: u64,
    slot_stride: usize,
    slot_used_bytes: usize,
    is_userptr: bool,
    released: bool,
}

impl KernargRingArena {
    fn allocate(
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        device: usize,
        min_slot_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        let slot_stride = min_slot_bytes
            .max(GRAPH_KERNARG_PAGE_ALIGN)
            .div_ceil(GRAPH_KERNARG_PAGE_ALIGN)
            * GRAPH_KERNARG_PAGE_ALIGN;
        let slot_used_bytes = min_slot_bytes.clamp(1, slot_stride);
        let total_bytes = slot_stride
            .checked_mul(GRAPH_KERNARG_RING_SLOTS)
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("graph kernarg ring byte size overflow".to_owned())
            })?;
        let host_buf = PageAlignedHostBuf::new_zeroed(total_bytes)?;
        // Default to device-local VRAM (`memory.alloc` + single contiguous `copy_htod` per slot
        // publish) so 100k+ GPU workgroups per token cache `s_load` kernargs in local HBM/L2/SQC
        // instead of stalling on PCIe `USERPTR` system-RAM reads. Unified-memory APUs may opt into
        // zero-copy host `USERPTR` via `AMDA_GRAPH_USERPTR_KERNARGS=1`.
        let use_userptr = std::env::var("AMDA_GRAPH_USERPTR_KERNARGS").as_deref() == Ok("1");
        let (gpu_base, is_userptr) = if use_userptr {
            match backend.register_userptr(device, host_buf.ptr.as_ptr(), total_bytes) {
                Ok(va) => (va, true),
                Err(_) => {
                    let va = memory.alloc(backend, device, total_bytes, GRAPH_KERNARG_PAGE_ALIGN)?;
                    (va, false)
                }
            }
        } else {
            let va = memory.alloc(backend, device, total_bytes, GRAPH_KERNARG_PAGE_ALIGN)?;
            (va, false)
        };
        Ok(Self {
            host_buf,
            gpu_base,
            slot_stride,
            slot_used_bytes,
            is_userptr,
            released: false,
        })
    }

    const fn slot_gpu_base(&self, slot: usize) -> u64 {
        self.gpu_base + (slot * self.slot_stride) as u64
    }

    // SAFETY: Caller must hold exclusive write access to `slot` (e.g. `ExecGraphState` mutex and
    // `!slot_busy[slot]`).
    #[allow(clippy::mut_from_ref)]
    unsafe fn slot_host_slice_mut(&self, slot: usize) -> &mut [u8] {
        let base = unsafe { self.host_buf.ptr.as_ptr().add(slot * self.slot_stride) };
        unsafe { std::slice::from_raw_parts_mut(base, self.slot_stride) }
    }

    unsafe fn copy_slot_used_bytes(&self, dst_slot: usize, src_slot: usize) {
        if dst_slot != src_slot {
            unsafe {
                let src = self.host_buf.ptr.as_ptr().add(src_slot * self.slot_stride);
                let dst = self.host_buf.ptr.as_ptr().add(dst_slot * self.slot_stride);
                core::ptr::copy_nonoverlapping(src, dst, self.slot_used_bytes);
            }
        }
    }

    fn publish_slot(
        &self,
        backend: &dyn DeviceBackend,
        device: usize,
        slot: usize,
    ) -> Result<(), RuntimeError> {
        if self.is_userptr {
            fence(Ordering::Release);
            Ok(())
        } else {
            let src = unsafe {
                let base = self.host_buf.ptr.as_ptr().add(slot * self.slot_stride);
                std::slice::from_raw_parts(base, self.slot_used_bytes)
            };
            backend.copy_htod(device, self.slot_gpu_base(slot), src)?;
            Ok(())
        }
    }

    fn release(&mut self, backend: &dyn DeviceBackend, memory: &MemoryPool, device: usize) {
        if self.released {
            return;
        }
        self.released = true;
        if self.is_userptr {
            let _ = backend.unregister_userptr(device, self.gpu_base);
        } else {
            let _ = memory.free(backend, device, self.gpu_base);
        }
    }
}

const GRAPH_MEMSET_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Clone)]
enum BakedStep {
    AqlBatch(Vec<[u8; 64]>),
    MemcpyDtoD {
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        dst: u64,
        value: u32,
        count: usize,
    },
    MemcpyHtoD {
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
}

impl BakedStep {
    fn logical_len(&self) -> usize {
        match self {
            Self::AqlBatch(batch) => batch.len(),
            _ => 1,
        }
    }
}

struct ExecGraphState {
    steps: Vec<BakedStep>,
    last_node_keys: Vec<NodeUpdateKey>,
    last_batch_accesses: Vec<Vec<StepAccessProfile>>,
    active_slot: usize,
    slot_busy: [bool; GRAPH_KERNARG_RING_SLOTS],
    in_place_updates: u64,
    launches: u64,
}

/// Instantiated GPU execution graph holding pre-baked AQL packets and a 4-slot ring-buffered
/// coherent `USERPTR` kernarg arena for zero-ioctl in-place `cudaGraphExecUpdate`.
pub struct ExecutableGraph {
    backend: Arc<dyn DeviceBackend>,
    memory: Arc<MemoryPool>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    signal_pool: Option<Arc<Mutex<Vec<SignalId>>>>,
    device: usize,
    isa: IsaTarget,
    compute_units: u32,
    is_mock_backend: bool,
    lds_limit: u32,
    warp_pack_allowed: bool,
    force_system_fence: bool,
    allow_concurrent: bool,
    expected_node_count: usize,
    expected_edges: Vec<(usize, usize)>,
    expected_topo: Vec<usize>,
    elided_quants: Vec<ElidedQuantizeRule>,
    elided_mmq_fixups: Vec<ElidedMmqFixupRule>,
    elided_fattn_combines: Vec<ElidedFattnCombineRule>,
    has_transients: bool,
    mmvq_table: Option<Arc<MmvqNativeTable>>,
    mmq_table: Option<Arc<MmqNativeTable>>,
    fattn_table: Option<Arc<FattnNativeTable>>,
    step_recipes: Vec<BakedStepRecipe>,
    batch_reorder_guards: Vec<Vec<(usize, usize)>>,
    kernarg_arena: Option<KernargRingArena>,
    state: Mutex<ExecGraphState>,
    transient_pool_ptr: Option<u64>,
    alt_vy_scratch_ptr: Option<u64>,
    alt_q_scratch_ptr: Option<u64>,
    alias_stats: AliasStats,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
    fused_code_objects: Vec<CodeObjectId>,
    fused_pairs: usize,
    pub fusion_candidates: Vec<FusionCandidate>,
}

impl ExecutableGraph {
    /// Returns the number of pre-baked execution steps.
    pub fn step_count(&self) -> usize {
        let guard = self.state.lock().expect("exec graph state lock");
        guard.steps.iter().map(BakedStep::logical_len).sum()
    }

    /// Returns how many producer-consumer or horizontal sibling kernel pairs were fused.
    pub fn fused_pairs(&self) -> usize {
        self.fused_pairs
    }

    /// Returns how many times this graph executable has been updated in place without re-instantiation.
    pub fn in_place_update_count(&self) -> u64 {
        self.state
            .lock()
            .expect("exec graph state lock")
            .in_place_updates
    }

    /// Returns `true` when the 4-slot kernarg ring is backed by zero-copy host `USERPTR` memory.
    pub fn is_userptr_kernarg_ring(&self) -> bool {
        self.kernarg_arena.as_ref().is_some_and(|a| a.is_userptr)
    }

    /// Returns how many pre-baked `KernelDispatch` AQL packets have `barrier = false` (concurrent siblings).
    pub fn concurrent_packet_count(&self) -> usize {
        let guard = self.state.lock().expect("exec graph state lock");
        let mut count = 0usize;
        for step in &guard.steps {
            if let BakedStep::AqlBatch(batch) = step {
                for pkt in batch {
                    let hdr = u16::from_le_bytes([pkt[0], pkt[1]]);
                    let (pt, barrier, _, _) = decode_aql_header(hdr);
                    if pt == AqlPacketType::KernelDispatch as u8 && !barrier {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Returns how many pre-baked `KernelDispatch` AQL packets use `FenceScope::Agent` for L2 retention.
    pub fn agent_fence_packet_count(&self) -> usize {
        let guard = self.state.lock().expect("exec graph state lock");
        let mut count = 0usize;
        for step in &guard.steps {
            if let BakedStep::AqlBatch(batch) = step {
                for pkt in batch {
                    let hdr = u16::from_le_bytes([pkt[0], pkt[1]]);
                    let (pt, _, acq, rel) = decode_aql_header(hdr);
                    if pt == AqlPacketType::KernelDispatch as u8
                        && (acq == FenceScope::Agent || rel == FenceScope::Agent)
                    {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Returns how many captured `cudaMallocAsync` buffers are owned by this graph.
    pub fn captured_alloc_count(&self) -> usize {
        self.captured_allocs.as_ref().map_or(0, |g| g.len())
    }

    /// Returns static activation lifetime aliasing statistics for this instantiated graph.
    pub fn alias_stats(&self) -> AliasStats {
        self.alias_stats
    }

    /// Returns the base address of the compacted transient activation VRAM pool, if allocated.
    pub fn transient_pool_ptr(&self) -> Option<u64> {
        self.transient_pool_ptr
    }

    /// Updates all baked kernargs and AQL packet geometries in place using the 4-slot ring arena
    /// when `new_graph` matches this executable graph's topology and kernel handles.
    ///
    /// Returns `Ok(true)` when updated in place (zero allocations / zero code-object reloads),
    /// or `Ok(false)` when topology or kernel structure diverged so the caller should re-instantiate.
    pub fn try_update_in_place(&self, new_graph: &ExecutionGraph) -> Result<bool, RuntimeError> {
        Ok(self
            .try_update_in_place_with_promoted(new_graph, None, false)?
            .unwrap_or(false))
    }

    /// Fast zero-allocation probe returning `true` when `new_graph` is byte-for-byte identical
    /// to the last baked graph state (no kernarg write, no slot rotation, no DMA copy needed).
    pub(crate) fn try_fast_noop_update(
        &self,
        new_graph: &ExecutionGraph,
        mut lookup_promoted: impl FnMut(KernelHandle) -> Option<KernelHandle>,
    ) -> bool {
        if std::env::var("AMDA_DISABLE_GRAPH_INPLACE_UPDATE").as_deref() == Ok("1") {
            return false;
        }
        if self.has_transients
            || !new_graph.transient_allocs.is_empty()
            || new_graph.nodes.len() != self.expected_node_count
            || new_graph.edges != self.expected_edges
        {
            return false;
        }
        let mut guard = self.state.lock().expect("exec graph state lock");
        if guard.last_node_keys.len() != new_graph.nodes.len() {
            return false;
        }
        for (node, key) in new_graph.nodes.iter().zip(&guard.last_node_keys) {
            if !key.matches_node(node, &mut lookup_promoted) {
                return false;
            }
        }
        guard.in_place_updates += 1;
        true
    }

    /// Internal in-place update supporting promoted Tier 1 kernel checks and a `nonblocking_only`
    /// fast probe (`Ok(None)` means ring wrap synchronization or non-USERPTR DMA copy is needed,
    /// so the caller should release outer locks and retry with `nonblocking_only = false`).
    pub(crate) fn try_update_in_place_with_promoted(
        &self,
        new_graph: &ExecutionGraph,
        promoted_kernels: Option<&PromotedKernelMap>,
        nonblocking_only: bool,
    ) -> Result<Option<bool>, RuntimeError> {
        let _ = (
            self.isa,
            self.compute_units,
            self.is_mock_backend,
            &self.mmvq_table,
            &self.mmq_table,
            &self.fattn_table,
        );
        if std::env::var("AMDA_DISABLE_GRAPH_INPLACE_UPDATE").as_deref() == Ok("1") {
            return Ok(Some(false));
        }
        if self.has_transients
            || !new_graph.transient_allocs.is_empty()
            || new_graph.nodes.len() != self.expected_node_count
            || new_graph.edges != self.expected_edges
        {
            return Ok(Some(false));
        }

        let mut guard = self.state.lock().expect("exec graph state lock");
        let nodes = &new_graph.nodes;
        let lookup_prom =
            |kh: KernelHandle| promoted_kernels.and_then(|m| m.get(&kh)).map(|(ph, _, _)| *ph);
        let mut changed_nodes = vec![true; nodes.len()];
        let mut any_changed = guard.last_node_keys.len() != nodes.len();
        if !any_changed {
            for (idx, (node, key)) in nodes.iter().zip(&guard.last_node_keys).enumerate() {
                let same = key.matches_node(node, lookup_prom);
                changed_nodes[idx] = !same;
                if !same {
                    any_changed = true;
                }
            }
            if !any_changed {
                guard.in_place_updates += 1;
                return Ok(Some(true));
            }
        }

        new_graph.validate_group_segments(self.lds_limit)?;
        if self
            .dirty_queues
            .lock()
            .expect("dirty queues lock")
            .is_empty()
        {
            guard.slot_busy = [false; GRAPH_KERNARG_RING_SLOTS];
        }
        let prev_slot = guard.active_slot;
        let next_slot = (prev_slot + 1) % GRAPH_KERNARG_RING_SLOTS;
        let needs_copy = self.kernarg_arena.as_ref().is_some_and(|a| !a.is_userptr);
        if nonblocking_only && (guard.slot_busy[next_slot] || needs_copy) {
            return Ok(None);
        }
        if guard.slot_busy[next_slot] {
            self.sync_all_dirty_queues()?;
            guard.slot_busy = [false; GRAPH_KERNARG_RING_SLOTS];
        }

        if let Some(arena) = self.kernarg_arena.as_ref() {
            unsafe {
                arena.copy_slot_used_bytes(next_slot, prev_slot);
            }
        }
        let slot_gpu_base = self
            .kernarg_arena
            .as_ref()
            .map_or(0, |a| a.slot_gpu_base(next_slot));
        let mut candidate_steps = guard.steps.clone();
        let mut candidate_batch_accesses = guard.last_batch_accesses.clone();

        for rule in &self.elided_quants {
            let span_start = rule.prod_after_pos.saturating_sub(1);
            let rule_dirty = changed_nodes[rule.src_quant_idx]
                || changed_nodes[rule.dup_idx]
                || self.expected_topo[span_start..=rule.dup_pos]
                    .iter()
                    .any(|&i| changed_nodes[i]);
            if !rule_dirty {
                continue;
            }
            match rule.kind {
                ElidedQuantizeKind::DecodeQ8_1 => {
                    let Some(qlive) = nodes
                        .get(rule.src_quant_idx)
                        .and_then(decode_ggml_quantize_q8_1_node)
                    else {
                        return Ok(Some(false));
                    };
                    let Some(qcand) = nodes
                        .get(rule.dup_idx)
                        .and_then(decode_ggml_quantize_q8_1_node)
                    else {
                        return Ok(Some(false));
                    };
                    if qcand.orig_handle != rule.dup_handle
                        || !new_graph.is_redundant_live_quantize(
                            &self.expected_topo,
                            rule.prod_after_pos,
                            &qlive,
                            rule.dup_pos,
                            &qcand,
                        )
                    {
                        return Ok(Some(false));
                    }
                }
                ElidedQuantizeKind::PrefillMmqQ8_1 => {
                    let Some(qlive) = nodes
                        .get(rule.src_quant_idx)
                        .and_then(decode_ggml_quantize_mmq_node)
                    else {
                        return Ok(Some(false));
                    };
                    let Some(qcand) = nodes
                        .get(rule.dup_idx)
                        .and_then(decode_ggml_quantize_mmq_node)
                    else {
                        return Ok(Some(false));
                    };
                    if qcand.orig_handle != rule.dup_handle
                        || !new_graph.is_redundant_live_quantize_mmq(
                            &self.expected_topo,
                            rule.prod_after_pos,
                            &qlive,
                            rule.dup_pos,
                            &qcand,
                        )
                    {
                        return Ok(Some(false));
                    }
                }
            }
        }

        for rule in &self.elided_fattn_combines {
            let dirty = changed_nodes[rule.tile_idx]
                || changed_nodes[rule.combine_idx]
                || self.expected_topo[rule.tile_pos + 1..rule.combine_pos]
                    .iter()
                    .any(|&i| changed_nodes[i]);
            if !dirty {
                continue;
            }
            let Some(GraphNode::KernelLaunch {
                kernel_handle: th,
                fattn_tile_symbol: Some(tp),
                metadata: t_meta,
                grid_dim: t_grid,
                kernarg_bytes: t_ka,
                ..
            }) = nodes.get(rule.tile_idx)
            else {
                return Ok(Some(false));
            };
            if *th != rule.tile_handle || *tp != rule.tile_parsed || t_grid[1] <= 1 {
                return Ok(Some(false));
            }
            let Some(dec) = decode_ggml_fattn_tile_launch(*tp, t_meta, t_ka) else {
                return Ok(Some(false));
            };
            let Some(GraphNode::KernelLaunch {
                kernel_handle: ch,
                is_fattn_combine: true,
                metadata: c_meta,
                kernarg_bytes: c_ka,
                ..
            }) = nodes.get(rule.combine_idx)
            else {
                return Ok(Some(false));
            };
            if *ch != rule.combine_handle || dec.dst_meta_ptr == 0 {
                return Ok(Some(false));
            }
            let Some((parts_ptr, meta_ptr, real_dst_ptr)) =
                decode_ggml_fattn_combine_ptrs(c_meta, c_ka)
            else {
                return Ok(Some(false));
            };
            if parts_ptr != dec.dst_ptr
                || meta_ptr != dec.dst_meta_ptr
                || !fattn_combine_gap_safe(
                    nodes,
                    &self.expected_topo[(rule.tile_pos + 1)..rule.combine_pos],
                    parts_ptr,
                    meta_ptr,
                    real_dst_ptr,
                )
            {
                return Ok(Some(false));
            }
        }

        for rule in &self.elided_mmq_fixups {
            if !changed_nodes[rule.mmq_idx] && !changed_nodes[rule.fixup_idx] {
                continue;
            }
            let Some(GraphNode::KernelLaunch {
                mmq_symbol: Some(parsed),
                metadata: m_meta,
                kernarg_bytes: m_ka,
                ..
            }) = nodes.get(rule.mmq_idx)
            else {
                return Ok(Some(false));
            };
            let Some(dec) = decode_ggml_mmq_launch(*parsed, m_meta, m_ka) else {
                return Ok(Some(false));
            };
            let Some(GraphNode::KernelLaunch {
                kernel_handle: fh,
                is_mmq_fixup: true,
                metadata: f_meta,
                kernarg_bytes: f_ka,
                ..
            }) = nodes.get(rule.fixup_idx)
            else {
                return Ok(Some(false));
            };
            if *fh != rule.fixup_handle || dec.tmp_fixup_ptr == 0 {
                return Ok(Some(false));
            }
            let Some((f_dst, f_tmp)) = decode_ggml_mmq_fixup_ptrs(f_meta, f_ka) else {
                return Ok(Some(false));
            };
            if f_dst != dec.dst_ptr || f_tmp != dec.tmp_fixup_ptr {
                return Ok(Some(false));
            }
        }

        for (step_idx, recipe) in self.step_recipes.iter().enumerate() {
            match (recipe, &mut candidate_steps[step_idx]) {
                (BakedStepRecipe::AqlBatch(pkt_recipes), BakedStep::AqlBatch(batch)) => {
                    if pkt_recipes.len() != batch.len() {
                        return Ok(Some(false));
                    }
                    let has_cached_acc = candidate_batch_accesses
                        .get(step_idx)
                        .is_some_and(|v| v.len() == pkt_recipes.len());
                    let mut batch_accesses = if has_cached_acc {
                        std::mem::take(&mut candidate_batch_accesses[step_idx])
                    } else {
                        vec![StepAccessProfile::unknown(); pkt_recipes.len()]
                    };
                    let mut access_changed = !has_cached_acc;
                    for (p_idx, p_rec) in pkt_recipes.iter().enumerate() {
                        let pkt = &mut batch[p_idx];
                        let ka_va = if p_rec.ka_capacity > 0 {
                            slot_gpu_base + p_rec.ka_offset as u64
                        } else {
                            0
                        };
                        if has_cached_acc
                            && packet_recipe_unchanged(
                                &p_rec.kind,
                                &self.expected_topo,
                                &changed_nodes,
                            )
                        {
                            if p_rec.ka_capacity > 0 {
                                pkt[40..48].copy_from_slice(&ka_va.to_le_bytes());
                            }
                            continue;
                        }
                        let prev_is_sys = batch_accesses[p_idx].is_system_collective;
                        let write_ka = |bytes: &[u8]| -> bool {
                            if bytes.is_empty() && p_rec.ka_capacity == 0 {
                                return true;
                            }
                            let Some(arena) = self.kernarg_arena.as_ref() else {
                                return false;
                            };
                            if bytes.len() > p_rec.ka_capacity {
                                return false;
                            }
                            let dst = unsafe { arena.slot_host_slice_mut(next_slot) };
                            let slice = &mut dst[p_rec.ka_offset..p_rec.ka_offset + p_rec.ka_capacity];
                            slice[..bytes.len()].copy_from_slice(bytes);
                            if bytes.len() < p_rec.ka_capacity {
                                slice[bytes.len()..].fill(0);
                            }
                            true
                        };
                        let mut set_access = |new_acc: StepAccessProfile| {
                            if batch_accesses[p_idx] != new_acc {
                                batch_accesses[p_idx] = new_acc;
                                access_changed = true;
                            }
                        };

                        match &p_rec.kind {
                            PacketRecipeKind::RegularKernel {
                                node_idx,
                                orig_handle,
                                dispatched_base_handle,
                                wp_candidate,
                                active_meta,
                                arg0_ptr_override,
                            } => {
                                let Some(GraphNode::KernelLaunch {
                                    kernel_handle,
                                    metadata,
                                    ir_kernel,
                                    grid_dim,
                                    block_dim,
                                    shared_mem,
                                    kernarg_bytes,
                                    raw_args,
                                    ..
                                }) = nodes.get(*node_idx)
                                else {
                                    return Ok(Some(false));
                                };
                                if kernel_handle != orig_handle {
                                    return Ok(Some(false));
                                }
                                let cur_base = promoted_kernels
                                    .and_then(|m| m.get(kernel_handle))
                                    .map_or(*kernel_handle, |(ph, _, _)| *ph);
                                if cur_base != *dispatched_base_handle {
                                    return Ok(Some(false));
                                }
                                let mut new_ka = repack_kernargs_if_needed(
                                    metadata,
                                    active_meta,
                                    kernarg_bytes,
                                    raw_args.as_deref(),
                                )?;
                                if let Some((expected_orig, new_ptr)) = *arg0_ptr_override {
                                    let Some(a0) = active_meta.args.first().filter(|a| a.size == 8)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    let off = a0.offset as usize;
                                    if read_ka_u64(&new_ka, off) != Some(expected_orig) {
                                        return Ok(Some(false));
                                    }
                                    new_ka[off..off + 8].copy_from_slice(&new_ptr.to_le_bytes());
                                }
                                if !write_ka(&new_ka) {
                                    return Ok(Some(false));
                                }
                                let (final_h, final_grid, final_block, packed_fixed) =
                                    apply_graph_warp_pack(
                                        self.warp_pack_allowed,
                                        *dispatched_base_handle,
                                        *wp_candidate,
                                        *grid_dim,
                                        *block_dim,
                                        *shared_mem,
                                    );
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    final_h,
                                    active_meta,
                                    final_grid,
                                    final_block,
                                    checked_group_segment_size(
                                        packed_fixed.unwrap_or(active_meta.group_segment_fixed_size),
                                        *shared_mem,
                                        self.lds_limit,
                                    )?,
                                    ka_va,
                                )?;
                                set_access(compute_node_kernel_access(
                                    &self.memory,
                                    active_meta,
                                    ir_kernel.as_deref(),
                                    final_grid,
                                    final_block,
                                    &new_ka,
                                    None,
                                ));
                            }
                            PacketRecipeKind::NativeRmsNormQ8_1 {
                                rms_idx,
                                rms_orig_handle,
                                quant_idx,
                                quant_orig_handle,
                                native_meta,
                            } => {
                                let Some(rms) =
                                    nodes.get(*rms_idx).and_then(decode_ggml_rms_norm_f32_node)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(q0) = nodes
                                    .get(*quant_idx)
                                    .and_then(decode_ggml_quantize_q8_1_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if rms.orig_handle != *rms_orig_handle
                                    || q0.orig_handle != *quant_orig_handle
                                    || !validate_rms_norm_quantize_pair(&rms, &q0)
                                {
                                    return Ok(Some(false));
                                }
                                let ka = pack_ggml_rms_norm_q8_1_kernargs(
                                    rms.x_ptr,
                                    rms.mul_ptr,
                                    rms.add_ptr,
                                    rms.dst_ptr,
                                    q0.vy_ptr,
                                    rms.ncols,
                                    q0.ne0 as u32,
                                    rms.eps,
                                    rms.scale_out,
                                );
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    [1, 1, 1],
                                    [amda_compiler::q4_gemv::GGML_RMS_NORM_Q8_1_THREADS, 1, 1],
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(rms_norm_q8_1_access_profile(&rms, &q0));
                            }
                            PacketRecipeKind::NativeRmsNormQ8_1Direct {
                                rms_idx,
                                rms_orig_handle,
                                native_meta,
                            } => {
                                let Some(rms) =
                                    nodes.get(*rms_idx).and_then(decode_ggml_rms_norm_f32_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if rms.convert_q8_1_ptr == 0
                                    || rms.orig_handle != *rms_orig_handle
                                    || !validate_rms_norm_q8_1_direct(&rms)
                                {
                                    return Ok(Some(false));
                                }
                                let ka = pack_ggml_rms_norm_q8_1_kernargs(
                                    rms.x_ptr,
                                    rms.mul_ptr,
                                    rms.add_ptr,
                                    rms.dst_ptr,
                                    rms.convert_q8_1_ptr,
                                    rms.ncols,
                                    rms.ncols,
                                    rms.eps,
                                    rms.scale_out,
                                );
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    [1, 1, 1],
                                    [amda_compiler::q4_gemv::GGML_RMS_NORM_Q8_1_THREADS, 1, 1],
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(rms_norm_q8_1_direct_access_profile(&rms));
                            }
                            PacketRecipeKind::NativeFattnCombineQ8_1 {
                                fc_idx,
                                fc_orig_handle,
                                quant_idx,
                                quant_orig_handle,
                                native_meta,
                                vy_override,
                            } => {
                                let Some(fc) =
                                    nodes.get(*fc_idx).and_then(decode_ggml_fattn_combine_node)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(q0) = nodes
                                    .get(*quant_idx)
                                    .and_then(decode_ggml_quantize_q8_1_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if fc.orig_handle != *fc_orig_handle
                                    || q0.orig_handle != *quant_orig_handle
                                    || !validate_fattn_combine_quantize_pair(&fc, &q0)
                                {
                                    return Ok(Some(false));
                                }
                                if vy_override.is_none() && fattn_combine_vy_aliases_inputs(&fc, &q0)
                                {
                                    return Ok(Some(false));
                                }
                                if vy_override.is_some()
                                    && q0.vy_written_bytes() > ALT_VY_SCRATCH_BYTES as u64
                                {
                                    return Ok(Some(false));
                                }
                                let ka = pack_ggml_fattn_combine_q8_1_kernargs(
                                    fc.vkq_parts_ptr,
                                    fc.vkq_meta_ptr,
                                    fc.dst_ptr,
                                    vy_override.unwrap_or(q0.vy_ptr),
                                    fc.d_head,
                                    fc.n_heads,
                                    fc.parallel_blocks,
                                    q0.ne0 as u32,
                                );
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    [fc.n_heads, 1, 1],
                                    [amda_compiler::q4_gemv::GGML_FATTN_COMBINE_Q8_1_THREADS, 1, 1],
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(fattn_combine_q8_1_access_profile(
                                    &fc,
                                    &q0,
                                    *vy_override,
                                ));
                            }
                            PacketRecipeKind::NativeMmvqGluQ8_1 {
                                mmvq_idx,
                                mmvq_orig_handle,
                                parsed,
                                quant_idx,
                                quant_orig_handle,
                                native_meta,
                                vy_override,
                                dst_dead_after_pos,
                            } => {
                                let Some((nh, np, dec)) =
                                    nodes.get(*mmvq_idx).and_then(decode_graph_node_mmvq)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(q0) = nodes
                                    .get(*quant_idx)
                                    .and_then(decode_ggml_quantize_q8_1_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if nh != *mmvq_orig_handle
                                    || np != *parsed
                                    || q0.orig_handle != *quant_orig_handle
                                    || !validate_mmvq_glu_quantize_pair(&dec, &q0)
                                {
                                    return Ok(Some(false));
                                }
                                if vy_override.is_none() && mmvq_glu_vy_aliases_inputs(&dec, &q0) {
                                    return Ok(Some(false));
                                }
                                if vy_override.is_some()
                                    && q0.vy_written_bytes() > ALT_VY_SCRATCH_BYTES as u64
                                {
                                    return Ok(Some(false));
                                }
                                let dst_iv = ByteInterval::from_base_len(
                                    dec.dst_ptr,
                                    u64::from(dec.nrows_dst).saturating_mul(4),
                                );
                                let skip_dst_now = new_graph.is_f32_temp_dead_after(
                                    &self.expected_topo,
                                    *dst_dead_after_pos,
                                    dst_iv,
                                    &[],
                                );
                                let ka = pack_ggml_mmvq_glu_q8_1_kernargs(
                                    dec.vx_ptr,
                                    dec.vy_ptr,
                                    dec.gate_ptr,
                                    if skip_dst_now { 0 } else { dec.dst_ptr },
                                    vy_override.unwrap_or(q0.vy_ptr),
                                    dec.ncols_x,
                                    dec.stride_row_x,
                                    dec.nrows_dst,
                                    dec.glu_op,
                                    dec.glu_limit,
                                    q0.ne0 as u32,
                                );
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    [dec.nrows_dst / 32, 1, 1],
                                    [amda_compiler::GGML_MMVQ_GLU_Q8_1_THREADS, 1, 1],
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(mmvq_glu_q8_1_access_profile(
                                    &dec,
                                    &q0,
                                    *vy_override,
                                    skip_dst_now,
                                ));
                            }
                            PacketRecipeKind::NativeRopeQkSetRowsV {
                                q_rope_idx,
                                q_rope_orig_handle,
                                k_rope_idx,
                                k_rope_orig_handle,
                                v_set_idx,
                                v_set_orig_handle,
                                q_src_override,
                                native_meta,
                            } => {
                                let Some(rq) =
                                    nodes.get(*q_rope_idx).and_then(decode_ggml_rope_node)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(rk) =
                                    nodes.get(*k_rope_idx).and_then(decode_ggml_rope_node)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(vs) =
                                    nodes.get(*v_set_idx).and_then(decode_ggml_set_rows_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if rq.orig_handle != *q_rope_orig_handle
                                    || rk.orig_handle != *k_rope_orig_handle
                                    || vs.orig_handle != *v_set_orig_handle
                                {
                                    return Ok(Some(false));
                                }
                                let eff_override = match *q_src_override {
                                    Some((orig, alt)) if rq.x_ptr == orig => Some(alt),
                                    Some(_) => return Ok(Some(false)),
                                    None => None,
                                };
                                let Some((grid, block, ka, access)) = build_rope_qk_set_rows_v_step(
                                    &rq,
                                    &rk,
                                    &vs,
                                    eff_override,
                                    &self.memory,
                                ) else {
                                    return Ok(Some(false));
                                };
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    grid,
                                    block,
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(access);
                            }
                            PacketRecipeKind::NativeMmq {
                                node_idx,
                                orig_handle,
                                parsed,
                                variant,
                                had_split_k,
                                native_meta,
                            } => {
                                let Some(GraphNode::KernelLaunch {
                                    kernel_handle: nh,
                                    mmq_symbol: Some(np),
                                    metadata: n_meta,
                                    kernarg_bytes: n_ka,
                                    ..
                                }) = nodes.get(*node_idx)
                                else {
                                    return Ok(Some(false));
                                };
                                let dec = if self.compute_units > 0 || self.isa.is_cdna() {
                                    decode_ggml_mmq_launch_for_target(
                                        *np,
                                        n_meta,
                                        n_ka,
                                        self.compute_units,
                                        self.isa.is_cdna(),
                                    )
                                } else {
                                    decode_ggml_mmq_launch(*np, n_meta, n_ka)
                                };
                                let Some(dec) = dec else {
                                    return Ok(Some(false));
                                };
                                if *nh != *orig_handle
                                    || *np != *parsed
                                    || dec.variant != *variant
                                    || (dec.split_k > 1 && dec.dst_clear_words > 0) != *had_split_k
                                {
                                    return Ok(Some(false));
                                }
                                if !write_ka(&dec.kernarg) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    dec.grid_dim,
                                    dec.block_dim,
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(mmq_access_profile(&dec));
                            }
                            PacketRecipeKind::NativeMmqClear {
                                node_idx,
                                orig_handle,
                                parsed,
                                memop_meta,
                            } => {
                                let Some(GraphNode::KernelLaunch {
                                    kernel_handle: nh,
                                    mmq_symbol: Some(np),
                                    metadata: n_meta,
                                    kernarg_bytes: n_ka,
                                    ..
                                }) = nodes.get(*node_idx)
                                else {
                                    return Ok(Some(false));
                                };
                                let dec = if self.compute_units > 0 || self.isa.is_cdna() {
                                    decode_ggml_mmq_launch_for_target(
                                        *np,
                                        n_meta,
                                        n_ka,
                                        self.compute_units,
                                        self.isa.is_cdna(),
                                    )
                                } else {
                                    decode_ggml_mmq_launch(*np, n_meta, n_ka)
                                };
                                let Some(dec) = dec else {
                                    return Ok(Some(false));
                                };
                                if *nh != *orig_handle
                                    || *np != *parsed
                                    || dec.split_k <= 1
                                    || dec.dst_clear_words == 0
                                    || !dec.dst_ptr.is_multiple_of(4)
                                {
                                    return Ok(Some(false));
                                }
                                let n_words = dec.dst_clear_words as u64;
                                let blocks = n_words
                                    .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                    .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                    as u32;
                                let d_b = dec.dst_ptr.to_le_bytes();
                                let v_b = 0u32.to_le_bytes();
                                let n_b = n_words.to_le_bytes();
                                let ka = pack_kernargs(memop_meta, &[&d_b, &v_b, &n_b])?;
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    memop_meta,
                                    [blocks, 1, 1],
                                    [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                    memop_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(StepAccessProfile::exact(
                                    Vec::new(),
                                    vec![ByteInterval::from_base_len(
                                        dec.dst_ptr,
                                        (dec.dst_clear_words as u64).saturating_mul(4),
                                    )],
                                ));
                            }
                            PacketRecipeKind::NativeMmqGlu {
                                node_a_idx,
                                node_b_idx,
                                swiglu_idx,
                                handle_a,
                                handle_b,
                                swiglu_handle,
                                parsed_a,
                                parsed_b,
                                a_is_gate,
                                dup_quant,
                                src_quant_idx,
                                fixup_a,
                                fixup_b,
                                dst_dead_after_pos,
                                native_meta,
                            } => {
                                let is_cdna = self.isa.is_cdna();
                                let Some((ha, pa, dec_a)) = nodes.get(*node_a_idx).and_then(|n| {
                                    decode_graph_node_mmq(n, self.compute_units, is_cdna)
                                })
                                else {
                                    return Ok(Some(false));
                                };
                                let Some((hb, pb, dec_b)) = nodes.get(*node_b_idx).and_then(|n| {
                                    decode_graph_node_mmq(n, self.compute_units, is_cdna)
                                })
                                else {
                                    return Ok(Some(false));
                                };
                                let Some(swiglu) = nodes
                                    .get(*swiglu_idx)
                                    .and_then(decode_ggml_unary_gated_silu_node)
                                else {
                                    return Ok(Some(false));
                                };
                                if ha != *handle_a
                                    || hb != *handle_b
                                    || swiglu.orig_handle != *swiglu_handle
                                    || pa != *parsed_a
                                    || pb != *parsed_b
                                    || dec_a.nchannels_y != 1
                                    || dec_a.nsamples_y != 1
                                    || dec_b.nchannels_y != 1
                                    || dec_b.nsamples_y != 1
                                    || dec_b.ncols_x != dec_a.ncols_x
                                    || dec_b.nrows_x != dec_a.nrows_x
                                    || dec_b.ncols_dst != dec_a.ncols_dst
                                    || dec_b.stride_row_x != dec_a.stride_row_x
                                    || dec_b.y_ptr != dec_a.y_ptr
                                    || dec_b.ncols_y != dec_a.ncols_y
                                    || dec_b.stride_col_dst != dec_a.stride_col_dst
                                    || dec_a.stride_col_dst != dec_a.nrows_x
                                    || dec_a.dst_ptr == dec_b.dst_ptr
                                    || swiglu.n != u64::from(dec_a.nrows_x)
                                    || swiglu.k
                                        != u64::from(dec_a.nrows_x)
                                            .saturating_mul(u64::from(dec_a.ncols_dst))
                                {
                                    return Ok(Some(false));
                                }
                                if let Some((fi, fh)) = *fixup_a {
                                    let Some(got) = nodes.get(fi).and_then(|n| {
                                        match_mmq_fixup_node(n, dec_a.dst_ptr, dec_a.tmp_fixup_ptr)
                                    }) else {
                                        return Ok(Some(false));
                                    };
                                    if got != fh || dec_a.tmp_fixup_ptr == 0 {
                                        return Ok(Some(false));
                                    }
                                }
                                if let Some((fi, fh)) = *fixup_b {
                                    let Some(got) = nodes.get(fi).and_then(|n| {
                                        match_mmq_fixup_node(n, dec_b.dst_ptr, dec_b.tmp_fixup_ptr)
                                    }) else {
                                        return Ok(Some(false));
                                    };
                                    if got != fh || dec_b.tmp_fixup_ptr == 0 {
                                        return Ok(Some(false));
                                    }
                                }
                                if let Some((d_idx, d_h, prod_after_pos)) = *dup_quant {
                                    let Some(s_idx) = *src_quant_idx else {
                                        return Ok(Some(false));
                                    };
                                    let Some(qlive) = nodes
                                        .get(s_idx)
                                        .and_then(decode_ggml_quantize_mmq_node)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    let Some(qcand) = nodes
                                        .get(d_idx)
                                        .and_then(decode_ggml_quantize_mmq_node)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    let dup_pos = self
                                        .expected_topo
                                        .iter()
                                        .position(|&x| x == d_idx)
                                        .unwrap_or(usize::MAX);
                                    if qcand.orig_handle != d_h
                                        || dup_pos == usize::MAX
                                        || !new_graph.is_redundant_live_quantize_mmq(
                                            &self.expected_topo,
                                            prod_after_pos,
                                            &qlive,
                                            dup_pos,
                                            &qcand,
                                        )
                                    {
                                        return Ok(Some(false));
                                    }
                                }
                                let (gate_dec, up_dec) = if *a_is_gate {
                                    if swiglu.x_ptr != dec_a.dst_ptr
                                        || swiglu.g_ptr != dec_b.dst_ptr
                                    {
                                        return Ok(Some(false));
                                    }
                                    (&dec_a, &dec_b)
                                } else {
                                    if swiglu.x_ptr != dec_b.dst_ptr
                                        || swiglu.g_ptr != dec_a.dst_ptr
                                    {
                                        return Ok(Some(false));
                                    }
                                    (&dec_b, &dec_a)
                                };
                                let ab_bytes = u64::from(dec_a.ncols_dst)
                                    .saturating_mul(u64::from(dec_a.stride_col_dst))
                                    .saturating_mul(4);
                                let swiglu_iv = ByteInterval::from_base_len(swiglu.dst_ptr, ab_bytes);
                                if (dec_a.dst_ptr != swiglu.dst_ptr
                                    && !new_graph.is_f32_temp_dead_after(
                                        &self.expected_topo,
                                        *dst_dead_after_pos,
                                        ByteInterval::from_base_len(dec_a.dst_ptr, ab_bytes),
                                        &[swiglu_iv],
                                    ))
                                    || (dec_b.dst_ptr != swiglu.dst_ptr
                                        && !new_graph.is_f32_temp_dead_after(
                                            &self.expected_topo,
                                            *dst_dead_after_pos,
                                            ByteInterval::from_base_len(dec_b.dst_ptr, ab_bytes),
                                            &[swiglu_iv],
                                        ))
                                {
                                    return Ok(Some(false));
                                }
                                let (glu_ka, grid_dim, glu_dec) = build_mmq_glu_kernargs_and_dec(
                                    gate_dec,
                                    up_dec,
                                    swiglu.dst_ptr,
                                );
                                if !write_ka(&glu_ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    grid_dim,
                                    [amda_compiler::GGML_MMQ_THREADS, 1, 1],
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(mmq_access_profile(&glu_dec));
                            }
                            PacketRecipeKind::NativeGgmlFattn {
                                tile_idx,
                                tile_handle,
                                tile_parsed,
                                combine_idx,
                                combine_handle,
                                native_meta,
                            } => {
                                let Some(GraphNode::KernelLaunch {
                                    kernel_handle: th,
                                    fattn_tile_symbol: Some(tp),
                                    metadata: t_meta,
                                    grid_dim: t_grid,
                                    kernarg_bytes: t_ka,
                                    ..
                                }) = nodes.get(*tile_idx)
                                else {
                                    return Ok(Some(false));
                                };
                                if *th != *tile_handle || *tp != *tile_parsed {
                                    return Ok(Some(false));
                                }
                                let Some(mut dec) = decode_ggml_fattn_tile_launch(*tp, t_meta, t_ka)
                                else {
                                    return Ok(Some(false));
                                };
                                if let Some(cidx) = *combine_idx {
                                    if t_grid[1] <= 1 || dec.dst_meta_ptr == 0 {
                                        return Ok(Some(false));
                                    }
                                    let Some(GraphNode::KernelLaunch {
                                        kernel_handle: ch,
                                        is_fattn_combine: true,
                                        metadata: c_meta,
                                        kernarg_bytes: c_ka,
                                        ..
                                    }) = nodes.get(cidx)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if Some(*ch) != *combine_handle {
                                        return Ok(Some(false));
                                    }
                                    let Some((parts_ptr, meta_ptr, real_dst_ptr)) =
                                        decode_ggml_fattn_combine_ptrs(c_meta, c_ka)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if parts_ptr != dec.dst_ptr || meta_ptr != dec.dst_meta_ptr {
                                        return Ok(Some(false));
                                    }
                                    patch_ggml_fattn_dst_ptr(&mut dec.kernarg, real_dst_ptr);
                                } else if t_grid[1] > 1 && dec.dst_meta_ptr != 0 {
                                    return Ok(Some(false));
                                }
                                if !write_ka(&dec.kernarg) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    dec.grid_dim,
                                    dec.block_dim,
                                    native_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(StepAccessProfile::unknown());
                            }
                            PacketRecipeKind::NativeMmvqSingle {
                                node_idx,
                                orig_handle,
                                parsed,
                                width,
                                native_meta,
                                fused_quantize,
                                vy_override,
                            } => {
                                let Some(node) = nodes.get(*node_idx) else {
                                    return Ok(Some(false));
                                };
                                let Some((nh, np, mut dec)) = decode_graph_node_mmvq(node) else {
                                    return Ok(Some(false));
                                };
                                if nh != *orig_handle || np != *parsed || dec.width != *width {
                                    return Ok(Some(false));
                                }
                                let mut ka = dec.kernarg;
                                let mut fused_x_src = None;
                                let mut single_smem = 0u32;
                                if let Some((q_idx, q_orig_h, after_pos)) = *fused_quantize {
                                    if dec.width != MmvqWaveWidth::W64 {
                                        return Ok(Some(false));
                                    }
                                    let Some(q0) =
                                        nodes.get(q_idx).and_then(decode_ggml_quantize_q8_1_node)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if q0.orig_handle != q_orig_h
                                        || !validate_single_quantize_mmvq_pair(&q0, &dec)
                                        || !new_graph.is_vy_dead_after(
                                            &self.expected_topo,
                                            after_pos,
                                            q0.vy_ptr,
                                            q0.vy_written_bytes(),
                                        )
                                    {
                                        return Ok(Some(false));
                                    }
                                    ka[8..16].copy_from_slice(&q0.x_ptr.to_le_bytes());
                                    ka[108..112].copy_from_slice(&1u32.to_le_bytes());
                                    single_smem = dyn_lds_vy_bytes(dec.width, dec.ncols_x);
                                    fused_x_src = Some(q0.x_ptr);
                                } else if let Some((alt_ptr, q_idx, q_orig_h, after_pos)) =
                                    *vy_override
                                {
                                    let Some(q0) =
                                        nodes.get(q_idx).and_then(decode_ggml_quantize_q8_1_node)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if q0.orig_handle != q_orig_h
                                        || dec.grid_dim[1] != 1
                                        || dec.grid_dim[2] != 1
                                        || dec.vy_ptr != q0.vy_ptr
                                        || dec.ncols_x != q0.ne00
                                        || !new_graph.is_vy_dead_after(
                                            &self.expected_topo,
                                            after_pos,
                                            q0.vy_ptr,
                                            q0.vy_written_bytes(),
                                        )
                                    {
                                        return Ok(Some(false));
                                    }
                                    dec.vy_ptr = alt_ptr;
                                    ka[8..16].copy_from_slice(&alt_ptr.to_le_bytes());
                                }
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    dec.grid_dim,
                                    dec.block_dim,
                                    checked_group_segment_size(
                                        native_meta.group_segment_fixed_size,
                                        single_smem,
                                        self.lds_limit,
                                    )?,
                                    ka_va,
                                )?;
                                set_access(mmvq_1d_access_profile_with_src(&dec, fused_x_src));
                            }
                            PacketRecipeKind::NativeMmvqQkv {
                                node_indices,
                                count,
                                orig_handles,
                                parsed,
                                width,
                                native_meta,
                                fused_quantize,
                                interleaved_rope_idx,
                                q_dst_override,
                            } => {
                                let Some((h0, p0, mut dec0)) =
                                    nodes.get(node_indices[0]).and_then(decode_graph_node_mmvq)
                                else {
                                    return Ok(Some(false));
                                };
                                let Some((h1, p1, dec1)) =
                                    nodes.get(node_indices[1]).and_then(decode_graph_node_mmvq)
                                else {
                                    return Ok(Some(false));
                                };
                                if h0 != orig_handles[0]
                                    || h1 != orig_handles[1]
                                    || p0 != *parsed
                                    || p1 != *parsed
                                {
                                    return Ok(Some(false));
                                }
                                let dec2_opt = if *count == 3 {
                                    let Some((h2, p2, dec2)) = nodes
                                        .get(node_indices[2])
                                        .and_then(decode_graph_node_mmvq)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if h2 != orig_handles[2] || p2 != *parsed {
                                        return Ok(Some(false));
                                    }
                                    Some(dec2)
                                } else {
                                    None
                                };
                                let orig_q_dst = dec0.dst_ptr;
                                if let Some((alt_q, after_pos)) = *q_dst_override {
                                    let q_raw_bytes = u64::from(dec0.nrows_dst).saturating_mul(4);
                                    let mut overwritten = [ByteInterval::from_base_len(0, 0); 2];
                                    let mut n_ov = 0usize;
                                    overwritten[n_ov] = ByteInterval::from_base_len(
                                        dec1.dst_ptr,
                                        u64::from(dec1.nrows_dst).saturating_mul(4),
                                    );
                                    n_ov += 1;
                                    if let Some(ref d2) = dec2_opt {
                                        overwritten[n_ov] = ByteInterval::from_base_len(
                                            d2.dst_ptr,
                                            u64::from(d2.nrows_dst).saturating_mul(4),
                                        );
                                        n_ov += 1;
                                    }
                                    if q_raw_bytes > ALT_Q_SCRATCH_BYTES as u64
                                        || !new_graph.is_f32_temp_dead_after(
                                            &self.expected_topo,
                                            after_pos,
                                            ByteInterval::from_base_len(orig_q_dst, q_raw_bytes),
                                            &overwritten[..n_ov],
                                        )
                                    {
                                        return Ok(Some(false));
                                    }
                                    dec0.dst_ptr = alt_q;
                                }
                                let ok = match dec2_opt.as_ref() {
                                    Some(d2) => can_merge_mmvq_siblings(&[&dec0, &dec1, d2]),
                                    None => can_merge_mmvq_siblings(&[&dec0, &dec1]),
                                };
                                if !ok {
                                    return Ok(Some(false));
                                }
                                let Some(total_rows) = dec0
                                    .nrows_dst
                                    .checked_add(dec1.nrows_dst)
                                    .and_then(|r| {
                                        r.checked_add(dec2_opt.as_ref().map_or(0, |d| d.nrows_dst))
                                    })
                                else {
                                    return Ok(Some(false));
                                };
                                if MmvqWaveWidth::select_for_shape(dec0.ncols_x, total_rows)
                                    != *width
                                {
                                    return Ok(Some(false));
                                }

                                let rope_dec_opt = match *interleaved_rope_idx {
                                    Some(ri) => {
                                        let Some(mut rdec) =
                                            nodes.get(ri).and_then(decode_ggml_rope_node)
                                        else {
                                            return Ok(Some(false));
                                        };
                                        if rdec.x_ptr != orig_q_dst || rdec.has_set_rows {
                                            return Ok(Some(false));
                                        }
                                        if let Some((alt_q, _)) = *q_dst_override {
                                            rdec.x_ptr = alt_q;
                                        }
                                        Some(rdec)
                                    }
                                    None => None,
                                };

                                let mut fused_x_src = None;
                                if let Some(ref qrec) = *fused_quantize {
                                    let Some(&(q0_idx, q0_h)) = qrec.quant_nodes.first() else {
                                        return Ok(Some(false));
                                    };
                                    let Some(q0) =
                                        nodes.get(q0_idx).and_then(decode_ggml_quantize_q8_1_node)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if q0.orig_handle != q0_h
                                        || dec0.vy_ptr != q0.vy_ptr
                                        || dec0.ncols_x != q0.ne00
                                        || total_rows > MAX_FUSED_QUANTIZE_ROWS
                                        || q0.ne00 > MAX_FUSED_QUANTIZE_NCOLS
                                        || !validate_qkv_quantize_no_alias(
                                            &q0,
                                            &dec0,
                                            &dec1,
                                            dec2_opt.as_ref(),
                                            rope_dec_opt.as_ref(),
                                        )
                                        || !new_graph.is_vy_dead_after(
                                            &self.expected_topo,
                                            qrec.after_pos,
                                            q0.vy_ptr,
                                            q0.vy_written_bytes(),
                                        )
                                    {
                                        return Ok(Some(false));
                                    }
                                    for &(qd_idx, qd_h) in &qrec.quant_nodes[1..] {
                                        let Some(qd) = nodes
                                            .get(qd_idx)
                                            .and_then(decode_ggml_quantize_q8_1_node)
                                        else {
                                            return Ok(Some(false));
                                        };
                                        if qd.orig_handle != qd_h || !qd.same_operation(&q0) {
                                            return Ok(Some(false));
                                        }
                                    }
                                    fused_x_src = Some(q0.x_ptr);
                                }

                                if let Some(ref rdec) = rope_dec_opt {
                                    let kv_access = mmvq_kv_tail_access_profile(
                                        &dec1,
                                        dec2_opt.as_ref(),
                                        fused_x_src,
                                        dec0.vy_ptr,
                                    );
                                    let rope_access = rdec.access_profile(&self.memory);
                                    if rope_access.unknown || rope_access.conflicts_with(&kv_access)
                                    {
                                        return Ok(Some(false));
                                    }
                                }

                                let mut ka =
                                    pack_ggml_mmvq_qkv3_kernargs(&dec0, &dec1, dec2_opt.as_ref());
                                let qkv_smem = if let Some(x_ptr) = fused_x_src {
                                    if *width != MmvqWaveWidth::W64 {
                                        return Ok(Some(false));
                                    }
                                    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
                                    ka[108..112].copy_from_slice(&1u32.to_le_bytes());
                                    dyn_lds_vy_bytes(*width, dec0.ncols_x)
                                } else {
                                    0
                                };
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    native_meta,
                                    [width.grid_x_for_rows(total_rows), 1, 1],
                                    [width.threads(), 1, 1],
                                    checked_group_segment_size(
                                        native_meta.group_segment_fixed_size,
                                        qkv_smem,
                                        self.lds_limit,
                                    )?,
                                    ka_va,
                                )?;
                                set_access(mmvq_qkv_access_profile_with_src(
                                    &dec0,
                                    &dec1,
                                    dec2_opt.as_ref(),
                                    fused_x_src,
                                ));
                            }
                            PacketRecipeKind::GpuMemopDtoD {
                                node_idx,
                                elem_bytes,
                                memop_meta,
                            } => {
                                let Some(GraphNode::MemcpyDtoD { dst, src, len }) =
                                    nodes.get(*node_idx)
                                else {
                                    return Ok(Some(false));
                                };
                                if *len == 0
                                    || *dst == *src
                                    || dst.abs_diff(*src) < *len as u64
                                    || !(*dst).is_multiple_of(*elem_bytes as u64)
                                    || !(*src).is_multiple_of(*elem_bytes as u64)
                                    || !len.is_multiple_of(*elem_bytes)
                                {
                                    return Ok(Some(false));
                                }
                                let n_items = (*len / *elem_bytes) as u64;
                                let blocks = n_items
                                    .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                    .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                    as u32;
                                let d_b = dst.to_le_bytes();
                                let s_b = src.to_le_bytes();
                                let n_b = n_items.to_le_bytes();
                                let ka = pack_kernargs(memop_meta, &[&d_b, &s_b, &n_b])?;
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    memop_meta,
                                    [blocks, 1, 1],
                                    [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                    memop_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(StepAccessProfile::exact(
                                    vec![ByteInterval::from_base_len(*src, *len as u64)],
                                    vec![ByteInterval::from_base_len(*dst, *len as u64)],
                                ));
                            }
                            PacketRecipeKind::GpuMemopMemset {
                                node_idx,
                                is_d8,
                                memop_meta,
                            } => {
                                let (dst, word, n_words, total_bytes) = if *is_d8 {
                                    let Some(GraphNode::MemsetD8 { dst, value, count }) =
                                        nodes.get(*node_idx)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if *count == 0
                                        || !dst.is_multiple_of(4)
                                        || !count.is_multiple_of(4)
                                    {
                                        return Ok(Some(false));
                                    }
                                    (*dst, u32::from_le_bytes([*value; 4]), (*count / 4) as u64, *count as u64)
                                } else {
                                    let Some(GraphNode::MemsetD32 { dst, value, count }) =
                                        nodes.get(*node_idx)
                                    else {
                                        return Ok(Some(false));
                                    };
                                    if *count == 0 || !dst.is_multiple_of(4) {
                                        return Ok(Some(false));
                                    }
                                    (*dst, *value, *count as u64, (*count as u64).saturating_mul(4))
                                };
                                let blocks = n_words
                                    .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                    .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                    as u32;
                                let d_b = dst.to_le_bytes();
                                let v_b = word.to_le_bytes();
                                let n_b = n_words.to_le_bytes();
                                let ka = pack_kernargs(memop_meta, &[&d_b, &v_b, &n_b])?;
                                if !write_ka(&ka) {
                                    return Ok(Some(false));
                                }
                                let cur_handle = KernelHandle(u64::from_le_bytes([
                                    pkt[32], pkt[33], pkt[34], pkt[35], pkt[36], pkt[37], pkt[38],
                                    pkt[39],
                                ]));
                                patch_packet_geometry_and_ka(
                                    pkt,
                                    cur_handle,
                                    memop_meta,
                                    [blocks, 1, 1],
                                    [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                    memop_meta.group_segment_fixed_size,
                                    ka_va,
                                )?;
                                set_access(StepAccessProfile::exact(
                                    Vec::new(),
                                    vec![ByteInterval::from_base_len(dst, total_bytes)],
                                ));
                            }
                            PacketRecipeKind::FrozenFusedNodes {
                                snapshots,
                                fused_kernargs,
                            } => {
                                if snapshots.is_empty() {
                                    return Ok(Some(false));
                                }
                                for snap in snapshots {
                                    if new_graph.snapshot_kernel_node(snap.node_idx).as_ref()
                                        != Some(snap)
                                    {
                                        return Ok(Some(false));
                                    }
                                }
                                if !write_ka(fused_kernargs) {
                                    return Ok(Some(false));
                                }
                                pkt[40..48].copy_from_slice(&ka_va.to_le_bytes());
                                set_access(if prev_is_sys {
                                    StepAccessProfile::system_collective()
                                } else {
                                    StepAccessProfile::unknown()
                                });
                            }
                            PacketRecipeKind::Barrier { node_idx } => {
                                if !matches!(nodes.get(*node_idx), Some(GraphNode::Barrier)) {
                                    return Ok(Some(false));
                                }
                                set_access(StepAccessProfile::barrier());
                            }
                        }
                    }
                    if access_changed {
                        if let Some(guards) = self.batch_reorder_guards.get(step_idx) {
                            for &(a, b) in guards {
                                let (Some(acc_a), Some(acc_b)) =
                                    (batch_accesses.get(a), batch_accesses.get(b))
                                else {
                                    return Ok(Some(false));
                                };
                                if acc_a.unknown || acc_b.unknown || acc_b.conflicts_with(acc_a) {
                                    return Ok(Some(false));
                                }
                            }
                        }
                        assign_aql_batch_fences_and_barriers(
                            batch,
                            &batch_accesses,
                            self.force_system_fence,
                            self.allow_concurrent,
                        );
                    }
                    if step_idx < candidate_batch_accesses.len() {
                        candidate_batch_accesses[step_idx] = batch_accesses;
                    }
                }
                (BakedStepRecipe::HostMemcpyDtoD { node_idx }, step_out) => {
                    let Some(GraphNode::MemcpyDtoD { dst, src, len }) = nodes.get(*node_idx) else {
                        return Ok(Some(false));
                    };
                    if *len == 0 || *dst == *src {
                        return Ok(Some(false));
                    }
                    *step_out = BakedStep::MemcpyDtoD {
                        dst: *dst,
                        src: *src,
                        len: *len,
                    };
                }
                (BakedStepRecipe::HostMemsetD8 { node_idx }, step_out) => {
                    let Some(GraphNode::MemsetD8 { dst, value, count }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    if *count == 0 {
                        return Ok(Some(false));
                    }
                    *step_out = BakedStep::MemsetD8 {
                        dst: *dst,
                        value: *value,
                        count: *count,
                    };
                }
                (BakedStepRecipe::HostMemsetD32 { node_idx }, step_out) => {
                    let Some(GraphNode::MemsetD32 { dst, value, count }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    if *count == 0 {
                        return Ok(Some(false));
                    }
                    let _ = count.checked_mul(4).ok_or_else(|| {
                        RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
                    })?;
                    *step_out = BakedStep::MemsetD32 {
                        dst: *dst,
                        value: *value,
                        count: *count,
                    };
                }
                (
                    BakedStepRecipe::HostNativeMmqClear {
                        node_idx,
                        orig_handle,
                        parsed,
                    },
                    step_out,
                ) => {
                    let Some(GraphNode::KernelLaunch {
                        kernel_handle: nh,
                        mmq_symbol: Some(np),
                        metadata: n_meta,
                        kernarg_bytes: n_ka,
                        ..
                    }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    let dec = if self.compute_units > 0 || self.isa.is_cdna() {
                        decode_ggml_mmq_launch_for_target(
                            *np,
                            n_meta,
                            n_ka,
                            self.compute_units,
                            self.isa.is_cdna(),
                        )
                    } else {
                        decode_ggml_mmq_launch(*np, n_meta, n_ka)
                    };
                    let Some(dec) = dec else {
                        return Ok(Some(false));
                    };
                    if *nh != *orig_handle
                        || *np != *parsed
                        || dec.split_k <= 1
                        || dec.dst_clear_words == 0
                    {
                        return Ok(Some(false));
                    }
                    *step_out = BakedStep::MemsetD32 {
                        dst: dec.dst_ptr,
                        value: 0,
                        count: dec.dst_clear_words,
                    };
                }
                (BakedStepRecipe::HostMemcpyHtoD { node_idx }, step_out) => {
                    let Some(GraphNode::MemcpyHtoD { dst, data }) = nodes.get(*node_idx) else {
                        return Ok(Some(false));
                    };
                    *step_out = BakedStep::MemcpyHtoD {
                        dst: *dst,
                        data: data.clone(),
                    };
                }
                (BakedStepRecipe::HostMemcpyHtoDLive { node_idx }, step_out) => {
                    let Some(GraphNode::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    *step_out = BakedStep::MemcpyHtoDLive {
                        dst: *dst,
                        src_host_addr: *src_host_addr,
                        len: *len,
                    };
                }
                (BakedStepRecipe::HostMemcpyDtoH { node_idx }, step_out) => {
                    let Some(GraphNode::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    *step_out = BakedStep::MemcpyDtoH {
                        dst_host_addr: *dst_host_addr,
                        src: *src,
                        len: *len,
                    };
                }
                (BakedStepRecipe::HostMemcpyHtoH { node_idx }, step_out) => {
                    let Some(GraphNode::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    }) = nodes.get(*node_idx)
                    else {
                        return Ok(Some(false));
                    };
                    *step_out = BakedStep::MemcpyHtoH {
                        dst_host_addr: *dst_host_addr,
                        src_host_addr: *src_host_addr,
                        len: *len,
                    };
                }
                _ => return Ok(Some(false)),
            }
        }

        if let Some(arena) = self.kernarg_arena.as_ref() {
            arena.publish_slot(&*self.backend, self.device, next_slot)?;
        }
        if guard.last_node_keys.len() == nodes.len() {
            for (idx, is_dirty) in changed_nodes.iter().copied().enumerate() {
                if is_dirty {
                    guard.last_node_keys[idx] = NodeUpdateKey::from_node(&nodes[idx], lookup_prom);
                }
            }
        } else {
            guard.last_node_keys = nodes
                .iter()
                .map(|n| NodeUpdateKey::from_node(n, lookup_prom))
                .collect();
        }
        guard.last_batch_accesses = candidate_batch_accesses;
        guard.steps = candidate_steps;
        guard.active_slot = next_slot;
        guard.in_place_updates += 1;
        Ok(Some(true))
    }

    fn sync_all_dirty_queues(&self) -> Result<(), RuntimeError> {
        let to_sync: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            dq.drain().collect()
        };
        for (idx, qid) in to_sync.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &to_sync[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn flush_before_host_step(
        &self,
        stream: Stream,
        has_pending_gpu_work: &mut bool,
    ) -> Result<(), RuntimeError> {
        let mut to_sync: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            dq.drain().collect()
        };
        if *has_pending_gpu_work && !to_sync.contains(&stream.queue_id) {
            to_sync.push(stream.queue_id);
        }
        for (idx, qid) in to_sync.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &to_sync[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        *has_pending_gpu_work = false;
        Ok(())
    }

    /// Replays all pre-baked AQL packets and device copies/memsets onto `stream`,
    /// synchronizing in-flight GPU queue work before any host-mediated memory operation,
    /// while leaving trailing AQL dispatches asynchronous and marked in `dirty_queues`.
    pub fn launch(&self, stream: Stream) -> Result<(), RuntimeError> {
        // Fast path: single pure-AQL batch (100% of steady-state LLM decode graphs!) submits
        // directly from `guard.steps[0]` without cloning the packet vector.
        {
            let mut guard = self.state.lock().expect("exec graph state lock");
            guard.launches += 1;
            let launch_no = guard.launches;
            if guard.steps.len() == 1 && matches!(&guard.steps[0], BakedStep::AqlBatch(_)) {
                let prof_on =
                    (launch_no == 5 || launch_no == 6)
                        && std::env::var("AMDA_PROFILE_GRAPH").as_deref() == Ok("1");
                if prof_on {
                    let batch_copy = match &guard.steps[0] {
                        BakedStep::AqlBatch(b) => b.clone(),
                        _ => unreachable!(),
                    };
                    let active = guard.active_slot;
                    guard.slot_busy[active] = true;
                    drop(guard);
                    self.profile_aql_batch_once(stream, &batch_copy, launch_no == 6)?;
                } else {
                    let active = guard.active_slot;
                    guard.slot_busy[active] = true;
                    let res = match &guard.steps[0] {
                        BakedStep::AqlBatch(batch) => {
                            self.backend.submit_aql_packets(stream.queue_id, batch)
                        }
                        _ => unreachable!(),
                    };
                    drop(guard);
                    res?;
                }
                self.dirty_queues
                    .lock()
                    .expect("dirty queues lock")
                    .insert(stream.queue_id);
                return Ok(());
            }
        }

        let steps_snapshot = {
            let mut guard = self.state.lock().expect("exec graph state lock");
            let active = guard.active_slot;
            guard.slot_busy[active] = true;
            guard.steps.clone()
        };

        let mut has_pending_gpu_work = false;
        let run_res = (|| -> Result<(), RuntimeError> {
            for step in &steps_snapshot {
                match step {
                    BakedStep::AqlBatch(batch) => {
                        self.backend.submit_aql_packets(stream.queue_id, batch)?;
                        has_pending_gpu_work = true;
                    }
                    BakedStep::MemcpyDtoD { dst, src, len } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            self.backend.copy_dtod(self.device, *dst, *src, *len)?;
                        }
                    }
                    BakedStep::MemsetD8 { dst, value, count } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *count > 0 {
                            let chunk_len = (*count).min(GRAPH_MEMSET_CHUNK_BYTES);
                            let chunk = vec![*value; chunk_len];
                            let mut offset = 0usize;
                            while offset < *count {
                                let n = (*count - offset).min(GRAPH_MEMSET_CHUNK_BYTES);
                                let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                                    RuntimeError::InvalidArgument(
                                        "memset graph node address overflow".to_owned(),
                                    )
                                })?;
                                self.backend.copy_htod(self.device, addr, &chunk[..n])?;
                                offset += n;
                            }
                        }
                    }
                    BakedStep::MemsetD32 { dst, value, count } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        let total_bytes = count.checked_mul(4).ok_or_else(|| {
                            RuntimeError::InvalidArgument(
                                "memset_d32 graph node size overflow".to_owned(),
                            )
                        })?;
                        if total_bytes > 0 {
                            let word = value.to_le_bytes();
                            let chunk_words = (*count).clamp(1, GRAPH_MEMSET_CHUNK_BYTES / 4);
                            let mut chunk = Vec::with_capacity(chunk_words * 4);
                            for _ in 0..chunk_words {
                                chunk.extend_from_slice(&word);
                            }
                            let mut offset = 0usize;
                            while offset < total_bytes {
                                let n = (total_bytes - offset).min(chunk.len());
                                let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                                    RuntimeError::InvalidArgument(
                                        "memset_d32 graph node address overflow".to_owned(),
                                    )
                                })?;
                                self.backend.copy_htod(self.device, addr, &chunk[..n])?;
                                offset += n;
                            }
                        }
                    }
                    BakedStep::MemcpyHtoD { dst, data } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if !data.is_empty() {
                            self.backend.copy_htod(self.device, *dst, data)?;
                        }
                    }
                    BakedStep::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *src_host_addr == 0 || *len > isize::MAX as usize {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyHtoDLive graph node".to_owned(),
                                ));
                            }
                            let src_slice = unsafe {
                                std::slice::from_raw_parts(*src_host_addr as *const u8, *len)
                            };
                            self.backend.copy_htod(self.device, *dst, src_slice)?;
                        }
                    }
                    BakedStep::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *dst_host_addr == 0 || *len > isize::MAX as usize {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyDtoH graph node".to_owned(),
                                ));
                            }
                            let dst_slice = unsafe {
                                std::slice::from_raw_parts_mut(*dst_host_addr as *mut u8, *len)
                            };
                            self.backend.copy_dtoh(self.device, dst_slice, *src)?;
                        }
                    }
                    BakedStep::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *dst_host_addr == 0
                                || *src_host_addr == 0
                                || *len > isize::MAX as usize
                            {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyHtoH graph node".to_owned(),
                                ));
                            }
                            if (*dst_host_addr).abs_diff(*src_host_addr) >= *len {
                                let src_slice = unsafe {
                                    std::slice::from_raw_parts(*src_host_addr as *const u8, *len)
                                };
                                let dst_slice = unsafe {
                                    std::slice::from_raw_parts_mut(*dst_host_addr as *mut u8, *len)
                                };
                                dst_slice.copy_from_slice(src_slice);
                            } else if *dst_host_addr != *src_host_addr {
                                unsafe {
                                    core::ptr::copy(
                                        *src_host_addr as *const u8,
                                        *dst_host_addr as *mut u8,
                                        *len,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })();

        if has_pending_gpu_work {
            self.dirty_queues
                .lock()
                .expect("dirty queues lock")
                .insert(stream.queue_id);
        }
        run_res
    }

    fn profile_aql_batch_once(
        &self,
        stream: Stream,
        batch: &[[u8; 64]],
        per_packet: bool,
    ) -> Result<(), RuntimeError> {
        use std::time::Instant;
        stream.synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())?;
        if !per_packet {
            let t0 = Instant::now();
            self.backend.submit_aql_packets(stream.queue_id, batch)?;
            stream.synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())?;
            let dt_us = t0.elapsed().as_secs_f64() * 1e6;
            eprintln!(
                "[amda:graph-prof] whole_batch packets={} orig_nodes={} fused_pairs={} gpu_us={dt_us:.1}",
                batch.len(),
                self.expected_node_count,
                self.fused_pairs,
            );
            return Ok(());
        }

        let t_base = Instant::now();
        for _ in 0..16 {
            stream.synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())?;
        }
        let sync_base_us = (t_base.elapsed().as_secs_f64() * 1e6) / 16.0;

        let pkt_recipes = match self.step_recipes.first() {
            Some(BakedStepRecipe::AqlBatch(r)) => r.as_slice(),
            _ => &[],
        };
        let mut buckets: std::collections::HashMap<String, (usize, f64, f64)> =
            std::collections::HashMap::new();
        let mut sum_raw_us = 0.0f64;
        let mut sum_net_us = 0.0f64;
        for (p_idx, pkt) in batch.iter().enumerate() {
            let wg_x = u32::from(u16::from_le_bytes([pkt[4], pkt[5]])).max(1);
            let grid_x = u32::from_le_bytes([pkt[12], pkt[13], pkt[14], pkt[15]]);
            let blocks_x = grid_x / wg_x;
            let kname = match pkt_recipes.get(p_idx).map(|r| &r.kind) {
                Some(PacketRecipeKind::RegularKernel { active_meta, .. }) => {
                    active_meta.name.as_str()
                }
                Some(
                    PacketRecipeKind::NativeRmsNormQ8_1 { native_meta, .. }
                    | PacketRecipeKind::NativeRmsNormQ8_1Direct { native_meta, .. }
                    | PacketRecipeKind::NativeFattnCombineQ8_1 { native_meta, .. }
                    | PacketRecipeKind::NativeMmvqGluQ8_1 { native_meta, .. }
                    | PacketRecipeKind::NativeRopeQkSetRowsV { native_meta, .. }
                    | PacketRecipeKind::NativeMmq { native_meta, .. }
                    | PacketRecipeKind::NativeMmqGlu { native_meta, .. }
                    | PacketRecipeKind::NativeGgmlFattn { native_meta, .. }
                    | PacketRecipeKind::NativeMmvqSingle { native_meta, .. }
                    | PacketRecipeKind::NativeMmvqQkv { native_meta, .. },
                ) => native_meta.name.as_str(),
                Some(
                    PacketRecipeKind::GpuMemopDtoD { memop_meta, .. }
                    | PacketRecipeKind::GpuMemopMemset { memop_meta, .. }
                    | PacketRecipeKind::NativeMmqClear { memop_meta, .. },
                ) => memop_meta.name.as_str(),
                Some(PacketRecipeKind::FrozenFusedNodes { .. }) => "amda_fused_chain",
                Some(PacketRecipeKind::Barrier { .. }) => "aql_barrier",
                None => "unknown",
            };
            let short_name = if kname.len() > 34 { &kname[..34] } else { kname };
            let key = format!("{short_name}[bx={blocks_x},wg={wg_x}]");

            let t0 = Instant::now();
            self.backend
                .submit_aql_packets(stream.queue_id, core::slice::from_ref(pkt))?;
            stream.synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())?;
            let raw_us = t0.elapsed().as_secs_f64() * 1e6;
            let net_us = (raw_us - sync_base_us).max(0.2);
            sum_raw_us += raw_us;
            sum_net_us += net_us;
            let entry = buckets.entry(key).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += raw_us;
            entry.2 += net_us;
        }
        let mut rows: Vec<_> = buckets.into_iter().collect();
        rows.sort_by(|a, b| b.1 .2.partial_cmp(&a.1 .2).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!(
            "[amda:graph-prof] per_packet packets={} sync_base_us={sync_base_us:.2} sum_net_us={sum_net_us:.1} sum_raw_us={sum_raw_us:.1}",
            batch.len()
        );
        for (k, (cnt, raw, net)) in rows.iter().take(20) {
            eprintln!(
                "  {:<52} calls={:>3} net_tot={:>7.1}us net_avg={:>6.2}us (raw_avg={:>6.2}us)",
                k,
                cnt,
                net,
                net / (*cnt as f64),
                raw / (*cnt as f64)
            );
        }
        Ok(())
    }
}

impl Drop for ExecutableGraph {
    fn drop(&mut self) {
        if self.kernarg_arena.is_some()
            || self.transient_pool_ptr.is_some()
            || self.alt_vy_scratch_ptr.is_some()
            || self.alt_q_scratch_ptr.is_some()
            || !self.fused_code_objects.is_empty()
        {
            let _ = self.sync_all_dirty_queues();
        }
        if let Some(mut arena) = self.kernarg_arena.take() {
            // Unregister USERPTR / free VRAM BEFORE `arena.host_buf` drops and `dealloc`s.
            arena.release(&*self.backend, &self.memory, self.device);
        }
        if let Some(pool_ptr) = self.transient_pool_ptr.take() {
            let _ = self.memory.free(&*self.backend, self.device, pool_ptr);
        }
        if let Some(alt_ptr) = self.alt_vy_scratch_ptr.take() {
            let _ = self.memory.free(&*self.backend, self.device, alt_ptr);
        }
        if let Some(alt_q) = self.alt_q_scratch_ptr.take() {
            let _ = self.memory.free(&*self.backend, self.device, alt_q);
        }
        for obj in self.fused_code_objects.drain(..) {
            let _ = self.backend.unload_code_object(obj);
        }
        let _ = self.captured_allocs.take();
    }
}

#[cfg(test)]
mod group_segment_tests {
    use super::*;

    #[test]
    fn specialized_kernels_use_their_own_fixed_layout() {
        let packed = Some((KernelHandle(2), 2048));
        let select = |dynamic| {
            apply_graph_warp_pack(true, KernelHandle(1), packed, [2, 1, 1], [32, 1, 1], dynamic)
        };
        assert_eq!(select(0), (KernelHandle(2), [1; 3], [64, 1, 1], Some(2048)));
        assert_eq!(select(4), (KernelHandle(1), [2, 1, 1], [32, 1, 1], None));

        // One block of quantized values uses 36 bytes in addition to any reduction scratch.
        let width = MmvqWaveWidth::W64;
        let dynamic = dyn_lds_vy_bytes(width, 32);
        for (isa, total) in [(IsaTarget::Gfx1151, 52), (IsaTarget::Gfx942, 36)] {
            for fixed in [width.lds_bytes(isa), width.qkv3_lds_bytes(isa)] {
                assert_eq!(checked_group_segment_size(fixed, dynamic, 65536).unwrap(), total);
            }
        }
    }
}
