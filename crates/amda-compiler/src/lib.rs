//! AMDA compiler pipeline: Fatbin unpacking, PTX parsing, AMDA IR lowering,
//! BarraCUDA-inspired Tier 0 zero-LLVM native AMDGPU ISA backend, Tier 1 LLVM IR emitter,
//! HSACO packaging, and SHA-256 caching.

pub mod aot;
pub mod attention;
pub mod backend;
pub mod cache;
pub mod cdna3_asm_gemm;
pub mod clang;
pub mod deflate;
pub mod error;
pub mod fatbin;
pub mod fusion;
pub mod ggml_fingerprint;
pub mod ir;
pub mod llvm_toolchain;
pub mod mmq;
pub mod nccl_xgmi;
pub mod ptx;
pub mod q4_gemv;
pub mod tier;
pub mod tile;
pub mod tile_m8;
pub mod zstd_dec;

pub use aot::{
    aot_bundle_summary, aot_enabled, lookup_aot_hsaco, parse_hex_key, probe_aot_exists,
    scan_embedded_fatbin_ptx, AotBundleBuilder, AotIndex, AotSummary, CORE_BUILTIN_AOT_BYTES,
};
pub use clang::{
    build_cu_target, compile_cu_to_fatbin, compile_cu_to_hsaco, compile_cu_to_ptx,
    ClangBuildOptions, ClangBuildSummary, ClangDeviceMode, ClangOutputKind,
};
pub use attention::{
    decode_ggml_fattn_combine_ptrs, decode_ggml_fattn_tile_launch, emit_flash_attn_module_llvm_ir,
    emit_flash_attn_module_llvm_ir_for_abi, flash_attn_kernel_args,
    flash_attn_module_kernel_metadata_list, flash_attn_module_kernel_metadata_list_for_target,
    flash_attn_paged_kernel_args, flash_attn_splitkv_kernel_args,
    flash_attn_splitkv_reduce_kernel_args, ggml_fattn_kernel_args, is_flash_attn_module_request,
    is_ggml_fattn_combine_symbol, parse_ggml_fattn_tile_symbol, patch_ggml_fattn_dst_ptr,
    DecodedGgmlFattnLaunch, ParsedGgmlFattnTileSymbol, FLASH_ATTN_AOT_TAG, FLASH_ATTN_DECODE_F16,
    FLASH_ATTN_DECODE_LDS_BYTES, FLASH_ATTN_DECODE_THREADS, FLASH_ATTN_KERNARG_BYTES,
    FLASH_ATTN_M8_BR128_LDS_BYTES, FLASH_ATTN_M8_BR128_THREADS, FLASH_ATTN_M8_LDS_BYTES,
    FLASH_ATTN_M8_THREADS, FLASH_ATTN_MFMA_BF16, FLASH_ATTN_MFMA_BF16_SPLITKV,
    FLASH_ATTN_MFMA_BR, FLASH_ATTN_MFMA_BR128, FLASH_ATTN_MFMA_BR64, FLASH_ATTN_MFMA_F16,
    FLASH_ATTN_MFMA_F16_BR64, FLASH_ATTN_MFMA_F16_SPLITKV, FLASH_ATTN_MFMA_LDS_BYTES,
    FLASH_ATTN_MFMA_THREADS, FLASH_ATTN_MODULE_SENTINEL, FLASH_ATTN_PAGED_F16,
    FLASH_ATTN_PAGED_KERNARG_BYTES, FLASH_ATTN_SPLITKV_KERNARG_BYTES, FLASH_ATTN_SPLITKV_REDUCE,
    FLASH_ATTN_SPLITKV_REDUCE_KERNARG_BYTES, FLASH_ATTN_WMMA_LDS_BYTES, GGML_FATTN_KERNARG_BYTES,
    GGML_FATTN_MFMA_F16, GGML_FATTN_MFMA_LDS_BYTES,
};
pub use backend::{
    allocate_registers, analyze_divergence, compile_tier0_native, verify_encoded_machine_code,
    DecodedInst, Divergence, KernelAllocation, NativeKernelCode, NativeModuleCode, PhysReg,
    RegAllocSummary,
};
pub use cache::{sha256, to_hex, ArtifactCache, CacheStats, COMPILER_CACHE_EPOCH};
pub use cdna3_asm_gemm::{
    amda_asm_gemm_kernel_args, cdna3_asm_gemm_kernel_metadata_list, cdna3_asm_gemm_kernel_name,
    emit_cdna3_asm_gemm_module, AsmGemmDtype, AsmGemmShape, AMDA_ASM_GEMM_KERNARG_BYTES,
    CDNA3_ASM_GEMM_VARIANTS,
};
pub use error::CompileError;
pub use fatbin::{
    build_compressed_ptx_fatbin_from_payload, build_hybrid_fatbin, build_lz4_ptx_fatbin,
    build_uncompressed_ptx_fatbin, build_zlib_ptx_fatbin, build_zstd_ptx_fatbin,
    inspect_module_bytes, inspect_module_bytes_for_target, lz4_compress_block,
    lz4_decompress_block, unpack_fatbin, ExtractedInput, FATBIN_KIND_AMDGPU_ELF,
};
pub use fusion::{
    emit_portable_gemm_lt_ptx, find_fusible_buffer_params, fuse_elementwise_kernels,
    match_gemm_epilogue_consumer, pack_fused_kernargs, FusedKernelPlan, FusedParamSource,
    GemmEpilogueMatch,
};
pub use ggml_fingerprint::{
    fingerprint_ggml_fattn_tile, fingerprint_ggml_mmq, fingerprint_ggml_mmvq,
    fingerprint_ggml_quantize_q8_1, fingerprint_ggml_rms_norm_f32, parse_itanium_template,
    ItaniumTemplateArg, ItaniumTemplateInfo, QuantizeQ8ArgMap, RmsNormArgMap,
};
pub use ir::{
    analyze_kernel_fusion, detect_readonly_global_ptr_params, emit_llvm_ir,
    is_wave64_warp_pack_eligible, lower_ptx_to_ir, validate_llvm_ir, AddressSpace, AtomicOp,
    BinOp, CmpOp, FusionCandidate, IrInst, IrKernel, IrModule, IrOp, IrOperand, IrParam,
    IrPredGuard, IrType, MmaSyncKind, ShuffleMode, SpecialReg, UnaryMathOp, VoteMode, WaveMode,
    WARP_PACK64_SUFFIX,
};
pub use q4_gemv::{
    decode_ggml_mmvq_launch, emit_q4_gemv_module_llvm_ir, ggml_mmvq_kernel_name,
    ggml_mmvq_qkv3_kernel_name, is_q4_gemv_module_request, pack_ggml_fattn_combine_q8_1_kernargs,
    pack_ggml_mmvq_fused_glu_kernargs, pack_ggml_mmvq_glu_q8_1_kernargs,
    pack_ggml_mmvq_qkv3_kernargs, pack_ggml_rms_norm_q8_1_kernargs,
    pack_ggml_rope_qk_set_rows_v_kernargs, parse_ggml_mmvq_symbol, q4_gemv_kernel_metadata,
    q4_gemv_module_kernel_metadata_list, DecodedGgmlMmvqLaunch, GgmlMmQuantType, GgmlMmvqAbi,
    MmvqWaveWidth, ParsedGgmlMmvqSymbol, GGML_FATTN_COMBINE_Q8_1_KERNARG_BYTES,
    GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME, GGML_FATTN_COMBINE_Q8_1_LDS_BYTES,
    GGML_MMVQ_GLU_Q8_1_KERNARG_BYTES, GGML_MMVQ_GLU_Q8_1_KERNEL_NAME,
    GGML_MMVQ_GLU_Q8_1_THREADS, GGML_MMVQ_KERNARG_BYTES, GGML_MMVQ_QKV3_KERNARG_BYTES,
    GGML_RMS_NORM_Q8_1_KERNARG_BYTES, GGML_RMS_NORM_Q8_1_KERNEL_NAME,
    GGML_RMS_NORM_Q8_1_LDS_BYTES, GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES,
    GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME, GGML_ROPE_QK_SET_ROWS_V_THREADS, Q4_GEMV_AOT_TAG,
    Q4_GEMV_KERNARG_BYTES, Q4_GEMV_KERNEL_NAME, Q4_GEMV_LDS_BYTES, Q4_GEMV_MODULE_SENTINEL,
    Q4_GEMV_ROWS_PER_BLOCK,
};
pub use llvm_toolchain::{
    assemble_amdgpu_asm_to_obj, compile_llvm_ir_and_asm_to_hsaco, compile_llvm_ir_to_hsaco,
    disassemble_hsaco_with_objdump, LlvmToolchain,
};
pub use mmq::{
    decode_ggml_mmq_fixup_ptrs, decode_ggml_mmq_launch, decode_ggml_mmq_launch_for_target,
    emit_mmq_module_llvm_ir, ggml_mmq_kernel_metadata, ggml_mmq_kernel_name,
    is_ggml_mmq_fixup_symbol, mmq_matrix_supported, mmq_module_kernel_metadata_list,
    pack_ggml_mmq_kernargs, parse_ggml_mmq_symbol, DecodedGgmlMmqLaunch, MmqTileVariant,
    ParsedGgmlMmqSymbol, GGML_MMQ_KERNARG_BYTES, GGML_MMQ_THREADS, MMQ_AOT_TAG,
    MMQ_KERNEL_COUNT, MMQ_MODULE_SENTINEL,
};
pub use nccl_xgmi::{
    emit_nccl_xgmi_llvm_ir, is_nccl_xgmi_module_request, nccl_xgmi_kernel_metadata,
    NCCL_XGMI_AOT_TAG, NCCL_XGMI_BLOCK_THREADS, NCCL_XGMI_CTRL_BYTES, NCCL_XGMI_KERNEL_COUNT,
    NCCL_XGMI_MODULE_SENTINEL, NCCL_XGMI_ONESHOT_MAX_BYTES, NCCL_XGMI_ONESHOT_WGS,
    NCCL_XGMI_TWOSHOT_WGS,
};
pub use ptx::{parse_ptx, scan_ptx_entries_fast, slice_ptx_for_single_entry, PtxModule};
pub use tier::{promote_threshold_from_env, select_tier, CompileTier, TierPolicy};
pub use tile::{
    emit_tile_gemm_module_llvm_ir, emit_tile_spec_llvm_ir, is_tile_gemm_module_request,
    tile128_gemm_kernel_metadata, tile128_lt_gemm_kernel_metadata, tile128_lt_kernel_name,
    tile_bf16_mfma_supported, tile_bf16_supported, tile_gemm_kernel_args,
    tile_gemm_kernel_metadata, tile_gemv_kernel_metadata, tile_lt_gemm_kernel_args,
    tile_lt_gemm_kernel_metadata, tile_lt_kernel_name, tile_matrix_core_supported,
    tile_mfma_supported, tile_module_kernel_metadata_list,
    tile_module_kernel_metadata_list_for_target, tile_spec_kernel_metadata, tile_wmma_supported,
    Bf16OperandAbi, TileElemType, TileShape, TileSpec, TILE128_GEMM_BF16, TILE128_GEMM_F16,
    TILE128_GEMM_LDS_BYTES, TILE_GEMM_AOT_TAG, TILE_GEMM_BF16, TILE_GEMM_F16, TILE_GEMM_LDS_BYTES,
    TILE_GEMM_MODULE_SENTINEL, TILE_GEMV_LDS_BYTES, TILE_GEMV_ROWS_PER_BLOCK, TILE_GEMV_TN_BF16,
    TILE_GEMV_TN_F16,
};
pub use tile_m8::{
    tile256_lt_kernel_name, tile_fp8_mfma_supported, tile_fp8_native_supported,
    tile_fp8_wmma_supported, tile_persist_sk_128x64_lt_kernel_name, tile_pingpong_supported,
    tile_q4_0_mfma_kernel_args, tile_skinny_128x64_lt_kernel_name,
    tile_skinny_64x64_lt_kernel_name, tile_splitk_reduce_flat_kernel_args,
    tile_splitk_reduce_kernel_args, tile_splitk_reduce_lt_kernel_args,
    tile_streamk_gemm_kernel_args, tile_streamk_lt_gemm_kernel_args, tile_streamk_lt_kernel_name,
    TILE256_GEMM_BF16, TILE256_GEMM_F16, TILE256_GEMM_LDS_BYTES, TILE_PERSIST_SK_128X64_BF16,
    TILE_PERSIST_SK_128X64_F16, TILE_Q4_0_128_MFMA_GEMM, TILE_Q4_0_128_MFMA_LDS_BYTES,
    TILE_Q4_0_256_MFMA_GEMM, TILE_Q4_0_256_MFMA_LDS_BYTES, TILE_Q4_0_F32_MFMA_GEMM,
    TILE_Q4_0_MFMA_KERNARG_BYTES, TILE_Q4_0_MFMA_LDS_BYTES, TILE_Q4_0_SPLITK_REDUCE,
    TILE_SKINNY_128X64_BF16, TILE_SKINNY_128X64_F16, TILE_SKINNY_128X64_LDS_BYTES,
    TILE_SKINNY_64X64_BF16, TILE_SKINNY_64X64_F16, TILE_SKINNY_64X64_LDS_BYTES, TILE_SPLITK_REDUCE,
    TILE_SPLITK_REDUCE_FLAT, TILE_SPLITK_REDUCE_FLAT_KERNARG_BYTES, TILE_SPLITK_REDUCE_KERNARG_BYTES,
    TILE_SPLITK_REDUCE_LT, TILE_SPLITK_REDUCE_LT_KERNARG_BYTES, TILE_STREAMK_GEMM_BF16,
    TILE_STREAMK_GEMM_F16, TILE_STREAMK_GEMM_LDS_BYTES, TILE_STREAMK_KERNARG_BYTES,
    TILE_STREAMK_LT_KERNARG_BYTES, TILE_STREAMK_PARTIAL_ELEMS,
};

use amda_elf::{
    build_hsaco_with_rodata, parse_hsaco, AmdhsaKernelDescriptor, HsacoImage, IsaTarget,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;

/// Complete compilation output produced by [`Compiler`].
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    /// Selected compilation tier (`Tier0Fast` or `Tier1Optimizing`).
    pub tier: CompileTier,
    /// Packaged AMDGPU HSACO ELF64 binary (with `PT_NOTE`, `.rodata` descriptors, `.text`, and `.amda.ir`).
    pub hsaco: Vec<u8>,
    /// Emitted LLVM IR targeting `amdgcn-amd-amdhsa` (populated on Tier 1).
    pub llvm_ir: Option<String>,
    /// Native AMDGPU disassembly + hex listing from Tier 0 codegen.
    pub native_asm: Option<String>,
    /// Per-kernel divergence-aware SGPR/VGPR allocation summary.
    pub regalloc: Vec<RegAllocSummary>,
    /// Lowered AMDA IR module.
    pub ir: IrModule,
    /// Whether the HSACO binary was served from cache.
    pub cache_hit: bool,
}

/// Top-level compiler driver coordinating parsing, IR lowering, tiered codegen, and caching.
pub struct Compiler {
    cache: ArtifactCache,
    auto_tiers: RwLock<HashMap<[u8; 32], CompileTier>>,
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Compiler {
    /// Creates a compiler backed by the environment-configured artifact cache.
    pub fn new() -> Self {
        Self {
            cache: ArtifactCache::from_env(),
            auto_tiers: RwLock::new(HashMap::new()),
        }
    }

    /// Creates a compiler with an explicit disk cache directory.
    pub fn with_cache_dir(cache_dir: Option<PathBuf>) -> Self {
        Self {
            cache: ArtifactCache::new(cache_dir),
            auto_tiers: RwLock::new(HashMap::new()),
        }
    }

    /// Returns artifact cache hit/miss counters.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Returns `true` when a Tier 1 HSACO for `(target, source)` already exists in AOT or cache.
    pub fn has_tier1_aot_or_cached(&self, target: IsaTarget, source: &[u8]) -> bool {
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, source);
        if probe_aot_exists(&aot_key) {
            return true;
        }
        let cache_key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, source);
        self.cache.probe_cached(&cache_key).is_some()
    }

    /// Compiles UTF-8 PTX assembly using [`TierPolicy::from_env`].
    pub fn compile_ptx(
        &self,
        ptx_src: &str,
        target: IsaTarget,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_ptx_with_policy(ptx_src, target, TierPolicy::from_env())
    }

    /// Compiles UTF-8 PTX assembly under an explicit [`TierPolicy`].
    pub fn compile_ptx_with_policy(
        &self,
        ptx_src: &str,
        target: IsaTarget,
        policy: TierPolicy,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_ptx_for_mode(ptx_src, target, policy, true)
    }

    fn compile_ptx_for_mode(
        &self,
        ptx_src: &str,
        target: IsaTarget,
        policy: TierPolicy,
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        let known_tier = match policy {
            TierPolicy::ForceTier0 => Some(CompileTier::Tier0Fast),
            TierPolicy::ForceTier1 => Some(CompileTier::Tier1Optimizing),
            TierPolicy::Auto => self
                .auto_tiers
                .read()
                .ok()
                .and_then(|g| g.get(&compute_auto_key(target, ptx_src.as_bytes())).copied()),
        };

        if let Some(tier) = known_tier {
            let aot_key = ArtifactCache::compute_aot_key(target, tier, ptx_src.as_bytes());
            if let Some(aot_hsaco) = lookup_aot_hsaco(&aot_key) {
                if let Ok(art) =
                    self.hydrate_cached_artifact(aot_hsaco, Some(ptx_src), None, target, tier)
                {
                    self.cache.record_hit();
                    return Ok(art);
                }
            }
            let key = ArtifactCache::compute_key(target, tier, ptx_src.as_bytes());
            if let Some(cached_hsaco) = self.cache.get(&key) {
                if let Ok(art) =
                    self.hydrate_cached_artifact(cached_hsaco, Some(ptx_src), None, target, tier)
                {
                    return Ok(art);
                }
            }
            let ptx_mod = parse_ptx(ptx_src)?;
            let ir = lower_ptx_to_ir(&ptx_mod, target)?;
            return self.emit_and_cache(ir, target, tier, key, prefer_native_hsaco);
        }

        let auto_key = compute_auto_key(target, ptx_src.as_bytes());
        for &aot_tier in &[CompileTier::Tier1Optimizing, CompileTier::Tier0Fast] {
            let aot_key = ArtifactCache::compute_aot_key(target, aot_tier, ptx_src.as_bytes());
            if let Some(aot_hsaco) = lookup_aot_hsaco(&aot_key) {
                if let Ok(art) = self.hydrate_cached_artifact(
                    aot_hsaco,
                    Some(ptx_src),
                    None,
                    target,
                    aot_tier,
                ) {
                    if let Ok(mut g) = self.auto_tiers.write() {
                        g.insert(auto_key, aot_tier);
                    }
                    self.cache.record_hit();
                    return Ok(art);
                }
            }
        }

        // `TierPolicy::Auto` with cold `auto_tiers`: probe cache (`Tier0Fast` then `Tier1Optimizing`,
        // or `Tier1Optimizing` only when `promote_threshold == 0` or target requires Tier 1) before parsing PTX!
        let threshold = promote_threshold_from_env();
        let probe_order: &[CompileTier] = if threshold == 0
            || matches!(
                target,
                IsaTarget::Gfx1030 | IsaTarget::Gfx1200 | IsaTarget::Gfx1201
            ) {
            &[CompileTier::Tier1Optimizing]
        } else {
            &[CompileTier::Tier0Fast, CompileTier::Tier1Optimizing]
        };
        for &cand_tier in probe_order {
            let cand_key = ArtifactCache::compute_key(target, cand_tier, ptx_src.as_bytes());
            if let Some(cached_hsaco) = self.cache.probe_cached(&cand_key) {
                if let Ok(art) = self.hydrate_cached_artifact(
                    cached_hsaco,
                    Some(ptx_src),
                    None,
                    target,
                    cand_tier,
                ) {
                    if let Ok(mut g) = self.auto_tiers.write() {
                        g.insert(auto_key, cand_tier);
                    }
                    return Ok(art);
                }
            }
        }

        let ptx_mod = parse_ptx(ptx_src)?;
        let ir = lower_ptx_to_ir(&ptx_mod, target)?;
        let tier = select_tier(&ir, policy, 0, false, threshold);
        if let Ok(mut g) = self.auto_tiers.write() {
            g.insert(auto_key, tier);
        }

        let key = ArtifactCache::compute_key(target, tier, ptx_src.as_bytes());
        if let Some(cached_hsaco) = self.cache.probe_cached(&key) {
            if let Ok(art) =
                self.hydrate_cached_artifact(cached_hsaco, Some(ptx_src), Some(&ir), target, tier)
            {
                return Ok(art);
            }
        }
        self.cache.record_miss();

        self.emit_and_cache(ir, target, tier, key, prefer_native_hsaco)
    }

    /// Compiles an already-lowered [`IrModule`] directly at `tier` (used for hot promotion).
    pub fn compile_ir_at_tier(
        &self,
        ir: &IrModule,
        target: IsaTarget,
        tier: CompileTier,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_ir_at_tier_with_mode(ir, target, tier, true)
    }

    /// Like [`Self::compile_ir_at_tier`], allowing the virtual backend to run a fused
    /// kernel from its IR if register pressure prevents native code generation.
    pub fn compile_ir_at_tier_with_mode(
        &self,
        ir: &IrModule,
        target: IsaTarget,
        tier: CompileTier,
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        let ir_bytes = ir.to_bytes();
        let aot_key = ArtifactCache::compute_aot_key(target, tier, &ir_bytes);
        if let Some(aot_hsaco) = lookup_aot_hsaco(&aot_key) {
            if let Ok(art) = self.hydrate_cached_artifact(aot_hsaco, None, Some(ir), target, tier) {
                self.cache.record_hit();
                return Ok(art);
            }
        }
        let key = ArtifactCache::compute_key(target, tier, &ir_bytes);
        if let Some(cached_hsaco) = self.cache.get(&key) {
            if let Ok(art) =
                self.hydrate_cached_artifact(cached_hsaco, None, Some(ir), target, tier)
            {
                return Ok(art);
            }
        }

        self.emit_and_cache(ir.clone(), target, tier, key, prefer_native_hsaco)
    }

    /// Compiles and caches a single named `.entry` kernel from an already-parsed [`PtxModule`].
    ///
    /// Used for on-demand per-kernel JIT compilation on large multi-template PTX fatbins (such as
    /// `ggml-cuda`), avoiding up-front codegen for hundreds of unreferenced template instantiations.
    pub fn compile_ptx_single_kernel(
        &self,
        ptx_mod: &PtxModule,
        module_digest: &[u8; 32],
        kernel_name: &str,
        target: IsaTarget,
        policy: TierPolicy,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_single_for_mode(ptx_mod, module_digest, kernel_name, target, policy, true)
    }

    fn compile_single_for_mode(
        &self,
        ptx_mod: &PtxModule,
        module_digest: &[u8; 32],
        kernel_name: &str,
        target: IsaTarget,
        policy: TierPolicy,
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        let ptx_kernel = ptx_mod
            .kernels
            .iter()
            .find(|k| k.name == kernel_name)
            .ok_or_else(|| {
                CompileError::LoweringError(format!(
                    "kernel '{kernel_name}' not found in PTX module"
                ))
            })?;

        let single_ptx = PtxModule {
            version: ptx_mod.version.clone(),
            target: ptx_mod.target.clone(),
            address_size: ptx_mod.address_size,
            shared_decls: ptx_mod.shared_decls.clone(),
            const_decls: ptx_mod.const_decls.clone(),
            funcs: ptx_mod.funcs.clone(),
            kernels: vec![ptx_kernel.clone()],
        };

        let mut key_payload = Vec::with_capacity(48 + kernel_name.len());
        key_payload.extend_from_slice(b"single-kernel\0");
        key_payload.extend_from_slice(module_digest);
        key_payload.push(0);
        key_payload.extend_from_slice(kernel_name.as_bytes());

        let ir = lower_ptx_to_ir(&single_ptx, target)?;
        let aot_candidates: &[CompileTier] = match policy {
            TierPolicy::ForceTier0 => &[CompileTier::Tier0Fast],
            TierPolicy::ForceTier1 => &[CompileTier::Tier1Optimizing],
            TierPolicy::Auto => &[CompileTier::Tier1Optimizing, CompileTier::Tier0Fast],
        };
        for &aot_tier in aot_candidates {
            let aot_key = ArtifactCache::compute_aot_key(target, aot_tier, &key_payload);
            if let Some(aot_hsaco) = lookup_aot_hsaco(&aot_key) {
                if let Ok(art) =
                    self.hydrate_cached_artifact(aot_hsaco, None, Some(&ir), target, aot_tier)
                {
                    self.cache.record_hit();
                    return Ok(art);
                }
            }
        }
        let threshold = promote_threshold_from_env();
        let tier = select_tier(&ir, policy, 0, false, threshold);
        let key = ArtifactCache::compute_key(target, tier, &key_payload);
        if let Some(cached_hsaco) = self.cache.get(&key) {
            if let Ok(art) =
                self.hydrate_cached_artifact(cached_hsaco, None, Some(&ir), target, tier)
            {
                return Ok(art);
            }
        }

        self.emit_and_cache(ir, target, tier, key, prefer_native_hsaco)
    }

    /// Compiles or loads from AOT/disk cache a single `.entry` kernel from raw `ptx_src` without
    /// eagerly parsing all sibling template instantiations in the PTX module.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_ptx_single_kernel_lazy(
        &self,
        ptx_src: &str,
        entries: &[(String, usize, usize)],
        fallback_mod: &std::sync::OnceLock<PtxModule>,
        module_digest: &[u8; 32],
        kernel_name: &str,
        target: IsaTarget,
        policy: TierPolicy,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_ptx_single_kernel_lazy_with_mode(
            ptx_src, entries, fallback_mod, module_digest, kernel_name, target, policy, true,
        )
    }

    /// Like [`Self::compile_ptx_single_kernel_lazy`], allowing uncached IR-only output
    /// on register exhaustion for the virtual backend when `prefer_native_hsaco` is false.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_ptx_single_kernel_lazy_with_mode(
        &self,
        ptx_src: &str,
        entries: &[(String, usize, usize)],
        fallback_mod: &std::sync::OnceLock<PtxModule>,
        module_digest: &[u8; 32],
        kernel_name: &str,
        target: IsaTarget,
        policy: TierPolicy,
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        let mut key_payload = Vec::with_capacity(48 + kernel_name.len());
        key_payload.extend_from_slice(b"single-kernel\0");
        key_payload.extend_from_slice(module_digest);
        key_payload.push(0);
        key_payload.extend_from_slice(kernel_name.as_bytes());

        let tier_candidates: &[CompileTier] = match policy {
            TierPolicy::ForceTier0 => &[CompileTier::Tier0Fast],
            TierPolicy::ForceTier1 => &[CompileTier::Tier1Optimizing],
            TierPolicy::Auto => &[CompileTier::Tier1Optimizing, CompileTier::Tier0Fast],
        };
        for &cand_tier in tier_candidates {
            let aot_key = ArtifactCache::compute_aot_key(target, cand_tier, &key_payload);
            if let Some(aot_hsaco) = lookup_aot_hsaco(&aot_key) {
                if let Ok(art) =
                    self.hydrate_cached_artifact(aot_hsaco, None, None, target, cand_tier)
                {
                    self.cache.record_hit();
                    return Ok(art);
                }
            }
        }
        // Probe memory & disk cache before lexing/parsing a single byte of PTX.
        for &cand_tier in tier_candidates {
            let key = ArtifactCache::compute_key(target, cand_tier, &key_payload);
            if let Some(cached_hsaco) = self.cache.probe_cached(&key) {
                if let Ok(art) =
                    self.hydrate_cached_artifact(cached_hsaco, None, None, target, cand_tier)
                {
                    return Ok(art);
                }
            }
        }

        if let Some(sliced) = slice_ptx_for_single_entry(ptx_src, entries, kernel_name) {
            if let Ok(parsed_slice) = parse_ptx(&sliced) {
                if parsed_slice.kernels.iter().any(|k| k.name == kernel_name) {
                    return self.compile_single_for_mode(
                        &parsed_slice,
                        module_digest,
                        kernel_name,
                        target,
                        policy,
                        prefer_native_hsaco,
                    );
                }
            }
        }

        let full_mod = match fallback_mod.get() {
            Some(m) => m,
            None => {
                let parsed = parse_ptx(ptx_src)?;
                let _ = fallback_mod.set(parsed);
                fallback_mod.get().expect("fallback PtxModule initialized")
            }
        };
        self.compile_single_for_mode(
            full_mod, module_digest, kernel_name, target, policy, prefer_native_hsaco,
        )
    }

    fn hydrate_cached_artifact(
        &self,
        hsaco: Vec<u8>,
        fallback_ptx_src: Option<&str>,
        fallback_ir: Option<&IrModule>,
        target: IsaTarget,
        tier: CompileTier,
    ) -> Result<CompiledArtifact, CompileError> {
        let parsed = parse_hsaco(&hsaco)
            .map_err(|e| CompileError::InvalidFatbin(format!("invalid cached HSACO: {e}")))?;
        if parsed.isa != target {
            return Err(CompileError::InvalidFatbin(format!(
                "cached HSACO ISA mismatch: got {}, expected {target}",
                parsed.isa
            )));
        }
        validate_native_hsaco(&parsed)?;
        let ir = if let Some(payload) = &parsed.amda_ir_payload {
            IrModule::from_bytes(payload)?
        } else if let Some(ir) = fallback_ir {
            ir.clone()
        } else if let Some(ptx_src) = fallback_ptx_src {
            let ptx_mod = parse_ptx(ptx_src)?;
            lower_ptx_to_ir(&ptx_mod, target)?
        } else {
            return Err(CompileError::InvalidIrPayload(
                "cached HSACO lacked .amda.ir section and no fallback PTX/IR was supplied"
                    .to_owned(),
            ));
        };
        let regalloc = synthesize_regalloc_from_hsaco(target, &parsed, &ir);
        Ok(CompiledArtifact {
            tier,
            hsaco,
            llvm_ir: None,
            native_asm: None,
            regalloc,
            ir,
            cache_hit: true,
        })
    }

    fn emit_and_cache(
        &self,
        mut ir: IrModule,
        target: IsaTarget,
        tier: CompileTier,
        key: [u8; 32],
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        let cache_native = |artifact: CompiledArtifact| {
            self.cache.put(key, &artifact.hsaco)?;
            Ok(artifact)
        };
        let mut metas: Vec<_> = ir.kernels.iter().map(|k| k.metadata.clone()).collect();

        if tier == CompileTier::Tier0Fast {
            let native = compile_tier0_native(&ir, target)?;
            let regalloc = native.kernels.iter().map(|k| k.summary.clone()).collect();
            let ir_bytes = ir.to_bytes();
            let hsaco = build_hsaco_with_rodata(
                target,
                &metas,
                Some(&native.combined_rodata),
                &native.combined_text,
                Some(&ir_bytes),
            );
            return cache_native(CompiledArtifact {
                tier,
                hsaco,
                llvm_ir: None,
                native_asm: Some(native.full_disasm),
                regalloc,
                ir,
                cache_hit: false,
            });
        }

        let base_metas = metas.clone();
        // Tier 1 Optimizing: emit LLVM IR first without running Tier 0 unconditionally up front.
        for k in &ir.kernels {
            if is_wave64_warp_pack_eligible(k, target) {
                let mut wp_meta = k.metadata.clone();
                wp_meta.name = format!("{}{WARP_PACK64_SUFFIX}", k.name);
                wp_meta.symbol = format!("{}.kd", wp_meta.name);
                wp_meta.max_flat_workgroup_size = 64;
                metas.push(wp_meta);
            }
        }
        let mut llvm = emit_llvm_ir(&ir, target);

        if crate::cache::tier1_has_external_llvm() {
            let compiled_hsaco = match compile_llvm_ir_to_hsaco(&llvm, target) {
                Ok(h) => Ok(h),
                Err(e) => {
                    let uses_bf16_mma = ir.kernels.iter().any(|k| {
                        k.insts.iter().any(|i| {
                            matches!(
                                i.op,
                                IrOp::MmaSync {
                                    kind: MmaSyncKind::F32Bf16M16N8K16,
                                    ..
                                }
                            )
                        })
                    });
                    if uses_bf16_mma {
                        let alt =
                            crate::ir::emit_llvm_ir_with_bf16(&ir, target, Bf16OperandAbi::Bfloat);
                        match compile_llvm_ir_to_hsaco(&alt, target) {
                            Ok(h) => {
                                llvm = alt;
                                Ok(h)
                            }
                            Err(e2) => Err(e2),
                        }
                    } else {
                        Err(e)
                    }
                }
            };
            if let Ok(llvm_hsaco) = compiled_hsaco {
                if let Ok(parsed) = parse_hsaco(&llvm_hsaco) {
                    if let Some(tsec) = parsed.sections.iter().find(|s| s.name == ".text") {
                        if !tsec.data.is_empty() {
                            let sym_addrs = parse_elf64_symbol_vaddrs(&llvm_hsaco);
                            let mut descriptors = Vec::with_capacity(metas.len());
                            let custom_rodata = parsed
                                .sections
                                .iter()
                                .find(|s| s.name == ".rodata")
                                .map(|rsec| {
                                    let rodata = &rsec.data;
                                    let mut packed_rodata = Vec::with_capacity(metas.len() * 64);
                                    let t_start = i128::from(tsec.addr);
                                    let t_end = t_start + i128::from(tsec.data.len() as u64);
                                    for (idx, meta) in metas.iter_mut().enumerate() {
                                        let fallback_sym = format!("{}.kd", meta.name);
                                        let sym_off = sym_addrs
                                            .get(&meta.symbol)
                                            .or_else(|| sym_addrs.get(&fallback_sym))
                                            .and_then(|&vaddr| vaddr.checked_sub(rsec.addr))
                                            .and_then(|off| usize::try_from(off).ok())
                                            .filter(|&off| off + 64 <= rodata.len());
                                        let kd_off = sym_off.unwrap_or(idx * 64);
                                        let Some(slice) = rodata.get(kd_off..kd_off + 64) else {
                                            break;
                                        };
                                        let Ok(raw): Result<[u8; 64], _> = slice.try_into() else {
                                            break;
                                        };
                                        let mut kd = AmdhsaKernelDescriptor::from_bytes(&raw);
                                        if rsec.addr > 0 && tsec.addr > 0 {
                                            let cand = i128::from(rsec.addr)
                                                + i128::from(kd_off as u64)
                                                + i128::from(kd.kernel_code_entry_byte_offset);
                                            if cand >= t_start && cand < t_end {
                                                kd.kernel_code_entry_byte_offset =
                                                    (cand - t_start) as i64;
                                            }
                                        }
                                        meta.group_segment_fixed_size =
                                            kd.group_segment_fixed_size;
                                        meta.private_segment_fixed_size =
                                            kd.private_segment_fixed_size;
                                        meta.kernarg_segment_size = kd.kernarg_size;
                                        if let Some(ir_k) = ir.kernels.get_mut(idx) {
                                            // `opt -O3` can SROA `.local` arrays into VGPRs so `kd`
                                            // reports `private_segment_fixed_size = 0`, whereas the
                                            // pre-LLVM AMDA IR still executes `.local` loads/stores.
                                            ir_k.shared_bytes =
                                                ir_k.shared_bytes.max(kd.group_segment_fixed_size);
                                            ir_k.private_bytes = ir_k
                                                .private_bytes
                                                .max(kd.private_segment_fixed_size);
                                            let mut ir_meta = meta.clone();
                                            ir_meta.group_segment_fixed_size = ir_k.shared_bytes;
                                            ir_meta.private_segment_fixed_size = ir_k.private_bytes;
                                            ir_k.metadata = ir_meta;
                                        }
                                        packed_rodata.extend_from_slice(&kd.to_bytes());
                                        descriptors.push(kd);
                                    }
                                    if packed_rodata.is_empty() {
                                        rsec.data.clone()
                                    } else {
                                        packed_rodata
                                    }
                                });
                            let ir_bytes = ir.to_bytes();
                            let hsaco = amda_elf::append_amda_sections_to_hsaco(
                                &llvm_hsaco,
                                &metas,
                                Some(&ir_bytes),
                            )
                            .unwrap_or_else(|| {
                                build_hsaco_with_rodata(
                                    target,
                                    &metas,
                                    custom_rodata.as_deref(),
                                    &tsec.data,
                                    Some(&ir_bytes),
                                )
                            });
                            let regalloc = synthesize_regalloc_from_descriptors(
                                target,
                                &descriptors,
                                tsec.data.len(),
                                &ir,
                                None,
                            );
                            return cache_native(CompiledArtifact {
                                tier,
                                hsaco,
                                llvm_ir: Some(llvm),
                                native_asm: None,
                                regalloc,
                                ir,
                                cache_hit: false,
                            });
                        }
                    }
                }
            }
        }

        // Only real code may enter the shared cache. On a virtual device the
        // interpreter can still execute the IR if the fallback allocator runs out.
        let native = match compile_tier0_native(&ir, target) {
            Ok(native) => native,
            Err(e) if !prefer_native_hsaco && backend::regalloc::is_regalloc_exhausted(&e) => {
                let hsaco = amda_elf::elf64::build_virtual_hsaco(target, &base_metas, &ir.to_bytes());
                return Ok(CompiledArtifact {
                    tier,
                    hsaco,
                    llvm_ir: Some(llvm),
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir,
                    cache_hit: false,
                });
            }
            Err(e) => return Err(e),
        };
        let regalloc = native.kernels.iter().map(|k| k.summary.clone()).collect();
        let hsaco = build_hsaco_with_rodata(
            target,
            &base_metas,
            Some(&native.combined_rodata),
            &native.combined_text,
            Some(&ir.to_bytes()),
        );
        cache_native(CompiledArtifact {
            tier,
            hsaco,
            llvm_ir: Some(llvm),
            native_asm: Some(native.full_disasm),
            regalloc,
            ir,
            cache_hit: false,
        })
    }

    /// Compiles arbitrary module bytes passed to `cuModuleLoadData` (PTX, fatbin, or native HSACO).
    pub fn compile_module_bytes(
        &self,
        data: &[u8],
        target: IsaTarget,
    ) -> Result<Vec<u8>, CompileError> {
        Ok(self.compile_module_artifact(data, target)?.hsaco)
    }

    /// Compiles arbitrary module bytes and returns the full [`CompiledArtifact`] when compiled from PTX/fatbin.
    pub fn compile_module_artifact(
        &self,
        data: &[u8],
        target: IsaTarget,
    ) -> Result<CompiledArtifact, CompileError> {
        self.compile_module_artifact_with_mode(data, target, true)
    }

    /// Compiles module bytes (`HSACO`, hybrid/PTX fatbin, or raw PTX) for `target`.
    ///
    /// When `prefer_native_hsaco` is `true` (hardware `KfdBackend`), matching `FATBIN_KIND_AMDGPU_ELF`
    /// entries inside hybrid fatbins are loaded directly with zero runtime PTX JIT. When `false`
    /// (`MockBackend`), prefer embedded PTX and allow uncached IR-only images with empty
    /// `.text` if Tier 1 cannot produce machine code because of register pressure.
    pub fn compile_module_artifact_with_mode(
        &self,
        data: &[u8],
        target: IsaTarget,
        prefer_native_hsaco: bool,
    ) -> Result<CompiledArtifact, CompileError> {
        if is_tile_gemm_module_request(data) {
            return self.compile_tile_gemm_module(target);
        }
        if is_flash_attn_module_request(data) {
            return self.compile_flash_attn_module(target);
        }
        if is_q4_gemv_module_request(data) {
            return self.compile_q4_gemv_module(target);
        }
        if is_mmq_module_request(data) {
            return self.compile_mmq_module(target);
        }
        if is_nccl_xgmi_module_request(data) {
            return self.compile_nccl_xgmi_module(target);
        }
        let wrap_hsaco = |bytes: Vec<u8>| -> Result<CompiledArtifact, CompileError> {
            let parsed = parse_hsaco(&bytes)
                .map_err(|e| CompileError::InvalidFatbin(format!("invalid HSACO: {e}")))?;
            if parsed.isa != target {
                return Err(CompileError::InvalidFatbin(format!(
                    "HSACO target ISA mismatch: image is {}, expected {target}",
                    parsed.isa
                )));
            }
            if prefer_native_hsaco {
                validate_native_hsaco(&parsed)?;
            }
            let ir = if let Some(payload) = &parsed.amda_ir_payload {
                IrModule::from_bytes(payload)?
            } else {
                IrModule {
                    target: parsed.isa,
                    kernels: Vec::new(),
                }
            };
            let regalloc = synthesize_regalloc_from_hsaco(target, &parsed, &ir);
            Ok(CompiledArtifact {
                tier: CompileTier::Tier1Optimizing,
                hsaco: bytes,
                llvm_ir: None,
                native_asm: None,
                regalloc,
                ir,
                cache_hit: false,
            })
        };
        let compile = |ptx: &str| {
            self.compile_ptx_for_mode(ptx, target, TierPolicy::from_env(), prefer_native_hsaco)
        };
        match inspect_module_bytes_for_target(data, Some(target), prefer_native_hsaco)? {
            ExtractedInput::Hsaco(bytes) => wrap_hsaco(bytes.to_vec()),
            ExtractedInput::FatbinHsaco(bytes) => wrap_hsaco(bytes),
            ExtractedInput::RawPtx(src) => compile(src),
            ExtractedInput::FatbinPtx(src) => compile(&src),
        }
    }

    /// Compiles a declarative [`TileSpec`] directly into a native AMDGPU Matrix-Core HSACO
    /// (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4) with zero PTX intermediate round-tripping.
    pub fn compile_tile_spec(
        &self,
        spec: &TileSpec,
        target: IsaTarget,
    ) -> Result<CompiledArtifact, CompileError> {
        if !tile_matrix_core_supported(target) {
            return Err(CompileError::LoweringError(format!(
                "TileSpec requires CDNA MFMA or RDNA3/4 WMMA matrix cores (target {target})"
            )));
        }
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let key_tag = format!(
            "AMDA_TILE_SPEC_v1:{}:{:?}:{:?}:{:?}:{}",
            spec.name, spec.shape, spec.a_elem, spec.b_elem, spec.with_epilogue
        );
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, key_tag.as_bytes());
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && !img.kernels.is_empty()) {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "compile_tile_spec requires external LLVM (llc + ld.lld)".to_owned(),
            ));
        }
        let variants: &[Option<Bf16OperandAbi>] = if tile_bf16_supported(target) {
            &[Some(Bf16OperandAbi::I16), Some(Bf16OperandAbi::Bfloat), None]
        } else {
            &[None]
        };
        let mut last_err = None;
        for &bf16 in variants {
            let Some(llvm) = emit_tile_spec_llvm_ir(spec, target, bf16) else {
                continue;
            };
            let llvm_hsaco = match compile_llvm_ir_to_hsaco(&llvm, target) {
                Ok(h) => h,
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };
            let mut metas = vec![tile_spec_kernel_metadata(spec, target)];
            let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
            let hsaco = amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None)
                .unwrap_or(llvm_hsaco);
            let text_len = parse_hsaco(&hsaco)
                .ok()
                .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
                .unwrap_or(0);
            let regalloc = synthesize_regalloc_from_descriptors(
                target,
                &descriptors,
                text_len,
                &empty_ir(),
                Some(&metas),
            );
            self.cache.put(key, &hsaco)?;
            return Ok(CompiledArtifact {
                tier: CompileTier::Tier1Optimizing,
                hsaco,
                llvm_ir: Some(llvm),
                native_asm: None,
                regalloc,
                ir: empty_ir(),
                cache_hit: false,
            });
        }
        Err(last_err.unwrap_or_else(|| {
            CompileError::LoweringError(format!("TileSpec '{}' emission failed", spec.name))
        }))
    }

    /// Compiles the native AMDGPU Wave64/Wave32 Quantized GEMV & `ggml` `mmvq` module
    /// (`amda_q4_gemv_f32` + `amda_ggml_mmvq_*` + `amda_ggml_mmvq_qkv3_*`).
    pub fn compile_q4_gemv_module(&self, target: IsaTarget) -> Result<CompiledArtifact, CompileError> {
        let src_tag = Q4_GEMV_AOT_TAG;
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = lookup_aot_hsaco(&aot_key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && img.kernels.len() >= 17) {
                self.cache.record_hit();
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && img.kernels.len() >= 17) {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "Q4_0 GEMV native module requires external LLVM (llc + ld.lld) or AOT bundle"
                    .to_owned(),
            ));
        }
        let llvm = emit_q4_gemv_module_llvm_ir(target);
        let llvm_hsaco = compile_llvm_ir_to_hsaco(&llvm, target)?;
        let mut metas = q4_gemv_module_kernel_metadata_list(target);
        let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
        let hsaco =
            amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None).unwrap_or(llvm_hsaco);
        let text_len = parse_hsaco(&hsaco)
            .ok()
            .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
            .unwrap_or(0);
        let regalloc = synthesize_regalloc_from_descriptors(
            target,
            &descriptors,
            text_len,
            &empty_ir(),
            Some(&metas),
        );
        self.cache.put(key, &hsaco)?;
        Ok(CompiledArtifact {
            tier: CompileTier::Tier1Optimizing,
            hsaco,
            llvm_ir: Some(llvm),
            native_asm: None,
            regalloc,
            ir: empty_ir(),
            cache_hit: false,
        })
    }

    /// Compiles the native Matrix-Core (`v_mfma_i32_16x16x32_i8` / `v_wmma_i32_16x16x16_iu8`) MMQ
    /// (`mul_mat_q`) module containing `amda_ggml_mmq_*` across `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K`.
    pub fn compile_mmq_module(&self, target: IsaTarget) -> Result<CompiledArtifact, CompileError> {
        if !mmq_matrix_supported(target) {
            return Err(CompileError::LoweringError(format!(
                "MMQ matrix-core module requires CDNA3/4 or RDNA3/4 matrix cores (target {target})"
            )));
        }
        let src_tag = MMQ_AOT_TAG;
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = lookup_aot_hsaco(&aot_key) {
            if parse_hsaco(&hsaco)
                .is_ok_and(|img| img.isa == target && img.kernels.len() == MMQ_KERNEL_COUNT)
            {
                self.cache.record_hit();
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco)
                .is_ok_and(|img| img.isa == target && img.kernels.len() == MMQ_KERNEL_COUNT)
            {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "MMQ native module requires external LLVM (llc + ld.lld) or AOT bundle".to_owned(),
            ));
        }
        let llvm = emit_mmq_module_llvm_ir(target)?;
        let llvm_hsaco = compile_llvm_ir_to_hsaco(&llvm, target)?;
        let mut metas = mmq_module_kernel_metadata_list(target);
        let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
        let hsaco =
            amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None).unwrap_or(llvm_hsaco);
        let text_len = parse_hsaco(&hsaco)
            .ok()
            .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
            .unwrap_or(0);
        let regalloc = synthesize_regalloc_from_descriptors(
            target,
            &descriptors,
            text_len,
            &empty_ir(),
            Some(&metas),
        );
        self.cache.put(key, &hsaco)?;
        Ok(CompiledArtifact {
            tier: CompileTier::Tier1Optimizing,
            hsaco,
            llvm_ir: Some(llvm),
            native_asm: None,
            regalloc,
            ir: empty_ir(),
            cache_hit: false,
        })
    }

    /// Compiles the native xGMI4 multi-GPU collective & fused TP module (`; AMDA_NCCL_XGMI_MODULE v1`).
    pub fn compile_nccl_xgmi_module(
        &self,
        target: IsaTarget,
    ) -> Result<CompiledArtifact, CompileError> {
        let src_tag = NCCL_XGMI_AOT_TAG;
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = lookup_aot_hsaco(&aot_key) {
            if parse_hsaco(&hsaco)
                .is_ok_and(|img| img.isa == target && img.kernels.len() == NCCL_XGMI_KERNEL_COUNT)
            {
                self.cache.record_hit();
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco)
                .is_ok_and(|img| img.isa == target && img.kernels.len() == NCCL_XGMI_KERNEL_COUNT)
            {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "NCCL xGMI4 module requires external LLVM (llc + ld.lld) or AOT bundle".to_owned(),
            ));
        }
        let llvm = emit_nccl_xgmi_llvm_ir(target);
        let llvm_hsaco = compile_llvm_ir_to_hsaco(&llvm, target)?;
        let parsed = parse_hsaco(&llvm_hsaco)
            .map_err(|e| CompileError::InvalidFatbin(format!("invalid nccl_xgmi HSACO: {e}")))?;
        let mut metas = Vec::with_capacity(parsed.kernels.len());
        for k in &parsed.kernels {
            if let Some(m) = nccl_xgmi_kernel_metadata(target, &k.name) {
                metas.push(m);
            }
        }
        let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
        let hsaco =
            amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None).unwrap_or(llvm_hsaco);
        let text_len = parse_hsaco(&hsaco)
            .ok()
            .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
            .unwrap_or(0);
        let regalloc = synthesize_regalloc_from_descriptors(
            target,
            &descriptors,
            text_len,
            &empty_ir(),
            Some(&metas),
        );
        self.cache.put(key, &hsaco)?;
        Ok(CompiledArtifact {
            tier: CompileTier::Tier1Optimizing,
            hsaco,
            llvm_ir: Some(llvm),
            native_asm: None,
            regalloc,
            ir: empty_ir(),
            cache_hit: false,
        })
    }
}

/// Returns `true` when `data` begins with [`MMQ_MODULE_SENTINEL`].
pub fn is_mmq_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .strip_suffix(&[0])
        .unwrap_or(data)
        .trim_ascii_start();
    trimmed.starts_with(MMQ_MODULE_SENTINEL.as_bytes())
}

impl Compiler {
    /// Compiles the Matrix-Core Tile GEMM module (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4)
    /// through the external LLVM toolchain.
    ///
    /// Returns an error on targets without matrix cores (`gfx1030`) or when external LLVM is
    /// unavailable (unless pre-populated in cache/AOT), so callers cleanly fall back to portable PTX.
    pub fn compile_tile_gemm_module(&self, target: IsaTarget) -> Result<CompiledArtifact, CompileError> {
        if !tile_matrix_core_supported(target) {
            return Err(CompileError::LoweringError(format!(
                "tile GEMM module requires CDNA MFMA or RDNA3/4 WMMA matrix cores (target {target})"
            )));
        }
        let src_tag = TILE_GEMM_AOT_TAG;
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = lookup_aot_hsaco(&aot_key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && !img.kernels.is_empty()) {
                self.cache.record_hit();
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && !img.kernels.is_empty()) {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "tile GEMM module requires external LLVM (llc + ld.lld) or AOT bundle".to_owned(),
            ));
        }

        let variants: &[Option<Bf16OperandAbi>] = if tile_bf16_supported(target) {
            &[Some(Bf16OperandAbi::I16), Some(Bf16OperandAbi::Bfloat), None]
        } else {
            &[None]
        };
        let mut last_err = None;
        let use_cdna3_asm = target == IsaTarget::Gfx942 && LlvmToolchain::discover().has_asm_tools();
        for &bf16 in variants {
            let Some(llvm) = emit_tile_gemm_module_llvm_ir(target, bf16) else {
                continue;
            };
            let hsaco_res = if use_cdna3_asm {
                let asm = emit_cdna3_asm_gemm_module();
                compile_llvm_ir_and_asm_to_hsaco(&llvm, &[("cdna3_asm_gemm", &asm)], target)
            } else {
                compile_llvm_ir_to_hsaco(&llvm, target)
            };
            let llvm_hsaco = match hsaco_res {
                Ok(h) => h,
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };
            let mut metas = tile_module_kernel_metadata_list_for_target(target, bf16);
            if use_cdna3_asm {
                metas.extend(cdna3_asm_gemm_kernel_metadata_list());
            }
            let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
            let hsaco = amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None)
                .unwrap_or(llvm_hsaco);
            let text_len = parse_hsaco(&hsaco)
                .ok()
                .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
                .unwrap_or(0);
            let regalloc = synthesize_regalloc_from_descriptors(
                target,
                &descriptors,
                text_len,
                &empty_ir(),
                Some(&metas),
            );
            self.cache.put(key, &hsaco)?;
            return Ok(CompiledArtifact {
                tier: CompileTier::Tier1Optimizing,
                hsaco,
                llvm_ir: Some(llvm),
                native_asm: None,
                regalloc,
                ir: empty_ir(),
                cache_hit: false,
            });
        }
        Err(last_err.unwrap_or_else(|| {
            CompileError::LoweringError("tile GEMM module emission failed".to_owned())
        }))
    }

    /// Compiles the Matrix-Core FlashAttention-2 module (`amda_flash_attn_mfma_f16` and
    /// `amda_flash_attn_decode_f16`) for CDNA (`MFMA`) and RDNA3/3.5/4 (`WMMA`).
    pub fn compile_flash_attn_module(
        &self,
        target: IsaTarget,
    ) -> Result<CompiledArtifact, CompileError> {
        if !tile_matrix_core_supported(target) {
            return Err(CompileError::LoweringError(format!(
                "FlashAttention Matrix-Core module requires CDNA MFMA or RDNA3/4 WMMA (target {target})"
            )));
        }
        let src_tag = FLASH_ATTN_AOT_TAG;
        let empty_ir = || IrModule {
            target,
            kernels: Vec::new(),
        };
        let aot_key = ArtifactCache::compute_aot_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = lookup_aot_hsaco(&aot_key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && !img.kernels.is_empty()) {
                self.cache.record_hit();
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        let key = ArtifactCache::compute_key(target, CompileTier::Tier1Optimizing, src_tag);
        if let Some(hsaco) = self.cache.get(&key) {
            if parse_hsaco(&hsaco).is_ok_and(|img| img.isa == target && !img.kernels.is_empty()) {
                return Ok(CompiledArtifact {
                    tier: CompileTier::Tier1Optimizing,
                    hsaco,
                    llvm_ir: None,
                    native_asm: None,
                    regalloc: Vec::new(),
                    ir: empty_ir(),
                    cache_hit: true,
                });
            }
        }
        if !crate::cache::tier1_has_external_llvm() {
            return Err(CompileError::LoweringError(
                "FlashAttention module requires external LLVM (llc + ld.lld) or AOT bundle"
                    .to_owned(),
            ));
        }
        let variants: &[Option<Bf16OperandAbi>] = if tile_m8::tile_pingpong_supported(target) {
            &[Some(Bf16OperandAbi::I16), Some(Bf16OperandAbi::Bfloat)]
        } else {
            &[None]
        };
        let mut last_err = None;
        let mut compiled = None;
        for &bf16 in variants {
            let Some(ir) = emit_flash_attn_module_llvm_ir_for_abi(target, bf16) else {
                continue;
            };
            match compile_llvm_ir_to_hsaco(&ir, target) {
                Ok(h) => {
                    compiled = Some((ir, h));
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }
        let (llvm, llvm_hsaco) = match compiled {
            Some(pair) => pair,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    CompileError::LoweringError("FlashAttention module emission failed".to_owned())
                }));
            }
        };
        let mut metas = flash_attn_module_kernel_metadata_list_for_target(target);
        let descriptors = patch_metadata_from_linked_descriptors(&llvm_hsaco, &mut metas);
        let hsaco = amda_elf::append_amda_sections_to_hsaco(&llvm_hsaco, &metas, None)
            .unwrap_or(llvm_hsaco);
        let text_len = parse_hsaco(&hsaco)
            .ok()
            .and_then(|img| img.sections.iter().find(|s| s.name == ".text").map(|s| s.data.len()))
            .unwrap_or(0);
        let regalloc = synthesize_regalloc_from_descriptors(
            target,
            &descriptors,
            text_len,
            &empty_ir(),
            Some(&metas),
        );
        self.cache.put(key, &hsaco)?;
        Ok(CompiledArtifact {
            tier: CompileTier::Tier1Optimizing,
            hsaco,
            llvm_ir: Some(llvm),
            native_asm: None,
            regalloc,
            ir: empty_ir(),
            cache_hit: false,
        })
    }
}

/// Reads each kernel's linked `.kd` descriptor from `.rodata` and patches LDS / scratch /
/// kernarg sizes into `metas`, returning the descriptors found (in `metas` order).
fn patch_metadata_from_linked_descriptors(
    llvm_hsaco: &[u8],
    metas: &mut [amda_elf::KernelMetadata],
) -> Vec<AmdhsaKernelDescriptor> {
    let mut out = Vec::new();
    let Ok(parsed) = parse_hsaco(llvm_hsaco) else {
        return out;
    };
    let Some(rsec) = parsed.sections.iter().find(|s| s.name == ".rodata") else {
        return out;
    };
    let sym_addrs = parse_elf64_symbol_vaddrs(llvm_hsaco);
    for meta in metas.iter_mut() {
        let Some(off) = sym_addrs
            .get(&meta.symbol)
            .and_then(|&va| va.checked_sub(rsec.addr))
            .and_then(|o| usize::try_from(o).ok())
        else {
            continue;
        };
        let Some(raw) = rsec
            .data
            .get(off..off + 64)
            .and_then(|s| <[u8; 64]>::try_from(s).ok())
        else {
            continue;
        };
        let kd = AmdhsaKernelDescriptor::from_bytes(&raw);
        meta.group_segment_fixed_size = kd.group_segment_fixed_size;
        meta.private_segment_fixed_size = kd.private_segment_fixed_size;
        if kd.kernarg_size > 0 {
            meta.kernarg_segment_size = kd.kernarg_size;
        }
        out.push(kd);
    }
    out
}

fn compute_auto_key(target: IsaTarget, source: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(target.as_str().len() + 1 + source.len());
    buf.extend_from_slice(target.as_str().as_bytes());
    buf.push(0);
    buf.extend_from_slice(source);
    sha256(&buf)
}

/// Reject interpreter-only images, including the padded end-program stubs
/// emitted by older Tier 1 compilers when both native backends failed.
pub fn validate_native_hsaco(image: &HsacoImage) -> Result<(), CompileError> {
    let text = image
        .sections
        .iter()
        .find(|s| s.name == ".text")
        .map_or(&[][..], |s| s.data.as_slice());
    if text.is_empty() {
        return Err(CompileError::InvalidFatbin(
            "HSACO lacks .text machine code section".to_owned(),
        ));
    }

    // A real return-only kernel can have the same four bytes and descriptor.
    // Check the complete legacy layout before decoding any embedded IR.
    let n = image.kernels.len();
    let Some(payload) = &image.amda_ir_payload else {
        return Ok(());
    };
    if n == 0 || image.kernel_descriptors.len() != n || text.len() != (n - 1) * 64 + 4 {
        return Ok(());
    }
    let endpgm = fallback_endpgm_bytes(image.isa);
    for (i, chunk) in text.chunks(64).enumerate() {
        let meta = &image.kernels[i];
        let stub = AmdhsaKernelDescriptor::new(
            image.isa,
            8,
            16,
            meta.group_segment_fixed_size,
            meta.kernarg_segment_size,
            (i * 64) as i64,
        );
        if image.kernel_descriptors[i] != stub
            || !chunk.starts_with(&endpgm)
            || chunk[4..].iter().any(|&b| b != 0)
        {
            return Ok(());
        }
    }
    if IrModule::from_bytes(payload)?.kernels.iter().any(|k| {
        k.insts
            .iter()
            .any(|i| !matches!(i.op, IrOp::Return | IrOp::Label(_)))
    }) {
        return Err(CompileError::InvalidFatbin(
            "HSACO contains legacy interpreter-only stubs, recompile from PTX".to_owned(),
        ));
    }
    Ok(())
}

const fn fallback_endpgm_bytes(target: IsaTarget) -> [u8; 4] {
    if target.is_gfx11_family() || target.is_gfx12_family() {
        0xBFB0_0000u32.to_le_bytes()
    } else {
        0xBF81_0000u32.to_le_bytes()
    }
}

fn parse_elf64_symbol_vaddrs(elf: &[u8]) -> HashMap<String, u64> {
    const SHT_SYMTAB: u32 = 2;
    const SHT_DYNSYM: u32 = 11;

    let mut out = HashMap::new();
    if elf.len() < 64 {
        return out;
    }
    let rd16 = |off: usize| -> Option<u16> {
        let s = elf.get(off..off + 2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let rd32 = |off: usize| -> Option<u32> {
        let s = elf.get(off..off + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let rd64 = |off: usize| -> Option<u64> {
        let s = elf.get(off..off + 8)?;
        Some(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };

    let Some(e_shoff) = rd64(40).and_then(|v| usize::try_from(v).ok()) else {
        return out;
    };
    let Some(e_shentsize) = rd16(58).map(usize::from) else {
        return out;
    };
    let Some(e_shnum) = rd16(60).map(usize::from) else {
        return out;
    };
    if e_shentsize < 64 || e_shnum == 0 {
        return out;
    }

    let sec_slice = |sec_idx: usize| -> Option<(u32, u32, usize, &[u8])> {
        let hdr = e_shoff.checked_add(sec_idx.checked_mul(e_shentsize)?)?;
        let sh_type = rd32(hdr + 4)?;
        let sh_offset = usize::try_from(rd64(hdr + 24)?).ok()?;
        let sh_size = usize::try_from(rd64(hdr + 32)?).ok()?;
        let sh_link = rd32(hdr + 40)?;
        let sh_entsize = usize::try_from(rd64(hdr + 56)?).unwrap_or(0);
        let data = elf.get(sh_offset..sh_offset.checked_add(sh_size)?)?;
        Some((sh_type, sh_link, sh_entsize, data))
    };

    for idx in 0..e_shnum {
        let Some((sh_type, sh_link, sh_entsize, sym_data)) = sec_slice(idx) else {
            continue;
        };
        if sh_type != SHT_SYMTAB && sh_type != SHT_DYNSYM {
            continue;
        }
        let Some((_, _, _, strtab)) = sec_slice(sh_link as usize) else {
            continue;
        };
        let entsz = if sh_entsize >= 24 { sh_entsize } else { 24 };
        let mut off = 0usize;
        while off + 24 <= sym_data.len() {
            let st_name = u32::from_le_bytes([
                sym_data[off],
                sym_data[off + 1],
                sym_data[off + 2],
                sym_data[off + 3],
            ]) as usize;
            let st_shndx = u16::from_le_bytes([sym_data[off + 6], sym_data[off + 7]]);
            let st_value = u64::from_le_bytes([
                sym_data[off + 8],
                sym_data[off + 9],
                sym_data[off + 10],
                sym_data[off + 11],
                sym_data[off + 12],
                sym_data[off + 13],
                sym_data[off + 14],
                sym_data[off + 15],
            ]);
            if st_shndx != 0 && st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if let Ok(name) = std::str::from_utf8(&tail[..end]) {
                    if !name.is_empty() {
                        out.insert(name.to_owned(), st_value);
                    }
                }
            }
            off += entsz;
        }
    }
    out
}

fn synthesize_regalloc_from_hsaco(
    target: IsaTarget,
    parsed: &HsacoImage,
    ir: &IrModule,
) -> Vec<RegAllocSummary> {
    let text_len = parsed
        .sections
        .iter()
        .find(|s| s.name == ".text")
        .map_or(0, |s| s.data.len());
    if text_len == 0 {
        return Vec::new();
    }
    synthesize_regalloc_from_descriptors(
        target,
        &parsed.kernel_descriptors,
        text_len,
        ir,
        Some(&parsed.kernels),
    )
}

fn synthesize_regalloc_from_descriptors(
    target: IsaTarget,
    descriptors: &[AmdhsaKernelDescriptor],
    total_text_bytes: usize,
    ir: &IrModule,
    fallback_metas: Option<&[amda_elf::KernelMetadata]>,
) -> Vec<RegAllocSummary> {
    let vgpr_gran_step = if matches!(target, IsaTarget::Gfx908) {
        4
    } else {
        8
    };
    let kernel_names: Vec<&str> = if !ir.kernels.is_empty() {
        ir.kernels.iter().map(|k| k.name.as_str()).collect()
    } else if let Some(metas) = fallback_metas {
        metas.iter().map(|m| m.name.as_str()).collect()
    } else {
        Vec::new()
    };
    let n_kernels = kernel_names.len().max(1);

    kernel_names
        .into_iter()
        .enumerate()
        .map(|(idx, kname)| {
            let (sgpr_count, vgpr_count, code_bytes) = if let Some(kd) = descriptors.get(idx) {
                let vgprs = (kd.granulated_vgprs() + 1) * vgpr_gran_step;
                let sgprs = if target.is_rdna() {
                    16
                } else {
                    ((kd.granulated_sgprs() + 1) * 8).max(8)
                };
                let start = usize::try_from(kd.kernel_code_entry_byte_offset.max(0)).unwrap_or(0);
                let end = descriptors
                    .get(idx + 1)
                    .and_then(|next| usize::try_from(next.kernel_code_entry_byte_offset).ok())
                    .filter(|&next_off| next_off > start && next_off <= total_text_bytes)
                    .unwrap_or(total_text_bytes);
                let bytes = end.saturating_sub(start).max(4);
                (sgprs, vgprs, bytes)
            } else {
                (16, 8, (total_text_bytes / n_kernels).max(4))
            };

            let estimated_waves_per_simd = if target.is_rdna() {
                let gran = vgpr_count.max(1).div_ceil(8) * 8;
                (1536 / gran).clamp(1, 16)
            } else {
                let gran = vgpr_count.max(1).div_ceil(4) * 4;
                (512 / gran).clamp(1, 8)
            };

            RegAllocSummary {
                kernel_name: kname.to_owned(),
                sgpr_count,
                vgpr_count,
                uniform_ir_regs: 0,
                divergent_ir_regs: 0,
                code_bytes,
                estimated_waves_per_simd,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTOR_ADD_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64

        .visible .entry vector_add(
            .param .u64 vector_add_param_0,
            .param .u64 vector_add_param_1,
            .param .u64 vector_add_param_2,
            .param .u32 vector_add_param_3
        )
        {
            .reg .pred %p<2>;
            .reg .f32 %f<4>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<10>;

            ld.param.u64 %rd1, [vector_add_param_0];
            ld.param.u64 %rd2, [vector_add_param_1];
            ld.param.u64 %rd3, [vector_add_param_2];
            ld.param.u32 %r1, [vector_add_param_3];

            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_EXIT;

            cvta.to.global.u64 %rd4, %rd1;
            cvta.to.global.u64 %rd5, %rd2;
            cvta.to.global.u64 %rd6, %rd3;
            mul.wide.s32 %rd7, %r5, 4;
            add.s64 %rd8, %rd4, %rd7;
            add.s64 %rd9, %rd5, %rd7;
            ld.global.f32 %f1, [%rd8];
            ld.global.f32 %f2, [%rd9];
            add.f32 %f3, %f1, %f2;
            add.s64 %rd8, %rd6, %rd7;
            st.global.f32 [%rd8], %f3;

        $L_EXIT:
            ret;
        }
    "#;

    const SAXPY_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64

        .visible .entry saxpy(
            .param .f32 saxpy_param_a,
            .param .u64 saxpy_param_x,
            .param .u64 saxpy_param_y,
            .param .u32 saxpy_param_n
        )
        {
            .reg .pred %p<2>;
            .reg .f32 %f<5>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<8>;

            ld.param.f32 %f1, [saxpy_param_a];
            ld.param.u64 %rd1, [saxpy_param_x];
            ld.param.u64 %rd2, [saxpy_param_y];
            ld.param.u32 %r1, [saxpy_param_n];

            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_DONE;

            cvta.to.global.u64 %rd3, %rd1;
            cvta.to.global.u64 %rd4, %rd2;
            mul.wide.s32 %rd5, %r5, 4;
            add.s64 %rd6, %rd3, %rd5;
            add.s64 %rd7, %rd4, %rd5;
            ld.global.f32 %f2, [%rd6];
            ld.global.f32 %f3, [%rd7];
            fma.rn.f32 %f4, %f1, %f2, %f3;
            st.global.f32 [%rd7], %f4;

        $L_DONE:
            ret;
        }
    "#;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn divergence_analysis_and_tier0_native_isa_codegen() {
        let ptx = parse_ptx(VECTOR_ADD_PTX).unwrap();
        let ir = lower_ptx_to_ir(&ptx, IsaTarget::Gfx1100).unwrap();
        let div = analyze_divergence(&ir.kernels[0]);
        let uniform_cnt = div.iter().filter(|&&d| d == Divergence::Uniform).count();
        let div_cnt = div.iter().filter(|&&d| d == Divergence::Divergent).count();
        assert!(uniform_cnt >= 6, "params and ctaid/ntid must be uniform");
        assert!(div_cnt >= 6, "tid/index/data must be divergent");

        let gfx11_native = compile_tier0_native(&ir, IsaTarget::Gfx1100).unwrap();
        assert_eq!(gfx11_native.kernels.len(), 1);
        let k11 = &gfx11_native.kernels[0];
        assert!(k11.machine_code.len() > 16);
        assert!(k11.descriptor.is_wave32());
        assert!(k11.disasm.contains("s_load_b64"));
        assert!(k11.disasm.contains("global_load_b32"));
        assert!(k11.disasm.contains("global_store_b32"));
        assert!(k11.disasm.contains("s_endpgm"));
        // Last 4 bytes on GFX11 must be s_endpgm = 0xBFB00000
        assert_eq!(
            &k11.machine_code[k11.machine_code.len() - 4..],
            &0xBFB0_0000u32.to_le_bytes()
        );

        let gfx942_native = compile_tier0_native(&ir, IsaTarget::Gfx942).unwrap();
        let k942 = &gfx942_native.kernels[0];
        assert!(!k942.descriptor.is_wave32());
        // Last 4 bytes on GFX942 must be s_endpgm = 0xBF810000
        assert_eq!(
            &k942.machine_code[k942.machine_code.len() - 4..],
            &0xBF81_0000u32.to_le_bytes()
        );

        let gfx1103_native = compile_tier0_native(&ir, IsaTarget::Gfx1103).unwrap();
        let k1103 = &gfx1103_native.kernels[0];
        assert!(k1103.descriptor.is_wave32());
        assert_eq!(
            &k1103.machine_code[k1103.machine_code.len() - 4..],
            &0xBFB0_0000u32.to_le_bytes()
        );
    }

    #[test]
    fn compile_tier0_and_tier1_with_isolated_cache_keys() {
        let compiler = Compiler::with_cache_dir(None);

        // Auto policy starts cold simple kernel at Tier 0 (zero-LLVM)
        let art0 = compiler
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::Auto)
            .expect("Tier 0 vector_add compilation must succeed");
        assert_eq!(art0.tier, CompileTier::Tier0Fast);
        assert!(!art0.cache_hit);
        assert!(art0.llvm_ir.is_none());
        assert!(art0.native_asm.is_some());
        assert!(!art0.regalloc.is_empty());

        // Verify HSACO carries .rodata descriptor and .amda.ir
        let parsed_elf = parse_hsaco(&art0.hsaco).expect("HSACO must parse");
        assert_eq!(parsed_elf.isa, IsaTarget::Gfx1100);
        assert_eq!(parsed_elf.kernel_descriptors.len(), 1);
        assert!(parsed_elf.kernel_descriptors[0].is_wave32());

        // Tier 1 cache key must NOT collide with Tier 0 cache key
        let key0 = ArtifactCache::compute_key(
            IsaTarget::Gfx1100,
            CompileTier::Tier0Fast,
            VECTOR_ADD_PTX.as_bytes(),
        );
        let key1 = ArtifactCache::compute_key(
            IsaTarget::Gfx1100,
            CompileTier::Tier1Optimizing,
            VECTOR_ADD_PTX.as_bytes(),
        );
        assert_ne!(key0, key1);

        // Force Tier 1 must miss Tier 0 cache and emit LLVM IR
        let art1 = compiler
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::ForceTier1)
            .expect("Tier 1 compilation must succeed");
        assert_eq!(art1.tier, CompileTier::Tier1Optimizing);
        assert!(!art1.cache_hit);
        let llvm = art1.llvm_ir.as_deref().expect("Tier 1 must emit LLVM IR");
        assert!(llvm.contains("target triple = \"amdgcn-amd-amdhsa\""));
        assert!(llvm.contains("@llvm.amdgcn.workitem.id.x"));
        assert!(llvm.contains("define amdgpu_kernel void @vector_add"));

        // Second Tier 0 compile hits Tier 0 cache
        let art0_hit = compiler
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::ForceTier0)
            .expect("cached Tier 0 compile must succeed");
        assert!(art0_hit.cache_hit);
        assert_eq!(art0_hit.tier, CompileTier::Tier0Fast);
        assert_eq!(compiler.cache_stats(), CacheStats { hits: 1, misses: 2 });

        // SAXPY targeting CDNA3 gfx942 under ForceTier1
        let saxpy_art = compiler
            .compile_ptx_with_policy(SAXPY_PTX, IsaTarget::Gfx942, TierPolicy::ForceTier1)
            .expect("saxpy compilation must succeed");
        assert_eq!(saxpy_art.ir.kernels[0].wave_mode, WaveMode::NativeWave64);
        assert!(saxpy_art
            .llvm_ir
            .as_deref()
            .unwrap()
            .contains("\"target-cpu\"=\"gfx942\""));

        // Fusion detection + Auto escalation in fusion graph
        let fusion = analyze_kernel_fusion(&[&art0.ir.kernels[0], &saxpy_art.ir.kernels[0]]);
        assert_eq!(fusion.len(), 1);
        assert_eq!(
            select_tier(&art0.ir, TierPolicy::Auto, 0, true, 16),
            CompileTier::Tier1Optimizing
        );
        assert_eq!(
            select_tier(&art0.ir, TierPolicy::Auto, 16, false, 16),
            CompileTier::Tier1Optimizing
        );
    }

    #[test]
    fn fatbin_unpack_and_compile() {
        let fatbin = build_uncompressed_ptx_fatbin(VECTOR_ADD_PTX);
        let compiler = Compiler::with_cache_dir(None);
        let hsaco = compiler
            .compile_module_bytes(&fatbin, IsaTarget::Gfx1100)
            .expect("uncompressed fatbin must compile");
        let parsed = parse_hsaco(&hsaco).expect("HSACO from fatbin must parse");
        assert_eq!(parsed.kernels[0].name, "vector_add");
    }

    #[test]
    fn lz4_block_roundtrip_and_errors() {
        // Empty input
        let c_empty = lz4_compress_block(b"");
        assert!(c_empty.is_empty());
        assert_eq!(lz4_decompress_block(&c_empty, 0).unwrap(), b"");

        // Short input (< MF_LIMIT)
        let c_short = lz4_compress_block(b"hi");
        assert_eq!(lz4_decompress_block(&c_short, 2).unwrap(), b"hi");

        // Non-repeating ASCII
        let nonrep = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let c_nonrep = lz4_compress_block(nonrep);
        assert_eq!(
            lz4_decompress_block(&c_nonrep, nonrep.len()).unwrap(),
            nonrep
        );

        // Repetitive overlapping RLE data
        let rle = vec![b'A'; 4096];
        let c_rle = lz4_compress_block(&rle);
        assert!(
            c_rle.len() < rle.len() / 10,
            "expected strong RLE compression, got {} vs {}",
            c_rle.len(),
            rle.len()
        );
        assert_eq!(lz4_decompress_block(&c_rle, rle.len()).unwrap(), rle);

        // Full PTX source round-trip
        let ptx_bytes = VECTOR_ADD_PTX.as_bytes();
        let c_ptx = lz4_compress_block(ptx_bytes);
        assert!(
            c_ptx.len() < ptx_bytes.len(),
            "PTX should compress cleanly ({} -> {})",
            ptx_bytes.len(),
            c_ptx.len()
        );
        assert_eq!(
            lz4_decompress_block(&c_ptx, ptx_bytes.len()).unwrap(),
            ptx_bytes
        );

        // Zero back-reference offset must fail (literal len 1 'a', then offset 0)
        assert!(lz4_decompress_block(&[0x10, b'a', 0x00, 0x00], 64).is_err());

        // Out-of-bounds back-reference offset must fail (output len 1, offset 5)
        assert!(lz4_decompress_block(&[0x10, b'a', 0x05, 0x00], 64).is_err());

        // Output exceeding expected_uncompressed_len must fail
        assert!(lz4_decompress_block(&c_ptx, 16).is_err());
    }

    #[test]
    fn lz4_fatbin_compresses_and_compiles() {
        let uncompressed = build_uncompressed_ptx_fatbin(VECTOR_ADD_PTX);
        let compressed = build_lz4_ptx_fatbin(VECTOR_ADD_PTX);
        assert!(
            compressed.len() < uncompressed.len(),
            "LZ4 fatbin ({}) should be smaller than uncompressed ({})",
            compressed.len(),
            uncompressed.len()
        );

        let compiler = Compiler::with_cache_dir(None);
        let hsaco = compiler
            .compile_module_bytes(&compressed, IsaTarget::Gfx1100)
            .expect("LZ4 fatbin must unpack and compile");
        let parsed = parse_hsaco(&hsaco).expect("HSACO from LZ4 fatbin must parse");
        assert_eq!(parsed.kernels[0].name, "vector_add");
    }

    fn build_high_sgpr_pressure_ptx() -> String {
        use std::fmt::Write as _;
        let mut ptx = String::from(
            ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry high_sgpr(\n    .param .u64 out_ptr,\n",
        );
        for i in 0..50 {
            let sep = if i + 1 == 50 { "" } else { "," };
            let _ = writeln!(ptx, "    .param .u64 p_{i}{sep}");
        }
        ptx.push_str(")\n{\n    .reg .b64 %rd<60>;\n    ld.param.u64 %rd0, [out_ptr];\n");
        for i in 0..50 {
            let r = i + 1;
            let _ = writeln!(ptx, "    ld.param.u64 %rd{r}, [p_{i}];");
        }
        ptx.push_str("    mov.u64 %rd55, 0;\n");
        for i in 0..50 {
            let r = i + 1;
            let _ = writeln!(ptx, "    add.u64 %rd55, %rd55, %rd{r};");
        }
        ptx.push_str(
            "    cvta.to.global.u64 %rd56, %rd0;\n    st.global.u64 [%rd56], %rd55;\n    ret;\n}\n",
        );
        ptx
    }

    #[test]
    fn tier1_and_warm_cache_require_native_code_under_register_pressure() {
        let high_sgpr_ptx = build_high_sgpr_pressure_ptx();

        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
            let compiler = Compiler::with_cache_dir(None);
            // Tier 0 strictly errors when 51 live 64-bit uniform params (102 SGPRs) exceed Tier 0's cap.
            let err0 = compiler
                .compile_ptx_with_policy(&high_sgpr_ptx, target, TierPolicy::ForceTier0)
                .expect_err("ForceTier0 must reject kernels exceeding Tier 0 SGPR pool");
            assert!(
                err0.to_string().contains("allocator ran out of physical"),
                "unexpected Tier 0 error: {err0}"
            );

            // Finding llc does not guarantee it can generate code for this target.
            let cold = compiler.compile_ptx_with_policy(&high_sgpr_ptx, target, TierPolicy::Auto);
            let cold_t1 = match cold {
                Ok(artifact) => artifact,
                Err(err) => {
                    assert_eq!(err, err0);
                    assert!(!compiler.has_tier1_aot_or_cached(target, high_sgpr_ptx.as_bytes()));
                    for policy in [TierPolicy::Auto, TierPolicy::ForceTier1] {
                        let retry = compiler.compile_ptx_with_policy(&high_sgpr_ptx, target, policy);
                        assert_eq!(retry.unwrap_err(), err0);
                    }
                    assert_eq!(compiler.cache_stats().hits, 0);
                    continue;
                }
            };
            assert_eq!(cold_t1.tier, CompileTier::Tier1Optimizing);
            assert!(!cold_t1.cache_hit);
            let llvm = cold_t1.llvm_ir.as_deref().expect("cold Tier 1 emits LLVM IR");
            validate_llvm_ir(llvm).expect("high-SGPR Tier 1 LLVM IR must validate");
            assert_eq!(cold_t1.regalloc.len(), 1);
            assert_eq!(cold_t1.regalloc[0].kernel_name, "high_sgpr");

            let parsed_elf = parse_hsaco(&cold_t1.hsaco).expect("Tier 1 HSACO must parse");
            assert!(
                (1..=2).contains(&parsed_elf.kernel_descriptors.len()),
                "unexpected descriptor count: {}",
                parsed_elf.kernel_descriptors.len()
            );
            assert!(parsed_elf.kernels.iter().any(|k| k.name == "high_sgpr"));
            assert!(parsed_elf.sections.iter().any(|s| s.name == ".text" && s.data.len() > 4));
            assert!(parsed_elf.amda_ir_payload.is_some());

            // Warm cache hit on both Auto and ForceTier1 skips parse/lower/Tier0/LLVM emission;
            // if it ran compile_tier0_native, this high-SGPR kernel would fail!
            let warm_auto = compiler
                .compile_ptx_with_policy(&high_sgpr_ptx, target, TierPolicy::Auto)
                .expect("warm Auto cache hit must succeed without Tier 0 codegen");
            assert!(warm_auto.cache_hit);
            assert_eq!(warm_auto.tier, CompileTier::Tier1Optimizing);
            assert!(warm_auto.llvm_ir.is_none());
            assert!(warm_auto.native_asm.is_none());
            assert_eq!(warm_auto.regalloc.len(), 1);
            assert_eq!(warm_auto.ir.kernels[0].name, "high_sgpr");

            let warm_t1 = compiler
                .compile_ptx_with_policy(&high_sgpr_ptx, target, TierPolicy::ForceTier1)
                .expect("warm ForceTier1 cache hit must share Tier 1 cache entry");
            assert!(warm_t1.cache_hit);
            assert!(warm_t1.llvm_ir.is_none());
            assert!(warm_t1.native_asm.is_none());
        }
    }

    #[test]
    fn warm_cache_hit_falls_back_to_ptx_when_amda_ir_section_is_absent() {
        let compiler = Compiler::with_cache_dir(None);
        let cold = compiler
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::ForceTier0)
            .expect("cold compile");
        let parsed = parse_hsaco(&cold.hsaco).expect("parse cold hsaco");
        let rodata = parsed
            .sections
            .iter()
            .find(|s| s.name == ".rodata")
            .map(|s| s.data.as_slice());
        let text = parsed
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .map_or(&[][..], |s| s.data.as_slice());
        let stripped_hsaco =
            build_hsaco_with_rodata(IsaTarget::Gfx1100, &parsed.kernels, rodata, text, None);

        let key = ArtifactCache::compute_key(
            IsaTarget::Gfx1100,
            CompileTier::Tier0Fast,
            VECTOR_ADD_PTX.as_bytes(),
        );
        compiler
            .cache
            .put(key, &stripped_hsaco)
            .expect("overwrite cache with stripped HSACO");

        let hit = compiler
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::ForceTier0)
            .expect("warm hit without .amda.ir must fall back to PTX lowering");
        assert!(hit.cache_hit);
        assert!(hit.native_asm.is_none());
        assert_eq!(hit.ir.kernels[0].name, "vector_add");
        assert_eq!(hit.regalloc.len(), 1);
    }

    #[test]
    fn auto_disk_cache_probe_hsaco_isa_validation_and_struct_param_ir() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "amda_disk_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 1. Populate disk cache via Auto on compiler instance 1
        let c1 = Compiler::with_cache_dir(Some(tmp_dir.clone()));
        let cold = c1
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::Auto)
            .expect("cold Auto compile");
        assert!(!cold.cache_hit);
        assert_eq!(cold.tier, CompileTier::Tier0Fast);
        assert_eq!(c1.cache_stats(), CacheStats { hits: 0, misses: 1 });

        // 2. Fresh compiler instance 2 (`auto_tiers` empty) probes disk cache BEFORE parsing PTX
        let c2 = Compiler::with_cache_dir(Some(tmp_dir.clone()));
        let warm = c2
            .compile_ptx_with_policy(VECTOR_ADD_PTX, IsaTarget::Gfx1100, TierPolicy::Auto)
            .expect("warm disk Auto compile");
        assert!(warm.cache_hit);
        assert_eq!(warm.tier, CompileTier::Tier0Fast);
        assert_eq!(c2.cache_stats(), CacheStats { hits: 1, misses: 0 });

        // 3. `ExtractedInput::Hsaco` synthesizes `regalloc` on matching ISA and rejects mismatched ISA
        let hsaco_ok = c2
            .compile_module_artifact(&cold.hsaco, IsaTarget::Gfx1100)
            .expect("matching HSACO ISA must succeed");
        assert_eq!(hsaco_ok.regalloc.len(), 1);
        assert_eq!(hsaco_ok.regalloc[0].kernel_name, "vector_add");

        let hsaco_bad = c2.compile_module_artifact(&cold.hsaco, IsaTarget::Gfx942);
        assert!(hsaco_bad.is_err(), "mismatched HSACO ISA must be rejected");

        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 4. Non-power-of-two byte-array param, non-zero LoadParam offset, Bfe len==0 guard, Tanh clamp, and .LBB label
        const STRUCT_AND_BFE_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry struct_bfe_k(
                .param .align 4 .b8 hdr[6],
                .param .align 8 .b8 args_blob[16]
            ) {
                .reg .pred %p<2>;
                .reg .b32 %r<6>;
                .reg .b64 %rd<4>;
                .reg .f32 %f<4>;

                ld.param.u16 %r1, [hdr + 2];
                ld.param.u64 %rd1, [args_blob + 0];
                ld.param.u32 %r2, [args_blob + 8];
                setp.eq.u32 %p1, %r2, 0;
                @%p1 bra .LBB9_done;
                bfe.u32 %r3, %r1, 4, 0;
                cvt.rn.f32.u32 %f1, %r3;
                tanh.approx.f32 %f2, %f1;
                cvta.to.global.u64 %rd2, %rd1;
                st.global.f32 [%rd2], %f2;
            .LBB9_done:
                ret;
            }
        "#;
        let parsed = parse_ptx(STRUCT_AND_BFE_PTX).expect("parse struct/bfe/.LBB PTX");
        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower struct/bfe IR");
        assert_eq!(ir.kernels[0].params[0].offset, 0);
        assert_eq!(ir.kernels[0].params[1].offset, 8); // aligned to next_power_of_two(16).clamp(1,8) = 8
        assert!(!ir.kernels[0].params[1].is_global_ptr);
        let llvm = emit_llvm_ir(&ir, IsaTarget::Gfx942);
        validate_llvm_ir(&llvm).expect("struct/bfe/tanh LLVM IR must validate");
        assert!(llvm.contains("byref([16 x i8]) align 8 %arg_args_blob"));
        assert!(llvm.contains("getelementptr inbounds i8, ptr addrspace(4) %arg_args_blob, i32 8"));
        assert!(llvm.contains("@llvm.umax.i32"));
        assert!(llvm.contains("fcmp oge float %abs_x"));
    }

    #[test]
    fn tier1_fallback_without_llvm_omits_wp64_metadata() {
        let prev = std::env::var_os("AMDA_DISABLE_EXTERNAL_LLVM");
        std::env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", "1");

        const WP_ELIGIBLE_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry wp_fallback_k(
                .param .u64 out_ptr
            ) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<3>;
                .reg .f32 %f<2>;
                ld.param.u64 %rd1, [out_ptr];
                mov.u32 %r1, %tid.x;
                cvt.rn.f32.u32 %f1, %r1;
                cvta.to.global.u64 %rd2, %rd1;
                st.global.f32 [%rd2], %f1;
                ret;
            }
        "#;

        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(
                WP_ELIGIBLE_PTX,
                IsaTarget::Gfx942,
                TierPolicy::ForceTier1,
            )
            .expect("Tier 1 fallback with AMDA_DISABLE_EXTERNAL_LLVM=1 must succeed");
        let parsed = parse_hsaco(&art.hsaco).expect("parse fallback HSACO");
        let names: Vec<_> = parsed.kernels.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["wp_fallback_k"]);
        assert!(
            !names.iter().any(|n| n.ends_with(WARP_PACK64_SUFFIX)),
            "Tier 0 fallback must not expose dangling wp64 kernel metadata: {names:?}"
        );

        match prev {
            Some(v) => std::env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", v),
            None => std::env::remove_var("AMDA_DISABLE_EXTERNAL_LLVM"),
        }
    }
}
