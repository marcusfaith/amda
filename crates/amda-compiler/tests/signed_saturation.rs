use amda_compiler::{
    ArtifactCache, BinOp, COMPILER_CACHE_EPOCH, CompileError, CompileTier, Compiler,
    FLASH_ATTN_AOT_TAG, IrOp, MMQ_AOT_TAG, NCCL_XGMI_AOT_TAG, Q4_GEMV_AOT_TAG, TILE_GEMM_AOT_TAG,
    TierPolicy, aot, compile_tier0_native, parse_ptx, scan_ptx_entries_fast, sha256, validate_llvm_ir,
    verify_encoded_machine_code,
};
use amda_elf::{IsaTarget, parse_hsaco};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const TARGET: IsaTarget = IsaTarget::Gfx1151;

fn kernel(op: &str) -> String {
    format!(
        r#".version 7.8
.target sm_80
.address_size 64
.visible .entry write(.param .u64 out) {{
    .reg .b32 %r<2>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [out];
    {op}
    st.global.u32 [%rd1], %r0;
    ret;
}}"#
    )
}

fn wide_kernel(ops: &str) -> String {
    format!(
        r#".version 7.8
.target sm_80
.address_size 64
.visible .entry write(.param .u64 out) {{
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    {ops}
    st.global.u64 [%rd1], %rd0;
    ret;
}}"#
    )
}

fn edge_kernel() -> &'static str {
    r#".version 7.8
.target sm_80
.address_size 64
.visible .entry write(.param .u64 out) {
    .reg .b32 %r<11>;
    .reg .b64 %rd<2>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];

    mov.s32 %r1, 2147483647;
    add.sat.s32 %r2, %r1, 1;
    mov.s32 %r3, -2147483648;
    add.sat.s32 %r4, %r3, -1;
    add.sat.s32 %r5, 40, 2;
    mov.s32 %r6, 2147483647;
    add.sat.s32 %r6, %r6, 1;
    mov.s32 %r7, 123;
    setp.eq.s32 %p1, 0, 1;
    @%p1 add.sat.s32 %r7, 2147483647, 1;
    add.s32 %r8, 2147483647, 1;
    mov.s32 %r9, 2147483647;
    add.sat.s32 %r9, 1, %r9;
    mov.s32 %r10, 2147483647;
    setp.eq.s32 %p1, 1, 1;
    @%p1 add.sat.s32 %r10, %r10, 1;

    st.global.u32 [%rd1], %r2;
    st.global.u32 [%rd1+4], %r4;
    st.global.u32 [%rd1+8], %r5;
    st.global.u32 [%rd1+12], %r6;
    st.global.u32 [%rd1+16], %r7;
    st.global.u32 [%rd1+20], %r8;
    st.global.u32 [%rd1+24], %r9;
    st.global.u32 [%rd1+28], %r10;
    ret;
}"#
}

#[test]
fn signed_saturation_lowers_differently_from_wrapping_add_in_both_tiers() {
    let saturating = kernel("add.sat.s32 %r0, 2147483647, 1;");
    let wrapping = kernel("add.s32 %r0, 2147483647, 1;");

    for (policy, tier) in [
        (TierPolicy::ForceTier0, CompileTier::Tier0Fast),
        (TierPolicy::ForceTier1, CompileTier::Tier1Optimizing),
    ] {
        let compiler = Compiler::with_cache_dir(None);
        let sat = compiler
            .compile_ptx_with_policy(&saturating, TARGET, policy)
            .expect("saturating add must compile");
        let plain = compiler
            .compile_ptx_with_policy(&wrapping, TARGET, policy)
            .expect("plain add must compile");
        assert_eq!(sat.tier, tier);
        assert_eq!(plain.tier, tier);
        assert!(
            sat.ir.to_bytes() != plain.ir.to_bytes(),
            "{policy:?} discarded .sat"
        );
        assert!(
            sat.hsaco != plain.hsaco,
            "{policy:?} emitted identical HSACO"
        );

        let sat_insts = &sat.ir.kernels[0].insts;
        let plain_insts = &plain.ir.kernels[0].insts;
        assert!(
            sat_insts.iter().any(|i| matches!(i.op, IrOp::Setp { .. }))
                && sat_insts.iter().any(|i| matches!(i.op, IrOp::Selp { .. })),
            "{policy:?} needs signed overflow detection and a clamp selection"
        );
        assert!(
            !plain_insts
                .iter()
                .any(|i| matches!(i.op, IrOp::Selp { .. }))
        );
        assert_eq!(
            plain_insts
                .iter()
                .filter(|i| matches!(i.op, IrOp::Bin { op: BinOp::Add, .. }))
                .count(),
            1,
            "plain add must remain a single wrapping addition"
        );

        let image = parse_hsaco(&sat.hsaco).expect("HSACO must parse");
        let plain_image = parse_hsaco(&plain.hsaco).expect("plain HSACO must parse");
        assert_eq!(image.isa, TARGET);
        assert!(image.sections.iter().any(|s| s.name == ".amda.ir"));
        assert!(
            image
                .sections
                .iter()
                .any(|s| s.name == ".text" && !s.data.is_empty())
        );
        let code = image
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .expect("saturation machine code");
        let plain_code = plain_image
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .expect("plain machine code");
        assert_ne!(
            code.data, plain_code.data,
            "{policy:?} must emit different machine code, not just different embedded IR"
        );
        match tier {
            CompileTier::Tier0Fast => {
                assert!(sat.native_asm.as_deref().is_some_and(|s| !s.is_empty()));
                let native = compile_tier0_native(&sat.ir, TARGET).expect("encode Tier 0 ISA");
                let machine_code = &native.kernels[0].machine_code;
                assert!(code.data.starts_with(machine_code));
                assert!(
                    !verify_encoded_machine_code(machine_code, TARGET)
                        .expect("verify Tier 0 instruction encodings")
                        .is_empty()
                );
            }
            CompileTier::Tier1Optimizing => {
                let llvm = sat.llvm_ir.as_deref().expect("Tier 1 LLVM IR");
                validate_llvm_ir(llvm).expect("saturation LLVM IR must validate");
                assert!(
                    llvm.contains("icmp slt i32"),
                    "signed overflow test missing: {llvm}"
                );
                assert!(
                    llvm.contains("select i1"),
                    "clamp selection missing: {llvm}"
                );
            }
        }
    }
}

#[test]
fn edge_cases_keep_predication_and_plain_add_distinct() {
    let compiler = Compiler::with_cache_dir(None);
    let art = compiler
        .compile_ptx_with_policy(edge_kernel(), TARGET, TierPolicy::ForceTier0)
        .expect("edge-case kernel must compile");
    let insts = &art.ir.kernels[0].insts;
    assert!(
        insts
            .iter()
            .filter(|i| matches!(i.op, IrOp::Selp { .. }))
            .count()
            >= 7,
        "every saturating add must select a clamped or wrapped result"
    );
    assert!(
        insts.iter().filter(|i| i.pred.is_some()).count() >= 2,
        "predicated saturation must guard its lowering sequence"
    );
}

#[test]
fn cached_signed_saturation_retains_corrected_ir_and_code() {
    assert_ne!(
        COMPILER_CACHE_EPOCH, "amda-compiler-v0.8.0-m8b",
        "old HSACOs with wrapping add must be invalidated"
    );
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let cache_dir: PathBuf =
        std::env::temp_dir().join(format!("amda-sat-cache-{}-{nonce}", std::process::id()));
    let source = kernel("add.sat.s32 %r0, 2147483647, 1;");

    let compiler = Compiler::with_cache_dir(Some(cache_dir.clone()));
    let fresh = compiler
        .compile_ptx_with_policy(&source, TARGET, TierPolicy::ForceTier0)
        .expect("fresh compile");
    let cached = compiler
        .compile_ptx_with_policy(&source, TARGET, TierPolicy::ForceTier0)
        .expect("in-memory cache hit");
    let disk_cached = Compiler::with_cache_dir(Some(cache_dir.clone()))
        .compile_ptx_with_policy(&source, TARGET, TierPolicy::ForceTier0)
        .expect("disk cache hit");

    assert!(!fresh.cache_hit);
    assert!(cached.cache_hit);
    assert!(disk_cached.cache_hit);
    for hit in [&cached, &disk_cached] {
        assert_eq!(hit.ir.to_bytes(), fresh.ir.to_bytes());
        assert_eq!(hit.hsaco, fresh.hsaco);
        assert!(
            hit.ir.kernels[0]
                .insts
                .iter()
                .any(|i| matches!(i.op, IrOp::Selp { .. }))
        );
    }
    std::fs::remove_dir_all(cache_dir).expect("remove isolated test cache");
}

#[test]
fn unaffected_sources_keep_legacy_keys_and_saturation_uses_new_keys() {
    let old_epoch = "amda-compiler-v0.8.0-m8b";
    let tier1 = CompileTier::Tier1Optimizing;
    let tier0 = CompileTier::Tier0Fast;
    let core_tags = [
        TILE_GEMM_AOT_TAG,
        FLASH_ATTN_AOT_TAG,
        Q4_GEMV_AOT_TAG,
        MMQ_AOT_TAG,
        NCCL_XGMI_AOT_TAG,
    ];

    for tag in core_tags {
        assert_eq!(
            ArtifactCache::compute_aot_key(TARGET, tier1, tag),
            aot::compute_aot_key(old_epoch, TARGET, tier1, tag),
            "the checked-in core Tier 1 AOT bundle still uses the old lookup key"
        );
        assert_eq!(
            ArtifactCache::compute_aot_key(TARGET, tier0, tag),
            aot::compute_aot_key(old_epoch, TARGET, tier0, tag),
            "unchanged source tags keep their prior Tier 0 AOT keys"
        );
        assert_eq!(
            ArtifactCache::compute_key(TARGET, tier0, tag),
            aot::compute_aot_key(old_epoch, TARGET, tier0, tag),
            "unchanged source tags keep their prior Tier 0 disk keys"
        );
    }

    let plain = kernel("add.s32 %r0, 2147483647, 1;");
    let saturating = kernel("add.sat.s32 %r0, 2147483647, 1;");
    for tier in [tier0, tier1] {
        assert_eq!(
            ArtifactCache::compute_aot_key(TARGET, tier, plain.as_bytes()),
            aot::compute_aot_key(old_epoch, TARGET, tier, plain.as_bytes()),
            "static PTX without .sat must retain its checked-in AOT lookup key"
        );
        assert_eq!(
            ArtifactCache::compute_aot_key(TARGET, tier, saturating.as_bytes()),
            aot::compute_aot_key(COMPILER_CACHE_EPOCH, TARGET, tier, saturating.as_bytes()),
            "PTX with .sat must skip stale AOT entries"
        );
    }
    assert_eq!(
        ArtifactCache::compute_key(TARGET, tier0, plain.as_bytes()),
        aot::compute_aot_key(old_epoch, TARGET, tier0, plain.as_bytes())
    );
    assert_eq!(
        ArtifactCache::compute_key(TARGET, tier0, saturating.as_bytes()),
        aot::compute_aot_key(COMPILER_CACHE_EPOCH, TARGET, tier0, saturating.as_bytes())
    );

    let digest = sha256(saturating.as_bytes());
    let mut lazy_key = b"single-kernel\0".to_vec();
    lazy_key.extend_from_slice(&digest);
    lazy_key.extend_from_slice(b"\0write");
    assert_eq!(
        ArtifactCache::compute_key(TARGET, tier0, &lazy_key),
        aot::compute_aot_key(old_epoch, TARGET, tier0, &lazy_key)
    );
    lazy_key.extend_from_slice(b"\0.sat");
    assert_eq!(
        ArtifactCache::compute_key(TARGET, tier0, &lazy_key),
        aot::compute_aot_key(COMPILER_CACHE_EPOCH, TARGET, tier0, &lazy_key)
    );
    assert_eq!(
        ArtifactCache::compute_aot_key(TARGET, tier0, &lazy_key),
        aot::compute_aot_key(COMPILER_CACHE_EPOCH, TARGET, tier0, &lazy_key)
    );
}

#[test]
fn lazy_single_kernel_skips_stale_saturation_cache_and_recovers_unaffected_entries() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let cache_dir = std::env::temp_dir().join(format!(
        "amda-sat-lazy-cache-{}-{nonce}",
        std::process::id()
    ));
    let compiler = Compiler::with_cache_dir(Some(cache_dir.clone()));
    let saturating = kernel("add.sat.s32 %r0, 2147483647, 1;");
    let plain = kernel("add.s32 %r0, 2147483647, 1;");
    let digest = sha256(saturating.as_bytes());
    let mut old_payload = b"single-kernel\0".to_vec();
    old_payload.extend_from_slice(&digest);
    old_payload.extend_from_slice(b"\0write");
    let old_key = aot::compute_aot_key(
        "amda-compiler-v0.8.0-m8b",
        TARGET,
        CompileTier::Tier0Fast,
        &old_payload,
    );
    let stale = Compiler::with_cache_dir(None)
        .compile_ptx_with_policy(&plain, TARGET, TierPolicy::ForceTier0)
        .expect("create stale wrapping artifact");
    ArtifactCache::new(Some(cache_dir.clone()))
        .put(old_key, &stale.hsaco)
        .expect("seed old per-kernel disk cache");

    let entries = scan_ptx_entries_fast(&saturating);
    let parsed = OnceLock::new();
    let corrected = compiler
        .compile_ptx_single_kernel_lazy(
            &saturating,
            &entries,
            &parsed,
            &digest,
            "write",
            TARGET,
            TierPolicy::ForceTier0,
        )
        .expect("lazy saturating kernel must bypass stale entry");
    assert!(!corrected.cache_hit);
    assert!(corrected.ir.kernels[0]
        .insts
        .iter()
        .any(|inst| matches!(inst.op, IrOp::Selp { .. })));

    let direct = compiler
        .compile_ptx_single_kernel(
            &parse_ptx(&saturating).expect("parse saturating PTX"),
            &digest,
            "write",
            TARGET,
            TierPolicy::ForceTier0,
        )
        .expect("parsed path must share the corrected key");
    assert!(direct.cache_hit);
    assert_eq!(direct.hsaco, corrected.hsaco);

    let commented_plain = format!("// .sat in a comment\n{plain}");
    let sibling_sat = format!(
        "{plain}\n.visible .entry sibling() {{\n.reg .b32 %r<2>;\nadd.sat.s32 %r0, 2147483647, 1;\nret;\n}}"
    );
    for source in [commented_plain, sibling_sat] {
        let digest = sha256(source.as_bytes());
        let first = compiler
            .compile_ptx_single_kernel(
                &parse_ptx(&source).expect("parse non-saturating target"),
                &digest,
                "write",
                TARGET,
                TierPolicy::ForceTier0,
            )
            .expect("compile unaffected parsed kernel");
        let recovered = compiler
            .compile_ptx_single_kernel_lazy(
                &source,
                &scan_ptx_entries_fast(&source),
                &OnceLock::new(),
                &digest,
                "write",
                TARGET,
                TierPolicy::ForceTier0,
            )
            .expect("lazy path must recover unaffected old key after parsing");
        assert!(recovered.cache_hit);
        assert_eq!(recovered.hsaco, first.hsaco);
    }
    std::fs::remove_dir_all(cache_dir).expect("remove isolated test cache");
}

#[test]
fn unsupported_integer_saturation_is_rejected() {
    let source = kernel("add.sat.u32 %r0, 2147483647, 1;");
    let err = match Compiler::with_cache_dir(None).compile_ptx_with_policy(
        &source,
        TARGET,
        TierPolicy::ForceTier0,
    ) {
        Ok(_) => panic!("unsupported .sat type must not silently wrap"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("sat"), "unexpected error: {err}");
}

#[test]
fn unsupported_wide_cvt_and_packed_bitwise_saturation_are_rejected() {
    let cases = [
        (
            "cvt.sat.u64.s64",
            wide_kernel("mov.s64 %rd2, -1; cvt.sat.u64.s64 %rd0, %rd2;"),
        ),
        (
            "cvt.sat.s64.u64",
            wide_kernel("mov.u64 %rd2, 0xffffffffffffffff; cvt.sat.s64.u64 %rd0, %rd2;"),
        ),
        (
            "and.sat.f16x2",
            kernel("mov.b32 %r0, 0; and.sat.f16x2 %r0, %r0, %r0;"),
        ),
    ];
    let mut unexpectedly_compiled = Vec::new();
    for (name, source) in cases {
        parse_ptx(&source).expect("test form must reach semantic lowering");
        match Compiler::with_cache_dir(None).compile_ptx_with_policy(
            &source,
            TARGET,
            TierPolicy::ForceTier0,
        ) {
            Ok(_) => unexpectedly_compiled.push(name),
            Err(err) => assert!(
                matches!(err, CompileError::LoweringError(_)) && err.to_string().contains("sat"),
                "unexpected error for {name}: {err}"
            ),
        }
    }
    assert!(
        unexpectedly_compiled.is_empty(),
        "unsupported forms silently compiled: {unexpectedly_compiled:?}"
    );
}

#[test]
fn supported_conversion_and_packed_float_saturation_still_compile() {
    let sources = [
        kernel("mov.s32 %r1, 300; cvt.sat.u8.s32 %r0, %r1;"),
        kernel("mov.b32 %r1, 0x3c003c00; add.sat.f16x2 %r0, %r1, %r1;"),
    ];
    for source in sources {
        Compiler::with_cache_dir(None)
            .compile_ptx_with_policy(&source, TARGET, TierPolicy::ForceTier0)
            .unwrap_or_else(|err| panic!("supported saturation failed for {source}: {err}"));
    }
}
