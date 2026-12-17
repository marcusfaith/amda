use amda_compiler::{
    aot, compile_tier0_native, lower_ptx_to_ir, parse_ptx, scan_ptx_entries_fast, sha256,
    verify_encoded_machine_code, ArtifactCache, CompileTier, Compiler, DecodedInst, TierPolicy,
};
use amda_elf::IsaTarget;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const GRID_PTX: &str = r#"
.version 7.8
.target sm_80
.address_size 64
.visible .entry grid_counts() {
    .reg .b32 %r<4>;
    mov.u32 %r1, %nctaid.x;
    mov.u32 %r2, %nctaid.y;
    mov.u32 %r3, %nctaid.z;
    ret;
}
"#;

fn is_gfx11_plus(isa: IsaTarget) -> bool {
    isa.is_gfx11_family() || isa.is_gfx12_family()
}

fn encoded_scalar(enc: u8, literal: Option<u32>, regs: &[u32; 128]) -> u32 {
    match enc {
        0..=127 => regs[usize::from(enc)],
        128..=192 => u32::from(enc) - 128,
        193..=208 => 0u32.wrapping_sub(u32::from(enc) - 192),
        255 => literal.expect("scalar literal word"),
        _ => panic!("unsupported scalar operand encoding {enc}"),
    }
}

fn execute_scalar_code(code: &[u8], isa: IsaTarget, packet: &[u8; 64]) -> [u32; 128] {
    let decoded =
        verify_encoded_machine_code(code, isa).expect("valid native instruction boundaries");
    let positions: HashMap<usize, usize> = decoded
        .iter()
        .enumerate()
        .map(|(index, inst)| (inst.byte_offset, index))
        .collect();
    let mut regs = [0u32; 128];
    let mut scc = false;
    let mut pc = 0usize;
    let gfx11_plus = is_gfx11_plus(isa);
    let mut finished = false;
    for _ in 0..10_000 {
        let inst: &DecodedInst = &decoded[*positions.get(&pc).expect("PC at instruction boundary")];
        let w0 = inst.w0;
        let mut next_pc = pc + inst.len_bytes;
        match inst.format {
            "SMEM" => {
                let dst = ((w0 >> 6) & 0x7f) as usize;
                let offset = (inst.w1.expect("SMEM offset") & 0x00ff_ffff) as usize;
                let word = packet.get(offset..offset + 4).expect("AQL packet read");
                regs[dst] = u32::from_le_bytes(word.try_into().expect("dword"));
            }
            "SOPP" => {
                let endpgm = if gfx11_plus { 0xBFB0_0000 } else { 0xBF81_0000 };
                if w0 == endpgm {
                    finished = true;
                    break;
                }
                let opcode = (w0 >> 16) & 0x7f;
                let branch = if gfx11_plus { 0x20 } else { 0x02 };
                let branch_scc0 = if gfx11_plus { 0x21 } else { 0x04 };
                if opcode == branch || (opcode == branch_scc0 && !scc) {
                    let offset = (w0 & 0xffff) as u16 as i16;
                    next_pc = next_pc
                        .checked_add_signed(isize::from(offset) * 4)
                        .expect("branch within machine code");
                }
                // Other SOPP instructions in this kernel are scalar-memory waits.
            }
            "SOP1" => {
                let mov_opcode = if isa == IsaTarget::Gfx1030 {
                    0xBE80_0300
                } else {
                    0xBE80_0000
                };
                assert_eq!(w0 & 0xFF80_FF00, mov_opcode, "only s_mov_b32 is expected");
                let dst = ((w0 >> 16) & 0x7f) as usize;
                let src = (w0 & 0xff) as u8;
                regs[dst] = encoded_scalar(src, inst.w1, &regs);
            }
            "SOP2" => {
                let op = (w0 >> 23) & 0x7f;
                let dst = ((w0 >> 16) & 0x7f) as usize;
                let src0 = encoded_scalar((w0 & 0xff) as u8, inst.w1, &regs);
                let src1 = encoded_scalar(((w0 >> 8) & 0xff) as u8, inst.w1, &regs);
                let cselect = if gfx11_plus { 0x30 } else { 0x0a };
                let (xor, and, lshr) = if gfx11_plus {
                    (0x1a, 0x16, 0x0a)
                } else if isa == IsaTarget::Gfx1030 {
                    (0x12, 0x0e, 0x20)
                } else {
                    (0x10, 0x0c, 0x1e)
                };
                let (value, next_scc) = match op {
                    0x00 => {
                        let sum = u64::from(src0) + u64::from(src1);
                        (sum as u32, sum > u64::from(u32::MAX))
                    }
                    0x01 => (src0.wrapping_sub(src1), src0 < src1),
                    0x04 => {
                        let sum = u64::from(src0) + u64::from(src1) + u64::from(scc);
                        (sum as u32, sum > u64::from(u32::MAX))
                    }
                    op if op == cselect => (if scc { src0 } else { src1 }, scc),
                    op if op == xor => {
                        let v = src0 ^ src1;
                        (v, v != 0)
                    }
                    op if op == and => {
                        let v = src0 & src1;
                        (v, v != 0)
                    }
                    op if op == lshr => {
                        let v = src0 >> (src1 & 31);
                        (v, v != 0)
                    }
                    _ => panic!("unsupported scalar opcode 0x{op:x} at byte 0x{pc:x}"),
                };
                regs[dst] = value;
                scc = next_scc;
            }
            format => panic!("unexpected {format} instruction at byte 0x{pc:x}"),
        }
        pc = next_pc;
    }
    assert!(finished, "native kernel never reached s_endpgm");
    regs
}

fn packet(block: [u16; 3], grid: [u32; 3]) -> [u8; 64] {
    let mut packet = [0u8; 64];
    packet[4..6].copy_from_slice(&block[0].to_le_bytes());
    packet[6..8].copy_from_slice(&block[1].to_le_bytes());
    packet[8..10].copy_from_slice(&block[2].to_le_bytes());
    for (axis, total) in grid.into_iter().enumerate() {
        let offset = 12 + 4 * axis;
        packet[offset..offset + 4].copy_from_slice(&total.to_le_bytes());
    }
    packet
}

#[test]
fn tier0_grid_counts_divide_aql_work_items_by_workgroup_size() {
    let parsed = parse_ptx(GRID_PTX).expect("grid PTX parses");
    let cases = [
        ([64, 8, 2], [192, 16, 8], [3, 2, 4]),
        ([3, 5, 7], [21, 55, 91], [7, 11, 13]),
        ([1, 1, 1], [u32::MAX, 1, 0], [u32::MAX, 1, 0]),
        (
            [u16::MAX, 9, 1],
            [u32::MAX, 999, 4_000_000_000],
            [65_537, 111, 4_000_000_000],
        ),
    ];
    for isa in [
        IsaTarget::Gfx942,
        IsaTarget::Gfx1030,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
    ] {
        let ir = lower_ptx_to_ir(&parsed, isa).expect("grid IR lowers");
        let native = compile_tier0_native(&ir, isa).expect("Tier 0 native compilation");
        let kernel = &native.kernels[0];
        for (block, total, expected) in cases {
            let registers = execute_scalar_code(&kernel.machine_code, isa, &packet(block, total));
            assert_eq!(
                [registers[16], registers[17], registers[18]],
                expected,
                "{isa} block={block:?} work_items={total:?}"
            );
        }
    }
}

const NO_GRID_PTX: &str = r#"
.version 7.8
.target sm_80
.address_size 64
.visible .entry grid_counts() {
    .reg .b32 %r<2>;
    mov.u32 %r1, 7;
    ret;
}
"#;

fn fresh_cache_dir(label: &str) -> std::path::PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!("amda-grid-{label}-{}-{nonce}", std::process::id()))
}

#[test]
fn native_grid_sources_invalidate_only_affected_raw_cache_keys() {
    let old_epoch = "amda-compiler-v0.8.0-m8b";
    let target = IsaTarget::Gfx1151;
    let tier = CompileTier::Tier0Fast;
    let old_plain = aot::compute_aot_key(old_epoch, target, tier, NO_GRID_PTX.as_bytes());
    let old_grid = aot::compute_aot_key(old_epoch, target, tier, GRID_PTX.as_bytes());
    assert_eq!(
        ArtifactCache::compute_key(target, tier, NO_GRID_PTX.as_bytes()),
        old_plain
    );
    assert_eq!(
        ArtifactCache::compute_aot_key(target, tier, NO_GRID_PTX.as_bytes()),
        old_plain
    );
    assert_ne!(
        ArtifactCache::compute_key(target, tier, GRID_PTX.as_bytes()),
        old_grid
    );
    assert_ne!(
        ArtifactCache::compute_aot_key(target, tier, GRID_PTX.as_bytes()),
        old_grid
    );
}

#[test]
fn lazy_single_kernel_cannot_reuse_old_digest_only_grid_artifact() {
    let target = IsaTarget::Gfx1151;
    let tier = CompileTier::Tier0Fast;
    let dir = fresh_cache_dir("lazy");
    let digest = sha256(GRID_PTX.as_bytes());
    let mut old_payload = b"single-kernel\0".to_vec();
    old_payload.extend_from_slice(&digest);
    old_payload.extend_from_slice(b"\0grid_counts");
    let old_key = aot::compute_aot_key("amda-compiler-v0.8.0-m8b", target, tier, &old_payload);
    let stale = Compiler::with_cache_dir(None)
        .compile_ptx_with_policy(NO_GRID_PTX, target, TierPolicy::ForceTier0)
        .expect("create valid stale artifact with incorrect grid semantics");
    ArtifactCache::new(Some(dir.clone()))
        .put(old_key, &stale.hsaco)
        .expect("seed old digest-only disk cache");

    let compiler = Compiler::with_cache_dir(Some(dir.clone()));
    let corrected = compiler
        .compile_ptx_single_kernel_lazy(
            GRID_PTX,
            &scan_ptx_entries_fast(GRID_PTX),
            &OnceLock::new(),
            &digest,
            "grid_counts",
            target,
            TierPolicy::ForceTier0,
        )
        .expect("lazy grid kernel compilation");
    assert!(
        !corrected.cache_hit,
        "old digest-only native artifact was reused"
    );
    let parsed = parse_ptx(GRID_PTX).expect("grid PTX parses");
    let cached = compiler
        .compile_ptx_single_kernel(
            &parsed,
            &digest,
            "grid_counts",
            target,
            TierPolicy::ForceTier0,
        )
        .expect("direct parsed lookup shares corrected key");
    assert!(cached.cache_hit);
    assert_eq!(cached.hsaco, corrected.hsaco);
    std::fs::remove_dir_all(dir).expect("remove isolated test cache");
}

#[test]
fn direct_ir_compilation_cannot_reuse_old_grid_artifact() {
    let target = IsaTarget::Gfx1151;
    let tier = CompileTier::Tier0Fast;
    let dir = fresh_cache_dir("ir");
    let parsed = parse_ptx(GRID_PTX).expect("grid PTX parses");
    let ir = lower_ptx_to_ir(&parsed, target).expect("grid IR lowers");
    let old_key = aot::compute_aot_key("amda-compiler-v0.8.0-m8b", target, tier, &ir.to_bytes());
    let stale = Compiler::with_cache_dir(None)
        .compile_ptx_with_policy(NO_GRID_PTX, target, TierPolicy::ForceTier0)
        .expect("create valid stale artifact with incorrect grid semantics");
    ArtifactCache::new(Some(dir.clone()))
        .put(old_key, &stale.hsaco)
        .expect("seed old direct-IR disk cache");

    let compiler = Compiler::with_cache_dir(Some(dir.clone()));
    let corrected = compiler
        .compile_ir_at_tier(&ir, target, tier)
        .expect("direct grid IR compilation");
    assert!(
        !corrected.cache_hit,
        "old direct-IR native artifact was reused"
    );
    let cached = compiler
        .compile_ir_at_tier(&ir, target, tier)
        .expect("corrected direct-IR cache lookup");
    assert!(cached.cache_hit);
    assert_eq!(cached.hsaco, corrected.hsaco);
    std::fs::remove_dir_all(dir).expect("remove isolated test cache");
}

#[test]
fn lazy_grid_lookup_recovers_legacy_key_for_comment_or_sibling_only_mention() {
    let target = IsaTarget::Gfx1151;
    let compiler = Compiler::with_cache_dir(None);
    let commented = format!("// %nctaid.x is not read by grid_counts\n{NO_GRID_PTX}");
    let sibling = format!(
        "{NO_GRID_PTX}\n.visible .entry sibling() {{\n.reg .b32 %r<2>;\nmov.u32 %r1, %nctaid.x;\nret;\n}}"
    );
    for source in [commented, sibling] {
        let digest = sha256(source.as_bytes());
        let parsed = parse_ptx(&source).expect("PTX with unaffected target parses");
        let first = compiler
            .compile_ptx_single_kernel(
                &parsed,
                &digest,
                "grid_counts",
                target,
                TierPolicy::ForceTier0,
            )
            .expect("compile unaffected target through parsed path");
        assert!(!first.cache_hit);
        let recovered = compiler
            .compile_ptx_single_kernel_lazy(
                &source,
                &scan_ptx_entries_fast(&source),
                &OnceLock::new(),
                &digest,
                "grid_counts",
                target,
                TierPolicy::ForceTier0,
            )
            .expect("lazy path must recover unchanged target key");
        assert!(recovered.cache_hit);
        assert_eq!(recovered.hsaco, first.hsaco);
    }
}

#[test]
fn internal_grid_stride_copy_and_memset_still_compile_natively() {
    // Compile the runtime's actual built-in PTX rather than a simplified grid-stride copy.
    let runtime_launch = include_str!("../../amda-runtime/src/launch.rs");
    let source = runtime_launch
        .split_once("pub(crate) const DTOD_KERNEL_PTX: &str = r#\"")
        .expect("runtime internal PTX constant")
        .1
        .split_once("\"#;")
        .expect("runtime internal PTX terminator")
        .0;
    let parsed = parse_ptx(source).expect("runtime internal PTX parses");
    assert_eq!(parsed.kernels.len(), 3);
    for isa in [
        IsaTarget::Gfx942,
        IsaTarget::Gfx1030,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
    ] {
        let ir = lower_ptx_to_ir(&parsed, isa).expect("runtime internal PTX lowers");
        let native = compile_tier0_native(&ir, isa).expect("native copy and memset compilation");
        for kernel in &native.kernels {
            verify_encoded_machine_code(&kernel.machine_code, isa)
                .expect("copy or memset branches land on native instructions");
        }
        Compiler::with_cache_dir(None)
            .compile_ptx_with_policy(source, isa, TierPolicy::ForceTier0)
            .expect("runtime internal HSACO compilation");
    }
}

#[test]
fn grid_division_loop_label_does_not_collide_with_ptx_label() {
    let source = r#"
.version 7.8
.target sm_80
.address_size 64
.visible .entry label_collision() {
    .reg .b32 %r<2>;
    mov.u32 %r1, %nctaid.x;
$__amda_nctaid_div_0:
    ret;
}
"#;
    let parsed = parse_ptx(source).expect("PTX label parses");
    for isa in [IsaTarget::Gfx942, IsaTarget::Gfx1030, IsaTarget::Gfx1151] {
        let ir = lower_ptx_to_ir(&parsed, isa).expect("label IR lowers");
        let native = compile_tier0_native(&ir, isa).expect("native label compilation");
        let regs = execute_scalar_code(
            &native.kernels[0].machine_code,
            isa,
            &packet([64, 1, 1], [192, 1, 1]),
        );
        assert_eq!(regs[16], 3, "{isa} loop label clashed with PTX label");
    }
}

#[test]
fn kernels_without_grid_counts_keep_their_small_scalar_register_footprint() {
    let parsed = parse_ptx(NO_GRID_PTX).expect("plain PTX parses");
    for isa in [
        IsaTarget::Gfx942,
        IsaTarget::Gfx1030,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
    ] {
        let ir = lower_ptx_to_ir(&parsed, isa).expect("plain IR lowers");
        let native = compile_tier0_native(&ir, isa).expect("plain native compilation");
        let kernel = &native.kernels[0];
        assert!(
            kernel.summary.sgpr_count < 20,
            "{isa} reserved grid SGPRs for an unrelated kernel"
        );
        assert!(!kernel.disasm.contains("__amda_nctaid_div_"));
        verify_encoded_machine_code(&kernel.machine_code, isa).expect("plain native instructions");
    }
}
