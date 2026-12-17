//! Tier 0 zero-LLVM direct AMDGPU native machine-code emitter (GFX9/10/11/12).

use crate::backend::regalloc::{
    allocate_registers, kernel_special_usage, Divergence, KernelAllocation, PhysReg, RegAllocSummary,
};
use crate::error::CompileError;
use crate::ir::{
    AddressSpace, AtomicOp, BinOp, CmpOp, IrInst, IrKernel, IrModule, IrOp, IrOperand, IrType,
    ShuffleMode, SpecialReg, UnaryMathOp, VoteMode, WaveMode,
};
use amda_elf::{AmdhsaKernelDescriptor, IsaTarget};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Decoded instruction record produced by [`verify_encoded_machine_code`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedInst {
    pub byte_offset: usize,
    pub len_bytes: usize,
    pub format: &'static str,
    pub w0: u32,
    pub w1: Option<u32>,
}

/// Compiled Tier 0 native code and descriptor for one kernel.
#[derive(Debug, Clone)]
pub struct NativeKernelCode {
    pub name: String,
    pub machine_code: Vec<u8>,
    pub descriptor: AmdhsaKernelDescriptor,
    pub disasm: String,
    pub summary: RegAllocSummary,
}

/// Complete Tier 0 compiled native module ready for HSACO `.text` + `.rodata`.
#[derive(Debug, Clone)]
pub struct NativeModuleCode {
    pub kernels: Vec<NativeKernelCode>,
    pub combined_text: Vec<u8>,
    pub combined_rodata: Vec<u8>,
    pub full_disasm: String,
}

const BRANCH_EXEC_SAVE_LO: u8 = 8;
const BRANCH_EXEC_SAVE_HI: u8 = 9;
const PRED_EXEC_SAVE_LO: u8 = 10;
const NCTAID_BASE_SGPR: u8 = 16;
const NCTAID_LOOP_SGPR: u8 = 19;
const NCTAID_RESTORE_SGPR: u8 = 7;
const SCRATCH_S0: u8 = 12;
const SCRATCH_S1: u8 = 13;
const SCRATCH_S2: u8 = 14;
#[allow(dead_code)]
const SCRATCH_S3: u8 = 15;
const SCRATCH_V0: u8 = 4;
const SCRATCH_V1: u8 = 5;
const SCRATCH_V2: u8 = 6;
const SCRATCH_V3: u8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemWidth {
    B16,
    B32,
    B64,
}

impl MemWidth {
    const fn from_ty(ty: IrType) -> Self {
        match ty {
            IrType::U64 | IrType::I64 | IrType::F64 => Self::B64,
            IrType::F16 | IrType::Bf16 | IrType::U16 | IrType::I16 => Self::B16,
            _ => Self::B32,
        }
    }
}

const fn is_scalar_or_lit(enc: u32) -> bool {
    enc < 108 || enc == 0xFF
}

const fn is_gfx11_plus(isa: IsaTarget) -> bool {
    isa.is_gfx11_family() || isa.is_gfx12_family()
}

const fn has_packed_tid(isa: IsaTarget) -> bool {
    matches!(
        isa,
        IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
    ) || isa.is_gfx11_family()
        || isa.is_gfx12_family()
}

#[derive(Debug, Clone)]
struct BranchFixup {
    dword_idx: usize,
    asm_line_idx: usize,
    target_label: String,
    mnemonic: &'static str,
}

struct AsmLine {
    byte_offset: usize,
    words: Vec<u32>,
    text: String,
}

struct Emitter {
    isa: IsaTarget,
    dwords: Vec<u32>,
    lines: Vec<AsmLine>,
    labels: HashMap<String, usize>,
    fixups: Vec<BranchFixup>,
    pending_exec_restores: HashMap<String, bool>,
    in_flight_vm_vregs: Vec<u32>,
    lgkm_dirty: bool,
    vm_dirty: bool,
}

impl Emitter {
    fn new(isa: IsaTarget) -> Self {
        Self {
            isa,
            dwords: Vec::with_capacity(128),
            lines: Vec::with_capacity(64),
            labels: HashMap::new(),
            fixups: Vec::new(),
            pending_exec_restores: HashMap::new(),
            in_flight_vm_vregs: Vec::new(),
            lgkm_dirty: false,
            vm_dirty: false,
        }
    }

    fn emit1(&mut self, w0: u32, text: String) -> usize {
        let idx = self.dwords.len();
        self.dwords.push(w0);
        self.lines.push(AsmLine {
            byte_offset: idx * 4,
            words: vec![w0],
            text,
        });
        idx
    }

    fn emit2(&mut self, w0: u32, w1: u32, text: String) -> usize {
        let idx = self.dwords.len();
        self.dwords.push(w0);
        self.dwords.push(w1);
        self.lines.push(AsmLine {
            byte_offset: idx * 4,
            words: vec![w0, w1],
            text,
        });
        idx
    }

    fn emit3(&mut self, w0: u32, w1: u32, w2: u32, text: String) -> usize {
        let idx = self.dwords.len();
        self.dwords.push(w0);
        self.dwords.push(w1);
        self.dwords.push(w2);
        self.lines.push(AsmLine {
            byte_offset: idx * 4,
            words: vec![w0, w1, w2],
            text,
        });
        idx
    }

    fn record_label(&mut self, label: &str) {
        self.labels.insert(label.to_owned(), self.dwords.len());
        self.lines.push(AsmLine {
            byte_offset: self.dwords.len() * 4,
            words: Vec::new(),
            text: format!("{label}:"),
        });
    }

    fn emit_waitcnt_lgkm(&mut self) {
        if !self.lgkm_dirty {
            return;
        }
        if self.isa.is_gfx12_family() {
            self.emit1(0xBFC7_0000, "s_wait_kmcnt 0x0".to_owned());
            self.emit1(0xBFC6_0000, "s_wait_dscnt 0x0".to_owned());
        } else {
            let w = if is_gfx11_plus(self.isa) {
                0xBF89_FC07 // s_waitcnt lgkmcnt(0) on GFX11
            } else {
                0xBF8C_C07F // s_waitcnt lgkmcnt(0) on GFX9/10
            };
            self.emit1(w, "s_waitcnt lgkmcnt(0)".to_owned());
        }
        self.lgkm_dirty = false;
    }

    fn emit_waitcnt_vm(&mut self) {
        if !self.vm_dirty {
            return;
        }
        if self.isa.is_gfx12_family() {
            self.emit1(0xBFC0_0000, "s_wait_loadcnt 0x0".to_owned());
            self.emit1(0xBFC1_0000, "s_wait_storecnt 0x0".to_owned());
        } else {
            let w = if is_gfx11_plus(self.isa) {
                0xBF89_03F7 // s_waitcnt vmcnt(0) on GFX11
            } else {
                0xBF8C_0F70 // s_waitcnt vmcnt(0) on GFX9/10
            };
            self.emit1(w, "s_waitcnt vmcnt(0)".to_owned());
        }
        self.vm_dirty = false;
        self.in_flight_vm_vregs.clear();
    }

    fn emit_waitcnt_all(&mut self) {
        self.emit_waitcnt_vm();
        self.emit_waitcnt_lgkm();
    }

    fn emit_s_endpgm(&mut self) {
        let w = if is_gfx11_plus(self.isa) {
            0xBFB0_0000
        } else {
            0xBF81_0000
        };
        self.emit1(w, "s_endpgm".to_owned());
    }

    fn emit_s_barrier(&mut self) {
        if self.isa.is_gfx12_family() {
            self.emit1(0xBE80_4EC1, "s_barrier_signal -1 ; s_barrier".to_owned());
            self.emit1(0xBF94_FFFF, "s_barrier_wait -1".to_owned());
            return;
        }
        let w = if is_gfx11_plus(self.isa) {
            0xBFBD_0000
        } else {
            0xBF8A_0000
        };
        self.emit1(w, "s_barrier".to_owned());
    }

    fn emit_s_branch(&mut self, mnemonic: &'static str, opcode_hi: u32, label: &str) {
        let dword_idx = self.dwords.len();
        let asm_line_idx = self.lines.len();
        self.emit1(opcode_hi, format!("{mnemonic} {label}"));
        self.fixups.push(BranchFixup {
            dword_idx,
            asm_line_idx,
            target_label: label.to_owned(),
            mnemonic,
        });
    }

    fn emit_s_load(&mut self, sdst: u8, sbase: u8, offset: u32, is_64: bool) {
        let (w0, w1, mnem) = if self.isa.is_gfx12_family() {
            let op = if is_64 { 0x01u32 } else { 0x00u32 };
            let w0 = 0xF400_0000 | (op << 13) | (u32::from(sdst) << 6) | u32::from(sbase >> 1);
            let w1 = (0x7Cu32 << 25) | (offset & 0x00FF_FFFF);
            (w0, w1, if is_64 { "s_load_b64" } else { "s_load_b32" })
        } else if is_gfx11_plus(self.isa) {
            let op = if is_64 { 0x01u32 } else { 0x00u32 };
            let w0 = 0xF400_0000 | (op << 18) | (u32::from(sdst) << 6) | u32::from(sbase >> 1);
            let w1 = (0x7Cu32 << 25) | (offset & 0x00FF_FFFF);
            (w0, w1, if is_64 { "s_load_b64" } else { "s_load_b32" })
        } else {
            let op = if is_64 { 0x01u32 } else { 0x00u32 };
            let w0 =
                0xC000_0000 | (op << 18) | (1 << 17) | (u32::from(sdst) << 6) | u32::from(sbase >> 1);
            let w1 = offset & 0x001F_FFFF;
            (w0, w1, if is_64 { "s_load_dwordx2" } else { "s_load_dword" })
        };
        let dst_fmt = if is_64 {
            format!("s[{sdst}:{}]", sdst + 1)
        } else {
            format!("s{sdst}")
        };
        self.emit2(
            w0,
            w1,
            format!("{mnem} {dst_fmt}, s[{sbase}:{}], 0x{offset:x}", sbase + 1),
        );
        self.lgkm_dirty = true;
    }

    fn emit_s_mov_b32(&mut self, sdst: u8, imm_or_src: u32, is_literal: bool, src_desc: &str) {
        let sop1_op = if self.isa == IsaTarget::Gfx1030 {
            0x0300u32
        } else {
            0x0000u32
        };
        if !is_literal {
            let w0 = 0xBE80_0000 | sop1_op | (u32::from(sdst) << 16) | (imm_or_src & 0xff);
            self.emit1(w0, format!("s_mov_b32 s{sdst}, {src_desc}"));
        } else if imm_or_src <= 64 {
            let enc = 128 + imm_or_src;
            let w0 = 0xBE80_0000 | sop1_op | (u32::from(sdst) << 16) | enc;
            self.emit1(w0, format!("s_mov_b32 s{sdst}, {imm_or_src}"));
        } else {
            let w0 = 0xBE80_00FF | sop1_op | (u32::from(sdst) << 16);
            self.emit2(w0, imm_or_src, format!("s_mov_b32 s{sdst}, 0x{imm_or_src:x}"));
        }
    }

    fn emit_save_vcc_to_pred(&mut self, alloc: &KernelAllocation, pred_reg: u32) {
        let s = alloc.reg_map[pred_reg as usize].base_idx();
        if self.isa.native_wave_size() == 32 {
            self.emit_s_mov_b32(s, 0x6A, false, "vcc_lo");
        } else {
            let w0 = 0xBE80_0100 | (u32::from(s) << 16) | 0x6Au32;
            self.emit1(w0, format!("s_mov_b64 s[{s}:{}], vcc", s + 1));
        }
    }

    fn emit_restore_vcc_from_pred(&mut self, alloc: &KernelAllocation, pred_reg: u32) {
        let s = alloc.reg_map[pred_reg as usize].base_idx();
        if self.isa.native_wave_size() == 32 {
            let sop1_op = if self.isa == IsaTarget::Gfx1030 {
                0x0300u32
            } else {
                0x0000u32
            };
            let w0 = 0xBE80_0000 | sop1_op | (0x6Au32 << 16) | u32::from(s);
            self.emit1(w0, format!("s_mov_b32 vcc_lo, s{s}"));
        } else {
            let w0 = 0xBE80_0100 | (0x6Au32 << 16) | u32::from(s);
            self.emit1(w0, format!("s_mov_b64 vcc, s[{s}:{}]", s + 1));
        }
    }

    fn emit_merge_pred_with_exec(&mut self, dst_s: u8, new_mask_src: u8) {
        let gfx11 = is_gfx11_plus(self.isa);
        if self.isa.native_wave_size() == 32 {
            let and_op = if gfx11 { 0x16 } else { 0x0C };
            let andn2_op = if gfx11 { 0x22 } else { 0x12 };
            let or_op = if gfx11 { 0x18 } else { 0x0E };
            self.emit_sop2(
                and_op,
                "s_and_b32",
                SCRATCH_S2,
                new_mask_src,
                0x7E,
                &format!("s{new_mask_src}, exec_lo"),
            );
            self.emit_sop2(
                andn2_op,
                "s_andn2_b32",
                dst_s,
                dst_s,
                0x7E,
                &format!("s{dst_s}, exec_lo"),
            );
            self.emit_sop2(
                or_op,
                "s_or_b32",
                dst_s,
                dst_s,
                SCRATCH_S2,
                &format!("s{dst_s}, s{SCRATCH_S2}"),
            );
        } else {
            let and_op = if gfx11 { 0x17u32 } else { 0x0Du32 };
            let andn2_op = if gfx11 { 0x23u32 } else { 0x13u32 };
            let or_op = if gfx11 { 0x19u32 } else { 0x0Fu32 };
            let w_and = 0x8000_0000
                | (and_op << 23)
                | (u32::from(SCRATCH_S2) << 16)
                | (0x7Eu32 << 8)
                | u32::from(new_mask_src);
            self.emit1(
                w_and,
                format!(
                    "s_and_b64 s[{SCRATCH_S2}:{}], src_{new_mask_src}, exec",
                    SCRATCH_S2 + 1
                ),
            );
            let w_andn2 = 0x8000_0000
                | (andn2_op << 23)
                | (u32::from(dst_s) << 16)
                | (0x7Eu32 << 8)
                | u32::from(dst_s);
            self.emit1(
                w_andn2,
                format!("s_andn2_b64 s[{dst_s}:{}], s[{dst_s}:{}], exec", dst_s + 1, dst_s + 1),
            );
            let w_or = 0x8000_0000
                | (or_op << 23)
                | (u32::from(dst_s) << 16)
                | (u32::from(SCRATCH_S2) << 8)
                | u32::from(dst_s);
            self.emit1(
                w_or,
                format!(
                    "s_or_b64 s[{dst_s}:{}], s[{dst_s}:{}], s[{SCRATCH_S2}:{}]",
                    dst_s + 1,
                    dst_s + 1,
                    SCRATCH_S2 + 1
                ),
            );
        }
    }

    fn emit_valu_dep_hazard_barrier(&mut self) {
        if matches!(
            self.isa,
            IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
        ) {
            self.emit1(0xBF80_0000, "s_nop 0".to_owned());
        } else if self.isa.is_gfx12_family() {
            self.emit1(0xBF88_0F9F, "s_wait_alu depctr_va_vdst(0)".to_owned());
        } else if self.isa.is_gfx11_family() {
            self.emit1(
                0xBF88_0F9F,
                "s_waitcnt_depctr depctr_va_vdst(0)".to_owned(),
            );
        }
    }

    fn emit_v_readfirstlane_b32(&mut self, sdst: u8, vsrc: u8) {
        self.emit_valu_dep_hazard_barrier();
        let w0 = 0x7E00_0400 | (u32::from(sdst) << 17) | (256 + u32::from(vsrc));
        self.emit1(w0, format!("v_readfirstlane_b32 s{sdst}, v{vsrc}"));
    }

    fn emit_v_mov_b32(&mut self, vdst: u8, src0_enc: u32, literal: Option<u32>, src_desc: &str) {
        let w0 = 0x7E00_0200 | (u32::from(vdst) << 17) | (src0_enc & 0x1ff);
        match literal {
            Some(lit) => {
                self.emit2(w0, lit, format!("v_mov_b32 v{vdst}, {src_desc}"));
            }
            None => {
                self.emit1(w0, format!("v_mov_b32 v{vdst}, {src_desc}"));
            }
        }
    }

    fn emit_vop1(&mut self, op: u32, mnem: &str, vdst: u8, src0_enc: u32, src_desc: &str) {
        let w0 = 0x7E00_0000 | (u32::from(vdst) << 17) | ((op & 0xff) << 9) | (src0_enc & 0x1ff);
        self.emit1(w0, format!("{mnem} v{vdst}, {src_desc}"));
        if matches!(
            mnem,
            "v_rcp_f32"
                | "v_sqrt_f32"
                | "v_rsq_f32"
                | "v_exp_f32"
                | "v_log_f32"
                | "v_sin_f32"
                | "v_cos_f32"
        ) {
            self.emit_valu_dep_hazard_barrier();
        }
    }

    fn emit_sop2(
        &mut self,
        op: u32,
        mnem: &str,
        sdst: u8,
        ssrc0: u8,
        ssrc1: u8,
        desc: &str,
    ) {
        let w0 = 0x8000_0000
            | ((op & 0x7f) << 23)
            | (u32::from(sdst) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0);
        self.emit1(w0, format!("{mnem} s{sdst}, {desc}"));
    }

    fn emit_vop2(
        &mut self,
        op: u32,
        mnem: &str,
        vdst: u8,
        src0_enc: u32,
        vsrc1: u8,
        desc: &str,
    ) {
        let w0 = ((op & 0x3f) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | (src0_enc & 0x1ff);
        self.emit1(w0, format!("{mnem} v{vdst}, {desc}"));
    }

    fn coalesce_vop3_gfx9(&mut self, s0: &mut u32, s1: &mut u32, s2: Option<&mut u32>) {
        if is_gfx11_plus(self.isa) {
            return;
        }
        let s2_val = s2.as_deref().copied().unwrap_or(0);
        let pick_free_scratch = |a: u32, b: u32, c: u32| -> u8 {
            for cand in [SCRATCH_V0, SCRATCH_V1, SCRATCH_V2, SCRATCH_V3] {
                let enc = 256 + u32::from(cand);
                if enc != a && enc != b && enc != c {
                    return cand;
                }
            }
            SCRATCH_V0
        };
        let bus0 = is_scalar_or_lit(*s0);
        if is_scalar_or_lit(*s1) && bus0 && *s1 != *s0 {
            let src1 = *s1;
            let dst_v = pick_free_scratch(*s0, *s1, s2_val);
            self.emit_v_mov_b32(dst_v, src1, None, "gfx9_cbus_s1");
            *s1 = 256 + u32::from(dst_v);
        }
        let bus1 = is_scalar_or_lit(*s1);
        if let Some(s2_ref) = s2 {
            if is_scalar_or_lit(*s2_ref) && ((bus0 && *s2_ref != *s0) || (bus1 && *s2_ref != *s1)) {
                let src2 = *s2_ref;
                let dst_v = pick_free_scratch(*s0, *s1, *s2_ref);
                self.emit_v_mov_b32(dst_v, src2, None, "gfx9_cbus_s2");
                *s2_ref = 256 + u32::from(dst_v);
            }
        }
    }

    fn emit_vop3_2src(
        &mut self,
        op: u32,
        mnem: &str,
        vdst: u8,
        mut src0_enc: u32,
        mut src1_enc: u32,
        desc: &str,
    ) {
        self.coalesce_vop3_gfx9(&mut src0_enc, &mut src1_enc, None);
        let base = if is_gfx11_plus(self.isa) {
            0xD400_0000
        } else {
            0xD000_0000
        };
        let w0 = base | ((op & 0x3ff) << 16) | u32::from(vdst);
        let w1 = (src0_enc & 0x1ff) | ((src1_enc & 0x1ff) << 9);
        self.emit2(w0, w1, format!("{mnem} v{vdst}, {desc}"));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vop3(
        &mut self,
        op: u32,
        mnem: &str,
        vdst: u8,
        mut src0_enc: u32,
        mut src1_enc: u32,
        mut src2_enc: u32,
        desc: &str,
    ) {
        self.coalesce_vop3_gfx9(&mut src0_enc, &mut src1_enc, Some(&mut src2_enc));
        let base = if is_gfx11_plus(self.isa) {
            0xD400_0000
        } else {
            0xD000_0000
        };
        let w0 = base | ((op & 0x3ff) << 16) | u32::from(vdst);
        let w1 = (src0_enc & 0x1ff) | ((src1_enc & 0x1ff) << 9) | ((src2_enc & 0x1ff) << 18);
        self.emit2(w0, w1, format!("{mnem} v{vdst}, {desc}"));
    }

    fn emit_v_add_u32(&mut self, vdst: u8, src0_enc: u32, vsrc1: u8, desc: &str) {
        let (op, mnem) = if is_gfx11_plus(self.isa) {
            (0x25, "v_add_nc_u32")
        } else {
            (0x34, "v_add_u32")
        };
        self.emit_vop2(op, mnem, vdst, src0_enc, vsrc1, desc);
    }

    fn emit_v_add_f32(&mut self, vdst: u8, src0_enc: u32, vsrc1: u8, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x03 } else { 0x01 };
        self.emit_vop2(op, "v_add_f32", vdst, src0_enc, vsrc1, desc);
    }

    fn emit_v_sub_f32(&mut self, vdst: u8, src0_enc: u32, vsrc1: u8, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x04 } else { 0x02 };
        self.emit_vop2(op, "v_sub_f32", vdst, src0_enc, vsrc1, desc);
    }

    fn emit_v_mul_f32(&mut self, vdst: u8, src0_enc: u32, vsrc1: u8, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x08 } else { 0x05 };
        self.emit_vop2(op, "v_mul_f32", vdst, src0_enc, vsrc1, desc);
    }

    fn emit_sop2_lit(
        &mut self,
        op: u32,
        mnem: &str,
        sdst: u8,
        ssrc0: u8,
        literal: u32,
        desc: &str,
    ) {
        let w0 = 0x8000_0000
            | ((op & 0x7f) << 23)
            | (u32::from(sdst) << 16)
            | (0xFFu32 << 8)
            | u32::from(ssrc0);
        self.emit2(w0, literal, format!("{mnem} s{sdst}, {desc}"));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vop3b(
        &mut self,
        op: u32,
        mnem: &str,
        vdst: u8,
        sdst: u8,
        src0_enc: u32,
        src1_enc: u32,
        src2_enc: u32,
        desc: &str,
    ) {
        let base = if is_gfx11_plus(self.isa) {
            0xD400_0000
        } else {
            0xD000_0000
        };
        let w0 = base
            | ((op & 0x3ff) << 16)
            | (u32::from(sdst & 0x7f) << 8)
            | u32::from(vdst);
        let w1 = (src0_enc & 0x1ff) | ((src1_enc & 0x1ff) << 9) | ((src2_enc & 0x1ff) << 18);
        self.emit2(w0, w1, format!("{mnem} v{vdst}, vcc, {desc}"));
    }

    fn emit_v_add_co_u32(&mut self, vdst: u8, src0_enc: u32, src1_enc: u32, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x300 } else { 0x119 };
        self.emit_vop3b(op, "v_add_co_u32", vdst, 0x6A, src0_enc, src1_enc, 0, desc);
    }

    fn emit_v_add_co_ci_u32(&mut self, vdst: u8, src0_enc: u32, src1_enc: u32, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x120 } else { 0x11C };
        let s0 = if !is_gfx11_plus(self.isa) && is_scalar_or_lit(src0_enc) {
            self.emit_v_mov_b32(SCRATCH_V0, src0_enc, None, "gfx9_cbus_ci_s0");
            256 + u32::from(SCRATCH_V0)
        } else {
            src0_enc
        };
        self.emit_vop3b(
            op,
            "v_add_co_ci_u32",
            vdst,
            0x6A,
            s0,
            src1_enc,
            0x6A,
            desc,
        );
    }

    fn emit_exec_save_and_mask(&mut self, target_label: &str, negated: bool) {
        let gfx11 = is_gfx11_plus(self.isa);
        if self.isa.native_wave_size() == 32 {
            // s_mov_b32 s9, exec_lo (0x7E)
            self.emit_s_mov_b32(BRANCH_EXEC_SAVE_HI, 0x7E, false, "exec_lo");
            let (op, mnem) = if negated {
                (if gfx11 { 0x16 } else { 0x0C }, "s_and_b32")
            } else {
                (if gfx11 { 0x22 } else { 0x12 }, "s_andn2_b32")
            };
            let w0 = 0x8000_0000
                | (op << 23)
                | (0x7Eu32 << 16)
                | (0x6Au32 << 8)
                | 0x7Eu32;
            self.emit1(w0, format!("{mnem} exec_lo, exec_lo, vcc_lo"));
            let cbr_op = if gfx11 { 0xBFA5_0000 } else { 0xBF88_0000 };
            self.emit_s_branch("s_cbranch_execz", cbr_op, target_label);
        } else {
            // Wave64 CDNA (gfx942): s_mov_b64 s[8:9], exec (op=1, ssrc0=0x7E)
            let mov64 = 0xBE80_0100 | (u32::from(BRANCH_EXEC_SAVE_LO) << 16) | 0x7Eu32;
            self.emit1(
                mov64,
                format!(
                    "s_mov_b64 s[{BRANCH_EXEC_SAVE_LO}:{}], exec",
                    BRANCH_EXEC_SAVE_LO + 1
                ),
            );
            let (op, mnem) = if negated {
                (if gfx11 { 0x17 } else { 0x0D }, "s_and_b64")
            } else {
                (if gfx11 { 0x23 } else { 0x13 }, "s_andn2_b64")
            };
            let w0 = 0x8000_0000
                | (op << 23)
                | (0x7Eu32 << 16)
                | (0x6Au32 << 8)
                | 0x7Eu32;
            self.emit1(w0, format!("{mnem} exec, exec, vcc"));
            let cbr_op = if gfx11 { 0xBFA5_0000 } else { 0xBF88_0000 };
            self.emit_s_branch("s_cbranch_execz", cbr_op, target_label);
        }
        self.pending_exec_restores
            .insert(target_label.to_owned(), true);
    }

    fn maybe_emit_exec_restore(&mut self, label: &str) {
        if self.pending_exec_restores.remove(label).unwrap_or(false) {
            let gfx11 = is_gfx11_plus(self.isa);
            if self.isa.native_wave_size() == 32 {
                let op = if gfx11 { 0x18 } else { 0x0E };
                let w0 = 0x8000_0000
                    | (op << 23)
                    | (0x7Eu32 << 16)
                    | (u32::from(BRANCH_EXEC_SAVE_HI) << 8)
                    | 0x7Eu32;
                self.emit1(
                    w0,
                    format!("s_or_b32 exec_lo, exec_lo, s{BRANCH_EXEC_SAVE_HI}"),
                );
            } else {
                let op = if gfx11 { 0x19 } else { 0x0F };
                let w0 = 0x8000_0000
                    | (op << 23)
                    | (0x7Eu32 << 16)
                    | (u32::from(BRANCH_EXEC_SAVE_LO) << 8)
                    | 0x7Eu32;
                self.emit1(
                    w0,
                    format!(
                        "s_or_b64 exec, exec, s[{BRANCH_EXEC_SAVE_LO}:{}]",
                        BRANCH_EXEC_SAVE_LO + 1
                    ),
                );
            }
        }
    }

    fn emit_v_fma_f32(&mut self, vdst: u8, src0_enc: u32, src1_enc: u32, src2_enc: u32, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x213 } else { 0x1CB };
        self.emit_vop3(op, "v_fma_f32", vdst, src0_enc, src1_enc, src2_enc, desc);
    }

    fn emit_v_mul_lo_u32(&mut self, vdst: u8, src0_enc: u32, src1_enc: u32, desc: &str) {
        let op = if is_gfx11_plus(self.isa) { 0x32C } else { 0x285 };
        self.emit_vop3_2src(op, "v_mul_lo_u32", vdst, src0_enc, src1_enc, desc);
    }

    fn emit_v_cmp(&mut self, op: u32, mnem: &str, src0_enc: u32, vsrc1: u8, desc: &str) {
        let w0 = 0x7C00_0000 | ((op & 0xff) << 17) | (u32::from(vsrc1) << 9) | (src0_enc & 0x1ff);
        self.emit1(w0, format!("{mnem} vcc, {desc}"));
    }

    fn emit_global_load(&mut self, vdst: u8, vaddr: u8, offset: i64, width: MemWidth) {
        let gfx11 = is_gfx11_plus(self.isa);
        let saddr_off: u32 = if gfx11 { 0x7C } else { 0x7F };
        let (op, mnem) = match (gfx11, width) {
            (true, MemWidth::B16) => (0x12u32, "global_load_u16"),
            (false, MemWidth::B16) => (0x12u32, "global_load_ushort"),
            (true, MemWidth::B32) => (0x14u32, "global_load_b32"),
            (false, MemWidth::B32) => (0x14u32, "global_load_dword"),
            (true, MemWidth::B64) => (0x15u32, "global_load_b64"),
            (false, MemWidth::B64) => (0x15u32, "global_load_dwordx2"),
        };
        let dst_fmt = if width == MemWidth::B64 {
            format!("v[{vdst}:{}]", vdst + 1)
        } else {
            format!("v{vdst}")
        };
        if self.isa.is_gfx12_family() {
            let w0 = 0xEE00_0000 | (op << 14) | 0x7C;
            let w1 = u32::from(vdst);
            let w2 = (((offset as u32) & 0x00FF_FFFF) << 8) | u32::from(vaddr);
            self.emit3(
                w0,
                w1,
                w2,
                format!("{mnem} {dst_fmt}, v[{vaddr}:{}], off offset:{offset}", vaddr + 1),
            );
        } else {
            let seg = if gfx11 { 2 << 16 } else { 2 << 14 };
            let w0 = 0xDC00_0000 | (op << 18) | seg | ((offset as u32) & 0x1fff);
            let w1 = (u32::from(vdst) << 24) | (saddr_off << 16) | u32::from(vaddr);
            self.emit2(
                w0,
                w1,
                format!("{mnem} {dst_fmt}, v[{vaddr}:{}], off offset:{offset}", vaddr + 1),
            );
        }
        self.vm_dirty = true;
    }

    fn emit_global_store(&mut self, vaddr: u8, vdata: u8, offset: i64, width: MemWidth) {
        let gfx11 = is_gfx11_plus(self.isa);
        let saddr_off: u32 = if gfx11 { 0x7C } else { 0x7F };
        let (op, mnem) = match (gfx11, width) {
            (true, MemWidth::B16) => (0x19u32, "global_store_b16"),
            (false, MemWidth::B16) => (0x1Au32, "global_store_short"),
            (true, MemWidth::B32) => (0x1Au32, "global_store_b32"),
            (false, MemWidth::B32) => (0x1Cu32, "global_store_dword"),
            (true, MemWidth::B64) => (0x1Bu32, "global_store_b64"),
            (false, MemWidth::B64) => (0x1Du32, "global_store_dwordx2"),
        };
        let data_fmt = if width == MemWidth::B64 {
            format!("v[{vdata}:{}]", vdata + 1)
        } else {
            format!("v{vdata}")
        };
        if self.isa.is_gfx12_family() {
            let w0 = 0xEE00_0000 | (op << 14) | 0x7C;
            let w1 = u32::from(vdata) << 23;
            let w2 = (((offset as u32) & 0x00FF_FFFF) << 8) | u32::from(vaddr);
            self.emit3(
                w0,
                w1,
                w2,
                format!("{mnem} v[{vaddr}:{}], {data_fmt}, off offset:{offset}", vaddr + 1),
            );
        } else {
            let seg = if gfx11 { 2 << 16 } else { 2 << 14 };
            let w0 = 0xDC00_0000 | (op << 18) | seg | ((offset as u32) & 0x1fff);
            let w1 = (saddr_off << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
            self.emit2(
                w0,
                w1,
                format!("{mnem} v[{vaddr}:{}], {data_fmt}, off offset:{offset}", vaddr + 1),
            );
        }
        self.vm_dirty = true;
    }

    fn emit_ds_read(&mut self, vdst: u8, vaddr: u8, offset: i64, width: MemWidth) {
        let shift = if is_gfx11_plus(self.isa) { 18 } else { 17 };
        let (op, mnem) = if width == MemWidth::B16 {
            (0x3Cu32, "ds_read_u16")
        } else {
            (0x36u32, "ds_read_b32")
        };
        let w0 = 0xD800_0000 | (op << shift) | ((offset as u32) & 0xffff);
        let w1 = (u32::from(vdst) << 24) | u32::from(vaddr);
        self.emit2(
            w0,
            w1,
            format!("{mnem} v{vdst}, v{vaddr} offset:{offset}"),
        );
        self.lgkm_dirty = true;
    }

    fn emit_ds_write(&mut self, vaddr: u8, vdata: u8, offset: i64, width: MemWidth) {
        let shift = if is_gfx11_plus(self.isa) { 18 } else { 17 };
        let (op, mnem) = if width == MemWidth::B16 {
            (0x1Fu32, "ds_write_b16")
        } else {
            (0x0Du32, "ds_write_b32")
        };
        let w0 = 0xD800_0000 | (op << shift) | ((offset as u32) & 0xffff);
        let w1 = (u32::from(vdata) << 8) | u32::from(vaddr);
        self.emit2(
            w0,
            w1,
            format!("{mnem} v{vaddr}, v{vdata} offset:{offset}"),
        );
        self.lgkm_dirty = true;
    }

    fn resolve_fixups(&mut self) -> Result<(), CompileError> {
        for fx in &self.fixups {
            let target_dw = *self.labels.get(&fx.target_label).ok_or_else(|| {
                CompileError::LoweringError(format!(
                    "Tier 0 unresolved branch target '{}'",
                    fx.target_label
                ))
            })?;
            let rel = (target_dw as isize) - ((fx.dword_idx as isize) + 1);
            let simm16 = i16::try_from(rel).map_err(|_| {
                CompileError::LoweringError("Tier 0 branch offset exceeds i16".to_owned())
            })?;
            let patched = (self.dwords[fx.dword_idx] & 0xFFFF_0000) | u32::from(simm16 as u16);
            self.dwords[fx.dword_idx] = patched;
            if let Some(line) = self.lines.get_mut(fx.asm_line_idx) {
                line.words[0] = patched;
                line.text = format!("{} {} ; rel={rel:+}", fx.mnemonic, fx.target_label);
            }
        }
        Ok(())
    }

    fn finish(mut self, kernel_name: &str) -> Result<(Vec<u8>, String), CompileError> {
        self.resolve_fixups()?;
        let mut code = Vec::with_capacity(self.dwords.len() * 4);
        for dw in &self.dwords {
            code.extend_from_slice(&dw.to_le_bytes());
        }
        let mut disasm = String::with_capacity(2048);
        let _ = writeln!(disasm, "; --- kernel @{kernel_name} ({}) ---", self.isa);
        for line in &self.lines {
            if line.words.is_empty() {
                let _ = writeln!(disasm, "  {}", line.text);
            } else if line.words.len() == 1 {
                let _ = writeln!(
                    disasm,
                    "  0x{:04x}: {:08X}           {}",
                    line.byte_offset, line.words[0], line.text
                );
            } else if line.words.len() == 2 {
                let _ = writeln!(
                    disasm,
                    "  0x{:04x}: {:08X} {:08X}  {}",
                    line.byte_offset, line.words[0], line.words[1], line.text
                );
            } else {
                let _ = writeln!(
                    disasm,
                    "  0x{:04x}: {:08X} {:08X} {:08X}  {}",
                    line.byte_offset, line.words[0], line.words[1], line.words[2], line.text
                );
            }
        }
        Ok((code, disasm))
    }
}

/// Compiles an entire [`IrModule`] directly to native AMDGPU machine code using Tier 0 (no LLVM).
pub fn compile_tier0_native(
    ir: &IrModule,
    target: IsaTarget,
) -> Result<NativeModuleCode, CompileError> {
    let mut kernels = Vec::with_capacity(ir.kernels.len());
    let mut combined_text = Vec::new();
    let mut combined_rodata = Vec::new();
    let mut full_disasm = String::new();

    for kernel in &ir.kernels {
        let alloc = allocate_registers(kernel, target)?;
        let (machine_code, disasm) = emit_kernel_native(kernel, &alloc, target)?;

        // Align kernel entry offset to 256 bytes (`COMPUTE_PGM_LO` [47:8] hardware alignment)
        while (combined_text.len() % 256) != 0 {
            combined_text.push(0);
        }
        let text_entry_off = combined_text.len() as i64;
        combined_text.extend_from_slice(&machine_code);

        // Build 64-byte AMDHSA hardware kernel descriptor referencing this entry
        let desc = AmdhsaKernelDescriptor::new(
            target,
            alloc.vgpr_count,
            alloc.sgpr_count,
            kernel.shared_bytes,
            kernel.metadata.kernarg_segment_size,
            text_entry_off,
        );
        combined_rodata.extend_from_slice(&desc.to_bytes());

        let summary = RegAllocSummary {
            kernel_name: kernel.name.clone(),
            sgpr_count: alloc.sgpr_count,
            vgpr_count: alloc.vgpr_count,
            uniform_ir_regs: alloc.uniform_ir_regs,
            divergent_ir_regs: alloc.divergent_ir_regs,
            code_bytes: machine_code.len(),
            estimated_waves_per_simd: alloc.estimated_waves_per_simd,
        };

        full_disasm.push_str(&disasm);
        kernels.push(NativeKernelCode {
            name: kernel.name.clone(),
            machine_code,
            descriptor: desc,
            disasm,
            summary,
        });
    }

    Ok(NativeModuleCode {
        kernels,
        combined_text,
        combined_rodata,
        full_disasm,
    })
}

// AQL grid_size stores total work-items; PTX %nctaid needs the block count.
// The workgroup size is a nonzero u16, validated by Context before dispatch.
// Restore one dividend bit at a time, retaining the borrow bits in s15;
// their complement is the exact unsigned quotient for any u32 grid size.
fn emit_nctaid_quotient(e: &mut Emitter, axis: usize, loop_label: &str) {
    let grid_offset = 12 + (axis as u32) * 4;
    let workgroup_offset = if axis == 2 { 8 } else { 4 };
    e.emit_s_load(SCRATCH_S0, 0, grid_offset, false);
    e.emit_s_load(SCRATCH_S1, 0, workgroup_offset, false);
    e.emit_waitcnt_lgkm();
    if axis == 1 {
        let lshr_op = if is_gfx11_plus(e.isa) {
            0x0A
        } else if e.isa == IsaTarget::Gfx1030 {
            0x20
        } else {
            0x1E
        };
        e.emit_sop2(
            lshr_op,
            "s_lshr_b32",
            SCRATCH_S1,
            SCRATCH_S1,
            128 + 16,
            "s13, 16 ; workgroup_size_y",
        );
    } else {
        let and_op = if is_gfx11_plus(e.isa) {
            0x16
        } else if e.isa == IsaTarget::Gfx1030 {
            0x0E
        } else {
            0x0C
        };
        e.emit_sop2_lit(
            and_op,
            "s_and_b32",
            SCRATCH_S1,
            SCRATCH_S1,
            0xFFFF,
            "s13, 0xffff ; workgroup_size_xz",
        );
    }
    e.emit_s_mov_b32(SCRATCH_S2, 0, true, "0 ; remainder");
    e.emit_s_mov_b32(SCRATCH_S3, 0, true, "0 ; borrow bits");
    e.emit_s_mov_b32(NCTAID_LOOP_SGPR, 31, true, "31 ; 32 quotient bits");
    e.record_label(loop_label);
    e.emit_sop2(
        0x00,
        "s_add_u32",
        SCRATCH_S0,
        SCRATCH_S0,
        SCRATCH_S0,
        "s12, s12 ; shift dividend",
    );
    e.emit_sop2(
        0x04,
        "s_addc_u32",
        SCRATCH_S2,
        SCRATCH_S2,
        SCRATCH_S2,
        "s14, s14 ; shift in dividend bit",
    );
    e.emit_sop2(
        0x01,
        "s_sub_u32",
        SCRATCH_S2,
        SCRATCH_S2,
        SCRATCH_S1,
        "s14, s13 ; trial subtract",
    );
    let cselect_op = if is_gfx11_plus(e.isa) { 0x30 } else { 0x0A };
    e.emit_sop2(
        cselect_op,
        "s_cselect_b32",
        NCTAID_RESTORE_SGPR,
        SCRATCH_S1,
        128,
        "s13, 0 ; restore divisor on borrow",
    );
    e.emit_sop2(
        0x04,
        "s_addc_u32",
        SCRATCH_S3,
        SCRATCH_S3,
        SCRATCH_S3,
        "s15, s15 ; append borrow bit",
    );
    e.emit_sop2(
        0x00,
        "s_add_u32",
        SCRATCH_S2,
        SCRATCH_S2,
        NCTAID_RESTORE_SGPR,
        "s14, s7 ; restore remainder",
    );
    e.emit_sop2(
        0x01,
        "s_sub_u32",
        NCTAID_LOOP_SGPR,
        NCTAID_LOOP_SGPR,
        129,
        "s19, 1 ; loop counter",
    );
    let branch_op = if is_gfx11_plus(e.isa) {
        0xBFA1_0000
    } else {
        0xBF84_0000
    };
    e.emit_s_branch("s_cbranch_scc0", branch_op, loop_label);
    let xor_op = if is_gfx11_plus(e.isa) {
        0x1A
    } else if e.isa == IsaTarget::Gfx1030 {
        0x12
    } else {
        0x10
    };
    let result = NCTAID_BASE_SGPR + axis as u8;
    e.emit_sop2(
        xor_op,
        "s_xor_b32",
        result,
        SCRATCH_S3,
        0xC1,
        &format!("s15, -1 ; nctaid.{}", ["x", "y", "z"][axis]),
    );
}

fn emit_kernel_native(
    kernel: &IrKernel,
    alloc: &KernelAllocation,
    isa: IsaTarget,
) -> Result<(Vec<u8>, String), CompileError> {
    let mut e = Emitter::new(isa);
    let (uses_x, uses_yz, nctaid_axes) = kernel_special_usage(kernel);
    for (axis, used) in nctaid_axes.into_iter().enumerate() {
        if used {
            let mut loop_label = format!("__amda_nctaid_div_{axis}");
            while kernel
                .insts
                .iter()
                .any(|inst| matches!(&inst.op, IrOp::Label(name) if name == &loop_label))
            {
                loop_label.push('_');
            }
            emit_nctaid_quotient(&mut e, axis, &loop_label);
        }
    }

    // On CDNA2/3 (`gfx90a`/`gfx942`) and RDNA3/4 (`gfx11xx`/`gfx12xx`), hardware packs
    // `(tid.z << 20) | (tid.y << 10) | tid.x` into `v0`. Extract `v2`/`v1` when 2D/3D IDs are used,
    // and always mask `v0` to `[9:0]` when `tid.x` is used so 2D/3D launches never pollute 1D `tid.x`.
    if has_packed_tid(isa) {
        let bfe_op = if is_gfx11_plus(isa) { 0x210 } else { 0x1C8 };
        if uses_yz {
            e.emit_vop3(bfe_op, "v_bfe_u32", 2, 256, 128 + 20, 128 + 10, "v0, 20, 10 ; tid.z");
            e.emit_vop3(bfe_op, "v_bfe_u32", 1, 256, 128 + 10, 128 + 10, "v0, 10, 10 ; tid.y");
            e.emit_vop3(bfe_op, "v_bfe_u32", 0, 256, 128, 128 + 10, "v0, 0, 10 ; tid.x");
        } else if uses_x {
            e.emit_vop3(bfe_op, "v_bfe_u32", 0, 256, 128, 128 + 10, "v0, 0, 10 ; tid.x");
        }
    }

    for (inst_idx, inst) in kernel.insts.iter().enumerate() {
        emit_ir_inst(&mut e, kernel, alloc, inst_idx, inst)?;
    }

    let ends_with_unpredicated_return = matches!(
        kernel.insts.last(),
        Some(last) if matches!(last.op, IrOp::Return) && last.pred.is_none()
    );
    if !ends_with_unpredicated_return {
        e.emit_s_endpgm();
    }

    e.finish(&kernel.name)
}


fn emit_ir_inst(
    e: &mut Emitter,
    kernel: &IrKernel,
    alloc: &KernelAllocation,
    inst_idx: usize,
    inst: &IrInst,
) -> Result<(), CompileError> {
    if matches!(inst.op, IrOp::Label(_)) {
        return emit_ir_inst_body(e, kernel, alloc, inst);
    }

    // Flush outstanding VMEM and LGKM counters OUTSIDE any predicated skip/mask wrapper so a
    // runtime-skipped predicated instruction never leaves `vm_dirty`/`lgkm_dirty` cleared prematurely.
    if inst.pred.is_some() {
        e.emit_waitcnt_all();
    }

    if matches!(inst.op, IrOp::Branch(_)) {
        return emit_ir_inst_body(e, kernel, alloc, inst);
    }

    let Some(pg) = inst.pred else {
        return emit_ir_inst_body(e, kernel, alloc, inst);
    };

    e.emit_restore_vcc_from_pred(alloc, pg.reg);
    let pred_div = alloc
        .divergence
        .get(pg.reg as usize)
        .copied()
        .unwrap_or(Divergence::Uniform);
    let gfx11 = is_gfx11_plus(e.isa);
    let skip_lbl = format!("__amda_pred_skip_{inst_idx}");

    if pred_div == Divergence::Uniform {
        if pg.negated {
            let op = if gfx11 { 0xBFA4_0000 } else { 0xBF87_0000 };
            e.emit_s_branch("s_cbranch_vccnz", op, &skip_lbl);
        } else {
            let op = if gfx11 { 0xBFA3_0000 } else { 0xBF86_0000 };
            e.emit_s_branch("s_cbranch_vccz", op, &skip_lbl);
        }
        emit_ir_inst_body(e, kernel, alloc, inst)?;
        e.emit_waitcnt_vm();
        e.emit_waitcnt_lgkm();
        e.record_label(&skip_lbl);
        return Ok(());
    }

    if matches!(inst.op, IrOp::Return) {
        if e.isa.native_wave_size() == 32 {
            let (op, mnem) = if pg.negated {
                (if gfx11 { 0x16 } else { 0x0C }, "s_and_b32")
            } else {
                (if gfx11 { 0x22 } else { 0x12 }, "s_andn2_b32")
            };
            let w0 = 0x8000_0000 | (op << 23) | (0x7Eu32 << 16) | (0x6Au32 << 8) | 0x7Eu32;
            e.emit1(w0, format!("{mnem} exec_lo, exec_lo, vcc_lo"));
        } else {
            let (op, mnem) = if pg.negated {
                (if gfx11 { 0x17 } else { 0x0D }, "s_and_b64")
            } else {
                (if gfx11 { 0x23 } else { 0x13 }, "s_andn2_b64")
            };
            let w0 = 0x8000_0000 | (op << 23) | (0x7Eu32 << 16) | (0x6Au32 << 8) | 0x7Eu32;
            e.emit1(w0, format!("{mnem} exec, exec, vcc"));
        }
        let execnz_op = if gfx11 { 0xBFA6_0000 } else { 0xBF89_0000 };
        e.emit_s_branch("s_cbranch_execnz", execnz_op, &skip_lbl);
        e.emit_s_endpgm();
        e.record_label(&skip_lbl);
        return Ok(());
    }

    if e.isa.native_wave_size() == 32 {
        e.emit_s_mov_b32(PRED_EXEC_SAVE_LO, 0x7E, false, "exec_lo");
        let (op, mnem) = if pg.negated {
            (if gfx11 { 0x22 } else { 0x12 }, "s_andn2_b32")
        } else {
            (if gfx11 { 0x16 } else { 0x0C }, "s_and_b32")
        };
        let w0 = 0x8000_0000 | (op << 23) | (0x7Eu32 << 16) | (0x6Au32 << 8) | 0x7Eu32;
        e.emit1(w0, format!("{mnem} exec_lo, exec_lo, vcc_lo"));
    } else {
        let save64 = 0xBE80_0100 | (u32::from(PRED_EXEC_SAVE_LO) << 16) | 0x7Eu32;
        e.emit1(
            save64,
            format!(
                "s_mov_b64 s[{PRED_EXEC_SAVE_LO}:{}], exec",
                PRED_EXEC_SAVE_LO + 1
            ),
        );
        let (op, mnem) = if pg.negated {
            (if gfx11 { 0x23 } else { 0x13 }, "s_andn2_b64")
        } else {
            (if gfx11 { 0x17 } else { 0x0D }, "s_and_b64")
        };
        let w0 = 0x8000_0000 | (op << 23) | (0x7Eu32 << 16) | (0x6Au32 << 8) | 0x7Eu32;
        e.emit1(w0, format!("{mnem} exec, exec, vcc"));
    }

    let execz_op = if gfx11 { 0xBFA5_0000 } else { 0xBF88_0000 };
    e.emit_s_branch("s_cbranch_execz", execz_op, &skip_lbl);
    emit_ir_inst_body(e, kernel, alloc, inst)?;
    e.emit_waitcnt_vm();
    e.emit_waitcnt_lgkm();
    e.record_label(&skip_lbl);

    if e.isa.native_wave_size() == 32 {
        let sop1_op = if e.isa == IsaTarget::Gfx1030 {
            0x0300u32
        } else {
            0x0000u32
        };
        let restore32 =
            0xBE80_0000 | sop1_op | (0x7Eu32 << 16) | u32::from(PRED_EXEC_SAVE_LO);
        e.emit1(
            restore32,
            format!("s_mov_b32 exec_lo, s{PRED_EXEC_SAVE_LO}"),
        );
    } else {
        let restore64 = 0xBE80_0100 | (0x7Eu32 << 16) | u32::from(PRED_EXEC_SAVE_LO);
        e.emit1(
            restore64,
            format!(
                "s_mov_b64 exec, s[{PRED_EXEC_SAVE_LO}:{}]",
                PRED_EXEC_SAVE_LO + 1
            ),
        );
    }
    Ok(())
}

fn emit_ir_inst_body(
    e: &mut Emitter,
    kernel: &IrKernel,
    alloc: &KernelAllocation,
    inst: &IrInst,
) -> Result<(), CompileError> {
    match &inst.op {
        IrOp::Label(lbl) => {
            e.record_label(lbl);
            e.maybe_emit_exec_restore(lbl);
        }
        IrOp::LoadParam {
            dst,
            ty,
            param_idx,
            offset,
        } => {
            let param = kernel
                .params
                .get(*param_idx as usize)
                .ok_or_else(|| CompileError::LoweringError("param index out of bounds".to_owned()))?;
            let byte_off = param.offset + *offset;
            let phys = alloc.reg_map[*dst as usize];
            let is_64 = matches!(ty, IrType::U64 | IrType::I64 | IrType::F64);
            match phys {
                PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => {
                    // AMDHSA hardware loads DISPATCH_PTR into s[0:1] and KERNARG_SEGMENT_PTR into s[2:3].
                    e.emit_s_load(s, 2, byte_off, is_64);
                }
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => {
                    e.emit_s_load(SCRATCH_S0, 2, byte_off, is_64);
                    e.emit_waitcnt_lgkm();
                    e.emit_v_mov_b32(v, u32::from(SCRATCH_S0), None, &format!("s{SCRATCH_S0}"));
                    if is_64 {
                        e.emit_v_mov_b32(
                            v + 1,
                            u32::from(SCRATCH_S1),
                            None,
                            &format!("s{SCRATCH_S1}"),
                        );
                    }
                }
                PhysReg::Vcc => {}
            }
        }
        IrOp::CvtaToGlobal { dst, src } | IrOp::CvtaToShared { dst, src } => {
            e.emit_waitcnt_all();
            emit_mov_value(e, alloc, kernel.wave_mode, *dst, IrType::U64, src);
        }
        IrOp::Mov { dst, ty, src } => {
            e.emit_waitcnt_all();
            if *ty == IrType::Pred {
                let s = alloc.reg_map[*dst as usize].base_idx();
                let gfx11 = is_gfx11_plus(e.isa);
                match src {
                    IrOperand::Reg(sr) => {
                        let ss = alloc.reg_map[*sr as usize].base_idx();
                        if inst.pred.is_some() {
                            e.emit_merge_pred_with_exec(s, ss);
                        } else if e.isa.native_wave_size() == 32 {
                            e.emit_s_mov_b32(s, u32::from(ss), false, &format!("s{ss}"));
                        } else {
                            let w0 = 0xBE80_0100 | (u32::from(s) << 16) | u32::from(ss);
                            e.emit1(w0, format!("s_mov_b64 s[{s}:{}], s[{ss}:{}]", s + 1, ss + 1));
                        }
                    }
                    IrOperand::ImmU64(0) | IrOperand::ImmI64(0) => {
                        if e.isa.native_wave_size() == 32 {
                            if inst.pred.is_some() {
                                let op = if gfx11 { 0x22 } else { 0x12 };
                                e.emit_sop2(
                                    op,
                                    "s_andn2_b32",
                                    s,
                                    s,
                                    0x7E,
                                    &format!("s{s}, exec_lo"),
                                );
                            } else {
                                e.emit_s_mov_b32(s, 0, true, "0");
                            }
                        } else if inst.pred.is_some() {
                            let op = if gfx11 { 0x23 } else { 0x13 };
                            let w0 = 0x8000_0000
                                | (op << 23)
                                | (u32::from(s) << 16)
                                | (0x7Eu32 << 8)
                                | u32::from(s);
                            e.emit1(w0, format!("s_andn2_b64 s[{s}:{}], s[{s}:{}], exec", s + 1, s + 1));
                        } else {
                            let w0 = 0xBE80_0180 | (u32::from(s) << 16);
                            e.emit1(w0, format!("s_mov_b64 s[{s}:{}], 0", s + 1));
                        }
                    }
                    _ => {
                        if e.isa.native_wave_size() == 32 {
                            if inst.pred.is_some() {
                                let op = if gfx11 { 0x18 } else { 0x0E };
                                e.emit_sop2(
                                    op,
                                    "s_or_b32",
                                    s,
                                    s,
                                    0x7E,
                                    &format!("s{s}, exec_lo"),
                                );
                            } else {
                                e.emit_s_mov_b32(s, 0x7E, false, "exec_lo");
                            }
                        } else if inst.pred.is_some() {
                            let op = if gfx11 { 0x19 } else { 0x0F };
                            let w0 = 0x8000_0000
                                | (op << 23)
                                | (u32::from(s) << 16)
                                | (0x7Eu32 << 8)
                                | u32::from(s);
                            e.emit1(w0, format!("s_or_b64 s[{s}:{}], s[{s}:{}], exec", s + 1, s + 1));
                        } else {
                            let w0 = 0xBE80_017E | (u32::from(s) << 16);
                            e.emit1(w0, format!("s_mov_b64 s[{s}:{}], exec", s + 1));
                        }
                    }
                }
                return Ok(());
            }

            emit_mov_value(e, alloc, kernel.wave_mode, *dst, *ty, src);
        }
        IrOp::Cvt {
            dst,
            dst_ty,
            src_ty,
            src,
        } => {
            e.emit_waitcnt_all();
            emit_cvt_op(e, alloc, kernel.wave_mode, *dst, *dst_ty, *src_ty, src);
        }
        IrOp::Neg { dst, ty, src } | IrOp::Abs { dst, ty, src } => {
            e.emit_waitcnt_all();
            let dst_reg = alloc.reg_map[*dst as usize];
            let is_neg = matches!(inst.op, IrOp::Neg { .. });
            let is_float = matches!(ty, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16);
            let gfx11 = is_gfx11_plus(e.isa);
            let vsrc = ensure_vgpr_with_scratch(e, alloc, kernel.wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let (vdst, readfirst_sdst) = match dst_reg {
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => (v, None),
                PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => (SCRATCH_V0, Some(s)),
                PhysReg::Vcc => return Ok(()),
            };

            match (is_neg, is_float) {
                (true, true) => {
                    e.emit_s_mov_b32(SCRATCH_S0, 0x8000_0000, true, "0x80000000");
                    let opc = if gfx11 { 0x1D } else { 0x15 };
                    e.emit_vop2(
                        opc,
                        "v_xor_b32",
                        vdst,
                        u32::from(SCRATCH_S0),
                        vsrc,
                        &format!("s{SCRATCH_S0}, v{vsrc}"),
                    );
                }
                (false, true) => {
                    e.emit_s_mov_b32(SCRATCH_S0, 0x7FFF_FFFF, true, "0x7fffffff");
                    let opc = if gfx11 { 0x1B } else { 0x13 };
                    e.emit_vop2(
                        opc,
                        "v_and_b32",
                        vdst,
                        u32::from(SCRATCH_S0),
                        vsrc,
                        &format!("s{SCRATCH_S0}, v{vsrc}"),
                    );
                }
                (true, false) => {
                    let (opc, mnem) = if gfx11 || e.isa == IsaTarget::Gfx1030 {
                        (0x26, "v_sub_nc_u32")
                    } else {
                        (0x35, "v_sub_u32")
                    };
                    e.emit_vop2(opc, mnem, vdst, 128, vsrc, &format!("0, v{vsrc}"));
                }
                (false, false) => {
                    let (sub_opc, sub_mnem) = if gfx11 || e.isa == IsaTarget::Gfx1030 {
                        (0x26, "v_sub_nc_u32")
                    } else {
                        (0x35, "v_sub_u32")
                    };
                    e.emit_vop2(
                        sub_opc,
                        sub_mnem,
                        SCRATCH_V1,
                        128,
                        vsrc,
                        &format!("0, v{vsrc}"),
                    );
                    let max_opc = if gfx11 { 0x12 } else { 0x0D };
                    e.emit_vop2(
                        max_opc,
                        "v_max_i32",
                        vdst,
                        256 + u32::from(vsrc),
                        SCRATCH_V1,
                        &format!("v{vsrc}, v{SCRATCH_V1}"),
                    );
                }
            }

            if let Some(sdst) = readfirst_sdst {
                e.emit_v_readfirstlane_b32(sdst, vdst);
            }
        }
        IrOp::Bin {
            op,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            e.emit_waitcnt_all();
            let dst_reg = alloc.reg_map[*dst as usize];
            let is_signed = matches!(ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
            let gfx11 = is_gfx11_plus(e.isa);

            // Reversed vector shifts (`v_lshlrev_b{32,64}`, `v_lshrrev_b{32,64}`, `v_ashrrev_i{32,64}`) compute
            // `vdst = vsrc1 << (src0 & mask)` -> put shift amount (`rhs`) in `src0` and value (`lhs`) in `vsrc1`!
            if matches!(op, BinOp::Shl | BinOp::Shr)
                && matches!(dst_reg, PhysReg::Vgpr(_) | PhysReg::VgprPair(_))
            {
                let (r_enc, r_lit, r_desc) = load_operand_into_src0_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    rhs,
                    false,
                    SCRATCH_S0,
                    SCRATCH_V2,
                );
                let shift_src0 = if let Some(rl) = r_lit {
                    e.emit_s_mov_b32(SCRATCH_S0, rl, true, &r_desc);
                    u32::from(SCRATCH_S0)
                } else {
                    r_enc
                };
                match dst_reg {
                    PhysReg::Vgpr(vdst) => {
                        let val_vsrc1 = ensure_vgpr_with_scratch(
                            e,
                            alloc,
                            kernel.wave_mode,
                            lhs,
                            SCRATCH_S1,
                            SCRATCH_V0,
                        );
                        let (opc, mnem) = match (*op, is_signed) {
                            (BinOp::Shl, _) => (if gfx11 { 0x18 } else { 0x12 }, "v_lshlrev_b32"),
                            (BinOp::Shr, true) => {
                                (if gfx11 { 0x1A } else { 0x11 }, "v_ashrrev_i32")
                            }
                            (BinOp::Shr, false) => {
                                (if gfx11 { 0x19 } else { 0x10 }, "v_lshrrev_b32")
                            }
                            _ => unreachable!(),
                        };
                        e.emit_vop2(
                            opc,
                            mnem,
                            vdst,
                            shift_src0,
                            val_vsrc1,
                            &format!("{r_desc}, v{val_vsrc1}"),
                        );
                    }
                    PhysReg::VgprPair(vdst) => {
                        let (l_lo, l_lo_lit, l_lo_desc) = load_operand_into_src0_with_scratch(
                            e,
                            alloc,
                            kernel.wave_mode,
                            lhs,
                            false,
                            SCRATCH_S1,
                            SCRATCH_V0,
                        );
                        if l_lo != 256 + u32::from(SCRATCH_V0) || l_lo_lit.is_some() {
                            e.emit_v_mov_b32(SCRATCH_V0, l_lo, l_lo_lit, &l_lo_desc);
                        }
                        let l_hi = resolve_src0_hi(alloc, lhs);
                        e.emit_v_mov_b32(SCRATCH_V1, l_hi.0, l_hi.1, &l_hi.2);
                        let (opc, mnem) = match (*op, is_signed) {
                            (BinOp::Shl, _) => {
                                if e.isa.is_gfx12_family() {
                                    (0x11F, "v_lshlrev_b64")
                                } else if gfx11 {
                                    (0x33C, "v_lshlrev_b64")
                                } else if e.isa == IsaTarget::Gfx1030 {
                                    (0x2FF, "v_lshlrev_b64")
                                } else {
                                    (0x28F, "v_lshlrev_b64")
                                }
                            }
                            (BinOp::Shr, true) => {
                                if gfx11 {
                                    (0x33E, "v_ashrrev_i64")
                                } else if e.isa == IsaTarget::Gfx1030 {
                                    (0x301, "v_ashrrev_i64")
                                } else {
                                    (0x291, "v_ashrrev_i64")
                                }
                            }
                            (BinOp::Shr, false) => {
                                if gfx11 {
                                    (0x33D, "v_lshrrev_b64")
                                } else if e.isa == IsaTarget::Gfx1030 {
                                    (0x300, "v_lshrrev_b64")
                                } else {
                                    (0x290, "v_lshrrev_b64")
                                }
                            }
                            _ => unreachable!(),
                        };
                        e.emit_vop3_2src(
                            opc,
                            mnem,
                            vdst,
                            shift_src0,
                            256 + u32::from(SCRATCH_V0),
                            &format!("{r_desc}, v[{SCRATCH_V0}:{SCRATCH_V1}]"),
                        );
                    }
                    _ => unreachable!(),
                }
                return Ok(());
            }

            let (l_enc, l_lit, l_desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                lhs,
                false,
                SCRATCH_S0,
                SCRATCH_V2,
            );
            if let Some(l) = l_lit {
                e.emit_s_mov_b32(SCRATCH_S0, l, true, &l_desc);
            }
            let src0 = if l_lit.is_some() {
                u32::from(SCRATCH_S0)
            } else {
                l_enc
            };

            match dst_reg {
                PhysReg::Sgpr(sdst) | PhysReg::SgprPair(sdst)
                    if matches!(ty, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16) =>
                {
                    let vsrc1 = ensure_vgpr_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        rhs,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    );
                    let desc = format!("{l_desc}, v{vsrc1}");
                    match op {
                        BinOp::Add => e.emit_v_add_f32(SCRATCH_V0, src0, vsrc1, &desc),
                        BinOp::Sub => e.emit_v_sub_f32(SCRATCH_V0, src0, vsrc1, &desc),
                        BinOp::Mul | BinOp::MulWide => {
                            e.emit_v_mul_f32(SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::Div | BinOp::Rem => {
                            let rcp_op = if gfx11 { 0x2A } else { 0x22 };
                            e.emit_vop1(
                                rcp_op,
                                "v_rcp_f32",
                                SCRATCH_V1,
                                256 + u32::from(vsrc1),
                                &format!("v{vsrc1}"),
                            );
                            e.emit_v_mul_f32(
                                SCRATCH_V0,
                                src0,
                                SCRATCH_V1,
                                &format!("{l_desc}, v{SCRATCH_V1}"),
                            );
                        }
                        BinOp::Min => {
                            let opc = if gfx11 { 0x0F } else { 0x0A };
                            e.emit_vop2(opc, "v_min_f32", SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::Max => {
                            let opc = if gfx11 { 0x10 } else { 0x0B };
                            e.emit_vop2(opc, "v_max_f32", SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::And => {
                            let opc = if gfx11 { 0x1B } else { 0x13 };
                            e.emit_vop2(opc, "v_and_b32", SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::Or => {
                            let opc = if gfx11 { 0x1C } else { 0x14 };
                            e.emit_vop2(opc, "v_or_b32", SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::Xor => {
                            let opc = if gfx11 { 0x1D } else { 0x15 };
                            e.emit_vop2(opc, "v_xor_b32", SCRATCH_V0, src0, vsrc1, &desc);
                        }
                        BinOp::Shl => {
                            let lv = ensure_vgpr_with_scratch(
                                e,
                                alloc,
                                kernel.wave_mode,
                                lhs,
                                SCRATCH_S0,
                                SCRATCH_V1,
                            );
                            let opc = if gfx11 { 0x18 } else { 0x12 };
                            e.emit_vop2(
                                opc,
                                "v_lshlrev_b32",
                                SCRATCH_V0,
                                256 + u32::from(vsrc1),
                                lv,
                                &format!("v{vsrc1}, v{lv}"),
                            );
                        }
                        BinOp::Shr => {
                            let lv = ensure_vgpr_with_scratch(
                                e,
                                alloc,
                                kernel.wave_mode,
                                lhs,
                                SCRATCH_S0,
                                SCRATCH_V1,
                            );
                            let opc = if gfx11 { 0x19 } else { 0x10 };
                            e.emit_vop2(
                                opc,
                                "v_lshrrev_b32",
                                SCRATCH_V0,
                                256 + u32::from(vsrc1),
                                lv,
                                &format!("v{vsrc1}, v{lv}"),
                            );
                        }
                    }
                    e.emit_v_readfirstlane_b32(sdst, SCRATCH_V0);
                }
                PhysReg::Sgpr(sdst) | PhysReg::SgprPair(sdst) => {
                    let s0 = if src0 >= 256 {
                        e.emit_v_readfirstlane_b32(SCRATCH_S0, (src0 - 256) as u8);
                        SCRATCH_S0
                    } else {
                        (src0 & 0xff) as u8
                    };
                    let s1 = match rhs {
                        IrOperand::Reg(r) => alloc.reg_map[*r as usize].base_idx(),
                        _ => {
                            let (r_enc, r_lit, r_desc) = load_operand_into_src0_with_scratch(
                                e,
                                alloc,
                                kernel.wave_mode,
                                rhs,
                                false,
                                SCRATCH_S1,
                                SCRATCH_V3,
                            );
                            if let Some(rl) = r_lit {
                                e.emit_s_mov_b32(SCRATCH_S1, rl, true, &r_desc);
                            } else if r_enc >= 256 {
                                e.emit_v_readfirstlane_b32(SCRATCH_S1, (r_enc - 256) as u8);
                            } else {
                                e.emit_s_mov_b32(SCRATCH_S1, r_enc, false, &r_desc);
                            }
                            SCRATCH_S1
                        }
                    };
                    if matches!(dst_reg, PhysReg::SgprPair(_)) && *op == BinOp::Add {
                        let l_hi = resolve_src0_hi(alloc, lhs);
                        let r_hi = resolve_src0_hi(alloc, rhs);
                        let s0_hi = materialize_hi_in_sgpr(e, l_hi, SCRATCH_S2);
                        let s1_hi = materialize_hi_in_sgpr(e, r_hi, SCRATCH_S3);
                        e.emit_sop2(0x00, "s_add_u32", sdst, s0, s1, &format!("s{s0}, s{s1}"));
                        e.emit_sop2(
                            0x04,
                            "s_addc_u32",
                            sdst + 1,
                            s0_hi,
                            s1_hi,
                            &format!("s{s0_hi}, s{s1_hi}"),
                        );
                        return Ok(());
                    }
                    if matches!(dst_reg, PhysReg::SgprPair(_)) && *op == BinOp::MulWide {
                        let mul_lo_op = if gfx11 { 0x2C } else { 0x24 };
                        let (mul_hi_op, mul_hi_mnem) = match (gfx11, is_signed) {
                            (true, true) => (0x2E, "s_mul_hi_i32"),
                            (true, false) => (0x2D, "s_mul_hi_u32"),
                            (false, true) => (0x2D, "s_mul_hi_i32"),
                            (false, false) => (0x2C, "s_mul_hi_u32"),
                        };
                        e.emit_sop2(
                            mul_hi_op,
                            mul_hi_mnem,
                            SCRATCH_S2,
                            s0,
                            s1,
                            &format!("s{s0}, s{s1}"),
                        );
                        e.emit_sop2(mul_lo_op, "s_mul_i32", sdst, s0, s1, &format!("s{s0}, s{s1}"));
                        e.emit_s_mov_b32(
                            sdst + 1,
                            u32::from(SCRATCH_S2),
                            false,
                            &format!("s{SCRATCH_S2}"),
                        );
                        return Ok(());
                    }
                    if matches!(dst_reg, PhysReg::SgprPair(_)) && *op == BinOp::Mul {
                        let mul_lo_op = if gfx11 { 0x2C } else { 0x24 };
                        let mul_hi_op = if gfx11 { 0x2D } else { 0x2C };
                        let l_hi = resolve_src0_hi(alloc, lhs);
                        let r_hi = resolve_src0_hi(alloc, rhs);
                        let s0_hi = materialize_hi_in_sgpr(e, l_hi, SCRATCH_S2);
                        let s1_hi = materialize_hi_in_sgpr(e, r_hi, SCRATCH_S3);
                        e.emit_sop2(
                            mul_lo_op,
                            "s_mul_i32",
                            SCRATCH_S2,
                            s0_hi,
                            s1,
                            &format!("s{s0_hi}, s{s1}"),
                        );
                        e.emit_sop2(
                            mul_lo_op,
                            "s_mul_i32",
                            SCRATCH_S3,
                            s0,
                            s1_hi,
                            &format!("s{s0}, s{s1_hi}"),
                        );
                        e.emit_sop2(
                            0x00,
                            "s_add_u32",
                            SCRATCH_S2,
                            SCRATCH_S2,
                            SCRATCH_S3,
                            &format!("s{SCRATCH_S2}, s{SCRATCH_S3}"),
                        );
                        e.emit_sop2(
                            mul_hi_op,
                            "s_mul_hi_u32",
                            SCRATCH_S3,
                            s0,
                            s1,
                            &format!("s{s0}, s{s1}"),
                        );
                        e.emit_sop2(
                            0x00,
                            "s_add_u32",
                            SCRATCH_S2,
                            SCRATCH_S3,
                            SCRATCH_S2,
                            &format!("s{SCRATCH_S3}, s{SCRATCH_S2}"),
                        );
                        e.emit_sop2(mul_lo_op, "s_mul_i32", sdst, s0, s1, &format!("s{s0}, s{s1}"));
                        e.emit_s_mov_b32(
                            sdst + 1,
                            u32::from(SCRATCH_S2),
                            false,
                            &format!("s{SCRATCH_S2}"),
                        );
                        return Ok(());
                    }
                    let sop = match (op, is_signed) {
                        (BinOp::Add, _) => (0x00, "s_add_u32"),
                        (BinOp::Sub, _) => (0x01, "s_sub_u32"),
                        (BinOp::Mul | BinOp::MulWide, _) => {
                            (if gfx11 { 0x2C } else { 0x24 }, "s_mul_i32")
                        }
                        (BinOp::And, _) => (if gfx11 { 0x16 } else { 0x0C }, "s_and_b32"),
                        (BinOp::Or, _) => (if gfx11 { 0x18 } else { 0x0E }, "s_or_b32"),
                        (BinOp::Xor, _) => (if gfx11 { 0x1A } else { 0x10 }, "s_xor_b32"),
                        (BinOp::Shl, _) => (if gfx11 { 0x08 } else { 0x1C }, "s_lshl_b32"),
                        (BinOp::Shr, true) => (if gfx11 { 0x0C } else { 0x20 }, "s_ashr_i32"),
                        (BinOp::Shr, false) => (if gfx11 { 0x0A } else { 0x1E }, "s_lshr_b32"),
                        (BinOp::Min, true) => (if gfx11 { 0x12 } else { 0x06 }, "s_min_i32"),
                        (BinOp::Min, false) => (if gfx11 { 0x13 } else { 0x07 }, "s_min_u32"),
                        (BinOp::Max, true) => (if gfx11 { 0x14 } else { 0x08 }, "s_max_i32"),
                        (BinOp::Max, false) => (if gfx11 { 0x15 } else { 0x09 }, "s_max_u32"),
                        (BinOp::Div | BinOp::Rem, _) => (0x00, "s_add_u32 ; div/rem-approx"),
                    };
                    e.emit_sop2(sop.0, sop.1, sdst, s0, s1, &format!("{l_desc}, s{s1}"));
                }
                PhysReg::Vgpr(vdst) => {
                    let vsrc1 = ensure_vgpr_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        rhs,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    );
                    let desc = format!("{l_desc}, v{vsrc1}");
                    match (op, ty, is_signed) {
                        (BinOp::Add, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            e.emit_v_add_f32(vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Sub, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            e.emit_v_sub_f32(vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Mul, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            e.emit_v_mul_f32(vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Div, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            let rcp_op = if gfx11 { 0x2A } else { 0x22 };
                            e.emit_vop1(
                                rcp_op,
                                "v_rcp_f32",
                                SCRATCH_V1,
                                256 + u32::from(vsrc1),
                                &format!("v{vsrc1}"),
                            );
                            e.emit_v_mul_f32(
                                vdst,
                                src0,
                                SCRATCH_V1,
                                &format!("{l_desc}, v{SCRATCH_V1}"),
                            );
                        }
                        (BinOp::Min, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            let opc = if gfx11 { 0x0F } else { 0x0A };
                            e.emit_vop2(opc, "v_min_f32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Max, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16, _) => {
                            let opc = if gfx11 { 0x10 } else { 0x0B };
                            e.emit_vop2(opc, "v_max_f32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Min, _, true) => {
                            let opc = if gfx11 { 0x11 } else { 0x0C };
                            e.emit_vop2(opc, "v_min_i32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Min, _, false) => {
                            let opc = if gfx11 { 0x13 } else { 0x0E };
                            e.emit_vop2(opc, "v_min_u32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Max, _, true) => {
                            let opc = if gfx11 { 0x12 } else { 0x0D };
                            e.emit_vop2(opc, "v_max_i32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Max, _, false) => {
                            let opc = if gfx11 { 0x14 } else { 0x0F };
                            e.emit_vop2(opc, "v_max_u32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Add, _, _) => e.emit_v_add_u32(vdst, src0, vsrc1, &desc),
                        (BinOp::Sub, _, _) => {
                            let (opc, mnem) = if gfx11 || e.isa == IsaTarget::Gfx1030 {
                                (0x26, "v_sub_nc_u32")
                            } else {
                                (0x35, "v_sub_u32")
                            };
                            e.emit_vop2(opc, mnem, vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Mul, _, _) => {
                            e.emit_v_mul_lo_u32(vdst, src0, 256 + u32::from(vsrc1), &desc);
                        }
                        (BinOp::And, _, _) => {
                            let opc = if gfx11 { 0x1B } else { 0x13 };
                            e.emit_vop2(opc, "v_and_b32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Or, _, _) => {
                            let opc = if gfx11 { 0x1C } else { 0x14 };
                            e.emit_vop2(opc, "v_or_b32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Xor, _, _) => {
                            let opc = if gfx11 { 0x1D } else { 0x15 };
                            e.emit_vop2(opc, "v_xor_b32", vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::Shl | BinOp::Shr, _, _) => unreachable!(),
                        (BinOp::Div | BinOp::Rem, _, _) => {
                            e.emit_v_mul_f32(vdst, src0, vsrc1, &desc);
                        }
                        (BinOp::MulWide, _, _) => {
                            e.emit_v_mul_lo_u32(vdst, src0, 256 + u32::from(vsrc1), &desc);
                        }
                    }
                }
                PhysReg::VgprPair(vdst) => {
                    let vsrc1 = ensure_vgpr_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        rhs,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    );
                    // 64-bit pointer offset / mul.wide emission
                    match op {
                        BinOp::MulWide => {
                            let desc = format!("{l_desc}, v{vsrc1}");
                            let (hi_op, hi_mnem) = match (gfx11, is_signed) {
                                (true, true) => (0x32E, "v_mul_hi_i32"),
                                (true, false) => (0x32D, "v_mul_hi_u32"),
                                (false, true) => (0x287, "v_mul_hi_i32"),
                                (false, false) => (0x286, "v_mul_hi_u32"),
                            };
                            e.emit_vop3_2src(
                                hi_op,
                                hi_mnem,
                                SCRATCH_V3,
                                src0,
                                256 + u32::from(vsrc1),
                                &desc,
                            );
                            e.emit_v_mul_lo_u32(vdst, src0, 256 + u32::from(vsrc1), &desc);
                            e.emit_v_mov_b32(
                                vdst + 1,
                                256 + u32::from(SCRATCH_V3),
                                None,
                                &format!("v{SCRATCH_V3} ; hi32"),
                            );
                        }
                        BinOp::Mul => {
                            let desc = format!("{l_desc}, v{vsrc1}");
                            let l_hi = resolve_src0_hi(alloc, lhs);
                            let r_hi = resolve_src0_hi(alloc, rhs);
                            let hi_op = if gfx11 { 0x32D } else { 0x286 };
                            e.emit_vop3_2src(
                                hi_op,
                                "v_mul_hi_u32",
                                SCRATCH_V3,
                                src0,
                                256 + u32::from(vsrc1),
                                &desc,
                            );
                            let l_hi_v = SCRATCH_V1;
                            e.emit_v_mov_b32(l_hi_v, l_hi.0, l_hi.1, &l_hi.2);
                            e.emit_v_mul_lo_u32(
                                l_hi_v,
                                256 + u32::from(l_hi_v),
                                256 + u32::from(vsrc1),
                                &format!("{}, v{vsrc1}", l_hi.2),
                            );
                            e.emit_v_add_u32(
                                SCRATCH_V3,
                                256 + u32::from(SCRATCH_V3),
                                l_hi_v,
                                &format!("v{SCRATCH_V3}, v{l_hi_v}"),
                            );
                            let r_hi_v = SCRATCH_V1;
                            e.emit_v_mov_b32(r_hi_v, r_hi.0, r_hi.1, &r_hi.2);
                            e.emit_v_mul_lo_u32(
                                r_hi_v,
                                src0,
                                256 + u32::from(r_hi_v),
                                &format!("{l_desc}, {}", r_hi.2),
                            );
                            e.emit_v_add_u32(
                                SCRATCH_V3,
                                256 + u32::from(SCRATCH_V3),
                                r_hi_v,
                                &format!("v{SCRATCH_V3}, v{r_hi_v}"),
                            );
                            e.emit_v_mul_lo_u32(SCRATCH_V2, src0, 256 + u32::from(vsrc1), &desc);
                            e.emit_v_mov_b32(
                                vdst,
                                256 + u32::from(SCRATCH_V2),
                                None,
                                &format!("v{SCRATCH_V2} ; lo32"),
                            );
                            e.emit_v_mov_b32(
                                vdst + 1,
                                256 + u32::from(SCRATCH_V3),
                                None,
                                &format!("v{SCRATCH_V3} ; hi32"),
                            );
                        }
                        BinOp::Add => {
                            let l_hi = resolve_src0_hi(alloc, lhs);
                            let r_hi = resolve_src0_hi(alloc, rhs);
                            // True 64-bit VOP3B carry chain: v_add_co_u32 -> v_add_co_ci_u32
                            e.emit_v_add_co_u32(
                                vdst,
                                src0,
                                256 + u32::from(vsrc1),
                                &format!("{l_desc}, v{vsrc1} ; ptr lo"),
                            );
                            let l_hi_enc = if l_hi.1.is_some() {
                                e.emit_v_mov_b32(SCRATCH_V0, l_hi.0, l_hi.1, &l_hi.2);
                                256 + u32::from(SCRATCH_V0)
                            } else {
                                l_hi.0
                            };
                            e.emit_v_mov_b32(SCRATCH_V1, r_hi.0, r_hi.1, &r_hi.2);
                            e.emit_v_add_co_ci_u32(
                                vdst + 1,
                                l_hi_enc,
                                256 + u32::from(SCRATCH_V1),
                                &format!("{}, {}, vcc ; ptr hi", l_hi.2, r_hi.2),
                            );
                        }
                        BinOp::And | BinOp::Or | BinOp::Xor => {
                            let (opc, mnem) = match op {
                                BinOp::And => (if gfx11 { 0x1B } else { 0x13 }, "v_and_b32"),
                                BinOp::Or => (if gfx11 { 0x1C } else { 0x14 }, "v_or_b32"),
                                BinOp::Xor => (if gfx11 { 0x1D } else { 0x15 }, "v_xor_b32"),
                                _ => unreachable!(),
                            };
                            e.emit_vop2(
                                opc,
                                mnem,
                                vdst,
                                src0,
                                vsrc1,
                                &format!("{l_desc}, v{vsrc1} ; lo64"),
                            );
                            let l_hi = resolve_src0_hi(alloc, lhs);
                            let r_hi = resolve_src0_hi(alloc, rhs);
                            let l_hi_enc = if l_hi.1.is_some() {
                                e.emit_v_mov_b32(SCRATCH_V0, l_hi.0, l_hi.1, &l_hi.2);
                                256 + u32::from(SCRATCH_V0)
                            } else {
                                l_hi.0
                            };
                            e.emit_v_mov_b32(SCRATCH_V1, r_hi.0, r_hi.1, &r_hi.2);
                            e.emit_vop2(
                                opc,
                                mnem,
                                vdst + 1,
                                l_hi_enc,
                                SCRATCH_V1,
                                &format!("{}, {} ; hi64", l_hi.2, r_hi.2),
                            );
                        }
                        _ => {
                            let desc = format!("{l_desc}, v{vsrc1}");
                            e.emit_v_add_u32(vdst, src0, vsrc1, &desc);
                        }
                    }
                }
                PhysReg::Vcc => {}
            }
        }
        IrOp::Mad { dst, ty, a, b, c } => {
            e.emit_waitcnt_all();
            let dst_reg = alloc.reg_map[*dst as usize];
            let (a_enc, a_lit, a_desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                a,
                false,
                SCRATCH_S0,
                SCRATCH_V2,
            );
            if let Some(l) = a_lit {
                e.emit_s_mov_b32(SCRATCH_S0, l, true, &a_desc);
            }
            let sa = if a_lit.is_some() {
                u32::from(SCRATCH_S0)
            } else {
                a_enc
            };

            let sb_enc =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, b, SCRATCH_S1, SCRATCH_V0);
            let sc_enc =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, c, SCRATCH_S2, SCRATCH_V1);

            if let PhysReg::Vgpr(vdst) | PhysReg::VgprPair(vdst) = dst_reg {
                if matches!(ty, IrType::F32 | IrType::F64) {
                    e.emit_v_fma_f32(
                        vdst,
                        sa,
                        sb_enc,
                        sc_enc,
                        &format!("{a_desc}, ..., ..."),
                    );
                } else {
                    e.emit_v_mul_lo_u32(SCRATCH_V0, sa, sb_enc, &format!("{a_desc}, ..."));
                    let c_vgpr = if sc_enc >= 256 {
                        (sc_enc - 256) as u8
                    } else {
                        e.emit_v_mov_b32(SCRATCH_V1, sc_enc, None, "src_c");
                        SCRATCH_V1
                    };
                    e.emit_v_add_u32(
                        vdst,
                        256 + u32::from(SCRATCH_V0),
                        c_vgpr,
                        &format!("v{SCRATCH_V0}, v{c_vgpr}"),
                    );
                }
            }
        }
        IrOp::Setp {
            cmp,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            e.emit_waitcnt_all();
            let (l_enc, l_lit, l_desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                lhs,
                false,
                SCRATCH_S0,
                SCRATCH_V2,
            );
            if let Some(l) = l_lit {
                e.emit_s_mov_b32(SCRATCH_S0, l, true, &l_desc);
            }
            let src0 = if l_lit.is_some() {
                u32::from(SCRATCH_S0)
            } else {
                l_enc
            };

            let vsrc1 = ensure_vgpr_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                rhs,
                SCRATCH_S1,
                SCRATCH_V0,
            );

            let gfx11 = is_gfx11_plus(e.isa);
            let is_float = matches!(ty, IrType::F32 | IrType::F64 | IrType::F16 | IrType::Bf16);
            let is_signed = matches!(ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
            let (op, mnem) = if gfx11 {
                match (cmp, is_float, is_signed) {
                    (CmpOp::Lt, true, _) => (0x11, "v_cmp_lt_f32"),
                    (CmpOp::Eq, true, _) => (0x12, "v_cmp_eq_f32"),
                    (CmpOp::Le, true, _) => (0x13, "v_cmp_le_f32"),
                    (CmpOp::Gt, true, _) => (0x14, "v_cmp_gt_f32"),
                    (CmpOp::Ne, true, _) => (0x1D, "v_cmp_neq_f32"),
                    (CmpOp::Ge, true, _) => (0x16, "v_cmp_ge_f32"),
                    (CmpOp::Lt, false, true) => (0x41, "v_cmp_lt_i32"),
                    (CmpOp::Eq, false, true) => (0x42, "v_cmp_eq_i32"),
                    (CmpOp::Le, false, true) => (0x43, "v_cmp_le_i32"),
                    (CmpOp::Gt, false, true) => (0x44, "v_cmp_gt_i32"),
                    (CmpOp::Ne, false, true) => (0x45, "v_cmp_ne_i32"),
                    (CmpOp::Ge, false, true) => (0x46, "v_cmp_ge_i32"),
                    (CmpOp::Lt, false, false) => (0x49, "v_cmp_lt_u32"),
                    (CmpOp::Eq, false, false) => (0x4A, "v_cmp_eq_u32"),
                    (CmpOp::Le, false, false) => (0x4B, "v_cmp_le_u32"),
                    (CmpOp::Gt, false, false) => (0x4C, "v_cmp_gt_u32"),
                    (CmpOp::Ne, false, false) => (0x4D, "v_cmp_ne_u32"),
                    (CmpOp::Ge, false, false) => (0x4E, "v_cmp_ge_u32"),
                }
            } else {
                match (cmp, is_float, is_signed) {
                    (CmpOp::Lt, true, _) => (0x41, "v_cmp_lt_f32"),
                    (CmpOp::Eq, true, _) => (0x42, "v_cmp_eq_f32"),
                    (CmpOp::Le, true, _) => (0x43, "v_cmp_le_f32"),
                    (CmpOp::Gt, true, _) => (0x44, "v_cmp_gt_f32"),
                    (CmpOp::Ne, true, _) => (0x4D, "v_cmp_neq_f32"),
                    (CmpOp::Ge, true, _) => (0x46, "v_cmp_ge_f32"),
                    (CmpOp::Lt, false, true) => (0xC1, "v_cmp_lt_i32"),
                    (CmpOp::Eq, false, true) => (0xC2, "v_cmp_eq_i32"),
                    (CmpOp::Le, false, true) => (0xC3, "v_cmp_le_i32"),
                    (CmpOp::Gt, false, true) => (0xC4, "v_cmp_gt_i32"),
                    (CmpOp::Ne, false, true) => (0xC5, "v_cmp_ne_i32"),
                    (CmpOp::Ge, false, true) => (0xC6, "v_cmp_ge_i32"),
                    (CmpOp::Lt, false, false) => (0xC9, "v_cmp_lt_u32"),
                    (CmpOp::Eq, false, false) => (0xCA, "v_cmp_eq_u32"),
                    (CmpOp::Le, false, false) => (0xCB, "v_cmp_le_u32"),
                    (CmpOp::Gt, false, false) => (0xCC, "v_cmp_gt_u32"),
                    (CmpOp::Ne, false, false) => (0xCD, "v_cmp_ne_u32"),
                    (CmpOp::Ge, false, false) => (0xCE, "v_cmp_ge_u32"),
                }
            };
            e.emit_v_cmp(op, mnem, src0, vsrc1, &format!("{l_desc}, v{vsrc1}"));
            if inst.pred.is_some() {
                let s = alloc.reg_map[*dst as usize].base_idx();
                e.emit_merge_pred_with_exec(s, 0x6A);
            } else {
                e.emit_save_vcc_to_pred(alloc, *dst);
            }
        }
        IrOp::Selp {
            dst,
            ty,
            a,
            b,
            pred,
        } => {
            e.emit_waitcnt_all();
            e.emit_restore_vcc_from_pred(alloc, *pred);
            // `v_cndmask_b32 vdst, src0_false, vsrc1_true, vcc` selects `vsrc1` when `vcc` bit is 1
            // and `src0` when `vcc` bit is 0, whereas PTX `selp dst, a, b, p` selects `a` when `p`
            // is true (1) and `b` when `p` is false (0). Materializing both in VGPRs also avoids
            // GFX9 constant-bus conflicts with implicit `vcc`.
            let is_f64 = *ty == IrType::F64;
            let false_v = ensure_vgpr_lo_for_ty(
                e,
                alloc,
                kernel.wave_mode,
                b,
                is_f64,
                SCRATCH_S0,
                SCRATCH_V0,
            );
            let true_v = ensure_vgpr_lo_for_ty(
                e,
                alloc,
                kernel.wave_mode,
                a,
                is_f64,
                SCRATCH_S1,
                SCRATCH_V1,
            );
            let cnd_op = if is_gfx11_plus(e.isa) { 0x01 } else { 0x00 };
            let vcc_name = if e.isa.native_wave_size() == 32 {
                "vcc_lo"
            } else {
                "vcc"
            };
            match alloc.reg_map[*dst as usize] {
                PhysReg::Vgpr(vdst) => {
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        vdst,
                        256 + u32::from(false_v),
                        true_v,
                        &format!("v{false_v}, v{true_v}, {vcc_name}"),
                    );
                }
                PhysReg::VgprPair(vdst) => {
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        vdst,
                        256 + u32::from(false_v),
                        true_v,
                        &format!("v{false_v}, v{true_v}, {vcc_name}"),
                    );
                    let b_hi = resolve_src0_hi(alloc, b);
                    let a_hi = resolve_src0_hi(alloc, a);
                    e.emit_v_mov_b32(SCRATCH_V0, b_hi.0, b_hi.1, &b_hi.2);
                    e.emit_v_mov_b32(SCRATCH_V1, a_hi.0, a_hi.1, &a_hi.2);
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        vdst + 1,
                        256 + u32::from(SCRATCH_V0),
                        SCRATCH_V1,
                        &format!("v{SCRATCH_V0}, v{SCRATCH_V1}, {vcc_name}"),
                    );
                }
                PhysReg::Sgpr(sdst) => {
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        SCRATCH_V0,
                        256 + u32::from(false_v),
                        true_v,
                        &format!("v{false_v}, v{true_v}, {vcc_name}"),
                    );
                    e.emit_v_readfirstlane_b32(sdst, SCRATCH_V0);
                }
                PhysReg::SgprPair(sdst) => {
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        SCRATCH_V0,
                        256 + u32::from(false_v),
                        true_v,
                        &format!("v{false_v}, v{true_v}, {vcc_name}"),
                    );
                    e.emit_v_readfirstlane_b32(sdst, SCRATCH_V0);
                    let b_hi = resolve_src0_hi(alloc, b);
                    let a_hi = resolve_src0_hi(alloc, a);
                    e.emit_v_mov_b32(SCRATCH_V0, b_hi.0, b_hi.1, &b_hi.2);
                    e.emit_v_mov_b32(SCRATCH_V1, a_hi.0, a_hi.1, &a_hi.2);
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        SCRATCH_V0,
                        256 + u32::from(SCRATCH_V0),
                        SCRATCH_V1,
                        &format!("v{SCRATCH_V0}, v{SCRATCH_V1}, {vcc_name}"),
                    );
                    e.emit_v_readfirstlane_b32(sdst + 1, SCRATCH_V0);
                }
                PhysReg::Vcc => {}
            }
        }
        IrOp::Load {
            dst,
            ty,
            space,
            base,
            offset,
        } => {
            if matches!(base, IrOperand::Reg(r) if e.in_flight_vm_vregs.contains(r)) {
                e.emit_waitcnt_vm();
            }
            e.emit_waitcnt_lgkm();
            let dst_reg = alloc.reg_map[*dst as usize];
            let width = MemWidth::from_ty(*ty);
            let vdst = match dst_reg {
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => v,
                _ => SCRATCH_V0,
            };
            if *space == AddressSpace::Shared {
                let vaddr = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    base,
                    SCRATCH_S0,
                    SCRATCH_V2,
                );
                e.emit_ds_read(vdst, vaddr, *offset, width);
            } else {
                let (vaddr, disp) = prepare_global_addr(e, alloc, kernel.wave_mode, base, *offset);
                e.emit_global_load(vdst, vaddr, disp, width);
                e.in_flight_vm_vregs.push(*dst);
            }
            if let PhysReg::Sgpr(s) | PhysReg::SgprPair(s) = dst_reg {
                e.emit_waitcnt_all();
                e.emit_v_readfirstlane_b32(s, vdst);
                if matches!(dst_reg, PhysReg::SgprPair(_)) && width == MemWidth::B64 {
                    e.emit_v_readfirstlane_b32(s + 1, vdst + 1);
                }
            }
        }
        IrOp::Store {
            ty,
            space,
            base,
            offset,
            src,
        } => {
            e.emit_waitcnt_all();
            let width = MemWidth::from_ty(*ty);
            if *space == AddressSpace::Shared {
                let vaddr = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    base,
                    SCRATCH_S0,
                    SCRATCH_V2,
                );
                let vdata = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    src,
                    SCRATCH_S1,
                    SCRATCH_V0,
                );
                e.emit_ds_write(vaddr, vdata, *offset, width);
            } else {
                let (vaddr, disp) = prepare_global_addr(e, alloc, kernel.wave_mode, base, *offset);
                let vdata = if width == MemWidth::B64 {
                    ensure_vgpr_pair_for_ty(
                        e,
                        alloc,
                        kernel.wave_mode,
                        src,
                        *ty == IrType::F64,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    )
                } else {
                    ensure_vgpr_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        src,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    )
                };
                e.emit_global_store(vaddr, vdata, disp, width);
            }
        }
        IrOp::Branch(lbl) => {
            e.emit_waitcnt_all();
            let gfx11 = is_gfx11_plus(e.isa);
            match inst.pred {
                Some(pg) => {
                    e.emit_restore_vcc_from_pred(alloc, pg.reg);
                    let pred_div = alloc
                        .divergence
                        .get(pg.reg as usize)
                        .copied()
                        .unwrap_or(Divergence::Uniform);
                    if pred_div == Divergence::Divergent {
                        e.emit_exec_save_and_mask(lbl, pg.negated);
                    } else if pg.negated {
                        let op = if gfx11 { 0xBFA3_0000 } else { 0xBF86_0000 };
                        e.emit_s_branch("s_cbranch_vccz", op, lbl);
                    } else {
                        let op = if gfx11 { 0xBFA4_0000 } else { 0xBF87_0000 };
                        e.emit_s_branch("s_cbranch_vccnz", op, lbl);
                    }
                }
                None => {
                    let op = if gfx11 { 0xBFA0_0000 } else { 0xBF82_0000 };
                    e.emit_s_branch("s_branch", op, lbl);
                }
            }
        }
        IrOp::Barrier => {
            e.emit_waitcnt_all();
            e.emit_s_barrier();
        }
        IrOp::MemBar => {
            e.emit_waitcnt_all();
        }
        IrOp::UnaryMath { op, dst, src, .. } => {
            e.emit_waitcnt_all();
            let gfx11 = is_gfx11_plus(e.isa);
            let (vdst, readfirst_sdst) = match alloc.reg_map[*dst as usize] {
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => (v, None),
                PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => (SCRATCH_V0, Some(s)),
                PhysReg::Vcc => return Ok(()),
            };
            if *op == UnaryMathOp::Tanh {
                // tanh(x) = (e^(2x) - 1.0) * rcp(e^(2x) + 1.0), clamped to ±1.0 for |x| >= 20.0
                // so large |x| never overflows `v_exp_f32` into `inf * 0 = NaN`.
                let raw_vsrc = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    src,
                    SCRATCH_S0,
                    SCRATCH_V2,
                );
                let x_v = if raw_vsrc == SCRATCH_V0 || raw_vsrc == SCRATCH_V1 || raw_vsrc == vdst {
                    if raw_vsrc != SCRATCH_V2 {
                        e.emit_v_mov_b32(
                            SCRATCH_V2,
                            256 + u32::from(raw_vsrc),
                            None,
                            &format!("v{raw_vsrc}"),
                        );
                    }
                    SCRATCH_V2
                } else {
                    raw_vsrc
                };
                e.emit_s_mov_b32(SCRATCH_S0, 0x4038_AA3B, true, "0x4038aa3b");
                e.emit_v_mul_f32(
                    SCRATCH_V0,
                    u32::from(SCRATCH_S0),
                    x_v,
                    &format!("s{SCRATCH_S0}, v{x_v}"),
                );
                let exp_op = if gfx11 { 0x25 } else { 0x20 };
                e.emit_vop1(
                    exp_op,
                    "v_exp_f32",
                    SCRATCH_V0,
                    256 + u32::from(SCRATCH_V0),
                    &format!("v{SCRATCH_V0}"),
                );
                e.emit_v_add_f32(
                    SCRATCH_V1,
                    0xF2,
                    SCRATCH_V0,
                    &format!("1.0, v{SCRATCH_V0}"),
                );
                let rcp_op = if gfx11 { 0x2A } else { 0x22 };
                e.emit_vop1(
                    rcp_op,
                    "v_rcp_f32",
                    SCRATCH_V1,
                    256 + u32::from(SCRATCH_V1),
                    &format!("v{SCRATCH_V1}"),
                );
                let subrev_op = if gfx11 { 0x05 } else { 0x03 };
                e.emit_vop2(
                    subrev_op,
                    "v_subrev_f32",
                    SCRATCH_V0,
                    0xF2,
                    SCRATCH_V0,
                    &format!("1.0, v{SCRATCH_V0}"),
                );
                e.emit_v_mul_f32(
                    SCRATCH_V0,
                    256 + u32::from(SCRATCH_V0),
                    SCRATCH_V1,
                    &format!("v{SCRATCH_V0}, v{SCRATCH_V1}"),
                );

                // Clamp |x| >= 20.0 (0x41a00000) -> copysign(1.0, x)
                let and_op = if gfx11 { 0x1B } else { 0x13 };
                let or_op = if gfx11 { 0x1C } else { 0x14 };
                e.emit_s_mov_b32(SCRATCH_S0, 0x8000_0000, true, "0x80000000");
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V1,
                    u32::from(SCRATCH_S0),
                    x_v,
                    &format!("s{SCRATCH_S0}, v{x_v}"),
                );
                e.emit_s_mov_b32(SCRATCH_S0, 0x3F80_0000, true, "0x3f800000");
                e.emit_vop2(
                    or_op,
                    "v_or_b32",
                    SCRATCH_V1,
                    u32::from(SCRATCH_S0),
                    SCRATCH_V1,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V1}"),
                );
                e.emit_s_mov_b32(SCRATCH_S0, 0x7FFF_FFFF, true, "0x7fffffff");
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V3,
                    u32::from(SCRATCH_S0),
                    x_v,
                    &format!("s{SCRATCH_S0}, v{x_v}"),
                );
                e.emit_s_mov_b32(SCRATCH_S0, 0x41A0_0000, true, "0x41a00000");
                let cmp_le_op = if gfx11 { 0x13 } else { 0x43 };
                e.emit_v_cmp(
                    cmp_le_op,
                    "v_cmp_le_f32",
                    u32::from(SCRATCH_S0),
                    SCRATCH_V3,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V3}"),
                );
                let cnd_op = if gfx11 { 0x01 } else { 0x00 };
                let vcc_name = if e.isa.native_wave_size() == 32 {
                    "vcc_lo"
                } else {
                    "vcc"
                };
                e.emit_vop2(
                    cnd_op,
                    "v_cndmask_b32",
                    vdst,
                    256 + u32::from(SCRATCH_V0),
                    SCRATCH_V1,
                    &format!("v{SCRATCH_V0}, v{SCRATCH_V1}, {vcc_name}"),
                );
                if let Some(sdst) = readfirst_sdst {
                    e.emit_v_readfirstlane_b32(sdst, vdst);
                }
                return Ok(());
            }

            let (enc, lit, desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                src,
                false,
                SCRATCH_S0,
                SCRATCH_V0,
            );
            if let Some(l) = lit {
                e.emit_s_mov_b32(SCRATCH_S0, l, true, &desc);
            }
            let s0 = if lit.is_some() { u32::from(SCRATCH_S0) } else { enc };
            let (vop1_op, mnem) = match op {
                UnaryMathOp::Rcp => (if gfx11 { 0x2A } else { 0x22 }, "v_rcp_f32"),
                UnaryMathOp::Sqrt => (if gfx11 { 0x33 } else { 0x27 }, "v_sqrt_f32"),
                UnaryMathOp::Rsqrt => (if gfx11 { 0x2E } else { 0x24 }, "v_rsq_f32"),
                UnaryMathOp::Ex2 => (if gfx11 { 0x25 } else { 0x20 }, "v_exp_f32"),
                UnaryMathOp::Lg2 => (if gfx11 { 0x27 } else { 0x21 }, "v_log_f32"),
                UnaryMathOp::Sin => (if gfx11 { 0x35 } else { 0x29 }, "v_sin_f32"),
                UnaryMathOp::Cos => (if gfx11 { 0x36 } else { 0x2A }, "v_cos_f32"),
                UnaryMathOp::Tanh => unreachable!(),
            };
            e.emit_vop1(vop1_op, mnem, vdst, s0, &desc);
            if let Some(sdst) = readfirst_sdst {
                e.emit_v_readfirstlane_b32(sdst, vdst);
            }
        }
        IrOp::Bfe { dst, signed, src, pos, len } => {
            e.emit_waitcnt_all();
            let vdst = alloc.reg_map[*dst as usize].base_idx();
            let s0 =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let s1 =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, pos, SCRATCH_S1, SCRATCH_V1);
            let s2 =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, len, SCRATCH_S2, SCRATCH_V2);
            let gfx11 = is_gfx11_plus(e.isa);
            let (op, mnem) = match (gfx11, *signed) {
                (true, true) => (0x211, "v_bfe_i32"),
                (true, false) => (0x210, "v_bfe_u32"),
                (false, true) => (0x1C9, "v_bfe_i32"),
                (false, false) => (0x1C8, "v_bfe_u32"),
            };
            e.emit_vop3(op, mnem, vdst, s0, s1, s2, "src, pos, len");
        }
        IrOp::Bfi {
            dst,
            insert,
            base,
            pos,
            len,
        } => {
            e.emit_waitcnt_all();
            let dst_reg = alloc.reg_map[*dst as usize];
            let is_64 = matches!(dst_reg, PhysReg::VgprPair(_));
            let vdst = dst_reg.base_idx();
            let gfx11 = is_gfx11_plus(e.isa);
            let bfi_op = if gfx11 { 0x212 } else { 0x1CA };
            let lshl_op = if gfx11 { 0x18 } else { 0x12 };

            let const_u32 = |op: &IrOperand| -> Option<u32> {
                match op {
                    IrOperand::ImmU64(v) => Some(*v as u32),
                    IrOperand::ImmI64(v) => Some(*v as u32),
                    _ => None,
                }
            };

            if is_64 {
                if let (Some(raw_pos), Some(raw_len)) = (const_u32(pos), const_u32(len)) {
                    let p = raw_pos & 0xff;
                    let l = raw_len & 0xff;
                    let mask64: u64 = if l == 0 || p >= 64 {
                        0
                    } else if l >= 64 {
                        u64::MAX << p
                    } else {
                        ((1u64 << l) - 1) << p
                    };
                    if mask64 == 0 {
                        emit_mov_value(e, alloc, kernel.wave_mode, *dst, IrType::U64, base);
                        return Ok(());
                    }
                    if mask64 == u64::MAX {
                        emit_mov_value(e, alloc, kernel.wave_mode, *dst, IrType::U64, insert);
                        return Ok(());
                    }
                    let (ins_lo, ins_lo_lit, ins_lo_desc) = load_operand_into_src0_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        insert,
                        false,
                        SCRATCH_S0,
                        SCRATCH_V0,
                    );
                    if ins_lo != 256 + u32::from(SCRATCH_V0) || ins_lo_lit.is_some() {
                        e.emit_v_mov_b32(SCRATCH_V0, ins_lo, ins_lo_lit, &ins_lo_desc);
                    }
                    let ins_hi = resolve_src0_hi(alloc, insert);
                    e.emit_v_mov_b32(SCRATCH_V1, ins_hi.0, ins_hi.1, &ins_hi.2);
                    if p > 0 {
                        let shl64_op = if e.isa.is_gfx12_family() {
                            0x11F
                        } else if gfx11 {
                            0x33C
                        } else if e.isa == IsaTarget::Gfx1030 {
                            0x2FF
                        } else {
                            0x28F
                        };
                        e.emit_vop3_2src(
                            shl64_op,
                            "v_lshlrev_b64",
                            SCRATCH_V0,
                            128 + p,
                            256 + u32::from(SCRATCH_V0),
                            &format!("{p}, v[{SCRATCH_V0}:{SCRATCH_V1}] ; bfi64 ins << pos"),
                        );
                    }
                    let base_lo_src = operand_to_vop3_src(
                        e,
                        alloc,
                        kernel.wave_mode,
                        base,
                        SCRATCH_S1,
                        SCRATCH_V3,
                    );
                    let mask_lo = mask64 as u32;
                    let (ml_enc, ml_lit, ml_desc) = encode_u32_src0(mask_lo);
                    e.emit_v_mov_b32(SCRATCH_V2, ml_enc, ml_lit, &ml_desc);
                    e.emit_vop3(
                        bfi_op,
                        "v_bfi_b32",
                        vdst,
                        256 + u32::from(SCRATCH_V2),
                        256 + u32::from(SCRATCH_V0),
                        base_lo_src,
                        &format!("v{SCRATCH_V2}, v{SCRATCH_V0}, base_lo ; bfi64 lo"),
                    );
                    let b_hi = resolve_src0_hi(alloc, base);
                    e.emit_v_mov_b32(SCRATCH_V3, b_hi.0, b_hi.1, &b_hi.2);
                    let mask_hi = (mask64 >> 32) as u32;
                    let (mh_enc, mh_lit, mh_desc) = encode_u32_src0(mask_hi);
                    e.emit_v_mov_b32(SCRATCH_V2, mh_enc, mh_lit, &mh_desc);
                    e.emit_vop3(
                        bfi_op,
                        "v_bfi_b32",
                        vdst + 1,
                        256 + u32::from(SCRATCH_V2),
                        256 + u32::from(SCRATCH_V1),
                        256 + u32::from(SCRATCH_V3),
                        &format!("v{SCRATCH_V2}, v{SCRATCH_V1}, v{SCRATCH_V3} ; bfi64 hi"),
                    );
                    return Ok(());
                }
            }

            if let (Some(raw_pos), Some(raw_len)) = (const_u32(pos), const_u32(len)) {
                let p = raw_pos & 0xff;
                let l = raw_len & 0xff;
                let mask: u32 = if l == 0 || p >= 32 {
                    0
                } else if l >= 32 {
                    0xFFFF_FFFFu32 << p
                } else {
                    ((1u32 << l) - 1) << p
                };
                if mask == 0 {
                    emit_mov_value(e, alloc, kernel.wave_mode, *dst, IrType::U32, base);
                    return Ok(());
                }
                if mask == 0xFFFF_FFFF {
                    emit_mov_value(e, alloc, kernel.wave_mode, *dst, IrType::U32, insert);
                    return Ok(());
                }
                let ins_v = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    insert,
                    SCRATCH_S0,
                    SCRATCH_V0,
                );
                let shifted_ins_v = if p > 0 {
                    e.emit_vop2(
                        lshl_op,
                        "v_lshlrev_b32",
                        SCRATCH_V0,
                        128 + p,
                        ins_v,
                        &format!("{p}, v{ins_v} ; ins << pos"),
                    );
                    SCRATCH_V0
                } else {
                    ins_v
                };
                let base_src = operand_to_vop3_src(
                    e,
                    alloc,
                    kernel.wave_mode,
                    base,
                    SCRATCH_S1,
                    SCRATCH_V1,
                );
                let (m_enc, m_lit, m_desc) = encode_u32_src0(mask);
                e.emit_v_mov_b32(SCRATCH_V2, m_enc, m_lit, &m_desc);
                e.emit_vop3(
                    bfi_op,
                    "v_bfi_b32",
                    vdst,
                    256 + u32::from(SCRATCH_V2),
                    256 + u32::from(shifted_ins_v),
                    base_src,
                    &format!("v{SCRATCH_V2}, v{shifted_ins_v}, base"),
                );
            } else {
                // Dynamic `(pos, len)`: construct poison-free 32-bit mask across 0..=255
                // keeping `SCRATCH_V1` free as a temp until `base` is loaded right before `v_bfi_b32`.
                let (pos_enc, pos_lit, pos_desc) = load_operand_into_src0_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    pos,
                    false,
                    SCRATCH_S0,
                    SCRATCH_V3,
                );
                e.emit_v_mov_b32(SCRATCH_V3, pos_enc, pos_lit, &pos_desc);
                let (len_enc, len_lit, len_desc) = load_operand_into_src0_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    len,
                    false,
                    SCRATCH_S1,
                    SCRATCH_V2,
                );
                e.emit_v_mov_b32(SCRATCH_V2, len_enc, len_lit, &len_desc);

                let and_op = if gfx11 { 0x1B } else { 0x13 };
                let le_u32 = if gfx11 { 0x4B } else { 0xCB };
                let cnd_op = if gfx11 { 0x01 } else { 0x00 };
                let vcc_name = if e.isa.native_wave_size() == 32 {
                    "vcc_lo"
                } else {
                    "vcc"
                };

                e.emit_s_mov_b32(SCRATCH_S0, 0xFF, true, "0xff");
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V3,
                    u32::from(SCRATCH_S0),
                    SCRATCH_V3,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V3} ; pos & 0xff"),
                );
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V2,
                    u32::from(SCRATCH_S0),
                    SCRATCH_V2,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V2} ; len & 0xff"),
                );

                // SCRATCH_V1 = (1 << (len & 31)) - 1
                e.emit_v_mov_b32(SCRATCH_V1, 128 + 1, None, "1");
                e.emit_vop2(
                    lshl_op,
                    "v_lshlrev_b32",
                    SCRATCH_V1,
                    256 + u32::from(SCRATCH_V2),
                    SCRATCH_V1,
                    &format!("v{SCRATCH_V2}, v{SCRATCH_V1}"),
                );
                e.emit_v_add_u32(
                    SCRATCH_V1,
                    0xC1,
                    SCRATCH_V1,
                    &format!("-1, v{SCRATCH_V1}"),
                );

                // Select 0xFFFF_FFFF when 32 <= len
                e.emit_s_mov_b32(SCRATCH_S0, 32, true, "32");
                e.emit_v_cmp(
                    le_u32,
                    "v_cmp_le_u32",
                    u32::from(SCRATCH_S0),
                    SCRATCH_V2,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V2} ; 32 <= len"),
                );
                e.emit_v_mov_b32(SCRATCH_V2, 0xC1, None, "-1");
                e.emit_vop2(
                    cnd_op,
                    "v_cndmask_b32",
                    SCRATCH_V2,
                    256 + u32::from(SCRATCH_V1),
                    SCRATCH_V2,
                    &format!("v{SCRATCH_V1}, v{SCRATCH_V2}, {vcc_name}"),
                );

                // Shift mask left by (pos & 31), then zero when 32 <= pos
                e.emit_vop2(
                    lshl_op,
                    "v_lshlrev_b32",
                    SCRATCH_V2,
                    256 + u32::from(SCRATCH_V3),
                    SCRATCH_V2,
                    &format!("v{SCRATCH_V3}, v{SCRATCH_V2}"),
                );
                e.emit_v_cmp(
                    le_u32,
                    "v_cmp_le_u32",
                    u32::from(SCRATCH_S0),
                    SCRATCH_V3,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V3} ; 32 <= pos"),
                );
                e.emit_v_mov_b32(SCRATCH_V1, 128, None, "0");
                e.emit_vop2(
                    cnd_op,
                    "v_cndmask_b32",
                    SCRATCH_V2,
                    256 + u32::from(SCRATCH_V2),
                    SCRATCH_V1,
                    &format!("v{SCRATCH_V2}, v{SCRATCH_V1}, {vcc_name}"),
                );

                // Load `insert` -> SCRATCH_V0, shift left by (pos & 31), load `base`, emit `v_bfi_b32`
                let (ins_enc, ins_lit, ins_desc) = load_operand_into_src0_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    insert,
                    false,
                    SCRATCH_S0,
                    SCRATCH_V0,
                );
                e.emit_v_mov_b32(SCRATCH_V0, ins_enc, ins_lit, &ins_desc);
                e.emit_vop2(
                    lshl_op,
                    "v_lshlrev_b32",
                    SCRATCH_V0,
                    256 + u32::from(SCRATCH_V3),
                    SCRATCH_V0,
                    &format!("v{SCRATCH_V3}, v{SCRATCH_V0}"),
                );
                let base_src = operand_to_vop3_src(
                    e,
                    alloc,
                    kernel.wave_mode,
                    base,
                    SCRATCH_S1,
                    SCRATCH_V1,
                );
                e.emit_vop3(
                    bfi_op,
                    "v_bfi_b32",
                    vdst,
                    256 + u32::from(SCRATCH_V2),
                    256 + u32::from(SCRATCH_V0),
                    base_src,
                    &format!("v{SCRATCH_V2}, v{SCRATCH_V0}, base"),
                );
            }
        }
        IrOp::Prmt { dst, a, b, sel } => {
            e.emit_waitcnt_all();
            let vdst = alloc.reg_map[*dst as usize].base_idx();
            let s_a =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, a, SCRATCH_S0, SCRATCH_V0);
            let s_b =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, b, SCRATCH_S1, SCRATCH_V1);
            let (s2, s_desc) = match sel {
                IrOperand::ImmU64(v) => {
                    let perm = ptx_prmt_sel_to_v_perm(*v as u32);
                    let (enc, lit, desc) = encode_u32_src0(perm);
                    if let Some(l) = lit {
                        e.emit_s_mov_b32(SCRATCH_S2, l, true, &desc);
                        (u32::from(SCRATCH_S2), format!("s{SCRATCH_S2}"))
                    } else {
                        (enc, desc)
                    }
                }
                IrOperand::ImmI64(v) => {
                    let perm = ptx_prmt_sel_to_v_perm(*v as u32);
                    let (enc, lit, desc) = encode_u32_src0(perm);
                    if let Some(l) = lit {
                        e.emit_s_mov_b32(SCRATCH_S2, l, true, &desc);
                        (u32::from(SCRATCH_S2), format!("s{SCRATCH_S2}"))
                    } else {
                        (enc, desc)
                    }
                }
                _ => {
                    let (s_enc, s_lit, desc) = load_operand_into_src0_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        sel,
                        false,
                        SCRATCH_S2,
                        SCRATCH_V2,
                    );
                    if let Some(l) = s_lit {
                        e.emit_s_mov_b32(SCRATCH_S2, l, true, &desc);
                        (u32::from(SCRATCH_S2), desc)
                    } else {
                        (s_enc, desc)
                    }
                }
            };
            let op = if is_gfx11_plus(e.isa) { 0x244 } else { 0x1ED };
            // `v_perm_b32 vdst, src0, src1, src2`: `src1` (`a`) maps bytes 0..3, `src0` (`b`) maps bytes 4..7!
            e.emit_vop3(op, "v_perm_b32", vdst, s_b, s_a, s2, &format!("b, a, {s_desc}"));
        }
        IrOp::Dp4a {
            dst,
            a_signed,
            b_signed,
            a,
            b,
            c,
        } => {
            e.emit_waitcnt_all();
            let vdst = alloc.reg_map[*dst as usize].base_idx();
            let mut s0 =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, a, SCRATCH_S0, SCRATCH_V0);
            let mut s1 =
                operand_to_vop3_src(e, alloc, kernel.wave_mode, b, SCRATCH_S1, SCRATCH_V1);
            let (c_enc, c_lit, c_desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                c,
                false,
                SCRATCH_S2,
                SCRATCH_V2,
            );
            let mut s2 = if let Some(l) = c_lit {
                e.emit_s_mov_b32(SCRATCH_S2, l, true, &c_desc);
                u32::from(SCRATCH_S2)
            } else {
                c_enc
            };
            e.coalesce_vop3_gfx9(&mut s0, &mut s1, Some(&mut s2));
            let gfx11 = is_gfx11_plus(e.isa);
            let (w0_base, mnem, neg_lo_bits) = if gfx11 {
                let mut neg = 0u32;
                if *a_signed {
                    neg |= 1 << 29;
                }
                if *b_signed {
                    neg |= 1 << 30;
                }
                (0xCC16_4000u32, "v_dot4_i32_iu8", neg)
            } else if !*a_signed && !*b_signed {
                (0xD3A9_4000u32, "v_dot4_u32_u8", 0u32)
            } else {
                (0xD3A8_4000u32, "v_dot4_i32_i8", 0u32)
            };
            let w0 = w0_base | u32::from(vdst);
            let w1 = 0x1800_0000
                | neg_lo_bits
                | (s0 & 0x1ff)
                | ((s1 & 0x1ff) << 9)
                | ((s2 & 0x1ff) << 18);
            e.emit2(w0, w1, format!("{mnem} v{vdst}, a, b, {c_desc}"));
        }
        IrOp::Atomic {
            op,
            dst,
            ty,
            space,
            base,
            offset,
            val,
            cmp,
        } => {
            e.emit_waitcnt_all();
            let has_dst = dst.is_some();
            let vdst = dst
                .map(|d| alloc.reg_map[d as usize].base_idx())
                .unwrap_or(0);
            let is_signed = matches!(ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
            let gfx11 = is_gfx11_plus(e.isa);
            let (mnem, ds_op, glob_op): (&str, u32, u32) = match (op, is_signed) {
                (AtomicOp::Add, _) => (
                    "add_u32",
                    if has_dst { 0x20 } else { 0x00 },
                    if gfx11 { 0x35 } else { 0x42 },
                ),
                (AtomicOp::Min, true) => (
                    "min_i32",
                    if has_dst { 0x25 } else { 0x05 },
                    if gfx11 { 0x38 } else { 0x44 },
                ),
                (AtomicOp::Min, false) => (
                    "min_u32",
                    if has_dst { 0x27 } else { 0x07 },
                    if gfx11 { 0x39 } else { 0x45 },
                ),
                (AtomicOp::Max, true) => (
                    "max_i32",
                    if has_dst { 0x26 } else { 0x06 },
                    if gfx11 { 0x3A } else { 0x46 },
                ),
                (AtomicOp::Max, false) => (
                    "max_u32",
                    if has_dst { 0x28 } else { 0x08 },
                    if gfx11 { 0x3B } else { 0x47 },
                ),
                (AtomicOp::And, _) => (
                    "and_b32",
                    if has_dst { 0x29 } else { 0x09 },
                    if gfx11 { 0x3C } else { 0x48 },
                ),
                (AtomicOp::Or, _) => (
                    "or_b32",
                    if has_dst { 0x2A } else { 0x0A },
                    if gfx11 { 0x3D } else { 0x49 },
                ),
                (AtomicOp::Xor, _) => (
                    "xor_b32",
                    if has_dst { 0x2B } else { 0x0B },
                    if gfx11 { 0x3E } else { 0x4A },
                ),
                (AtomicOp::Exch, _) => (
                    "swap_b32",
                    0x2D,
                    if gfx11 { 0x33 } else { 0x40 },
                ),
                (AtomicOp::Cas, _) => (
                    "cmpswap_b32",
                    if has_dst { 0x30 } else { 0x10 },
                    if gfx11 { 0x34 } else { 0x41 },
                ),
            };
            if *space == AddressSpace::Shared {
                let vaddr = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    base,
                    SCRATCH_S0,
                    SCRATCH_V2,
                );
                let vdata = ensure_vgpr_with_scratch(
                    e,
                    alloc,
                    kernel.wave_mode,
                    val,
                    SCRATCH_S1,
                    SCRATCH_V0,
                );
                let shift = if gfx11 { 18 } else { 17 };
                let ds_vdst = if *op == AtomicOp::Exch && !has_dst {
                    SCRATCH_V3
                } else {
                    vdst
                };
                let vdata1 = if *op == AtomicOp::Cas {
                    cmp.as_ref()
                        .map(|c| {
                            ensure_vgpr_with_scratch(
                                e,
                                alloc,
                                kernel.wave_mode,
                                c,
                                SCRATCH_S2,
                                SCRATCH_V1,
                            )
                        })
                        .unwrap_or(vdata)
                } else {
                    0
                };
                let w0 = 0xD800_0000 | (ds_op << shift) | ((*offset as u32) & 0xffff);
                let w1 = (u32::from(ds_vdst) << 24)
                    | (u32::from(vdata1) << 16)
                    | (u32::from(vdata) << 8)
                    | u32::from(vaddr);
                e.emit2(w0, w1, format!("ds_{mnem} v{vaddr}, v{vdata} offset:{offset}"));
                e.lgkm_dirty = true;
            } else {
                // Materialize `vaddr` into `v[6:7]` FIRST so out-of-range offset carry math never clobbers `v[4:5]` `vdata`!
                let (vaddr, disp) = prepare_global_addr(e, alloc, kernel.wave_mode, base, *offset);
                let glob_vdata = if *op == AtomicOp::Cas {
                    let (v_lo, v_lit, v_desc) = load_operand_into_src0_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        val,
                        false,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    );
                    e.emit_v_mov_b32(SCRATCH_V0, v_lo, v_lit, &v_desc);
                    if let Some(c) = cmp {
                        let (c_lo, c_lit, c_desc) = load_operand_into_src0_with_scratch(
                            e,
                            alloc,
                            kernel.wave_mode,
                            c,
                            false,
                            SCRATCH_S2,
                            SCRATCH_V1,
                        );
                        e.emit_v_mov_b32(SCRATCH_V1, c_lo, c_lit, &c_desc);
                    } else {
                        e.emit_v_mov_b32(SCRATCH_V1, 128, None, "0");
                    }
                    SCRATCH_V0
                } else {
                    ensure_vgpr_with_scratch(
                        e,
                        alloc,
                        kernel.wave_mode,
                        val,
                        SCRATCH_S1,
                        SCRATCH_V0,
                    )
                };
                if e.isa.is_gfx12_family() {
                    let th = if has_dst { 1u32 << 20 } else { 0 };
                    let w0 = 0xEE00_0000 | (glob_op << 14) | 0x7C;
                    let w1 = u32::from(vdst) | th | (u32::from(glob_vdata) << 23);
                    let w2 = (((disp as u32) & 0x00FF_FFFF) << 8) | u32::from(vaddr);
                    e.emit3(
                        w0,
                        w1,
                        w2,
                        format!(
                            "global_atomic_{mnem} v{vdst}, v[{vaddr}:{}], v{glob_vdata}, off offset:{disp}",
                            vaddr + 1
                        ),
                    );
                } else {
                    let saddr_off: u32 = if gfx11 { 0x7C } else { 0x7F };
                    let w0 = if gfx11 {
                        let glc = if has_dst { 1 << 14 } else { 0 };
                        0xDC00_0000 | (glob_op << 18) | (2 << 16) | glc | ((disp as u32) & 0x1fff)
                    } else {
                        let sc0 = if has_dst { 1 << 16 } else { 0 };
                        0xDC00_0000 | (glob_op << 18) | (2 << 14) | sc0 | ((disp as u32) & 0x1fff)
                    };
                    let w1 = (u32::from(vdst) << 24)
                        | (saddr_off << 16)
                        | (u32::from(glob_vdata) << 8)
                        | u32::from(vaddr);
                    e.emit2(
                        w0,
                        w1,
                        format!(
                            "global_atomic_{mnem} v{vdst}, v[{vaddr}:{}], v{glob_vdata}, off offset:{disp}",
                            vaddr + 1
                        ),
                    );
                }
                e.vm_dirty = true;
                if let Some(d) = dst {
                    e.in_flight_vm_vregs.push(*d);
                }
            }
        }
        IrOp::WarpShuffle {
            dst,
            mode,
            src,
            lane_delta,
            width,
        } => {
            e.emit_waitcnt_all();
            let gfx11 = is_gfx11_plus(e.isa);
            let dst_reg = alloc.reg_map[*dst as usize];
            let (vdst, readfirst_sdst) = match dst_reg {
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => (v, None),
                PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => (SCRATCH_V0, Some(s)),
                PhysReg::Vcc => return Ok(()),
            };
            let vsrc = ensure_vgpr_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                src,
                SCRATCH_S0,
                SCRATCH_V0,
            );
            let delta_v = ensure_vgpr_with_scratch(
                e,
                alloc,
                kernel.wave_mode,
                lane_delta,
                SCRATCH_S1,
                SCRATCH_V2,
            );

            // Compute hardware lane ID into SCRATCH_V1.
            let mbcnt_lo = if gfx11 { 0x31F } else { 0x28C };
            e.emit_vop3_2src(
                mbcnt_lo,
                "v_mbcnt_lo_u32_b32",
                SCRATCH_V1,
                0xC1,
                0x80,
                "-1, 0 ; laneid lo",
            );
            if e.isa.native_wave_size() == 64 {
                let mbcnt_hi = if gfx11 { 0x320 } else { 0x28D };
                e.emit_vop3_2src(
                    mbcnt_hi,
                    "v_mbcnt_hi_u32_b32",
                    SCRATCH_V1,
                    0xC1,
                    256 + u32::from(SCRATCH_V1),
                    &format!("-1, v{SCRATCH_V1} ; laneid hi"),
                );
            }

            let eff_width = if width.is_power_of_two() && *width > 0 && *width <= 32 {
                *width
            } else {
                32
            };
            let emulated_w32 = e.isa.native_wave_size() == 64
                && kernel.wave_mode == WaveMode::EmulatedWave32OnWave64;
            let partitioned = emulated_w32 || eff_width < 32;
            if partitioned {
                let and_op = if gfx11 { 0x1B } else { 0x13 };
                let seg_mask = !(eff_width - 1);
                e.emit_s_mov_b32(
                    SCRATCH_S0,
                    seg_mask,
                    true,
                    &format!("{}", seg_mask as i32),
                );
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V3,
                    u32::from(SCRATCH_S0),
                    SCRATCH_V1,
                    &format!("s{SCRATCH_S0}, v{SCRATCH_V1} ; seg_base"),
                );
                let in_mask = eff_width - 1;
                e.emit_vop2(
                    and_op,
                    "v_and_b32",
                    SCRATCH_V1,
                    128 + in_mask,
                    SCRATCH_V1,
                    &format!("{in_mask}, v{SCRATCH_V1} ; in_seg"),
                );
            }

            // Compute target lane within sub-warp into SCRATCH_V2 from base SCRATCH_V1 and delta_v.
            let cnd_op = if gfx11 { 0x01 } else { 0x00 };
            let vcc_name = if e.isa.native_wave_size() == 32 {
                "vcc_lo"
            } else {
                "vcc"
            };
            match mode {
                ShuffleMode::Bfly => {
                    let xor_op = if gfx11 { 0x1D } else { 0x15 };
                    e.emit_vop2(
                        xor_op,
                        "v_xor_b32",
                        SCRATCH_V2,
                        256 + u32::from(delta_v),
                        SCRATCH_V1,
                        &format!("v{delta_v}, v{SCRATCH_V1}"),
                    );
                    if eff_width < 32 {
                        e.emit_s_mov_b32(SCRATCH_S1, eff_width, true, &format!("{eff_width}"));
                        let gt_u32 = if gfx11 { 0x4C } else { 0xCC };
                        e.emit_v_cmp(
                            gt_u32,
                            "v_cmp_gt_u32",
                            u32::from(SCRATCH_S1),
                            SCRATCH_V2,
                            &format!("s{SCRATCH_S1}, v{SCRATCH_V2}"),
                        );
                        e.emit_vop2(
                            cnd_op,
                            "v_cndmask_b32",
                            SCRATCH_V2,
                            256 + u32::from(SCRATCH_V1),
                            SCRATCH_V2,
                            &format!("v{SCRATCH_V1}, v{SCRATCH_V2}, {vcc_name}"),
                        );
                    }
                }
                ShuffleMode::Idx => {
                    let mask = eff_width.saturating_sub(1);
                    let and_op = if gfx11 { 0x1B } else { 0x13 };
                    e.emit_s_mov_b32(SCRATCH_S1, mask, true, &format!("{mask}"));
                    e.emit_vop2(
                        and_op,
                        "v_and_b32",
                        SCRATCH_V2,
                        u32::from(SCRATCH_S1),
                        delta_v,
                        &format!("s{SCRATCH_S1}, v{delta_v}"),
                    );
                }
                ShuffleMode::Down => {
                    e.emit_v_add_u32(
                        SCRATCH_V2,
                        256 + u32::from(SCRATCH_V1),
                        delta_v,
                        &format!("v{SCRATCH_V1}, v{delta_v}"),
                    );
                    e.emit_s_mov_b32(SCRATCH_S1, eff_width, true, &format!("{eff_width}"));
                    let gt_u32 = if gfx11 { 0x4C } else { 0xCC };
                    e.emit_v_cmp(
                        gt_u32,
                        "v_cmp_gt_u32",
                        u32::from(SCRATCH_S1),
                        SCRATCH_V2,
                        &format!("s{SCRATCH_S1}, v{SCRATCH_V2}"),
                    );
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        SCRATCH_V2,
                        256 + u32::from(SCRATCH_V1),
                        SCRATCH_V2,
                        &format!("v{SCRATCH_V1}, v{SCRATCH_V2}, {vcc_name}"),
                    );
                }
                ShuffleMode::Up => {
                    let ge_u32 = if gfx11 { 0x4E } else { 0xCE };
                    e.emit_v_cmp(
                        ge_u32,
                        "v_cmp_ge_u32",
                        256 + u32::from(SCRATCH_V1),
                        delta_v,
                        &format!("v{SCRATCH_V1}, v{delta_v}"),
                    );
                    let (sub_op, sub_mnem) = if gfx11 || e.isa == IsaTarget::Gfx1030 {
                        (0x26, "v_sub_nc_u32")
                    } else {
                        (0x35, "v_sub_u32")
                    };
                    e.emit_vop2(
                        sub_op,
                        sub_mnem,
                        SCRATCH_V2,
                        256 + u32::from(SCRATCH_V1),
                        delta_v,
                        &format!("v{SCRATCH_V1}, v{delta_v}"),
                    );
                    e.emit_vop2(
                        cnd_op,
                        "v_cndmask_b32",
                        SCRATCH_V2,
                        256 + u32::from(SCRATCH_V1),
                        SCRATCH_V2,
                        &format!("v{SCRATCH_V1}, v{SCRATCH_V2}, {vcc_name}"),
                    );
                }
            }

            let lshl_op = if gfx11 { 0x18 } else { 0x12 };
            if partitioned {
                let or_op = if gfx11 { 0x1C } else { 0x14 };
                e.emit_vop2(
                    or_op,
                    "v_or_b32",
                    SCRATCH_V1,
                    256 + u32::from(SCRATCH_V3),
                    SCRATCH_V2,
                    &format!("v{SCRATCH_V3}, v{SCRATCH_V2}"),
                );
                e.emit_vop2(
                    lshl_op,
                    "v_lshlrev_b32",
                    SCRATCH_V1,
                    128 + 2,
                    SCRATCH_V1,
                    &format!("2, v{SCRATCH_V1}"),
                );
            } else {
                e.emit_vop2(
                    lshl_op,
                    "v_lshlrev_b32",
                    SCRATCH_V1,
                    128 + 2,
                    SCRATCH_V2,
                    &format!("2, v{SCRATCH_V2}"),
                );
            }

            let w0 = if gfx11 {
                0xD800_0000 | (0xB3u32 << 18)
            } else {
                0xD800_0000 | (0x3Fu32 << 17)
            };
            let w1 = (u32::from(vdst) << 24) | (u32::from(vsrc) << 8) | u32::from(SCRATCH_V1);
            e.emit2(
                w0,
                w1,
                format!("ds_bpermute_b32 v{vdst}, v{SCRATCH_V1}, v{vsrc} ; {mode:?}"),
            );
            e.lgkm_dirty = true;
            if let Some(sdst) = readfirst_sdst {
                e.emit_waitcnt_lgkm();
                e.emit_v_readfirstlane_b32(sdst, vdst);
            }
        }
        IrOp::WarpVote {
            mode,
            dst,
            pred,
            negated,
        } => {
            e.emit_waitcnt_all();
            e.emit_restore_vcc_from_pred(alloc, *pred);
            let gfx11 = is_gfx11_plus(e.isa);
            let pr = alloc.reg_map[*dst as usize];
            if e.isa.native_wave_size() == 32 {
                // Compute active vote bitmask (or negated-failure mask for VoteMode::All) into SCRATCH_S0,
                // which simultaneously sets SCC = 1 iff result != 0.
                let use_andn2 = match mode {
                    VoteMode::All => !*negated,
                    VoteMode::Ballot | VoteMode::Any => *negated,
                };
                let (sop, smnem) = if use_andn2 {
                    (if gfx11 { 0x22 } else { 0x12 }, "s_andn2_b32")
                } else {
                    (if gfx11 { 0x16 } else { 0x0C }, "s_and_b32")
                };
                e.emit_sop2(
                    sop,
                    smnem,
                    SCRATCH_S0,
                    0x7E,
                    0x6A,
                    "exec_lo, vcc_lo",
                );
                match (mode, pr) {
                    (VoteMode::Ballot, PhysReg::Sgpr(s) | PhysReg::SgprPair(s)) => {
                        e.emit_s_mov_b32(
                            s,
                            u32::from(SCRATCH_S0),
                            false,
                            &format!("s{SCRATCH_S0} ; vote.Ballot"),
                        );
                    }
                    (VoteMode::Ballot, PhysReg::Vgpr(v) | PhysReg::VgprPair(v)) => {
                        e.emit_v_mov_b32(
                            v,
                            u32::from(SCRATCH_S0),
                            None,
                            &format!("s{SCRATCH_S0} ; vote.Ballot"),
                        );
                    }
                    (VoteMode::Any, PhysReg::Sgpr(s) | PhysReg::SgprPair(s)) => {
                        let csel_op = if gfx11 { 0x30 } else { 0x0A };
                        e.emit_sop2(csel_op, "s_cselect_b32", s, 0xC1, 0x80, "-1, 0");
                    }
                    (VoteMode::All, PhysReg::Sgpr(s) | PhysReg::SgprPair(s)) => {
                        let csel_op = if gfx11 { 0x30 } else { 0x0A };
                        e.emit_sop2(csel_op, "s_cselect_b32", s, 0x80, 0xC1, "0, -1");
                    }
                    (_, PhysReg::Vgpr(v) | PhysReg::VgprPair(v)) => {
                        e.emit_v_mov_b32(
                            v,
                            u32::from(SCRATCH_S0),
                            None,
                            &format!("s{SCRATCH_S0} ; vote.{mode:?}"),
                        );
                    }
                    (_, PhysReg::Vcc) => {}
                }
            } else {
                let use_andn2 = match mode {
                    VoteMode::All => !*negated,
                    VoteMode::Ballot | VoteMode::Any => *negated,
                };
                let (sop, smnem) = if use_andn2 {
                    (if gfx11 { 0x23 } else { 0x13 }, "s_andn2_b64")
                } else {
                    (if gfx11 { 0x17 } else { 0x0D }, "s_and_b64")
                };
                let w0 = 0x8000_0000
                    | (sop << 23)
                    | (u32::from(SCRATCH_S0) << 16)
                    | (0x6Au32 << 8)
                    | 0x7Eu32;
                e.emit1(
                    w0,
                    format!("{smnem} s[{SCRATCH_S0}:{}], exec, vcc", SCRATCH_S0 + 1),
                );
                match (mode, pr) {
                    (VoteMode::Ballot, PhysReg::Sgpr(s) | PhysReg::SgprPair(s)) => {
                        e.emit_s_mov_b32(
                            s,
                            u32::from(SCRATCH_S0),
                            false,
                            &format!("s{SCRATCH_S0} ; vote.Ballot"),
                        );
                    }
                    (VoteMode::Ballot, PhysReg::Vgpr(v) | PhysReg::VgprPair(v)) => {
                        e.emit_v_mov_b32(
                            v,
                            u32::from(SCRATCH_S0),
                            None,
                            &format!("s{SCRATCH_S0} ; vote.Ballot"),
                        );
                    }
                    (VoteMode::Any, PhysReg::SgprPair(s) | PhysReg::Sgpr(s)) => {
                        let csel_op = if gfx11 { 0x31u32 } else { 0x0Bu32 };
                        let csel_w0 = 0x8000_0000
                            | (csel_op << 23)
                            | (u32::from(s) << 16)
                            | (0x80u32 << 8)
                            | 0xC1u32;
                        e.emit1(csel_w0, format!("s_cselect_b64 s[{s}:{}], -1, 0", s + 1));
                    }
                    (VoteMode::All, PhysReg::SgprPair(s) | PhysReg::Sgpr(s)) => {
                        let csel_op = if gfx11 { 0x31u32 } else { 0x0Bu32 };
                        let csel_w0 = 0x8000_0000
                            | (csel_op << 23)
                            | (u32::from(s) << 16)
                            | (0xC1u32 << 8)
                            | 0x80u32;
                        e.emit1(csel_w0, format!("s_cselect_b64 s[{s}:{}], 0, -1", s + 1));
                    }
                    (_, PhysReg::Vgpr(v) | PhysReg::VgprPair(v)) => {
                        e.emit_v_mov_b32(
                            v,
                            u32::from(SCRATCH_S0),
                            None,
                            &format!("s{SCRATCH_S0} ; vote.{mode:?}"),
                        );
                    }
                    (_, PhysReg::Vcc) => {}
                }
            }
        }
        IrOp::MmaSync { .. } => {
            return Err(CompileError::LoweringError(
                "mma.sync requires Tier 1 LLVM hardware lowering".to_owned(),
            ));
        }
        IrOp::Return => {
            e.emit_s_endpgm();
        }
    }
    Ok(())
}

fn encode_u32_src0(val: u32) -> (u32, Option<u32>, String) {
    let signed = val as i32;
    if val <= 64 {
        (128 + val, None, val.to_string())
    } else if (-16..=-1).contains(&signed) {
        let enc = (192 - signed) as u32;
        (enc, None, signed.to_string())
    } else {
        (0xFF, Some(val), format!("0x{val:x}"))
    }
}

fn ptx_prmt_sel_to_v_perm(ptx_sel: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4 {
        let nib = (ptx_sel >> (i * 4)) & 0x0f;
        let perm_byte = if nib < 8 {
            nib
        } else {
            0x08 + ((nib - 8) >> 1)
        };
        out |= perm_byte << (i * 8);
    }
    out
}

fn resolve_src0_hi(alloc: &KernelAllocation, op: &IrOperand) -> (u32, Option<u32>, String) {
    match op {
        IrOperand::Reg(r) => match alloc.reg_map[*r as usize] {
            PhysReg::SgprPair(s) => (u32::from(s + 1), None, format!("s{}", s + 1)),
            PhysReg::VgprPair(v) => (256 + u32::from(v + 1), None, format!("v{}", v + 1)),
            PhysReg::Sgpr(_) | PhysReg::Vgpr(_) => (128, None, "0".to_owned()),
            PhysReg::Vcc => (107, None, "vcc_hi".to_owned()),
        },
        IrOperand::ImmU64(v) => encode_u32_src0((*v >> 32) as u32),
        IrOperand::ImmI64(v) => encode_u32_src0(((*v as u64) >> 32) as u32),
        IrOperand::ImmF64(f) => encode_u32_src0((f.to_bits() >> 32) as u32),
        _ => (128, None, "0".to_owned()),
    }
}

fn materialize_hi_in_sgpr(e: &mut Emitter, hi: (u32, Option<u32>, String), scratch_s: u8) -> u8 {
    if let Some(lit) = hi.1 {
        e.emit_s_mov_b32(scratch_s, lit, true, &hi.2);
        scratch_s
    } else if hi.0 < 108 {
        hi.0 as u8
    } else if hi.0 >= 256 {
        e.emit_v_readfirstlane_b32(scratch_s, (hi.0 - 256) as u8);
        scratch_s
    } else {
        e.emit_s_mov_b32(scratch_s, hi.0, false, &hi.2);
        scratch_s
    }
}

fn emit_mov_value(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    dst: u32,
    ty: IrType,
    src: &IrOperand,
) {
    let dst_reg = alloc.reg_map[dst as usize];
    let is_f64 = ty == IrType::F64;
    let (enc, lit, desc) = load_operand_into_src0_with_scratch(
        e,
        alloc,
        wave_mode,
        src,
        is_f64,
        SCRATCH_S0,
        SCRATCH_V0,
    );
    match dst_reg {
        PhysReg::Sgpr(s) => {
            if let Some(val) = lit {
                e.emit_s_mov_b32(s, val, true, &desc);
            } else if enc >= 256 {
                e.emit_v_readfirstlane_b32(s, (enc - 256) as u8);
            } else {
                e.emit_s_mov_b32(s, enc, false, &desc);
            }
        }
        PhysReg::SgprPair(s) => {
            let (hi_enc, hi_lit, hi_desc) = resolve_src0_hi(alloc, src);
            if let Some(val) = lit {
                e.emit_s_mov_b32(s, val, true, &desc);
            } else if enc >= 256 {
                e.emit_v_readfirstlane_b32(s, (enc - 256) as u8);
            } else {
                e.emit_s_mov_b32(s, enc, false, &desc);
            }
            if let Some(hval) = hi_lit {
                e.emit_s_mov_b32(s + 1, hval, true, &hi_desc);
            } else if hi_enc >= 256 {
                e.emit_v_readfirstlane_b32(s + 1, (hi_enc - 256) as u8);
            } else {
                e.emit_s_mov_b32(s + 1, hi_enc, false, &hi_desc);
            }
        }
        PhysReg::Vgpr(v) => {
            e.emit_v_mov_b32(v, enc, lit, &desc);
        }
        PhysReg::VgprPair(v) => {
            let (hi_enc, hi_lit, hi_desc) = resolve_src0_hi(alloc, src);
            e.emit_v_mov_b32(v, enc, lit, &desc);
            e.emit_v_mov_b32(v + 1, hi_enc, hi_lit, &hi_desc);
        }
        PhysReg::Vcc => {}
    }
}

fn emit_f32_to_bf16_rne(e: &mut Emitter, vdst: u8, vsrc: u8) {
    let gfx11 = is_gfx11_plus(e.isa);
    let bfe_op = if gfx11 { 0x210 } else { 0x1C8 };
    let lshr_op = if gfx11 { 0x19 } else { 0x10 };
    // `SCRATCH_V1 = (x >> 16) & 1`
    e.emit_vop3(
        bfe_op,
        "v_bfe_u32",
        SCRATCH_V1,
        256 + u32::from(vsrc),
        128 + 16,
        128 + 1,
        &format!("v{vsrc}, 16, 1 ; bf16 lsb"),
    );
    e.emit_s_mov_b32(SCRATCH_S0, 0x7FFF, true, "0x7fff");
    e.emit_v_add_u32(
        SCRATCH_V1,
        u32::from(SCRATCH_S0),
        SCRATCH_V1,
        &format!("s{SCRATCH_S0}, v{SCRATCH_V1}"),
    );
    e.emit_v_add_u32(
        SCRATCH_V1,
        256 + u32::from(vsrc),
        SCRATCH_V1,
        &format!("v{vsrc}, v{SCRATCH_V1}"),
    );
    e.emit_vop2(
        lshr_op,
        "v_lshrrev_b32",
        vdst,
        128 + 16,
        SCRATCH_V1,
        &format!("16, v{SCRATCH_V1} ; bf16 rne"),
    );
}

fn emit_cvt_op(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    dst: u32,
    dst_ty: IrType,
    src_ty: IrType,
    src: &IrOperand,
) {
    let dst_reg = alloc.reg_map[dst as usize];
    let gfx11 = is_gfx11_plus(e.isa);

    // 64-bit integer widening (`U32/I32/U16/I16 -> U64/I64`)
    if matches!(dst_ty, IrType::U64 | IrType::I64) && !src_ty.is_float() {
        let src_signed = matches!(src_ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
        match dst_reg {
            PhysReg::VgprPair(vdst) => {
                let vsrc =
                    ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
                let lo_v = match src_ty {
                    IrType::I16 => {
                        let bfe = if gfx11 { 0x211 } else { 0x1C9 };
                        e.emit_vop3(
                            bfe,
                            "v_bfe_i32",
                            vdst,
                            256 + u32::from(vsrc),
                            128,
                            128 + 16,
                            &format!("v{vsrc}, 0, 16"),
                        );
                        vdst
                    }
                    IrType::U16 => {
                        let bfe = if gfx11 { 0x210 } else { 0x1C8 };
                        e.emit_vop3(
                            bfe,
                            "v_bfe_u32",
                            vdst,
                            256 + u32::from(vsrc),
                            128,
                            128 + 16,
                            &format!("v{vsrc}, 0, 16"),
                        );
                        vdst
                    }
                    _ => {
                        if vsrc != vdst {
                            e.emit_v_mov_b32(
                                vdst,
                                256 + u32::from(vsrc),
                                None,
                                &format!("v{vsrc}"),
                            );
                        }
                        vdst
                    }
                };
                if matches!(src_ty, IrType::U64 | IrType::I64) {
                    let hi = resolve_src0_hi(alloc, src);
                    e.emit_v_mov_b32(vdst + 1, hi.0, hi.1, &hi.2);
                } else if src_signed {
                    let ashr_op = if gfx11 { 0x1A } else { 0x11 };
                    e.emit_vop2(
                        ashr_op,
                        "v_ashrrev_i32",
                        vdst + 1,
                        128 + 31,
                        lo_v,
                        &format!("31, v{lo_v}"),
                    );
                } else {
                    e.emit_v_mov_b32(vdst + 1, 128, None, "0");
                }
                return;
            }
            PhysReg::SgprPair(sdst) => {
                emit_mov_value(e, alloc, wave_mode, dst, dst_ty, src);
                if !matches!(src_ty, IrType::U64 | IrType::I64) && src_signed {
                    let ashr_op = if gfx11 { 0x0C } else { 0x20 };
                    e.emit_sop2(
                        ashr_op,
                        "s_ashr_i32",
                        sdst + 1,
                        sdst,
                        128 + 31,
                        &format!("s{sdst}, 31"),
                    );
                }
                return;
            }
            _ => {}
        }
    }

    let (vdst, readfirst_sdst) = match dst_reg {
        PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => (v, None),
        PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => (SCRATCH_V0, Some(s)),
        PhysReg::Vcc => return,
    };

    match (dst_ty, src_ty) {
        (IrType::F32, IrType::F16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            e.emit_vop1(
                0x0B,
                "v_cvt_f32_f16",
                vdst,
                256 + u32::from(vsrc),
                &format!("v{vsrc}"),
            );
        }
        (IrType::F16, IrType::F32) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            e.emit_vop1(
                0x0A,
                "v_cvt_f16_f32",
                vdst,
                256 + u32::from(vsrc),
                &format!("v{vsrc}"),
            );
        }
        (IrType::F32, IrType::Bf16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let lshl_op = if gfx11 { 0x18 } else { 0x12 };
            e.emit_vop2(
                lshl_op,
                "v_lshlrev_b32",
                vdst,
                128 + 16,
                vsrc,
                &format!("16, v{vsrc} ; bf16->f32"),
            );
        }
        (IrType::Bf16, IrType::F32) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            emit_f32_to_bf16_rne(e, vdst, vsrc);
        }
        (IrType::Bf16, IrType::F16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            e.emit_vop1(
                0x0B,
                "v_cvt_f32_f16",
                SCRATCH_V0,
                256 + u32::from(vsrc),
                &format!("v{vsrc}"),
            );
            emit_f32_to_bf16_rne(e, vdst, SCRATCH_V0);
        }
        (IrType::F16, IrType::Bf16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let lshl_op = if gfx11 { 0x18 } else { 0x12 };
            e.emit_vop2(
                lshl_op,
                "v_lshlrev_b32",
                SCRATCH_V0,
                128 + 16,
                vsrc,
                &format!("16, v{vsrc}"),
            );
            e.emit_vop1(
                0x0A,
                "v_cvt_f16_f32",
                vdst,
                256 + u32::from(SCRATCH_V0),
                &format!("v{SCRATCH_V0}"),
            );
        }
        (IrType::I32, IrType::I16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let bfe = if gfx11 { 0x211 } else { 0x1C9 };
            e.emit_vop3(
                bfe,
                "v_bfe_i32",
                vdst,
                256 + u32::from(vsrc),
                128,
                128 + 16,
                &format!("v{vsrc}, 0, 16"),
            );
        }
        (IrType::U32 | IrType::I32, IrType::U16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let bfe = if gfx11 { 0x210 } else { 0x1C8 };
            e.emit_vop3(
                bfe,
                "v_bfe_u32",
                vdst,
                256 + u32::from(vsrc),
                128,
                128 + 16,
                &format!("v{vsrc}, 0, 16"),
            );
        }
        (IrType::F32, IrType::I16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let bfe = if gfx11 { 0x211 } else { 0x1C9 };
            e.emit_vop3(
                bfe,
                "v_bfe_i32",
                SCRATCH_V0,
                256 + u32::from(vsrc),
                128,
                128 + 16,
                &format!("v{vsrc}, 0, 16"),
            );
            e.emit_vop1(
                0x05,
                "v_cvt_f32_i32",
                vdst,
                256 + u32::from(SCRATCH_V0),
                &format!("v{SCRATCH_V0}"),
            );
        }
        (IrType::F32, IrType::U16) => {
            let vsrc = ensure_vgpr_with_scratch(e, alloc, wave_mode, src, SCRATCH_S0, SCRATCH_V0);
            let bfe = if gfx11 { 0x210 } else { 0x1C8 };
            e.emit_vop3(
                bfe,
                "v_bfe_u32",
                SCRATCH_V0,
                256 + u32::from(vsrc),
                128,
                128 + 16,
                &format!("v{vsrc}, 0, 16"),
            );
            e.emit_vop1(
                0x06,
                "v_cvt_f32_u32",
                vdst,
                256 + u32::from(SCRATCH_V0),
                &format!("v{SCRATCH_V0}"),
            );
        }
        _ => {
            let (enc, lit, desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                wave_mode,
                src,
                false,
                SCRATCH_S0,
                SCRATCH_V0,
            );
            if let Some(l) = lit {
                e.emit_s_mov_b32(SCRATCH_S0, l, true, &desc);
            }
            let src_enc = if lit.is_some() {
                u32::from(SCRATCH_S0)
            } else {
                enc
            };
            let (op, mnem) = match (dst_ty, src_ty) {
                (IrType::F32, IrType::I32) => (0x05, "v_cvt_f32_i32"),
                (IrType::F32, IrType::U32) => (0x06, "v_cvt_f32_u32"),
                (IrType::U32 | IrType::U16, IrType::F32) => (0x07, "v_cvt_u32_f32"),
                (IrType::I32 | IrType::I16, IrType::F32) => (0x08, "v_cvt_i32_f32"),
                _ => (0x01, "v_mov_b32"),
            };
            e.emit_vop1(op, mnem, vdst, src_enc, &desc);
        }
    }

    if let Some(sdst) = readfirst_sdst {
        e.emit_v_readfirstlane_b32(sdst, vdst);
        if matches!(dst_reg, PhysReg::SgprPair(_)) {
            e.emit_s_mov_b32(sdst + 1, 0, true, "0");
        }
    }
}

fn load_operand_into_src0_with_scratch(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    op: &IrOperand,
    as_f64_bits: bool,
    scratch_s: u8,
    scratch_v: u8,
) -> (u32, Option<u32>, String) {
    match op {
        IrOperand::Reg(r) => {
            let pr = alloc.reg_map[*r as usize];
            match pr {
                PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => (u32::from(s), None, format!("s{s}")),
                PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => {
                    (256 + u32::from(v), None, format!("v{v}"))
                }
                PhysReg::Vcc => (106, None, "vcc".to_owned()),
            }
        }
        IrOperand::Special(sp) => {
            let (enc, desc) = special_src0(e, wave_mode, *sp, scratch_s, scratch_v);
            (enc, None, desc)
        }
        IrOperand::ImmU64(v) => encode_u32_src0(*v as u32),
        IrOperand::ImmI64(v) => encode_u32_src0((*v as i32) as u32),
        IrOperand::ImmF64(f) => {
            if as_f64_bits {
                encode_u32_src0(f.to_bits() as u32)
            } else {
                let bits = (*f as f32).to_bits();
                (0xFF, Some(bits), format!("{f}"))
            }
        }
        IrOperand::SharedOffset(off) | IrOperand::LocalOffset(off) => {
            if *off <= 64 {
                (128 + *off, None, format!("off+{off}"))
            } else {
                (0xFF, Some(*off), format!("off+{off}"))
            }
        }
        IrOperand::Param(p) => (128 + (*p).min(64), None, format!("param{p}")),
    }
}

fn special_src0(
    e: &mut Emitter,
    wave_mode: WaveMode,
    sp: SpecialReg,
    scratch_s: u8,
    scratch_v: u8,
) -> (u32, String) {
    match sp {
        SpecialReg::TidX => (256, "v0 ; tid.x".to_owned()),
        SpecialReg::TidY => (257, "v1 ; tid.y".to_owned()),
        SpecialReg::TidZ => (258, "v2 ; tid.z".to_owned()),
        SpecialReg::CtaIdX => (4, "s4 ; ctaid.x".to_owned()),
        SpecialReg::CtaIdY => (5, "s5 ; ctaid.y".to_owned()),
        SpecialReg::CtaIdZ => (6, "s6 ; ctaid.z".to_owned()),
        SpecialReg::NtidX => {
            // HSA dispatch packet `workgroup_size_x` (u16) is bits [15:0] at offset 4 in s[0:1] (`DISPATCH_PTR`)
            e.emit_s_load(scratch_s, 0, 4, false);
            e.emit_waitcnt_lgkm();
            let and_op = if is_gfx11_plus(e.isa) { 0x16 } else { 0x0C };
            e.emit_sop2_lit(
                and_op,
                "s_and_b32",
                scratch_s,
                scratch_s,
                0x0000_FFFF,
                &format!("s{scratch_s}, 0xffff ; ntid.x"),
            );
            (u32::from(scratch_s), format!("s{scratch_s} ; ntid.x"))
        }
        SpecialReg::NtidY => {
            // HSA dispatch packet `workgroup_size_y` (u16) is bits [31:16] of the dword at SMEM offset 4
            e.emit_s_load(scratch_s, 0, 4, false);
            e.emit_waitcnt_lgkm();
            let lshr_op = if is_gfx11_plus(e.isa) { 0x0A } else { 0x1E };
            e.emit_sop2(
                lshr_op,
                "s_lshr_b32",
                scratch_s,
                scratch_s,
                128 + 16,
                &format!("s{scratch_s}, 16 ; ntid.y"),
            );
            (u32::from(scratch_s), format!("s{scratch_s} ; ntid.y"))
        }
        SpecialReg::NtidZ => {
            // HSA dispatch packet `workgroup_size_z` (u16) is bits [15:0] of the dword at SMEM offset 8
            e.emit_s_load(scratch_s, 0, 8, false);
            e.emit_waitcnt_lgkm();
            let and_op = if is_gfx11_plus(e.isa) { 0x16 } else { 0x0C };
            e.emit_sop2_lit(
                and_op,
                "s_and_b32",
                scratch_s,
                scratch_s,
                0x0000_FFFF,
                &format!("s{scratch_s}, 0xffff ; ntid.z"),
            );
            (u32::from(scratch_s), format!("s{scratch_s} ; ntid.z"))
        }
        SpecialReg::NctaIdX => (16, "s16 ; nctaid.x".to_owned()),
        SpecialReg::NctaIdY => (17, "s17 ; nctaid.y".to_owned()),
        SpecialReg::NctaIdZ => (18, "s18 ; nctaid.z".to_owned()),
        SpecialReg::LaneId => {
            let gfx11 = is_gfx11_plus(e.isa);
            let mbcnt_lo = if gfx11 { 0x31F } else { 0x28C };
            e.emit_vop3_2src(
                mbcnt_lo,
                "v_mbcnt_lo_u32_b32",
                scratch_v,
                0xC1,
                0x80,
                "-1, 0 ; laneid lo",
            );
            if e.isa.native_wave_size() == 64 {
                let mbcnt_hi = if gfx11 { 0x320 } else { 0x28D };
                e.emit_vop3_2src(
                    mbcnt_hi,
                    "v_mbcnt_hi_u32_b32",
                    scratch_v,
                    0xC1,
                    256 + u32::from(scratch_v),
                    &format!("-1, v{scratch_v} ; laneid hi"),
                );
                if wave_mode == WaveMode::EmulatedWave32OnWave64 {
                    let and_op = if gfx11 { 0x1B } else { 0x13 };
                    e.emit_vop2(
                        and_op,
                        "v_and_b32",
                        scratch_v,
                        128 + 31,
                        scratch_v,
                        &format!("31, v{scratch_v} ; laneid & 31"),
                    );
                }
            }
            (256 + u32::from(scratch_v), format!("v{scratch_v} ; laneid"))
        }
    }
}

fn operand_to_vop3_src(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    op: &IrOperand,
    scratch_s: u8,
    scratch_v: u8,
) -> u32 {
    let (enc, lit, desc) =
        load_operand_into_src0_with_scratch(e, alloc, wave_mode, op, false, scratch_s, scratch_v);
    if let Some(l) = lit {
        e.emit_v_mov_b32(scratch_v, 0xFF, Some(l), &desc);
        256 + u32::from(scratch_v)
    } else {
        enc
    }
}

fn ensure_vgpr_with_scratch(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    op: &IrOperand,
    scratch_s: u8,
    scratch_v: u8,
) -> u8 {
    ensure_vgpr_lo_for_ty(e, alloc, wave_mode, op, false, scratch_s, scratch_v)
}

fn ensure_vgpr_lo_for_ty(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    op: &IrOperand,
    as_f64_bits: bool,
    scratch_s: u8,
    scratch_v: u8,
) -> u8 {
    match op {
        IrOperand::Reg(r) => match alloc.reg_map[*r as usize] {
            PhysReg::Vgpr(v) | PhysReg::VgprPair(v) => v,
            PhysReg::Sgpr(s) | PhysReg::SgprPair(s) => {
                e.emit_v_mov_b32(scratch_v, u32::from(s), None, &format!("s{s}"));
                scratch_v
            }
            PhysReg::Vcc => {
                e.emit_v_mov_b32(scratch_v, 106, None, "vcc_lo");
                scratch_v
            }
        },
        _ => {
            let (enc, lit, desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                wave_mode,
                op,
                as_f64_bits,
                scratch_s,
                scratch_v,
            );
            if enc != 256 + u32::from(scratch_v) {
                e.emit_v_mov_b32(scratch_v, enc, lit, &desc);
            }
            scratch_v
        }
    }
}

fn ensure_vgpr_pair_for_ty(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    op: &IrOperand,
    as_f64_bits: bool,
    scratch_s: u8,
    scratch_pair: u8,
) -> u8 {
    match op {
        IrOperand::Reg(r) => match alloc.reg_map[*r as usize] {
            PhysReg::VgprPair(v) => v,
            PhysReg::SgprPair(s) => {
                e.emit_v_mov_b32(scratch_pair, u32::from(s), None, &format!("s{s}"));
                e.emit_v_mov_b32(
                    scratch_pair + 1,
                    u32::from(s + 1),
                    None,
                    &format!("s{}", s + 1),
                );
                scratch_pair
            }
            PhysReg::Vgpr(v) => {
                e.emit_v_mov_b32(scratch_pair, 256 + u32::from(v), None, &format!("v{v}"));
                e.emit_v_mov_b32(scratch_pair + 1, 128, None, "0");
                scratch_pair
            }
            PhysReg::Sgpr(s) => {
                e.emit_v_mov_b32(scratch_pair, u32::from(s), None, &format!("s{s}"));
                e.emit_v_mov_b32(scratch_pair + 1, 128, None, "0");
                scratch_pair
            }
            PhysReg::Vcc => {
                e.emit_v_mov_b32(scratch_pair, 106, None, "vcc_lo");
                e.emit_v_mov_b32(scratch_pair + 1, 107, None, "vcc_hi");
                scratch_pair
            }
        },
        _ => {
            let (lo_enc, lo_lit, lo_desc) = load_operand_into_src0_with_scratch(
                e,
                alloc,
                wave_mode,
                op,
                as_f64_bits,
                scratch_s,
                scratch_pair,
            );
            if lo_enc != 256 + u32::from(scratch_pair) {
                e.emit_v_mov_b32(scratch_pair, lo_enc, lo_lit, &lo_desc);
            }
            let (hi_enc, hi_lit, hi_desc) = resolve_src0_hi(alloc, op);
            e.emit_v_mov_b32(scratch_pair + 1, hi_enc, hi_lit, &hi_desc);
            scratch_pair
        }
    }
}

fn prepare_global_addr(
    e: &mut Emitter,
    alloc: &KernelAllocation,
    wave_mode: WaveMode,
    base: &IrOperand,
    offset: i64,
) -> (u8, i64) {
    let fits_simm = if e.isa == IsaTarget::Gfx1030 {
        (-2048..=2047).contains(&offset)
    } else {
        (-4096..=4095).contains(&offset)
    };
    if fits_simm {
        let vaddr =
            ensure_vgpr_pair_for_ty(e, alloc, wave_mode, base, false, SCRATCH_S0, SCRATCH_V2);
        return (vaddr, offset);
    }

    let base_v = ensure_vgpr_pair_for_ty(e, alloc, wave_mode, base, false, SCRATCH_S0, SCRATCH_V2);
    let off_u64 = offset as u64;
    let off_lo = off_u64 as u32;
    let off_hi = (off_u64 >> 32) as u32;
    e.emit_s_mov_b32(SCRATCH_S0, off_lo, true, &format!("0x{off_lo:x}"));
    e.emit_v_add_co_u32(
        SCRATCH_V2,
        u32::from(SCRATCH_S0),
        256 + u32::from(base_v),
        &format!("s{SCRATCH_S0}, v{base_v} ; global off lo"),
    );
    let (hi_enc, hi_lit, hi_desc) = encode_u32_src0(off_hi);
    let off_hi_vsrc = if hi_lit.is_some() {
        e.emit_v_mov_b32(SCRATCH_V1, hi_enc, hi_lit, &hi_desc);
        256 + u32::from(SCRATCH_V1)
    } else {
        hi_enc
    };
    e.emit_v_add_co_ci_u32(
        SCRATCH_V3,
        256 + u32::from(base_v + 1),
        off_hi_vsrc,
        &format!("v{}, {hi_desc}, vcc ; global off hi", base_v + 1),
    );
    (SCRATCH_V2, 0)
}

impl IrType {
    const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }
}

/// Decodes and validates Tier 0 binary AMDGPU machine code:
/// - Checks 4-byte instruction alignment and 32/64-bit encoding boundaries
/// - Verifies `GLOBAL` instructions carry exact `saddr` off-sentinels (`0x7C` GFX11+, `0x7F` GFX9/10)
/// - Verifies all SOPP branch targets land on valid instruction boundaries
/// - Verifies the final instruction is the exact target `s_endpgm`
pub fn verify_encoded_machine_code(
    code: &[u8],
    isa: IsaTarget,
) -> Result<Vec<DecodedInst>, CompileError> {
    if code.is_empty() || !code.len().is_multiple_of(4) {
        return Err(CompileError::LoweringError(
            "machine code length must be a non-zero multiple of 4 bytes".to_owned(),
        ));
    }

    let mut dwords = Vec::with_capacity(code.len() / 4);
    for chunk in code.chunks_exact(4) {
        dwords.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let expected_saddr: u8 = if is_gfx11_plus(isa) { 0x7C } else { 0x7F };
    let expected_endpgm: u32 = if is_gfx11_plus(isa) {
        0xBFB0_0000
    } else {
        0xBF81_0000
    };

    let mut decoded = Vec::new();
    let mut inst_starts = std::collections::HashSet::new();
    let mut branch_targets: Vec<isize> = Vec::new();
    let mut idx = 0usize;

    while idx < dwords.len() {
        let byte_offset = idx * 4;
        inst_starts.insert(byte_offset);
        let w0 = dwords[idx];

        if (w0 >> 24) == 0xEE && isa.is_gfx12_family() {
            if idx + 2 >= dwords.len() {
                return Err(CompileError::LoweringError(format!(
                    "truncated 96-bit VFLAT instruction at byte 0x{byte_offset:04x}"
                )));
            }
            let saddr = (w0 & 0x7F) as u8;
            if saddr != expected_saddr {
                return Err(CompileError::LoweringError(format!(
                    "VFLAT instruction at 0x{byte_offset:04x} has saddr=0x{saddr:02X}, expected 0x{expected_saddr:02X}"
                )));
            }
            let second = dwords[idx + 1];
            idx += 3;
            decoded.push(DecodedInst {
                byte_offset,
                len_bytes: 12,
                format: "VFLAT",
                w0,
                w1: Some(second),
            });
            continue;
        }

        let (format, is_64) = if (w0 >> 26) == 0b111101 || (w0 >> 26) == 0b110000 {
            ("SMEM", true)
        } else if (w0 >> 26) == 0b110101
            || (w0 >> 26) == 0b110100
            || (w0 >> 26) == 0b110011
        {
            ("VOP3", true)
        } else if (w0 >> 26) == 0b110111 {
            ("GLOBAL", true)
        } else if (w0 >> 26) == 0b110110 {
            ("DS", true)
        } else if (w0 >> 23) == 0b1_0111_1111 {
            let op_sopp = (w0 >> 16) & 0x7F;
            let is_br = if is_gfx11_plus(isa) {
                matches!(op_sopp, 0x20..=0x2B)
            } else {
                matches!(op_sopp, 0x02..=0x09)
            };
            if is_br {
                let simm16 = (w0 & 0xFFFF) as i16;
                let target_dw = (idx as isize) + 1 + isize::from(simm16);
                branch_targets.push(target_dw);
            }
            ("SOPP", false)
        } else if (w0 >> 23) == 0b1_0111_1101 {
            let ssrc0 = w0 & 0xFF;
            ("SOP1", ssrc0 == 0xFF)
        } else if (w0 >> 25) == 0b011_1110 {
            let src0 = w0 & 0x1FF;
            ("VOPC", src0 == 0xFF)
        } else if (w0 >> 25) == 0b011_1111 {
            let src0 = w0 & 0x1FF;
            ("VOP1", src0 == 0xFF)
        } else if (w0 >> 30) == 0b10 {
            let ssrc0 = w0 & 0xFF;
            let ssrc1 = (w0 >> 8) & 0xFF;
            ("SOP2", ssrc0 == 0xFF || ssrc1 == 0xFF)
        } else if (w0 >> 31) == 0 {
            let src0 = w0 & 0x1FF;
            ("VOP2", src0 == 0xFF)
        } else {
            return Err(CompileError::LoweringError(format!(
                "unrecognized AMDGPU opcode 0x{w0:08X} at byte 0x{byte_offset:04x}"
            )));
        };

        let w1 = if is_64 {
            if idx + 1 >= dwords.len() {
                return Err(CompileError::LoweringError(format!(
                    "truncated 64-bit {format} instruction at byte 0x{byte_offset:04x}"
                )));
            }
            let second = dwords[idx + 1];
            if format == "GLOBAL" {
                let saddr = ((second >> 16) & 0x7F) as u8;
                if saddr != expected_saddr {
                    return Err(CompileError::LoweringError(format!(
                        "GLOBAL instruction at 0x{byte_offset:04x} has saddr=0x{saddr:02X}, expected 0x{expected_saddr:02X}"
                    )));
                }
            }
            idx += 2;
            Some(second)
        } else {
            idx += 1;
            None
        };

        decoded.push(DecodedInst {
            byte_offset,
            len_bytes: if is_64 { 8 } else { 4 },
            format,
            w0,
            w1,
        });
    }

    for target_dw in branch_targets {
        if target_dw < 0 {
            return Err(CompileError::LoweringError(
                "SOPP branch targets negative offset".to_owned(),
            ));
        }
        let target_byte = (target_dw as usize) * 4;
        if !inst_starts.contains(&target_byte) {
            return Err(CompileError::LoweringError(format!(
                "SOPP branch target byte 0x{target_byte:04x} is not an instruction boundary"
            )));
        }
    }

    let last = decoded.last().ok_or_else(|| {
        CompileError::LoweringError("machine code decoded zero instructions".to_owned())
    })?;
    if last.w0 != expected_endpgm {
        return Err(CompileError::LoweringError(format!(
            "final instruction 0x{:08X} is not expected s_endpgm (0x{expected_endpgm:08X})",
            last.w0
        )));
    }

    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        disassemble_hsaco_with_objdump, lower_ptx_to_ir, parse_ptx, Compiler, TierPolicy,
    };
    use std::path::Path;
    use std::process::Command;

    const GEMM_2D_MULTI_PRED_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64

        .visible .entry amda_gemm_f32(
            .param .u64 A_ptr,
            .param .u64 B_ptr,
            .param .u64 C_ptr,
            .param .u32 m,
            .param .u32 n,
            .param .u32 k,
            .param .u32 lda,
            .param .u32 ldb,
            .param .u32 ldc,
            .param .u32 stride_a,
            .param .u32 stride_b,
            .param .u32 stride_c,
            .param .u32 trans_a,
            .param .u32 trans_b,
            .param .f32 alpha,
            .param .f32 beta
        )
        {
            .reg .pred %p<6>;
            .reg .f32 %f<8>;
            .reg .b32 %r<28>;
            .reg .b64 %rd<12>;

            ld.param.u64 %rd1, [A_ptr];
            ld.param.u64 %rd2, [B_ptr];
            ld.param.u64 %rd3, [C_ptr];
            ld.param.u32 %r1, [m];
            ld.param.u32 %r2, [n];
            ld.param.u32 %r3, [k];
            ld.param.u32 %r4, [lda];
            ld.param.u32 %r5, [ldb];
            ld.param.u32 %r6, [ldc];
            ld.param.u32 %r7, [stride_a];
            ld.param.u32 %r8, [stride_b];
            ld.param.u32 %r9, [stride_c];
            ld.param.u32 %r10, [trans_a];
            ld.param.u32 %r11, [trans_b];
            ld.param.f32 %f1, [alpha];
            ld.param.f32 %f2, [beta];

            mov.u32 %r12, %ctaid.x;
            mov.u32 %r13, %tid.x;
            mad.lo.u32 %r14, %r12, 16, %r13;
            mov.u32 %r12, %ctaid.y;
            mov.u32 %r13, %tid.y;
            mad.lo.u32 %r15, %r12, 16, %r13;
            mov.u32 %r16, %ctaid.z;

            setp.ge.u32 %p1, %r14, %r1;
            @%p1 bra $L_EXIT;
            setp.ge.u32 %p1, %r15, %r2;
            @%p1 bra $L_EXIT;

            mul.lo.u32 %r17, %r16, %r7;
            mul.lo.u32 %r18, %r16, %r8;
            mul.lo.u32 %r19, %r16, %r9;

            cvta.to.global.u64 %rd4, %rd1;
            cvta.to.global.u64 %rd5, %rd2;
            cvta.to.global.u64 %rd6, %rd3;

            setp.ne.u32 %p2, %r10, 0;
            setp.ne.u32 %p3, %r11, 0;

            mov.f32 %f3, 0f00000000;
            mov.u32 %r20, 0;

        $L_LOOP:
            setp.ge.u32 %p4, %r20, %r3;
            @%p4 bra $L_AFTER_LOOP;

            mad.lo.u32 %r21, %r20, %r4, %r14;
            mad.lo.u32 %r22, %r14, %r4, %r20;
            selp.u32 %r23, %r22, %r21, %p2;
            add.u32 %r23, %r23, %r17;
            mul.wide.u32 %rd7, %r23, 4;
            add.u64 %rd8, %rd4, %rd7;
            ld.global.f32 %f4, [%rd8];

            mad.lo.u32 %r24, %r15, %r5, %r20;
            mad.lo.u32 %r25, %r20, %r5, %r15;
            selp.u32 %r26, %r25, %r24, %p3;
            add.u32 %r26, %r26, %r18;
            mul.wide.u32 %rd9, %r26, 4;
            add.u64 %rd10, %rd5, %rd9;
            ld.global.f32 %f5, [%rd10];

            fma.rn.f32 %f3, %f4, %f5, %f3;
            add.u32 %r20, %r20, 1;
            bra $L_LOOP;

        $L_AFTER_LOOP:
            mul.f32 %f6, %f3, %f1;
            mad.lo.u32 %r27, %r15, %r6, %r14;
            add.u32 %r27, %r27, %r19;
            mul.wide.u32 %rd7, %r27, 4;
            add.u64 %rd11, %rd6, %rd7;

            setp.eq.f32 %p5, %f2, 0f00000000;
            @%p5 bra $L_STORE;
            ld.global.f32 %f7, [%rd11];
            fma.rn.f32 %f6, %f2, %f7, %f6;

        $L_STORE:
            st.global.f32 [%rd11], %f6;

        $L_EXIT:
            ret;
        }
    "#;

    const PREDICATED_ALU_MATH_ATOMICS_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64

        .visible .entry tier0_ops_suite(
            .param .u64 out_f32,
            .param .u64 atom_i32,
            .param .u64 atom_u32,
            .param .u32 flag
        )
        {
            .shared .align 4 .b8 smem[64];
            .reg .pred %p<4>;
            .reg .b32 %r<16>;
            .reg .b64 %rd<8>;
            .reg .f32 %f<10>;

            ld.param.u64 %rd1, [out_f32];
            ld.param.u64 %rd2, [atom_i32];
            ld.param.u64 %rd3, [atom_u32];
            ld.param.u32 %r1, [flag];

            mov.u32 %r2, %tid.x;
            mov.u32 %r3, %tid.z;
            add.u32 %r2, %r2, %r3;

            setp.eq.u32 %p1, %r1, 0;
            @%p1 ret;

            setp.gt.u32 %p2, %r2, 31;
            @%p2 ret;

            cvta.to.global.u64 %rd4, %rd1;
            cvta.to.global.u64 %rd5, %rd2;
            cvta.to.global.u64 %rd6, %rd3;
            mul.wide.u32 %rd7, %r2, 4;
            add.u64 %rd4, %rd4, %rd7;

            ld.global.f32 %f1, [%rd4];
            neg.f32 %f2, %f1;
            abs.f32 %f3, %f2;
            div.rn.f32 %f4, %f3, 0f40400000;
            tanh.approx.f32 %f5, %f4;

            cvt.rzi.s32.f32 %r4, %f1;
            neg.s32 %r5, %r4;
            abs.s32 %r6, %r5;
            cvt.rn.f32.s32 %f6, %r6;
            add.f32 %f7, %f5, %f6;

            setp.eq.u32 %p3, %r1, 7;
            @!%p3 add.f32 %f7, %f7, 0f3f800000;

            and.b32 %r7, %r2, 1;
            setp.eq.u32 %p2, %r7, 0;
            @%p2 st.global.f32 [%rd4], %f7;
            @!%p2 st.global.f32 [%rd4], %f5;

            mov.u32 %r8, smem;
            atom.shared.add.u32 %r9, [%r8], %r2;
            atom.shared.min.s32 %r10, [%r8+4], %r5;
            atom.shared.max.u32 %r11, [%r8+8], %r6;
            atom.shared.and.b32 %r12, [%r8+12], %r2;
            atom.shared.or.b32 %r13, [%r8+16], %r2;
            atom.shared.xor.b32 %r14, [%r8+20], %r2;
            atom.shared.exch.b32 %r15, [%r8+24], %r2;

            atom.global.add.u32 %r9, [%rd6], %r2;
            atom.global.min.s32 %r10, [%rd5], %r5;
            atom.global.min.u32 %r11, [%rd6+4], %r2;
            atom.global.max.s32 %r12, [%rd5+4], %r5;
            atom.global.max.u32 %r13, [%rd6+8], %r2;
            atom.global.and.b32 %r14, [%rd6+12], %r2;
            atom.global.or.b32 %r15, [%rd6+16], %r2;
            atom.global.xor.b32 %r9, [%rd6+20], %r2;
            atom.global.exch.b32 %r10, [%rd6+24], %r2;
            ret;
        }
    "#;

    fn run_objdump_if_available(hsaco: &[u8], target: IsaTarget) -> Option<String> {
        if let Some(txt) =
            disassemble_hsaco_with_objdump(hsaco, target).expect("llvm-objdump check failed")
        {
            return Some(txt);
        }
        for candidate in [
            "/usr/local/opt/llvm/bin/llvm-objdump",
            "/opt/homebrew/opt/llvm/bin/llvm-objdump",
        ] {
            let p = Path::new(candidate);
            if p.is_file() {
                static TEST_OBJDUMP_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let seq = TEST_OBJDUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let tmp = std::env::temp_dir().join(format!(
                    "amda_isa_test_{}_{}_{}.hsaco",
                    std::process::id(),
                    seq,
                    target.as_str()
                ));
                std::fs::write(&tmp, hsaco).expect("write temp hsaco");
                let mcpu = format!("--mcpu={}", target.as_str());
                let out = Command::new(p)
                    .args(["-d", "--triple=amdgcn-amd-amdhsa", &mcpu])
                    .arg(&tmp)
                    .output()
                    .expect("run llvm-objdump");
                let _ = std::fs::remove_file(&tmp);
                assert!(
                    out.status.success(),
                    "llvm-objdump failed on {target}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let text = String::from_utf8_lossy(&out.stdout).into_owned();
                assert!(
                    text.contains("Disassembly of section .text:")
                        && !text.contains("<invalid>")
                        && !text.contains("invalid instruction")
                        && !text.contains(".long 0x")
                        && !text.contains("v_illegal"),
                    "llvm-objdump reported invalid machine code on {target}:\n{text}"
                );
                return Some(text);
            }
        }
        None
    }

    #[test]
    fn gemm_2d_multi_predicate_selp_and_tid_unpacking_on_gfx942_and_gfx1100() {
        let ptx = parse_ptx(GEMM_2D_MULTI_PRED_PTX).expect("parse GEMM PTX");
        let compiler = Compiler::with_cache_dir(None);

        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
            let ir = lower_ptx_to_ir(&ptx, target).expect("lower GEMM IR");
            let k_ir = &ir.kernels[0];
            let alloc = allocate_registers(k_ir, target).expect("regalloc GEMM");

            // Every predicate register must be isolated >= s16 and pair-allocated on Wave64.
            for (vreg, &ty) in k_ir.reg_types.iter().enumerate() {
                if ty == IrType::Pred {
                    match (target.native_wave_size(), alloc.reg_map[vreg]) {
                        (64, PhysReg::SgprPair(s)) => {
                            assert!(s >= 16 && s.is_multiple_of(2), "bad Wave64 pred SGPR {s}");
                        }
                        (32, PhysReg::Sgpr(s)) => {
                            assert!(s >= 16, "bad Wave32 pred SGPR {s}");
                        }
                        other => panic!("unexpected predicate allocation on {target}: {other:?}"),
                    }
                }
            }

            // Locate the first `Selp` instruction and verify `v_cndmask_b32` puts false (`b`) in src0
            // and true (`a`) in vsrc1.
            let selp_inst = k_ir
                .insts
                .iter()
                .find_map(|i| match &i.op {
                    IrOp::Selp { a, b, .. } => Some((a.clone(), b.clone())),
                    _ => None,
                })
                .expect("GEMM must contain Selp");
            let (IrOperand::Reg(a_true_r), IrOperand::Reg(b_false_r)) = selp_inst else {
                panic!("expected register operands on GEMM Selp");
            };
            let v_true = alloc.reg_map[a_true_r as usize].base_idx();
            let v_false = alloc.reg_map[b_false_r as usize].base_idx();

            let native = compile_tier0_native(&ir, target).expect("Tier 0 GEMM compile");
            let nk = &native.kernels[0];
            verify_encoded_machine_code(&nk.machine_code, target)
                .expect("verify_encoded_machine_code must pass on GEMM");
            assert!(nk.summary.vgpr_count >= 3);
            assert!(nk.disasm.contains("v_cmp_eq_f32"));

            let expected_cndmask = if target.native_wave_size() == 32 {
                format!("v{v_false}, v{v_true}, vcc_lo")
            } else {
                format!("v{v_false}, v{v_true}, vcc")
            };
            assert!(
                nk.disasm.contains(&expected_cndmask),
                "v_cndmask_b32 must order (false, true) -> expected '{expected_cndmask}' in:\n{}",
                nk.disasm
            );

            let idx_z = nk
                .disasm
                .find("v_bfe_u32 v2, v0, 20, 10")
                .expect("packed-tid target must unpack tid.z into v2");
            let idx_y = nk
                .disasm
                .find("v_bfe_u32 v1, v0, 10, 10")
                .expect("packed-tid target must unpack tid.y into v1");
            let idx_x = nk
                .disasm
                .find("v_bfe_u32 v0, v0, 0, 10")
                .expect("packed-tid target must mask tid.x in v0");
            assert!(
                idx_z < idx_x && idx_y < idx_x,
                "v2 and v1 must be unpacked from v0 BEFORE overwriting v0"
            );
            if target == IsaTarget::Gfx1100 {
                assert!(nk.disasm.contains(", vcc_lo"));
                assert!(nk.disasm.contains("s_mov_b32 vcc_lo, s"));
            } else {
                assert!(nk.disasm.contains(", vcc\n") || nk.disasm.contains(", vcc"));
                assert!(nk.disasm.contains("s_mov_b64 vcc, s["));
            }

            let art = compiler
                .compile_ptx_with_policy(GEMM_2D_MULTI_PRED_PTX, target, TierPolicy::ForceTier0)
                .expect("HSACO Tier 0 GEMM compile");
            if let Some(objdump_txt) = run_objdump_if_available(&art.hsaco, target) {
                assert!(objdump_txt.contains("v_cndmask_b32"));
                assert!(objdump_txt.contains("v_bfe_u32"));
            }
        }
    }

    #[test]
    fn tier0_predicated_ops_neg_abs_div_tanh_and_atomics_verify_on_gfx942_and_gfx1100() {
        let ptx = parse_ptx(PREDICATED_ALU_MATH_ATOMICS_PTX).expect("parse suite PTX");
        let compiler = Compiler::with_cache_dir(None);

        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
            let ir = lower_ptx_to_ir(&ptx, target).expect("lower suite IR");
            let native = compile_tier0_native(&ir, target).expect("Tier 0 suite compile");
            let nk = &native.kernels[0];
            verify_encoded_machine_code(&nk.machine_code, target)
                .expect("verify_encoded_machine_code must pass on ops suite");

            // Predicated uniform skip + divergent EXEC_SAVE mask/restore + predicated ret
            assert!(nk.disasm.contains("s_cbranch_vccz __amda_pred_skip_"));
            assert!(nk.disasm.contains("s_cbranch_vccnz __amda_pred_skip_"));
            assert!(nk.disasm.contains("s_cbranch_execnz __amda_pred_skip_"));
            if target.native_wave_size() == 32 {
                assert!(nk.disasm.contains("s_mov_b32 s10, exec_lo"));
                assert!(nk.disasm.contains("s_and_b32 exec_lo, exec_lo, vcc_lo"));
                assert!(nk.disasm.contains("s_andn2_b32 exec_lo, exec_lo, vcc_lo"));
                assert!(nk.disasm.contains("s_mov_b32 exec_lo, s10"));
                assert!(nk.disasm.contains("v_sub_nc_u32"));
                assert!(nk.disasm.contains("v_bfe_u32 v2, v0, 20, 10"));
            } else {
                assert!(nk.disasm.contains("s_mov_b64 s[10:11], exec"));
                assert!(nk.disasm.contains("s_and_b64 exec, exec, vcc"));
                assert!(nk.disasm.contains("s_andn2_b64 exec, exec, vcc"));
                assert!(nk.disasm.contains("s_mov_b64 exec, s[10:11]"));
                assert!(nk.disasm.contains("v_sub_u32"));
            }

            // Real Neg, Abs, Div, Tanh, and DS/Global Atomics
            assert!(nk.disasm.contains("0x80000000"));
            assert!(nk.disasm.contains("v_xor_b32"));
            assert!(nk.disasm.contains("0x7fffffff"));
            assert!(nk.disasm.contains("v_and_b32"));
            assert!(nk.disasm.contains("v_max_i32"));
            assert!(nk.disasm.contains("v_rcp_f32"));
            assert!(nk.disasm.contains("0x4038aa3b"));
            assert!(nk.disasm.contains("v_exp_f32"));
            assert!(nk.disasm.contains("v_subrev_f32"));

            for op_name in [
                "ds_add_u32",
                "ds_min_i32",
                "ds_max_u32",
                "ds_and_b32",
                "ds_or_b32",
                "ds_xor_b32",
                "ds_swap_b32",
                "global_atomic_add_u32",
                "global_atomic_min_i32",
                "global_atomic_min_u32",
                "global_atomic_max_i32",
                "global_atomic_max_u32",
                "global_atomic_and_b32",
                "global_atomic_or_b32",
                "global_atomic_xor_b32",
                "global_atomic_swap_b32",
            ] {
                assert!(
                    nk.disasm.contains(op_name),
                    "missing {op_name} in Tier 0 disasm on {target}:\n{}",
                    nk.disasm
                );
            }

            let art = compiler
                .compile_ptx_with_policy(
                    PREDICATED_ALU_MATH_ATOMICS_PTX,
                    target,
                    TierPolicy::ForceTier0,
                )
                .expect("HSACO Tier 0 ops suite compile");
            if let Some(objdump_txt) = run_objdump_if_available(&art.hsaco, target) {
                assert!(objdump_txt.contains("v_rcp_f32"));
                assert!(objdump_txt.contains("v_exp_f32"));
                assert!(objdump_txt.contains("v_subrev_f32"));
                assert!(objdump_txt.contains("ds_min_rtn_i32"));
                assert!(objdump_txt.contains("ds_max_rtn_u32"));
                assert!(objdump_txt.contains("ds_and_rtn_b32"));
                assert!(objdump_txt.contains("ds_or_rtn_b32"));
                assert!(objdump_txt.contains("ds_xor_rtn_b32"));
                if target == IsaTarget::Gfx1100 {
                    assert!(objdump_txt.contains("ds_storexchg_rtn_b32"));
                    assert!(objdump_txt.contains("global_atomic_min_i32"));
                    assert!(objdump_txt.contains("global_atomic_max_u32"));
                    assert!(objdump_txt.contains("global_atomic_swap_b32"));
                } else {
                    assert!(objdump_txt.contains("ds_wrxchg_rtn_b32"));
                    assert!(objdump_txt.contains("global_atomic_smin"));
                    assert!(objdump_txt.contains("global_atomic_umax"));
                    assert!(objdump_txt.contains("global_atomic_swap"));
                }
            }
        }
    }

    #[test]
    fn sprint2_shifts_half_bf16_dp4a_prmt_specials_64bit_and_large_offsets_verify() {
        const SPRINT2_ISA_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64

            .visible .entry sprint2_isa_suite(
                .param .u64 p_h16,
                .param .u64 p_bf16,
                .param .u64 p_u64,
                .param .u32 u_val
            )
            {
                .reg .pred %p<4>;
                .reg .b16 %h<6>;
                .reg .b32 %r<22>;
                .reg .b64 %rd<12>;
                .reg .f32 %f<8>;

                ld.param.u64 %rd1, [p_h16];
                ld.param.u64 %rd2, [p_bf16];
                ld.param.u64 %rd3, [p_u64];
                ld.param.u32 %r1, [u_val];

                // Two special regs in one instruction (`ntid.x * ntid.y`) + `ntid.z` + `laneid` + 1D `tid.x`
                mov.u32 %r2, %ntid.x;
                mov.u32 %r3, %ntid.y;
                mul.lo.u32 %r4, %ntid.x, %ntid.y;
                mov.u32 %r5, %ntid.z;
                mov.u32 %r6, %laneid;
                mov.u32 %r7, %tid.x;

                // Control-dependence divergence: %r8 written before and inside divergent branch
                mov.u32 %r8, 10;
                setp.gt.u32 %p1, %r7, 15;
                @%p1 bra .LBB0_1;
                mov.u32 %r8, 20;
            .LBB0_1:

                // Predicated Setp and predicated register Mov(Pred) merge with EXEC
                setp.eq.u32 %p2, %r7, 0;
                @%p1 setp.lt.u32 %p2, %r7, %r1;
                @%p1 mov.pred %p3, %p2;

                // Reversed shifts & signed/unsigned min/max (both scalar uniform and vector divergent)
                shr.s32 %r9, %r1, 3;
                min.u32 %r10, %r1, 99;
                max.u32 %r11, %r1, 7;
                shl.b32 %r12, %r8, %r1;
                shr.u32 %r13, %r8, %r1;
                shr.s32 %r14, %r8, %r1;
                min.u32 %r15, %r8, %r1;
                max.u32 %r16, %r8, %r1;

                // prmt + dp4a (u32.u32 and s32.u32)
                prmt.b32 %r17, %r12, %r13, 0x7610;
                dp4a.u32.u32 %r18, %r12, %r13, %r14;
                dp4a.s32.u32 %r19, %r12, %r13, %r18;

                // F16 & BF16 global 16-bit loads/stores + conversions + out-of-range global offsets
                cvta.to.global.u64 %rd4, %rd1;
                cvta.to.global.u64 %rd5, %rd2;
                cvta.to.global.u64 %rd6, %rd3;
                ld.global.b16 %h1, [%rd4 + 8192];
                cvt.f32.f16 %f1, %h1;
                ld.global.b16 %h2, [%rd5 - 8192];
                cvt.f32.bf16 %f2, %h2;
                add.f32 %f3, %f1, %f2;
                tanh.approx.f32 %f4, %f3;
                cvt.rn.f16.f32 %h3, %f4;
                cvt.rn.bf16.f32 %h4, %f4;
                st.global.b16 [%rd4 + 8192], %h3;
                st.global.b16 [%rd5 - 8192], %h4;

                // Uniform 64-bit Mov + Selp + 64-bit Store with 64-bit immediate upper bits
                setp.eq.u32 %p0, %r1, 0;
                mov.u64 %rd7, 0x123456789abcdef0;
                selp.u64 %rd8, %rd7, %rd3, %p0;
                st.global.u64 [%rd6], %rd8;
                ret;
            }
        "#;

        assert_eq!(ptx_prmt_sel_to_v_perm(0x7610), 0x0706_0100);
        assert_eq!(ptx_prmt_sel_to_v_perm(0x9910), 0x0808_0100);
        assert_eq!(ptx_prmt_sel_to_v_perm(0xff76), 0x0B0B_0706);

        let ptx = parse_ptx(SPRINT2_ISA_PTX).expect("parse sprint2 PTX");
        let compiler = Compiler::with_cache_dir(None);

        for target in [IsaTarget::Gfx90a, IsaTarget::Gfx942, IsaTarget::Gfx1100] {
            let ir = lower_ptx_to_ir(&ptx, target).expect("lower sprint2 IR");
            let alloc = allocate_registers(&ir.kernels[0], target).expect("regalloc sprint2");
            // All allocated VGPRs must be >= v8 (`FIRST_ALLOC_VGPR = 8`)
            for pr in &alloc.reg_map {
                if let PhysReg::Vgpr(v) | PhysReg::VgprPair(v) = pr {
                    assert!(*v >= 8, "allocated VGPR v{v} collided with v0..v7 scratch pool");
                }
            }

            let native = compile_tier0_native(&ir, target).expect("Tier 0 sprint2 compile");
            let nk = &native.kernels[0];
            verify_encoded_machine_code(&nk.machine_code, target)
                .expect("verify_encoded_machine_code must pass on sprint2 suite");

            // 1D tid.x masks v0 without unpacking unused v1/v2
            assert!(nk.disasm.contains("v_bfe_u32 v0, v0, 0, 10"));
            assert!(!nk.disasm.contains("v_bfe_u32 v1, v0, 10, 10"));

            // Special regs & shifts & half/bf16 & dp4a & 64-bit store & tanh clamp
            assert!(nk.disasm.contains("s_lshr_b32"));
            assert!(nk.disasm.contains("v_mbcnt_lo_u32_b32"));
            assert!(nk.disasm.contains("s_ashr_i32"));
            assert!(nk.disasm.contains("s_min_u32"));
            assert!(nk.disasm.contains("s_max_u32"));
            assert!(nk.disasm.contains("v_ashrrev_i32"));
            assert!(nk.disasm.contains("v_min_u32"));
            assert!(nk.disasm.contains("v_max_u32"));
            assert!(nk.disasm.contains("v_cvt_f32_f16"));
            assert!(nk.disasm.contains("v_cvt_f16_f32"));
            assert!(nk.disasm.contains("0x7fff"));
            assert!(nk.disasm.contains("0x7060100"));
            assert!(nk.disasm.contains("0x41a00000"));
            assert!(nk.disasm.contains("0x12345678"));
            if target == IsaTarget::Gfx1100 {
                assert!(nk.disasm.contains("global_load_u16"));
                assert!(nk.disasm.contains("global_store_b16"));
                assert!(nk.disasm.contains("global_store_b64"));
                assert!(nk.disasm.contains("v_dot4_i32_iu8"));
            } else {
                assert!(nk.disasm.contains("v_mbcnt_hi_u32_b32"));
                assert!(nk.disasm.contains("global_load_ushort"));
                assert!(nk.disasm.contains("global_store_short"));
                assert!(nk.disasm.contains("global_store_dwordx2"));
                assert!(nk.disasm.contains("v_dot4_u32_u8"));
                assert!(nk.disasm.contains("v_dot4_i32_i8"));
            }

            let art = compiler
                .compile_ptx_with_policy(SPRINT2_ISA_PTX, target, TierPolicy::ForceTier0)
                .expect("HSACO Tier 0 sprint2 compile");
            if let Some(objdump_txt) = run_objdump_if_available(&art.hsaco, target) {
                assert!(objdump_txt.contains("v_ashrrev_i32"));
                assert!(objdump_txt.contains("v_cvt_f32_f16"));
                assert!(objdump_txt.contains("v_cvt_f16_f32"));
                assert!(objdump_txt.contains("v_perm_b32"));
            }
        }
    }

    #[test]
    fn test_tier0_64bit_shifts_dtod_and_memset() {
        const DTOD_MEMSET_PTX: &str = r#"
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

        let ptx = parse_ptx(DTOD_MEMSET_PTX).expect("parse dtod/memset PTX");
        let compiler = Compiler::with_cache_dir(None);
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200] {
            let ir = lower_ptx_to_ir(&ptx, target).expect("lower dtod/memset IR");
            let native = compile_tier0_native(&ir, target).expect("Tier 0 dtod/memset compile");
            for nk in &native.kernels {
                verify_encoded_machine_code(&nk.machine_code, target)
                    .expect("verify_encoded_machine_code on 64-bit shift kernel");
                assert!(
                    nk.disasm.contains("v_lshlrev_b64"),
                    "{} on {:?} should use 64-bit shift:\n{}",
                    nk.name,
                    target,
                    nk.disasm
                );
            }
            let art = compiler
                .compile_ptx_with_policy(DTOD_MEMSET_PTX, target, TierPolicy::ForceTier0)
                .expect("HSACO Tier 0 dtod/memset compile");
            if let Some(objdump_txt) = run_objdump_if_available(&art.hsaco, target) {
                assert!(
                    objdump_txt.contains("v_lshlrev_b64"),
                    "llvm-objdump missing v_lshlrev_b64 for {target:?}:\n{objdump_txt}"
                );
            }
        }
    }

    #[test]
    fn test_tier0_64bit_bitwise_and_bfi_b64_verify() {
        const DEQUANT_BITWISE_BFI64_PTX: &str = r#"
            .version 7.0
            .target sm_61
            .address_size 64
            .visible .entry dequant_bfi64_probe(
                .param .u64 p_in,
                .param .u64 p_out
            ) {
                .reg .b32 %r<3>;
                .reg .b64 %rd<7>;
                ld.param.u64 %rd1, [p_in];
                ld.param.u64 %rd2, [p_out];
                mov.u32 %r1, %ctaid.x;
                cvt.u64.u32 %rd3, %r1;
                mov.u32 %r2, %tid.x;
                cvt.u64.u32 %rd4, %r2;
                and.b64 %rd5, %rd4, 7;
                bfi.b64 %rd6, %rd3, %rd5, 3, 32;
                shl.b64 %rd6, %rd6, 2;
                add.u64 %rd6, %rd2, %rd6;
                st.global.u32 [%rd6], %r2;
                ret;
            }
        "#;

        let ptx = parse_ptx(DEQUANT_BITWISE_BFI64_PTX).expect("parse bfi64 PTX");
        let compiler = Compiler::with_cache_dir(None);
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200] {
            let ir = lower_ptx_to_ir(&ptx, target).expect("lower bfi64 IR");
            let native = compile_tier0_native(&ir, target).expect("Tier 0 bfi64 compile");
            for nk in &native.kernels {
                verify_encoded_machine_code(&nk.machine_code, target)
                    .expect("verify_encoded_machine_code on 64-bit bitwise/bfi kernel");
                assert!(
                    nk.disasm.contains("v_and_b32") && nk.disasm.contains("; hi64"),
                    "{} on {:?} should emit 64-bit v_and_b32 (not v_add_u32):\n{}",
                    nk.name,
                    target,
                    nk.disasm
                );
                assert!(
                    nk.disasm.contains("; bfi64 lo") && nk.disasm.contains("; bfi64 hi"),
                    "{} on {:?} should write both lo/hi 32-bit halves of bfi.b64:\n{}",
                    nk.name,
                    target,
                    nk.disasm
                );
            }
            let art = compiler
                .compile_ptx_with_policy(DEQUANT_BITWISE_BFI64_PTX, target, TierPolicy::ForceTier0)
                .expect("HSACO Tier 0 bfi64 compile");
            let _ = run_objdump_if_available(&art.hsaco, target);
        }
    }
}
