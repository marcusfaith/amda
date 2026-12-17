//! Divergence-aware SGPR/VGPR register allocation (BarraCUDA-inspired).
//!
//! Performs fixed-point uniformity/divergence analysis over AMDA IR so wave-uniform
//! values (kernel parameters, `%ctaid`, `%ntid`) live in scalar `SGPR`s while
//! lane-divergent values (`%tid`, element indices, loaded data) live in vector `VGPR`s.

use crate::error::CompileError;
use crate::ir::{IrKernel, IrOp, IrOperand, IrType, SpecialReg};
use amda_elf::IsaTarget;
use std::collections::HashMap;

/// Wavefront uniformity classification of an IR register or operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Divergence {
    /// Identical across every active lane in a wavefront (maps to `SGPR`).
    Uniform,
    /// Varies across lanes in a wavefront (maps to `VGPR`).
    Divergent,
}

/// Physical AMDGPU register assigned to an IR virtual register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysReg {
    Sgpr(u8),
    SgprPair(u8),
    Vgpr(u8),
    VgprPair(u8),
    Vcc,
}

impl PhysReg {
    /// Formats this physical register in AMDGPU assembly notation.
    pub fn fmt_asm(self) -> String {
        match self {
            Self::Sgpr(n) => format!("s{n}"),
            Self::SgprPair(n) => format!("s[{n}:{}]", n + 1),
            Self::Vgpr(n) => format!("v{n}"),
            Self::VgprPair(n) => format!("v[{n}:{}]", n + 1),
            Self::Vcc => "vcc".to_owned(),
        }
    }

    /// Returns the base register index (`0..255`).
    pub const fn base_idx(self) -> u8 {
        match self {
            Self::Sgpr(n) | Self::SgprPair(n) | Self::Vgpr(n) | Self::VgprPair(n) => n,
            Self::Vcc => 106,
        }
    }
}

/// Compact register allocation & occupancy summary attached to compiled artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegAllocSummary {
    pub kernel_name: String,
    pub sgpr_count: u32,
    pub vgpr_count: u32,
    pub uniform_ir_regs: usize,
    pub divergent_ir_regs: usize,
    pub code_bytes: usize,
    pub estimated_waves_per_simd: u32,
}

/// Full register allocation result for one kernel.
#[derive(Debug, Clone)]
pub struct KernelAllocation {
    pub divergence: Vec<Divergence>,
    pub reg_map: Vec<PhysReg>,
    pub sgpr_count: u32,
    pub vgpr_count: u32,
    pub uniform_ir_regs: usize,
    pub divergent_ir_regs: usize,
    pub estimated_waves_per_simd: u32,
}

/// Runs fixed-point divergence analysis across `kernel.insts`.
pub fn analyze_divergence(kernel: &IrKernel) -> Vec<Divergence> {
    let n = kernel.reg_types.len();
    let mut div = vec![Divergence::Uniform; n];

    let mut label_pcs = HashMap::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Label(name) = &inst.op {
            label_pcs.insert(name.as_str(), pc);
        }
    }

    let mut in_div_branch_span = vec![false; kernel.insts.len()];

    let mut changed = true;
    while changed {
        changed = false;
        in_div_branch_span.fill(false);
        for (pc, inst) in kernel.insts.iter().enumerate() {
            if let IrOp::Branch(lbl) = &inst.op {
                let br_div = inst
                    .pred
                    .and_then(|pg| div.get(pg.reg as usize).copied())
                    .unwrap_or(Divergence::Uniform);
                if br_div == Divergence::Divergent {
                    if let Some(&target_pc) = label_pcs.get(lbl.as_str()) {
                        let lo = pc.min(target_pc);
                        let hi = pc.max(target_pc);
                        for flag in &mut in_div_branch_span[lo..=hi] {
                            *flag = true;
                        }
                    }
                }
            }
        }

        for (pc, inst) in kernel.insts.iter().enumerate() {
            let pred_div = match inst.pred {
                Some(pg) => div.get(pg.reg as usize).copied().unwrap_or(Divergence::Uniform),
                None => Divergence::Uniform,
            };
            let ctrl_div = if in_div_branch_span[pc] {
                Divergence::Divergent
            } else {
                Divergence::Uniform
            };

            let (dst_opt, rhs_div) = match &inst.op {
                IrOp::LoadParam { dst, .. } => (Some(*dst), Divergence::Uniform),
                // Non-param loads, VOP3 Mad/Bfe/Bfi/Prmt/Dp4a, Atomics, and Warp ops always write VGPRs.
                IrOp::Load { dst, .. }
                | IrOp::Mad { dst, .. }
                | IrOp::Bfe { dst, .. }
                | IrOp::Bfi { dst, .. }
                | IrOp::Prmt { dst, .. }
                | IrOp::Dp4a { dst, .. } => (Some(*dst), Divergence::Divergent),
                IrOp::CvtaToGlobal { dst, src } | IrOp::CvtaToShared { dst, src } => {
                    (Some(*dst), operand_div(src, &div))
                }
                IrOp::Mov { dst, src, .. }
                | IrOp::Cvt { dst, src, .. }
                | IrOp::Neg { dst, src, .. }
                | IrOp::Abs { dst, src, .. }
                | IrOp::UnaryMath { dst, src, .. } => (Some(*dst), operand_div(src, &div)),
                IrOp::Bin { dst, lhs, rhs, .. } | IrOp::Setp { dst, lhs, rhs, .. } => {
                    let d = combine_div(operand_div(lhs, &div), operand_div(rhs, &div));
                    (Some(*dst), d)
                }
                IrOp::Atomic { dst, .. } => (*dst, Divergence::Divergent),
                IrOp::Selp { dst, a, b, pred, .. } => {
                    let p_div = div.get(*pred as usize).copied().unwrap_or(Divergence::Uniform);
                    let d = combine_div(
                        p_div,
                        combine_div(operand_div(a, &div), operand_div(b, &div)),
                    );
                    (Some(*dst), d)
                }
                IrOp::WarpShuffle { dst, .. } | IrOp::WarpVote { dst, .. } => {
                    (Some(*dst), Divergence::Divergent)
                }
                IrOp::MmaSync { dsts, .. } => {
                    for &d in dsts {
                        if let Some(slot) = div.get_mut(d as usize) {
                            if *slot != Divergence::Divergent {
                                *slot = Divergence::Divergent;
                                changed = true;
                            }
                        }
                    }
                    (None, Divergence::Divergent)
                }
                IrOp::Store { .. }
                | IrOp::Label(_)
                | IrOp::Branch(_)
                | IrOp::Barrier
                | IrOp::MemBar
                | IrOp::Return => (None, Divergence::Uniform),
            };

            if let Some(dst) = dst_opt {
                let final_div = combine_div(ctrl_div, combine_div(pred_div, rhs_div));
                if let Some(slot) = div.get_mut(dst as usize) {
                    if *slot != final_div && final_div == Divergence::Divergent {
                        *slot = Divergence::Divergent;
                        changed = true;
                    }
                }
            }
        }
    }

    div
}

fn operand_div(op: &IrOperand, reg_div: &[Divergence]) -> Divergence {
    match op {
        IrOperand::Reg(r) => reg_div.get(*r as usize).copied().unwrap_or(Divergence::Uniform),
        IrOperand::Special(sp) => match sp {
            SpecialReg::TidX | SpecialReg::TidY | SpecialReg::TidZ | SpecialReg::LaneId => {
                Divergence::Divergent
            }
            SpecialReg::CtaIdX
            | SpecialReg::CtaIdY
            | SpecialReg::CtaIdZ
            | SpecialReg::NtidX
            | SpecialReg::NtidY
            | SpecialReg::NtidZ
            | SpecialReg::NctaIdX
            | SpecialReg::NctaIdY
            | SpecialReg::NctaIdZ => Divergence::Uniform,
        },
        IrOperand::ImmU64(_)
        | IrOperand::ImmI64(_)
        | IrOperand::ImmF64(_)
        | IrOperand::Param(_)
        | IrOperand::SharedOffset(_) => Divergence::Uniform,
        IrOperand::LocalOffset(_) => Divergence::Divergent,
    }
}

const fn combine_div(a: Divergence, b: Divergence) -> Divergence {
    match (a, b) {
        (Divergence::Uniform, Divergence::Uniform) => Divergence::Uniform,
        _ => Divergence::Divergent,
    }
}

/// Collects thread-ID and grid-count special-register uses for native prologues.
pub(super) fn kernel_special_usage(kernel: &IrKernel) -> (bool, bool, [bool; 3]) {
    let mut uses_x = false;
    let mut uses_yz = false;
    let mut nctaid_axes = [false; 3];
    let mut visit = |op: &IrOperand| match op {
        IrOperand::Special(SpecialReg::TidX) => uses_x = true,
        IrOperand::Special(SpecialReg::TidY | SpecialReg::TidZ) => uses_yz = true,
        IrOperand::Special(SpecialReg::NctaIdX) => nctaid_axes[0] = true,
        IrOperand::Special(SpecialReg::NctaIdY) => nctaid_axes[1] = true,
        IrOperand::Special(SpecialReg::NctaIdZ) => nctaid_axes[2] = true,
        _ => {}
    };
    for inst in &kernel.insts {
        match &inst.op {
            IrOp::Load { base, .. }
            | IrOp::CvtaToGlobal { src: base, .. }
            | IrOp::CvtaToShared { src: base, .. }
            | IrOp::Mov { src: base, .. }
            | IrOp::Cvt { src: base, .. }
            | IrOp::Neg { src: base, .. }
            | IrOp::Abs { src: base, .. }
            | IrOp::UnaryMath { src: base, .. } => visit(base),
            IrOp::Store { base, src, .. }
            | IrOp::Bin {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::Setp {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::Selp {
                a: base, b: src, ..
            }
            | IrOp::WarpShuffle {
                src: base,
                lane_delta: src,
                ..
            } => {
                visit(base);
                visit(src);
            }
            IrOp::Mad { a, b, c, .. }
            | IrOp::Prmt { a, b, sel: c, .. }
            | IrOp::Dp4a { a, b, c, .. }
            | IrOp::Bfe {
                src: a,
                pos: b,
                len: c,
                ..
            } => {
                visit(a);
                visit(b);
                visit(c);
            }
            IrOp::Bfi {
                insert,
                base,
                pos,
                len,
                ..
            } => {
                visit(insert);
                visit(base);
                visit(pos);
                visit(len);
            }
            IrOp::Atomic { base, val, cmp, .. } => {
                visit(base);
                visit(val);
                if let Some(c) = cmp {
                    visit(c);
                }
            }
            IrOp::LoadParam { .. }
            | IrOp::WarpVote { .. }
            | IrOp::MmaSync { .. }
            | IrOp::Label(_)
            | IrOp::Branch(_)
            | IrOp::Barrier
            | IrOp::MemBar
            | IrOp::Return => {}
        }
    }
    (uses_x, uses_yz, nctaid_axes)
}

/// Allocates physical AMDGPU SGPRs and VGPRs for `kernel` using linear-scan liveness.
pub fn allocate_registers(
    kernel: &IrKernel,
    target: IsaTarget,
) -> Result<KernelAllocation, CompileError> {
    let divergence = analyze_divergence(kernel);
    let (_, _, nctaid_axes) = kernel_special_usage(kernel);
    let needs_grid_counts = nctaid_axes.into_iter().any(|used| used);
    let n_regs = kernel.reg_types.len();

    let mut first_use = vec![usize::MAX; n_regs];
    let mut last_use = vec![0usize; n_regs];

    let mut record = |reg: u32, pc: usize| {
        let idx = reg as usize;
        if idx < n_regs {
            first_use[idx] = first_use[idx].min(pc);
            last_use[idx] = last_use[idx].max(pc);
        }
    };

    let mut label_pcs = HashMap::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Label(name) = &inst.op {
            label_pcs.insert(name.as_str(), pc);
        }
    }

    let mut back_edges = Vec::new();

    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let Some(pg) = inst.pred {
            record(pg.reg, pc);
        }
        match &inst.op {
            IrOp::LoadParam { dst, .. } => record(*dst, pc),
            IrOp::Load { dst, base, .. } => {
                record(*dst, pc);
                record_op(base, pc, &mut record);
            }
            IrOp::Store { base, src, .. } => {
                record_op(base, pc, &mut record);
                record_op(src, pc, &mut record);
            }
            IrOp::CvtaToGlobal { dst, src }
            | IrOp::CvtaToShared { dst, src }
            | IrOp::Mov { dst, src, .. }
            | IrOp::Cvt { dst, src, .. }
            | IrOp::Neg { dst, src, .. }
            | IrOp::Abs { dst, src, .. }
            | IrOp::UnaryMath { dst, src, .. } => {
                record(*dst, pc);
                record_op(src, pc, &mut record);
            }
            IrOp::Bin { dst, lhs, rhs, .. } | IrOp::Setp { dst, lhs, rhs, .. } => {
                record(*dst, pc);
                record_op(lhs, pc, &mut record);
                record_op(rhs, pc, &mut record);
            }
            IrOp::Mad { dst, a, b, c, .. }
            | IrOp::Prmt { dst, a, b, sel: c }
            | IrOp::Dp4a { dst, a, b, c, .. } => {
                record(*dst, pc);
                record_op(a, pc, &mut record);
                record_op(b, pc, &mut record);
                record_op(c, pc, &mut record);
            }
            IrOp::Bfe { dst, src, pos, len, .. } => {
                record(*dst, pc);
                record_op(src, pc, &mut record);
                record_op(pos, pc, &mut record);
                record_op(len, pc, &mut record);
            }
            IrOp::Bfi {
                dst,
                insert,
                base,
                pos,
                len,
            } => {
                record(*dst, pc);
                record_op(insert, pc, &mut record);
                record_op(base, pc, &mut record);
                record_op(pos, pc, &mut record);
                record_op(len, pc, &mut record);
            }
            IrOp::Atomic {
                dst, base, val, cmp, ..
            } => {
                if let Some(d) = dst {
                    record(*d, pc);
                }
                record_op(base, pc, &mut record);
                record_op(val, pc, &mut record);
                if let Some(c) = cmp {
                    record_op(c, pc, &mut record);
                }
            }
            IrOp::Selp { dst, a, b, pred, .. } => {
                record(*dst, pc);
                record_op(a, pc, &mut record);
                record_op(b, pc, &mut record);
                record(*pred, pc);
            }
            IrOp::WarpShuffle {
                dst,
                src,
                lane_delta,
                ..
            } => {
                record(*dst, pc);
                record_op(src, pc, &mut record);
                record_op(lane_delta, pc, &mut record);
            }
            IrOp::WarpVote { dst, pred, .. } => {
                record(*dst, pc);
                record(*pred, pc);
            }
            IrOp::MmaSync { dsts, a, b, c, .. } => {
                for &r in dsts.iter().chain(a.iter()).chain(b.iter()).chain(c.iter()) {
                    record(r, pc);
                }
            }
            IrOp::Branch(lbl) => {
                if let Some(&target_pc) = label_pcs.get(lbl.as_str()) {
                    if target_pc < pc {
                        back_edges.push((target_pc, pc));
                    }
                }
            }
            IrOp::Label(_) | IrOp::Barrier | IrOp::MemBar | IrOp::Return => {}
        }
    }

    for (target_pc, branch_pc) in back_edges {
        for idx in 0..n_regs {
            if first_use[idx] <= branch_pc && last_use[idx] >= target_pc {
                last_use[idx] = last_use[idx].max(branch_pc);
            }
        }
    }

    // Build sorted intervals (start, end, vreg_idx)
    let mut intervals: Vec<(usize, usize, usize)> = (0..n_regs)
        .map(|idx| {
            let s = if first_use[idx] == usize::MAX {
                0
            } else {
                first_use[idx]
            };
            let e = last_use[idx].max(s);
            (s, e, idx)
        })
        .collect();
    intervals.sort_by_key(|&(s, e, idx)| (s, e, idx));

    // ABI reservations:
    // SGPRs: s[0:1] dispatch_ptr, s[2:3] kernarg, s4..s6 workgroup_id_{x,y,z}, s7 pad,
    //        s[8:9] branch EXEC_SAVE, s[10:11] predicated-inst EXEC_SAVE, s12..s15 scratch
    // Allocatable SGPR pool starts at s16, or s20 when s16..s18 hold grid counts
    // and s19 is the scalar division loop counter (max 101; FLAT_SCRATCH/VCC/EXEC untouched).
    // VGPRs: v0..v2 workitem_id_{x,y,z}, v3 pad, v4..v5 scratch data, v6..v7 scratch addr
    // Allocatable VGPR pool starts at v8 (max 251)
    let first_alloc_sgpr: usize = if needs_grid_counts { 20 } else { 16 };
    const FIRST_ALLOC_VGPR: usize = 8;
    let mut sgpr_free_until = [0usize; 102];
    let mut vgpr_free_until = [0usize; 252];
    let mut reg_map = vec![PhysReg::Sgpr(first_alloc_sgpr as u8); n_regs];

    let mut max_sgpr_used: u8 = (first_alloc_sgpr - 1) as u8;
    let mut max_vgpr_used: u8 = (FIRST_ALLOC_VGPR - 1) as u8;

    for (start, end, vreg) in intervals {
        let ir_ty = kernel.reg_types[vreg];
        let is_64 = matches!(ir_ty, IrType::U64 | IrType::I64 | IrType::F64);
        let is_pred = ir_ty == IrType::Pred;
        let is_divergent = divergence[vreg] == Divergence::Divergent;

        if is_pred {
            // Every predicate (uniform or divergent) stores a full wavefront lane mask copied
            // to/from VCC (`s[106:107]` on Wave64, `vcc_lo` on Wave32).
            if target.native_wave_size() == 64 {
                let s = alloc_pair(&mut sgpr_free_until, first_alloc_sgpr, start, end + 1)?;
                max_sgpr_used = max_sgpr_used.max(s + 1);
                reg_map[vreg] = PhysReg::SgprPair(s);
            } else {
                let s = alloc_single(&mut sgpr_free_until, first_alloc_sgpr, start, end + 1)?;
                max_sgpr_used = max_sgpr_used.max(s);
                reg_map[vreg] = PhysReg::Sgpr(s);
            }
        } else if !is_divergent {
            if is_64 {
                let s = alloc_pair(&mut sgpr_free_until, first_alloc_sgpr, start, end + 1)?;
                max_sgpr_used = max_sgpr_used.max(s + 1);
                reg_map[vreg] = PhysReg::SgprPair(s);
            } else {
                let s = alloc_single(&mut sgpr_free_until, first_alloc_sgpr, start, end + 1)?;
                max_sgpr_used = max_sgpr_used.max(s);
                reg_map[vreg] = PhysReg::Sgpr(s);
            }
        } else if is_64 {
            let v = alloc_pair(&mut vgpr_free_until, FIRST_ALLOC_VGPR, start, end + 1)?;
            max_vgpr_used = max_vgpr_used.max(v + 1);
            reg_map[vreg] = PhysReg::VgprPair(v);
        } else {
            let v = alloc_single(&mut vgpr_free_until, FIRST_ALLOC_VGPR, start, end + 1)?;
            max_vgpr_used = max_vgpr_used.max(v);
            reg_map[vreg] = PhysReg::Vgpr(v);
        }
    }

    let sgpr_count = u32::from(max_sgpr_used) + 1;
    let vgpr_count = (u32::from(max_vgpr_used) + 1).max(3);

    let uniform_ir_regs = divergence
        .iter()
        .filter(|&&d| d == Divergence::Uniform)
        .count();
    let divergent_ir_regs = divergence.len() - uniform_ir_regs;

    let estimated_waves_per_simd = if target.is_rdna() {
        let gran = vgpr_count.max(1).div_ceil(8) * 8;
        (1536 / gran).clamp(1, 16)
    } else {
        let gran = vgpr_count.max(1).div_ceil(4) * 4;
        (512 / gran).clamp(1, 8)
    };

    Ok(KernelAllocation {
        divergence,
        reg_map,
        sgpr_count,
        vgpr_count,
        uniform_ir_regs,
        divergent_ir_regs,
        estimated_waves_per_simd,
    })
}

fn record_op(op: &IrOperand, pc: usize, record: &mut impl FnMut(u32, usize)) {
    if let IrOperand::Reg(r) = op {
        record(*r, pc);
    }
}

fn alloc_single(
    free_until: &mut [usize],
    start_idx: usize,
    start_pc: usize,
    free_at: usize,
) -> Result<u8, CompileError> {
    for (idx, slot) in free_until.iter_mut().enumerate().skip(start_idx) {
        if *slot <= start_pc {
            *slot = free_at;
            return Ok(idx as u8);
        }
    }
    Err(CompileError::LoweringError(
        "Tier 0 linear-scan allocator ran out of physical registers".to_owned(),
    ))
}

fn alloc_pair(
    free_until: &mut [usize],
    start_idx: usize,
    start_pc: usize,
    free_at: usize,
) -> Result<u8, CompileError> {
    let first_even = if start_idx.is_multiple_of(2) {
        start_idx
    } else {
        start_idx + 1
    };
    let mut idx = first_even;
    while idx + 1 < free_until.len() {
        if free_until[idx] <= start_pc && free_until[idx + 1] <= start_pc {
            free_until[idx] = free_at;
            free_until[idx + 1] = free_at;
            return Ok(idx as u8);
        }
        idx += 2;
    }
    Err(CompileError::LoweringError(
        "Tier 0 linear-scan allocator ran out of physical register pairs".to_owned(),
    ))
}

/// Returns `true` if `err` was raised because Tier 0's non-spilling SGPR/VGPR pool was exhausted.
pub(crate) fn is_regalloc_exhausted(err: &CompileError) -> bool {
    matches!(
        err,
        CompileError::LoweringError(msg)
            if msg.starts_with("Tier 0 linear-scan allocator ran out of physical")
    )
}
