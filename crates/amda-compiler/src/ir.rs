//! AMDA Core / Tile IR, PTX lowering, legalization passes, LLVM AMDGPU IR emitter,
//! and binary `.amda.ir` serialization.

use crate::error::CompileError;
use crate::ptx::ast::{
    PtxFunc, PtxInstruction, PtxKernel, PtxModule, PtxOperand, PtxStatement, PtxType,
};
use crate::ptx::legalize_sm80::HwMmaSyncShape;
use crate::tile::Bf16OperandAbi;
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Symbol suffix appended to Wave64 `2×32 -> 64-lane` warp-packed companion kernels.
pub const WARP_PACK64_SUFFIX: &str = "__amda_wp64";

/// Maximum per-CTA static shared memory (bytes) eligible for `2×32 -> 64-lane` Wave64 CTA-pair packing.
pub const MAX_WARP_PACK64_SHARED_BYTES: u32 = 16_384;

/// Returns the per-subwarp LDS stride (16-byte aligned) when a Wave64 warp-packed companion kernel
/// allocates partitioned shared memory, or `0` when the kernel does not touch shared memory.
pub fn warp_pack64_subwarp_lds_stride(kernel: &IrKernel) -> u32 {
    let touches_shared = kernel.shared_bytes > 0
        || kernel.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::Load {
                    space: AddressSpace::Shared,
                    ..
                } | IrOp::Store {
                    space: AddressSpace::Shared,
                    ..
                } | IrOp::Atomic {
                    space: AddressSpace::Shared,
                    ..
                }
            )
        });
    if touches_shared {
        align_up_u32(kernel.shared_bytes.max(16), 16)
    } else {
        0
    }
}

/// Returns `true` when `kernel` can safely pack two `block = [32, 1, 1]` CUDA warps into a
/// single `64`-lane hardware Wave64 workgroup on `target` (`shared_bytes <= 16 KiB`, no generic
/// `cvta.to.shared` pointer escaping, and `max_flat_workgroup_size` either `32` or `>= 64`).
pub fn is_wave64_warp_pack_eligible(kernel: &IrKernel, target: IsaTarget) -> bool {
    let max_wg = kernel.metadata.max_flat_workgroup_size;
    if target.native_wave_size() != 64
        || kernel.shared_bytes > MAX_WARP_PACK64_SHARED_BYTES
        || (max_wg != 32 && max_wg < 64)
    {
        return false;
    }
    let uses_lds = warp_pack64_subwarp_lds_stride(kernel) > 0;
    for inst in &kernel.insts {
        match &inst.op {
            IrOp::CvtaToShared { .. } => return false,
            IrOp::Load {
                space: AddressSpace::Generic,
                ..
            }
            | IrOp::Store {
                space: AddressSpace::Generic,
                ..
            }
            | IrOp::Atomic {
                space: AddressSpace::Generic,
                ..
            } if uses_lds => return false,
            _ => {}
        }
    }
    true
}

fn find_or_push_wg_attr(custom_wg_sizes: &mut Vec<(u32, u32)>, min_wg: u32, max_wg: u32) -> usize {
    if min_wg == 1 && max_wg == 1024 {
        return 0;
    }
    if let Some(pos) = custom_wg_sizes
        .iter()
        .position(|&(lo, hi)| lo == min_wg && hi == max_wg)
    {
        return 5 + pos;
    }
    let idx = 5 + custom_wg_sizes.len();
    custom_wg_sizes.push((min_wg, max_wg));
    idx
}

const IR_BINARY_MAGIC: [u8; 8] = *b"AMDAIR03";

/// Strongly typed scalar values in AMDA IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrType {
    U32 = 1,
    I32 = 2,
    U64 = 3,
    I64 = 4,
    F32 = 5,
    F64 = 6,
    Pred = 7,
    U8 = 8,
    I8 = 9,
    U16 = 10,
    I16 = 11,
    F16 = 12,
    Bf16 = 13,
}

impl IrType {
    /// Converts a PTX type into its corresponding AMDA IR register type.
    pub const fn from_ptx(ty: PtxType) -> Self {
        match ty {
            PtxType::Pred => Self::Pred,
            PtxType::B8 | PtxType::U8 => Self::U8,
            PtxType::S8 => Self::I8,
            PtxType::B16 | PtxType::U16 => Self::U16,
            PtxType::S16 => Self::I16,
            PtxType::F16 => Self::F16,
            PtxType::Bf16 => Self::Bf16,
            PtxType::B32 | PtxType::U32 | PtxType::F16x2 => Self::U32,
            PtxType::S32 => Self::I32,
            PtxType::B64 | PtxType::U64 => Self::U64,
            PtxType::S64 => Self::I64,
            PtxType::F32 => Self::F32,
            PtxType::F64 => Self::F64,
        }
    }

    /// Size of this IR scalar type in bytes.
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Pred | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    const fn llvm_ty(self) -> &'static str {
        match self {
            Self::U8 | Self::I8 => "i8",
            Self::U16 | Self::I16 => "i16",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::U32 | Self::I32 => "i32",
            Self::U64 | Self::I64 => "i64",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::Pred => "i1",
        }
    }

    const fn is_signed_int_ty(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::U32),
            2 => Ok(Self::I32),
            3 => Ok(Self::U64),
            4 => Ok(Self::I64),
            5 => Ok(Self::F32),
            6 => Ok(Self::F64),
            7 => Ok(Self::Pred),
            8 => Ok(Self::U8),
            9 => Ok(Self::I8),
            10 => Ok(Self::U16),
            11 => Ok(Self::I16),
            12 => Ok(Self::F16),
            13 => Ok(Self::Bf16),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown IrType tag {tag}"
            ))),
        }
    }
}

/// AMDGPU memory address spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AddressSpace {
    /// Flat generic pointer (`addrspace(0)`).
    Generic = 0,
    /// Global VRAM buffer (`addrspace(1)`).
    Global = 1,
    /// Workgroup shared LDS (`addrspace(3)`).
    Shared = 3,
    /// Constant memory (`addrspace(4)`).
    Constant = 4,
    /// Per-lane private scratch (`addrspace(5)`).
    Private = 5,
}

impl AddressSpace {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Generic),
            1 => Ok(Self::Global),
            3 => Ok(Self::Shared),
            4 => Ok(Self::Constant),
            5 => Ok(Self::Private),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown AddressSpace tag {tag}"
            ))),
        }
    }
}

/// Legalized wavefront execution mode targeting RDNA vs CDNA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WaveMode {
    /// RDNA native Wave32 (1:1 mapping for CUDA 32-lane warps).
    NativeWave32 = 1,
    /// CDNA Wave64 emulating two 32-lane virtual CUDA warps per hardware wavefront.
    EmulatedWave32OnWave64 = 2,
    /// CDNA native Wave64 (no 32-lane warp assumptions detected).
    NativeWave64 = 3,
}

impl WaveMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::NativeWave32),
            2 => Ok(Self::EmulatedWave32OnWave64),
            3 => Ok(Self::NativeWave64),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown WaveMode tag {tag}"
            ))),
        }
    }
}

/// Thread/workgroup identification special registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecialReg {
    TidX = 0,
    TidY = 1,
    TidZ = 2,
    CtaIdX = 3,
    CtaIdY = 4,
    CtaIdZ = 5,
    NtidX = 6,
    NtidY = 7,
    NtidZ = 8,
    NctaIdX = 9,
    NctaIdY = 10,
    NctaIdZ = 11,
    LaneId = 12,
}

impl SpecialReg {
    fn from_name(s: &str) -> Option<Self> {
        match s {
            "%tid.x" => Some(Self::TidX),
            "%tid.y" => Some(Self::TidY),
            "%tid.z" => Some(Self::TidZ),
            "%ctaid.x" => Some(Self::CtaIdX),
            "%ctaid.y" => Some(Self::CtaIdY),
            "%ctaid.z" => Some(Self::CtaIdZ),
            "%ntid.x" => Some(Self::NtidX),
            "%ntid.y" => Some(Self::NtidY),
            "%ntid.z" => Some(Self::NtidZ),
            "%nctaid.x" => Some(Self::NctaIdX),
            "%nctaid.y" => Some(Self::NctaIdY),
            "%nctaid.z" => Some(Self::NctaIdZ),
            "%laneid" => Some(Self::LaneId),
            _ => None,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::TidX),
            1 => Ok(Self::TidY),
            2 => Ok(Self::TidZ),
            3 => Ok(Self::CtaIdX),
            4 => Ok(Self::CtaIdY),
            5 => Ok(Self::CtaIdZ),
            6 => Ok(Self::NtidX),
            7 => Ok(Self::NtidY),
            8 => Ok(Self::NtidZ),
            9 => Ok(Self::NctaIdX),
            10 => Ok(Self::NctaIdY),
            11 => Ok(Self::NctaIdZ),
            12 => Ok(Self::LaneId),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown SpecialReg tag {tag}"
            ))),
        }
    }
}

/// Comparison predicates for `Setp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CmpOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

impl CmpOp {
    fn from_modifiers(mods: &[String]) -> Option<Self> {
        for m in mods {
            match m.as_str() {
                "eq" | "equ" => return Some(Self::Eq),
                "ne" | "neu" => return Some(Self::Ne),
                "lt" | "ltu" | "lo" => return Some(Self::Lt),
                "le" | "leu" | "ls" => return Some(Self::Le),
                "gt" | "gtu" | "hi" => return Some(Self::Gt),
                "ge" | "geu" | "hs" => return Some(Self::Ge),
                _ => {}
            }
        }
        None
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Eq),
            1 => Ok(Self::Ne),
            2 => Ok(Self::Lt),
            3 => Ok(Self::Le),
            4 => Ok(Self::Gt),
            5 => Ok(Self::Ge),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown CmpOp tag {tag}"
            ))),
        }
    }
}

/// Binary arithmetic and bitwise operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    MulWide = 3,
    Div = 4,
    Shl = 5,
    Shr = 6,
    And = 7,
    Or = 8,
    Xor = 9,
    Min = 10,
    Max = 11,
    Rem = 12,
}

impl BinOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Add),
            1 => Ok(Self::Sub),
            2 => Ok(Self::Mul),
            3 => Ok(Self::MulWide),
            4 => Ok(Self::Div),
            5 => Ok(Self::Shl),
            6 => Ok(Self::Shr),
            7 => Ok(Self::And),
            8 => Ok(Self::Or),
            9 => Ok(Self::Xor),
            10 => Ok(Self::Min),
            11 => Ok(Self::Max),
            12 => Ok(Self::Rem),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown BinOp tag {tag}"
            ))),
        }
    }
}

/// Unary transcendental and reciprocal math operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnaryMathOp {
    Rcp = 0,
    Sqrt = 1,
    Rsqrt = 2,
    Ex2 = 3,
    Lg2 = 4,
    Sin = 5,
    Cos = 6,
    Tanh = 7,
}

impl UnaryMathOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Rcp),
            1 => Ok(Self::Sqrt),
            2 => Ok(Self::Rsqrt),
            3 => Ok(Self::Ex2),
            4 => Ok(Self::Lg2),
            5 => Ok(Self::Sin),
            6 => Ok(Self::Cos),
            7 => Ok(Self::Tanh),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown UnaryMathOp tag {tag}"
            ))),
        }
    }
}

/// Warp shuffle direction mode (`shfl.sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShuffleMode {
    Down = 0,
    Up = 1,
    Bfly = 2,
    Idx = 3,
}

impl ShuffleMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Down),
            1 => Ok(Self::Up),
            2 => Ok(Self::Bfly),
            3 => Ok(Self::Idx),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown ShuffleMode tag {tag}"
            ))),
        }
    }
}

/// Warp predicate vote mode (`vote.sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VoteMode {
    Ballot = 0,
    Any = 1,
    All = 2,
}

impl VoteMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Ballot),
            1 => Ok(Self::Any),
            2 => Ok(Self::All),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown VoteMode tag {tag}"
            ))),
        }
    }
}

/// Atomic read-modify-write operation (`atom` / `red`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomicOp {
    Add = 0,
    Min = 1,
    Max = 2,
    And = 3,
    Or = 4,
    Xor = 5,
    Exch = 6,
    Cas = 7,
}

impl AtomicOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Add),
            1 => Ok(Self::Min),
            2 => Ok(Self::Max),
            3 => Ok(Self::And),
            4 => Ok(Self::Or),
            5 => Ok(Self::Xor),
            6 => Ok(Self::Exch),
            7 => Ok(Self::Cas),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown AtomicOp tag {tag}"
            ))),
        }
    }
}

/// Operands in AMDA IR instructions.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOperand {
    /// Virtual register index.
    Reg(u32),
    /// Unsigned integer immediate.
    ImmU64(u64),
    /// Signed integer immediate.
    ImmI64(i64),
    /// Floating-point immediate.
    ImmF64(f64),
    /// Built-in hardware thread/block/lane special register.
    Special(SpecialReg),
    /// Kernel parameter index.
    Param(u32),
    /// Byte offset of a `.shared` LDS symbol.
    SharedOffset(u32),
    /// Byte offset of a `.local` per-thread scratch symbol.
    LocalOffset(u32),
}

/// Optional instruction execution predicate guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrPredGuard {
    pub reg: u32,
    pub negated: bool,
}

/// Single AMDA IR instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct IrInst {
    pub pred: Option<IrPredGuard>,
    pub op: IrOp,
}

/// AMDA IR operation variants.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    LoadParam {
        dst: u32,
        ty: IrType,
        param_idx: u32,
        offset: u32,
    },
    Load {
        dst: u32,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    Store {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        src: IrOperand,
    },
    CvtaToGlobal {
        dst: u32,
        src: IrOperand,
    },
    CvtaToShared {
        dst: u32,
        src: IrOperand,
    },
    Mov {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Cvt {
        dst: u32,
        dst_ty: IrType,
        src_ty: IrType,
        src: IrOperand,
    },
    Neg {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Abs {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Bin {
        op: BinOp,
        dst: u32,
        ty: IrType,
        lhs: IrOperand,
        rhs: IrOperand,
    },
    Mad {
        dst: u32,
        ty: IrType,
        a: IrOperand,
        b: IrOperand,
        c: IrOperand,
    },
    Setp {
        cmp: CmpOp,
        dst: u32,
        ty: IrType,
        lhs: IrOperand,
        rhs: IrOperand,
    },
    Selp {
        dst: u32,
        ty: IrType,
        a: IrOperand,
        b: IrOperand,
        pred: u32,
    },
    Label(String),
    Branch(String),
    Barrier,
    MemBar,
    UnaryMath {
        op: UnaryMathOp,
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Bfe {
        dst: u32,
        signed: bool,
        src: IrOperand,
        pos: IrOperand,
        len: IrOperand,
    },
    Bfi {
        dst: u32,
        insert: IrOperand,
        base: IrOperand,
        pos: IrOperand,
        len: IrOperand,
    },
    Prmt {
        dst: u32,
        a: IrOperand,
        b: IrOperand,
        sel: IrOperand,
    },
    Dp4a {
        dst: u32,
        a_signed: bool,
        b_signed: bool,
        a: IrOperand,
        b: IrOperand,
        c: IrOperand,
    },
    Atomic {
        op: AtomicOp,
        dst: Option<u32>,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        val: IrOperand,
        cmp: Option<IrOperand>,
    },
    WarpShuffle {
        dst: u32,
        mode: ShuffleMode,
        src: IrOperand,
        lane_delta: IrOperand,
        width: u32,
    },
    WarpVote {
        mode: VoteMode,
        dst: u32,
        pred: u32,
        negated: bool,
    },
    MmaSync {
        kind: MmaSyncKind,
        dsts: [u32; 4],
        a: [u32; 4],
        b: [u32; 2],
        c: [u32; 4],
    },
    Return,
}

/// Supported PTX `mma.sync.aligned` shapes lowered to hardware `MFMA`/`WMMA` intrinsics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MmaSyncKind {
    F32F16M16N8K16 = 1,
    F32Bf16M16N8K16 = 2,
    S32S8M16N8K32 = 3,
}

impl MmaSyncKind {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::F32F16M16N8K16),
            2 => Ok(Self::F32Bf16M16N8K16),
            3 => Ok(Self::S32S8M16N8K32),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown MmaSyncKind tag {tag}"
            ))),
        }
    }
}

/// Kernel parameter descriptor in AMDA IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrParam {
    pub name: String,
    pub ty: IrType,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub is_global_ptr: bool,
}

/// Packed FP16x2 vector operation lowered to `<2 x half>` in LLVM IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum F16x2Op {
    Add = 1,
    Sub = 2,
    Mul = 3,
    Fma = 4,
    Neg = 5,
    Abs = 6,
    Min = 7,
    Max = 8,
}

impl F16x2Op {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::Add),
            2 => Ok(Self::Sub),
            3 => Ok(Self::Mul),
            4 => Ok(Self::Fma),
            5 => Ok(Self::Neg),
            6 => Ok(Self::Abs),
            7 => Ok(Self::Min),
            8 => Ok(Self::Max),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown F16x2Op tag {tag}"
            ))),
        }
    }
}

/// Float-to-integral-value rounding modifier on `cvt.{rni,rzi,rmi,rpi}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FloatRoundIntMode {
    Rni = 1,
    Rzi = 2,
    Rmi = 3,
    Rpi = 4,
}

impl FloatRoundIntMode {
    fn from_modifiers(mods: &[String]) -> Option<Self> {
        for m in mods {
            match m.as_str() {
                "rni" => return Some(Self::Rni),
                "rzi" => return Some(Self::Rzi),
                "rmi" => return Some(Self::Rmi),
                "rpi" => return Some(Self::Rpi),
                _ => {}
            }
        }
        None
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::Rni),
            2 => Ok(Self::Rzi),
            3 => Ok(Self::Rmi),
            4 => Ok(Self::Rpi),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown FloatRoundIntMode tag {tag}"
            ))),
        }
    }
}

/// Direct LLVM intrinsic / vector-IR specialization attached to an instruction range `[start_pc..=end_pc]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum LlvmCustomOp {
    Clz {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    Popc {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    Brev {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    F16x2 {
        op: F16x2Op,
        sat: bool,
        dst: u32,
        a: IrOperand,
        b: Option<IrOperand>,
        c: Option<IrOperand>,
    },
    CvtRound {
        dst: u32,
        dst_ty: IrType,
        src_ty: IrType,
        src: IrOperand,
        round_int: Option<FloatRoundIntMode>,
        sat: bool,
    },
    ReadCycleCounter {
        dst: u32,
        is_64: bool,
    },
    VolatileLoad {
        dst: u32,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    VolatileStore {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        src: IrOperand,
    },
}

/// Span `[start_pc..=end_pc]` in `IrKernel::insts` replaced with native LLVM IR during Tier 1 emission.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LlvmSpan {
    pub start_pc: u32,
    pub end_pc: u32,
    pub op: LlvmCustomOp,
}

/// Lowered AMDA IR kernel ready for LLVM IR emission or virtual GPU execution.
#[derive(Debug, Clone, PartialEq)]
pub struct IrKernel {
    pub name: String,
    pub params: Vec<IrParam>,
    /// Register table storing the IR type of each `Reg(idx)`.
    pub reg_types: Vec<IrType>,
    /// Static LDS shared memory required per workgroup in bytes.
    pub shared_bytes: u32,
    /// Static `.local` private scratch memory required per work-item in bytes.
    pub private_bytes: u32,
    /// Legalized wavefront execution mode.
    pub wave_mode: WaveMode,
    /// Instruction stream.
    pub insts: Vec<IrInst>,
    /// Computed HSACO metadata.
    pub metadata: KernelMetadata,
    /// Packed `.const` / constant `.global` data emitted into `addrspace(4)`.
    pub const_data: Vec<u8>,
    /// Direct LLVM intrinsic / `<2 x half>` spans for Tier 1 codegen.
    pub(crate) llvm_spans: Vec<LlvmSpan>,
}

/// Lowered AMDA IR module containing one or more kernels.
#[derive(Debug, Clone, PartialEq)]
pub struct IrModule {
    pub target: IsaTarget,
    pub kernels: Vec<IrKernel>,
}

/// Fusion opportunity detected between adjacent kernel launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionCandidate {
    pub kernel_names: Vec<String>,
    pub fusion_kind: String,
    pub estimated_bandwidth_saved_pct: u32,
}

/// Analyzes adjacent kernels for cross-boundary producer-consumer fusion opportunities.
pub fn analyze_kernel_fusion(kernels: &[&IrKernel]) -> Vec<FusionCandidate> {
    let mut out = Vec::new();
    for pair in kernels.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let a_writes_global = a
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::Store { space: AddressSpace::Global, .. }));
        let b_reads_global = b
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::Load { space: AddressSpace::Global, .. }));
        if a_writes_global && b_reads_global && a.shared_bytes == 0 && b.shared_bytes == 0 {
            out.push(FusionCandidate {
                kernel_names: vec![a.name.clone(), b.name.clone()],
                fusion_kind: "ElementwiseProducerConsumer".to_owned(),
                estimated_bandwidth_saved_pct: 33,
            });
        }
    }
    out
}

/// Lowers a parsed [`PtxModule`] into an AMDA [`IrModule`] legalized for `target`.
/// Lowers a parsed [`PtxModule`] into an AMDA [`IrModule`] legalized for `target`.
pub fn lower_ptx_to_ir(module: &PtxModule, target: IsaTarget) -> Result<IrModule, CompileError> {
    let keep_hw_mma_sync = crate::cache::tier1_has_external_llvm()
        && crate::mmq::mmq_matrix_supported(target)
        && std::env::var("AMDA_DISABLE_HW_MMA_SYNC").as_deref() != Ok("1");
    if crate::ptx::legalize_sm80::module_needs_sm80_legalization_with_options(
        module,
        keep_hw_mma_sync,
    ) {
        let legal = crate::ptx::legalize_sm80::legalize_sm80_with_options(
            module,
            keep_hw_mma_sync,
        )?;
        return lower_ptx_to_ir_legal(&legal, target);
    }
    lower_ptx_to_ir_legal(module, target)
}

fn lower_ptx_to_ir_legal(module: &PtxModule, target: IsaTarget) -> Result<IrModule, CompileError> {
    let mut kernels = Vec::with_capacity(module.kernels.len());
    for ptx_k in &module.kernels {
        kernels.push(lower_kernel(module, ptx_k, target)?);
    }
    Ok(IrModule { target, kernels })
}

fn lower_kernel(
    module: &PtxModule,
    ptx_k: &PtxKernel,
    target: IsaTarget,
) -> Result<IrKernel, CompileError> {
    let func_map: HashMap<&str, &PtxFunc> =
        module.funcs.iter().map(|f| (f.name.as_str(), f)).collect();

    // 1. Register allocation map
    let mut reg_map: HashMap<String, u32> = HashMap::new();
    let mut reg_types: Vec<IrType> = Vec::new();

    for decl in &ptx_k.regs {
        let ir_ty = IrType::from_ptx(decl.ty);
        match decl.count {
            Some(n) => {
                for idx in 0..n {
                    let name = format!("{}{idx}", decl.prefix);
                    if let std::collections::hash_map::Entry::Vacant(e) = reg_map.entry(name) {
                        let id = reg_types.len() as u32;
                        e.insert(id);
                        reg_types.push(ir_ty);
                    }
                }
            }
            None => {
                if !reg_map.contains_key(&decl.prefix) {
                    let id = reg_types.len() as u32;
                    reg_map.insert(decl.prefix.clone(), id);
                    reg_types.push(ir_ty);
                }
            }
        }
    }

    // 2. Shared memory symbol table (module-level + kernel-level, incl. `.extern .shared`)
    let mut shared_offsets: HashMap<String, u32> = HashMap::new();
    let mut shared_bytes = 0u32;
    for s in module
        .shared_decls
        .iter()
        .chain(ptx_k.shared_decls.iter())
        .filter(|s| !s.is_extern)
    {
        let align = s.align.max(s.ty.byte_size()).max(1);
        shared_bytes = align_up_u32(shared_bytes, align);
        shared_offsets.insert(s.name.clone(), shared_bytes);
        shared_bytes += s.ty.byte_size() * s.count.max(1);
    }
    shared_bytes = align_up_u32(shared_bytes, 16);
    for s in module
        .shared_decls
        .iter()
        .chain(ptx_k.shared_decls.iter())
        .filter(|s| s.is_extern)
    {
        let align = s.align.max(s.ty.byte_size()).max(1);
        let ext_off = align_up_u32(shared_bytes, align);
        shared_offsets.insert(s.name.clone(), ext_off);
    }

    // 2b. Module- and kernel-scope `.const` / initialized `.global` allocations (`addrspace(4)`)
    let mut const_offsets: HashMap<String, u32> = HashMap::new();
    let mut const_data: Vec<u8> = Vec::new();
    for c in module
        .const_decls
        .iter()
        .chain(ptx_k.const_decls.iter())
        .chain(module.funcs.iter().flat_map(|f| f.const_decls.iter()))
        .filter(|c| !c.is_extern)
    {
        if const_offsets.contains_key(&c.name) {
            continue;
        }
        let align = c.align.max(c.ty.byte_size()).max(1);
        let aligned_off = align_up_u32(const_data.len() as u32, align);
        const_data.resize(aligned_off as usize, 0);
        const_offsets.insert(c.name.clone(), aligned_off);
        const_data.extend_from_slice(&c.init_bytes);
    }

    // 2c. Per-thread `.local` private scratch allocations
    let mut local_offsets: HashMap<String, u32> = HashMap::new();
    let mut private_bytes = 0u32;
    for l in &ptx_k.local_decls {
        let align = l.align.max(l.ty.byte_size()).max(1);
        private_bytes = align_up_u32(private_bytes, align);
        local_offsets.insert(l.name.clone(), private_bytes);
        private_bytes += l.ty.byte_size() * l.count.max(1);
    }
    private_bytes = align_up_u32(private_bytes, 16);

    // 3. Determine which params are used as global pointers via cvta/global ld/st
    let mut param_name_to_idx: HashMap<String, u32> = HashMap::new();
    for (idx, p) in ptx_k.params.iter().enumerate() {
        param_name_to_idx.insert(p.name.clone(), idx as u32);
    }

    // Track register address spaces for legalization
    let mut reg_spaces: HashMap<u32, AddressSpace> = HashMap::new();
    let mut ptr_params: HashSet<u32> = HashSet::new();
    let mut addr_taken_params: HashSet<u32> = HashSet::new();
    let mut uses_warp_ops = false;

    // Pre-scan for `ld.param` -> `cvta.to.global` provenance and warp instructions (kernel + helpers)
    let mut param_dest_regs: HashMap<u32, u32> = HashMap::new();
    for stmt in ptx_k
        .statements
        .iter()
        .chain(module.funcs.iter().flat_map(|f| f.statements.iter()))
    {
        if let PtxStatement::Instruction(inst) = stmt {
            if matches!(inst.opcode.as_str(), "shfl" | "vote") {
                uses_warp_ops = true;
            }
            if inst.opcode == "ld" && inst.modifiers.iter().any(|m| m == "param") {
                if let (Some(PtxOperand::Reg(dst)), Some(PtxOperand::Mem { base, .. })) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    if let (Some(&reg_id), Some(&pidx)) =
                        (reg_map.get(dst), param_name_to_idx.get(base))
                    {
                        param_dest_regs.insert(reg_id, pidx);
                    }
                }
            }
            if inst.opcode == "cvta" && inst.modifiers.iter().any(|m| m == "global") {
                if let (Some(PtxOperand::Reg(dst)), Some(PtxOperand::Reg(src))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    if let Some(&src_id) = reg_map.get(src) {
                        if let Some(&pidx) = param_dest_regs.get(&src_id) {
                            ptr_params.insert(pidx);
                        }
                    }
                    if let Some(&dst_id) = reg_map.get(dst) {
                        reg_spaces.insert(dst_id, AddressSpace::Global);
                    }
                }
            }
            for op in &inst.operands {
                if operand_mentions_warp_reg(op) {
                    uses_warp_ops = true;
                }
                collect_addr_taken_params(op, &param_name_to_idx, &mut addr_taken_params);
            }
        }
    }

    // 4. Compute kernarg offsets & metadata
    let mut ir_params = Vec::with_capacity(ptx_k.params.len());
    let mut arg_metas = Vec::with_capacity(ptx_k.params.len());
    let mut offset = 0u32;

    for (idx, p) in ptx_k.params.iter().enumerate() {
        let ir_ty = IrType::from_ptx(p.ty);
        let size = p.ty.byte_size() * p.count.max(1);
        let align = p
            .align
            .unwrap_or_else(|| size.min(8).next_power_of_two())
            .clamp(1, 16);
        offset = align_up_u32(offset, align);

        let is_global_ptr = size == 8
            && (p.is_ptr
                || ptr_params.contains(&(idx as u32))
                || matches!(p.ty, PtxType::U64 | PtxType::B64));

        ir_params.push(IrParam {
            name: p.name.clone(),
            ty: ir_ty,
            offset,
            size,
            align,
            is_global_ptr,
        });
        arg_metas.push(KernelArgMetadata {
            name: p.name.clone(),
            offset,
            size,
            value_kind: if is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        offset += size;
    }
    let kernarg_segment_size = align_up_u32(offset, 8);

    // 5. Lower instructions with address space inference and `.func` inlining
    let mut insts = Vec::with_capacity(ptx_k.statements.len());
    let mut llvm_spans = Vec::new();
    let mut carry_reg: Option<u32> = None;

    // Spill any address-taken kernel parameters (`mov.u64 %rd, param_struct`) into `.local`
    // private scratch so indirect `ld.param [%rd + off]` and dynamic array indexing resolve cleanly.
    if !addr_taken_params.is_empty() {
        let mut sorted_pidxs: Vec<u32> = addr_taken_params.into_iter().collect();
        sorted_pidxs.sort_unstable();
        for pidx in sorted_pidxs {
            if let Some(p) = ir_params.get(pidx as usize) {
                private_bytes = align_up_u32(private_bytes, 8);
                let slot_off = private_bytes;
                local_offsets.insert(p.name.clone(), slot_off);
                private_bytes = align_up_u32(private_bytes + p.size.max(1), 8);

                let mut cur = 0u32;
                while cur < p.size {
                    let rem = p.size - cur;
                    let (chunk_ty, step) = if rem >= 8 && cur.is_multiple_of(8) {
                        (IrType::U64, 8u32)
                    } else if rem >= 4 && cur.is_multiple_of(4) {
                        (IrType::U32, 4u32)
                    } else {
                        (IrType::U8, 1u32)
                    };
                    let tmp = reg_types.len() as u32;
                    reg_types.push(chunk_ty);
                    insts.push(IrInst {
                        pred: None,
                        op: IrOp::LoadParam {
                            dst: tmp,
                            ty: chunk_ty,
                            param_idx: pidx,
                            offset: cur,
                        },
                    });
                    insts.push(IrInst {
                        pred: None,
                        op: IrOp::Store {
                            ty: chunk_ty,
                            space: AddressSpace::Private,
                            base: IrOperand::LocalOffset(slot_off),
                            offset: i64::from(cur),
                            src: IrOperand::Reg(tmp),
                        },
                    });
                    cur += step;
                }
            }
        }
        private_bytes = align_up_u32(private_bytes, 16);
    }

    let mut inline_ctx = LowerCtx {
        func_map: &func_map,
        reg_map: &mut reg_map,
        reg_types: &mut reg_types,
        reg_spaces: &mut reg_spaces,
        param_map: &param_name_to_idx,
        shared_offsets: &shared_offsets,
        const_offsets: &const_offsets,
        local_offsets: &mut local_offsets,
        private_bytes: &mut private_bytes,
        carry_reg: &mut carry_reg,
        llvm_spans: &mut llvm_spans,
        inline_counter: 0,
    };

    for stmt in &ptx_k.statements {
        match stmt {
            PtxStatement::Label(lbl) => insts.push(IrInst {
                pred: None,
                op: IrOp::Label(lbl.clone()),
            }),
            PtxStatement::Instruction(inst) => {
                lower_instruction(
                    inst,
                    &mut inline_ctx,
                    &HashMap::new(),
                    &HashMap::new(),
                    None,
                    &mut insts,
                    0,
                )?;
            }
        }
    }

    let wave_mode = if target.is_rdna() {
        WaveMode::NativeWave32
    } else if uses_warp_ops {
        WaveMode::EmulatedWave32OnWave64
    } else {
        WaveMode::NativeWave64
    };

    let max_flat_workgroup_size = ptx_k
        .maxntid
        .or(ptx_k.reqntid)
        .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z).clamp(1, 1024))
        .unwrap_or(1024);

    let metadata = KernelMetadata {
        name: ptx_k.name.clone(),
        symbol: format!("{}.kd", ptx_k.name),
        kernarg_segment_size,
        group_segment_fixed_size: shared_bytes,
        private_segment_fixed_size: private_bytes,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size,
        args: arg_metas,
    };

    Ok(IrKernel {
        name: ptx_k.name.clone(),
        params: ir_params,
        reg_types,
        shared_bytes,
        private_bytes,
        wave_mode,
        insts,
        metadata,
        const_data,
        llvm_spans,
    })
}

fn operand_mentions_warp_reg(op: &PtxOperand) -> bool {
    match op {
        PtxOperand::Reg(r) | PtxOperand::NegatedReg(r) => matches!(
            r.as_str(),
            "%laneid"
                | "%lanemask_eq"
                | "%lanemask_lt"
                | "%lanemask_le"
                | "%lanemask_gt"
                | "%lanemask_ge"
        ),
        PtxOperand::Tuple(items) => items.iter().any(operand_mentions_warp_reg),
        _ => false,
    }
}

struct LowerCtx<'a> {
    func_map: &'a HashMap<&'a str, &'a PtxFunc>,
    reg_map: &'a mut HashMap<String, u32>,
    reg_types: &'a mut Vec<IrType>,
    reg_spaces: &'a mut HashMap<u32, AddressSpace>,
    param_map: &'a HashMap<String, u32>,
    shared_offsets: &'a HashMap<String, u32>,
    const_offsets: &'a HashMap<String, u32>,
    local_offsets: &'a mut HashMap<String, u32>,
    private_bytes: &'a mut u32,
    carry_reg: &'a mut Option<u32>,
    llvm_spans: &'a mut Vec<LlvmSpan>,
    inline_counter: u32,
}

#[allow(clippy::too_many_arguments)]
fn lower_instruction(
    inst: &PtxInstruction,
    ctx: &mut LowerCtx<'_>,
    local_in_params: &HashMap<String, u32>,
    local_ret_params: &HashMap<String, u32>,
    callee_ret_label: Option<&str>,
    out: &mut Vec<IrInst>,
    inline_depth: usize,
) -> Result<(), CompileError> {
    let pred = match &inst.pred {
        Some(p) => {
            let reg = resolve_reg(ctx.reg_map, ctx.reg_types, &p.reg, IrType::Pred);
            Some(IrPredGuard {
                reg,
                negated: p.negated,
            })
        }
        None => None,
    };

    let inst_ty = infer_inst_type(&inst.modifiers).unwrap_or(IrType::U32);
    let is_f16x2 = inst.modifiers.iter().any(|m| m == "f16x2");
    // Packed f16x2 operations use a U32 carrier, but are floating-point operations.
    // Other integer .sat forms must not silently lower as wrapping arithmetic.
    if inst.modifiers.iter().any(|m| m == "sat")
        && matches!(
            inst_ty,
            IrType::U8
                | IrType::I8
                | IrType::U16
                | IrType::I16
                | IrType::U32
                | IrType::I32
                | IrType::U64
                | IrType::I64
        )
        && inst.opcode != "cvt"
        && !(is_f16x2
            && matches!(
                inst.opcode.as_str(),
                "add" | "sub" | "mul" | "fma" | "mad" | "neg" | "abs" | "min" | "max"
            ))
        && !(inst.opcode == "add" && inst_ty == IrType::I32 && !is_f16x2)
    {
        return Err(CompileError::LoweringError(format!(
            "unsupported integer .sat form '{}.{}'",
            inst.opcode,
            inst.modifiers.join(".")
        )));
    }
    let vec_len: usize = if inst.modifiers.iter().any(|m| m == "v4") {
        4
    } else if inst.modifiers.iter().any(|m| m == "v2") {
        2
    } else {
        1
    };

    match inst.opcode.as_str() {
        "call" => {
            return inline_ptx_call(inst, pred, ctx, out, inline_depth);
        }
        "ld" => {
            let (base_name, offset) = expect_mem_operand(&inst.operands, 1, "ld src")?;
            let is_param_space = inst.modifiers.iter().any(|m| m == "param");
            if is_param_space {
                if let Some(&param_vreg) = local_in_params.get(base_name) {
                    let dst_name = expect_reg_operand(&inst.operands, 0, "ld.param inline dst")?;
                    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                    emit_reg_copy_or_widen(dst, param_vreg, inst_ty, pred, ctx, out);
                    return Ok(());
                }
                if let Some(&param_idx) = ctx.param_map.get(base_name) {
                    if vec_len > 1 {
                        let dst_names =
                            extract_reg_list(&inst.operands[0], vec_len, "ld.param vector dst")?;
                        let stride = inst_ty.byte_size();
                        for (i, dname) in dst_names.iter().enumerate() {
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                            let off_u32 = u32::try_from(offset + (i as i64) * i64::from(stride))
                                .map_err(|_| {
                                    CompileError::LoweringError(
                                        "negative ld.param offset".to_owned(),
                                    )
                                })?;
                            emit_load_param_maybe_widen(
                                dst, inst_ty, param_idx, off_u32, pred, ctx, out,
                            );
                        }
                    } else {
                        let dst_name = expect_reg_operand(&inst.operands, 0, "ld dst")?;
                        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                        let off_u32 = u32::try_from(offset).map_err(|_| {
                            CompileError::LoweringError("negative ld.param offset".to_owned())
                        })?;
                        emit_load_param_maybe_widen(
                            dst, inst_ty, param_idx, off_u32, pred, ctx, out,
                        );
                    }
                    return Ok(());
                }
                if (base_name.starts_with("%__s") || base_name.starts_with("%__r_"))
                    && ctx.reg_map.contains_key(base_name)
                {
                    let call_vreg = ctx.reg_map[base_name];
                    let dst_name = expect_reg_operand(&inst.operands, 0, "ld.param retval dst")?;
                    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                    emit_reg_copy_or_widen(dst, call_vreg, inst_ty, pred, ctx, out);
                    return Ok(());
                }
                // Otherwise `base_name` is a 64-bit register pointing into spilled `.param`
                // private scratch (`AddressSpace::Private`); fall through below.
            }

            let explicit_space = if is_param_space {
                Some(AddressSpace::Private)
            } else {
                space_from_modifiers(&inst.modifiers)
            };
            let (base_op, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.local_offsets,
            )?;
            let space = if inferred_space == AddressSpace::Constant {
                AddressSpace::Constant
            } else {
                explicit_space.unwrap_or(inferred_space)
            };
            let is_volatile = inst.modifiers.iter().any(|m| m == "volatile");

            if vec_len > 1 {
                let dst_names = extract_reg_list(&inst.operands[0], vec_len, "ld vector dst")?;
                let stride = i64::from(inst_ty.byte_size());
                for (i, dname) in dst_names.iter().enumerate() {
                    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                    emit_load_maybe_widen(
                        dst,
                        inst_ty,
                        space,
                        base_op.clone(),
                        offset + (i as i64) * stride,
                        false,
                        pred,
                        ctx,
                        out,
                    );
                }
            } else {
                let dst_name = expect_reg_operand(&inst.operands, 0, "ld dst")?;
                let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                emit_load_maybe_widen(
                    dst, inst_ty, space, base_op, offset, is_volatile, pred, ctx, out,
                );
            }
            return Ok(());
        }
        "st" => {
            let (base_name, offset) = expect_mem_operand(&inst.operands, 0, "st dst")?;
            if inst.modifiers.iter().any(|m| m == "param") {
                if let Some(param_vreg) = local_ret_params
                    .get(base_name)
                    .copied()
                    .or_else(|| {
                        if base_name.starts_with("%__s") || base_name.starts_with("%__r_") {
                            ctx.reg_map.get(base_name).copied()
                        } else {
                            None
                        }
                    })
                {
                    if vec_len > 1 {
                        // Call-site vector st.param (e.g. st.param.v2.b32 [param0+0], {%r1, %r2})
                        if let Some(PtxOperand::Tuple(items)) = inst.operands.get(1) {
                            if let Some(first) = items.first() {
                                let dst_ty = ctx.reg_types[param_vreg as usize];
                                let src = lower_op_ctx(first, pred, ctx, out, dst_ty)?;
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Mov {
                                        dst: param_vreg,
                                        ty: dst_ty,
                                        src,
                                    },
                                });
                            }
                        }
                        return Ok(());
                    }
                    let src_op = inst.operands.get(1).ok_or_else(|| {
                        CompileError::LoweringError("st.param missing src".to_owned())
                    })?;
                    let dst_ty = ctx.reg_types[param_vreg as usize];
                    let src = lower_op_ctx(src_op, pred, ctx, out, dst_ty)?;
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: param_vreg,
                            ty: dst_ty,
                            src,
                        },
                    });
                    return Ok(());
                }
            }
            let explicit_space = space_from_modifiers(&inst.modifiers);
            let (base_op, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.local_offsets,
            )?;
            let space = if inferred_space == AddressSpace::Constant {
                AddressSpace::Constant
            } else {
                explicit_space.unwrap_or(inferred_space)
            };
            let is_volatile = inst.modifiers.iter().any(|m| m == "volatile");

            if vec_len > 1 {
                let src_op = inst.operands.get(1).ok_or_else(|| {
                    CompileError::LoweringError("st.v* missing tuple operand".to_owned())
                })?;
                let items = match src_op {
                    PtxOperand::Tuple(v) if v.len() >= vec_len => v,
                    _ => {
                        return Err(CompileError::LoweringError(
                            "expected vector tuple operand for st.v2/v4".to_owned(),
                        ))
                    }
                };
                let stride = i64::from(inst_ty.byte_size());
                for (i, item) in items.iter().take(vec_len).enumerate() {
                    let src = lower_op_ctx(item, pred, ctx, out, inst_ty)?;
                    out.push(IrInst {
                        pred,
                        op: IrOp::Store {
                            ty: inst_ty,
                            space,
                            base: base_op.clone(),
                            offset: offset + (i as i64) * stride,
                            src,
                        },
                    });
                }
            } else {
                let src_op = inst.operands.get(1).ok_or_else(|| {
                    CompileError::LoweringError("st missing source operand".to_owned())
                })?;
                let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
                let pc = out.len() as u32;
                out.push(IrInst {
                    pred,
                    op: IrOp::Store {
                        ty: inst_ty,
                        space,
                        base: base_op.clone(),
                        offset,
                        src: src.clone(),
                    },
                });
                if is_volatile && pred.is_none() {
                    ctx.llvm_spans.push(LlvmSpan {
                        start_pc: pc,
                        end_pc: pc,
                        op: LlvmCustomOp::VolatileStore {
                            ty: inst_ty,
                            space,
                            base: base_op,
                            offset,
                            src,
                        },
                    });
                }
            }
            return Ok(());
        }
        _ => {}
    }

    // Handle multi-instruction lowering cases (`mov` pack/unpack, `f16x2`, `mul.hi`, carry-chain,
    // `lop3`, `clz`/`popc`/`brev`, `sad`, `not`/`cnot`, `cvt` round/sat/f16x2, `setp` combiner)
    if is_f16x2
        && matches!(
            inst.opcode.as_str(),
            "add" | "sub" | "mul" | "fma" | "mad" | "neg" | "abs" | "min" | "max"
        )
    {
        return lower_f16x2_inst(inst, pred, ctx, out);
    }

    match inst.opcode.as_str() {
        "mov" => {
            if inst.operands.len() >= 2 {
                match (&inst.operands[0], &inst.operands[1]) {
                    (PtxOperand::Tuple(dsts), src_op) if dsts.len() == 2 => {
                        return lower_tuple_unpack_mov(inst_ty, dsts, src_op, pred, ctx, out);
                    }
                    (PtxOperand::Reg(dst_name), PtxOperand::Tuple(srcs)) if srcs.len() == 2 => {
                        return lower_tuple_pack_mov(inst_ty, dst_name, srcs, pred, ctx, out);
                    }
                    _ => {}
                }
            }
        }
        "cvt" => {
            if is_f16x2 && inst.operands.len() >= 3 {
                return lower_cvt_f16x2_from_f32x2(inst, pred, ctx, out);
            }
            let round_int = FloatRoundIntMode::from_modifiers(&inst.modifiers);
            let sat = inst.modifiers.iter().any(|m| m == "sat");
            let satfinite = inst.modifiers.iter().any(|m| m == "satfinite");
            if round_int.is_some() || sat || satfinite {
                return lower_cvt_round_or_sat(inst, pred, round_int, sat, satfinite, ctx, out);
            }
        }
        "not" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "not dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("not missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let mask = if inst_ty == IrType::Pred {
                IrOperand::ImmU64(1)
            } else {
                IrOperand::ImmI64(-1)
            };
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst,
                    ty: inst_ty,
                    lhs: src,
                    rhs: mask,
                },
            });
            return Ok(());
        }
        "cnot" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cnot dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("cnot missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let p_tmp = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Setp {
                    cmp: CmpOp::Eq,
                    dst: p_tmp,
                    ty: inst_ty,
                    lhs: src,
                    rhs: IrOperand::ImmU64(0),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Selp {
                    dst,
                    ty: inst_ty,
                    a: IrOperand::ImmU64(1),
                    b: IrOperand::ImmU64(0),
                    pred: p_tmp,
                },
            });
            return Ok(());
        }
        "lop3" => {
            return lower_lop3(inst, pred, ctx, out);
        }
        "clz" | "popc" | "brev" => {
            return lower_bit_intrinsic(inst, pred, inst_ty, ctx, out);
        }
        "bfind" => {
            return lower_bfind(inst, pred, inst_ty, ctx, out);
        }
        "sad" => {
            return lower_sad(inst, pred, inst_ty, ctx, out);
        }
        "addc" | "subc" | "madc" => {
            return lower_carry_arith(inst, pred, inst_ty, ctx, out);
        }
        "add" | "sub" if inst.modifiers.iter().any(|m| m == "cc") => {
            return lower_carry_arith(inst, pred, inst_ty, ctx, out);
        }
        "mul" if inst.modifiers.iter().any(|m| m == "hi") => {
            return lower_mul_hi(inst, pred, inst_ty, ctx, out);
        }
        "mad"
            if inst
                .modifiers
                .iter()
                .any(|m| m == "hi" || m == "cc") =>
        {
            if inst.modifiers.iter().any(|m| m == "cc") {
                return lower_carry_arith(inst, pred, inst_ty, ctx, out);
            }
            return lower_mad_hi(inst, pred, inst_ty, ctx, out);
        }
        "setp" => {
            return lower_setp_extended(inst, pred, inst_ty, ctx, out);
        }
        "prefetch" | "prefetchu" | "nanosleep" | "trap" | "brkpt" => {
            // Hints / debug traps: safe no-op in lowered IR.
            return Ok(());
        }
        "elect" => {
            return lower_elect_sync(inst, pred, ctx, out);
        }
        _ => {}
    }

    let op = match inst.opcode.as_str() {
        "cvta" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cvta dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U64);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("cvta missing source operand".to_owned())
            })?;
            let is_const_sym = operand_is_const_sym(src_op, ctx.const_offsets);
            let src = lower_op_ctx(src_op, pred, ctx, out, IrType::U64)?;
            let src_is_const_reg = matches!(
                src,
                IrOperand::Reg(sr) if ctx.reg_spaces.get(&sr) == Some(&AddressSpace::Constant)
            );

            if inst.modifiers.iter().any(|m| m == "shared") {
                ctx.reg_spaces.insert(dst, AddressSpace::Shared);
                IrOp::CvtaToShared { dst, src }
            } else if inst.modifiers.iter().any(|m| m == "local") {
                ctx.reg_spaces.insert(dst, AddressSpace::Private);
                IrOp::Mov {
                    dst,
                    ty: IrType::U64,
                    src,
                }
            } else if inst.modifiers.iter().any(|m| m == "const") || is_const_sym || src_is_const_reg
            {
                ctx.reg_spaces.insert(dst, AddressSpace::Constant);
                IrOp::Mov {
                    dst,
                    ty: IrType::U64,
                    src,
                }
            } else {
                ctx.reg_spaces.insert(dst, AddressSpace::Global);
                IrOp::CvtaToGlobal { dst, src }
            }
        }
        "mov" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "mov dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("mov missing source operand".to_owned())
            })?;
            let is_const_sym = operand_is_const_sym(src_op, ctx.const_offsets);
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            if matches!(src, IrOperand::SharedOffset(_)) {
                ctx.reg_spaces.insert(dst, AddressSpace::Shared);
            } else if matches!(src, IrOperand::LocalOffset(_)) {
                ctx.reg_spaces.insert(dst, AddressSpace::Private);
            } else if is_const_sym {
                ctx.reg_spaces.insert(dst, AddressSpace::Constant);
            } else if let IrOperand::Reg(sr) = src {
                if let Some(&sp) = ctx.reg_spaces.get(&sr) {
                    ctx.reg_spaces.insert(dst, sp);
                }
            }
            IrOp::Mov {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "cvt" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cvt dst")?;
            let (dst_ty, src_ty) = infer_cvt_types(&inst.modifiers);
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("cvt missing source operand".to_owned())
            })?;
            let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            }
        }
        "neg" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "neg dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("neg missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            IrOp::Neg {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "abs" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "abs dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("abs missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            IrOp::Abs {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "rcp" | "sqrt" | "rsqrt" | "ex2" | "lg2" | "sin" | "cos" | "tanh" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "unary math dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("unary math missing src".to_owned())
            })?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let op = match inst.opcode.as_str() {
                "rcp" => UnaryMathOp::Rcp,
                "sqrt" => UnaryMathOp::Sqrt,
                "rsqrt" => UnaryMathOp::Rsqrt,
                "ex2" => UnaryMathOp::Ex2,
                "lg2" => UnaryMathOp::Lg2,
                "sin" => UnaryMathOp::Sin,
                "cos" => UnaryMathOp::Cos,
                "tanh" => UnaryMathOp::Tanh,
                _ => unreachable!(),
            };
            IrOp::UnaryMath {
                op,
                dst,
                ty: inst_ty,
                src,
            }
        }
        "add" | "sub" | "mul" | "div" | "rem" | "shl" | "shr" | "and" | "or" | "xor" | "min"
        | "max" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "binop dst")?;
            let is_wide = inst.opcode == "mul" && inst.modifiers.iter().any(|m| m == "wide");
            let dst_ty = if is_wide {
                match inst_ty {
                    IrType::I32 => IrType::I64,
                    _ => IrType::U64,
                }
            } else {
                inst_ty
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);

            let lhs_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError(format!("{} missing lhs", inst.opcode))
            })?;
            let rhs_op = inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError(format!("{} missing rhs", inst.opcode))
            })?;

            let rhs_hint = if matches!(inst.opcode.as_str(), "shl" | "shr") {
                IrType::U32
            } else {
                inst_ty
            };
            let lhs = lower_op_ctx(lhs_op, pred, ctx, out, inst_ty)?;
            let rhs = lower_op_ctx(rhs_op, pred, ctx, out, rhs_hint)?;

            if inst.opcode == "add" || inst.opcode == "sub" {
                if let IrOperand::Reg(lhs_reg) = lhs {
                    if let Some(&sp) = ctx.reg_spaces.get(&lhs_reg) {
                        ctx.reg_spaces.insert(dst, sp);
                    }
                } else if inst.opcode == "add" {
                    if let IrOperand::Reg(rhs_reg) = rhs {
                        if let Some(&sp) = ctx.reg_spaces.get(&rhs_reg) {
                            ctx.reg_spaces.insert(dst, sp);
                        }
                    }
                }
            }

            let op = match inst.opcode.as_str() {
                "add" => BinOp::Add,
                "sub" => BinOp::Sub,
                "mul" if is_wide => BinOp::MulWide,
                "mul" => BinOp::Mul,
                "div" => BinOp::Div,
                "rem" => BinOp::Rem,
                "shl" => BinOp::Shl,
                "shr" => BinOp::Shr,
                "and" => BinOp::And,
                "or" => BinOp::Or,
                "xor" => BinOp::Xor,
                "min" => BinOp::Min,
                "max" => BinOp::Max,
                _ => unreachable!(),
            };

            if inst.opcode == "add"
                && inst_ty == IrType::I32
                && inst.modifiers.iter().any(|m| m == "sat")
            {
                emit_add_sat_s32(dst, lhs, rhs, pred, ctx, out);
                return Ok(());
            }

            let bin_op = IrOp::Bin {
                op,
                dst,
                ty: inst_ty,
                lhs,
                rhs,
            };
            if inst.modifiers.iter().any(|m| m == "sat") && inst_ty == IrType::F32 {
                out.push(IrInst { pred, op: bin_op });
                emit_clamp_f32_unit(dst, pred, out);
                return Ok(());
            }
            bin_op
        }
        "mad" | "fma" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "mad/fma dst")?;
            let is_wide = inst.opcode == "mad" && inst.modifiers.iter().any(|m| m == "wide");
            if is_wide {
                return lower_mad_wide(inst, pred, inst_ty, ctx, out);
            }
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let a_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand a".to_owned())
            })?;
            let b_op = inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand b".to_owned())
            })?;
            let c_op = inst.operands.get(3).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand c".to_owned())
            })?;
            let a = lower_op_ctx(a_op, pred, ctx, out, inst_ty)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, inst_ty)?;
            let c = lower_op_ctx(c_op, pred, ctx, out, inst_ty)?;
            let mad_op = IrOp::Mad {
                dst,
                ty: inst_ty,
                a,
                b,
                c,
            };
            if inst.modifiers.iter().any(|m| m == "sat") && inst_ty == IrType::F32 {
                out.push(IrInst { pred, op: mad_op });
                emit_clamp_f32_unit(dst, pred, out);
                return Ok(());
            }
            mad_op
        }
        "bfe" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "bfe dst")?;
            let signed = inst_ty.is_signed_int_ty();
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("bfe missing src".to_owned()))?;
            let pos_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("bfe missing pos".to_owned()))?;
            let len_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("bfe missing len".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let pos = lower_op_ctx(pos_op, pred, ctx, out, IrType::U32)?;
            let len = lower_op_ctx(len_op, pred, ctx, out, IrType::U32)?;
            IrOp::Bfe {
                dst,
                signed,
                src,
                pos,
                len,
            }
        }
        "bfi" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "bfi dst")?;
            let bfi_ty = if inst_ty.byte_size() == 8 {
                IrType::U64
            } else {
                IrType::U32
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, bfi_ty);
            let ins_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("bfi missing insert".to_owned()))?;
            let base_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("bfi missing base".to_owned()))?;
            let pos_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("bfi missing pos".to_owned()))?;
            let len_op = inst
                .operands
                .get(4)
                .ok_or_else(|| CompileError::LoweringError("bfi missing len".to_owned()))?;
            let insert = lower_op_ctx(ins_op, pred, ctx, out, bfi_ty)?;
            let base = lower_op_ctx(base_op, pred, ctx, out, bfi_ty)?;
            let pos = lower_op_ctx(pos_op, pred, ctx, out, IrType::U32)?;
            let len = lower_op_ctx(len_op, pred, ctx, out, IrType::U32)?;
            IrOp::Bfi {
                dst,
                insert,
                base,
                pos,
                len,
            }
        }
        "prmt" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "prmt dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("prmt missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("prmt missing b".to_owned()))?;
            let sel_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("prmt missing sel".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
            let sel = lower_op_ctx(sel_op, pred, ctx, out, IrType::U32)?;
            IrOp::Prmt { dst, a, b, sel }
        }
        "dp4a" => {
            let mut ptys = Vec::new();
            for m in &inst.modifiers {
                if let Some(pt) = PtxType::from_modifier(m) {
                    ptys.push(pt);
                }
            }
            let a_signed = ptys.first().map(|p| p.is_signed()).unwrap_or(true);
            let b_signed = ptys
                .get(1)
                .copied()
                .or(ptys.first().copied())
                .map(|p| p.is_signed())
                .unwrap_or(true);
            let dst_name = expect_reg_operand(&inst.operands, 0, "dp4a dst")?;
            let dst_ty = if a_signed || b_signed {
                IrType::I32
            } else {
                IrType::U32
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing b".to_owned()))?;
            let c_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing c".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
            let c = lower_op_ctx(c_op, pred, ctx, out, dst_ty)?;
            IrOp::Dp4a {
                dst,
                a_signed,
                b_signed,
                a,
                b,
                c,
            }
        }
        "atom" | "red" => {
            let aop = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "add" | "inc" => Some(AtomicOp::Add),
                    "min" => Some(AtomicOp::Min),
                    "max" => Some(AtomicOp::Max),
                    "and" => Some(AtomicOp::And),
                    "or" => Some(AtomicOp::Or),
                    "xor" => Some(AtomicOp::Xor),
                    "exch" => Some(AtomicOp::Exch),
                    "cas" => Some(AtomicOp::Cas),
                    _ => None,
                })
                .ok_or_else(|| {
                    CompileError::LoweringError(format!(
                        "unsupported atomic op modifiers: {:?}",
                        inst.modifiers
                    ))
                })?;

            let (dst, mem_idx) = match inst.operands.first() {
                Some(PtxOperand::Mem { .. }) => (None, 0usize),
                Some(PtxOperand::Ident(s)) if s == "_" => (None, 1usize),
                Some(PtxOperand::Reg(d)) if d == "_" => (None, 1usize),
                Some(PtxOperand::Reg(d)) => {
                    (Some(resolve_reg(ctx.reg_map, ctx.reg_types, d, inst_ty)), 1usize)
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "atom/red missing target or address".to_owned(),
                    ))
                }
            };
            let (base_name, offset) = expect_mem_operand(&inst.operands, mem_idx, "atom mem")?;
            let explicit_space = space_from_modifiers(&inst.modifiers);
            let (base, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.local_offsets,
            )?;
            let space = explicit_space.unwrap_or(inferred_space);

            let (val_op, cmp_op) = if aop == AtomicOp::Cas {
                let cmp_raw = inst.operands.get(mem_idx + 1).ok_or_else(|| {
                    CompileError::LoweringError("atom.cas missing cmp".to_owned())
                })?;
                let val_raw = inst.operands.get(mem_idx + 2).ok_or_else(|| {
                    CompileError::LoweringError("atom.cas missing new value".to_owned())
                })?;
                (
                    lower_op_ctx(val_raw, pred, ctx, out, inst_ty)?,
                    Some(lower_op_ctx(cmp_raw, pred, ctx, out, inst_ty)?),
                )
            } else {
                let val_raw = inst.operands.get(mem_idx + 1).ok_or_else(|| {
                    CompileError::LoweringError("atom/red missing value operand".to_owned())
                })?;
                (lower_op_ctx(val_raw, pred, ctx, out, inst_ty)?, None)
            };

            IrOp::Atomic {
                op: aop,
                dst,
                ty: inst_ty,
                space,
                base,
                offset,
                val: val_op,
                cmp: cmp_op,
            }
        }
        "selp" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "selp dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("selp missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("selp missing b".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, inst_ty)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, inst_ty)?;
            let pred_reg = match inst.operands.get(3) {
                Some(PtxOperand::Reg(name)) => {
                    resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred)
                }
                Some(PtxOperand::NegatedReg(name)) => {
                    let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
                    let inv_p = alloc_anon_reg(ctx, IrType::Pred);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Xor,
                            dst: inv_p,
                            ty: IrType::Pred,
                            lhs: IrOperand::Reg(base_p),
                            rhs: IrOperand::ImmU64(1),
                        },
                    });
                    inv_p
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "expected register operand for selp predicate".to_owned(),
                    ))
                }
            };
            IrOp::Selp {
                dst,
                ty: inst_ty,
                a,
                b,
                pred: pred_reg,
            }
        }
        "bra" => {
            let target = match inst.operands.first() {
                Some(PtxOperand::Ident(lbl)) => lbl.clone(),
                _ => {
                    return Err(CompileError::LoweringError(
                        "bra expects a label identifier".to_owned(),
                    ))
                }
            };
            IrOp::Branch(target)
        }
        "bar" | "barrier" => IrOp::Barrier,
        "membar" | "fence" => IrOp::MemBar,
        "shfl" => {
            let mode = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "down" => Some(ShuffleMode::Down),
                    "up" => Some(ShuffleMode::Up),
                    "bfly" => Some(ShuffleMode::Bfly),
                    "idx" => Some(ShuffleMode::Idx),
                    _ => None,
                })
                .unwrap_or(ShuffleMode::Down);

            let (dst_name, opt_pred_dst) = match inst.operands.first() {
                Some(PtxOperand::Reg(r)) => (r.as_str(), None),
                Some(PtxOperand::Tuple(items)) => match items.as_slice() {
                    [PtxOperand::Reg(r), PtxOperand::Reg(p), ..] if p != "_" => {
                        (r.as_str(), Some(p.as_str()))
                    }
                    [PtxOperand::Reg(r), ..] => (r.as_str(), None),
                    _ => {
                        return Err(CompileError::LoweringError(
                            "shfl destination tuple missing register".to_owned(),
                        ))
                    }
                },
                _ => {
                    return Err(CompileError::LoweringError(
                        "shfl missing destination register".to_owned(),
                    ))
                }
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("shfl missing src".to_owned()))?;
            let delta_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("shfl missing delta".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let lane_delta = lower_op_ctx(delta_op, pred, ctx, out, IrType::U32)?;
            let width = match inst.operands.get(3) {
                Some(PtxOperand::ImmInt(c)) => {
                    let cu = *c as u32;
                    let seg_mask = (cu >> 8) & 0x1F;
                    if seg_mask == 0 && mode != ShuffleMode::Up {
                        let clamp_w = (cu & 0x1F) + 1;
                        if clamp_w.is_power_of_two() && clamp_w <= 32 {
                            clamp_w
                        } else {
                            32
                        }
                    } else {
                        let seg_w = 32u32.saturating_sub(seg_mask);
                        if seg_w.is_power_of_two() && seg_w > 0 && seg_w <= 32 {
                            seg_w
                        } else {
                            32
                        }
                    }
                }
                _ => 32,
            };
            if let Some(pname) = opt_pred_dst {
                let p_dst = resolve_reg(ctx.reg_map, ctx.reg_types, pname, IrType::Pred);
                let c_op = match inst.operands.get(3) {
                    Some(op3) => lower_op_ctx(op3, pred, ctx, out, IrType::U32)?,
                    None => IrOperand::ImmU64(0x1f),
                };
                let lane32 = alloc_anon_reg(ctx, IrType::U32);
                let fval = alloc_anon_reg(ctx, IrType::U32);
                let seg_shift = alloc_anon_reg(ctx, IrType::U32);
                let segmask = alloc_anon_reg(ctx, IrType::U32);
                let not_segmask = alloc_anon_reg(ctx, IrType::U32);
                let min_lane = alloc_anon_reg(ctx, IrType::U32);
                let fval_masked = alloc_anon_reg(ctx, IrType::U32);
                let max_lane = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: lane32,
                        ty: IrType::U32,
                        lhs: IrOperand::Special(SpecialReg::LaneId),
                        rhs: IrOperand::ImmU64(31),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: fval,
                        ty: IrType::U32,
                        lhs: c_op.clone(),
                        rhs: IrOperand::ImmU64(31),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: seg_shift,
                        ty: IrType::U32,
                        lhs: c_op,
                        rhs: IrOperand::ImmU64(8),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: segmask,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(seg_shift),
                        rhs: IrOperand::ImmU64(31),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Xor,
                        dst: not_segmask,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(segmask),
                        rhs: IrOperand::ImmU64(31),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: min_lane,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(lane32),
                        rhs: IrOperand::Reg(segmask),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: fval_masked,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(fval),
                        rhs: IrOperand::Reg(not_segmask),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: max_lane,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(min_lane),
                        rhs: IrOperand::Reg(fval_masked),
                    },
                });
                match mode {
                    ShuffleMode::Up => {
                        let src_lane = alloc_anon_reg(ctx, IrType::I32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Sub,
                                dst: src_lane,
                                ty: IrType::I32,
                                lhs: IrOperand::Reg(lane32),
                                rhs: lane_delta.clone(),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Setp {
                                dst: p_dst,
                                cmp: CmpOp::Ge,
                                ty: IrType::I32,
                                lhs: IrOperand::Reg(src_lane),
                                rhs: IrOperand::Reg(max_lane),
                            },
                        });
                    }
                    ShuffleMode::Down => {
                        let src_lane = alloc_anon_reg(ctx, IrType::U32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Add,
                                dst: src_lane,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(lane32),
                                rhs: lane_delta.clone(),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Setp {
                                dst: p_dst,
                                cmp: CmpOp::Le,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(src_lane),
                                rhs: IrOperand::Reg(max_lane),
                            },
                        });
                    }
                    ShuffleMode::Bfly => {
                        let src_lane = alloc_anon_reg(ctx, IrType::U32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Xor,
                                dst: src_lane,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(lane32),
                                rhs: lane_delta.clone(),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Setp {
                                dst: p_dst,
                                cmp: CmpOp::Le,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(src_lane),
                                rhs: IrOperand::Reg(max_lane),
                            },
                        });
                    }
                    ShuffleMode::Idx => {
                        let src_lane = alloc_anon_reg(ctx, IrType::U32);
                        let b_masked = alloc_anon_reg(ctx, IrType::U32);
                        let off_seg = alloc_anon_reg(ctx, IrType::U32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::And,
                                dst: b_masked,
                                ty: IrType::U32,
                                lhs: lane_delta.clone(),
                                rhs: IrOperand::ImmU64(31),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::And,
                                dst: off_seg,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(b_masked),
                                rhs: IrOperand::Reg(not_segmask),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Or,
                                dst: src_lane,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(min_lane),
                                rhs: IrOperand::Reg(off_seg),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Setp {
                                dst: p_dst,
                                cmp: CmpOp::Le,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(src_lane),
                                rhs: IrOperand::Reg(max_lane),
                            },
                        });
                    }
                }
            }
            IrOp::WarpShuffle {
                dst,
                mode,
                src,
                lane_delta,
                width,
            }
        }
        "vote" => {
            let mode = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "ballot" => Some(VoteMode::Ballot),
                    "any" => Some(VoteMode::Any),
                    "all" => Some(VoteMode::All),
                    _ => None,
                })
                .unwrap_or(VoteMode::Any);
            let dst_ty = if mode == VoteMode::Ballot {
                IrType::U32
            } else {
                IrType::Pred
            };
            let dst_name = expect_reg_operand(&inst.operands, 0, "vote dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
            let (pred_reg, negated) = match inst.operands.get(1) {
                Some(PtxOperand::Reg(r)) => (
                    resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::Pred),
                    false,
                ),
                Some(PtxOperand::NegatedReg(r)) => (
                    resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::Pred),
                    true,
                ),
                Some(PtxOperand::ImmInt(v)) => {
                    let tmp = alloc_anon_reg(ctx, IrType::Pred);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: tmp,
                            ty: IrType::Pred,
                            src: IrOperand::ImmU64(u64::from(*v != 0)),
                        },
                    });
                    (tmp, false)
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "vote missing predicate operand".to_owned(),
                    ))
                }
            };
            IrOp::WarpVote {
                mode,
                dst,
                pred: pred_reg,
                negated,
            }
        }
        "mma" => {
            let shape = crate::ptx::legalize_sm80::classify_hw_mma_sync(inst).ok_or_else(|| {
                CompileError::LoweringError(format!(
                    "unsupported mma instruction reaching IR lowering: {}",
                    inst.modifiers.join(".")
                ))
            })?;
            let kind = match shape {
                HwMmaSyncShape::F32F16M16N8K16 => MmaSyncKind::F32F16M16N8K16,
                HwMmaSyncShape::F32Bf16M16N8K16 => MmaSyncKind::F32Bf16M16N8K16,
                HwMmaSyncShape::S32S8M16N8K32 => MmaSyncKind::S32S8M16N8K32,
            };
            let acc_ty = if kind == MmaSyncKind::S32S8M16N8K32 {
                IrType::I32
            } else {
                IrType::F32
            };
            fn resolve_mma_tuple<const N: usize>(
                ctx: &mut LowerCtx<'_>,
                op: Option<&PtxOperand>,
                ty: IrType,
                what: &str,
            ) -> Result<[u32; N], CompileError> {
                let Some(PtxOperand::Tuple(v)) = op else {
                    return Err(CompileError::LoweringError(format!(
                        "mma.sync missing {what} tuple"
                    )));
                };
                if v.len() != N {
                    return Err(CompileError::LoweringError(format!(
                        "mma.sync {what} expected {N} regs, got {}",
                        v.len()
                    )));
                }
                let mut out = [0u32; N];
                for (i, elem) in v.iter().enumerate() {
                    let PtxOperand::Reg(name) = elem else {
                        return Err(CompileError::LoweringError(format!(
                            "mma.sync {what} requires registers"
                        )));
                    };
                    out[i] = resolve_reg(ctx.reg_map, ctx.reg_types, name, ty);
                }
                Ok(out)
            }
            let dsts = resolve_mma_tuple::<4>(ctx, inst.operands.first(), acc_ty, "d")?;
            let a = resolve_mma_tuple::<4>(ctx, inst.operands.get(1), IrType::U32, "a")?;
            let b = resolve_mma_tuple::<2>(ctx, inst.operands.get(2), IrType::U32, "b")?;
            let c = resolve_mma_tuple::<4>(ctx, inst.operands.get(3), acc_ty, "c")?;
            IrOp::MmaSync { kind, dsts, a, b, c }
        }
        "ret" | "exit" => {
            if let Some(lbl) = callee_ret_label {
                IrOp::Branch(lbl.to_owned())
            } else {
                IrOp::Return
            }
        }
        other => {
            return Err(CompileError::LoweringError(format!(
                "unsupported PTX instruction '{other}'"
            )))
        }
    };

    out.push(IrInst { pred, op });
    Ok(())
}

fn extract_reg_list<'a>(
    op: &'a PtxOperand,
    expected: usize,
    ctx_msg: &str,
) -> Result<Vec<&'a str>, CompileError> {
    match op {
        PtxOperand::Tuple(items) if items.len() >= expected => {
            let mut names = Vec::with_capacity(expected);
            for item in items.iter().take(expected) {
                match item {
                    PtxOperand::Reg(r) => names.push(r.as_str()),
                    _ => {
                        return Err(CompileError::LoweringError(format!(
                            "expected register in {ctx_msg}"
                        )))
                    }
                }
            }
            Ok(names)
        }
        _ => Err(CompileError::LoweringError(format!(
            "expected {expected}-element register tuple for {ctx_msg}"
        ))),
    }
}

fn inline_ptx_call(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
    inline_depth: usize,
) -> Result<(), CompileError> {
    if inline_depth >= 8 {
        return Err(CompileError::LoweringError(
            "max PTX .func inline depth exceeded (recursion not supported)".to_owned(),
        ));
    }

    let (ret_ops, func_name, arg_ops): (Vec<&PtxOperand>, &str, Vec<&PtxOperand>) =
        match inst.operands.as_slice() {
            [PtxOperand::Tuple(rets), PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => (
                rets.iter().collect(),
                fname.as_str(),
                args.iter().collect(),
            ),
            [PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => {
                (Vec::new(), fname.as_str(), args.iter().collect())
            }
            [PtxOperand::Ident(fname)] => (Vec::new(), fname.as_str(), Vec::new()),
            [PtxOperand::Reg(ret_r), PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => {
                let _ = ret_r;
                (
                    vec![&inst.operands[0]],
                    fname.as_str(),
                    args.iter().collect(),
                )
            }
            _ => {
                return Err(CompileError::LoweringError(
                    "malformed PTX call instruction operands".to_owned(),
                ))
            }
        };

    let Some(&func) = ctx.func_map.get(func_name) else {
        if matches!(
            func_name,
            "vprintf" | "__assertfail" | "malloc" | "free" | "__cuda_syscall"
        ) {
            for caller_ret in &ret_ops {
                if let PtxOperand::Reg(cname) = caller_ret {
                    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, cname, IrType::U32);
                    let rty = ctx.reg_types[dst as usize];
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst,
                            ty: rty,
                            src: IrOperand::ImmU64(0),
                        },
                    });
                }
            }
            return Ok(());
        }
        return Err(CompileError::LoweringError(format!(
            "unknown PTX .func '{func_name}' in call"
        )));
    };

    ctx.inline_counter += 1;
    let id = ctx.inline_counter;
    let prefix = format!("__inline_{id}_{}_", sanitize_llvm_ident(func_name));
    let ret_label = format!("{prefix}ret");
    let skip_label = format!("{prefix}skip");

    // Predicated call guard
    if let Some(pg) = pred {
        out.push(IrInst {
            pred: Some(IrPredGuard {
                reg: pg.reg,
                negated: !pg.negated,
            }),
            op: IrOp::Branch(skip_label.clone()),
        });
    }

    let mut callee_reg_map: HashMap<String, u32> = HashMap::new();
    let mut local_in_params: HashMap<String, u32> = HashMap::new();
    let mut local_ret_params: HashMap<String, u32> = HashMap::new();

    for decl in &func.regs {
        let ir_ty = IrType::from_ptx(decl.ty);
        match decl.count {
            Some(n) => {
                for ridx in 0..n {
                    let cname = format!("{}{ridx}", decl.prefix);
                    let vreg = ctx.reg_types.len() as u32;
                    ctx.reg_types.push(ir_ty);
                    callee_reg_map.insert(cname, vreg);
                }
            }
            None => {
                let vreg = ctx.reg_types.len() as u32;
                ctx.reg_types.push(ir_ty);
                callee_reg_map.insert(decl.prefix.clone(), vreg);
            }
        }
    }

    // Bind input parameters into callee virtual registers
    for (p, caller_arg) in func.in_params.iter().zip(arg_ops.iter()) {
        let pty = IrType::from_ptx(p.ty);
        let arg_val = lower_op_ctx(caller_arg, None, ctx, out, pty)?;
        let pvreg = ctx.reg_types.len() as u32;
        ctx.reg_types.push(pty);
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: pvreg,
                ty: pty,
                src: arg_val,
            },
        });
        local_in_params.insert(p.name.clone(), pvreg);
        if p.name.starts_with('%') {
            callee_reg_map.insert(p.name.clone(), pvreg);
        }
    }

    // Allocate callee return parameter registers
    let mut ret_vregs = Vec::new();
    for p in &func.ret_params {
        let pty = IrType::from_ptx(p.ty);
        let rvreg = ctx.reg_types.len() as u32;
        ctx.reg_types.push(pty);
        local_ret_params.insert(p.name.clone(), rvreg);
        if p.name.starts_with('%') {
            callee_reg_map.insert(p.name.clone(), rvreg);
        }
        ret_vregs.push((rvreg, pty));
    }

    // Allocate callee `.local` scratch if present
    let mut callee_locals = ctx.local_offsets.clone();
    for l in &func.local_decls {
        let align = l.align.max(l.ty.byte_size()).max(1);
        *ctx.private_bytes = align_up_u32(*ctx.private_bytes, align);
        callee_locals.insert(l.name.clone(), *ctx.private_bytes);
        *ctx.private_bytes += l.ty.byte_size() * l.count.max(1);
    }
    *ctx.private_bytes = align_up_u32(*ctx.private_bytes, 16);

    let mut callee_spaces: HashMap<u32, AddressSpace> = HashMap::new();
    let empty_pmap: HashMap<String, u32> = HashMap::new();
    let mut callee_carry: Option<u32> = None;
    let mut sub_ctx = LowerCtx {
        func_map: ctx.func_map,
        reg_map: &mut callee_reg_map,
        reg_types: ctx.reg_types,
        reg_spaces: &mut callee_spaces,
        param_map: &empty_pmap,
        shared_offsets: ctx.shared_offsets,
        const_offsets: ctx.const_offsets,
        local_offsets: &mut callee_locals,
        private_bytes: ctx.private_bytes,
        carry_reg: &mut callee_carry,
        llvm_spans: ctx.llvm_spans,
        inline_counter: ctx.inline_counter,
    };

    for stmt in &func.statements {
        match stmt {
            PtxStatement::Label(lbl) => out.push(IrInst {
                pred: None,
                op: IrOp::Label(format!("{prefix}{lbl}")),
            }),
            PtxStatement::Instruction(cinst) => {
                // Rewrite internal branch targets cleanly with inline prefix
                let mut cloned = cinst.clone();
                if cloned.opcode == "bra" {
                    if let Some(PtxOperand::Ident(lbl)) = cloned.operands.first_mut() {
                        *lbl = format!("{prefix}{lbl}");
                    }
                }
                lower_instruction(
                    &cloned,
                    &mut sub_ctx,
                    &local_in_params,
                    &local_ret_params,
                    Some(&ret_label),
                    out,
                    inline_depth + 1,
                )?;
            }
        }
    }
    ctx.inline_counter = sub_ctx.inline_counter;

    out.push(IrInst {
        pred: None,
        op: IrOp::Label(ret_label),
    });

    // Copy return registers back into caller destinations
    for (caller_ret, (rvreg, rty)) in ret_ops.iter().zip(ret_vregs.iter()) {
        if let PtxOperand::Reg(cname) = caller_ret {
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, cname, *rty);
            out.push(IrInst {
                pred: None,
                op: IrOp::Mov {
                    dst,
                    ty: *rty,
                    src: IrOperand::Reg(*rvreg),
                },
            });
        }
    }

    if pred.is_some() {
        out.push(IrInst {
            pred: None,
            op: IrOp::Label(skip_label),
        });
    }

    Ok(())
}

fn resolve_reg(
    reg_map: &mut HashMap<String, u32>,
    reg_types: &mut Vec<IrType>,
    name: &str,
    default_ty: IrType,
) -> u32 {
    if let Some(&id) = reg_map.get(name) {
        return id;
    }
    let id = reg_types.len() as u32;
    reg_map.insert(name.to_owned(), id);
    reg_types.push(default_ty);
    id
}

fn alloc_anon_reg(ctx: &mut LowerCtx<'_>, ty: IrType) -> u32 {
    let id = ctx.reg_types.len() as u32;
    ctx.reg_types.push(ty);
    id
}

fn collect_addr_taken_params(
    op: &PtxOperand,
    param_map: &HashMap<String, u32>,
    out: &mut HashSet<u32>,
) {
    match op {
        PtxOperand::Ident(sym) | PtxOperand::SymbolOffset { sym, .. } => {
            if let Some(&pidx) = param_map.get(sym) {
                out.insert(pidx);
            }
        }
        PtxOperand::Tuple(items) => {
            for item in items {
                collect_addr_taken_params(item, param_map, out);
            }
        }
        _ => {}
    }
}

fn widened_int_target(src_ty: IrType, dst_reg_ty: IrType) -> Option<IrType> {
    let is_flt = |t: IrType| matches!(t, IrType::F16 | IrType::Bf16 | IrType::F32 | IrType::F64);
    if dst_reg_ty.byte_size() <= src_ty.byte_size() || is_flt(src_ty) || is_flt(dst_reg_ty) {
        return None;
    }
    let signed = matches!(src_ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
    Some(match (dst_reg_ty.byte_size(), signed) {
        (2, true) => IrType::I16,
        (2, false) => IrType::U16,
        (4, true) => IrType::I32,
        (4, false) => IrType::U32,
        (8, true) => IrType::I64,
        (8, false) => IrType::U64,
        _ => return None,
    })
}

fn emit_reg_copy_or_widen(
    dst: u32,
    src_vreg: u32,
    inst_ty: IrType,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(src_vreg),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst,
                ty: inst_ty,
                src: IrOperand::Reg(src_vreg),
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_load_param_maybe_widen(
    dst: u32,
    inst_ty: IrType,
    param_idx: u32,
    offset: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        let tmp = alloc_anon_reg(ctx, inst_ty);
        out.push(IrInst {
            pred,
            op: IrOp::LoadParam {
                dst: tmp,
                ty: inst_ty,
                param_idx,
                offset,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(tmp),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::LoadParam {
                dst,
                ty: inst_ty,
                param_idx,
                offset,
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_load_maybe_widen(
    dst: u32,
    inst_ty: IrType,
    space: AddressSpace,
    base_op: IrOperand,
    offset: i64,
    is_volatile: bool,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        let tmp = alloc_anon_reg(ctx, inst_ty);
        let pc = out.len() as u32;
        out.push(IrInst {
            pred,
            op: IrOp::Load {
                dst: tmp,
                ty: inst_ty,
                space,
                base: base_op.clone(),
                offset,
            },
        });
        if is_volatile && pred.is_none() {
            ctx.llvm_spans.push(LlvmSpan {
                start_pc: pc,
                end_pc: pc,
                op: LlvmCustomOp::VolatileLoad {
                    dst: tmp,
                    ty: inst_ty,
                    space,
                    base: base_op,
                    offset,
                },
            });
        }
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(tmp),
            },
        });
    } else {
        let pc = out.len() as u32;
        out.push(IrInst {
            pred,
            op: IrOp::Load {
                dst,
                ty: inst_ty,
                space,
                base: base_op.clone(),
                offset,
            },
        });
        if is_volatile && pred.is_none() {
            ctx.llvm_spans.push(LlvmSpan {
                start_pc: pc,
                end_pc: pc,
                op: LlvmCustomOp::VolatileLoad {
                    dst,
                    ty: inst_ty,
                    space,
                    base: base_op,
                    offset,
                },
            });
        }
    }
}

fn operand_is_const_sym(op: &PtxOperand, const_offsets: &HashMap<String, u32>) -> bool {
    match op {
        PtxOperand::Ident(sym) | PtxOperand::SymbolOffset { sym, .. } => {
            const_offsets.contains_key(sym)
        }
        _ => false,
    }
}

fn resolve_addr_base(
    base_name: &str,
    reg_map: &mut HashMap<String, u32>,
    reg_types: &mut Vec<IrType>,
    reg_spaces: &HashMap<u32, AddressSpace>,
    shared_offsets: &HashMap<String, u32>,
    const_offsets: &HashMap<String, u32>,
    local_offsets: &HashMap<String, u32>,
) -> Result<(IrOperand, AddressSpace), CompileError> {
    if let Some(&off) = shared_offsets.get(base_name) {
        return Ok((IrOperand::SharedOffset(off), AddressSpace::Shared));
    }
    if let Some(&off) = const_offsets.get(base_name) {
        return Ok((IrOperand::ImmU64(u64::from(off)), AddressSpace::Constant));
    }
    if let Some(&off) = local_offsets.get(base_name) {
        return Ok((IrOperand::LocalOffset(off), AddressSpace::Private));
    }
    if base_name.starts_with('%') {
        let reg_id = resolve_reg(reg_map, reg_types, base_name, IrType::U64);
        let space = reg_spaces
            .get(&reg_id)
            .copied()
            .unwrap_or(AddressSpace::Generic);
        return Ok((IrOperand::Reg(reg_id), space));
    }
    Err(CompileError::LoweringError(format!(
        "unknown memory base '{base_name}'"
    )))
}

fn lower_op_ctx(
    op: &PtxOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
    hint_ty: IrType,
) -> Result<IrOperand, CompileError> {
    match op {
        PtxOperand::Reg(name) => {
            if let Some(sp) = SpecialReg::from_name(name) {
                return Ok(IrOperand::Special(sp));
            }
            match name.as_str() {
                "%warpid" => {
                    let y_mul = alloc_anon_reg(ctx, IrType::U32);
                    let xy = alloc_anon_reg(ctx, IrType::U32);
                    let z_xy = alloc_anon_reg(ctx, IrType::U32);
                    let z_mul = alloc_anon_reg(ctx, IrType::U32);
                    let flat = alloc_anon_reg(ctx, IrType::U32);
                    let warp = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: y_mul,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidY),
                            rhs: IrOperand::Special(SpecialReg::NtidX),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst: xy,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidX),
                            rhs: IrOperand::Reg(y_mul),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: z_xy,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::NtidX),
                            rhs: IrOperand::Special(SpecialReg::NtidY),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: z_mul,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidZ),
                            rhs: IrOperand::Reg(z_xy),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst: flat,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(xy),
                            rhs: IrOperand::Reg(z_mul),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shr,
                            dst: warp,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(flat),
                            rhs: IrOperand::ImmU64(5),
                        },
                    });
                    Ok(IrOperand::Reg(warp))
                }
                "%lanemask_eq" | "%lanemask_lt" | "%lanemask_le" | "%lanemask_gt"
                | "%lanemask_ge" => {
                    let eq = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shl,
                            dst: eq,
                            ty: IrType::U32,
                            lhs: IrOperand::ImmU64(1),
                            rhs: IrOperand::Special(SpecialReg::LaneId),
                        },
                    });
                    if name == "%lanemask_eq" {
                        return Ok(IrOperand::Reg(eq));
                    }
                    let lt = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Sub,
                            dst: lt,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(eq),
                            rhs: IrOperand::ImmU64(1),
                        },
                    });
                    if name == "%lanemask_lt" {
                        return Ok(IrOperand::Reg(lt));
                    }
                    if name == "%lanemask_ge" {
                        let ge = alloc_anon_reg(ctx, IrType::U32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Xor,
                                dst: ge,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(lt),
                                rhs: IrOperand::ImmI64(-1),
                            },
                        });
                        return Ok(IrOperand::Reg(ge));
                    }
                    let le = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Or,
                            dst: le,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(lt),
                            rhs: IrOperand::Reg(eq),
                        },
                    });
                    if name == "%lanemask_le" {
                        return Ok(IrOperand::Reg(le));
                    }
                    let gt = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Xor,
                            dst: gt,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(le),
                            rhs: IrOperand::ImmI64(-1),
                        },
                    });
                    Ok(IrOperand::Reg(gt))
                }
                "%clock" | "%clock64" | "%globaltimer" | "%globaltimer_lo" | "%globaltimer_hi" => {
                    let is_64 = matches!(name.as_str(), "%clock64" | "%globaltimer");
                    let ty = if is_64 { IrType::U64 } else { IrType::U32 };
                    let dst = alloc_anon_reg(ctx, ty);
                    let pc = out.len() as u32;
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst,
                            ty,
                            src: IrOperand::ImmU64(0),
                        },
                    });
                    if pred.is_none() {
                        ctx.llvm_spans.push(LlvmSpan {
                            start_pc: pc,
                            end_pc: pc,
                            op: LlvmCustomOp::ReadCycleCounter { dst, is_64 },
                        });
                    }
                    Ok(IrOperand::Reg(dst))
                }
                "%nsmid" | "%nwarpid" => Ok(IrOperand::ImmU64(32)),
                "%smid" | "%gridid" => Ok(IrOperand::ImmU64(0)),
                _ => Ok(IrOperand::Reg(resolve_reg(
                    ctx.reg_map,
                    ctx.reg_types,
                    name,
                    hint_ty,
                ))),
            }
        }
        PtxOperand::NegatedReg(name) => {
            let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
            let inv_p = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: inv_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(base_p),
                    rhs: IrOperand::ImmU64(1),
                },
            });
            Ok(IrOperand::Reg(inv_p))
        }
        PtxOperand::ImmInt(v) => {
            if matches!(
                hint_ty,
                IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64
            ) || *v < 0
            {
                Ok(IrOperand::ImmI64(*v as i64))
            } else {
                Ok(IrOperand::ImmU64(*v as u64))
            }
        }
        PtxOperand::ImmFloat(v) => Ok(IrOperand::ImmF64(*v)),
        PtxOperand::Ident(sym) => {
            if let Some(&off) = ctx.shared_offsets.get(sym) {
                Ok(IrOperand::SharedOffset(off))
            } else if let Some(&off) = ctx.const_offsets.get(sym) {
                Ok(IrOperand::ImmU64(u64::from(off)))
            } else if let Some(&off) = ctx.local_offsets.get(sym) {
                Ok(IrOperand::LocalOffset(off))
            } else if let Some(&pidx) = ctx.param_map.get(sym) {
                Ok(IrOperand::Param(pidx))
            } else {
                Err(CompileError::LoweringError(format!(
                    "unresolved symbol operand '{sym}'"
                )))
            }
        }
        PtxOperand::SymbolOffset { sym, offset } => {
            if let Some(&off) = ctx.shared_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u32;
                Ok(IrOperand::SharedOffset(eff))
            } else if let Some(&off) = ctx.const_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u64;
                Ok(IrOperand::ImmU64(eff))
            } else if let Some(&off) = ctx.local_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u32;
                Ok(IrOperand::LocalOffset(eff))
            } else {
                Err(CompileError::LoweringError(format!(
                    "unresolved symbol+offset operand '{sym} + {offset}'"
                )))
            }
        }
        PtxOperand::Mem { .. } | PtxOperand::Tuple(_) => Err(CompileError::LoweringError(
            "unexpected memory/tuple operand".to_owned(),
        )),
    }
}

fn emit_clamp_f32_range(
    dst: u32,
    lo: f64,
    hi: f64,
    pred: Option<IrPredGuard>,
    out: &mut Vec<IrInst>,
) {
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Max,
            dst,
            ty: IrType::F32,
            lhs: IrOperand::Reg(dst),
            rhs: IrOperand::ImmF64(lo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Min,
            dst,
            ty: IrType::F32,
            lhs: IrOperand::Reg(dst),
            rhs: IrOperand::ImmF64(hi),
        },
    });
}

fn emit_clamp_f32_unit(dst: u32, pred: Option<IrPredGuard>, out: &mut Vec<IrInst>) {
    emit_clamp_f32_range(dst, 0.0, 1.0, pred, out);
}

/// Signed overflow occurs when both operands differ in sign from their wrapping sum.
/// Keep the sum in a temporary so the final write can alias either source operand.
fn emit_add_sat_s32(
    dst: u32,
    lhs: IrOperand,
    rhs: IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let sum = alloc_anon_reg(ctx, IrType::I32);
    let lhs_xor = alloc_anon_reg(ctx, IrType::I32);
    let rhs_xor = alloc_anon_reg(ctx, IrType::I32);
    let overflow_bits = alloc_anon_reg(ctx, IrType::I32);
    let overflow = alloc_anon_reg(ctx, IrType::Pred);
    let negative = alloc_anon_reg(ctx, IrType::Pred);
    let cap = alloc_anon_reg(ctx, IrType::I32);

    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: sum,
            ty: IrType::I32,
            lhs: lhs.clone(),
            rhs: rhs.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Xor,
            dst: lhs_xor,
            ty: IrType::I32,
            lhs: lhs.clone(),
            rhs: IrOperand::Reg(sum),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Xor,
            dst: rhs_xor,
            ty: IrType::I32,
            lhs: rhs,
            rhs: IrOperand::Reg(sum),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: overflow_bits,
            ty: IrType::I32,
            lhs: IrOperand::Reg(lhs_xor),
            rhs: IrOperand::Reg(rhs_xor),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Lt,
            dst: overflow,
            ty: IrType::I32,
            lhs: IrOperand::Reg(overflow_bits),
            rhs: IrOperand::ImmI64(0),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Lt,
            dst: negative,
            ty: IrType::I32,
            lhs,
            rhs: IrOperand::ImmI64(0),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: cap,
            ty: IrType::I32,
            a: IrOperand::ImmI64(i64::from(i32::MIN)),
            b: IrOperand::ImmI64(i64::from(i32::MAX)),
            pred: negative,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst,
            ty: IrType::I32,
            a: IrOperand::Reg(cap),
            b: IrOperand::Reg(sum),
            pred: overflow,
        },
    });
}

fn lower_tuple_unpack_mov(
    inst_ty: IrType,
    dsts: &[PtxOperand],
    src_op: &PtxOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (int_ty, half_ty, half_bits) = match inst_ty.byte_size() {
        8 => (IrType::U64, IrType::U32, 32u64),
        4 => (IrType::U32, IrType::U16, 16u64),
        _ => (IrType::U16, IrType::U8, 8u64),
    };
    let src_val = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
    let full_reg = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: full_reg,
            ty: int_ty,
            src: src_val,
        },
    });

    if let Some(PtxOperand::Reg(lo_name)) = dsts.first() {
        if lo_name != "_" {
            let d_lo = resolve_reg(ctx.reg_map, ctx.reg_types, lo_name, half_ty);
            let d_lo_ty = ctx.reg_types[d_lo as usize];
            let lo_bits = alloc_anon_reg(ctx, half_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo_bits,
                    dst_ty: half_ty,
                    src_ty: int_ty,
                    src: IrOperand::Reg(full_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d_lo,
                    ty: d_lo_ty,
                    src: IrOperand::Reg(lo_bits),
                },
            });
        }
    }

    if let Some(PtxOperand::Reg(hi_name)) = dsts.get(1) {
        if hi_name != "_" {
            let d_hi = resolve_reg(ctx.reg_map, ctx.reg_types, hi_name, half_ty);
            let d_hi_ty = ctx.reg_types[d_hi as usize];
            let shifted = alloc_anon_reg(ctx, int_ty);
            let hi_bits = alloc_anon_reg(ctx, half_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: shifted,
                    ty: int_ty,
                    lhs: IrOperand::Reg(full_reg),
                    rhs: IrOperand::ImmU64(half_bits),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi_bits,
                    dst_ty: half_ty,
                    src_ty: int_ty,
                    src: IrOperand::Reg(shifted),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d_hi,
                    ty: d_hi_ty,
                    src: IrOperand::Reg(hi_bits),
                },
            });
        }
    }
    Ok(())
}

fn lower_tuple_pack_mov(
    inst_ty: IrType,
    dst_name: &str,
    srcs: &[PtxOperand],
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (int_ty, half_ty, half_bits) = match inst_ty.byte_size() {
        8 => (IrType::U64, IrType::U32, 32u64),
        4 => (IrType::U32, IrType::U16, 16u64),
        _ => (IrType::U16, IrType::U8, 8u64),
    };
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let dst_ty = ctx.reg_types[dst as usize];

    let s0 = lower_op_ctx(&srcs[0], pred, ctx, out, half_ty)?;
    let s1 = lower_op_ctx(&srcs[1], pred, ctx, out, half_ty)?;
    let r0 = alloc_anon_reg(ctx, half_ty);
    let r1 = alloc_anon_reg(ctx, half_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: r0,
            ty: half_ty,
            src: s0,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: r1,
            ty: half_ty,
            src: s1,
        },
    });
    let lo_w = alloc_anon_reg(ctx, int_ty);
    let hi_w0 = alloc_anon_reg(ctx, int_ty);
    let hi_w = alloc_anon_reg(ctx, int_ty);
    let packed = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_w,
            dst_ty: int_ty,
            src_ty: half_ty,
            src: IrOperand::Reg(r0),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_w0,
            dst_ty: int_ty,
            src_ty: half_ty,
            src: IrOperand::Reg(r1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: hi_w,
            ty: int_ty,
            lhs: IrOperand::Reg(hi_w0),
            rhs: IrOperand::ImmU64(half_bits),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: packed,
            ty: int_ty,
            lhs: IrOperand::Reg(lo_w),
            rhs: IrOperand::Reg(hi_w),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: dst_ty,
            src: IrOperand::Reg(packed),
        },
    });
    Ok(())
}

fn lower_cvt_f16x2_from_f32x2(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    // PTX ISA: `cvt.rn.f16x2.f32 d, a, b` places `a` (`operands[1]`) in `d[31:16]` and `b` (`operands[2]`) in `d[15:0]`.
    let dst_name = expect_reg_operand(&inst.operands, 0, "cvt.f16x2 dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a_f32 = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::F32)?;
    let b_f32 = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::F32)?;
    let sat = inst.modifiers.iter().any(|m| m == "sat" || m == "relu");

    let hi_f = alloc_anon_reg(ctx, IrType::F32);
    let lo_f = alloc_anon_reg(ctx, IrType::F32);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_f,
            ty: IrType::F32,
            src: a_f32,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_f,
            ty: IrType::F32,
            src: b_f32,
        },
    });
    if inst.modifiers.iter().any(|m| m == "sat") {
        emit_clamp_f32_unit(hi_f, pred, out);
        emit_clamp_f32_unit(lo_f, pred, out);
    } else if sat {
        for r in [hi_f, lo_f] {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Max,
                    dst: r,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(r),
                    rhs: IrOperand::ImmF64(0.0),
                },
            });
        }
    }

    let hi_h = alloc_anon_reg(ctx, IrType::F16);
    let lo_h = alloc_anon_reg(ctx, IrType::F16);
    let hi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let lo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let hi_u32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_u32 = alloc_anon_reg(ctx, IrType::U32);
    let hi_sh = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_h,
            dst_ty: IrType::F16,
            src_ty: IrType::F32,
            src: IrOperand::Reg(hi_f),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_h,
            dst_ty: IrType::F16,
            src_ty: IrType::F32,
            src: IrOperand::Reg(lo_f),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(hi_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(lo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(hi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(lo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: hi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(hi_u32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst,
            ty: IrType::U32,
            lhs: IrOperand::Reg(lo_u32),
            rhs: IrOperand::Reg(hi_sh),
        },
    });
    Ok(())
}

fn lower_cvt_round_or_sat(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    round_int: Option<FloatRoundIntMode>,
    sat: bool,
    satfinite: bool,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "cvt dst")?;
    let (dst_ty, src_ty) = infer_cvt_types(&inst.modifiers);
    if sat
        && !dst_ty.is_float_ty()
        && (src_ty.is_float_ty()
            || !matches!(
                dst_ty,
                IrType::I8 | IrType::U8 | IrType::I16 | IrType::U16 | IrType::I32 | IrType::U32
            ))
    {
        return Err(CompileError::LoweringError(format!(
            "unsupported integer .sat conversion 'cvt.{}'",
            inst.modifiers.join(".")
        )));
    }
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
    let src_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("cvt missing source operand".to_owned()))?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;

    let start_pc = out.len() as u32;
    let mut cur_src = src.clone();
    let mut cur_ty = src_ty;

    if (sat || satfinite) && dst_ty.is_float_ty() {
        let f_tmp = alloc_anon_reg(ctx, IrType::F32);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: f_tmp,
                dst_ty: IrType::F32,
                src_ty: cur_ty,
                src: cur_src,
            },
        });
        if satfinite {
            let (lo, hi) = match dst_ty {
                IrType::F16 => (-65504.0, 65504.0),
                IrType::Bf16 => (-3.389_531_3e38, 3.389_531_3e38),
                _ => (-f64::from(f32::MAX), f64::from(f32::MAX)),
            };
            emit_clamp_f32_range(f_tmp, lo, hi, pred, out);
        } else {
            emit_clamp_f32_unit(f_tmp, pred, out);
        }
        cur_src = IrOperand::Reg(f_tmp);
        cur_ty = IrType::F32;
    } else if sat && !dst_ty.is_float_ty() && !cur_ty.is_float_ty() {
        let (lo_lim, hi_lim): (Option<i64>, Option<u64>) = match dst_ty {
            IrType::I8 => (Some(-128), Some(127)),
            IrType::U8 => (Some(0), Some(255)),
            IrType::I16 => (Some(-32768), Some(32767)),
            IrType::U16 => (Some(0), Some(65535)),
            IrType::I32 => (Some(i64::from(i32::MIN)), Some(i32::MAX as u64)),
            IrType::U32 => (Some(0), Some(u64::from(u32::MAX))),
            _ => (None, None),
        };
        if let (Some(lo_v), Some(hi_v)) = (lo_lim, hi_lim) {
            let wide_ty = if cur_ty.is_signed_int_ty() {
                IrType::I64
            } else {
                IrType::U64
            };
            let w_reg = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: w_reg,
                    dst_ty: wide_ty,
                    src_ty: cur_ty,
                    src: cur_src,
                },
            });
            if wide_ty == IrType::I64 {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Max,
                        dst: w_reg,
                        ty: IrType::I64,
                        lhs: IrOperand::Reg(w_reg),
                        rhs: IrOperand::ImmI64(lo_v),
                    },
                });
                if hi_v <= i64::MAX as u64 {
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Min,
                            dst: w_reg,
                            ty: IrType::I64,
                            lhs: IrOperand::Reg(w_reg),
                            rhs: IrOperand::ImmI64(hi_v as i64),
                        },
                    });
                }
            } else {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Min,
                        dst: w_reg,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(w_reg),
                        rhs: IrOperand::ImmU64(hi_v),
                    },
                });
            }
            cur_src = IrOperand::Reg(w_reg);
            cur_ty = wide_ty;
        }
    }

    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst,
            dst_ty,
            src_ty: cur_ty,
            src: cur_src,
        },
    });
    let end_pc = (out.len() - 1) as u32;

    if pred.is_none() {
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: LlvmCustomOp::CvtRound {
                dst,
                dst_ty,
                src_ty,
                src,
                round_int,
                sat,
            },
        });
    }
    Ok(())
}

fn unpack_f16x2_lanes_f32(
    src: &IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> (u32, u32) {
    let raw32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let hi_sh = alloc_anon_reg(ctx, IrType::U32);
    let hi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let lo_h = alloc_anon_reg(ctx, IrType::F16);
    let hi_h = alloc_anon_reg(ctx, IrType::F16);
    let lo_f = alloc_anon_reg(ctx, IrType::F32);
    let hi_f = alloc_anon_reg(ctx, IrType::F32);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: raw32,
            ty: IrType::U32,
            src: src.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u16,
            dst_ty: IrType::U16,
            src_ty: IrType::U32,
            src: IrOperand::Reg(raw32),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: hi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(raw32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u16,
            dst_ty: IrType::U16,
            src_ty: IrType::U32,
            src: IrOperand::Reg(hi_sh),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_h,
            ty: IrType::F16,
            src: IrOperand::Reg(lo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_h,
            ty: IrType::F16,
            src: IrOperand::Reg(hi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_f,
            dst_ty: IrType::F32,
            src_ty: IrType::F16,
            src: IrOperand::Reg(lo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_f,
            dst_ty: IrType::F32,
            src_ty: IrType::F16,
            src: IrOperand::Reg(hi_h),
        },
    });
    (lo_f, hi_f)
}

fn lower_f16x2_inst(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let fop = match inst.opcode.as_str() {
        "add" => F16x2Op::Add,
        "sub" => F16x2Op::Sub,
        "mul" => F16x2Op::Mul,
        "fma" | "mad" => F16x2Op::Fma,
        "neg" => F16x2Op::Neg,
        "abs" => F16x2Op::Abs,
        "min" => F16x2Op::Min,
        "max" => F16x2Op::Max,
        _ => unreachable!(),
    };
    let sat = inst.modifiers.iter().any(|m| m == "sat");
    let dst_name = expect_reg_operand(&inst.operands, 0, "f16x2 dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;
    let b = match fop {
        F16x2Op::Neg | F16x2Op::Abs => None,
        _ => Some(lower_op_ctx(
            inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError("f16x2 op missing operand b".to_owned())
            })?,
            pred,
            ctx,
            out,
            IrType::U32,
        )?),
    };
    let c = if fop == F16x2Op::Fma {
        Some(lower_op_ctx(
            inst.operands.get(3).ok_or_else(|| {
                CompileError::LoweringError("fma.f16x2 missing operand c".to_owned())
            })?,
            pred,
            ctx,
            out,
            IrType::U32,
        )?)
    } else {
        None
    };

    let start_pc = out.len() as u32;
    let (alo, ahi) = unpack_f16x2_lanes_f32(&a, pred, ctx, out);
    let b_lanes = b
        .as_ref()
        .map(|bv| unpack_f16x2_lanes_f32(bv, pred, ctx, out));
    let c_lanes = c
        .as_ref()
        .map(|cv| unpack_f16x2_lanes_f32(cv, pred, ctx, out));

    let rlo = alloc_anon_reg(ctx, IrType::F32);
    let rhi = alloc_anon_reg(ctx, IrType::F32);
    for (r_lane, a_lane, b_lane, c_lane) in [
        (
            rlo,
            alo,
            b_lanes.map(|p| p.0),
            c_lanes.map(|p| p.0),
        ),
        (
            rhi,
            ahi,
            b_lanes.map(|p| p.1),
            c_lanes.map(|p| p.1),
        ),
    ] {
        let op = match fop {
            F16x2Op::Neg => IrOp::Neg {
                dst: r_lane,
                ty: IrType::F32,
                src: IrOperand::Reg(a_lane),
            },
            F16x2Op::Abs => IrOp::Abs {
                dst: r_lane,
                ty: IrType::F32,
                src: IrOperand::Reg(a_lane),
            },
            F16x2Op::Add | F16x2Op::Sub | F16x2Op::Mul | F16x2Op::Min | F16x2Op::Max => {
                let bop = match fop {
                    F16x2Op::Add => BinOp::Add,
                    F16x2Op::Sub => BinOp::Sub,
                    F16x2Op::Mul => BinOp::Mul,
                    F16x2Op::Min => BinOp::Min,
                    F16x2Op::Max => BinOp::Max,
                    _ => unreachable!(),
                };
                IrOp::Bin {
                    op: bop,
                    dst: r_lane,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(a_lane),
                    rhs: IrOperand::Reg(b_lane.unwrap()),
                }
            }
            F16x2Op::Fma => IrOp::Mad {
                dst: r_lane,
                ty: IrType::F32,
                a: IrOperand::Reg(a_lane),
                b: IrOperand::Reg(b_lane.unwrap()),
                c: IrOperand::Reg(c_lane.unwrap()),
            },
        };
        out.push(IrInst { pred, op });
        if sat {
            emit_clamp_f32_unit(r_lane, pred, out);
        }
    }

    let olo_h = alloc_anon_reg(ctx, IrType::F16);
    let ohi_h = alloc_anon_reg(ctx, IrType::F16);
    let olo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let ohi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let olo_u32 = alloc_anon_reg(ctx, IrType::U32);
    let ohi_u32 = alloc_anon_reg(ctx, IrType::U32);
    let ohi_sh = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: olo_h,
            dst_ty: IrType::F16,
            src_ty: IrType::F32,
            src: IrOperand::Reg(rlo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: ohi_h,
            dst_ty: IrType::F16,
            src_ty: IrType::F32,
            src: IrOperand::Reg(rhi),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: olo_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(olo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: ohi_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(ohi_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: olo_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(olo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: ohi_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(ohi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: ohi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(ohi_u32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst,
            ty: IrType::U32,
            lhs: IrOperand::Reg(olo_u32),
            rhs: IrOperand::Reg(ohi_sh),
        },
    });
    let end_pc = (out.len() - 1) as u32;

    if pred.is_none() {
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: LlvmCustomOp::F16x2 {
                op: fop,
                sat,
                dst,
                a,
                b,
                c,
            },
        });
    }
    Ok(())
}

fn lower_lop3(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = match inst.operands.first() {
        Some(PtxOperand::Reg(r)) => r.as_str(),
        Some(PtxOperand::Tuple(items)) => match items.first() {
            Some(PtxOperand::Reg(r)) => r.as_str(),
            _ => {
                return Err(CompileError::LoweringError(
                    "lop3 tuple dst missing register".to_owned(),
                ))
            }
        },
        _ => {
            return Err(CompileError::LoweringError(
                "lop3 missing dst register".to_owned(),
            ))
        }
    };
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(
        inst.operands
            .get(1)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing a".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let b = lower_op_ctx(
        inst.operands
            .get(2)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing b".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let c = lower_op_ctx(
        inst.operands
            .get(3)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing c".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let imm = match inst.operands.get(4) {
        Some(PtxOperand::ImmInt(v)) => *v as u8,
        _ => {
            return Err(CompileError::LoweringError(
                "lop3 requires immediate 8-bit truth table".to_owned(),
            ))
        }
    };

    match imm {
        0x00 => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::ImmU64(0),
                },
            });
            return Ok(());
        }
        0xFF => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::ImmI64(-1),
                },
            });
            return Ok(());
        }
        0xF0 => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: a,
                },
            });
            return Ok(());
        }
        0xCC => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: b,
                },
            });
            return Ok(());
        }
        0xAA => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: c,
                },
            });
            return Ok(());
        }
        0x80 | 0xFE | 0x96 => {
            let bop = match imm {
                0x80 => BinOp::And,
                0xFE => BinOp::Or,
                _ => BinOp::Xor,
            };
            let t = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: t,
                    ty: IrType::U32,
                    lhs: a,
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(t),
                    rhs: c,
                },
            });
            return Ok(());
        }
        _ => {}
    }

    let ra = alloc_anon_reg(ctx, IrType::U32);
    let rb = alloc_anon_reg(ctx, IrType::U32);
    let rc = alloc_anon_reg(ctx, IrType::U32);
    let na = alloc_anon_reg(ctx, IrType::U32);
    let nb = alloc_anon_reg(ctx, IrType::U32);
    let nc = alloc_anon_reg(ctx, IrType::U32);
    for (r, s) in [(ra, a), (rb, b), (rc, c)] {
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: r,
                ty: IrType::U32,
                src: s,
            },
        });
    }
    for (nr, r) in [(na, ra), (nb, rb), (nc, rc)] {
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: nr,
                ty: IrType::U32,
                lhs: IrOperand::Reg(r),
                rhs: IrOperand::ImmI64(-1),
            },
        });
    }

    let mut acc: Option<u32> = None;
    for k in 0..8u8 {
        if ((imm >> k) & 1) == 0 {
            continue;
        }
        let ka = if (k & 4) != 0 { ra } else { na };
        let kb = if (k & 2) != 0 { rb } else { nb };
        let kc = if (k & 1) != 0 { rc } else { nc };
        let ab = alloc_anon_reg(ctx, IrType::U32);
        let term = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ab,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ka),
                rhs: IrOperand::Reg(kb),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: term,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ab),
                rhs: IrOperand::Reg(kc),
            },
        });
        acc = Some(match acc {
            None => term,
            Some(prev) => {
                let comb = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: comb,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(prev),
                        rhs: IrOperand::Reg(term),
                    },
                });
                comb
            }
        });
    }

    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: IrType::U32,
            src: acc.map_or(IrOperand::ImmU64(0), IrOperand::Reg),
        },
    });
    Ok(())
}

fn emit_swar_popc32(
    src_reg: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> u32 {
    let sh1 = alloc_anon_reg(ctx, IrType::U32);
    let m1 = alloc_anon_reg(ctx, IrType::U32);
    let v1 = alloc_anon_reg(ctx, IrType::U32);
    let a2 = alloc_anon_reg(ctx, IrType::U32);
    let sh2 = alloc_anon_reg(ctx, IrType::U32);
    let b2 = alloc_anon_reg(ctx, IrType::U32);
    let v2 = alloc_anon_reg(ctx, IrType::U32);
    let sh4 = alloc_anon_reg(ctx, IrType::U32);
    let s4 = alloc_anon_reg(ctx, IrType::U32);
    let m4 = alloc_anon_reg(ctx, IrType::U32);
    let prod = alloc_anon_reg(ctx, IrType::U32);
    let cnt = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(src_reg),
            rhs: IrOperand::ImmU64(1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: m1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(sh1),
            rhs: IrOperand::ImmU64(0x5555_5555),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Sub,
            dst: v1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(src_reg),
            rhs: IrOperand::Reg(m1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: a2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v1),
            rhs: IrOperand::ImmU64(0x3333_3333),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v1),
            rhs: IrOperand::ImmU64(2),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: b2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(sh2),
            rhs: IrOperand::ImmU64(0x3333_3333),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: v2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(a2),
            rhs: IrOperand::Reg(b2),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v2),
            rhs: IrOperand::ImmU64(4),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: s4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v2),
            rhs: IrOperand::Reg(sh4),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: m4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(s4),
            rhs: IrOperand::ImmU64(0x0F0F_0F0F),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Mul,
            dst: prod,
            ty: IrType::U32,
            lhs: IrOperand::Reg(m4),
            rhs: IrOperand::ImmU64(0x0101_0101),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: cnt,
            ty: IrType::U32,
            lhs: IrOperand::Reg(prod),
            rhs: IrOperand::ImmU64(24),
        },
    });
    cnt
}

fn emit_swar_brev32(
    src_reg: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> u32 {
    let mut cur = src_reg;
    for (shift, mask) in [
        (1u64, 0x5555_5555u64),
        (2, 0x3333_3333),
        (4, 0x0F0F_0F0F),
        (8, 0x00FF_00FF),
    ] {
        let shr = alloc_anon_reg(ctx, IrType::U32);
        let lo = alloc_anon_reg(ctx, IrType::U32);
        let ml = alloc_anon_reg(ctx, IrType::U32);
        let shl = alloc_anon_reg(ctx, IrType::U32);
        let nxt = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: shr,
                ty: IrType::U32,
                lhs: IrOperand::Reg(cur),
                rhs: IrOperand::ImmU64(shift),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: lo,
                ty: IrType::U32,
                lhs: IrOperand::Reg(shr),
                rhs: IrOperand::ImmU64(mask),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ml,
                ty: IrType::U32,
                lhs: IrOperand::Reg(cur),
                rhs: IrOperand::ImmU64(mask),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shl,
                dst: shl,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ml),
                rhs: IrOperand::ImmU64(shift),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Or,
                dst: nxt,
                ty: IrType::U32,
                lhs: IrOperand::Reg(lo),
                rhs: IrOperand::Reg(shl),
            },
        });
        cur = nxt;
    }
    let shr16 = alloc_anon_reg(ctx, IrType::U32);
    let shl16 = alloc_anon_reg(ctx, IrType::U32);
    let res = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: shr16,
            ty: IrType::U32,
            lhs: IrOperand::Reg(cur),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: shl16,
            ty: IrType::U32,
            lhs: IrOperand::Reg(cur),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: res,
            ty: IrType::U32,
            lhs: IrOperand::Reg(shr16),
            rhs: IrOperand::Reg(shl16),
        },
    });
    res
}

fn lower_elect_sync(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let resolve_opt_dest = |op: Option<&PtxOperand>, ty: IrType, ctx: &mut LowerCtx<'_>| {
        match op {
            Some(PtxOperand::Reg(r)) => Some(resolve_reg(ctx.reg_map, ctx.reg_types, r, ty)),
            Some(PtxOperand::Ident(s)) if s == "_" => None,
            _ => None,
        }
    };
    let (d_reg, p_reg) = match inst.operands.first() {
        Some(PtxOperand::Tuple(v)) if v.len() == 2 => (
            resolve_opt_dest(v.first(), IrType::U32, ctx),
            resolve_opt_dest(v.get(1), IrType::Pred, ctx),
        ),
        Some(op) => (resolve_opt_dest(Some(op), IrType::U32, ctx), None),
        None => {
            return Err(CompileError::LoweringError(
                "elect.sync missing destination operand".to_owned(),
            ))
        }
    };
    let mask_op = match inst.operands.get(1) {
        Some(op) => lower_op_ctx(op, pred, ctx, out, IrType::U32)?,
        None => IrOperand::ImmU64(0xFFFF_FFFF),
    };
    let true_p = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: true_p,
            ty: IrType::Pred,
            src: IrOperand::ImmU64(1),
        },
    });
    let ballot = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::WarpVote {
            mode: VoteMode::Ballot,
            dst: ballot,
            pred: true_p,
            negated: false,
        },
    });
    let masked = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: masked,
            ty: IrType::U32,
            lhs: IrOperand::Reg(ballot),
            rhs: mask_op,
        },
    });
    let rev = alloc_anon_reg(ctx, IrType::U32);
    lower_bit_intrinsic_core("brev", false, rev, IrOperand::Reg(masked), pred, ctx, out);
    let leader = d_reg.unwrap_or_else(|| alloc_anon_reg(ctx, IrType::U32));
    lower_bit_intrinsic_core("clz", false, leader, IrOperand::Reg(rev), pred, ctx, out);
    if let Some(p_dst) = p_reg {
        let ptx_lane = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ptx_lane,
                ty: IrType::U32,
                lhs: IrOperand::Special(SpecialReg::LaneId),
                rhs: IrOperand::ImmU64(31),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: p_dst,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ptx_lane),
                rhs: IrOperand::Reg(leader),
            },
        });
    }
    Ok(())
}

fn lower_bit_intrinsic(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_64 = inst_ty.byte_size() == 8;
    // PTX ISA: `clz.b64` and `popc.b64` write a `.u32` destination, while `brev.b64` writes `.b64`.
    let dst_default_ty = if inst.opcode == "brev" && is_64 {
        IrType::U64
    } else {
        IrType::U32
    };
    let src_ty = if is_64 { IrType::U64 } else { IrType::U32 };
    let dst_name = expect_reg_operand(&inst.operands, 0, "bit intrinsic dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_default_ty);
    let src_op = inst.operands.get(1).ok_or_else(|| {
        CompileError::LoweringError(format!("{} missing src", inst.opcode))
    })?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;
    lower_bit_intrinsic_core(inst.opcode.as_str(), is_64, dst, src, pred, ctx, out);
    Ok(())
}

fn lower_bfind(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_64 = inst_ty.byte_size() == 8;
    let is_signed = matches!(inst_ty, IrType::I32 | IrType::I64);
    let is_shiftamt = inst.modifiers.iter().any(|m| m == "shiftamt");
    let src_ty = if is_signed {
        if is_64 {
            IrType::I64
        } else {
            IrType::I32
        }
    } else if is_64 {
        IrType::U64
    } else {
        IrType::U32
    };
    let u_ty = if is_64 { IrType::U64 } else { IrType::U32 };

    let dst_name = expect_reg_operand(&inst.operands, 0, "bfind dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let src_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("bfind missing src".to_owned()))?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;

    let eff_reg = if is_signed {
        let sign_mask = alloc_anon_reg(ctx, src_ty);
        let eff = alloc_anon_reg(ctx, u_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: sign_mask,
                ty: src_ty,
                lhs: src.clone(),
                rhs: IrOperand::ImmU64(if is_64 { 63 } else { 31 }),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: eff,
                ty: u_ty,
                lhs: src,
                rhs: IrOperand::Reg(sign_mask),
            },
        });
        eff
    } else {
        let eff = alloc_anon_reg(ctx, u_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: eff,
                ty: u_ty,
                src,
            },
        });
        eff
    };

    let clz_reg = alloc_anon_reg(ctx, IrType::U32);
    lower_bit_intrinsic_core(
        "clz",
        is_64,
        clz_reg,
        IrOperand::Reg(eff_reg),
        pred,
        ctx,
        out,
    );

    let is_zero = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Eq,
            dst: is_zero,
            ty: u_ty,
            lhs: IrOperand::Reg(eff_reg),
            rhs: IrOperand::ImmU64(0),
        },
    });

    let val_op = if is_shiftamt {
        IrOperand::Reg(clz_reg)
    } else {
        let pos = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Sub,
                dst: pos,
                ty: IrType::U32,
                lhs: IrOperand::ImmU64(if is_64 { 63 } else { 31 }),
                rhs: IrOperand::Reg(clz_reg),
            },
        });
        IrOperand::Reg(pos)
    };

    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst,
            ty: IrType::U32,
            a: IrOperand::ImmU64(0xFFFF_FFFF),
            b: val_op,
            pred: is_zero,
        },
    });
    Ok(())
}

fn lower_bit_intrinsic_core(
    opcode: &str,
    is_64: bool,
    dst: u32,
    src: IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let src_ty = if is_64 { IrType::U64 } else { IrType::U32 };
    let start_pc = out.len() as u32;
    let in_reg = alloc_anon_reg(ctx, src_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: in_reg,
            ty: src_ty,
            src: src.clone(),
        },
    });

    match (opcode, is_64) {
        ("popc", false) => {
            let cnt = emit_swar_popc32(in_reg, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::Reg(cnt),
                },
            });
        }
        ("popc", true) => {
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(in_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(in_reg),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let c_lo = emit_swar_popc32(lo, pred, ctx, out);
            let c_hi = emit_swar_popc32(hi, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(c_lo),
                    rhs: IrOperand::Reg(c_hi),
                },
            });
        }
        ("clz", false) => {
            let mut smeared = in_reg;
            for sh in [1u64, 2, 4, 8, 16] {
                let s = alloc_anon_reg(ctx, IrType::U32);
                let o = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: s,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::ImmU64(sh),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: o,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::Reg(s),
                    },
                });
                smeared = o;
            }
            let ones = emit_swar_popc32(smeared, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::ImmU64(32),
                    rhs: IrOperand::Reg(ones),
                },
            });
        }
        ("clz", true) => {
            let mut smeared = in_reg;
            for sh in [1u64, 2, 4, 8, 16, 32] {
                let s = alloc_anon_reg(ctx, IrType::U64);
                let o = alloc_anon_reg(ctx, IrType::U64);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: s,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::ImmU64(sh),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: o,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::Reg(s),
                    },
                });
                smeared = o;
            }
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(smeared),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(smeared),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let c_lo = emit_swar_popc32(lo, pred, ctx, out);
            let c_hi = emit_swar_popc32(hi, pred, ctx, out);
            let ones = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: ones,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(c_lo),
                    rhs: IrOperand::Reg(c_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::ImmU64(64),
                    rhs: IrOperand::Reg(ones),
                },
            });
        }
        ("brev", false) => {
            let rev = emit_swar_brev32(in_reg, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::Reg(rev),
                },
            });
        }
        ("brev", true) => {
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(in_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(in_reg),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let r_lo = emit_swar_brev32(lo, pred, ctx, out);
            let r_hi = emit_swar_brev32(hi, pred, ctx, out);
            let r_lo64 = alloc_anon_reg(ctx, IrType::U64);
            let r_hi64 = alloc_anon_reg(ctx, IrType::U64);
            let r_lo_sh = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: r_lo64,
                    dst_ty: IrType::U64,
                    src_ty: IrType::U32,
                    src: IrOperand::Reg(r_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: r_hi64,
                    dst_ty: IrType::U64,
                    src_ty: IrType::U32,
                    src: IrOperand::Reg(r_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shl,
                    dst: r_lo_sh,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(r_lo64),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Or,
                    dst,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(r_hi64),
                    rhs: IrOperand::Reg(r_lo_sh),
                },
            });
        }
        _ => unreachable!(),
    }
    let end_pc = (out.len() - 1) as u32;

    if pred.is_none() {
        let custom = match opcode {
            "clz" => LlvmCustomOp::Clz { dst, src, is_64 },
            "popc" => LlvmCustomOp::Popc { dst, src, is_64 },
            _ => LlvmCustomOp::Brev { dst, src, is_64 },
        };
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: custom,
        });
    }
}

fn lower_sad(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let acc_ty = if inst_ty.byte_size() == 8 {
        IrType::U64
    } else {
        IrType::U32
    };
    let dst_name = expect_reg_operand(&inst.operands, 0, "sad dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, acc_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, acc_ty)?;

    let p_ge = alloc_anon_reg(ctx, IrType::Pred);
    let hi = alloc_anon_reg(ctx, inst_ty);
    let lo = alloc_anon_reg(ctx, inst_ty);
    let hi_u = alloc_anon_reg(ctx, acc_ty);
    let lo_u = alloc_anon_reg(ctx, acc_ty);
    let diff = alloc_anon_reg(ctx, acc_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Ge,
            dst: p_ge,
            ty: inst_ty,
            lhs: a.clone(),
            rhs: b.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: hi,
            ty: inst_ty,
            a: a.clone(),
            b: b.clone(),
            pred: p_ge,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: lo,
            ty: inst_ty,
            a: b,
            b: a,
            pred: p_ge,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u,
            dst_ty: acc_ty,
            src_ty: inst_ty,
            src: IrOperand::Reg(hi),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u,
            dst_ty: acc_ty,
            src_ty: inst_ty,
            src: IrOperand::Reg(lo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Sub,
            dst: diff,
            ty: acc_ty,
            lhs: IrOperand::Reg(hi_u),
            rhs: IrOperand::Reg(lo_u),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: acc_ty,
            lhs: IrOperand::Reg(diff),
            rhs: c,
        },
    });
    Ok(())
}

fn emit_mul_hi_into(
    dst: u32,
    inst_ty: IrType,
    a: IrOperand,
    b: IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    match inst_ty {
        IrType::U16 | IrType::I16 => {
            let wide_ty = if inst_ty == IrType::I16 {
                IrType::I32
            } else {
                IrType::U32
            };
            let aw = alloc_anon_reg(ctx, wide_ty);
            let bw = alloc_anon_reg(ctx, wide_ty);
            let prod = alloc_anon_reg(ctx, wide_ty);
            let sh = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: aw,
                    dst_ty: wide_ty,
                    src_ty: inst_ty,
                    src: a,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: bw,
                    dst_ty: wide_ty,
                    src_ty: inst_ty,
                    src: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: prod,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(aw),
                    rhs: IrOperand::Reg(bw),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: sh,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(prod),
                    rhs: IrOperand::ImmU64(16),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst,
                    dst_ty: inst_ty,
                    src_ty: wide_ty,
                    src: IrOperand::Reg(sh),
                },
            });
        }
        IrType::U32 | IrType::I32 => {
            let wide_ty = if inst_ty == IrType::I32 {
                IrType::I64
            } else {
                IrType::U64
            };
            let prod = alloc_anon_reg(ctx, wide_ty);
            let sh = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::MulWide,
                    dst: prod,
                    ty: inst_ty,
                    lhs: a,
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: sh,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(prod),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst,
                    dst_ty: inst_ty,
                    src_ty: wide_ty,
                    src: IrOperand::Reg(sh),
                },
            });
        }
        _ => {
            // 64x64 -> high 64 schoolbook product (`mulhi_u64`, with signed adjustment when `I64`).
            let signed = inst_ty == IrType::I64;
            let au = alloc_anon_reg(ctx, IrType::U64);
            let bu = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: au,
                    ty: IrType::U64,
                    src: a,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: bu,
                    ty: IrType::U64,
                    src: b,
                },
            });
            let alo = alloc_anon_reg(ctx, IrType::U64);
            let ahi = alloc_anon_reg(ctx, IrType::U64);
            let blo = alloc_anon_reg(ctx, IrType::U64);
            let bhi = alloc_anon_reg(ctx, IrType::U64);
            for (lo_r, hi_r, s_r) in [(alo, ahi, au), (blo, bhi, bu)] {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: lo_r,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s_r),
                        rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: hi_r,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s_r),
                        rhs: IrOperand::ImmU64(32),
                    },
                });
            }
            let p0 = alloc_anon_reg(ctx, IrType::U64);
            let p1 = alloc_anon_reg(ctx, IrType::U64);
            let p2 = alloc_anon_reg(ctx, IrType::U64);
            let p3 = alloc_anon_reg(ctx, IrType::U64);
            for (pr, l, r) in [(p0, alo, blo), (p1, alo, bhi), (p2, ahi, blo), (p3, ahi, bhi)] {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Mul,
                        dst: pr,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(l),
                        rhs: IrOperand::Reg(r),
                    },
                });
            }
            let p0_hi = alloc_anon_reg(ctx, IrType::U64);
            let p1_lo = alloc_anon_reg(ctx, IrType::U64);
            let p2_lo = alloc_anon_reg(ctx, IrType::U64);
            let mid0 = alloc_anon_reg(ctx, IrType::U64);
            let mid = alloc_anon_reg(ctx, IrType::U64);
            let mid_hi = alloc_anon_reg(ctx, IrType::U64);
            let p1_hi = alloc_anon_reg(ctx, IrType::U64);
            let p2_hi = alloc_anon_reg(ctx, IrType::U64);
            let t0 = alloc_anon_reg(ctx, IrType::U64);
            let t1 = alloc_anon_reg(ctx, IrType::U64);
            let mut uhi = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p0_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p0),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::And,
                    dst: p1_lo,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p1),
                    rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::And,
                    dst: p2_lo,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p2),
                    rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: mid0,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p0_hi),
                    rhs: IrOperand::Reg(p1_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: mid,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(mid0),
                    rhs: IrOperand::Reg(p2_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: mid_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(mid),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p1_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p1),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p2_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p2),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: t0,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p3),
                    rhs: IrOperand::Reg(p1_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: t1,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(t0),
                    rhs: IrOperand::Reg(p2_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: uhi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(t1),
                    rhs: IrOperand::Reg(mid_hi),
                },
            });

            if signed {
                for (chk, sub_val) in [(au, bu), (bu, au)] {
                    let s_chk = alloc_anon_reg(ctx, IrType::I64);
                    let p_neg = alloc_anon_reg(ctx, IrType::Pred);
                    let adj = alloc_anon_reg(ctx, IrType::U64);
                    let nxt = alloc_anon_reg(ctx, IrType::U64);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: s_chk,
                            ty: IrType::I64,
                            src: IrOperand::Reg(chk),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Setp {
                            cmp: CmpOp::Lt,
                            dst: p_neg,
                            ty: IrType::I64,
                            lhs: IrOperand::Reg(s_chk),
                            rhs: IrOperand::ImmI64(0),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Selp {
                            dst: adj,
                            ty: IrType::U64,
                            a: IrOperand::Reg(sub_val),
                            b: IrOperand::ImmU64(0),
                            pred: p_neg,
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Sub,
                            dst: nxt,
                            ty: IrType::U64,
                            lhs: IrOperand::Reg(uhi),
                            rhs: IrOperand::Reg(adj),
                        },
                    });
                    uhi = nxt;
                }
            }
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: inst_ty,
                    src: IrOperand::Reg(uhi),
                },
            });
        }
    }
}

fn lower_mul_hi(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "mul.hi dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    emit_mul_hi_into(dst, inst_ty, a, b, pred, ctx, out);
    Ok(())
}

fn lower_mad_hi(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "mad.hi dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, inst_ty)?;
    let hi = alloc_anon_reg(ctx, inst_ty);
    emit_mul_hi_into(hi, inst_ty, a, b, pred, ctx, out);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: inst_ty,
            lhs: IrOperand::Reg(hi),
            rhs: c,
        },
    });
    Ok(())
}

fn lower_mad_wide(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let wide_ty = match inst_ty {
        IrType::I8 | IrType::I16 => IrType::I32,
        IrType::U8 | IrType::U16 => IrType::U32,
        IrType::I32 => IrType::I64,
        _ => IrType::U64,
    };
    let dst_name = expect_reg_operand(&inst.operands, 0, "mad.wide dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, wide_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, wide_ty)?;

    let prod = alloc_anon_reg(ctx, wide_ty);
    if matches!(inst_ty, IrType::U32 | IrType::I32) {
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::MulWide,
                dst: prod,
                ty: inst_ty,
                lhs: a,
                rhs: b,
            },
        });
    } else {
        let aw = alloc_anon_reg(ctx, wide_ty);
        let bw = alloc_anon_reg(ctx, wide_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: aw,
                dst_ty: wide_ty,
                src_ty: inst_ty,
                src: a,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: bw,
                dst_ty: wide_ty,
                src_ty: inst_ty,
                src: b,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Mul,
                dst: prod,
                ty: wide_ty,
                lhs: IrOperand::Reg(aw),
                rhs: IrOperand::Reg(bw),
            },
        });
    }
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: wide_ty,
            lhs: IrOperand::Reg(prod),
            rhs: c,
        },
    });
    Ok(())
}

fn lower_carry_arith(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let uses_cin = matches!(inst.opcode.as_str(), "addc" | "subc" | "madc");
    let sets_cc = inst.modifiers.iter().any(|m| m == "cc");
    let dst_name = expect_reg_operand(&inst.operands, 0, "carry arith dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);

    let cin_op = if uses_cin {
        if let Some(cr) = *ctx.carry_reg {
            IrOperand::Reg(cr)
        } else {
            // Default PTX CC.CF if unread: 1 for `subc` (no borrow), 0 for `addc`/`madc`.
            IrOperand::ImmU64(u64::from(inst.opcode == "subc"))
        }
    } else if inst.opcode == "sub" {
        IrOperand::ImmU64(1)
    } else {
        IrOperand::ImmU64(0)
    };

    if inst_ty.byte_size() == 8 {
        // 64-bit `.u64`/`.s64` carry-chain (`add.cc.u64`, `addc.u64`, `sub.cc.u64`, `subc.u64`)
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U64)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U64)?;
        let cin64 = alloc_anon_reg(ctx, IrType::U64);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: cin64,
                dst_ty: IrType::U64,
                src_ty: IrType::U32,
                src: cin_op,
            },
        });
        if matches!(inst.opcode.as_str(), "sub" | "subc") {
            // Borrow = 1 - CF; `res = a - b - brw`.
            let brw = alloc_anon_reg(ctx, IrType::U64);
            let s1 = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: brw,
                    ty: IrType::U64,
                    lhs: IrOperand::ImmU64(1),
                    rhs: IrOperand::Reg(cin64),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: s1,
                    ty: IrType::U64,
                    lhs: a.clone(),
                    rhs: b.clone(),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(s1),
                    rhs: IrOperand::Reg(brw),
                },
            });
            if sets_cc {
                let p1 = alloc_anon_reg(ctx, IrType::Pred);
                let p2 = alloc_anon_reg(ctx, IrType::Pred);
                let pb = alloc_anon_reg(ctx, IrType::Pred);
                let p_cf = alloc_anon_reg(ctx, IrType::Pred);
                let cf_r = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: p1,
                        ty: IrType::U64,
                        lhs: a,
                        rhs: b,
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: p2,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s1),
                        rhs: IrOperand::Reg(brw),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: pb,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(p1),
                        rhs: IrOperand::Reg(p2),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Xor,
                        dst: p_cf,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(pb),
                        rhs: IrOperand::ImmU64(1),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: cf_r,
                        dst_ty: IrType::U32,
                        src_ty: IrType::Pred,
                        src: IrOperand::Reg(p_cf),
                    },
                });
                *ctx.carry_reg = Some(cf_r);
            }
        } else {
            let s1 = alloc_anon_reg(ctx, IrType::U64);
            let s2 = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: s1,
                    ty: IrType::U64,
                    lhs: a.clone(),
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: s2,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(s1),
                    rhs: IrOperand::Reg(cin64),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: inst_ty,
                    src: IrOperand::Reg(s2),
                },
            });
            if sets_cc {
                let c1 = alloc_anon_reg(ctx, IrType::Pred);
                let c2 = alloc_anon_reg(ctx, IrType::Pred);
                let cout_p = alloc_anon_reg(ctx, IrType::Pred);
                let cout_r = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: c1,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s1),
                        rhs: a,
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: c2,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s2),
                        rhs: IrOperand::Reg(s1),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: cout_p,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(c1),
                        rhs: IrOperand::Reg(c2),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: cout_r,
                        dst_ty: IrType::U32,
                        src_ty: IrType::Pred,
                        src: IrOperand::Reg(cout_p),
                    },
                });
                *ctx.carry_reg = Some(cout_r);
            }
        }
        return Ok(());
    }

    // 32-bit `.u32` / `.s32` extended-precision carry arithmetic via exact 64-bit accumulator:
    let (lhs32_reg, rhs32_reg) = if matches!(inst.opcode.as_str(), "mad" | "madc") {
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
        let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, IrType::U32)?;
        let is_hi = inst.modifiers.iter().any(|m| m == "hi");
        let prod_r = alloc_anon_reg(ctx, IrType::U32);
        if is_hi {
            let hi_r = alloc_anon_reg(ctx, inst_ty);
            emit_mul_hi_into(hi_r, inst_ty, a, b, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: prod_r,
                    ty: IrType::U32,
                    src: IrOperand::Reg(hi_r),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: prod_r,
                    ty: IrType::U32,
                    lhs: a,
                    rhs: b,
                },
            });
        }
        let cr = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: cr,
                ty: IrType::U32,
                src: c,
            },
        });
        (prod_r, cr)
    } else {
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U32)?;
        let ar = alloc_anon_reg(ctx, IrType::U32);
        let br = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: ar,
                ty: IrType::U32,
                src: a,
            },
        });
        if matches!(inst.opcode.as_str(), "sub" | "subc") {
            let tmp_b = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: tmp_b,
                    ty: IrType::U32,
                    src: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: br,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(tmp_b),
                    rhs: IrOperand::ImmI64(-1),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: br,
                    ty: IrType::U32,
                    src: b,
                },
            });
        }
        (ar, br)
    };

    let l64 = alloc_anon_reg(ctx, IrType::U64);
    let r64 = alloc_anon_reg(ctx, IrType::U64);
    let c64 = alloc_anon_reg(ctx, IrType::U64);
    let s1 = alloc_anon_reg(ctx, IrType::U64);
    let sum64 = alloc_anon_reg(ctx, IrType::U64);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: l64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: IrOperand::Reg(lhs32_reg),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: r64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: IrOperand::Reg(rhs32_reg),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: c64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: cin_op,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: s1,
            ty: IrType::U64,
            lhs: IrOperand::Reg(l64),
            rhs: IrOperand::Reg(r64),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: sum64,
            ty: IrType::U64,
            lhs: IrOperand::Reg(s1),
            rhs: IrOperand::Reg(c64),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst,
            dst_ty: inst_ty,
            src_ty: IrType::U64,
            src: IrOperand::Reg(sum64),
        },
    });
    if sets_cc {
        let sh64 = alloc_anon_reg(ctx, IrType::U64);
        let cout = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: sh64,
                ty: IrType::U64,
                lhs: IrOperand::Reg(sum64),
                rhs: IrOperand::ImmU64(32),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: cout,
                dst_ty: IrType::U32,
                src_ty: IrType::U64,
                src: IrOperand::Reg(sh64),
            },
        });
        *ctx.carry_reg = Some(cout);
    }
    Ok(())
}

fn lower_setp_extended(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (dst1_name, dst2_name): (Option<&str>, Option<&str>) = match inst.operands.first() {
        Some(PtxOperand::Reg(r)) => (if r == "_" { None } else { Some(r.as_str()) }, None),
        Some(PtxOperand::Ident(s)) if s == "_" => (None, None),
        Some(PtxOperand::Tuple(items)) => {
            let p1 = match items.first() {
                Some(PtxOperand::Reg(r)) if r != "_" => Some(r.as_str()),
                _ => None,
            };
            let p2 = match items.get(1) {
                Some(PtxOperand::Reg(r)) if r != "_" => Some(r.as_str()),
                _ => None,
            };
            (p1, p2)
        }
        _ => {
            return Err(CompileError::LoweringError(
                "setp missing destination predicate".to_owned(),
            ))
        }
    };

    let lhs_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("setp missing lhs".to_owned()))?;
    let rhs_op = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("setp missing rhs".to_owned()))?;
    let lhs = lower_op_ctx(lhs_op, pred, ctx, out, inst_ty)?;
    let rhs = lower_op_ctx(rhs_op, pred, ctx, out, inst_ty)?;

    let is_num = inst.modifiers.iter().any(|m| m == "num");
    let is_nan = inst.modifiers.iter().any(|m| m == "nan");
    let unordered_float = inst_ty.is_float_ty()
        && inst
            .modifiers
            .iter()
            .any(|m| matches!(m.as_str(), "equ" | "neu" | "ltu" | "leu" | "gtu" | "geu"));

    let bool_comb = inst.modifiers.iter().find_map(|m| match m.as_str() {
        "and" => Some(BinOp::And),
        "or" => Some(BinOp::Or),
        "xor" => Some(BinOp::Xor),
        _ => None,
    });

    // Fast single-instruction path for ordinary 3-operand ordered `setp`
    if dst2_name.is_none()
        && bool_comb.is_none()
        && inst.operands.len() <= 3
        && !is_num
        && !is_nan
        && !unordered_float
    {
        let cmp = CmpOp::from_modifiers(&inst.modifiers).ok_or_else(|| {
            CompileError::LoweringError(format!(
                "missing comparison modifier in setp: {:?}",
                inst.modifiers
            ))
        })?;
        if let Some(d1_str) = dst1_name {
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, d1_str, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Setp {
                    cmp,
                    dst,
                    ty: inst_ty,
                    lhs,
                    rhs,
                },
            });
        }
        return Ok(());
    }

    let raw_p = alloc_anon_reg(ctx, IrType::Pred);
    if is_num || is_nan {
        let pa = alloc_anon_reg(ctx, IrType::Pred);
        let pb = alloc_anon_reg(ctx, IrType::Pred);
        let both = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: pa,
                ty: inst_ty,
                lhs: lhs.clone(),
                rhs: lhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: pb,
                ty: inst_ty,
                lhs: rhs.clone(),
                rhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: both,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(pa),
                rhs: IrOperand::Reg(pb),
            },
        });
        if is_nan {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: raw_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(both),
                    rhs: IrOperand::ImmU64(1),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: raw_p,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(both),
                },
            });
        }
    } else if unordered_float {
        let inv_ordered = inst
            .modifiers
            .iter()
            .find_map(|m| match m.as_str() {
                "equ" => Some(CmpOp::Ne),
                "neu" => Some(CmpOp::Eq),
                "ltu" => Some(CmpOp::Ge),
                "leu" => Some(CmpOp::Gt),
                "gtu" => Some(CmpOp::Le),
                "geu" => Some(CmpOp::Lt),
                _ => None,
            })
            .unwrap();
        let ord_p = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: inv_ordered,
                dst: ord_p,
                ty: inst_ty,
                lhs,
                rhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: raw_p,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(ord_p),
                rhs: IrOperand::ImmU64(1),
            },
        });
    } else {
        let cmp = CmpOp::from_modifiers(&inst.modifiers).ok_or_else(|| {
            CompileError::LoweringError(format!(
                "missing comparison modifier in setp: {:?}",
                inst.modifiers
            ))
        })?;
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp,
                dst: raw_p,
                ty: inst_ty,
                lhs,
                rhs,
            },
        });
    }

    let c_pred = if let (Some(_), Some(c_op)) = (bool_comb, inst.operands.get(3)) {
        Some(lower_op_ctx(c_op, pred, ctx, out, IrType::Pred)?)
    } else {
        None
    };

    if let Some(d1_str) = dst1_name {
        let d1 = resolve_reg(ctx.reg_map, ctx.reg_types, d1_str, IrType::Pred);
        if let (Some(bop), Some(ref cp)) = (bool_comb, &c_pred) {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: d1,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(raw_p),
                    rhs: cp.clone(),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d1,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(raw_p),
                },
            });
        }
    }

    if let Some(d2_str) = dst2_name {
        let d2 = resolve_reg(ctx.reg_map, ctx.reg_types, d2_str, IrType::Pred);
        let neg_raw = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: neg_raw,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(raw_p),
                rhs: IrOperand::ImmU64(1),
            },
        });
        if let (Some(bop), Some(cp)) = (bool_comb, c_pred) {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: d2,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(neg_raw),
                    rhs: cp,
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d2,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(neg_raw),
                },
            });
        }
    }

    Ok(())
}

fn expect_reg_operand<'a>(
    operands: &'a [PtxOperand],
    idx: usize,
    ctx: &str,
) -> Result<&'a str, CompileError> {
    match operands.get(idx) {
        Some(PtxOperand::Reg(r)) => Ok(r.as_str()),
        _ => Err(CompileError::LoweringError(format!(
            "expected register operand for {ctx}"
        ))),
    }
}

fn expect_mem_operand<'a>(
    operands: &'a [PtxOperand],
    idx: usize,
    ctx: &str,
) -> Result<(&'a str, i64), CompileError> {
    match operands.get(idx) {
        Some(PtxOperand::Mem { base, offset }) => Ok((base.as_str(), *offset)),
        _ => Err(CompileError::LoweringError(format!(
            "expected memory operand for {ctx}"
        ))),
    }
}

fn space_from_modifiers(mods: &[String]) -> Option<AddressSpace> {
    for m in mods {
        match m.as_str() {
            "global" => return Some(AddressSpace::Global),
            "shared" => return Some(AddressSpace::Shared),
            "const" => return Some(AddressSpace::Constant),
            "local" => return Some(AddressSpace::Private),
            _ => {}
        }
    }
    None
}

fn infer_inst_type(mods: &[String]) -> Option<IrType> {
    for m in mods.iter().rev() {
        if let Some(pt) = PtxType::from_modifier(m) {
            return Some(IrType::from_ptx(pt));
        }
    }
    None
}

fn infer_cvt_types(mods: &[String]) -> (IrType, IrType) {
    let mut found = Vec::new();
    for m in mods {
        if let Some(pt) = PtxType::from_modifier(m) {
            found.push(IrType::from_ptx(pt));
        }
    }
    match found.as_slice() {
        [dst, src, ..] => (*dst, *src),
        [only] => (*only, *only),
        [] => (IrType::U32, IrType::U32),
    }
}

const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else if align.is_power_of_two() {
        (val + align - 1) & !(align - 1)
    } else {
        let rem = val % align;
        if rem == 0 {
            val
        } else {
            val + (align - rem)
        }
    }
}

/// Emits complete, opaque-pointer SSA LLVM IR targeting `amdgcn-amd-amdhsa` from an [`IrModule`].
/// Lowers an AMDA [`IrModule`] into valid LLVM IR text targeting `amdgcn-amd-amdhsa`.
pub fn emit_llvm_ir(module: &IrModule, target: IsaTarget) -> String {
    emit_llvm_ir_with_bf16(module, target, Bf16OperandAbi::I16)
}

/// Lowers an AMDA [`IrModule`] into valid LLVM IR using explicit BF16 matrix-core operand ABI.
pub(crate) fn emit_llvm_ir_with_bf16(
    module: &IrModule,
    target: IsaTarget,
    bf16_abi: Bf16OperandAbi,
) -> String {
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "; ModuleID = 'amda_module'");
    let _ = writeln!(
        out,
        "target datalayout = \"e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9\""
    );
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"");
    let _ = writeln!(out);

    // Intrinsic declarations
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.x() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.y() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.z() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.x() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.y() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.z() #1");
    let _ = writeln!(out, "declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ballot.i32(i1) #1");
    let _ = writeln!(out, "declare i64 @llvm.amdgcn.ballot.i64(i1) #1");
    let _ = writeln!(out, "declare void @llvm.amdgcn.s.barrier() #2");
    let _ = writeln!(out, "declare float @llvm.fma.f32(float, float, float) #1");
    let _ = writeln!(out, "declare double @llvm.fma.f64(double, double, double) #1");
    let _ = writeln!(out, "declare float @llvm.fabs.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.fabs.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.sqrt.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.sqrt.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.exp2.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.log2.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.sin.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.cos.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.minnum.f32(float, float) #1");
    let _ = writeln!(out, "declare double @llvm.minnum.f64(double, double) #1");
    let _ = writeln!(out, "declare float @llvm.maxnum.f32(float, float) #1");
    let _ = writeln!(out, "declare double @llvm.maxnum.f64(double, double) #1");
    let _ = writeln!(out, "declare i32 @llvm.smin.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.smax.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.umin.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.umax.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.ctlz.i32(i32, i1 immarg) #1");
    let _ = writeln!(out, "declare i64 @llvm.ctlz.i64(i64, i1 immarg) #1");
    let _ = writeln!(out, "declare i32 @llvm.ctpop.i32(i32) #1");
    let _ = writeln!(out, "declare i64 @llvm.ctpop.i64(i64) #1");
    let _ = writeln!(out, "declare i32 @llvm.bitreverse.i32(i32) #1");
    let _ = writeln!(out, "declare i64 @llvm.bitreverse.i64(i64) #1");
    let _ = writeln!(out, "declare float @llvm.rint.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.rint.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.trunc.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.trunc.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.floor.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.floor.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.ceil.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.ceil.f64(double) #1");
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.fma.v2f16(<2 x half>, <2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(out, "declare <2 x half> @llvm.fabs.v2f16(<2 x half>) #1");
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.minnum.v2f16(<2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.maxnum.v2f16(<2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(out, "declare i64 @llvm.readcyclecounter() #3");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.sdot4(i32, i32, i32, i1 immarg) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.udot4(i32, i32, i32, i1 immarg) #1");
    let _ = writeln!(
        out,
        "declare i32 @llvm.amdgcn.sudot4(i1 immarg, i32, i1 immarg, i32, i32, i1 immarg) #1"
    );
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.perm(i32, i32, i32) #1");
    let _ = writeln!(
        out,
        "declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg) #4"
    );
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #4");
    let mut has_mma_f16 = false;
    let mut has_mma_bf16 = false;
    let mut has_mma_s8 = false;
    for k in &module.kernels {
        for inst in &k.insts {
            if let IrOp::MmaSync { kind, .. } = &inst.op {
                match kind {
                    MmaSyncKind::F32F16M16N8K16 => has_mma_f16 = true,
                    MmaSyncKind::F32Bf16M16N8K16 => has_mma_bf16 = true,
                    MmaSyncKind::S32S8M16N8K32 => has_mma_s8 = true,
                }
            }
        }
    }
    let bf_elem = match bf16_abi {
        Bf16OperandAbi::Bfloat => "bfloat",
        Bf16OperandAbi::I16 => "i16",
    };
    if target.native_wave_size() == 64 {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {bf_elem}>, <4 x {bf_elem}>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64, i64, <4 x i32>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
    } else if target.is_gfx11_family() {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x {bf_elem}>, <16 x {bf_elem}>, <8 x float>) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <4 x i32>, i1 immarg, <4 x i32>, <8 x i32>, i1 immarg) #1"
            );
        }
    } else if target.is_gfx12_family() {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x {bf_elem}>, <8 x {bf_elem}>, <8 x float>) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg) #1"
            );
        }
    }
    let _ = writeln!(out);

    // Self-contained AMDA math & quantization bitcode helpers
    emit_llvm_math_helpers(&mut out);

    let mut custom_wg_sizes: Vec<(u32, u32)> = Vec::new();
    for kernel in &module.kernels {
        let max_wg = kernel.metadata.max_flat_workgroup_size.clamp(1, 1024);
        let attr_idx = find_or_push_wg_attr(&mut custom_wg_sizes, 1, max_wg);
        emit_llvm_kernel_with_attr(&mut out, kernel, target, attr_idx, false, bf16_abi);
    }
    for kernel in &module.kernels {
        if is_wave64_warp_pack_eligible(kernel, target) {
            let wp_attr = find_or_push_wg_attr(&mut custom_wg_sizes, 64, 64);
            emit_llvm_kernel_with_attr(&mut out, kernel, target, wp_attr, true, bf16_abi);
        }
    }

    let wave_feat = if target.native_wave_size() == 32 {
        "+wavefrontsize32,-wavefrontsize64"
    } else {
        "-wavefrontsize32,+wavefrontsize64"
    };

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"1,1024\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(out, "attributes #1 = {{ nocallback nofree nosync nounwind speculatable willreturn memory(none) }}");
    let _ = writeln!(out, "attributes #2 = {{ convergent nocallback nofree nounwind willreturn }}");
    let _ = writeln!(out, "attributes #3 = {{ nocallback nofree nosync nounwind willreturn }}");
    let _ = writeln!(
        out,
        "attributes #4 = {{ convergent nocallback nofree nosync nounwind willreturn memory(none) }}"
    );
    for (pos, (min_wg, max_wg)) in custom_wg_sizes.iter().enumerate() {
        let attr_idx = 5 + pos;
        let _ = writeln!(
            out,
            "attributes #{attr_idx} = {{ \"amdgpu-flat-work-group-size\"=\"{min_wg},{max_wg}\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
            target.as_str(),
            wave_feat
        );
    }

    out
}

struct LlvmEmitter<'a> {
    out: &'a mut String,
    kernel: &'a IrKernel,
    target: IsaTarget,
    warp_pack64: bool,
    bf16_abi: Bf16OperandAbi,
    tmp_id: usize,
    bb_id: usize,
    block_terminated: bool,
}

impl<'a> LlvmEmitter<'a> {
    fn new(
        out: &'a mut String,
        kernel: &'a IrKernel,
        target: IsaTarget,
        warp_pack64: bool,
        bf16_abi: Bf16OperandAbi,
    ) -> Self {
        Self {
            out,
            kernel,
            target,
            warp_pack64,
            bf16_abi,
            tmp_id: 0,
            bb_id: 0,
            block_terminated: false,
        }
    }

    fn effective_wave_mode(&self) -> WaveMode {
        if self.warp_pack64 {
            WaveMode::EmulatedWave32OnWave64
        } else {
            self.kernel.wave_mode
        }
    }

    fn next_tmp(&mut self) -> String {
        self.tmp_id += 1;
        format!("%t{}", self.tmp_id)
    }

    fn next_bb(&mut self, prefix: &str) -> String {
        self.bb_id += 1;
        format!("{prefix}_{}", self.bb_id)
    }

    fn ensure_open_block(&mut self) {
        if self.block_terminated {
            let lbl = self.next_bb("bb_dead");
            let _ = writeln!(self.out, "{lbl}:");
            self.block_terminated = false;
        }
    }

    fn reg_slot(reg: u32) -> String {
        format!("%reg_slot_{reg}")
    }

    fn reg_ty(&self, reg: u32) -> IrType {
        self.kernel
            .reg_types
            .get(reg as usize)
            .copied()
            .unwrap_or(IrType::U32)
    }

    fn load_reg(&mut self, reg: u32) -> (String, IrType) {
        let rty = self.reg_ty(reg);
        let tmp = self.next_tmp();
        let align = rty.byte_size().max(1);
        let slot = Self::reg_slot(reg);
        let _ = writeln!(
            self.out,
            "  {tmp} = load {}, ptr addrspace(5) {slot}, align {align}",
            rty.llvm_ty()
        );
        (tmp, rty)
    }

    fn store_reg(&mut self, reg: u32, val: &str, val_ty: IrType) {
        let dst_ty = self.reg_ty(reg);
        let coerced = self.coerce_val(val, val_ty, dst_ty);
        let align = dst_ty.byte_size().max(1);
        let slot = Self::reg_slot(reg);
        let _ = writeln!(
            self.out,
            "  store {} {coerced}, ptr addrspace(5) {slot}, align {align}",
            dst_ty.llvm_ty()
        );
    }

    fn coerce_val(&mut self, val: &str, from: IrType, to: IrType) -> String {
        if from == to || from.llvm_ty() == to.llvm_ty() {
            return val.to_owned();
        }
        let tmp = self.next_tmp();
        // Float <-> same-width integer bitcasts or sub-32 integer conversion
        match (from, to) {
            (IrType::F32, IrType::U32 | IrType::I32) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast float {val} to i32");
                return tmp;
            }
            (IrType::U32 | IrType::I32, IrType::F32) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i32 {val} to float");
                return tmp;
            }
            (IrType::F64, IrType::U64 | IrType::I64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast double {val} to i64");
                return tmp;
            }
            (IrType::U64 | IrType::I64, IrType::F64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i64 {val} to double");
                return tmp;
            }
            (IrType::F16, IrType::U16 | IrType::I16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast half {val} to i16");
                return tmp;
            }
            (IrType::Bf16, IrType::U16 | IrType::I16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast bfloat {val} to i16");
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::F16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {val} to half");
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::Bf16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {val} to bfloat");
                return tmp;
            }
            (IrType::F16 | IrType::Bf16, IrType::U32 | IrType::I32) => {
                let b16 = self.next_tmp();
                let _ = writeln!(self.out, "  {b16} = bitcast {} {val} to i16", from.llvm_ty());
                let _ = writeln!(self.out, "  {tmp} = zext i16 {b16} to i32");
                return tmp;
            }
            (IrType::U32 | IrType::I32, IrType::F16 | IrType::Bf16) => {
                let tr = self.next_tmp();
                let _ = writeln!(self.out, "  {tr} = trunc i32 {val} to i16");
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {tr} to {}", to.llvm_ty());
                return tmp;
            }
            (IrType::F16, IrType::Bf16) | (IrType::Bf16, IrType::F16) => {
                let flt = self.next_tmp();
                let _ = writeln!(self.out, "  {flt} = fpext {} {val} to float", from.llvm_ty());
                let _ = writeln!(self.out, "  {tmp} = fptrunc float {flt} to {}", to.llvm_ty());
                return tmp;
            }
            _ => {}
        }

        if from == IrType::Pred && !to.is_float_ty() {
            let _ = writeln!(self.out, "  {tmp} = zext i1 {val} to {}", to.llvm_ty());
            return tmp;
        }
        if !from.is_float_ty() && to == IrType::Pred {
            let _ = writeln!(self.out, "  {tmp} = trunc {} {val} to i1", from.llvm_ty());
            return tmp;
        }
        if !from.is_float_ty() && !to.is_float_ty() {
            let fb = from.byte_size();
            let tb = to.byte_size();
            if fb < tb {
                let op = if from.is_signed_int_ty() { "sext" } else { "zext" };
                let _ = writeln!(
                    self.out,
                    "  {tmp} = {op} {} {val} to {}",
                    from.llvm_ty(),
                    to.llvm_ty()
                );
            } else {
                let _ = writeln!(
                    self.out,
                    "  {tmp} = trunc {} {val} to {}",
                    from.llvm_ty(),
                    to.llvm_ty()
                );
            }
            return tmp;
        }
        if from.is_float_ty() && to.is_float_ty() {
            let op = if from.byte_size() < to.byte_size() {
                "fpext"
            } else {
                "fptrunc"
            };
            let _ = writeln!(
                self.out,
                "  {tmp} = {op} {} {val} to {}",
                from.llvm_ty(),
                to.llvm_ty()
            );
            return tmp;
        }

        let _ = writeln!(
            self.out,
            "  ; fallback coerce {} -> {}",
            from.llvm_ty(),
            to.llvm_ty()
        );
        zero_literal(to)
    }

    fn eval_operand(&mut self, op: &IrOperand, expected_ty: IrType) -> String {
        match op {
            IrOperand::Reg(r) => {
                let (v, ty) = self.load_reg(*r);
                self.coerce_val(&v, ty, expected_ty)
            }
            IrOperand::ImmU64(v) => match expected_ty {
                IrType::F16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to half",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::Bf16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to bfloat",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::F32 => format_llvm_f32(*v as f32),
                IrType::F64 => format_llvm_f64(*v as f64),
                IrType::Pred => if (*v & 1) != 0 { "true" } else { "false" }.to_owned(),
                IrType::U8 | IrType::I8 => (*v as u8 as i8).to_string(),
                IrType::U16 | IrType::I16 => (*v as u16 as i16).to_string(),
                IrType::U32 | IrType::I32 => (*v as u32 as i32).to_string(),
                IrType::U64 | IrType::I64 => (*v as i64).to_string(),
            },
            IrOperand::ImmI64(v) => match expected_ty {
                IrType::F16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to half",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::Bf16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to bfloat",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::F32 => format_llvm_f32(*v as f32),
                IrType::F64 => format_llvm_f64(*v as f64),
                IrType::Pred => if *v != 0 { "true" } else { "false" }.to_owned(),
                IrType::U8 | IrType::I8 => (*v as i8).to_string(),
                IrType::U16 | IrType::I16 => (*v as i16).to_string(),
                IrType::U32 | IrType::I32 => (*v as i32).to_string(),
                IrType::U64 | IrType::I64 => v.to_string(),
            },
            IrOperand::ImmF64(f) => {
                let raw = match expected_ty {
                    IrType::F16 => {
                        let tmp = self.next_tmp();
                        let _ = writeln!(self.out, "  {tmp} = fptrunc float {} to half", format_llvm_f32(*f as f32));
                        return tmp;
                    }
                    IrType::Bf16 => {
                        let tmp = self.next_tmp();
                        let _ = writeln!(self.out, "  {tmp} = fptrunc float {} to bfloat", format_llvm_f32(*f as f32));
                        return tmp;
                    }
                    IrType::F32 => format_llvm_f32(*f as f32),
                    IrType::F64 => format_llvm_f64(*f),
                    IrType::U8 | IrType::I8 => (*f as i8).to_string(),
                    IrType::U16 | IrType::I16 => (*f as i16).to_string(),
                    IrType::U32 | IrType::I32 => {
                        let bits = (*f as f32).to_bits() as i32;
                        bits.to_string()
                    }
                    IrType::U64 | IrType::I64 => (f.to_bits() as i64).to_string(),
                    IrType::Pred => if *f != 0.0 { "true" } else { "false" }.to_owned(),
                };
                raw
            }
            IrOperand::Special(sp) => {
                let mut val_i32 = self.emit_special(*sp);
                if *sp == SpecialReg::LaneId
                    && self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64
                {
                    let masked = self.next_tmp();
                    let _ = writeln!(self.out, "  {masked} = and i32 {val_i32}, 31");
                    val_i32 = masked;
                }
                self.coerce_val(&val_i32, IrType::U32, expected_ty)
            }
            IrOperand::Param(idx) => {
                if let Some(p) = self.kernel.params.get(*idx as usize) {
                    if p.is_global_ptr {
                        let tmp = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                            p.name
                        );
                        self.coerce_val(&tmp, IrType::U64, expected_ty)
                    } else if p.size > p.ty.byte_size() {
                        let tmp = self.next_tmp();
                        let lt = expected_ty.llvm_ty();
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = load {lt}, ptr addrspace(4) %arg_{}, align 1",
                            p.name
                        );
                        tmp
                    } else {
                        self.coerce_val(&format!("%arg_{}", p.name), p.ty, expected_ty)
                    }
                } else {
                    zero_literal(expected_ty)
                }
            }
            IrOperand::SharedOffset(off) | IrOperand::LocalOffset(off) => {
                self.coerce_val(&off.to_string(), IrType::U32, expected_ty)
            }
        }
    }

    fn emit_special(&mut self, sp: SpecialReg) -> String {
        if self.warp_pack64 {
            match sp {
                SpecialReg::TidX => {
                    let hw = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(self.out, "  {hw} = call i32 @llvm.amdgcn.workitem.id.x()");
                    let _ = writeln!(self.out, "  {tmp} = and i32 {hw}, 31");
                    return tmp;
                }
                SpecialReg::NtidX => return "32".to_owned(),
                SpecialReg::CtaIdX => {
                    let hw_wg = self.next_tmp();
                    let hw_tid = self.next_tmp();
                    let wg2 = self.next_tmp();
                    let half = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {hw_wg} = call i32 @llvm.amdgcn.workgroup.id.x()"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {hw_tid} = call i32 @llvm.amdgcn.workitem.id.x()"
                    );
                    let _ = writeln!(self.out, "  {wg2} = shl i32 {hw_wg}, 1");
                    let _ = writeln!(self.out, "  {half} = lshr i32 {hw_tid}, 5");
                    let _ = writeln!(self.out, "  {tmp} = or i32 {wg2}, {half}");
                    return tmp;
                }
                SpecialReg::NctaIdX => {
                    let dp = self.next_tmp();
                    let g_gep = self.next_tmp();
                    let grid_sz = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {g_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 12"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {grid_sz} = load i32, ptr addrspace(4) {g_gep}, align 4"
                    );
                    let _ = writeln!(self.out, "  {tmp} = lshr i32 {grid_sz}, 5");
                    return tmp;
                }
                _ => {}
            }
        }
        let tmp = self.next_tmp();
        match sp {
            SpecialReg::TidX => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.x()");
            }
            SpecialReg::TidY => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.y()");
            }
            SpecialReg::TidZ => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.z()");
            }
            SpecialReg::CtaIdX => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.x()");
            }
            SpecialReg::CtaIdY => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.y()");
            }
            SpecialReg::CtaIdZ => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.z()");
            }
            SpecialReg::NtidX | SpecialReg::NtidY | SpecialReg::NtidZ => {
                let byte_off = match sp {
                    SpecialReg::NtidX => 4,
                    SpecialReg::NtidY => 6,
                    _ => 8,
                };
                let dp = self.next_tmp();
                let gep = self.next_tmp();
                let w16 = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                );
                let _ = writeln!(
                    self.out,
                    "  {gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {byte_off}"
                );
                let _ = writeln!(
                    self.out,
                    "  {w16} = load i16, ptr addrspace(4) {gep}, align 2"
                );
                let _ = writeln!(self.out, "  {tmp} = zext i16 {w16} to i32");
            }
            SpecialReg::NctaIdX | SpecialReg::NctaIdY | SpecialReg::NctaIdZ => {
                let (grid_off, wg_off) = match sp {
                    SpecialReg::NctaIdX => (12, 4),
                    SpecialReg::NctaIdY => (16, 6),
                    _ => (20, 8),
                };
                let dp = self.next_tmp();
                let g_gep = self.next_tmp();
                let grid_sz = self.next_tmp();
                let w_gep = self.next_tmp();
                let w16 = self.next_tmp();
                let wg_sz = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                );
                let _ = writeln!(
                    self.out,
                    "  {g_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {grid_off}"
                );
                let _ = writeln!(
                    self.out,
                    "  {grid_sz} = load i32, ptr addrspace(4) {g_gep}, align 4"
                );
                let _ = writeln!(
                    self.out,
                    "  {w_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {wg_off}"
                );
                let _ = writeln!(
                    self.out,
                    "  {w16} = load i16, ptr addrspace(4) {w_gep}, align 2"
                );
                let _ = writeln!(self.out, "  {wg_sz} = zext i16 {w16} to i32");
                let _ = writeln!(self.out, "  {tmp} = udiv i32 {grid_sz}, {wg_sz}");
            }
            SpecialReg::LaneId => {
                if self.target.native_wave_size() == 32 {
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                    );
                } else {
                    let lo = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {lo} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {lo})"
                    );
                }
            }
        }
        tmp
    }

    fn emit_inst(&mut self, inst: &IrInst) {
        // Labels open a new block unconditionally
        if let IrOp::Label(lbl) = &inst.op {
            let clean = sanitize_llvm_ident(lbl);
            if !self.block_terminated {
                let _ = writeln!(self.out, "  br label %{clean}");
            }
            let _ = writeln!(self.out, "{clean}:");
            self.block_terminated = false;
            return;
        }

        self.ensure_open_block();

        // Branch handles its own predicate directly via `br i1`
        if let IrOp::Branch(lbl) = &inst.op {
            let clean = sanitize_llvm_ident(lbl);
            if let Some(pg) = inst.pred {
                let (p_val, p_ty) = self.load_reg(pg.reg);
                let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
                let cont = self.next_bb("bb_cont");
                if pg.negated {
                    let _ = writeln!(
                        self.out,
                        "  br i1 {cond}, label %{cont}, label %{clean}"
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "  br i1 {cond}, label %{clean}, label %{cont}"
                    );
                }
                let _ = writeln!(self.out, "{cont}:");
                self.block_terminated = false;
            } else {
                let _ = writeln!(self.out, "  br label %{clean}");
                self.block_terminated = true;
            }
            return;
        }

        // Predicated non-branch instruction: emit conditional then/merge blocks
        let merge_lbl = if let Some(pg) = inst.pred {
            let (p_val, p_ty) = self.load_reg(pg.reg);
            let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
            let then_lbl = self.next_bb("bb_pred_then");
            let merge = self.next_bb("bb_pred_merge");
            if pg.negated {
                let _ = writeln!(
                    self.out,
                    "  br i1 {cond}, label %{merge}, label %{then_lbl}"
                );
            } else {
                let _ = writeln!(
                    self.out,
                    "  br i1 {cond}, label %{then_lbl}, label %{merge}"
                );
            }
            let _ = writeln!(self.out, "{then_lbl}:");
            Some(merge)
        } else {
            None
        };

        self.emit_op(&inst.op);

        if let Some(merge) = merge_lbl {
            if !self.block_terminated {
                let _ = writeln!(self.out, "  br label %{merge}");
            }
            let _ = writeln!(self.out, "{merge}:");
            self.block_terminated = false;
        }
    }

    fn emit_op(&mut self, op: &IrOp) {
        match op {
            IrOp::Label(_) | IrOp::Branch(_) => {}
            IrOp::LoadParam {
                dst,
                ty,
                param_idx,
                offset,
            } => {
                if let Some(param) = self.kernel.params.get(*param_idx as usize) {
                    if *offset == 0 && param.size <= param.ty.byte_size() {
                        if param.is_global_ptr {
                            let tmp = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {tmp} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                                param.name
                            );
                            let coerced = self.coerce_val(&tmp, IrType::U64, *ty);
                            self.store_reg(*dst, &coerced, *ty);
                        } else {
                            let arg_name = format!("%arg_{}", param.name);
                            let coerced = self.coerce_val(&arg_name, param.ty, *ty);
                            self.store_reg(*dst, &coerced, *ty);
                        }
                    } else if param.size > param.ty.byte_size() {
                        let gep = self.next_tmp();
                        let loaded = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(
                            self.out,
                            "  {gep} = getelementptr inbounds i8, ptr addrspace(4) %arg_{}, i32 {offset}",
                            param.name
                        );
                        let _ = writeln!(
                            self.out,
                            "  {loaded} = load {lt}, ptr addrspace(4) {gep}, align 1"
                        );
                        self.store_reg(*dst, &loaded, *ty);
                    } else {
                        let gep = self.next_tmp();
                        let loaded = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(
                            self.out,
                            "  {gep} = getelementptr i8, ptr addrspace(5) %param_slot_{param_idx}, i32 {offset}"
                        );
                        let _ = writeln!(
                            self.out,
                            "  {loaded} = load {lt}, ptr addrspace(5) {gep}, align 1"
                        );
                        self.store_reg(*dst, &loaded, *ty);
                    }
                }
            }
            IrOp::CvtaToGlobal { dst, src } | IrOp::CvtaToShared { dst, src } => {
                let val = self.eval_operand(src, IrType::U64);
                self.store_reg(*dst, &val, IrType::U64);
            }
            IrOp::Mov { dst, ty, src } => {
                let val = self.eval_operand(src, *ty);
                self.store_reg(*dst, &val, *ty);
            }
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            } => {
                let s = self.eval_operand(src, *src_ty);
                let res = self.emit_cvt(*dst_ty, *src_ty, &s);
                self.store_reg(*dst, &res, *dst_ty);
            }
            IrOp::Neg { dst, ty, src } => {
                let s = self.eval_operand(src, *ty);
                let tmp = self.next_tmp();
                if ty.is_float_ty() {
                    let _ = writeln!(self.out, "  {tmp} = fneg {} {s}", ty.llvm_ty());
                } else {
                    let _ = writeln!(self.out, "  {tmp} = sub {} 0, {s}", ty.llvm_ty());
                }
                self.store_reg(*dst, &tmp, *ty);
            }
            IrOp::Abs { dst, ty, src } => {
                let s = self.eval_operand(src, *ty);
                let tmp = self.next_tmp();
                match ty {
                    IrType::F32 => {
                        let _ = writeln!(self.out, "  {tmp} = call float @llvm.fabs.f32(float {s})");
                    }
                    IrType::F64 => {
                        let _ = writeln!(self.out, "  {tmp} = call double @llvm.fabs.f64(double {s})");
                    }
                    _ => {
                        let neg = self.next_tmp();
                        let cond = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(self.out, "  {neg} = sub {lt} 0, {s}");
                        let _ = writeln!(self.out, "  {cond} = icmp slt {lt} {s}, 0");
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = select i1 {cond}, {lt} {neg}, {lt} {s}"
                        );
                    }
                }
                self.store_reg(*dst, &tmp, *ty);
            }
            IrOp::Bin {
                op,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                if *op == BinOp::MulWide {
                    let l32 = self.eval_operand(lhs, *ty);
                    let r32 = self.eval_operand(rhs, *ty);
                    let ext_op = if *ty == IrType::I32 { "sext" } else { "zext" };
                    let dst_ty = if *ty == IrType::I32 {
                        IrType::I64
                    } else {
                        IrType::U64
                    };
                    let l64 = self.next_tmp();
                    let r64 = self.next_tmp();
                    let res = self.next_tmp();
                    let _ = writeln!(self.out, "  {l64} = {ext_op} i32 {l32} to i64");
                    let _ = writeln!(self.out, "  {r64} = {ext_op} i32 {r32} to i64");
                    let _ = writeln!(self.out, "  {res} = mul i64 {l64}, {r64}");
                    self.store_reg(*dst, &res, dst_ty);
                    return;
                }

                let l = self.eval_operand(lhs, *ty);
                let r = self.eval_operand(rhs, *ty);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                if matches!(op, BinOp::Min | BinOp::Max) {
                    let is_min = *op == BinOp::Min;
                    match ty {
                        IrType::F32 => {
                            let intr = if is_min { "@llvm.minnum.f32" } else { "@llvm.maxnum.f32" };
                            let _ = writeln!(self.out, "  {res} = call float {intr}(float {l}, float {r})");
                        }
                        IrType::F64 => {
                            let intr = if is_min { "@llvm.minnum.f64" } else { "@llvm.maxnum.f64" };
                            let _ = writeln!(self.out, "  {res} = call double {intr}(double {l}, double {r})");
                        }
                        _ => {
                            let intr = match (is_min, ty.is_signed_int_ty()) {
                                (true, true) => "@llvm.smin.i32",
                                (true, false) => "@llvm.umin.i32",
                                (false, true) => "@llvm.smax.i32",
                                (false, false) => "@llvm.umax.i32",
                            };
                            let l32 = self.coerce_val(&l, *ty, IrType::U32);
                            let r32 = self.coerce_val(&r, *ty, IrType::U32);
                            let r_i32 = self.next_tmp();
                            let _ = writeln!(self.out, "  {r_i32} = call i32 {intr}(i32 {l32}, i32 {r32})");
                            self.store_reg(*dst, &r_i32, IrType::U32);
                            return;
                        }
                    }
                    self.store_reg(*dst, &res, *ty);
                    return;
                }
                if !ty.is_float_ty() && matches!(op, BinOp::Shl | BinOp::Shr) {
                    let bw = ty.byte_size() * 8;
                    let max_sh = bw - 1;
                    let oob = self.next_tmp();
                    let clamped_amt = self.next_tmp();
                    let _ = writeln!(self.out, "  {oob} = icmp uge {lt} {r}, {bw}");
                    let _ = writeln!(
                        self.out,
                        "  {clamped_amt} = select i1 {oob}, {lt} {max_sh}, {lt} {r}"
                    );
                    if *op == BinOp::Shr && ty.is_signed_int_ty() {
                        let _ = writeln!(self.out, "  {res} = ashr {lt} {l}, {clamped_amt}");
                    } else {
                        let raw_sh = self.next_tmp();
                        let sh_op = if *op == BinOp::Shl { "shl" } else { "lshr" };
                        let _ = writeln!(self.out, "  {raw_sh} = {sh_op} {lt} {l}, {clamped_amt}");
                        let _ = writeln!(self.out, "  {res} = select i1 {oob}, {lt} 0, {lt} {raw_sh}");
                    }
                    self.store_reg(*dst, &res, *ty);
                    return;
                }
                let instr = match (op, ty.is_float_ty(), ty.is_signed_int_ty()) {
                    (BinOp::Add, true, _) => "fadd",
                    (BinOp::Add, false, _) => "add",
                    (BinOp::Sub, true, _) => "fsub",
                    (BinOp::Sub, false, _) => "sub",
                    (BinOp::Mul, true, _) => "fmul",
                    (BinOp::Mul, false, _) => "mul",
                    (BinOp::Div, true, _) => "fdiv",
                    (BinOp::Div, false, true) => "sdiv",
                    (BinOp::Div, false, false) => "udiv",
                    (BinOp::Rem, true, _) => "frem",
                    (BinOp::Rem, false, true) => "srem",
                    (BinOp::Rem, false, false) => "urem",
                    (BinOp::Shl, false, _) => "shl",
                    (BinOp::Shr, false, true) => "ashr",
                    (BinOp::Shr, false, false) => "lshr",
                    (BinOp::And, false, _) => "and",
                    (BinOp::Or, false, _) => "or",
                    (BinOp::Xor, false, _) => "xor",
                    _ => "add",
                };
                let _ = writeln!(self.out, "  {res} = {instr} {lt} {l}, {r}");
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::UnaryMath { op, dst, ty, src } => {
                let use_f64 = *ty == IrType::F64;
                let s = if use_f64 {
                    self.eval_operand(src, IrType::F64)
                } else {
                    self.eval_operand(src, IrType::F32)
                };
                let res = self.next_tmp();
                let out_ty = if use_f64 { IrType::F64 } else { IrType::F32 };
                match (op, use_f64) {
                    (UnaryMathOp::Rcp, false) => {
                        let _ = writeln!(self.out, "  {res} = fdiv float 1.0, {s}");
                    }
                    (UnaryMathOp::Rcp, true) => {
                        let _ = writeln!(self.out, "  {res} = fdiv double 1.0, {s}");
                    }
                    (UnaryMathOp::Sqrt, false) => {
                        let _ = writeln!(self.out, "  {res} = call float @llvm.sqrt.f32(float {s})");
                    }
                    (UnaryMathOp::Sqrt, true) => {
                        let _ = writeln!(self.out, "  {res} = call double @llvm.sqrt.f64(double {s})");
                    }
                    (UnaryMathOp::Rsqrt, false) => {
                        let _ = writeln!(self.out, "  {res} = call float @__amda_rsqrt_f32(float {s})");
                    }
                    (UnaryMathOp::Rsqrt, true) => {
                        let sq = self.next_tmp();
                        let _ = writeln!(self.out, "  {sq} = call double @llvm.sqrt.f64(double {s})");
                        let _ = writeln!(self.out, "  {res} = fdiv double 1.0, {sq}");
                    }
                    (UnaryMathOp::Ex2, _) => {
                        let sf = if use_f64 {
                            let t = self.next_tmp();
                            let _ = writeln!(self.out, "  {t} = fptrunc double {s} to float");
                            t
                        } else {
                            s
                        };
                        let _ = writeln!(self.out, "  {res} = call float @llvm.exp2.f32(float {sf})");
                        self.store_reg(*dst, &res, IrType::F32);
                        return;
                    }
                    (UnaryMathOp::Lg2, _) => {
                        let sf = if use_f64 {
                            let t = self.next_tmp();
                            let _ = writeln!(self.out, "  {t} = fptrunc double {s} to float");
                            t
                        } else {
                            s
                        };
                        let _ = writeln!(self.out, "  {res} = call float @llvm.log2.f32(float {sf})");
                        self.store_reg(*dst, &res, IrType::F32);
                        return;
                    }
                    (UnaryMathOp::Sin, _) => {
                        let _ = writeln!(self.out, "  {res} = call float @llvm.sin.f32(float {s})");
                        self.store_reg(*dst, &res, IrType::F32);
                        return;
                    }
                    (UnaryMathOp::Cos, _) => {
                        let _ = writeln!(self.out, "  {res} = call float @llvm.cos.f32(float {s})");
                        self.store_reg(*dst, &res, IrType::F32);
                        return;
                    }
                    (UnaryMathOp::Tanh, _) => {
                        let _ = writeln!(self.out, "  {res} = call float @__amda_tanh_f32(float {s})");
                        self.store_reg(*dst, &res, IrType::F32);
                        return;
                    }
                }
                self.store_reg(*dst, &res, out_ty);
            }
            IrOp::Bfe {
                dst,
                signed,
                src,
                pos,
                len,
            } => {
                let dst_reg_ty = self
                    .kernel
                    .reg_types
                    .get(*dst as usize)
                    .copied()
                    .unwrap_or(IrType::U32);
                let is_64 = dst_reg_ty.byte_size() == 8;
                let (val_ty, out_ty, lt, bw, max_bit): (IrType, IrType, &str, u32, u32) = if is_64
                {
                    (
                        IrType::U64,
                        if *signed { IrType::I64 } else { IrType::U64 },
                        "i64",
                        64,
                        63,
                    )
                } else {
                    (
                        IrType::U32,
                        if *signed { IrType::I32 } else { IrType::U32 },
                        "i32",
                        32,
                        31,
                    )
                };
                let s = self.eval_operand(src, val_ty);
                if let (Some(raw_p), Some(raw_l)) =
                    (const_u32_operand(pos), const_u32_operand(len))
                {
                    let cp = raw_p & 0xff;
                    let cl = raw_l & 0xff;
                    let shr_op = if *signed { "ashr" } else { "lshr" };
                    let res_val = if cl == 0 {
                        "0".to_owned()
                    } else if cp >= bw {
                        if *signed {
                            let sgn = self.next_tmp();
                            let _ = writeln!(self.out, "  {sgn} = ashr {lt} {s}, {max_bit}");
                            sgn
                        } else {
                            "0".to_owned()
                        }
                    } else if cp + cl >= bw {
                        if cp == 0 {
                            s
                        } else {
                            let r = self.next_tmp();
                            let _ = writeln!(self.out, "  {r} = {shr_op} {lt} {s}, {cp}");
                            r
                        }
                    } else {
                        let shl_amt = bw - (cp + cl);
                        let shr_amt = bw - cl;
                        let pre = self.next_tmp();
                        let r = self.next_tmp();
                        let _ = writeln!(self.out, "  {pre} = shl {lt} {s}, {shl_amt}");
                        let _ = writeln!(self.out, "  {r} = {shr_op} {lt} {pre}, {shr_amt}");
                        r
                    };
                    self.store_reg(*dst, &res_val, out_ty);
                    return;
                }
                let p_raw32 = self.eval_operand(pos, IrType::U32);
                let l_raw32 = self.eval_operand(len, IrType::U32);
                let p32 = self.next_tmp();
                let l32 = self.next_tmp();
                let _ = writeln!(self.out, "  {p32} = and i32 {p_raw32}, 255");
                let _ = writeln!(self.out, "  {l32} = and i32 {l_raw32}, 255");
                let (p, l) = if is_64 {
                    let p64 = self.next_tmp();
                    let l64 = self.next_tmp();
                    let _ = writeln!(self.out, "  {p64} = zext i32 {p32} to i64");
                    let _ = writeln!(self.out, "  {l64} = zext i32 {l32} to i64");
                    (p64, l64)
                } else {
                    (p32, l32)
                };
                let p_gt = self.next_tmp();
                let p_clamped = self.next_tmp();
                let rem_bits = self.next_tmp();
                let l_lt_rem = self.next_tmp();
                let eff_len_raw = self.next_tmp();
                let eff_is_zero = self.next_tmp();
                let eff_len = self.next_tmp();
                let sum = self.next_tmp();
                let shl_amt = self.next_tmp();
                let pre = self.next_tmp();
                let shr_amt = self.next_tmp();
                let shifted = self.next_tmp();
                let pos_oob = self.next_tmp();
                let oob_val = if *signed {
                    let sgn = self.next_tmp();
                    let _ = writeln!(self.out, "  {sgn} = ashr {lt} {s}, {max_bit}");
                    sgn
                } else {
                    "0".to_owned()
                };
                let after_pos = self.next_tmp();
                let len_zero = self.next_tmp();
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {p_gt} = icmp ugt {lt} {p}, {max_bit}");
                let _ = writeln!(
                    self.out,
                    "  {p_clamped} = select i1 {p_gt}, {lt} {max_bit}, {lt} {p}"
                );
                let _ = writeln!(self.out, "  {rem_bits} = sub {lt} {bw}, {p_clamped}");
                let _ = writeln!(self.out, "  {l_lt_rem} = icmp ult {lt} {l}, {rem_bits}");
                let _ = writeln!(
                    self.out,
                    "  {eff_len_raw} = select i1 {l_lt_rem}, {lt} {l}, {lt} {rem_bits}"
                );
                let _ = writeln!(self.out, "  {eff_is_zero} = icmp eq {lt} {eff_len_raw}, 0");
                let _ = writeln!(
                    self.out,
                    "  {eff_len} = select i1 {eff_is_zero}, {lt} 1, {lt} {eff_len_raw}"
                );
                let _ = writeln!(self.out, "  {sum} = add {lt} {p_clamped}, {eff_len}");
                let _ = writeln!(self.out, "  {shl_amt} = sub {lt} {bw}, {sum}");
                let _ = writeln!(self.out, "  {pre} = shl {lt} {s}, {shl_amt}");
                let _ = writeln!(self.out, "  {shr_amt} = sub {lt} {bw}, {eff_len}");
                let shr_op = if *signed { "ashr" } else { "lshr" };
                let _ = writeln!(self.out, "  {shifted} = {shr_op} {lt} {pre}, {shr_amt}");
                let _ = writeln!(self.out, "  {pos_oob} = icmp uge {lt} {p}, {bw}");
                let _ = writeln!(
                    self.out,
                    "  {after_pos} = select i1 {pos_oob}, {lt} {oob_val}, {lt} {shifted}"
                );
                let _ = writeln!(self.out, "  {len_zero} = icmp eq {lt} {l}, 0");
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {len_zero}, {lt} 0, {lt} {after_pos}"
                );
                self.store_reg(*dst, &res, out_ty);
            }
            IrOp::Bfi {
                dst,
                insert,
                base,
                pos,
                len,
            } => {
                let dst_reg_ty = self
                    .kernel
                    .reg_types
                    .get(*dst as usize)
                    .copied()
                    .unwrap_or(IrType::U32);
                let is_64 = dst_reg_ty.byte_size() == 8;
                let (val_ty, lt, bw, max_bit): (IrType, &str, u32, u32) = if is_64 {
                    (IrType::U64, "i64", 64, 63)
                } else {
                    (IrType::U32, "i32", 32, 31)
                };
                let ins = self.eval_operand(insert, val_ty);
                let b = self.eval_operand(base, val_ty);
                if let (Some(raw_p), Some(raw_l)) =
                    (const_u32_operand(pos), const_u32_operand(len))
                {
                    let cp = raw_p & 0xff;
                    let cl = raw_l & 0xff;
                    let res_val = if cl == 0 || cp >= bw {
                        b
                    } else if cp == 0 && cl >= bw {
                        ins
                    } else {
                        let eff_l = cl.min(bw - cp);
                        let field_mask: u64 = if eff_l >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << eff_l) - 1
                        };
                        let pos_mask: u64 = field_mask << cp;
                        let keep_lit: i64 = if is_64 {
                            (!pos_mask) as i64
                        } else {
                            ((!pos_mask as u32) as i32) as i64
                        };
                        let field_lit: i64 = if is_64 {
                            field_mask as i64
                        } else {
                            ((field_mask as u32) as i32) as i64
                        };
                        let b_clr = self.next_tmp();
                        let ins_m = self.next_tmp();
                        let _ = writeln!(self.out, "  {b_clr} = and {lt} {b}, {keep_lit}");
                        let _ = writeln!(self.out, "  {ins_m} = and {lt} {ins}, {field_lit}");
                        let ins_s = if cp == 0 {
                            ins_m
                        } else {
                            let s = self.next_tmp();
                            let _ = writeln!(self.out, "  {s} = shl {lt} {ins_m}, {cp}");
                            s
                        };
                        let r = self.next_tmp();
                        let _ = writeln!(self.out, "  {r} = or {lt} {b_clr}, {ins_s}");
                        r
                    };
                    self.store_reg(*dst, &res_val, val_ty);
                    return;
                }
                let p_raw32 = self.eval_operand(pos, IrType::U32);
                let l_raw32 = self.eval_operand(len, IrType::U32);
                let p32 = self.next_tmp();
                let l32 = self.next_tmp();
                let _ = writeln!(self.out, "  {p32} = and i32 {p_raw32}, 255");
                let _ = writeln!(self.out, "  {l32} = and i32 {l_raw32}, 255");
                let (p, l) = if is_64 {
                    let p64 = self.next_tmp();
                    let l64 = self.next_tmp();
                    let _ = writeln!(self.out, "  {p64} = zext i32 {p32} to i64");
                    let _ = writeln!(self.out, "  {l64} = zext i32 {l32} to i64");
                    (p64, l64)
                } else {
                    (p32, l32)
                };
                let p_gt = self.next_tmp();
                let p_safe = self.next_tmp();
                let rem = self.next_tmp();
                let l_lt_rem = self.next_tmp();
                let eff_raw = self.next_tmp();
                let eff_z = self.next_tmp();
                let eff_len = self.next_tmp();
                let shr_unmask = self.next_tmp();
                let len_mask = self.next_tmp();
                let pos_mask = self.next_tmp();
                let not_mask = self.next_tmp();
                let b_clr = self.next_tmp();
                let ins_masked = self.next_tmp();
                let ins_sh = self.next_tmp();
                let inserted = self.next_tmp();
                let pos_oob = self.next_tmp();
                let len_zero = self.next_tmp();
                let noop = self.next_tmp();
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {p_gt} = icmp ugt {lt} {p}, {max_bit}");
                let _ = writeln!(
                    self.out,
                    "  {p_safe} = select i1 {p_gt}, {lt} {max_bit}, {lt} {p}"
                );
                let _ = writeln!(self.out, "  {rem} = sub {lt} {bw}, {p_safe}");
                let _ = writeln!(self.out, "  {l_lt_rem} = icmp ult {lt} {l}, {rem}");
                let _ = writeln!(
                    self.out,
                    "  {eff_raw} = select i1 {l_lt_rem}, {lt} {l}, {lt} {rem}"
                );
                let _ = writeln!(self.out, "  {eff_z} = icmp eq {lt} {eff_raw}, 0");
                let _ = writeln!(
                    self.out,
                    "  {eff_len} = select i1 {eff_z}, {lt} 1, {lt} {eff_raw}"
                );
                let _ = writeln!(self.out, "  {shr_unmask} = sub {lt} {bw}, {eff_len}");
                let _ = writeln!(self.out, "  {len_mask} = lshr {lt} -1, {shr_unmask}");
                let _ = writeln!(self.out, "  {pos_mask} = shl {lt} {len_mask}, {p_safe}");
                let _ = writeln!(self.out, "  {not_mask} = xor {lt} {pos_mask}, -1");
                let _ = writeln!(self.out, "  {b_clr} = and {lt} {b}, {not_mask}");
                let _ = writeln!(self.out, "  {ins_masked} = and {lt} {ins}, {len_mask}");
                let _ = writeln!(self.out, "  {ins_sh} = shl {lt} {ins_masked}, {p_safe}");
                let _ = writeln!(self.out, "  {inserted} = or {lt} {b_clr}, {ins_sh}");
                let _ = writeln!(self.out, "  {pos_oob} = icmp uge {lt} {p}, {bw}");
                let _ = writeln!(self.out, "  {len_zero} = icmp eq {lt} {l}, 0");
                let _ = writeln!(self.out, "  {noop} = or i1 {pos_oob}, {len_zero}");
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {noop}, {lt} {b}, {lt} {inserted}"
                );
                self.store_reg(*dst, &res, val_ty);
            }
            IrOp::Prmt { dst, a, b, sel } => {
                let va = self.eval_operand(a, IrType::U32);
                let vb = self.eval_operand(b, IrType::U32);
                let res = self.next_tmp();
                if let Some(amd_perm) = try_ptx_prmt_to_amd_perm(sel) {
                    let _ = writeln!(
                        self.out,
                        "  {res} = call i32 @llvm.amdgcn.perm(i32 {vb}, i32 {va}, i32 {})",
                        amd_perm as i32
                    );
                } else {
                    let vs = self.eval_operand(sel, IrType::U32);
                    let _ = writeln!(
                        self.out,
                        "  {res} = call i32 @__amda_prmt_b32(i32 {va}, i32 {vb}, i32 {vs})"
                    );
                }
                self.store_reg(*dst, &res, IrType::U32);
            }
            IrOp::Dp4a {
                dst,
                a_signed,
                b_signed,
                a,
                b,
                c,
            } => {
                let va = self.eval_operand(a, IrType::U32);
                let vb = self.eval_operand(b, IrType::U32);
                let vc = self.eval_operand(c, IrType::I32);
                let res = self.next_tmp();
                // Map `dp4a` onto the hardware 4x8-bit dot-product instructions (non-saturating,
                // matching CUDA's modulo-2^32 accumulate); fall back to the scalar helper otherwise.
                match dot4_lowering(self.target, *a_signed, *b_signed) {
                    Dot4Lowering::Sdot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.sdot4(i32 {va}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Udot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.udot4(i32 {va}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Sudot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.sudot4(i1 {a_signed}, i32 {va}, i1 {b_signed}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Emulate => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @__amda_dp4a(i32 {va}, i32 {vb}, i32 {vc}, i1 {a_signed}, i1 {b_signed})"
                        );
                    }
                }
                self.store_reg(*dst, &res, IrType::I32);
            }
            IrOp::Mad { dst, ty, a, b, c } => {
                let va = self.eval_operand(a, *ty);
                let vb = self.eval_operand(b, *ty);
                let vc = self.eval_operand(c, *ty);
                let res = self.next_tmp();
                match ty {
                    IrType::F32 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call float @llvm.fma.f32(float {va}, float {vb}, float {vc})"
                        );
                    }
                    IrType::F64 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call double @llvm.fma.f64(double {va}, double {vb}, double {vc})"
                        );
                    }
                    _ => {
                        let lt = ty.llvm_ty();
                        let prod = self.next_tmp();
                        let _ = writeln!(self.out, "  {prod} = mul {lt} {va}, {vb}");
                        let _ = writeln!(self.out, "  {res} = add {lt} {prod}, {vc}");
                    }
                }
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::Setp {
                cmp,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                let l = self.eval_operand(lhs, *ty);
                let r = self.eval_operand(rhs, *ty);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                if ty.is_float_ty() {
                    let pred = match cmp {
                        CmpOp::Eq => "oeq",
                        CmpOp::Ne => "one",
                        CmpOp::Lt => "olt",
                        CmpOp::Le => "ole",
                        CmpOp::Gt => "ogt",
                        CmpOp::Ge => "oge",
                    };
                    let _ = writeln!(self.out, "  {res} = fcmp {pred} {lt} {l}, {r}");
                } else {
                    let signed = ty.is_signed_int_ty();
                    let pred = match (cmp, signed) {
                        (CmpOp::Eq, _) => "eq",
                        (CmpOp::Ne, _) => "ne",
                        (CmpOp::Lt, true) => "slt",
                        (CmpOp::Lt, false) => "ult",
                        (CmpOp::Le, true) => "sle",
                        (CmpOp::Le, false) => "ule",
                        (CmpOp::Gt, true) => "sgt",
                        (CmpOp::Gt, false) => "ugt",
                        (CmpOp::Ge, true) => "sge",
                        (CmpOp::Ge, false) => "uge",
                    };
                    let _ = writeln!(self.out, "  {res} = icmp {pred} {lt} {l}, {r}");
                }
                self.store_reg(*dst, &res, IrType::Pred);
            }
            IrOp::Selp {
                dst,
                ty,
                a,
                b,
                pred,
            } => {
                let va = self.eval_operand(a, *ty);
                let vb = self.eval_operand(b, *ty);
                let (p_val, p_ty) = self.load_reg(*pred);
                let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {cond}, {lt} {va}, {lt} {vb}"
                );
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::Load {
                dst,
                ty,
                space,
                base,
                offset,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = load {lt}, {ptr_ty_str} {ptr_val}, align {align}"
                );
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::Store {
                ty,
                space,
                base,
                offset,
                src,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let val = self.eval_operand(src, *ty);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let _ = writeln!(
                    self.out,
                    "  store {lt} {val}, {ptr_ty_str} {ptr_val}, align {align}"
                );
            }
            IrOp::Barrier => {
                let _ = writeln!(self.out, "  call void @llvm.amdgcn.s.barrier()");
            }
            IrOp::MemBar => {
                let _ = writeln!(self.out, "  fence syncscope(\"agent\") seq_cst");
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
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let v = self.eval_operand(val, *ty);
                let res = self.next_tmp();
                if *op == AtomicOp::Cas {
                    let cval = cmp
                        .as_ref()
                        .map(|c| self.eval_operand(c, *ty))
                        .unwrap_or_else(|| zero_literal(*ty));
                    let pair = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {pair} = cmpxchg {ptr_ty_str} {ptr_val}, {lt} {cval}, {lt} {v} acq_rel monotonic"
                    );
                    let _ = writeln!(self.out, "  {res} = extractvalue {{ {lt}, i1 }} {pair}, 0");
                } else {
                    let rmw = match (op, ty.is_float_ty(), ty.is_signed_int_ty()) {
                        (AtomicOp::Add, true, _) => "fadd",
                        (AtomicOp::Add, false, _) => "add",
                        (AtomicOp::Min, false, true) => "min",
                        (AtomicOp::Min, false, false) => "umin",
                        (AtomicOp::Max, false, true) => "max",
                        (AtomicOp::Max, false, false) => "umax",
                        (AtomicOp::And, false, _) => "and",
                        (AtomicOp::Or, false, _) => "or",
                        (AtomicOp::Xor, false, _) => "xor",
                        (AtomicOp::Exch, _, _) => "xchg",
                        _ => "add",
                    };
                    let _ = writeln!(
                        self.out,
                        "  {res} = atomicrmw {rmw} {ptr_ty_str} {ptr_val}, {lt} {v} acq_rel"
                    );
                }
                if let Some(d) = dst {
                    self.store_reg(*d, &res, *ty);
                }
            }
            IrOp::WarpShuffle {
                dst,
                mode,
                src,
                lane_delta,
                width,
            } => {
                let val = self.eval_operand(src, IrType::U32);
                let eff_w = (*width).clamp(1, 32);
                if std::env::var("AMDA_DISABLE_FAST_SHFL").as_deref() != Ok("1")
                    && eff_w.is_power_of_two()
                {
                    if let Some(d) = const_u32_operand(lane_delta) {
                        match mode {
                            ShuffleMode::Bfly if d < eff_w => {
                                if d == 0 {
                                    self.store_reg(*dst, &val, IrType::U32);
                                    return;
                                }
                                let res = self.next_tmp();
                                if let Some(dpp_ctrl) = match d {
                                    1 => Some(177i32), // quad_perm:[1,0,3,2]
                                    2 => Some(78i32),  // quad_perm:[2,3,0,1]
                                    8 => Some(296i32), // row_ror:8
                                    _ => None,
                                } {
                                    let _ = writeln!(
                                        self.out,
                                        "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {dpp_ctrl}, i32 15, i32 15, i1 false)"
                                    );
                                } else {
                                    let swiz = (((d & 31) << 10) | 31) as i32;
                                    let _ = writeln!(
                                        self.out,
                                        "  {res} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz})"
                                    );
                                }
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Idx => {
                                let k = d & (eff_w - 1);
                                let and_mask = 31 & !(eff_w - 1);
                                let swiz = ((k << 5) | and_mask) as i32;
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz})"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if d == 0 => {
                                self.store_reg(*dst, &val, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if d == 16 && eff_w == 32 => {
                                let hw_lane = self.emit_special(SpecialReg::LaneId);
                                let v_lane = self.next_tmp();
                                let ok = self.next_tmp();
                                let swz = self.next_tmp();
                                let res = self.next_tmp();
                                let swiz_imm: i32 = (16 << 10) | 31;
                                let _ = writeln!(self.out, "  {v_lane} = and i32 {hw_lane}, 31");
                                let _ = writeln!(self.out, "  {ok} = icmp ult i32 {v_lane}, 16");
                                let _ = writeln!(
                                    self.out,
                                    "  {swz} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz_imm})"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {ok}, i32 {swz}, i32 {val}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if d == 0 => {
                                self.store_reg(*dst, &val, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if d == 16 && eff_w == 32 => {
                                let hw_lane = self.emit_special(SpecialReg::LaneId);
                                let v_lane = self.next_tmp();
                                let ok = self.next_tmp();
                                let swz = self.next_tmp();
                                let res = self.next_tmp();
                                let swiz_imm: i32 = (16 << 10) | 31;
                                let _ = writeln!(self.out, "  {v_lane} = and i32 {hw_lane}, 31");
                                let _ = writeln!(self.out, "  {ok} = icmp uge i32 {v_lane}, 16");
                                let _ = writeln!(
                                    self.out,
                                    "  {swz} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz_imm})"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {ok}, i32 {swz}, i32 {val}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            _ => {}
                        }
                    }
                }
                let delta = self.eval_operand(lane_delta, IrType::U32);
                let hw_lane = self.emit_special(SpecialReg::LaneId);
                let emit_target_lane = |em: &mut Self, base_lane: &str| -> String {
                    let (seg_base, seg_lane) = if eff_w < 32 && eff_w.is_power_of_two() {
                        let sb = em.next_tmp();
                        let sl = em.next_tmp();
                        let seg_mask = -(eff_w as i32);
                        let lane_mask = (eff_w - 1) as i32;
                        let _ = writeln!(em.out, "  {sb} = and i32 {base_lane}, {seg_mask}");
                        let _ = writeln!(em.out, "  {sl} = and i32 {base_lane}, {lane_mask}");
                        (Some(sb), sl)
                    } else {
                        (None, base_lane.to_owned())
                    };
                    let seg_chosen = match mode {
                        ShuffleMode::Down => {
                            let t = em.next_tmp();
                            let ok = em.next_tmp();
                            let c = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = add i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {ok} = icmp ult i32 {t}, {eff_w}");
                            let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                            c
                        }
                        ShuffleMode::Up => {
                            let t = em.next_tmp();
                            let ok = em.next_tmp();
                            let c = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = sub i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {ok} = icmp uge i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                            c
                        }
                        ShuffleMode::Bfly => {
                            let t = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = xor i32 {seg_lane}, {delta}");
                            if eff_w < 32 {
                                let ok = em.next_tmp();
                                let c = em.next_tmp();
                                let _ = writeln!(em.out, "  {ok} = icmp ult i32 {t}, {eff_w}");
                                let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                                c
                            } else {
                                t
                            }
                        }
                        ShuffleMode::Idx => {
                            if eff_w < 32 && eff_w.is_power_of_two() {
                                let m = em.next_tmp();
                                let _ = writeln!(em.out, "  {m} = and i32 {delta}, {}", eff_w - 1);
                                m
                            } else {
                                delta.clone()
                            }
                        }
                    };
                    if let Some(sb) = seg_base {
                        let full = em.next_tmp();
                        let _ = writeln!(em.out, "  {full} = or i32 {sb}, {seg_chosen}");
                        full
                    } else {
                        seg_chosen
                    }
                };
                let lane_addr = if self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64 {
                    let sub_base = self.next_tmp();
                    let v_lane = self.next_tmp();
                    let _ = writeln!(self.out, "  {sub_base} = and i32 {hw_lane}, -32");
                    let _ = writeln!(self.out, "  {v_lane} = and i32 {hw_lane}, 31");
                    let chosen = emit_target_lane(self, &v_lane);
                    let phys = self.next_tmp();
                    let addr = self.next_tmp();
                    let _ = writeln!(self.out, "  {phys} = or i32 {sub_base}, {chosen}");
                    let _ = writeln!(self.out, "  {addr} = shl i32 {phys}, 2");
                    addr
                } else {
                    let chosen = emit_target_lane(self, &hw_lane);
                    let addr = self.next_tmp();
                    let _ = writeln!(self.out, "  {addr} = shl i32 {chosen}, 2");
                    addr
                };
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call i32 @llvm.amdgcn.ds.bpermute(i32 {lane_addr}, i32 {val})"
                );
                self.store_reg(*dst, &res, IrType::U32);
            }
            IrOp::WarpVote {
                mode,
                dst,
                pred,
                negated,
            } => {
                let (pv, pty) = self.load_reg(*pred);
                let b_raw = self.coerce_val(&pv, pty, IrType::Pred);
                let b_val = if *negated {
                    let inv = self.next_tmp();
                    let _ = writeln!(self.out, "  {inv} = xor i1 {b_raw}, true");
                    inv
                } else {
                    b_raw
                };
                let wave32 = self.kernel.metadata.wavefront_size == 32;
                let (ballot32, active_shift64) = if wave32 {
                    let b32 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {b32} = call i32 @llvm.amdgcn.ballot.i32(i1 {b_val})"
                    );
                    (b32, None)
                } else {
                    let mask64 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {mask64} = call i64 @llvm.amdgcn.ballot.i64(i1 {b_val})"
                    );
                    if self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64 {
                        let hw_lane = self.emit_special(SpecialReg::LaneId);
                        let sh = self.next_tmp();
                        let sh64 = self.next_tmp();
                        let sft = self.next_tmp();
                        let t32 = self.next_tmp();
                        let _ = writeln!(self.out, "  {sh} = and i32 {hw_lane}, 32");
                        let _ = writeln!(self.out, "  {sh64} = zext i32 {sh} to i64");
                        let _ = writeln!(self.out, "  {sft} = lshr i64 {mask64}, {sh64}");
                        let _ = writeln!(self.out, "  {t32} = trunc i64 {sft} to i32");
                        (t32, Some(sh64))
                    } else {
                        let t32 = self.next_tmp();
                        let _ = writeln!(self.out, "  {t32} = trunc i64 {mask64} to i32");
                        (t32, None)
                    }
                };
                match mode {
                    VoteMode::Ballot => self.store_reg(*dst, &ballot32, IrType::U32),
                    VoteMode::Any => {
                        let any = self.next_tmp();
                        let _ = writeln!(self.out, "  {any} = icmp ne i32 {ballot32}, 0");
                        self.store_reg(*dst, &any, IrType::Pred);
                    }
                    VoteMode::All => {
                        let active32 = if wave32 {
                            let a32 = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {a32} = call i32 @llvm.amdgcn.ballot.i32(i1 true)"
                            );
                            a32
                        } else {
                            let active64 = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {active64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)"
                            );
                            let shifted = if let Some(sh64) = active_shift64 {
                                let s = self.next_tmp();
                                let _ = writeln!(self.out, "  {s} = lshr i64 {active64}, {sh64}");
                                s
                            } else {
                                active64
                            };
                            let a32 = self.next_tmp();
                            let _ = writeln!(self.out, "  {a32} = trunc i64 {shifted} to i32");
                            a32
                        };
                        let all = self.next_tmp();
                        let _ = writeln!(self.out, "  {all} = icmp eq i32 {ballot32}, {active32}");
                        self.store_reg(*dst, &all, IrType::Pred);
                    }
                }
            }
            IrOp::MmaSync {
                kind,
                dsts,
                a,
                b,
                c,
            } => self.emit_mma_sync_llvm(*kind, *dsts, *a, *b, *c),
            IrOp::Return => {
                let _ = writeln!(self.out, "  ret void");
                self.block_terminated = true;
            }
        }
    }

    fn emit_bpermute_lane(&mut self, lane_expr: &str, src_i32: &str) -> String {
        let addr = self.next_tmp();
        let res = self.next_tmp();
        let _ = writeln!(self.out, "  {addr} = shl i32 {lane_expr}, 2");
        let _ = writeln!(
            self.out,
            "  {res} = call i32 @llvm.amdgcn.ds.bpermute(i32 {addr}, i32 {src_i32})"
        );
        res
    }

    fn emit_half2_or_bf16x2_to_f32(&mut self, packed_i32: &str, bf16: bool) -> (String, String) {
        if bf16 {
            let lo16 = self.next_tmp();
            let lo_sh = self.next_tmp();
            let lo_f = self.next_tmp();
            let hi_sh = self.next_tmp();
            let hi_f = self.next_tmp();
            let _ = writeln!(self.out, "  {lo16} = and i32 {packed_i32}, 65535");
            let _ = writeln!(self.out, "  {lo_sh} = shl i32 {lo16}, 16");
            let _ = writeln!(self.out, "  {lo_f} = bitcast i32 {lo_sh} to float");
            let _ = writeln!(self.out, "  {hi_sh} = and i32 {packed_i32}, -65536");
            let _ = writeln!(self.out, "  {hi_f} = bitcast i32 {hi_sh} to float");
            (lo_f, hi_f)
        } else {
            let lo16 = self.next_tmp();
            let lo_h = self.next_tmp();
            let lo_f = self.next_tmp();
            let hi_u = self.next_tmp();
            let hi16 = self.next_tmp();
            let hi_h = self.next_tmp();
            let hi_f = self.next_tmp();
            let _ = writeln!(self.out, "  {lo16} = trunc i32 {packed_i32} to i16");
            let _ = writeln!(self.out, "  {lo_h} = bitcast i16 {lo16} to half");
            let _ = writeln!(self.out, "  {lo_f} = fpext half {lo_h} to float");
            let _ = writeln!(self.out, "  {hi_u} = lshr i32 {packed_i32}, 16");
            let _ = writeln!(self.out, "  {hi16} = trunc i32 {hi_u} to i16");
            let _ = writeln!(self.out, "  {hi_h} = bitcast i16 {hi16} to half");
            let _ = writeln!(self.out, "  {hi_f} = fpext half {hi_h} to float");
            (lo_f, hi_f)
        }
    }

    fn emit_i32_vec_from_words(&mut self, words: &[String]) -> String {
        let n = words.len();
        let mut vec = "undef".to_owned();
        for (i, w) in words.iter().enumerate() {
            let nxt = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {nxt} = insertelement <{n} x i32> {vec}, i32 {w}, i32 {i}"
            );
            vec = nxt;
        }
        vec
    }

    fn emit_sel_from_4(&mut self, idx: &str, vals: &[String; 4]) -> String {
        let b0 = self.next_tmp();
        let b1 = self.next_tmp();
        let lo = self.next_tmp();
        let hi = self.next_tmp();
        let out = self.next_tmp();
        let _ = writeln!(self.out, "  {b0} = trunc i32 {idx} to i1");
        let _ = writeln!(self.out, "  {b1} = icmp uge i32 {idx}, 2");
        let _ = writeln!(self.out, "  {lo} = select i1 {b0}, i32 {}, i32 {}", vals[1], vals[0]);
        let _ = writeln!(self.out, "  {hi} = select i1 {b0}, i32 {}, i32 {}", vals[3], vals[2]);
        let _ = writeln!(self.out, "  {out} = select i1 {b1}, i32 {hi}, i32 {lo}");
        out
    }

    fn emit_sel_from_8(&mut self, idx: &str, vals: &[String; 8]) -> String {
        let idx2 = self.next_tmp();
        let _ = writeln!(self.out, "  {idx2} = and i32 {idx}, 3");
        let lo = self.emit_sel_from_4(&idx2, &[vals[0].clone(), vals[1].clone(), vals[2].clone(), vals[3].clone()]);
        let hi = self.emit_sel_from_4(&idx2, &[vals[4].clone(), vals[5].clone(), vals[6].clone(), vals[7].clone()]);
        let b2 = self.next_tmp();
        let out = self.next_tmp();
        let _ = writeln!(self.out, "  {b2} = icmp uge i32 {idx}, 4");
        let _ = writeln!(self.out, "  {out} = select i1 {b2}, i32 {hi}, i32 {lo}");
        out
    }

    fn emit_mma_sync_llvm(
        &mut self,
        kind: MmaSyncKind,
        dsts: [u32; 4],
        a: [u32; 4],
        b: [u32; 2],
        c: [u32; 4],
    ) {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let is_bf16 = kind == MmaSyncKind::F32Bf16M16N8K16;
        let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
        let acc_llvm = acc_ir_ty.llvm_ty();

        let mut a_vals = Vec::with_capacity(4);
        for &ar in &a {
            let (v, t) = self.load_reg(ar);
            a_vals.push(self.coerce_val(&v, t, IrType::U32));
        }
        let mut b_vals = Vec::with_capacity(2);
        for &br in &b {
            let (v, t) = self.load_reg(br);
            b_vals.push(self.coerce_val(&v, t, IrType::U32));
        }
        let mut c_vals = Vec::with_capacity(4);
        for &cr in &c {
            let (v, t) = self.load_reg(cr);
            c_vals.push(self.coerce_val(&v, t, acc_ir_ty));
        }

        let wave32 = self.target.native_wave_size() == 32;
        let hw_lane = self.emit_special(SpecialReg::LaneId);
        let hw_lbl = self.next_bb("mma_hw");
        let fb_lbl = self.next_bb("mma_fb");
        let done_lbl = self.next_bb("mma_done");

        let full_wave = if wave32 {
            let m32 = self.next_tmp();
            let ok = self.next_tmp();
            let _ = writeln!(self.out, "  {m32} = call i32 @llvm.amdgcn.ballot.i32(i1 true)");
            let _ = writeln!(self.out, "  {ok} = icmp eq i32 {m32}, -1");
            ok
        } else {
            let m64 = self.next_tmp();
            let ok = self.next_tmp();
            let _ = writeln!(self.out, "  {m64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)");
            let _ = writeln!(self.out, "  {ok} = icmp eq i64 {m64}, -1");
            ok
        };
        let _ = writeln!(
            self.out,
            "  br i1 {full_wave}, label %{hw_lbl}, label %{fb_lbl}\n\n{hw_lbl}:"
        );

        let ptx_lane = self.next_tmp();
        let g = self.next_tmp();
        let t = self.next_tmp();
        let l16 = self.next_tmp();
        let lg = self.next_tmp();
        let g_a = self.next_tmp();
        let m_hi = self.next_tmp();
        let b_in_bounds = self.next_tmp();
        let _ = writeln!(self.out, "  {ptx_lane} = and i32 {hw_lane}, 31");
        let _ = writeln!(self.out, "  {g} = lshr i32 {ptx_lane}, 2");
        let _ = writeln!(self.out, "  {t} = and i32 {ptx_lane}, 3");
        let _ = writeln!(self.out, "  {l16} = and i32 {hw_lane}, 15");
        let _ = writeln!(self.out, "  {lg} = lshr i32 {hw_lane}, 4");
        let _ = writeln!(self.out, "  {g_a} = and i32 {l16}, 7");
        let _ = writeln!(self.out, "  {m_hi} = icmp uge i32 {l16}, 8");
        let _ = writeln!(self.out, "  {b_in_bounds} = icmp ult i32 {l16}, 8");

        let hw_res: [String; 4] = if !wave32 {
            // CDNA (`gfx942`/`gfx950`, Wave64): execute 2 hardware MFMAs across subwarps `0..31` and `32..63`.
            let ga4 = self.next_tmp();
            let lg_bit0 = self.next_tmp();
            let t0 = self.next_tmp();
            let k_hi = self.next_tmp();
            let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
            let _ = writeln!(self.out, "  {lg_bit0} = and i32 {lg}, 1");
            let _ = writeln!(self.out, "  {t0} = shl i32 {lg_bit0}, 1");
            let _ = writeln!(self.out, "  {k_hi} = icmp uge i32 {lg}, 2");

            let lg0 = self.next_tmp();
            let lg2 = self.next_tmp();
            let e_idx = self.next_tmp();
            let c0 = self.next_tmp();
            let c1 = self.next_tmp();
            let row0_base = self.next_tmp();
            let row1_base = self.next_tmp();
            let lane_d0 = self.next_tmp();
            let lane_d1 = self.next_tmp();
            let lane_d2 = self.next_tmp();
            let lane_d3 = self.next_tmp();
            let _ = writeln!(self.out, "  {lg0} = lshr i32 {g}, 2");
            let _ = writeln!(self.out, "  {lg2} = add i32 {lg0}, 2");
            let _ = writeln!(self.out, "  {e_idx} = and i32 {g}, 3");
            let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
            let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
            let _ = writeln!(self.out, "  {row0_base} = shl i32 {lg0}, 4");
            let _ = writeln!(self.out, "  {row1_base} = shl i32 {lg2}, 4");
            let _ = writeln!(self.out, "  {lane_d0} = or i32 {row0_base}, {c0}");
            let _ = writeln!(self.out, "  {lane_d1} = or i32 {row0_base}, {c1}");
            let _ = writeln!(self.out, "  {lane_d2} = or i32 {row1_base}, {c0}");
            let _ = writeln!(self.out, "  {lane_d3} = or i32 {row1_base}, {c1}");
            let d_lanes = [lane_d0, lane_d1, lane_d2, lane_d3];

            let mut sw_outputs: [Vec<String>; 2] = [Vec::new(), Vec::new()];
            let elem_16 = match self.bf16_abi {
                Bf16OperandAbi::Bfloat => "bfloat",
                Bf16OperandAbi::I16 => "i16",
            };
            for sw in 0..2u32 {
                let sw_off = sw * 32;
                let base_src = self.next_tmp();
                let s0 = self.next_tmp();
                let s1 = self.next_tmp();
                let _ = writeln!(self.out, "  {base_src} = add i32 {ga4}, {t0}");
                let _ = writeln!(self.out, "  {s0} = or i32 {base_src}, {sw_off}");
                let _ = writeln!(self.out, "  {s1} = or i32 {s0}, 1");
                let mut a_words = Vec::with_capacity(2);
                let mut b_words = Vec::with_capacity(2);
                for s_lane in [&s0, &s1] {
                    let bp_a0 = self.emit_bpermute_lane(s_lane, &a_vals[0]);
                    let bp_a1 = self.emit_bpermute_lane(s_lane, &a_vals[1]);
                    let bp_a2 = self.emit_bpermute_lane(s_lane, &a_vals[2]);
                    let bp_a3 = self.emit_bpermute_lane(s_lane, &a_vals[3]);
                    let sel_lo = self.next_tmp();
                    let sel_hi = self.next_tmp();
                    let aw = self.next_tmp();
                    let _ = writeln!(self.out, "  {sel_lo} = select i1 {k_hi}, i32 {bp_a2}, i32 {bp_a0}");
                    let _ = writeln!(self.out, "  {sel_hi} = select i1 {k_hi}, i32 {bp_a3}, i32 {bp_a1}");
                    let _ = writeln!(self.out, "  {aw} = select i1 {m_hi}, i32 {sel_hi}, i32 {sel_lo}");
                    a_words.push(aw);

                    let bp_b0 = self.emit_bpermute_lane(s_lane, &b_vals[0]);
                    let bp_b1 = self.emit_bpermute_lane(s_lane, &b_vals[1]);
                    let sel_b = self.next_tmp();
                    let bw = self.next_tmp();
                    let _ = writeln!(self.out, "  {sel_b} = select i1 {k_hi}, i32 {bp_b1}, i32 {bp_b0}");
                    let _ = writeln!(self.out, "  {bw} = select i1 {b_in_bounds}, i32 {sel_b}, i32 0");
                    b_words.push(bw);
                }
                let a_v2 = self.emit_i32_vec_from_words(&a_words);
                let b_v2 = self.emit_i32_vec_from_words(&b_words);
                let res_vec = self.next_tmp();
                match kind {
                    MmaSyncKind::F32F16M16N8K16 => {
                        let a_h = self.next_tmp();
                        let b_h = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_h} = bitcast <2 x i32> {a_v2} to <4 x half>");
                        let _ = writeln!(self.out, "  {b_h} = bitcast <2 x i32> {b_v2} to <4 x half>");
                        let _ = writeln!(
                            self.out,
                            "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> {a_h}, <4 x half> {b_h}, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)"
                        );
                    }
                    MmaSyncKind::F32Bf16M16N8K16 => {
                        let a_bf = self.next_tmp();
                        let b_bf = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_bf} = bitcast <2 x i32> {a_v2} to <4 x {elem_16}>");
                        let _ = writeln!(self.out, "  {b_bf} = bitcast <2 x i32> {b_v2} to <4 x {elem_16}>");
                        let _ = writeln!(
                            self.out,
                            "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {elem_16}> {a_bf}, <4 x {elem_16}> {b_bf}, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)"
                        );
                    }
                    MmaSyncKind::S32S8M16N8K32 => {
                        let a_64 = self.next_tmp();
                        let b_64 = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_64} = bitcast <2 x i32> {a_v2} to i64");
                        let _ = writeln!(self.out, "  {b_64} = bitcast <2 x i32> {b_v2} to i64");
                        let _ = writeln!(
                            self.out,
                            "  {res_vec} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {a_64}, i64 {b_64}, <4 x i32> zeroinitializer, i32 0, i32 0, i32 0)"
                        );
                    }
                }
                let mut res_i32 = Vec::with_capacity(4);
                for e in 0..4u32 {
                    let ext = self.next_tmp();
                    let _ = writeln!(self.out, "  {ext} = extractelement <4 x {acc_llvm}> {res_vec}, i32 {e}");
                    if is_s8 {
                        res_i32.push(ext);
                    } else {
                        let bc = self.next_tmp();
                        let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                        res_i32.push(bc);
                    }
                }
                for dl in &d_lanes {
                    let mut cands = [String::new(), String::new(), String::new(), String::new()];
                    for e in 0..4usize {
                        cands[e] = self.emit_bpermute_lane(dl, &res_i32[e]);
                    }
                    sw_outputs[sw as usize].push(self.emit_sel_from_4(&e_idx, &cands));
                }
            }
            let is_sw1 = self.next_tmp();
            let _ = writeln!(self.out, "  {is_sw1} = icmp uge i32 {hw_lane}, 32");
            let mut merged = Vec::with_capacity(4);
            for k in 0..4usize {
                let sw_sel = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {sw_sel} = select i1 {is_sw1}, i32 {}, i32 {}",
                    sw_outputs[1][k], sw_outputs[0][k]
                );
                let val_acc = if is_s8 {
                    sw_sel
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast i32 {sw_sel} to float");
                    bc
                };
                let added = self.next_tmp();
                let add_op = if is_s8 { "add" } else { "fadd" };
                let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
                merged.push(added);
            }
            [
                merged[0].clone(),
                merged[1].clone(),
                merged[2].clone(),
                merged[3].clone(),
            ]
        } else if self.target.is_gfx11_family() {
            // RDNA3 (`gfx1100..gfx1151`, Wave32)
            let ga4 = self.next_tmp();
            let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
            let mut a_words = vec![String::new(); 8];
            let mut b_words = vec![String::new(); 8];
            for kt in 0..4usize {
                let s_lane = self.next_tmp();
                let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {kt}");
                let bp_a0 = self.emit_bpermute_lane(&s_lane, &a_vals[0]);
                let bp_a1 = self.emit_bpermute_lane(&s_lane, &a_vals[1]);
                let bp_a2 = self.emit_bpermute_lane(&s_lane, &a_vals[2]);
                let bp_a3 = self.emit_bpermute_lane(&s_lane, &a_vals[3]);
                let aw0 = self.next_tmp();
                let aw4 = self.next_tmp();
                let _ = writeln!(self.out, "  {aw0} = select i1 {m_hi}, i32 {bp_a1}, i32 {bp_a0}");
                let _ = writeln!(self.out, "  {aw4} = select i1 {m_hi}, i32 {bp_a3}, i32 {bp_a2}");
                a_words[kt] = aw0;
                a_words[4 + kt] = aw4;

                let bp_b0 = self.emit_bpermute_lane(&s_lane, &b_vals[0]);
                let bp_b1 = self.emit_bpermute_lane(&s_lane, &b_vals[1]);
                let bw0 = self.next_tmp();
                let bw4 = self.next_tmp();
                let _ = writeln!(self.out, "  {bw0} = select i1 {b_in_bounds}, i32 {bp_b0}, i32 0");
                let _ = writeln!(self.out, "  {bw4} = select i1 {b_in_bounds}, i32 {bp_b1}, i32 0");
                b_words[kt] = bw0;
                b_words[4 + kt] = bw4;
            }
            let elem_16 = match self.bf16_abi {
                Bf16OperandAbi::Bfloat => "bfloat",
                Bf16OperandAbi::I16 => "i16",
            };
            let wmma_res = self.next_tmp();
            match kind {
                MmaSyncKind::F32F16M16N8K16 => {
                    let a_v8 = self.emit_i32_vec_from_words(&a_words);
                    let b_v8 = self.emit_i32_vec_from_words(&b_words);
                    let a_h = self.next_tmp();
                    let b_h = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_h} = bitcast <8 x i32> {a_v8} to <16 x half>");
                    let _ = writeln!(self.out, "  {b_h} = bitcast <8 x i32> {b_v8} to <16 x half>");
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half> {a_h}, <16 x half> {b_h}, <8 x float> zeroinitializer)"
                    );
                }
                MmaSyncKind::F32Bf16M16N8K16 => {
                    let a_v8 = self.emit_i32_vec_from_words(&a_words);
                    let b_v8 = self.emit_i32_vec_from_words(&b_words);
                    let a_bf = self.next_tmp();
                    let b_bf = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_bf} = bitcast <8 x i32> {a_v8} to <16 x {elem_16}>");
                    let _ = writeln!(self.out, "  {b_bf} = bitcast <8 x i32> {b_v8} to <16 x {elem_16}>");
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x {elem_16}> {a_bf}, <16 x {elem_16}> {b_bf}, <8 x float> zeroinitializer)"
                    );
                }
                MmaSyncKind::S32S8M16N8K32 => {
                    let a_lo = self.emit_i32_vec_from_words(&a_words[0..4]);
                    let b_lo = self.emit_i32_vec_from_words(&b_words[0..4]);
                    let a_hi = self.emit_i32_vec_from_words(&a_words[4..8]);
                    let b_hi = self.emit_i32_vec_from_words(&b_words[4..8]);
                    let acc0 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {acc0} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <4 x i32> {a_lo}, i1 true, <4 x i32> {b_lo}, <8 x i32> zeroinitializer, i1 false)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <4 x i32> {a_hi}, i1 true, <4 x i32> {b_hi}, <8 x i32> {acc0}, i1 false)"
                    );
                }
            }
            let mut elems_i32 = Vec::with_capacity(8);
            for e in 0..8u32 {
                let ext = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = extractelement <8 x {acc_llvm}> {wmma_res}, i32 {e}");
                if is_s8 {
                    elems_i32.push(ext);
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    elems_i32.push(bc);
                }
            }
            let g_lsb = self.next_tmp();
            let g_half = self.next_tmp();
            let g_lg16 = self.next_tmp();
            let c0 = self.next_tmp();
            let c1 = self.next_tmp();
            let lc0 = self.next_tmp();
            let lc1 = self.next_tmp();
            let _ = writeln!(self.out, "  {g_lsb} = and i32 {g}, 1");
            let _ = writeln!(self.out, "  {g_half} = lshr i32 {g}, 1");
            let _ = writeln!(self.out, "  {g_lg16} = shl i32 {g_lsb}, 4");
            let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
            let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
            let _ = writeln!(self.out, "  {lc0} = or i32 {g_lg16}, {c0}");
            let _ = writeln!(self.out, "  {lc1} = or i32 {g_lg16}, {c1}");

            let mut out_d = Vec::with_capacity(4);
            for (k, (src_l, base_e)) in [(&lc0, 0usize), (&lc1, 0), (&lc0, 4), (&lc1, 4)]
                .into_iter()
                .enumerate()
            {
                let mut cands = [String::new(), String::new(), String::new(), String::new()];
                for e in 0..4usize {
                    cands[e] = self.emit_bpermute_lane(src_l, &elems_i32[base_e + e]);
                }
                let picked = self.emit_sel_from_4(&g_half, &cands);
                let val_acc = if is_s8 {
                    picked
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                    bc
                };
                let added = self.next_tmp();
                let add_op = if is_s8 { "add" } else { "fadd" };
                let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
                out_d.push(added);
            }
            [
                out_d[0].clone(),
                out_d[1].clone(),
                out_d[2].clone(),
                out_d[3].clone(),
            ]
        } else {
            // RDNA4 (`gfx1200..gfx1201`, Wave32)
            let ga4 = self.next_tmp();
            let lg_nz = self.next_tmp();
            let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
            let _ = writeln!(self.out, "  {lg_nz} = icmp ne i32 {lg}, 0");
            let elem_16 = match self.bf16_abi {
                Bf16OperandAbi::Bfloat => "bfloat",
                Bf16OperandAbi::I16 => "i16",
            };
            let wmma_res = self.next_tmp();
            match kind {
                MmaSyncKind::F32F16M16N8K16 | MmaSyncKind::F32Bf16M16N8K16 => {
                    let mut a_words = Vec::with_capacity(4);
                    let mut b_words = Vec::with_capacity(4);
                    for kt in 0..4usize {
                        let s_lane = self.next_tmp();
                        let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {kt}");
                        let bp_a0 = self.emit_bpermute_lane(&s_lane, &a_vals[0]);
                        let bp_a1 = self.emit_bpermute_lane(&s_lane, &a_vals[1]);
                        let bp_a2 = self.emit_bpermute_lane(&s_lane, &a_vals[2]);
                        let bp_a3 = self.emit_bpermute_lane(&s_lane, &a_vals[3]);
                        let aw_lo = self.next_tmp();
                        let aw_hi = self.next_tmp();
                        let aw = self.next_tmp();
                        let _ = writeln!(self.out, "  {aw_lo} = select i1 {m_hi}, i32 {bp_a1}, i32 {bp_a0}");
                        let _ = writeln!(self.out, "  {aw_hi} = select i1 {m_hi}, i32 {bp_a3}, i32 {bp_a2}");
                        let _ = writeln!(self.out, "  {aw} = select i1 {lg_nz}, i32 {aw_hi}, i32 {aw_lo}");
                        a_words.push(aw);

                        let bp_b0 = self.emit_bpermute_lane(&s_lane, &b_vals[0]);
                        let bp_b1 = self.emit_bpermute_lane(&s_lane, &b_vals[1]);
                        let bw_k = self.next_tmp();
                        let bw = self.next_tmp();
                        let _ = writeln!(self.out, "  {bw_k} = select i1 {lg_nz}, i32 {bp_b1}, i32 {bp_b0}");
                        let _ = writeln!(self.out, "  {bw} = select i1 {b_in_bounds}, i32 {bw_k}, i32 0");
                        b_words.push(bw);
                    }
                    let a_v4 = self.emit_i32_vec_from_words(&a_words);
                    let b_v4 = self.emit_i32_vec_from_words(&b_words);
                    if is_bf16 {
                        let a_bf = self.next_tmp();
                        let b_bf = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_bf} = bitcast <4 x i32> {a_v4} to <8 x {elem_16}>");
                        let _ = writeln!(self.out, "  {b_bf} = bitcast <4 x i32> {b_v4} to <8 x {elem_16}>");
                        let _ = writeln!(
                            self.out,
                            "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x {elem_16}> {a_bf}, <8 x {elem_16}> {b_bf}, <8 x float> zeroinitializer)"
                        );
                    } else {
                        let a_h = self.next_tmp();
                        let b_h = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_h} = bitcast <4 x i32> {a_v4} to <8 x half>");
                        let _ = writeln!(self.out, "  {b_h} = bitcast <4 x i32> {b_v4} to <8 x half>");
                        let _ = writeln!(
                            self.out,
                            "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half> {a_h}, <8 x half> {b_h}, <8 x float> zeroinitializer)"
                        );
                    }
                }
                MmaSyncKind::S32S8M16N8K32 => {
                    let lg2 = self.next_tmp();
                    let _ = writeln!(self.out, "  {lg2} = shl i32 {lg}, 1");
                    let mut acc = "zeroinitializer".to_owned();
                    for half_k in 0..2usize {
                        let mut aw = Vec::with_capacity(2);
                        let mut bw = Vec::with_capacity(2);
                        let a_pair = (&a_vals[half_k * 2], &a_vals[half_k * 2 + 1]);
                        let b_src = &b_vals[half_k];
                        for w in 0..2u32 {
                            let t_sub = self.next_tmp();
                            let s_lane = self.next_tmp();
                            let _ = writeln!(self.out, "  {t_sub} = or i32 {lg2}, {w}");
                            let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {t_sub}");
                            let bp_0 = self.emit_bpermute_lane(&s_lane, a_pair.0);
                            let bp_1 = self.emit_bpermute_lane(&s_lane, a_pair.1);
                            let sel_a = self.next_tmp();
                            let _ = writeln!(self.out, "  {sel_a} = select i1 {m_hi}, i32 {bp_1}, i32 {bp_0}");
                            aw.push(sel_a);

                            let bp_b = self.emit_bpermute_lane(&s_lane, b_src);
                            let sel_b = self.next_tmp();
                            let _ = writeln!(self.out, "  {sel_b} = select i1 {b_in_bounds}, i32 {bp_b}, i32 0");
                            bw.push(sel_b);
                        }
                        let a_v2 = self.emit_i32_vec_from_words(&aw);
                        let b_v2 = self.emit_i32_vec_from_words(&bw);
                        let step_res = if half_k == 1 {
                            wmma_res.clone()
                        } else {
                            self.next_tmp()
                        };
                        let _ = writeln!(
                            self.out,
                            "  {step_res} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <2 x i32> {a_v2}, i1 true, <2 x i32> {b_v2}, <8 x i32> {acc}, i1 false)"
                        );
                        acc = step_res;
                    }
                }
            }
            let mut elems_i32 = Vec::with_capacity(8);
            for e in 0..8u32 {
                let ext = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = extractelement <8 x {acc_llvm}> {wmma_res}, i32 {e}");
                if is_s8 {
                    elems_i32.push(ext);
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    elems_i32.push(bc);
                }
            }
            let c0 = self.next_tmp();
            let c1 = self.next_tmp();
            let c0_hi = self.next_tmp();
            let c1_hi = self.next_tmp();
            let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
            let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
            let _ = writeln!(self.out, "  {c0_hi} = or i32 {c0}, 16");
            let _ = writeln!(self.out, "  {c1_hi} = or i32 {c1}, 16");

            let mut out_d = Vec::with_capacity(4);
            for (k, src_l) in [&c0, &c1, &c0_hi, &c1_hi].into_iter().enumerate() {
                let mut cands = [
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ];
                for e in 0..8usize {
                    cands[e] = self.emit_bpermute_lane(src_l, &elems_i32[e]);
                }
                let picked = self.emit_sel_from_8(&g, &cands);
                let val_acc = if is_s8 {
                    picked
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                    bc
                };
                let added = self.next_tmp();
                let add_op = if is_s8 { "add" } else { "fadd" };
                let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
                out_d.push(added);
            }
            [
                out_d[0].clone(),
                out_d[1].clone(),
                out_d[2].clone(),
                out_d[3].clone(),
            ]
        };

        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{fb_lbl}:");
        // Scalar/sub-wave fallback matching PTX m16n8k16/k32 bit-for-bit when wave mask != -1
        let fb_ptx = self.next_tmp();
        let fb_g = self.next_tmp();
        let fb_t = self.next_tmp();
        let fb_wb = self.next_tmp();
        let fb_ga4 = self.next_tmp();
        let fb_a0 = self.next_tmp();
        let fb_be4 = self.next_tmp();
        let fb_be0 = self.next_tmp();
        let fb_bo4 = self.next_tmp();
        let fb_bo0 = self.next_tmp();
        let fb_ce = self.next_tmp();
        let fb_co = self.next_tmp();
        let _ = writeln!(self.out, "  {fb_ptx} = and i32 {hw_lane}, 31");
        let _ = writeln!(self.out, "  {fb_g} = lshr i32 {fb_ptx}, 2");
        let _ = writeln!(self.out, "  {fb_t} = and i32 {fb_ptx}, 3");
        let _ = writeln!(self.out, "  {fb_wb} = and i32 {hw_lane}, 32");
        let _ = writeln!(self.out, "  {fb_ga4} = shl i32 {fb_g}, 2");
        let _ = writeln!(self.out, "  {fb_a0} = or i32 {fb_wb}, {fb_ga4}");
        let _ = writeln!(self.out, "  {fb_ce} = shl i32 {fb_t}, 1");
        let _ = writeln!(self.out, "  {fb_co} = or i32 {fb_ce}, 1");
        let _ = writeln!(self.out, "  {fb_be4} = shl i32 {fb_ce}, 2");
        let _ = writeln!(self.out, "  {fb_bo4} = shl i32 {fb_co}, 2");
        let _ = writeln!(self.out, "  {fb_be0} = or i32 {fb_wb}, {fb_be4}");
        let _ = writeln!(self.out, "  {fb_bo0} = or i32 {fb_wb}, {fb_bo4}");

        let mut acc = c_vals.clone();
        for kh in 0..2usize {
            let a_lo = &a_vals[kh * 2];
            let a_hi = &a_vals[kh * 2 + 1];
            let b_reg = &b_vals[kh];
            for kt in 0..4u32 {
                let la = self.next_tmp();
                let lbe = self.next_tmp();
                let lbo = self.next_tmp();
                let _ = writeln!(self.out, "  {la} = or i32 {fb_a0}, {kt}");
                let _ = writeln!(self.out, "  {lbe} = or i32 {fb_be0}, {kt}");
                let _ = writeln!(self.out, "  {lbo} = or i32 {fb_bo0}, {kt}");
                let av0 = self.emit_bpermute_lane(&la, a_lo);
                let av1 = self.emit_bpermute_lane(&la, a_hi);
                let bve = self.emit_bpermute_lane(&lbe, b_reg);
                let bvo = self.emit_bpermute_lane(&lbo, b_reg);
                if is_s8 {
                    let n0 = self.next_tmp();
                    let n1 = self.next_tmp();
                    let n2 = self.next_tmp();
                    let n3 = self.next_tmp();
                    let _ = writeln!(self.out, "  {n0} = call i32 @llvm.amdgcn.sdot4(i32 {av0}, i32 {bve}, i32 {}, i1 false)", acc[0]);
                    let _ = writeln!(self.out, "  {n1} = call i32 @llvm.amdgcn.sdot4(i32 {av0}, i32 {bvo}, i32 {}, i1 false)", acc[1]);
                    let _ = writeln!(self.out, "  {n2} = call i32 @llvm.amdgcn.sdot4(i32 {av1}, i32 {bve}, i32 {}, i1 false)", acc[2]);
                    let _ = writeln!(self.out, "  {n3} = call i32 @llvm.amdgcn.sdot4(i32 {av1}, i32 {bvo}, i32 {}, i1 false)", acc[3]);
                    acc = vec![n0, n1, n2, n3];
                } else {
                    let (a0f0, a0f1) = self.emit_half2_or_bf16x2_to_f32(&av0, is_bf16);
                    let (a1f0, a1f1) = self.emit_half2_or_bf16x2_to_f32(&av1, is_bf16);
                    let (bef0, bef1) = self.emit_half2_or_bf16x2_to_f32(&bve, is_bf16);
                    let (bof0, bof1) = self.emit_half2_or_bf16x2_to_f32(&bvo, is_bf16);
                    let mut fma2 = |af0: &str, af1: &str, bf0: &str, bf1: &str, cur: &str| {
                        let m0 = self.next_tmp();
                        let m1 = self.next_tmp();
                        let _ = writeln!(self.out, "  {m0} = call float @llvm.fma.f32(float {af0}, float {bf0}, float {cur})");
                        let _ = writeln!(self.out, "  {m1} = call float @llvm.fma.f32(float {af1}, float {bf1}, float {m0})");
                        m1
                    };
                    let n0 = fma2(&a0f0, &a0f1, &bef0, &bef1, &acc[0]);
                    let n1 = fma2(&a0f0, &a0f1, &bof0, &bof1, &acc[1]);
                    let n2 = fma2(&a1f0, &a1f1, &bef0, &bef1, &acc[2]);
                    let n3 = fma2(&a1f0, &a1f1, &bof0, &bof1, &acc[3]);
                    acc = vec![n0, n1, n2, n3];
                }
            }
        }

        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{done_lbl}:");
        let mut phis = Vec::with_capacity(4);
        for k in 0..4usize {
            let phi = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {phi} = phi {acc_llvm} [ {}, %{hw_lbl} ], [ {}, %{fb_lbl} ]",
                hw_res[k], acc[k]
            );
            phis.push(phi);
        }
        for (k, phi) in phis.iter().enumerate() {
            self.store_reg(dsts[k], phi, acc_ir_ty);
        }
    }

    fn emit_addr_ptr(
        &mut self,
        space: AddressSpace,
        base: &IrOperand,
        offset: i64,
    ) -> (String, &'static str) {
        if space == AddressSpace::Shared {
            let base32 = self.eval_operand(base, IrType::U32);
            let mut off32 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
                t
            } else {
                base32
            };
            let lds_sym = if self.warp_pack64 {
                let stride = warp_pack64_subwarp_lds_stride(self.kernel);
                if stride > 0 {
                    let hw_tid = self.next_tmp();
                    let half = self.next_tmp();
                    let sub_off = self.next_tmp();
                    let shifted = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {hw_tid} = call i32 @llvm.amdgcn.workitem.id.x()"
                    );
                    let _ = writeln!(self.out, "  {half} = lshr i32 {hw_tid}, 5");
                    let _ = writeln!(self.out, "  {sub_off} = mul nuw nsw i32 {half}, {stride}");
                    let _ = writeln!(self.out, "  {shifted} = add i32 {off32}, {sub_off}");
                    off32 = shifted;
                }
                format!("@__amda_lds_{}{WARP_PACK64_SUFFIX}", self.kernel.name)
            } else {
                format!("@__amda_lds_{}", self.kernel.name)
            };
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(3) {lds_sym}, i32 {off32}"
            );
            (ptr, "ptr addrspace(3)")
        } else if space == AddressSpace::Constant && !self.kernel.const_data.is_empty() {
            let base64 = self.eval_operand(base, IrType::U64);
            let off64 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i64 {base64}, {offset}");
                t
            } else {
                base64
            };
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(4) @__amda_const_{}, i64 {off64}",
                self.kernel.name
            );
            (ptr, "ptr addrspace(4)")
        } else if space == AddressSpace::Private && self.kernel.private_bytes > 0 {
            let base32 = self.eval_operand(base, IrType::U32);
            let off32 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
                t
            } else {
                base32
            };
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(5) %__amda_local, i32 {off32}"
            );
            (ptr, "ptr addrspace(5)")
        } else {
            let base64 = self.eval_operand(base, IrType::U64);
            let addr64 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i64 {base64}, {offset}");
                t
            } else {
                base64
            };
            let ptr = self.next_tmp();
            let ptr_ty = match space {
                AddressSpace::Global => "ptr addrspace(1)",
                AddressSpace::Constant => "ptr addrspace(4)",
                AddressSpace::Private => "ptr addrspace(5)",
                _ => "ptr",
            };
            let _ = writeln!(self.out, "  {ptr} = inttoptr i64 {addr64} to {ptr_ty}");
            (ptr, ptr_ty)
        }
    }

    fn emit_cvt(&mut self, dst_ty: IrType, src_ty: IrType, val: &str) -> String {
        if dst_ty == src_ty {
            return val.to_owned();
        }
        let st = src_ty.llvm_ty();
        let dt = dst_ty.llvm_ty();
        if st == dt {
            return val.to_owned();
        }
        let res = self.next_tmp();
        if !src_ty.is_float_ty() && dst_ty.is_float_ty() {
            let op = if src_ty.is_signed_int_ty() {
                "sitofp"
            } else {
                "uitofp"
            };
            let _ = writeln!(self.out, "  {res} = {op} {st} {val} to {dt}");
            return res;
        }
        if src_ty.is_float_ty() && !dst_ty.is_float_ty() && dst_ty != IrType::Pred {
            let op = if dst_ty.is_signed_int_ty() {
                "fptosi"
            } else {
                "fptoui"
            };
            let _ = writeln!(self.out, "  {res} = {op} {st} {val} to {dt}");
            return res;
        }
        if src_ty.is_float_ty() && dst_ty.is_float_ty() {
            if matches!((src_ty, dst_ty), (IrType::F16, IrType::Bf16) | (IrType::Bf16, IrType::F16)) {
                let flt = self.next_tmp();
                let _ = writeln!(self.out, "  {flt} = fpext {st} {val} to float");
                let _ = writeln!(self.out, "  {res} = fptrunc float {flt} to {dt}");
                return res;
            }
            let op = if src_ty.byte_size() < dst_ty.byte_size() {
                "fpext"
            } else {
                "fptrunc"
            };
            let _ = writeln!(self.out, "  {res} = {op} {st} {val} to {dt}");
            return res;
        }
        self.coerce_val(val, src_ty, dst_ty)
    }

    fn emit_custom_op(&mut self, custom: &LlvmCustomOp) {
        match custom {
            LlvmCustomOp::Clz { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call {lt} @llvm.ctlz.{lt}({lt} {s}, i1 false)"
                );
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::Popc { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {res} = call {lt} @llvm.ctpop.{lt}({lt} {s})");
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::Brev { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call {lt} @llvm.bitreverse.{lt}({lt} {s})"
                );
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::F16x2 {
                op,
                sat,
                dst,
                a,
                b,
                c,
            } => {
                let ai = self.eval_operand(a, IrType::U32);
                let av = self.next_tmp();
                let _ = writeln!(self.out, "  {av} = bitcast i32 {ai} to <2 x half>");
                let bv = b.as_ref().map(|bop| {
                    let bi = self.eval_operand(bop, IrType::U32);
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "  {t} = bitcast i32 {bi} to <2 x half>");
                    t
                });
                let cv = c.as_ref().map(|cop| {
                    let ci = self.eval_operand(cop, IrType::U32);
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "  {t} = bitcast i32 {ci} to <2 x half>");
                    t
                });
                let mut rv = self.next_tmp();
                match op {
                    F16x2Op::Neg => {
                        let _ = writeln!(self.out, "  {rv} = fneg <2 x half> {av}");
                    }
                    F16x2Op::Abs => {
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.fabs.v2f16(<2 x half> {av})"
                        );
                    }
                    F16x2Op::Add => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fadd <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Sub => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fsub <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Mul => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fmul <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Min => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.minnum.v2f16(<2 x half> {av}, <2 x half> {b_str})"
                        );
                    }
                    F16x2Op::Max => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.maxnum.v2f16(<2 x half> {av}, <2 x half> {b_str})"
                        );
                    }
                    F16x2Op::Fma => {
                        let b_str = bv.as_deref().unwrap();
                        let c_str = cv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.fma.v2f16(<2 x half> {av}, <2 x half> {b_str}, <2 x half> {c_str})"
                        );
                    }
                }
                if *sat {
                    let lo = self.next_tmp();
                    let hi = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {lo} = call <2 x half> @llvm.maxnum.v2f16(<2 x half> {rv}, <2 x half> <half 0.0, half 0.0>)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {hi} = call <2 x half> @llvm.minnum.v2f16(<2 x half> {lo}, <2 x half> <half 1.0, half 1.0>)"
                    );
                    rv = hi;
                }
                let out_i32 = self.next_tmp();
                let _ = writeln!(self.out, "  {out_i32} = bitcast <2 x half> {rv} to i32");
                self.store_reg(*dst, &out_i32, IrType::U32);
            }
            LlvmCustomOp::CvtRound {
                dst,
                dst_ty,
                src_ty,
                src,
                round_int,
                sat,
            } => {
                let mut cur_val = self.eval_operand(src, *src_ty);
                let mut cur_ty = *src_ty;
                if cur_ty.is_float_ty() {
                    if let Some(rm) = round_int {
                        let work_ty = if cur_ty == IrType::F64 {
                            IrType::F64
                        } else {
                            IrType::F32
                        };
                        let w_val = self.emit_cvt(work_ty, cur_ty, &cur_val);
                        let wt = work_ty.llvm_ty();
                        let intr = match (rm, work_ty == IrType::F64) {
                            (FloatRoundIntMode::Rni, false) => "@llvm.rint.f32",
                            (FloatRoundIntMode::Rni, true) => "@llvm.rint.f64",
                            (FloatRoundIntMode::Rzi, false) => "@llvm.trunc.f32",
                            (FloatRoundIntMode::Rzi, true) => "@llvm.trunc.f64",
                            (FloatRoundIntMode::Rmi, false) => "@llvm.floor.f32",
                            (FloatRoundIntMode::Rmi, true) => "@llvm.floor.f64",
                            (FloatRoundIntMode::Rpi, false) => "@llvm.ceil.f32",
                            (FloatRoundIntMode::Rpi, true) => "@llvm.ceil.f64",
                        };
                        let rnd = self.next_tmp();
                        let _ = writeln!(self.out, "  {rnd} = call {wt} {intr}({wt} {w_val})");
                        cur_val = rnd;
                        cur_ty = work_ty;
                    }
                }
                if *sat && dst_ty.is_float_ty() {
                    let f32_v = self.emit_cvt(IrType::F32, cur_ty, &cur_val);
                    let c0 = self.next_tmp();
                    let c1 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {c0} = call float @llvm.maxnum.f32(float {f32_v}, float 0.0)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {c1} = call float @llvm.minnum.f32(float {c0}, float 1.0)"
                    );
                    cur_val = c1;
                    cur_ty = IrType::F32;
                } else if *sat && !dst_ty.is_float_ty() && !cur_ty.is_float_ty() {
                    let (lo_lim, hi_lim): (Option<i64>, Option<u64>) = match dst_ty {
                        IrType::I8 => (Some(-128), Some(127)),
                        IrType::U8 => (Some(0), Some(255)),
                        IrType::I16 => (Some(-32768), Some(32767)),
                        IrType::U16 => (Some(0), Some(65535)),
                        IrType::I32 => (Some(i64::from(i32::MIN)), Some(i32::MAX as u64)),
                        IrType::U32 => (Some(0), Some(u64::from(u32::MAX))),
                        _ => (None, None),
                    };
                    if let (Some(lo_v), Some(hi_v)) = (lo_lim, hi_lim) {
                        let wide_ty = if cur_ty.is_signed_int_ty() {
                            IrType::I64
                        } else {
                            IrType::U64
                        };
                        let wv = self.emit_cvt(wide_ty, cur_ty, &cur_val);
                        if wide_ty == IrType::I64 {
                            let c0 = self.next_tmp();
                            let p0 = self.next_tmp();
                            let _ = writeln!(self.out, "  {p0} = icmp sgt i64 {wv}, {lo_v}");
                            let _ = writeln!(
                                self.out,
                                "  {c0} = select i1 {p0}, i64 {wv}, i64 {lo_v}"
                            );
                            cur_val = if hi_v <= i64::MAX as u64 {
                                let p1 = self.next_tmp();
                                let c1 = self.next_tmp();
                                let hv = hi_v as i64;
                                let _ = writeln!(self.out, "  {p1} = icmp slt i64 {c0}, {hv}");
                                let _ = writeln!(
                                    self.out,
                                    "  {c1} = select i1 {p1}, i64 {c0}, i64 {hv}"
                                );
                                c1
                            } else {
                                c0
                            };
                        } else {
                            let p1 = self.next_tmp();
                            let c1 = self.next_tmp();
                            let _ = writeln!(self.out, "  {p1} = icmp ult i64 {wv}, {hi_v}");
                            let _ = writeln!(
                                self.out,
                                "  {c1} = select i1 {p1}, i64 {wv}, i64 {hi_v}"
                            );
                            cur_val = c1;
                        }
                        cur_ty = wide_ty;
                    }
                }
                let conv = self.emit_cvt(*dst_ty, cur_ty, &cur_val);
                self.store_reg(*dst, &conv, *dst_ty);
            }
            LlvmCustomOp::ReadCycleCounter { dst, .. } => {
                let c64 = self.next_tmp();
                let _ = writeln!(self.out, "  {c64} = call i64 @llvm.readcyclecounter()");
                self.store_reg(*dst, &c64, IrType::U64);
            }
            LlvmCustomOp::VolatileLoad {
                dst,
                ty,
                space,
                base,
                offset,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = load volatile {lt}, {ptr_ty_str} {ptr_val}, align {align}"
                );
                self.store_reg(*dst, &res, *ty);
            }
            LlvmCustomOp::VolatileStore {
                ty,
                space,
                base,
                offset,
                src,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let val = self.eval_operand(src, *ty);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let _ = writeln!(
                    self.out,
                    "  store volatile {lt} {val}, {ptr_ty_str} {ptr_val}, align {align}"
                );
            }
        }
    }
}

impl IrType {
    const fn is_float_ty(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }
}

fn zero_literal(ty: IrType) -> String {
    match ty {
        IrType::F16 | IrType::Bf16 | IrType::F32 | IrType::F64 => "0.0".to_owned(),
        IrType::Pred => "false".to_owned(),
        _ => "0".to_owned(),
    }
}

fn format_llvm_f32(v: f32) -> String {
    let bits64 = f64::from(v).to_bits();
    format!("0x{bits64:016X}")
}

fn format_llvm_f64(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

fn emit_llvm_math_helpers(out: &mut String) {
    let _ = writeln!(out, "define internal float @__amda_rsqrt_f32(float %x) #1 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %s = call float @llvm.sqrt.f32(float %x)");
    let _ = writeln!(out, "  %r = fdiv float 1.0, %s");
    let _ = writeln!(out, "  ret float %r");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let log2_e = format_llvm_f32(std::f32::consts::LOG2_E);
    let two = format_llvm_f32(2.0);
    let twenty = format_llvm_f32(20.0);
    let neg_one = format_llvm_f32(-1.0);
    let _ = writeln!(out, "define internal float @__amda_tanh_f32(float %x) #1 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %abs_x = call float @llvm.fabs.f32(float %x)");
    let _ = writeln!(out, "  %sat = fcmp oge float %abs_x, {twenty}");
    let _ = writeln!(out, "  %is_neg = fcmp olt float %x, 0.0");
    let _ = writeln!(out, "  %sat_val = select i1 %is_neg, float {neg_one}, float 1.0");
    let _ = writeln!(out, "  %two = fmul float %x, {two}");
    let _ = writeln!(out, "  %k = fmul float %two, {log2_e}");
    let _ = writeln!(out, "  %e = call float @llvm.exp2.f32(float %k)");
    let _ = writeln!(out, "  %num = fsub float %e, 1.0");
    let _ = writeln!(out, "  %den = fadd float %e, 1.0");
    let _ = writeln!(out, "  %raw = fdiv float %num, %den");
    let _ = writeln!(out, "  %r = select i1 %sat, float %sat_val, float %raw");
    let _ = writeln!(out, "  ret float %r");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let _ = writeln!(out, "define internal i32 @__amda_prmt_b32(i32 %a, i32 %b, i32 %sel) #1 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %a64 = zext i32 %a to i64");
    let _ = writeln!(out, "  %b64 = zext i32 %b to i64");
    let _ = writeln!(out, "  %bhi = shl i64 %b64, 32");
    let _ = writeln!(out, "  %ab = or i64 %a64, %bhi");
    for lane in 0..4 {
        let shift = lane * 4;
        let _ = writeln!(out, "  %shs{lane} = lshr i32 %sel, {shift}");
        let _ = writeln!(out, "  %nib{lane} = and i32 %shs{lane}, 15");
        let _ = writeln!(out, "  %idx{lane} = and i32 %nib{lane}, 7");
        let _ = writeln!(out, "  %bs{lane} = shl i32 %idx{lane}, 3");
        let _ = writeln!(out, "  %bs64_{lane} = zext i32 %bs{lane} to i64");
        let _ = writeln!(out, "  %ex{lane} = lshr i64 %ab, %bs64_{lane}");
        let _ = writeln!(out, "  %ex32_{lane} = trunc i64 %ex{lane} to i32");
        let _ = writeln!(out, "  %raw{lane} = and i32 %ex32_{lane}, 255");
        let _ = writeln!(out, "  %b8_{lane} = trunc i32 %raw{lane} to i8");
        let _ = writeln!(out, "  %sxt{lane} = sext i8 %b8_{lane} to i32");
        let _ = writeln!(out, "  %sar{lane} = ashr i32 %sxt{lane}, 7");
        let _ = writeln!(out, "  %sgnfill{lane} = and i32 %sar{lane}, 255");
        let _ = writeln!(out, "  %sflag{lane} = and i32 %nib{lane}, 8");
        let _ = writeln!(out, "  %iss{lane} = icmp ne i32 %sflag{lane}, 0");
        let _ = writeln!(out, "  %pick{lane} = select i1 %iss{lane}, i32 %sgnfill{lane}, i32 %raw{lane}");
        let osh = lane * 8;
        let _ = writeln!(out, "  %part{lane} = shl i32 %pick{lane}, {osh}");
    }
    let _ = writeln!(out, "  %p01 = or i32 %part0, %part1");
    let _ = writeln!(out, "  %p23 = or i32 %part2, %part3");
    let _ = writeln!(out, "  %out = or i32 %p01, %p23");
    let _ = writeln!(out, "  ret i32 %out");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "define internal i32 @__amda_dp4a(i32 %a, i32 %b, i32 %c, i1 %a_sgn, i1 %b_sgn) #1 {{"
    );
    let _ = writeln!(out, "entry:");
    let mut acc = "%c".to_owned();
    for lane in 0..4 {
        let sh = lane * 8;
        let _ = writeln!(out, "  %sa{lane} = lshr i32 %a, {sh}");
        let _ = writeln!(out, "  %ba{lane} = trunc i32 %sa{lane} to i8");
        let _ = writeln!(out, "  %asxt{lane} = sext i8 %ba{lane} to i32");
        let _ = writeln!(out, "  %azxt{lane} = zext i8 %ba{lane} to i32");
        let _ = writeln!(out, "  %va{lane} = select i1 %a_sgn, i32 %asxt{lane}, i32 %azxt{lane}");

        let _ = writeln!(out, "  %sb{lane} = lshr i32 %b, {sh}");
        let _ = writeln!(out, "  %bb{lane} = trunc i32 %sb{lane} to i8");
        let _ = writeln!(out, "  %bsxt{lane} = sext i8 %bb{lane} to i32");
        let _ = writeln!(out, "  %bzxt{lane} = zext i8 %bb{lane} to i32");
        let _ = writeln!(out, "  %vb{lane} = select i1 %b_sgn, i32 %bsxt{lane}, i32 %bzxt{lane}");

        let _ = writeln!(out, "  %prod{lane} = mul i32 %va{lane}, %vb{lane}");
        let next_acc = format!("%acc{lane}");
        let _ = writeln!(out, "  {next_acc} = add i32 {acc}, %prod{lane}");
        acc = next_acc;
    }
    let _ = writeln!(out, "  ret i32 {acc}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
}

/// How `dp4a` is lowered for a given target and operand signedness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dot4Lowering {
    /// `v_dot4(c)_i32_i8` via `llvm.amdgcn.sdot4` (both operands signed).
    Sdot4,
    /// `v_dot4_u32_u8` via `llvm.amdgcn.udot4` (both operands unsigned).
    Udot4,
    /// `v_dot4_i32_iu8` via `llvm.amdgcn.sudot4` (RDNA3/4, any signedness mix).
    Sudot4,
    /// Scalar shift/extend/multiply helper.
    Emulate,
}

fn dot4_lowering(target: IsaTarget, a_signed: bool, b_signed: bool) -> Dot4Lowering {
    if std::env::var("AMDA_DISABLE_HW_DOT4").as_deref() == Ok("1") {
        return Dot4Lowering::Emulate;
    }
    match target {
        IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => Dot4Lowering::Sudot4,
        IsaTarget::Gfx908
        | IsaTarget::Gfx90a
        | IsaTarget::Gfx942
        | IsaTarget::Gfx950
        | IsaTarget::Gfx1030 => {
            match (a_signed, b_signed) {
                (true, true) => Dot4Lowering::Sdot4,
                (false, false) => Dot4Lowering::Udot4,
                _ => Dot4Lowering::Emulate,
            }
        }
    }
}

const fn const_u32_operand(op: &IrOperand) -> Option<u32> {
    match op {
        IrOperand::ImmU64(v) => Some(*v as u32),
        IrOperand::ImmI64(v) => Some(*v as u32),
        _ => None,
    }
}

/// Converts a constant PTX `prmt.b32` 16-bit selector into an AMDGPU `v_perm_b32` 32-bit selector
/// when every nibble is either a direct byte select (`0..=7`) or odd-byte sign-fill (`9, 11, 13, 15`).
fn try_ptx_prmt_to_amd_perm(sel: &IrOperand) -> Option<u32> {
    if std::env::var("AMDA_DISABLE_HW_PERM").as_deref() == Ok("1") {
        return None;
    }
    let ptx_sel = const_u32_operand(sel)?;
    let mut out = 0u32;
    for i in 0..4 {
        let nib = (ptx_sel >> (i * 4)) & 0x0f;
        let perm_byte = if nib < 8 {
            nib
        } else if (nib & 1) == 1 {
            // `v_perm_b32` codes 8..=11 sign-extend bit 7 of bytes 1, 3, 5, 7 respectively.
            0x08 + ((nib - 8) >> 1)
        } else {
            return None;
        };
        out |= perm_byte << (i * 8);
    }
    Some(out)
}

/// Identifies 64-bit global pointer parameters on `kernel` that are provably never stored to,
/// mutated via atomics, or escaped in memory.
pub fn detect_readonly_global_ptr_params(kernel: &IrKernel) -> Vec<bool> {
    let n_params = kernel.params.len();
    if n_params == 0 || !kernel.params.iter().any(|p| p.is_global_ptr) {
        return vec![false; n_params];
    }
    if n_params <= 63 {
        const UNKNOWN_BIT: u64 = 1u64 << 63;
        enum RegOriginTable {
            Flat(Vec<u64>),
            Sparse(HashMap<u32, u64>),
        }
        impl RegOriginTable {
            fn get(&self, reg: u32) -> u64 {
                match self {
                    Self::Flat(v) => v.get(reg as usize).copied().unwrap_or(0),
                    Self::Sparse(m) => m.get(&reg).copied().unwrap_or(0),
                }
            }
            fn or_insert(&mut self, reg: u32, bits: u64) -> bool {
                match self {
                    Self::Flat(v) => {
                        let slot = &mut v[reg as usize];
                        let next = *slot | bits;
                        let diff = next != *slot;
                        *slot = next;
                        diff
                    }
                    Self::Sparse(m) => {
                        let slot = m.entry(reg).or_insert(0);
                        let next = *slot | bits;
                        let diff = next != *slot;
                        *slot = next;
                        diff
                    }
                }
            }
        }
        let mut max_reg = 0u32;
        for inst in &kernel.insts {
            let dst = match &inst.op {
                IrOp::LoadParam { dst, .. }
                | IrOp::Mov { dst, .. }
                | IrOp::CvtaToGlobal { dst, .. }
                | IrOp::Cvt { dst, .. }
                | IrOp::UnaryMath { dst, .. }
                | IrOp::Bin { dst, .. }
                | IrOp::Mad { dst, .. }
                | IrOp::Selp { dst, .. } => *dst,
                IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => *dst,
                _ => continue,
            };
            max_reg = max_reg.max(dst);
        }
        let mut origins = if max_reg < 65_536 {
            RegOriginTable::Flat(vec![0u64; max_reg as usize + 1])
        } else {
            RegOriginTable::Sparse(HashMap::new())
        };
        let op_mask = |op: &IrOperand, table: &RegOriginTable| -> u64 {
            match op {
                IrOperand::Param(idx) if (*idx as usize) < n_params => 1u64 << *idx,
                IrOperand::Reg(r) => table.get(*r),
                _ => 0,
            }
        };

        for _ in 0..4 {
            let mut changed = false;
            for inst in &kernel.insts {
                let (dst, merged) = match &inst.op {
                    IrOp::LoadParam { dst, param_idx, .. } => {
                        let bit = if (*param_idx as usize) < n_params {
                            1u64 << *param_idx
                        } else {
                            0
                        };
                        (*dst, bit)
                    }
                    IrOp::Mov { dst, src, .. }
                    | IrOp::CvtaToGlobal { dst, src }
                    | IrOp::Cvt { dst, src, .. }
                    | IrOp::UnaryMath { dst, src, .. } => (*dst, op_mask(src, &origins)),
                    IrOp::Bin { dst, lhs, rhs, .. } => {
                        (*dst, op_mask(lhs, &origins) | op_mask(rhs, &origins))
                    }
                    IrOp::Mad { dst, a, b, c, .. } => (
                        *dst,
                        op_mask(a, &origins) | op_mask(b, &origins) | op_mask(c, &origins),
                    ),
                    IrOp::Selp { dst, a, b, .. } => {
                        (*dst, op_mask(a, &origins) | op_mask(b, &origins))
                    }
                    IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => (*dst, UNKNOWN_BIT),
                    _ => continue,
                };
                if merged != 0 && origins.or_insert(dst, merged) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut written_mask = 0u64;
        for inst in &kernel.insts {
            let base = match &inst.op {
                IrOp::Store {
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                }
                | IrOp::Atomic {
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                } => base,
                _ => continue,
            };
            let src_mask = op_mask(base, &origins);
            if src_mask == 0 || (src_mask & UNKNOWN_BIT) != 0 {
                return vec![false; n_params];
            }
            written_mask |= src_mask;
        }

        return (0..n_params)
            .map(|i| kernel.params[i].is_global_ptr && (written_mask & (1u64 << i)) == 0)
            .collect();
    }

    const UNKNOWN_ORIGIN: u32 = u32::MAX;
    let mut origins: HashMap<u32, HashSet<u32>> = HashMap::new();
    let op_origins = |op: &IrOperand, map: &HashMap<u32, HashSet<u32>>| -> HashSet<u32> {
        let mut s = HashSet::new();
        match op {
            IrOperand::Param(idx) => {
                s.insert(*idx);
            }
            IrOperand::Reg(r) => {
                if let Some(existing) = map.get(r) {
                    s.extend(existing.iter().copied());
                }
            }
            _ => {}
        }
        s
    };

    for _ in 0..4 {
        let mut changed = false;
        for inst in &kernel.insts {
            let (dst, merged) = match &inst.op {
                IrOp::LoadParam { dst, param_idx, .. } => {
                    let mut s = HashSet::new();
                    s.insert(*param_idx);
                    (*dst, s)
                }
                IrOp::Mov { dst, src, .. }
                | IrOp::CvtaToGlobal { dst, src }
                | IrOp::Cvt { dst, src, .. }
                | IrOp::UnaryMath { dst, src, .. } => (*dst, op_origins(src, &origins)),
                IrOp::Bin { dst, lhs, rhs, .. } => {
                    let mut s = op_origins(lhs, &origins);
                    s.extend(op_origins(rhs, &origins));
                    (*dst, s)
                }
                IrOp::Mad { dst, a, b, c, .. } => {
                    let mut s = op_origins(a, &origins);
                    s.extend(op_origins(b, &origins));
                    s.extend(op_origins(c, &origins));
                    (*dst, s)
                }
                IrOp::Selp { dst, a, b, .. } => {
                    let mut s = op_origins(a, &origins);
                    s.extend(op_origins(b, &origins));
                    (*dst, s)
                }
                IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => {
                    let mut s = HashSet::new();
                    s.insert(UNKNOWN_ORIGIN);
                    (*dst, s)
                }
                _ => continue,
            };
            if !merged.is_empty() {
                let entry = origins.entry(dst).or_default();
                let prev_len = entry.len();
                entry.extend(merged);
                if entry.len() != prev_len {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut written = vec![false; n_params];
    for inst in &kernel.insts {
        let base = match &inst.op {
            IrOp::Store {
                space: AddressSpace::Global | AddressSpace::Generic,
                base,
                ..
            }
            | IrOp::Atomic {
                space: AddressSpace::Global | AddressSpace::Generic,
                base,
                ..
            } => base,
            _ => continue,
        };
        let src_set = op_origins(base, &origins);
        if src_set.is_empty() || src_set.contains(&UNKNOWN_ORIGIN) {
            return vec![false; n_params];
        }
        for idx in src_set {
            if let Some(slot) = written.get_mut(idx as usize) {
                *slot = true;
            }
        }
    }

    kernel
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| p.is_global_ptr && !written[i])
        .collect()
}

fn emit_llvm_kernel_with_attr(
    out: &mut String,
    kernel: &IrKernel,
    target: IsaTarget,
    attr_idx: usize,
    warp_pack64: bool,
    bf16_abi: Bf16OperandAbi,
) {
    let subwarp_stride = warp_pack64_subwarp_lds_stride(kernel);
    if subwarp_stride > 0 {
        if warp_pack64 {
            let _ = writeln!(
                out,
                "@__amda_lds_{}{WARP_PACK64_SUFFIX} = internal addrspace(3) global [{} x i8] undef, align 16",
                kernel.name,
                subwarp_stride * 2
            );
        } else {
            let lds_bytes = kernel.shared_bytes.max(1);
            let _ = writeln!(
                out,
                "@__amda_lds_{} = internal addrspace(3) global [{} x i8] undef, align 16",
                kernel.name, lds_bytes
            );
        }
    }

    if !warp_pack64 && !kernel.const_data.is_empty() {
        let _ = write!(
            out,
            "@__amda_const_{} = internal addrspace(4) constant [{} x i8] [",
            kernel.name,
            kernel.const_data.len()
        );
        for (idx, b) in kernel.const_data.iter().enumerate() {
            if idx > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "i8 {b}");
        }
        let _ = writeln!(out, "], align 16");
    }

    let readonly_params = detect_readonly_global_ptr_params(kernel);
    let emitted_name = if warp_pack64 {
        format!("{}{WARP_PACK64_SUFFIX}", kernel.name)
    } else {
        kernel.name.clone()
    };
    let _ = write!(out, "define amdgpu_kernel void @{emitted_name}(");
    for (idx, p) in kernel.params.iter().enumerate() {
        if idx > 0 {
            let _ = write!(out, ", ");
        }
        if p.is_global_ptr {
            if readonly_params.get(idx).copied().unwrap_or(false) {
                let _ = write!(out, "ptr addrspace(1) readonly %arg_{}", p.name);
            } else {
                let _ = write!(out, "ptr addrspace(1) %arg_{}", p.name);
            }
        } else if p.size > p.ty.byte_size() {
            let align = p.align.max(1);
            let _ = write!(
                out,
                "ptr addrspace(4) byref([{} x i8]) align {align} %arg_{}",
                p.size, p.name
            );
        } else {
            let _ = write!(out, "{} %arg_{}", p.ty.llvm_ty(), p.name);
        }
    }
    let _ = writeln!(out, ") #{attr_idx} {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(
        out,
        "  ; wave_mode = {:?}, kernarg_bytes = {}, shared_bytes = {}, private_bytes = {}",
        kernel.wave_mode, kernel.metadata.kernarg_segment_size, kernel.shared_bytes, kernel.private_bytes
    );

    if kernel.private_bytes > 0 {
        let _ = writeln!(
            out,
            "  %__amda_local = alloca [{} x i8], align 16, addrspace(5)",
            kernel.private_bytes
        );
    }

    // Spill any scalar/pointer parameter accessed at a non-zero byte offset into `addrspace(5)`
    // (`byref([N x i8])` aggregate parameters are already `ptr addrspace(4)` in kernarg space).
    let mut needs_param_slot = vec![false; kernel.params.len()];
    for inst in &kernel.insts {
        if let IrOp::LoadParam {
            param_idx, offset, ..
        } = &inst.op
        {
            if *offset > 0 {
                if let Some(p) = kernel.params.get(*param_idx as usize) {
                    if p.size <= p.ty.byte_size() {
                        needs_param_slot[*param_idx as usize] = true;
                    }
                }
            }
        }
    }
    for (idx, p) in kernel.params.iter().enumerate() {
        if !needs_param_slot[idx] {
            continue;
        }
        if p.is_global_ptr {
            let _ = writeln!(
                out,
                "  %param_slot_{idx} = alloca i64, align 8, addrspace(5)"
            );
            let _ = writeln!(
                out,
                "  %param_i64_{idx} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                p.name
            );
            let _ = writeln!(
                out,
                "  store i64 %param_i64_{idx}, ptr addrspace(5) %param_slot_{idx}, align 8"
            );
        } else {
            let lt = p.ty.llvm_ty();
            let align = p.ty.byte_size().max(1);
            let _ = writeln!(
                out,
                "  %param_slot_{idx} = alloca {lt}, align {align}, addrspace(5)"
            );
            let _ = writeln!(
                out,
                "  store {lt} %arg_{}, ptr addrspace(5) %param_slot_{idx}, align {align}",
                p.name
            );
        }
    }

    // Emit addrspace(5) allocas for all virtual IR registers (promoted to SSA by LLVM mem2reg)
    for (idx, &ty) in kernel.reg_types.iter().enumerate() {
        let align = ty.byte_size().max(1);
        let lt = ty.llvm_ty();
        let slot = LlvmEmitter::reg_slot(idx as u32);
        let z = zero_literal(ty);
        let _ = writeln!(out, "  {slot} = alloca {lt}, align {align}, addrspace(5)");
        let _ = writeln!(out, "  store {lt} {z}, ptr addrspace(5) {slot}, align {align}");
    }

    let span_by_start: HashMap<u32, &LlvmSpan> =
        kernel.llvm_spans.iter().map(|s| (s.start_pc, s)).collect();
    let mut emitter = LlvmEmitter::new(out, kernel, target, warp_pack64, bf16_abi);
    let mut pc = 0usize;
    while pc < kernel.insts.len() {
        if let Some(span) = span_by_start.get(&(pc as u32)) {
            emitter.ensure_open_block();
            emitter.emit_custom_op(&span.op);
            pc = (span.end_pc as usize) + 1;
        } else {
            emitter.emit_inst(&kernel.insts[pc]);
            pc += 1;
        }
    }
    if !emitter.block_terminated {
        let _ = writeln!(emitter.out, "  ret void");
    }

    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
}

/// Validates emitted LLVM IR for structural & SSA invariants:
/// - `amdgcn-amd-amdhsa` triple and `amdgpu_kernel` definitions
/// - `addrspace(5)` on all `alloca` instructions
/// - Basic block terminators with no unreachable instructions between terminator and next label
/// - Every branch target label defined within the same function
/// - Unique SSA `%name =` definitions per function
pub fn validate_llvm_ir(llvm_ir: &str) -> Result<(), String> {
    if !llvm_ir.contains("target triple = \"amdgcn-amd-amdhsa\"") {
        return Err("missing target triple amdgcn-amd-amdhsa".to_owned());
    }

    let mut in_fn = false;
    let mut fn_name = String::new();
    let mut fn_count = 0usize;
    let mut defined_labels: HashSet<String> = HashSet::new();
    let mut used_labels: Vec<String> = Vec::new();
    let mut defined_ssa: HashSet<String> = HashSet::new();
    let mut need_terminator = false;
    let mut expect_label = false;

    for (line_no, raw) in llvm_ir.lines().enumerate() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("define ") {
            let is_internal = line.starts_with("define internal ");
            if !is_internal && !line.contains("amdgpu_kernel") {
                return Err(format!("line {}: kernel missing amdgpu_kernel calling conv", line_no + 1));
            }
            in_fn = true;
            if !is_internal {
                fn_count += 1;
            }
            fn_name = line.to_owned();
            defined_labels.clear();
            used_labels.clear();
            defined_ssa.clear();
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if !in_fn {
            continue;
        }
        if line == "}" {
            if need_terminator {
                return Err(format!("function '{fn_name}' ends without basic block terminator"));
            }
            for target_lbl in &used_labels {
                if !defined_labels.contains(target_lbl) {
                    return Err(format!(
                        "function '{fn_name}' branches to undefined label '%{target_lbl}'"
                    ));
                }
            }
            in_fn = false;
            continue;
        }

        if line.ends_with(':') {
            if need_terminator {
                return Err(format!(
                    "line {}: label '{line}' follows non-terminated basic block",
                    line_no + 1
                ));
            }
            let lbl = line.trim_end_matches(':').to_owned();
            if !defined_labels.insert(lbl.clone()) {
                return Err(format!(
                    "line {}: duplicate label '{lbl}' in {fn_name}",
                    line_no + 1
                ));
            }
            need_terminator = false;
            expect_label = false;
            continue;
        }

        if expect_label {
            return Err(format!(
                "line {}: instruction after terminator without basic block label: {line}",
                line_no + 1
            ));
        }

        if line.contains(" = alloca ") && !line.contains("addrspace(5)") {
            return Err(format!(
                "line {}: alloca missing addrspace(5): {line}",
                line_no + 1
            ));
        }

        if let Some(eq_pos) = line.find(" = ") {
            let lhs = line[..eq_pos].trim();
            if lhs.starts_with('%') && !defined_ssa.insert(lhs.to_owned()) {
                return Err(format!(
                    "line {}: duplicate SSA definition '{lhs}' in {fn_name}",
                    line_no + 1
                ));
            }
        }

        if let Some(rest) = line.strip_prefix("br label %") {
            let target: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                .collect();
            used_labels.push(target);
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("br i1 ") {
            for part in line.split(',') {
                let trimmed = part.trim();
                if let Some(rest) = trimmed.strip_prefix("label %") {
                    let lbl: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                        .collect();
                    used_labels.push(lbl);
                }
            }
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("switch ") {
            for part in line.split("label %").skip(1) {
                let lbl: String = part
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                    .collect();
                if !lbl.is_empty() {
                    used_labels.push(lbl);
                }
            }
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("ret ") || line == "unreachable" {
            need_terminator = false;
            expect_label = true;
            continue;
        }

        need_terminator = true;
    }

    if fn_count == 0 {
        return Err("LLVM IR contained no amdgpu_kernel definitions".to_owned());
    }
    if in_fn {
        return Err("unclosed LLVM function body".to_owned());
    }
    Ok(())
}

fn sanitize_llvm_ident(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ============================================================================
// Binary Serialization for `.amda.ir` HSACO Section
// ============================================================================

impl IrModule {
    /// Serializes this [`IrModule`] into a compact deterministic byte stream.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::default();
        w.bytes(&IR_BINARY_MAGIC);
        w.str(self.target.as_str());
        w.u32(self.kernels.len() as u32);
        for k in &self.kernels {
            write_kernel(&mut w, k);
        }
        w.buf
    }

    /// Deserializes an [`IrModule`] previously produced by [`IrModule::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CompileError> {
        let mut r = BinReader::new(bytes);
        let magic = r.exact(8)?;
        if magic != IR_BINARY_MAGIC {
            return Err(CompileError::InvalidIrPayload(
                "invalid AMDA IR binary magic".to_owned(),
            ));
        }
        let target_str = r.str()?;
        let target = IsaTarget::from_str(&target_str)
            .map_err(|_| CompileError::InvalidIrPayload(format!("unknown ISA '{target_str}'")))?;
        let k_count = r.u32()? as usize;
        let mut kernels = Vec::with_capacity(k_count.min(256));
        for _ in 0..k_count {
            kernels.push(read_kernel(&mut r, target)?);
        }
        Ok(Self { target, kernels })
    }
}

fn write_kernel(w: &mut BinWriter, k: &IrKernel) {
    w.str(&k.name);
    w.u32(k.shared_bytes);
    w.u32(k.private_bytes);
    w.u8(k.wave_mode as u8);
    w.u32(k.metadata.max_flat_workgroup_size);

    w.u32(k.params.len() as u32);
    for p in &k.params {
        w.str(&p.name);
        w.u8(p.ty as u8);
        w.u32(p.offset);
        w.u32(p.size);
        w.u32(p.align);
        w.u8(u8::from(p.is_global_ptr));
    }

    w.u32(k.reg_types.len() as u32);
    for rt in &k.reg_types {
        w.u8(*rt as u8);
    }

    w.u32(k.insts.len() as u32);
    for inst in &k.insts {
        match inst.pred {
            Some(pg) => {
                w.u8(1);
                w.u32(pg.reg);
                w.u8(u8::from(pg.negated));
            }
            None => w.u8(0),
        }
        write_op(w, &inst.op);
    }

    w.u32(k.const_data.len() as u32);
    w.bytes(&k.const_data);

    w.u32(k.llvm_spans.len() as u32);
    for sp in &k.llvm_spans {
        w.u32(sp.start_pc);
        w.u32(sp.end_pc);
        write_custom_op(w, &sp.op);
    }
}

fn read_kernel(r: &mut BinReader<'_>, target: IsaTarget) -> Result<IrKernel, CompileError> {
    let name = r.str()?;
    let shared_bytes = r.u32()?;
    let private_bytes = r.u32()?;
    let wave_mode = WaveMode::from_tag(r.u8()?)?;
    let max_flat_workgroup_size = r.u32()?;

    let p_count = r.u32()? as usize;
    let mut params = Vec::with_capacity(p_count.min(256));
    let mut arg_metas = Vec::with_capacity(p_count.min(256));
    let mut max_end = 0u32;

    for _ in 0..p_count {
        let pname = r.str()?;
        let ty = IrType::from_tag(r.u8()?)?;
        let offset = r.u32()?;
        let size = r.u32()?;
        let align = r.u32()?;
        let is_global_ptr = r.u8()? != 0;
        max_end = max_end.max(offset.saturating_add(size));
        arg_metas.push(KernelArgMetadata {
            name: pname.clone(),
            offset,
            size,
            value_kind: if is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        params.push(IrParam {
            name: pname,
            ty,
            offset,
            size,
            align,
            is_global_ptr,
        });
    }

    let r_count = r.u32()? as usize;
    let mut reg_types = Vec::with_capacity(r_count.min(4096));
    for _ in 0..r_count {
        reg_types.push(IrType::from_tag(r.u8()?)?);
    }

    let i_count = r.u32()? as usize;
    let mut insts = Vec::with_capacity(i_count.min(65536));
    for _ in 0..i_count {
        let pred = if r.u8()? != 0 {
            let reg = r.u32()?;
            let negated = r.u8()? != 0;
            Some(IrPredGuard { reg, negated })
        } else {
            None
        };
        let op = read_op(r)?;
        insts.push(IrInst { pred, op });
    }

    let const_len = r.u32()? as usize;
    let const_data = r.exact(const_len)?.to_vec();

    let span_count = r.u32()? as usize;
    let mut llvm_spans = Vec::with_capacity(span_count.min(16384));
    for _ in 0..span_count {
        let start_pc = r.u32()?;
        let end_pc = r.u32()?;
        let op = read_custom_op(r)?;
        llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op,
        });
    }

    let metadata = KernelMetadata {
        name: name.clone(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: align_up_u32(max_end, 8),
        group_segment_fixed_size: shared_bytes,
        private_segment_fixed_size: private_bytes,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size,
        args: arg_metas,
    };

    Ok(IrKernel {
        name,
        params,
        reg_types,
        shared_bytes,
        private_bytes,
        wave_mode,
        insts,
        metadata,
        const_data,
        llvm_spans,
    })
}

fn write_custom_op(w: &mut BinWriter, op: &LlvmCustomOp) {
    match op {
        LlvmCustomOp::Clz { dst, src, is_64 } => {
            w.u8(1);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::Popc { dst, src, is_64 } => {
            w.u8(2);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::Brev { dst, src, is_64 } => {
            w.u8(3);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::F16x2 {
            op,
            sat,
            dst,
            a,
            b,
            c,
        } => {
            w.u8(4);
            w.u8(*op as u8);
            w.u8(u8::from(*sat));
            w.u32(*dst);
            write_operand(w, a);
            match b {
                Some(v) => {
                    w.u8(1);
                    write_operand(w, v);
                }
                None => w.u8(0),
            }
            match c {
                Some(v) => {
                    w.u8(1);
                    write_operand(w, v);
                }
                None => w.u8(0),
            }
        }
        LlvmCustomOp::CvtRound {
            dst,
            dst_ty,
            src_ty,
            src,
            round_int,
            sat,
        } => {
            w.u8(5);
            w.u32(*dst);
            w.u8(*dst_ty as u8);
            w.u8(*src_ty as u8);
            write_operand(w, src);
            w.u8(round_int.map_or(0, |m| m as u8));
            w.u8(u8::from(*sat));
        }
        LlvmCustomOp::ReadCycleCounter { dst, is_64 } => {
            w.u8(6);
            w.u32(*dst);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::VolatileLoad {
            dst,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(7);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        LlvmCustomOp::VolatileStore {
            ty,
            space,
            base,
            offset,
            src,
        } => {
            w.u8(8);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, src);
        }
    }
}

fn read_custom_op(r: &mut BinReader<'_>) -> Result<LlvmCustomOp, CompileError> {
    match r.u8()? {
        1 => Ok(LlvmCustomOp::Clz {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        2 => Ok(LlvmCustomOp::Popc {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        3 => Ok(LlvmCustomOp::Brev {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        4 => {
            let op = F16x2Op::from_tag(r.u8()?)?;
            let sat = r.u8()? != 0;
            let dst = r.u32()?;
            let a = read_operand(r)?;
            let b = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            let c = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            Ok(LlvmCustomOp::F16x2 {
                op,
                sat,
                dst,
                a,
                b,
                c,
            })
        }
        5 => {
            let dst = r.u32()?;
            let dst_ty = IrType::from_tag(r.u8()?)?;
            let src_ty = IrType::from_tag(r.u8()?)?;
            let src = read_operand(r)?;
            let rm_tag = r.u8()?;
            let round_int = if rm_tag == 0 {
                None
            } else {
                Some(FloatRoundIntMode::from_tag(rm_tag)?)
            };
            let sat = r.u8()? != 0;
            Ok(LlvmCustomOp::CvtRound {
                dst,
                dst_ty,
                src_ty,
                src,
                round_int,
                sat,
            })
        }
        6 => Ok(LlvmCustomOp::ReadCycleCounter {
            dst: r.u32()?,
            is_64: r.u8()? != 0,
        }),
        7 => Ok(LlvmCustomOp::VolatileLoad {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
        }),
        8 => Ok(LlvmCustomOp::VolatileStore {
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
            src: read_operand(r)?,
        }),
        t => Err(CompileError::InvalidIrPayload(format!(
            "unknown LlvmCustomOp tag {t}"
        ))),
    }
}

fn write_op(w: &mut BinWriter, op: &IrOp) {
    match op {
        IrOp::LoadParam {
            dst,
            ty,
            param_idx,
            offset,
        } => {
            w.u8(1);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u32(*param_idx);
            w.u32(*offset);
        }
        IrOp::Load {
            dst,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(2);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        IrOp::Store {
            ty,
            space,
            base,
            offset,
            src,
        } => {
            w.u8(3);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, src);
        }
        IrOp::CvtaToGlobal { dst, src } => {
            w.u8(4);
            w.u32(*dst);
            write_operand(w, src);
        }
        IrOp::CvtaToShared { dst, src } => {
            w.u8(5);
            w.u32(*dst);
            write_operand(w, src);
        }
        IrOp::Mov { dst, ty, src } => {
            w.u8(6);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Cvt {
            dst,
            dst_ty,
            src_ty,
            src,
        } => {
            w.u8(7);
            w.u32(*dst);
            w.u8(*dst_ty as u8);
            w.u8(*src_ty as u8);
            write_operand(w, src);
        }
        IrOp::Neg { dst, ty, src } => {
            w.u8(8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Abs { dst, ty, src } => {
            w.u8(9);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Bin {
            op,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            w.u8(10);
            w.u8(*op as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, lhs);
            write_operand(w, rhs);
        }
        IrOp::Mad { dst, ty, a, b, c } => {
            w.u8(11);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, c);
        }
        IrOp::Setp {
            cmp,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            w.u8(12);
            w.u8(*cmp as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, lhs);
            write_operand(w, rhs);
        }
        IrOp::Selp {
            dst,
            ty,
            a,
            b,
            pred,
        } => {
            w.u8(13);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, a);
            write_operand(w, b);
            w.u32(*pred);
        }
        IrOp::Label(s) => {
            w.u8(14);
            w.str(s);
        }
        IrOp::Branch(s) => {
            w.u8(15);
            w.str(s);
        }
        IrOp::Barrier => w.u8(16),
        IrOp::WarpShuffle {
            dst,
            mode,
            src,
            lane_delta,
            width,
        } => {
            w.u8(17);
            w.u32(*dst);
            w.u8(*mode as u8);
            write_operand(w, src);
            write_operand(w, lane_delta);
            w.u32(*width);
        }
        IrOp::Return => w.u8(18),
        IrOp::MemBar => w.u8(19),
        IrOp::UnaryMath { op, dst, ty, src } => {
            w.u8(20);
            w.u8(*op as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Bfe {
            dst,
            signed,
            src,
            pos,
            len,
        } => {
            w.u8(21);
            w.u32(*dst);
            w.u8(u8::from(*signed));
            write_operand(w, src);
            write_operand(w, pos);
            write_operand(w, len);
        }
        IrOp::Bfi {
            dst,
            insert,
            base,
            pos,
            len,
        } => {
            w.u8(22);
            w.u32(*dst);
            write_operand(w, insert);
            write_operand(w, base);
            write_operand(w, pos);
            write_operand(w, len);
        }
        IrOp::Prmt { dst, a, b, sel } => {
            w.u8(23);
            w.u32(*dst);
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, sel);
        }
        IrOp::Dp4a {
            dst,
            a_signed,
            b_signed,
            a,
            b,
            c,
        } => {
            w.u8(24);
            w.u32(*dst);
            w.u8(u8::from(*a_signed));
            w.u8(u8::from(*b_signed));
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, c);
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
            w.u8(25);
            w.u8(*op as u8);
            match dst {
                Some(d) => {
                    w.u8(1);
                    w.u32(*d);
                }
                None => w.u8(0),
            }
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, val);
            match cmp {
                Some(c) => {
                    w.u8(1);
                    write_operand(w, c);
                }
                None => w.u8(0),
            }
        }
        IrOp::WarpVote {
            mode,
            dst,
            pred,
            negated,
        } => {
            w.u8(26);
            w.u8(*mode as u8);
            w.u32(*dst);
            w.u32(*pred);
            w.u8(u8::from(*negated));
        }
        IrOp::MmaSync {
            kind,
            dsts,
            a,
            b,
            c,
        } => {
            w.u8(27);
            w.u8(*kind as u8);
            for &r in dsts.iter().chain(a.iter()).chain(b.iter()).chain(c.iter()) {
                w.u32(r);
            }
        }
    }
}

fn read_op(r: &mut BinReader<'_>) -> Result<IrOp, CompileError> {
    let tag = r.u8()?;
    match tag {
        1 => Ok(IrOp::LoadParam {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            param_idx: r.u32()?,
            offset: r.u32()?,
        }),
        2 => Ok(IrOp::Load {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
        }),
        3 => Ok(IrOp::Store {
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
            src: read_operand(r)?,
        }),
        4 => Ok(IrOp::CvtaToGlobal {
            dst: r.u32()?,
            src: read_operand(r)?,
        }),
        5 => Ok(IrOp::CvtaToShared {
            dst: r.u32()?,
            src: read_operand(r)?,
        }),
        6 => Ok(IrOp::Mov {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        7 => Ok(IrOp::Cvt {
            dst: r.u32()?,
            dst_ty: IrType::from_tag(r.u8()?)?,
            src_ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        8 => Ok(IrOp::Neg {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        9 => Ok(IrOp::Abs {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        10 => Ok(IrOp::Bin {
            op: BinOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            lhs: read_operand(r)?,
            rhs: read_operand(r)?,
        }),
        11 => Ok(IrOp::Mad {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            c: read_operand(r)?,
        }),
        12 => Ok(IrOp::Setp {
            cmp: CmpOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            lhs: read_operand(r)?,
            rhs: read_operand(r)?,
        }),
        13 => Ok(IrOp::Selp {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            pred: r.u32()?,
        }),
        14 => Ok(IrOp::Label(r.str()?)),
        15 => Ok(IrOp::Branch(r.str()?)),
        16 => Ok(IrOp::Barrier),
        17 => Ok(IrOp::WarpShuffle {
            dst: r.u32()?,
            mode: ShuffleMode::from_tag(r.u8()?)?,
            src: read_operand(r)?,
            lane_delta: read_operand(r)?,
            width: r.u32()?,
        }),
        18 => Ok(IrOp::Return),
        19 => Ok(IrOp::MemBar),
        20 => Ok(IrOp::UnaryMath {
            op: UnaryMathOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        21 => Ok(IrOp::Bfe {
            dst: r.u32()?,
            signed: r.u8()? != 0,
            src: read_operand(r)?,
            pos: read_operand(r)?,
            len: read_operand(r)?,
        }),
        22 => Ok(IrOp::Bfi {
            dst: r.u32()?,
            insert: read_operand(r)?,
            base: read_operand(r)?,
            pos: read_operand(r)?,
            len: read_operand(r)?,
        }),
        23 => Ok(IrOp::Prmt {
            dst: r.u32()?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            sel: read_operand(r)?,
        }),
        24 => Ok(IrOp::Dp4a {
            dst: r.u32()?,
            a_signed: r.u8()? != 0,
            b_signed: r.u8()? != 0,
            a: read_operand(r)?,
            b: read_operand(r)?,
            c: read_operand(r)?,
        }),
        25 => {
            let op = AtomicOp::from_tag(r.u8()?)?;
            let dst = if r.u8()? != 0 { Some(r.u32()?) } else { None };
            let ty = IrType::from_tag(r.u8()?)?;
            let space = AddressSpace::from_tag(r.u8()?)?;
            let base = read_operand(r)?;
            let offset = r.i64()?;
            let val = read_operand(r)?;
            let cmp = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            Ok(IrOp::Atomic {
                op,
                dst,
                ty,
                space,
                base,
                offset,
                val,
                cmp,
            })
        }
        26 => Ok(IrOp::WarpVote {
            mode: VoteMode::from_tag(r.u8()?)?,
            dst: r.u32()?,
            pred: r.u32()?,
            negated: r.u8()? != 0,
        }),
        27 => Ok(IrOp::MmaSync {
            kind: MmaSyncKind::from_tag(r.u8()?)?,
            dsts: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            a: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            b: [r.u32()?, r.u32()?],
            c: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
        }),
        _ => Err(CompileError::InvalidIrPayload(format!(
            "unknown IrOp tag {tag}"
        ))),
    }
}

fn write_operand(w: &mut BinWriter, op: &IrOperand) {
    match op {
        IrOperand::Reg(r) => {
            w.u8(1);
            w.u32(*r);
        }
        IrOperand::ImmU64(v) => {
            w.u8(2);
            w.u64(*v);
        }
        IrOperand::ImmI64(v) => {
            w.u8(3);
            w.i64(*v);
        }
        IrOperand::ImmF64(v) => {
            w.u8(4);
            w.u64(v.to_bits());
        }
        IrOperand::Special(s) => {
            w.u8(5);
            w.u8(*s as u8);
        }
        IrOperand::Param(idx) => {
            w.u8(6);
            w.u32(*idx);
        }
        IrOperand::SharedOffset(off) => {
            w.u8(7);
            w.u32(*off);
        }
        IrOperand::LocalOffset(off) => {
            w.u8(8);
            w.u32(*off);
        }
    }
}

fn read_operand(r: &mut BinReader<'_>) -> Result<IrOperand, CompileError> {
    match r.u8()? {
        1 => Ok(IrOperand::Reg(r.u32()?)),
        2 => Ok(IrOperand::ImmU64(r.u64()?)),
        3 => Ok(IrOperand::ImmI64(r.i64()?)),
        4 => Ok(IrOperand::ImmF64(f64::from_bits(r.u64()?))),
        5 => Ok(IrOperand::Special(SpecialReg::from_tag(r.u8()?)?)),
        6 => Ok(IrOperand::Param(r.u32()?)),
        7 => Ok(IrOperand::SharedOffset(r.u32()?)),
        8 => Ok(IrOperand::LocalOffset(r.u32()?)),
        t => Err(CompileError::InvalidIrPayload(format!(
            "unknown IrOperand tag {t}"
        ))),
    }
}

#[derive(Default)]
struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn exact(&mut self, len: usize) -> Result<&'a [u8], CompileError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CompileError::InvalidIrPayload("offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(CompileError::InvalidIrPayload(
                "unexpected end of IR payload".to_owned(),
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, CompileError> {
        Ok(self.exact(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, CompileError> {
        let b = self.exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, CompileError> {
        let b = self.exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> Result<i64, CompileError> {
        let b = self.exact(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn str(&mut self) -> Result<String, CompileError> {
        let len = self.u32()? as usize;
        let bytes = self.exact(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| CompileError::InvalidIrPayload("invalid UTF-8 string in IR".to_owned()))
    }
}
