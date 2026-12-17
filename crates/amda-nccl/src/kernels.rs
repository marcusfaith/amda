//! Embedded GPU PTX collective reduction & `ncclAvg` normalization kernels for `libamda_nccl`.
//!
//! Dispatched directly onto AMDA GPU AQL queues via `cuLaunchKernel` so all collective math
//! (`Sum`, `Prod`, `Max`, `Min`, `Avg` across `f32`, `f16`, `bf16`, `f64`, `i8`, `u8`, `i32`,
//! `u32`, `i64`, `u64`) executes on the GPU with zero host-CPU staging or arithmetic.

use std::fmt::Write as _;
use std::sync::OnceLock;

static NCCL_PTX: OnceLock<String> = OnceLock::new();

#[derive(Clone, Copy)]
struct DtypeSpec {
    suffix: &'static str,
    elem_bytes: u32,
    ld_st_ty: &'static str,
    reg_decl: &'static str,
    reg_p: &'static str,
    kind: ElemKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElemKind {
    F32,
    F64,
    F16,
    Bf16,
    S8,
    U8,
    S32,
    U32,
    S64,
    U64,
}

const DTYPES: [DtypeSpec; 10] = [
    DtypeSpec {
        suffix: "i8",
        elem_bytes: 1,
        ld_st_ty: "s8",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S8,
    },
    DtypeSpec {
        suffix: "u8",
        elem_bytes: 1,
        ld_st_ty: "u8",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U8,
    },
    DtypeSpec {
        suffix: "i32",
        elem_bytes: 4,
        ld_st_ty: "s32",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S32,
    },
    DtypeSpec {
        suffix: "u32",
        elem_bytes: 4,
        ld_st_ty: "u32",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U32,
    },
    DtypeSpec {
        suffix: "i64",
        elem_bytes: 8,
        ld_st_ty: "s64",
        reg_decl: ".b64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S64,
    },
    DtypeSpec {
        suffix: "u64",
        elem_bytes: 8,
        ld_st_ty: "u64",
        reg_decl: ".b64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U64,
    },
    DtypeSpec {
        suffix: "f16",
        elem_bytes: 2,
        ld_st_ty: "f16",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F16,
    },
    DtypeSpec {
        suffix: "f32",
        elem_bytes: 4,
        ld_st_ty: "f32",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F32,
    },
    DtypeSpec {
        suffix: "f64",
        elem_bytes: 8,
        ld_st_ty: "f64",
        reg_decl: ".f64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F64,
    },
    DtypeSpec {
        suffix: "bf16",
        elem_bytes: 2,
        ld_st_ty: "bf16",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::Bf16,
    },
];

fn build_nccl_kernels_ptx() -> String {
    let mut out = String::with_capacity(24 * 1024);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n\n");

    for spec in DTYPES {
        emit_reduce2_kernel(&mut out, spec);
        emit_avg_scale_kernel(&mut out, spec);
    }
    out.push('\0');
    out
}

fn emit_reduce2_kernel(out: &mut String, spec: DtypeSpec) {
    let name = format!("amda_nccl_reduce_{}", spec.suffix);
    let vp = spec.reg_p;
    let eb = spec.elem_bytes;
    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
         \x20   .param .u64 dst_ptr,\n\
         \x20   .param .u64 lhs_ptr,\n\
         \x20   .param .u64 rhs_ptr,\n\
         \x20   .param .u64 count,\n\
         \x20   .param .u32 op_code\n\
         ) {{\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b16 %h<4>;\n\
         \x20   .reg .b32 %r<10>;\n\
         \x20   .reg .b64 %rd<16>;\n\
         \x20   .reg {};\n\n\
         \x20   ld.param.u64 %rd1, [dst_ptr];\n\
         \x20   ld.param.u64 %rd2, [lhs_ptr];\n\
         \x20   ld.param.u64 %rd3, [rhs_ptr];\n\
         \x20   ld.param.u64 %rd4, [count];\n\
         \x20   ld.param.u32 %r5, [op_code];\n\
         \x20   cvta.to.global.u64 %rd1, %rd1;\n\
         \x20   cvta.to.global.u64 %rd2, %rd2;\n\
         \x20   cvta.to.global.u64 %rd3, %rd3;\n\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   mov.u32 %r2, %ntid.x;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \x20   mov.u32 %r6, %nctaid.x;\n\
         \x20   mul.lo.u32 %r7, %r6, %r2;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r7;\n\n\
         $L_{name}_LOOP:\n\
         \x20   setp.ge.u64 %p1, %rd5, %rd4;\n\
         \x20   @%p1 bra $L_{name}_EXIT;\n\
         \x20   mul.lo.u64 %rd7, %rd5, {eb};\n\
         \x20   add.u64 %rd8, %rd2, %rd7;\n\
         \x20   add.u64 %rd9, %rd3, %rd7;\n\
         \x20   add.u64 %rd10, %rd1, %rd7;",
        spec.reg_decl
    );

    match spec.kind {
        ElemKind::F16 => {
            let _ = writeln!(
                out,
                "    ld.global.f16 %h1, [%rd8];\n\
                 \x20   ld.global.f16 %h2, [%rd9];\n\
                 \x20   cvt.f32.f16 {vp}1, %h1;\n\
                 \x20   cvt.f32.f16 {vp}2, %h2;"
            );
        }
        ElemKind::Bf16 => {
            let _ = writeln!(
                out,
                "    ld.global.bf16 %h1, [%rd8];\n\
                 \x20   ld.global.bf16 %h2, [%rd9];\n\
                 \x20   cvt.f32.bf16 {vp}1, %h1;\n\
                 \x20   cvt.f32.bf16 {vp}2, %h2;"
            );
        }
        _ => {
            let ls = spec.ld_st_ty;
            let _ = writeln!(
                out,
                "    ld.global.{ls} {vp}1, [%rd8];\n\
                 \x20   ld.global.{ls} {vp}2, [%rd9];"
            );
        }
    }

    let (arith_ty, mul_op) = match spec.kind {
        ElemKind::F32 | ElemKind::F16 | ElemKind::Bf16 => ("f32", "mul.f32"),
        ElemKind::F64 => ("f64", "mul.rn.f64"),
        ElemKind::S8 | ElemKind::S32 => ("s32", "mul.lo.s32"),
        ElemKind::U8 | ElemKind::U32 => ("u32", "mul.lo.u32"),
        ElemKind::S64 => ("s64", "mul.lo.s64"),
        ElemKind::U64 => ("u64", "mul.lo.u64"),
    };

    let _ = writeln!(
        out,
        "    add.{arith_ty} {vp}3, {vp}1, {vp}2;\n\
         \x20   {mul_op} {vp}4, {vp}1, {vp}2;\n\
         \x20   setp.gt.{arith_ty} %p2, {vp}1, {vp}2;\n\
         \x20   selp.{arith_ty} {vp}5, {vp}1, {vp}2, %p2;\n\
         \x20   setp.lt.{arith_ty} %p3, {vp}1, {vp}2;\n\
         \x20   selp.{arith_ty} {vp}6, {vp}1, {vp}2, %p3;\n\
         \x20   setp.eq.u32 %p4, %r5, 1;\n\
         \x20   setp.eq.u32 %p5, %r5, 2;\n\
         \x20   setp.eq.u32 %p6, %r5, 3;\n\
         \x20   mov.{arith_ty} {vp}7, {vp}3;\n\
         \x20   @%p4 mov.{arith_ty} {vp}7, {vp}4;\n\
         \x20   @%p5 mov.{arith_ty} {vp}7, {vp}5;\n\
         \x20   @%p6 mov.{arith_ty} {vp}7, {vp}6;"
    );

    match spec.kind {
        ElemKind::F16 => {
            let _ = writeln!(
                out,
                "    cvt.rn.f16.f32 %h3, {vp}7;\n\
                 \x20   st.global.f16 [%rd10], %h3;"
            );
        }
        ElemKind::Bf16 => {
            let _ = writeln!(
                out,
                "    cvt.rn.bf16.f32 %h3, {vp}7;\n\
                 \x20   st.global.bf16 [%rd10], %h3;"
            );
        }
        ElemKind::S8 => {
            let _ = writeln!(out, "    st.global.s8 [%rd10], {vp}7;");
        }
        ElemKind::U8 => {
            let _ = writeln!(out, "    st.global.u8 [%rd10], {vp}7;");
        }
        _ => {
            let ls = spec.ld_st_ty;
            let _ = writeln!(out, "    st.global.{ls} [%rd10], {vp}7;");
        }
    }

    let _ = writeln!(
        out,
        "    add.u64 %rd5, %rd5, %rd6;\n\
         \x20   bra $L_{name}_LOOP;\n\
         $L_{name}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

fn emit_avg_scale_kernel(out: &mut String, spec: DtypeSpec) {
    let name = format!("amda_nccl_avg_{}", spec.suffix);
    let eb = spec.elem_bytes;
    let _ = writeln!(out, ".visible .entry {name}(");
    out.push_str(
        r#"    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 count,
    .param .u32 nranks,
    .param .u32 grid_blocks
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<8>;
    .reg .f64 %d<8>;
"#,
    );
    let _ = writeln!(out, "    .reg {};", spec.reg_decl);
    out.push_str(
        r#"
    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u64 %rd3, [count];
    ld.param.u32 %r5, [nranks];
    ld.param.u32 %r6, [grid_blocks];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    mul.lo.u32 %r7, %r6, %r2;
    cvt.u64.u32 %rd5, %r4;
    cvt.u64.u32 %rd6, %r7;
"#,
    );
    let _ = writeln!(out, "    mul.lo.u64 %rd10, %rd3, {eb};");
    let _ = writeln!(out, "$L_{name}_OUTER:");
    out.push_str("    setp.ge.u64 %p1, %rd5, %rd3;\n");
    let _ = writeln!(out, "    @%p1 bra $L_{name}_EXIT;");
    let _ = writeln!(out, "    mul.lo.u64 %rd7, %rd5, {eb};");
    out.push_str("    add.u64 %rd8, %rd2, %rd7;\n    add.u64 %rd9, %rd1, %rd7;\n    setp.eq.u32 %p2, %r5, 1;\n");
    let _ = writeln!(out, "    @%p2 bra $L_{name}_COPY;");

    // A single rank copies bits exactly; multiple ranks read a rank-major staging buffer.
    match spec.kind {
        ElemKind::F16 => out.push_str("    mov.f32 %f1, 0f00000000;\n"),
        ElemKind::Bf16 | ElemKind::F32 => {
            out.push_str("    mov.u32 %r9, 0;\n    cvt.rn.f64.u32 %d1, %r9;\n");
        }
        ElemKind::F64 => out.push_str(
            "    mov.u32 %r9, 0;\n    cvt.rn.f64.u32 %d1, %r9;\n    cvt.rn.f64.u32 %d6, %r9;\n    mov.f64 %d5, 0d7fefffffffffffff;\n",
        ),
        ElemKind::S8 | ElemKind::U8 | ElemKind::S32 | ElemKind::U32 => {
            out.push_str("    mov.b64 %rd12, 0;\n    cvt.u64.u32 %rd14, %r5;\n");
        }
        ElemKind::S64 | ElemKind::U64 => {
            out.push_str(
                "    mov.b64 %rd12, 0;\n    mov.b64 %rd13, 0;\n    cvt.u64.u32 %rd14, %r5;\n",
            );
        }
    }
    out.push_str("    mov.u32 %r8, 0;\n");
    let _ = writeln!(out, "$L_{name}_SUM:");
    out.push_str("    setp.ge.u32 %p2, %r8, %r5;\n");
    let _ = writeln!(out, "    @%p2 bra $L_{name}_SUM_DONE;");

    match spec.kind {
        ElemKind::F16 => out.push_str(
            r#"    ld.global.f16 %h1, [%rd8];
    cvt.f32.f16 %f2, %h1;
    add.f32 %f1, %f1, %f2;
"#,
        ),
        ElemKind::Bf16 => out.push_str(
            r#"    ld.global.bf16 %h1, [%rd8];
    cvt.f32.bf16 %f2, %h1;
    cvt.f64.f32 %d2, %f2;
    add.f64 %d1, %d1, %d2;
"#,
        ),
        ElemKind::F32 => out.push_str(
            r#"    ld.global.f32 %v1, [%rd8];
    cvt.f64.f32 %d2, %v1;
    add.f64 %d1, %d1, %d2;
"#,
        ),
        ElemKind::F64 => out.push_str(
            r#"    ld.global.f64 %v1, [%rd8];
    abs.f64 %d7, %v1;
    setp.gt.f64 %p3, %d7, %d6;
    @%p3 mov.f64 %d6, %d7;
    add.f64 %d1, %d1, %v1;
"#,
        ),
        ElemKind::S8 | ElemKind::S32 => {
            let _ = writeln!(out, "    ld.global.{} %v1, [%rd8];", spec.ld_st_ty);
            out.push_str("    cvt.s64.s32 %rd15, %v1;\n    add.s64 %rd12, %rd12, %rd15;\n");
        }
        ElemKind::U8 | ElemKind::U32 => {
            let _ = writeln!(out, "    ld.global.{} %v1, [%rd8];", spec.ld_st_ty);
            out.push_str("    cvt.u64.u32 %rd15, %v1;\n    add.u64 %rd12, %rd12, %rd15;\n");
        }
        ElemKind::S64 => out.push_str(
            r#"    ld.global.s64 %v1, [%rd8];
    div.s64 %rd15, %v1, %rd14;
    mul.lo.s64 %rd16, %rd15, %rd14;
    sub.s64 %rd17, %v1, %rd16;
    add.s64 %rd12, %rd12, %rd15;
    add.s64 %rd13, %rd13, %rd17;
"#,
        ),
        ElemKind::U64 => out.push_str(
            r#"    ld.global.u64 %v1, [%rd8];
    div.u64 %rd15, %v1, %rd14;
    mul.lo.u64 %rd16, %rd15, %rd14;
    sub.u64 %rd17, %v1, %rd16;
    add.u64 %rd12, %rd12, %rd15;
    add.u64 %rd13, %rd13, %rd17;
"#,
        ),
    }
    out.push_str("    add.u64 %rd8, %rd8, %rd10;\n    add.u32 %r8, %r8, 1;\n");
    let _ = writeln!(out, "    bra $L_{name}_SUM;");
    let _ = writeln!(out, "$L_{name}_SUM_DONE:");

    match spec.kind {
        ElemKind::F16 => out.push_str(r#"    cvt.rn.f32.u32 %f2, %r5;
    div.rn.f32 %f3, %f1, %f2;
    cvt.rn.f16.f32 %h2, %f3;
    st.global.f16 [%rd9], %h2;
"#),
        ElemKind::Bf16 => out.push_str(r#"    cvt.rn.f64.u32 %d2, %r5;
    div.rn.f64 %d3, %d1, %d2;
    cvt.rn.f32.f64 %f3, %d3;
    cvt.rn.bf16.f32 %h2, %f3;
    st.global.bf16 [%rd9], %h2;
"#),
        ElemKind::F32 => out.push_str(r#"    cvt.rn.f64.u32 %d2, %r5;
    div.rn.f64 %d3, %d1, %d2;
    cvt.rn.f32.f64 %v2, %d3;
    st.global.f32 [%rd9], %v2;
"#),
        ElemKind::F64 => {
            // The raw path preserves tiny values. A finite-input overflow is
            // recomputed relative to the largest input so the mean stays finite.
            out.push_str(
                "    cvt.rn.f64.u32 %d2, %r5;\n    abs.f64 %d7, %d1;\n    setp.gt.f64 %p3, %d7, %d5;\n",
            );
            let _ = writeln!(out, "    @!%p3 bra $L_{name}_RAW_MEAN;");
            out.push_str("    setp.gt.f64 %p4, %d6, %d5;\n");
            let _ = writeln!(out, "    @%p4 bra $L_{name}_RAW_MEAN;");
            out.push_str(
                "    add.u64 %rd8, %rd2, %rd7;\n    mov.u32 %r8, 0;\n    mov.u32 %r9, 0;\n    cvt.rn.f64.u32 %d4, %r9;\n",
            );
            let _ = writeln!(out, "$L_{name}_RATIO_SUM:");
            out.push_str("    setp.ge.u32 %p2, %r8, %r5;\n");
            let _ = writeln!(out, "    @%p2 bra $L_{name}_RATIO_DONE;");
            out.push_str(
                "    ld.global.f64 %v1, [%rd8];\n    div.rn.f64 %d3, %v1, %d6;\n    add.f64 %d4, %d4, %d3;\n    add.u64 %rd8, %rd8, %rd10;\n    add.u32 %r8, %r8, 1;\n",
            );
            let _ = writeln!(out, "    bra $L_{name}_RATIO_SUM;");
            let _ = writeln!(out, "$L_{name}_RATIO_DONE:");
            out.push_str("    div.rn.f64 %d4, %d4, %d2;\n    mul.rn.f64 %d1, %d4, %d6;\n");
            let _ = writeln!(out, "    bra $L_{name}_F64_STORE;");
            let _ = writeln!(out, "$L_{name}_RAW_MEAN:");
            out.push_str("    div.rn.f64 %d1, %d1, %d2;\n");
            let _ = writeln!(out, "$L_{name}_F64_STORE:");
            out.push_str("    st.global.f64 [%rd9], %d1;\n");
        }
        ElemKind::S8 | ElemKind::S32 => {
            out.push_str("    div.s64 %rd18, %rd12, %rd14;\n    cvt.s32.s64 %v2, %rd18;\n");
            let _ = writeln!(out, "    st.global.{} [%rd9], %v2;", spec.ld_st_ty);
        }
        ElemKind::U8 | ElemKind::U32 => {
            out.push_str("    div.u64 %rd18, %rd12, %rd14;\n    cvt.u32.u64 %v2, %rd18;\n");
            let _ = writeln!(out, "    st.global.{} [%rd9], %v2;", spec.ld_st_ty);
        }
        ElemKind::S64 => {
            out.push_str(r#"    div.s64 %rd15, %rd13, %rd14;
    mul.lo.s64 %rd16, %rd15, %rd14;
    sub.s64 %rd17, %rd13, %rd16;
    add.s64 %rd18, %rd12, %rd15;
    setp.gt.s64 %p3, %rd18, 0;
"#);
            let _ = writeln!(out, "    @!%p3 bra $L_{name}_CHECK_NEG;");
            out.push_str("    setp.lt.s64 %p4, %rd17, 0;\n    @%p4 sub.s64 %rd18, %rd18, 1;\n");
            let _ = writeln!(out, "$L_{name}_CHECK_NEG:");
            out.push_str("    setp.lt.s64 %p3, %rd18, 0;\n");
            let _ = writeln!(out, "    @!%p3 bra $L_{name}_STORE_SIGNED;");
            out.push_str("    setp.gt.s64 %p4, %rd17, 0;\n    @%p4 add.s64 %rd18, %rd18, 1;\n");
            let _ = writeln!(out, "$L_{name}_STORE_SIGNED:");
            out.push_str("    st.global.s64 [%rd9], %rd18;\n");
        }
        ElemKind::U64 => out.push_str("    div.u64 %rd15, %rd13, %rd14;\n    add.u64 %rd18, %rd12, %rd15;\n    st.global.u64 [%rd9], %rd18;\n"),
    }
    let _ = writeln!(out, "    bra $L_{name}_NEXT;");
    let _ = writeln!(out, "$L_{name}_COPY:");
    let reg = if matches!(spec.kind, ElemKind::F16 | ElemKind::Bf16) {
        "%h1"
    } else {
        "%v1"
    };
    let _ = writeln!(out, "    ld.global.{} {reg}, [%rd8];", spec.ld_st_ty);
    let _ = writeln!(out, "    st.global.{} [%rd9], {reg};", spec.ld_st_ty);
    let _ = writeln!(out, "$L_{name}_NEXT:");
    out.push_str("    add.u64 %rd5, %rd5, %rd6;\n");
    let _ = writeln!(out, "    bra $L_{name}_OUTER;");
    let _ = writeln!(out, "$L_{name}_EXIT:");
    out.push_str("    ret;\n}\n");
}

/// NUL-terminated PTX module containing all `amda_nccl_reduce_*` and `amda_nccl_avg_*` kernels.
pub fn nccl_kernels_ptx() -> &'static str {
    NCCL_PTX.get_or_init(build_nccl_kernels_ptx)
}
