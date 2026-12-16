//! Embedded AMDA GPU PTX GEMM kernels powering `libamda_cublas`.

/// Unified multi-entry PTX module containing strided 64-bit GEMM kernels
/// (`amda_gemm_f32`, `amda_gemm_f16`, `amda_gemm_bf16`) and GPU-indirect batched GEMM kernels
/// (`amda_gemm_f32_batched_indirect`, `amda_gemm_f16_batched_indirect`, `amda_gemm_bf16_batched_indirect`).
pub const GEMM_KERNELS_PTX: &str = concat!(
    r#"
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
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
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

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;

        mov.f32 %f3, 0f00000000;
        setp.eq.f32 %p4, %f1, 0f00000000;
        @%p4 bra $L_AFTER_LOOP;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 4;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f32 %f4, [%rd8];

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f5, [%rd10];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        mul.lo.u64 %rd7, %rd24, 4;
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

    .visible .entry amda_gemm_f16(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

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

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.ne.u32 %p6, %r22, 0;

        mov.f32 %f3, 0f00000000;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f4, %h0;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f16 %h1, [%rd10];
        cvt.f32.f16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd24, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F16;
        ld.global.f16 %h2, [%rd11];
        cvt.f32.f16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F16:
        cvt.rn.f16.f32 %h3, %f6;
        st.global.f16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd24, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_bf16(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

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

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.ne.u32 %p6, %r22, 0;

        mov.f32 %f3, 0f00000000;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f4, %h0;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.bf16 %h1, [%rd10];
        cvt.f32.bf16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd24, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_BF16;
        ld.global.bf16 %h2, [%rd11];
        cvt.f32.bf16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_BF16:
        cvt.rn.bf16.f32 %h3, %f6;
        st.global.bf16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd24, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_f32_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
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

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;
        setp.eq.f32 %p4, %f1, 0f00000000;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 4;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f32 %f4, [%rd8];

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f5, [%rd10];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        mul.lo.u64 %rd7, %rd23, 4;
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

    .visible .entry amda_gemm_f16_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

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

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        setp.ne.u32 %p6, %r22, 0;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f4, %h0;

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f16 %h1, [%rd10];
        cvt.f32.f16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd23, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F16;
        ld.global.f16 %h2, [%rd11];
        cvt.f32.f16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F16:
        cvt.rn.f16.f32 %h3, %f6;
        st.global.f16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_bf16_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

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

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        setp.ne.u32 %p6, %r22, 0;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f4, %h0;

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.bf16 %h1, [%rd10];
        cvt.f32.bf16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd23, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_BF16;
        ld.global.bf16 %h2, [%rd11];
        cvt.f32.bf16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_BF16:
        cvt.rn.bf16.f32 %h3, %f6;
        st.global.bf16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_sgemv_strided(
        .param .u64 A_ptr,
        .param .u64 x_ptr,
        .param .u64 y_ptr,
        .param .u32 out_len,
        .param .u32 in_len,
        .param .u32 lda,
        .param .u32 trans_a,
        .param .u64 start_x_bytes,
        .param .u64 step_x_bytes,
        .param .u64 start_y_bytes,
        .param .u64 step_y_bytes,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<5>;
        .reg .f32 %f<8>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [x_ptr];
        ld.param.u64 %rd3, [y_ptr];
        ld.param.u32 %r1, [out_len];
        ld.param.u32 %r2, [in_len];
        ld.param.u32 %r3, [lda];
        ld.param.u32 %r4, [trans_a];
        ld.param.u64 %rd10, [start_x_bytes];
        ld.param.u64 %rd11, [step_x_bytes];
        ld.param.u64 %rd12, [start_y_bytes];
        ld.param.u64 %rd13, [step_y_bytes];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];

        mov.u32 %r10, %ctaid.x;
        mov.u32 %r11, %ntid.x;
        mov.u32 %r12, %tid.x;
        mad.lo.u32 %r13, %r10, %r11, %r12;

        setp.ge.u32 %p1, %r13, %r1;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd14, %r13;
        cvta.to.global.u64 %rd6, %rd3;
        add.u64 %rd6, %rd6, %rd12;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd16, %rd6, %rd15;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p3, %r2, 0;
        @%p3 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        add.u64 %rd5, %rd5, %rd10;

        mul.wide.u32 %rd17, %r13, %r3;
        setp.ne.u32 %p2, %r4, 0;
        mov.u32 %r14, 0;

    $L_LOOP:
        setp.ge.u32 %p3, %r14, %r2;
        @%p3 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd18, %r14;
        mul.wide.u32 %rd19, %r14, %r3;
        add.u64 %rd19, %rd19, %rd14;
        add.u64 %rd20, %rd17, %rd18;
        selp.u64 %rd21, %rd20, %rd19, %p2;
        mul.lo.u64 %rd22, %rd21, 4;
        add.u64 %rd23, %rd4, %rd22;
        ld.global.f32 %f4, [%rd23];

        mul.lo.u64 %rd24, %rd18, %rd11;
        add.u64 %rd25, %rd5, %rd24;
        ld.global.f32 %f5, [%rd25];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r14, %r14, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        setp.eq.f32 %p4, %f2, 0f00000000;
        @%p4 bra $L_STORE;
        ld.global.f32 %f7, [%rd16];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE:
        st.global.f32 [%rd16], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_strsm_f32(
        .param .u64 A_arg,
        .param .u64 B_arg,
        .param .u32 num_vecs,
        .param .u32 vec_len,
        .param .u32 lda,
        .param .u32 b_vec_stride,
        .param .u32 b_elem_stride,
        .param .u32 a_trans,
        .param .u32 backward,
        .param .u32 unit_diag,
        .param .u32 is_indirect,
        .param .f32 alpha
    )
    {
        .reg .pred %p<9>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_arg];
        ld.param.u64 %rd2, [B_arg];
        ld.param.u32 %r1, [num_vecs];
        ld.param.u32 %r2, [vec_len];
        ld.param.u32 %r3, [lda];
        ld.param.u32 %r4, [b_vec_stride];
        ld.param.u32 %r5, [b_elem_stride];
        ld.param.u32 %r6, [a_trans];
        ld.param.u32 %r7, [backward];
        ld.param.u32 %r8, [unit_diag];
        ld.param.u32 %r9, [is_indirect];
        ld.param.f32 %f1, [alpha];

        mov.u32 %r10, %ctaid.x;
        mov.u32 %r11, %ntid.x;
        mov.u32 %r12, %tid.x;
        mad.lo.u32 %r13, %r10, %r11, %r12;
        setp.ge.u32 %p1, %r13, %r1;
        @%p1 bra $L_TRSM_EXIT;
        setp.eq.u32 %p1, %r2, 0;
        @%p1 bra $L_TRSM_EXIT;

        mov.u32 %r14, %ctaid.z;
        mul.wide.u32 %rd10, %r14, 8;
        setp.ne.u32 %p2, %r9, 0;
        @!%p2 bra $L_TRSM_DIRECT_PTRS;

        cvta.to.global.u64 %rd11, %rd2;
        add.u64 %rd11, %rd11, %rd10;
        ld.global.u64 %rd2, [%rd11];

        setp.eq.f32 %p3, %f1, 0f00000000;
        @%p3 bra $L_TRSM_HAVE_B;
        cvta.to.global.u64 %rd11, %rd1;
        add.u64 %rd11, %rd11, %rd10;
        ld.global.u64 %rd1, [%rd11];
        bra $L_TRSM_DIRECT_PTRS;

    $L_TRSM_DIRECT_PTRS:
        cvta.to.global.u64 %rd4, %rd1;
    $L_TRSM_HAVE_B:
        cvta.to.global.u64 %rd5, %rd2;
        mul.wide.u32 %rd12, %r13, %r4;
        mul.lo.u64 %rd12, %rd12, 4;
        add.u64 %rd5, %rd5, %rd12;
        cvt.u64.u32 %rd13, %r5;
        mul.lo.u64 %rd13, %rd13, 4;

        setp.eq.f32 %p3, %f1, 0f00000000;
        @!%p3 bra $L_TRSM_SOLVE;
        mov.u32 %r15, 0;
    $L_TRSM_ZERO_LOOP:
        setp.ge.u32 %p4, %r15, %r2;
        @%p4 bra $L_TRSM_EXIT;
        cvt.u64.u32 %rd14, %r15;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd15, %rd5, %rd15;
        st.global.f32 [%rd15], 0f00000000;
        add.u32 %r15, %r15, 1;
        bra $L_TRSM_ZERO_LOOP;

    $L_TRSM_SOLVE:
        setp.ne.u32 %p5, %r6, 0;
        setp.ne.u32 %p6, %r7, 0;
        setp.ne.u32 %p7, %r8, 0;

        mov.u32 %r15, 0;
    $L_TRSM_OUTER:
        setp.ge.u32 %p4, %r15, %r2;
        @%p4 bra $L_TRSM_EXIT;

        sub.u32 %r16, %r2, 1;
        sub.u32 %r16, %r16, %r15;
        selp.u32 %r17, %r16, %r15, %p6;

        cvt.u64.u32 %rd14, %r17;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd16, %rd5, %rd15;
        ld.global.f32 %f2, [%rd16];
        mul.f32 %f2, %f2, %f1;

        mov.u32 %r18, 0;
    $L_TRSM_INNER:
        setp.ge.u32 %p8, %r18, %r15;
        @%p8 bra $L_TRSM_AFTER_INNER;

        sub.u32 %r19, %r2, 1;
        sub.u32 %r19, %r19, %r18;
        selp.u32 %r20, %r19, %r18, %p6;

        cvt.u64.u32 %rd17, %r20;
        mul.lo.u64 %rd18, %rd17, %rd13;
        add.u64 %rd18, %rd5, %rd18;
        ld.global.f32 %f3, [%rd18];

        mul.wide.u32 %rd19, %r17, %r3;
        add.u64 %rd19, %rd19, %rd17;
        mul.wide.u32 %rd20, %r20, %r3;
        add.u64 %rd20, %rd20, %rd14;
        selp.u64 %rd21, %rd19, %rd20, %p5;
        mul.lo.u64 %rd21, %rd21, 4;
        add.u64 %rd21, %rd4, %rd21;
        ld.global.f32 %f4, [%rd21];

        neg.f32 %f5, %f4;
        fma.rn.f32 %f2, %f5, %f3, %f2;

        add.u32 %r18, %r18, 1;
        bra $L_TRSM_INNER;

    $L_TRSM_AFTER_INNER:
        @%p7 bra $L_TRSM_STORE;
        mul.wide.u32 %rd22, %r17, %r3;
        add.u64 %rd22, %rd22, %rd14;
        mul.lo.u64 %rd22, %rd22, 4;
        add.u64 %rd22, %rd4, %rd22;
        ld.global.f32 %f6, [%rd22];
        div.rn.f32 %f2, %f2, %f6;

    $L_TRSM_STORE:
        st.global.f32 [%rd16], %f2;
        add.u32 %r15, %r15, 1;
        bra $L_TRSM_OUTER;

    $L_TRSM_EXIT:
        ret;
    }
"#,
    "\0"
);

/// Clean UTF-8 PTX source slice without trailing NUL for Rust PTX parser consumers.
pub fn gemm_kernels_ptx_source() -> &'static str {
    GEMM_KERNELS_PTX.trim_end_matches('\0')
}
