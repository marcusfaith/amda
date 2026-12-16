use amda_compiler::{CompileTier, Compiler, TierPolicy};
use amda_elf::IsaTarget;
use amda_hal::MockBackend;
use amda_runtime::Runtime;
use std::sync::Arc;

const TARGET: IsaTarget = IsaTarget::Gfx1151;
const EXPECTED: [i32; 8] = [
    i32::MAX,
    i32::MIN,
    42,
    i32::MAX,
    123,
    i32::MIN,
    i32::MAX,
    i32::MAX,
];

const PTX: &str = r#".version 7.8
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
}"#;

fn run(tier: TierPolicy) -> [i32; 8] {
    let artifact = Compiler::with_cache_dir(None)
        .compile_ptx_with_policy(PTX, TARGET, tier)
        .expect("compile signed saturation kernel");
    let expected_tier = match tier {
        TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
        TierPolicy::ForceTier1 => CompileTier::Tier1Optimizing,
        TierPolicy::Auto => unreachable!("test forces a tier"),
    };
    assert_eq!(artifact.tier, expected_tier);

    let runtime = Runtime::with_backend(Arc::new(MockBackend::with_isa(TARGET)));
    let context = runtime.create_context(0).expect("mock context");
    let module = context
        .load_module(&artifact.hsaco)
        .expect("load HSACO on mock");
    let function = module.get_function("write").expect("find write kernel");
    let output = context.alloc(EXPECTED.len() * 4).expect("allocate output");
    context
        .launch_kernel(
            &function,
            [1, 1, 1],
            [1, 1, 1],
            0,
            None,
            &[&output.to_le_bytes()],
        )
        .expect("launch one virtual work item");
    context.synchronize().expect("wait for virtual dispatch");

    let mut bytes = [0_u8; EXPECTED.len() * 4];
    context.copy_dtoh(&mut bytes, output).expect("read result");
    context.free(output).expect("free output");
    std::array::from_fn(|i| {
        i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("i32 output"))
    })
}

#[test]
fn signed_saturating_add_executes_on_mock_in_both_compilation_tiers() {
    for policy in [TierPolicy::ForceTier0, TierPolicy::ForceTier1] {
        let actual = run(policy);
        assert_eq!(
            actual, EXPECTED,
            "{policy:?}: max+1, min-1, no overflow, lhs alias, false predicate, plain wrap, rhs alias, true predicate"
        );
    }
}
