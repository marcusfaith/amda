use amda_elf::{parse_hsaco, IsaTarget::Gfx1151};
use amda_hal::{compute_hsaco_load_layout, MockBackend};
use amda_runtime::Runtime;
use std::{env, fmt::Write, process::Command, sync::Arc};

#[test]
fn register_pressure_is_virtual_only() -> Result<(), Box<dyn std::error::Error>> {
    // Isolate compiler settings from the caller and other tests.
    if env::var_os("AMDA_PRESSURE_CHILD").is_none() {
        let child = Command::new(env::current_exe()?)
            .env_clear()
            .envs([
                ("AMDA_PRESSURE_CHILD", "1"),
                ("AMDA_DISABLE_EXTERNAL_LLVM", "1"),
                ("AMDA_DISABLE_AOT", "1"),
                ("AMDA_TIER", "auto"),
                ("AMDA_PROMOTE_THRESHOLD", "16"),
                ("AMDA_BACKEND", "mock"),
            ])
            .args([
                "--exact",
                "register_pressure_is_virtual_only",
                "--nocapture",
            ])
            .output()?;
        assert!(child.status.success(), "{child:?}");
        return Ok(());
    }

    // Load all 300 values before consuming any to exhaust the native register allocator.
    let mut ptx = String::from(
        ".version 7.0\n.target sm_80\n.address_size 64\n\
         .visible .entry sum(.param .u64 out) {\n\
         .reg .u64 %rd<2>; .reg .b32 %r<300>; ld.param.u64 %rd1, [out];\n",
    );
    for i in 0..300 {
        writeln!(ptx, "ld.global.u32 %r{i}, [%rd1+{}];", 4 * i)?;
    }
    for i in 1..300 {
        writeln!(ptx, "add.u32 %r0, %r0, %r{i};")?;
    }
    ptx.push_str("st.global.u32 [%rd1], %r0; ret; }\n");

    let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(Gfx1151)));
    let compiler = rt.compiler();
    let saved = compiler.compile_module_artifact_with_mode(ptx.as_bytes(), Gfx1151, false)?;
    let image = parse_hsaco(&saved.hsaco)?;
    assert!(image.amda_ir_payload.is_some());
    assert!(image
        .sections
        .iter()
        .any(|s| s.name == ".text" && s.data.is_empty()));
    assert!(!saved.cache_hit);
    assert!(!compiler.has_tier1_aot_or_cached(Gfx1151, ptx.as_bytes()));
    assert!(compute_hsaco_load_layout(&image).is_err());
    for input in [saved.hsaco.as_slice(), ptx.as_bytes()] {
        assert!(compiler
            .compile_module_artifact_with_mode(input, Gfx1151, true)
            .is_err());
    }

    // Nine entries cross the lazy loader's threshold of eight.
    let mut lazy = ptx.clone();
    for i in 0..8 {
        writeln!(lazy, ".visible .entry unused{i}() {{ ret; }}")?;
    }
    let ctx = rt.create_context(0)?;
    let bytes: Vec<u8> = (1..=300u32).flat_map(u32::to_le_bytes).collect();
    let dst = ctx.alloc(bytes.len())?;
    for (input, deferred) in [
        (ptx.as_bytes(), false),
        (saved.hsaco.as_slice(), false),
        (lazy.as_bytes(), true),
    ] {
        let module = ctx.load_module(input)?;
        assert_eq!(module.kernels.is_empty(), deferred);
        let func = module.get_function("sum")?;
        ctx.copy_htod(dst, &bytes)?;
        ctx.launch_kernel(&func, [1; 3], [1; 3], 0, None, &[&dst.to_le_bytes()])?;
        ctx.synchronize()?;
        let mut result = [0; 4];
        ctx.copy_dtoh(&mut result, dst)?;
        assert_eq!(u32::from_le_bytes(result), 45_150);
        ctx.unload_module(module)?;
    }
    ctx.free(dst)?;
    Ok(())
}

/// Reproduce the exact aligned descriptors and padding emitted before this fix.
fn legacy_image(ptx: &str, isa: amda_elf::IsaTarget) -> Vec<u8> {
    use amda_compiler::{lower_ptx_to_ir, parse_ptx};
    use amda_elf::{build_hsaco_with_rodata, AmdhsaKernelDescriptor};

    let ir = lower_ptx_to_ir(&parse_ptx(ptx).unwrap(), isa).unwrap();
    let mut metas = Vec::new();
    let mut descriptors = Vec::new();
    let mut code = Vec::new();
    let endpgm = if isa == Gfx1151 {
        0xbfb0_0000u32
    } else {
        0xbf81_0000u32
    };
    for (i, k) in ir.kernels.iter().enumerate() {
        let offset = 64 * i;
        let kd = AmdhsaKernelDescriptor::new(
            isa,
            8,
            16,
            k.shared_bytes,
            k.metadata.kernarg_segment_size,
            offset as i64,
        );
        metas.push(k.metadata.clone());
        descriptors.extend_from_slice(&kd.to_bytes());
        code.resize(offset, 0);
        code.extend_from_slice(&endpgm.to_le_bytes());
    }
    build_hsaco_with_rodata(isa, &metas, Some(&descriptors), &code, Some(&ir.to_bytes()))
}

#[test]
fn legacy_stubs_are_not_native_cache_hits() -> Result<(), Box<dyn std::error::Error>> {
    use amda_compiler::{
        build_hybrid_fatbin, ArtifactCache, CompileTier::Tier1Optimizing, Compiler,
        TierPolicy::ForceTier1,
    };
    use amda_elf::IsaTarget::Gfx942;

    let header = ".version 7.0\n.target sm_80\n.address_size 64\n";
    let empty = ".visible .entry empty() { ret; }\n";
    let store = ".visible .entry store(.param .u64 out) {
        .reg .u64 %rd<2>;
        ld.param.u64 %rd1, [out];
        st.global.u32 [%rd1], 42;
        ret;
    }";
    for isa in [Gfx1151, Gfx942] {
        let valid = legacy_image(&format!("{header}{empty}"), isa);
        compute_hsaco_load_layout(&parse_hsaco(&valid)?)?;
        Compiler::with_cache_dir(None).compile_module_artifact(&valid, isa)?;

        // A mixed module lost even the kernels that would have compiled on their own.
        for prefix in ["", empty] {
            let ptx = format!("{header}{prefix}{store}");
            let stale = legacy_image(&ptx, isa);
            let hybrid = build_hybrid_fatbin(&[(isa, stale.clone())], Some(&ptx));
            assert!(compute_hsaco_load_layout(&parse_hsaco(&stale)?).is_err());
            let dir = env::temp_dir().join(format!("amda-stub-{}-{isa}", std::process::id()));
            std::fs::create_dir(&dir)?;
            let key = ArtifactCache::compute_key(isa, Tier1Optimizing, ptx.as_bytes());
            ArtifactCache::new(Some(dir.clone())).put(key, &stale)?;
            let compiler = Compiler::with_cache_dir(Some(dir.clone()));
            assert!(compiler.compile_module_artifact(&stale, isa).is_err());
            assert!(compiler.compile_module_artifact(&hybrid, isa).is_err());
            assert!(!compiler.has_tier1_aot_or_cached(isa, ptx.as_bytes()));
            let rebuilt = compiler.compile_ptx_with_policy(&ptx, isa, ForceTier1)?;
            assert!(!rebuilt.cache_hit);
            assert_eq!(compiler.cache_stats().hits, 0);
            assert_ne!(rebuilt.hsaco, stale);
            compute_hsaco_load_layout(&parse_hsaco(&rebuilt.hsaco)?)?;
            let warm = Compiler::with_cache_dir(Some(dir.clone()))
                .compile_ptx_with_policy(&ptx, isa, ForceTier1)?;
            assert!(warm.cache_hit);
            assert_eq!(warm.hsaco, rebuilt.hsaco);
            std::fs::remove_dir_all(dir)?;
        }
    }
    Ok(())
}
