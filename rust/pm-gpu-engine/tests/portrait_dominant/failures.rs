use super::*;
#[test]
#[ignore = "real GPU; own frozen Task98 runner"]
fn same_ledger_guards_lifetime_and_failures() -> Result<()> {
    let out = root();
    let dir = out.join(format!("resource-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let ctx = GpuContext::new()?;
    let e = epoch(17, 13);
    let source = vec![79; 17 * 13 * 4];
    let masks = vec![137; 17 * 13 * 4];
    let ledger = Ledger::new();
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    pool.reserve_assets(8192)?;
    let mut cp = checkpoint(&ctx, &mut pool, &e, &source, &masks, &dir, ledger.clone())?;
    let plan = DominantPlan::new(e.clone())?;
    let mut reader = Reader::new(e.descriptor(true), &masks);
    let mut input = DominantInputs::new(&mut cp, &mut reader, &e)?;
    let mut calls = 0;
    let old = plan
        .run(&ctx, &mut pool, &mut input, ledger.clone(), |_| {
            calls += 1;
            Ok(())
        })?
        .accept(&ctx, &e, Ok)?;
    let old_bits = old.value().bytes().to_vec();
    let baseline = ledger.state();
    let pool_base = pool.allocated_bytes();
    let mut failures = 0;
    for cancel in [1, 2, 3, 5, 8, 12, calls / 2, calls - 4, calls - 1, calls] {
        let mut reader = Reader::new(e.descriptor(true), &masks);
        let mut input = DominantInputs::new(&mut cp, &mut reader, &e)?;
        let mut counter = 0;
        assert!(plan
            .run(&ctx, &mut pool, &mut input, ledger.clone(), |_| {
                counter += 1;
                ensure!(counter != cancel, "cancelled stage");
                Ok(())
            })
            .is_err());
        assert_eq!(ledger.state().host, baseline.host);
        assert_eq!(pool.allocated_bytes(), pool_base);
        assert_eq!(old.value().bytes(), old_bits);
        failures += 1;
    }
    for stale in [false, true] {
        for read in [1, 128] {
            let mut reader = Reader::new(e.descriptor(true), &masks);
            if stale {
                reader.stale = Some(read);
            } else {
                reader.fail = Some(read);
            }
            let mut input = DominantInputs::new(&mut cp, &mut reader, &e)?;
            assert!(plan
                .run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))
                .is_err());
            assert_eq!(ledger.state().host, baseline.host);
            assert_eq!(pool.allocated_bytes(), pool_base);
            failures += 1;
        }
    }
    let mut reader = Reader::new(e.descriptor(true), &masks);
    reader.descriptor.extent.width += 1;
    assert!(DominantInputs::new(&mut cp, &mut reader, &e).is_err());
    for field in 0..7 {
        let mut changed = e.clone();
        match field {
            0 => changed.analysis_revision += 1,
            1 => changed.prepared_revision += 1,
            2 => changed.key.mask_revision += 1,
            3 => changed.key.geometry_revision += 1,
            4 => changed.key.repair_revision += 1,
            5 => changed.mip_revision += 1,
            _ => changed.mip_level += 1,
        };
        let mut reader = Reader::new(e.descriptor(true), &masks);
        assert!(DominantInputs::new(&mut cp, &mut reader, &changed).is_err());
    }
    ledger.0.lock().unwrap().host_limit = baseline.host;
    let mut reader = Reader::new(e.descriptor(true), &masks);
    let mut input = DominantInputs::new(&mut cp, &mut reader, &e)?;
    assert!(plan
        .run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))
        .is_err());
    assert_eq!(ledger.state().host, baseline.host);
    ledger.0.lock().unwrap().host_limit = 256 << 20;
    let mut tiny = TexturePool::new(128);
    assert!(plan
        .run(&ctx, &mut tiny, &mut input, ledger.clone(), |_| Ok(()))
        .is_err());
    assert_eq!(ledger.state().host, baseline.host);
    assert_eq!(tiny.allocated_bytes(), 0);
    let mut candidate = plan.run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))?;
    let mut changed = e.clone();
    changed.key.source_revision += 1;
    assert!(candidate.accept(&ctx, &changed, |_| Ok(())).is_err());
    assert_eq!(ledger.state().host, baseline.host);
    candidate = plan.run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))?;
    assert!(candidate
        .accept(&ctx, &e, |_| -> Result<()> {
            anyhow::bail!("parent publish refusal")
        })
        .is_err());
    assert_eq!(ledger.state().host, baseline.host);
    let canonical = DominantPlan::with_arithmetic(e.clone(), crate::passes::portrait_beauty::NativeArithmetic::CanonicalSse41)?;
    assert_eq!(plan.arithmetic(), crate::passes::portrait_beauty::NativeArithmetic::HostFma);
    assert_eq!(canonical.memory_plan(), plan.memory_plan());
    let candidate = canonical.run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))?;
    assert_eq!(candidate.arithmetic(), canonical.arithmetic());
    assert!(candidate.accept(&ctx, &e, |_| Ok(())).is_err());
    assert_eq!(ledger.state().host, baseline.host);
    let candidate = plan.run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))?;
    assert!(candidate.accept_with_arithmetic(&ctx, &e, canonical.arithmetic(), |_| Ok(())).is_err());
    assert_eq!(ledger.state().host, baseline.host);
    let candidate = canonical.run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))?;
    candidate.accept_with_arithmetic(&ctx, &e, canonical.arithmetic(), |accepted| {
        assert_eq!(accepted.arithmetic(), canonical.arithmetic());
        Ok(())
    })?;
    assert_eq!(ledger.state().host, baseline.host);
    let lost = GpuContext::new()?;
    lost.device.destroy();
    lost.device.poll(wgpu::Maintain::Wait);
    assert!(lost.check().is_err());
    assert!(plan
        .run(&lost, &mut pool, &mut input, ledger.clone(), |_| Ok(()))
        .is_err());
    assert_eq!(ledger.state().host, baseline.host);
    // A corrupt private Regional is rejected by its sealed reader, never repaired from a reference.
    let path = cp
        .reference(OriginalReference::Regional)
        .unwrap()
        .path()
        .to_owned();
    fs::write(&path, b"corrupt")?;
    let mut reader = Reader::new(e.descriptor(true), &masks);
    let mut input = DominantInputs::new(&mut cp, &mut reader, &e)?;
    assert!(plan
        .run(&ctx, &mut pool, &mut input, ledger.clone(), |_| Ok(()))
        .is_err());
    assert_eq!(old.value().bytes(), old_bits);
    drop(cp);
    assert_eq!(ledger.state().disk, 0);
    assert_eq!(
        ledger.state().host,
        (1 << 20) + plan.memory_plan().host_bytes
    );
    drop(old);
    assert_eq!(ledger.state().host, 1 << 20);
    assert_eq!(ledger.state().reserves, ledger.state().releases);
    fs::write(out.join("resource-report.json"),format!("{{\"cancel_and_io_stale_checks\":{failures},\"same_ledger_old_result_preserved\":true,\"persistent_host_accounted_after_input_drop\":true,\"stale_accept_and_publish_refusal\":true,\"tiny_gpu_host_budget_and_device_loss\":true,\"corrupt_regional_rejected\":true,\"key_fields\":7}}"))?;
    fs::remove_dir(dir)?;
    Ok(())
}
