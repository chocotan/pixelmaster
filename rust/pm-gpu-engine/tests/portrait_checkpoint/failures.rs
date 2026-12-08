use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
static ID: AtomicU64 = AtomicU64::new(0);
pub(super) fn directory(label: &str) -> Result<PathBuf> {
    let p = root().join("resource-lifetime").join(format!(
        "test-{label}-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&p)?;
    Ok(p)
}
#[cfg(all(unix,not(target_os="linux")))]
#[test]
fn private_spool_rejects_partial_unordered_alias_and_mutated_bytes() -> Result<()> {
    let dir = directory("spool")?;
    let e = epoch(2, 2);
    let path = dir.join("private.rgba8");
    let mut spool = ByteSpool::create(&path, e.descriptor(false), 1, None)?;
    let pixel = |x, y| SourceWindow {
        origin: [x, y],
        extent: RenderExtent {
            width: 1,
            height: 1,
        },
    };
    assert!(spool.read_window(pixel(0, 0), &mut [0; 4]).is_err());
    assert!(spool.seal().is_err());
    assert!(spool.write_next(pixel(1, 0), &[1, 2, 3, 0]).is_err());
    assert!(spool.write_next(pixel(0, 0), &[1, 2, 3, 1]).is_err());
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        spool.write_next(pixel(x, y), &[1, 2, 3, 0])?;
    }
    spool.seal()?;
    assert!(spool.seal().is_err());
    assert!(spool.write_next(pixel(0, 0), &[1, 2, 3, 0]).is_err());
    assert_eq!(tight(&mut spool, pixel(1, 1))?, [1, 2, 3, 0]);
    #[cfg(unix)]
    {
        let alias = dir.join("alias.rgba8");
        fs::hard_link(spool.path(), &alias)?;
        assert!(tight(&mut spool, pixel(0, 0)).is_err());
        fs::remove_file(alias)?;
    }
    fs::write(spool.path(), [0u8; 3])?;
    assert!(tight(&mut spool, pixel(0, 0)).is_err());
    drop(spool);
    assert!(!path.exists());
    #[cfg(unix)]
    {
        let spool = ByteSpool::create(&path, e.descriptor(false), 1, None)?;
        let moved = dir.join("moved-private.rgba8");
        fs::rename(&path, &moved)?;
        fs::write(&path, b"foreign accepted data")?;
        drop(spool);
        assert_eq!(fs::read(&path)?, b"foreign accepted data");
        fs::remove_file(path)?;
        fs::remove_file(moved)?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}
#[test]
#[ignore = "real selected GPU; resource-lifetime targeted verification"]
fn retained_checkpoint_cumulative_disk_quota() -> Result<()> {
    let ctx = GpuContext::new()?;
    eprintln!(
        "resource GPU: {} / {}",
        ctx.identity.name, ctx.identity.backend
    );
    let e = epoch(2, 2);
    let plan = CheckpointPlan::new(e.clone(), 1, MaskCoverage::Present)?;
    let image_bytes = e.descriptor(false).extent.pixels() * 4;
    let ledger = Ledger::new();
    ledger.state.lock().unwrap().disk = 6 * image_bytes;
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let first_dir = directory("quota-first")?;
    let second_dir = directory("quota-second")?;
    let make = || {
        (
            Reader::new(e.descriptor(false), &[79; 16], 3),
            Reader::new(e.descriptor(true), &[135; 16], 5),
        )
    };
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let first = plan.run(
        &ctx,
        &mut pool,
        &mut input,
        &first_dir,
        ledger.clone(),
        |_| Ok(()),
    )?;
    let first = first.accept(&ctx, &e, Ok)?;
    assert_eq!(
        ledger.state().live,
        (1 << 20) + plan.memory_plan()?.host_bytes
    );
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let second = plan.run(
        &ctx,
        &mut pool,
        &mut input,
        &second_dir,
        ledger.clone(),
        |_| Ok(()),
    );
    let physical: u64 = fs::read_dir(&first_dir)?
        .chain(fs::read_dir(&second_dir)?)
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum();
    eprintln!("quota scene: image_B={image_bytes}, quota_6B={}, retained_files_bytes={physical}, ledger_live_disk={}, second_accepted={}", ledger.state().disk, ledger.state().live_disk, second.is_ok());
    assert!(
        second.is_err(),
        "second accepted while the first four spools remain live: {physical} > {} disk bytes",
        ledger.state().disk
    );
    assert_eq!(ledger.state().live_disk, 6 * image_bytes);
    assert_eq!(fs::read_dir(&first_dir)?.count(), if cfg!(target_os="linux") {0} else {4});
    // Failed replacement jobs share the accepted result's actual caller ledger.
    ledger.state.lock().unwrap().disk = 12 * image_bytes;
    for mode in 0..3 {
        let (mut s, mut m) = make();
        if mode == 1 {
            s.fail = Some(1);
        }
        let mut input =
            PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
        let mut calls = 0;
        let result = plan.run(
            &ctx,
            &mut pool,
            &mut input,
            &second_dir,
            ledger.clone(),
            |_| {
                calls += 1;
                ensure!(mode != 0 || calls != 8, "cancel after submit");
                Ok(())
            },
        );
        if mode == 2 {
            assert!(result?
                .accept(&ctx, &e, |_| -> Result<()> {
                    anyhow::bail!("parent rejected candidate")
                })
                .is_err());
        } else {
            assert!(result.is_err());
        }
        assert_eq!(ledger.state().live_disk, 6 * image_bytes);
        assert!(fs::read_dir(&second_dir)?.next().is_none());
    }
    *ledger.cleanup_paths.lock().unwrap() = fs::read_dir(&first_dir)?
        .map(|entry| entry.unwrap().path())
        .collect();
    drop(first);
    assert_eq!(ledger.state().live_disk, 0);
    assert!(fs::read_dir(&first_dir)?.next().is_none());
    ledger.state.lock().unwrap().disk = 6 * image_bytes;
    let third = plan.run(
        &ctx,
        &mut pool,
        &mut input,
        &second_dir,
        ledger.clone(),
        |_| Ok(()),
    )?;
    assert_eq!(ledger.state().live_disk, 6 * image_bytes);
    *ledger.cleanup_paths.lock().unwrap() = fs::read_dir(&second_dir)?
        .map(|entry| entry.unwrap().path())
        .collect();
    drop(third);
    assert_eq!(ledger.state().live_disk, 0);
    assert_eq!(ledger.state().reserves, ledger.state().releases);
    assert_eq!(ledger.state().live, 1 << 20);
    eprintln!(
        "quota recovered: live_disk=0, all files removed before release, reserves={}",
        ledger.state().reserves
    );
    fs::remove_dir(first_dir)?;
    fs::remove_dir(second_dir)?;
    Ok(())
}
fn run_failure(
    ctx: &GpuContext,
    plan: &CheckpointPlan,
    source: &mut Reader,
    masks: &mut Reader,
    pool: &mut TexturePool,
    ledger: &std::sync::Arc<Ledger>,
    dir: &Path,
    cancel: Option<u64>,
) -> Result<()> {
    let e = plan.epoch().clone();
    let mut input =
        PreparedCanvas::new(source, MaskCanvasSourceReader::new(masks, &e)?, e.clone())?;
    let before = pool.allocated_bytes();
    let mut calls = 0;
    let result = plan.run(ctx, pool, &mut input, dir, ledger.clone(), |current| {
        calls += 1;
        ensure!(cancel != Some(calls), "injected cancellation/stale guard");
        e.require(current)
    });
    assert!(result.is_err(), "expected failure");
    assert_eq!(pool.allocated_bytes(), before);
    assert_eq!(ledger.state().live, 1 << 20);
    assert_eq!(ledger.state().live_disk, 0);
    assert_eq!(ledger.state().reserves, ledger.state().releases);
    assert!(
        fs::read_dir(dir)?.next().is_none(),
        "failed candidate files leaked"
    );
    Ok(())
}
#[test]
#[ignore = "real selected GPU; use ml/tools/verify_portrait_checkpoint.sh"]
fn real_gpu_errors_budgets_cancellation_and_old_checkpoint_are_transactional() -> Result<()> {
    let ctx = GpuContext::new()?;
    let e = epoch(17, 13);
    let plan = CheckpointPlan::new(e.clone(), 7, MaskCoverage::Present)?;
    let pixels = 17 * 13;
    let source: Vec<_> = (0..pixels)
        .flat_map(|i| [(i * 17) as u8, (i * 11) as u8, (i * 29) as u8, 0])
        .collect();
    let masks = vec![147; pixels * 4];
    let make = || {
        (
            Reader::new(e.descriptor(false), &source, 5),
            Reader::new(e.descriptor(true), &masks, 9),
        )
    };
    let dir = directory("failures")?;
    for cancel in [1, 2, 4, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 35] {
        let (mut s, mut m) = make();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_assets(8192)?;
        run_failure(
            &ctx,
            &plan,
            &mut s,
            &mut m,
            &mut pool,
            &mut Ledger::new(),
            &dir,
            Some(cancel),
        )?;
    }
    for mask in [false, true] {
        for stale in [false, true] {
            let (mut s, mut m) = make();
            let reader = if mask { &mut m } else { &mut s };
            if stale {
                reader.stale = Some(1)
            } else {
                reader.fail = Some(1)
            };
            run_failure(
                &ctx,
                &plan,
                &mut s,
                &mut m,
                &mut TexturePool::new(DEFAULT_TEXTURE_BUDGET),
                &mut Ledger::new(),
                &dir,
                None,
            )?;
        }
    }
    let (mut s, mut m) = make();
    run_failure(
        &ctx,
        &plan,
        &mut s,
        &mut m,
        &mut TexturePool::new(1024),
        &mut Ledger::new(),
        &dir,
        None,
    )?;
    let mut ledger = Ledger::new();
    ledger.state.lock().unwrap().limit = ledger.state().live;
    let (mut s, mut m) = make();
    run_failure(
        &ctx,
        &plan,
        &mut s,
        &mut m,
        &mut TexturePool::new(DEFAULT_TEXTURE_BUDGET),
        &mut ledger,
        &dir,
        None,
    )?;
    let mut ledger = Ledger::new();
    ledger.state.lock().unwrap().disk = 0;
    let (mut s, mut m) = make();
    run_failure(
        &ctx,
        &plan,
        &mut s,
        &mut m,
        &mut TexturePool::new(DEFAULT_TEXTURE_BUDGET),
        &mut ledger,
        &dir,
        None,
    )?;
    let memory = plan.memory_plan()?;
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    pool.reserve_assets(DEFAULT_TEXTURE_BUDGET - memory.buffer_bytes - memory.texture_bytes + 1)?;
    let (mut s, mut m) = make();
    run_failure(
        &ctx,
        &plan,
        &mut s,
        &mut m,
        &mut pool,
        &mut Ledger::new(),
        &dir,
        None,
    )?;
    let (mut s, mut m) = make();
    let mask = MaskCanvasSourceReader::new(&mut m, &e)?;
    s.descriptor.extent.width += 1;
    assert!(PreparedCanvas::new(&mut s, mask, e.clone()).is_err());
    let (_, mut m) = make();
    m.descriptor.identity.1 += 1;
    assert!(MaskCanvasSourceReader::new(&mut m, &e).is_err());
    let (mut s, mut m) = make();
    s.descriptor.element_type = pm_render_contract::ElementType::F32;
    assert!(
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone()).is_err()
    );
    // Empty coverage is an explicit bypass and never allocates dummy references.
    let empty = CheckpointPlan::new(e.clone(), 7, MaskCoverage::Empty)?;
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let ledger = Ledger::new();
    let candidate = empty.run(
        &ctx,
        &mut pool,
        &mut input,
        &dir,
        ledger.clone(),
        |_| Ok(()),
    )?;
    assert!(candidate.is_empty());
    assert_eq!(pool.allocated_bytes(), 0);
    drop(candidate);
    // Keep a complete accepted result live while a replacement fails.
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let mut guard_count = 0;
    let mut old = plan.run(&ctx, &mut pool, &mut input, &dir, ledger.clone(), |_| {
        guard_count += 1;
        Ok(())
    })?;
    let full = SourceWindow {
        origin: [0, 0],
        extent: e.descriptor(false).extent,
    };
    let before = tight(old.reference(OriginalReference::Wide).unwrap(), full)?;
    let replacement = directory("replacement")?;
    let (mut s, mut m) = make();
    run_failure(
        &ctx,
        &plan,
        &mut s,
        &mut m,
        &mut pool,
        &mut Ledger::new(),
        &replacement,
        Some(20),
    )?;
    for cancel in [guard_count - 1, guard_count] {
        let (mut s, mut m) = make();
        run_failure(
            &ctx,
            &plan,
            &mut s,
            &mut m,
            &mut pool,
            &mut Ledger::new(),
            &replacement,
            Some(cancel),
        )?;
    }
    assert_eq!(
        before,
        tight(old.reference(OriginalReference::Wide).unwrap(), full)?
    );
    let mut changed = e.clone();
    changed.key.repair_revision += 1;
    let mut called = false;
    assert!(old
        .accept(&ctx, &changed, |_| {
            called = true;
            Ok(())
        })
        .is_err());
    assert!(!called);
    assert!(fs::read_dir(&dir)?.next().is_none());
    // Existing file is create_new protected and never replaced or removed.
    let collision = dir.join("original-stage-00.rgba8");
    fs::write(&collision, b"old accepted checkpoint")?;
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    assert!(plan
        .run(
            &ctx,
            &mut pool,
            &mut input,
            &dir,
            ledger.clone(),
            |_| Ok(())
        )
        .is_err());
    assert_eq!(fs::read(&collision)?, b"old accepted checkpoint");
    fs::remove_file(collision)?;
    // Actual write-time I/O error after a valid private file has been opened.
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let mut injected = false;
    let mut guard_calls = 0;
    let failed = plan.run(&ctx, &mut pool, &mut input, &dir, ledger.clone(), |_| {
        guard_calls += 1;
        let p = dir.join("original-stage-00.rgba8");
        #[cfg(target_os="linux")]
        if guard_calls == 3 {
            assert!(fs::rename(&p, dir.join("removed-open-file")).is_err());
            fs::write(&p, b"foreign write-time collision")?;
            injected = true;
        }
        #[cfg(not(target_os="linux"))]
        if !injected && p.exists() {
            let saved = dir.join("removed-open-file");
            fs::rename(&p, &saved)?;
            fs::remove_file(saved)?;
            injected = true;
        }
        Ok(())
    });
    assert!(failed.is_err() && injected);
    #[cfg(target_os="linux")]
    {
        let foreign=dir.join("original-stage-00.rgba8");
        assert_eq!(fs::read(&foreign)?, b"foreign write-time collision");
        fs::remove_file(foreign)?;
    }
    assert!(fs::read_dir(&dir)?.next().is_none());
    ensure!(
        ledger.state().live == 1 << 20
            && ledger.state().reserves == ledger.state().releases
            && pool.allocated_bytes() == 0,
        "error cleanup"
    );
    let (mut s, mut m) = make();
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, &e)?, e.clone())?;
    let mut tampered = plan.run(
        &ctx,
        &mut pool,
        &mut input,
        &dir,
        ledger.clone(),
        |_| Ok(()),
    )?;
    let tampered_path=tampered.reference(OriginalReference::Fine).unwrap().path().to_owned();
    fs::write(&tampered_path, b"changed")?;
    let mut published = false;
    assert!(tampered
        .accept(&ctx, &e, |_| {
            published = true;
            Ok(())
        })
        .is_err());
    assert!(!published);
    #[cfg(target_os="linux")]
    { assert_eq!(fs::read(&tampered_path)?, b"changed"); fs::remove_file(&tampered_path)?; }
    let lost = GpuContext::new()?;
    lost.device.destroy();
    lost.device.poll(wgpu::Maintain::Wait);
    ensure!(
        lost.check().is_err(),
        "destroyed device did not report loss"
    );
    let (mut s, mut m) = make();
    run_failure(
        &lost,
        &plan,
        &mut s,
        &mut m,
        &mut pool,
        &mut Ledger::new(),
        &dir,
        None,
    )?;
    fs::write(root().join("resource-lifetime/failure-report.json"),"{\"cancel_points\":16,\"source_mask_io_and_stale\":4,\"host_disk_gpu_and_retained_resident_budget\":4,\"bad_extent_key_format\":3,\"empty_bypass\":true,\"old_checkpoint_preserved\":true,\"stale_accept_rejected\":true,\"file_collision_preserved\":true,\"write_time_path_attack_rejected\":true,\"tampered_candidate_accept_rejected\":true,\"destroyed_device_rejected\":true}\n")?;
    let report = root().join("resource-lifetime/failure-report.json");
    fs::copy(report, root().join("failure-report.json"))?;
    fs::remove_dir(dir)?;
    fs::remove_dir(replacement)?;
    Ok(())
}
