use super::support::*;
use crate::{
    export::{portrait_checkpoint::CheckpointMemory, SourceReader},
    portrait_stream::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::fs;

fn output_bytes(candidate: &mut StreamCandidate<'_>) -> Vec<u8> {
    let mut reader=candidate.output().unwrap();let extent=reader.descriptor().extent;
    let mut bytes=vec![0;extent.pixels() as usize*16];
    for y in 0..extent.height {for x in (0..extent.width).step_by(32) {
        let width=32.min(extent.width-x);let start=(y as usize*extent.width as usize+x as usize)*16;
        reader.read_window(crate::export::SourceWindow{origin:[x,y],extent:pm_render_contract::RenderExtent{width,height:1}},&mut bytes[start..start+width as usize*16]).unwrap();
    }}bytes
}

#[test]
fn all_epoch_materials_are_current_guarded() {
    let c = case("photo-moist-positive-clarity");
    let base = &c.epoch;
    let mut mutations = Vec::new();
    macro_rules! change {
        ($e:expr) => {{
            let mut e = base.clone();
            $e(&mut e);
            mutations.push(e);
        }};
    }
    change!(|e: &mut StreamEpoch| e.prepared.key.source_id += 1);
    change!(|e: &mut StreamEpoch| e.prepared.key.source_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.key.mask_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.key.geometry_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.key.repair_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.analysis_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.prepared_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.mip_revision += 1);
    change!(|e: &mut StreamEpoch| e.prepared.mip_level += 1);
    change!(|e: &mut StreamEpoch| e.prepared.mip_extent.width += 1);
    change!(|e: &mut StreamEpoch| e.source.identity.1 += 1);
    change!(|e: &mut StreamEpoch| e.fields.identity.1 += 1);
    change!(|e: &mut StreamEpoch| e.face_body.identity.1 += 1);
    change!(|e: &mut StreamEpoch| e.occupancy.identity.1 += 1);
    change!(|e: &mut StreamEpoch| e.semantics.as_mut().unwrap().revision += 1);
    change!(|e: &mut StreamEpoch| e.statistics.active_face = 0);
    change!(|e: &mut StreamEpoch| e.output_revision += 1);
    change!(|e: &mut StreamEpoch| e.params_bits[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.source[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.provider[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.model[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.executable[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.assets[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.shader[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.ai_aux[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.tensor[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.upstream_params[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.rules8_current[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.pins.device_revision += 1);
    change!(|e: &mut StreamEpoch| e.moisture.as_mut().unwrap().pyramid.working_revision += 1);
    change!(|e: &mut StreamEpoch| e.moisture.as_mut().unwrap().pyramid.upstream_arithmetic[0] ^= 1);
    change!(|e: &mut StreamEpoch| e.moisture.as_mut().unwrap().amount_bits[0] ^= 1);
    for stale in &mutations {
        assert!(base.require(stale).is_err());
    }
    assert_eq!(mutations.len(), 32);
}
#[test]
#[ignore = "real GPU cancellation, stale, IO, OOM, accepted-frame preservation"]
fn failures_keep_old_accepted_and_release_owned_stages() {
    let ctx = GpuContext::new().unwrap();
    let mut c = case("photo-all-100");
    let plan = c.plan(64);
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let resident = pool.reserve_external(65536).unwrap();
    let (counts, ledger) = ledger();
    let base = qa().join(format!("faults-{}", std::process::id()));
    fs::create_dir_all(&base).unwrap();
    let dir = base.join("accepted");
    fs::create_dir(&dir).unwrap();
    let epoch = c.epoch.clone();
    let mut accepted = Some(
        plan.run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, _| Ok(()),
        )
        .unwrap()
        .accept(&ctx, &epoch, &c.inputs(), |_, _| Ok(()), Ok)
        .unwrap(),
    );
    let old_bytes = output_bytes(accepted.as_mut().unwrap());
    let old_memory = counts.live.lock().unwrap().clone();
    let mut fault_count = 0;
    for (i, point) in [
        StreamPoint::BeforeStage,
        StreamPoint::BeforeGather,
        StreamPoint::GpuProgress,
        StreamPoint::AfterGpu,
        StreamPoint::AfterSeal,
    ]
    .into_iter()
    .enumerate()
    {
        let dir = base.join(format!("point-{i}"));
        fs::create_dir(&dir).unwrap();
        let result = plan.run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, event| {
                anyhow::ensure!(event.point != point, "injected cancellation/current guard");
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        assert_eq!(*counts.live.lock().unwrap(), old_memory);
        assert_eq!(pool.allocated_bytes(), 65536);
        assert_eq!(output_bytes(accepted.as_mut().unwrap()), old_bytes);
        fault_count += 1;
    }
    let dir = base.join("oom");
    fs::create_dir(&dir).unwrap();
    *counts.deny.lock().unwrap() = true;
    assert!(plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, _| Ok(())
        )
        .is_err());
    *counts.deny.lock().unwrap() = false;
    assert_eq!(*counts.live.lock().unwrap(), old_memory);
    fault_count += 1;
    let tiny = pool
        .reserve_external(DEFAULT_TEXTURE_BUDGET - 65536)
        .unwrap();
    assert!(plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, _| Ok(())
        )
        .is_err());
    drop(tiny);
    assert_eq!(*counts.live.lock().unwrap(), old_memory);
    fault_count += 1;
    let missing = base.join("missing");
    assert!(plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &missing,
            ledger.clone(),
            |_, _| Ok(())
        )
        .is_err());
    assert!(!missing.exists());
    fault_count += 1;
    for (i, stale) in [false, true].into_iter().enumerate() {
        let dir = base.join(format!("publish-{i}"));
        fs::create_dir(&dir).unwrap();
        let candidate = plan
            .run(
                &ctx,
                &mut pool,
                &mut c.inputs(),
                &dir,
                ledger.clone(),
                |_, _| Ok(()),
            )
            .unwrap();
        let mut current = epoch.clone();
        if stale {
            current.pins.rules8_current[0] ^= 1;
        }
        let mut published = false;
        let result = candidate.accept(
            &ctx,
            &current,
            &c.inputs(),
            |_, _| {
                anyhow::ensure!(stale, "injected publish cancellation");
                Ok(())
            },
            |candidate| {
                published = true;
                accepted = Some(candidate);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!published);
        assert_eq!(output_bytes(accepted.as_mut().unwrap()), old_bytes);
        assert_eq!(*counts.live.lock().unwrap(), old_memory);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fault_count += 1;
    }
    let dir = base.join("output-io");
    fs::create_dir(&dir).unwrap();
    let mut candidate = plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, _| Ok(()),
        )
        .unwrap();
    let path = candidate.output().unwrap().path().to_owned();
    #[cfg(target_os="linux")]
    {assert!(fs::OpenOptions::new().write(true).open(&path).is_err());fs::write(&path,b"foreign short output").unwrap();}
    #[cfg(not(target_os="linux"))]
    {let file = fs::OpenOptions::new().write(true).open(&path).unwrap();file.set_len(16).unwrap();}
    let mut published = false;
    assert!(candidate
        .accept(
            &ctx,
            &epoch,
            &c.inputs(),
            |_, _| Ok(()),
            |_| {
                published = true;
                Ok(())
            }
        )
        .is_err());
    assert!(!published);
    #[cfg(target_os="linux")]
    {assert_eq!(fs::read(&path).unwrap(),b"foreign short output");fs::remove_file(&path).unwrap();}
    assert_eq!(*counts.live.lock().unwrap(), old_memory);
    fault_count += 1;
    let source_copy = base.join("mutable-source.f32");
    let original_source_path = c.source.path.clone();
    fs::copy(&original_source_path, &source_copy).unwrap();
    c.source = Reader::open(&source_copy, c.epoch.source, 16);
    let dir = base.join("source-io");
    fs::create_dir(&dir).unwrap();
    let mut invalidated = false;
    assert!(plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, event| {
                if event.point == StreamPoint::AfterGpu && !invalidated {
                    invalidated = true;
                    fs::OpenOptions::new()
                        .write(true)
                        .open(&source_copy)?
                        .set_len(16)?;
                }
                Ok(())
            }
        )
        .is_err());
    assert!(invalidated);
    assert_eq!(*counts.live.lock().unwrap(), old_memory);
    assert_eq!(output_bytes(accepted.as_mut().unwrap()), old_bytes);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    c.source = Reader::open(&original_source_path, c.epoch.source, 16);
    fault_count += 1;
    let dir = base.join("wrong-device");
    fs::create_dir(&dir).unwrap();
    let candidate = plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger.clone(),
            |_, _| Ok(()),
        )
        .unwrap();
    let different = GpuContext::new().unwrap();
    let mut published = false;
    assert!(candidate
        .accept(
            &different,
            &epoch,
            &c.inputs(),
            |_, _| Ok(()),
            |_| {
                published = true;
                Ok(())
            }
        )
        .is_err());
    assert!(!published);
    assert_eq!(*counts.live.lock().unwrap(), old_memory);
    fault_count += 1;
    assert_eq!(output_bytes(accepted.as_mut().unwrap()), old_bytes);
    pool.trim(true);
    assert_eq!(pool.allocated_bytes(), 65536);
    drop(accepted);
    drop(resident);
    assert_eq!(*counts.live.lock().unwrap(), CheckpointMemory::default());
    assert_eq!(pool.allocated_bytes(), 0);
    fs::write(base.join("report.json"),format!("{{\"gpu_faults\":{fault_count},\"epoch_mutations\":32,\"old_accepted_sha_preserved\":true,\"live_after_cleanup\":0}}\n")).unwrap();
}
#[test]
#[ignore = "real GPU foreign-file ownership/retained disk charge"]
fn foreign_output_identity_is_not_deleted_and_retains_lease() {
    let ctx = GpuContext::new().unwrap();
    let mut c = case("photo-all-100");
    let plan = c.plan(64);
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let (counts, ledger) = ledger();
    let dir = qa().join(format!("foreign-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mut candidate = plan
        .run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &dir,
            ledger,
            |_, _| Ok(()),
        )
        .unwrap();
    let path = candidate.output().unwrap().path().to_owned();
    let owned = dir.join("owned-held.f32");
    #[cfg(target_os="linux")]
    assert!(fs::rename(&path,&owned).is_err());
    #[cfg(not(target_os="linux"))]
    fs::rename(&path, &owned).unwrap();
    fs::write(&path, b"foreign").unwrap();
    assert!(candidate.output().is_err());
    drop(candidate);
    assert_eq!(fs::read(&path).unwrap(), b"foreign");
    assert_eq!(owned.is_file(),!cfg!(target_os="linux"));
    let memory = counts.live.lock().unwrap().clone();
    assert_eq!(memory.spool_bytes, if cfg!(target_os="linux") {0} else {c.epoch.source.extent.pixels() * 16});
    assert_eq!(memory.host_bytes, 0);
    assert_eq!(pool.allocated_bytes(), 0);
    fs::remove_file(path).unwrap();
    #[cfg(not(target_os="linux"))]
    fs::remove_file(owned).unwrap();
}
