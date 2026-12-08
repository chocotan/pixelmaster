use super::*;
use anyhow::{bail, Result};
use pm_gpu_engine::export::{portrait_checkpoint::CheckpointMemory, SourceWindow};
use pm_render_contract::RenderExtent;
fn build_pyramid(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    ledger: Arc<Ledger>,
    e: &ConsumerEpoch,
    source: &mut FileReader,
    dir: &std::path::Path,
) -> PyramidCandidate {
    let n = MoisturePlan::new(
        e.pyramid.prepared.key.canvas[0],
        e.pyramid.prepared.key.canvas[1],
        &MoistureParams {
            face_amount: f32::from_bits(e.amount_bits[0]),
            body_amount: f32::from_bits(e.amount_bits[1]),
            ..Default::default()
        },
        MaskCoverage::Present,
    )
    .unwrap();
    let plan = PyramidPlan::new(e.pyramid.clone(), 97, &n).unwrap();
    let mut working = PreMoistureWorking::new(source, e.pyramid.clone()).unwrap();
    plan.run(ctx, pool, &mut working, dir, ledger, |_| Ok(()))
        .unwrap()
}
#[test]
fn keys_refuse_every_real_dependency_change() {
    let e = epoch(65, 67, 33, 34, MaskProjection::SourceFields, 28., 92.);
    for i in 0..22 {
        let mut stale = e.clone();
        match i {
            0 => stale.pyramid.working_revision += 1,
            1 => stale.pyramid.upstream_params[0] ^= 1,
            2 => stale.pyramid.upstream_arithmetic[0] ^= 1,
            3 => stale.pyramid.prepared.key.source_revision += 1,
            4 => stale.pyramid.prepared.key.mask_revision += 1,
            5 => stale.pyramid.prepared.key.geometry_revision += 1,
            6 => stale.mask.identity.0 += 1,
            7 => stale.mask.identity.1 += 1,
            8 => stale.mask.extent.width += 1,
            9 => stale.fields.as_mut().unwrap().identity.0 += 1,
            10 => stale.fields.as_mut().unwrap().identity.1 += 1,
            11 => stale.projection = MaskProjection::OriginalCanvas,
            12 => stale.amount_bits[0] = 43f32.to_bits(),
            13 => stale.amount_bits[1] = 81f32.to_bits(),
            14 => stale.output_revision += 1,
            15 => stale.device_revision += 1,
            16 => stale.source_hash[0] ^= 1,
            17 => stale.rules8_current[0] ^= 1,
            18 => stale.provider_hash[0] ^= 1,
            19 => stale.model_hash[0] ^= 1,
            20 => stale.shader_hash[0] ^= 1,
            _ => stale.pyramid.prepared.prepared_revision += 1,
        }
        assert!(e.require(&stale).is_err(), "unkeyed dependency {i}");
    }
}
#[test]
#[ignore = "GPU + Native padding65 fixture"]
fn failure_matrix_preserves_accepted_reader_and_shared_quotas() {
    let ctx = GpuContext::new().unwrap();
    let ledger = Arc::new(Ledger::unlimited());
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let base = private(&root().join(format!("faults-{}", std::process::id())));
    let fixture = root().join("padding65");
    let mut e = epoch(65, 67, 33, 34, MaskProjection::OriginalCanvas, 28., 92.);
    pin_epoch(&mut e, &fixture);
    let plan = ConsumerPlan::new(e.clone(), 97).unwrap();
    let olddir = private(&base.join("old"));
    let mut w = FileReader::new(
        &fixture.join("working.rgba8"),
        e.pyramid.working_descriptor(),
        4,
    );
    let old_pyramid = build_pyramid(&ctx, &mut pool, ledger.clone(), &e, &mut w, &olddir);
    let mut m = FileReader::new(&fixture.join("mask.rgba8"), e.mask, 4);
    let mut f = FileReader::new(&fixture.join("fields.f32"), e.fields.unwrap(), 16);
    let mut inputs = ConsumerInputs {
        working: &mut w,
        mask: &mut m,
        fields: Some(&mut f),
    };
    let old = plan
        .run(
            &ctx,
            &mut pool,
            old_pyramid,
            &mut inputs,
            &olddir,
            ledger.clone(),
            |_, _| Ok(()),
        )
        .unwrap();
    let mut accepted = None;
    old.accept(
        &ctx,
        &e,
        &inputs,
        |_, _| Ok(()),
        |c| {
            accepted = Some(c);
            Ok(())
        },
    )
    .unwrap();
    drop(inputs);
    let baseline = {
        let mut r = accepted.as_mut().unwrap().working().unwrap();
        let mut b = vec![0; 65 * 67 * 4];
        r.read_window(
            SourceWindow {
                origin: [0, 0],
                extent: RenderExtent {
                    width: 65,
                    height: 67,
                },
            },
            &mut b,
        )
        .unwrap();
        b
    };
    let retained = *ledger.state.lock().unwrap();
    let oldfiles = fs::read_dir(&olddir).unwrap().count();
    let mut faults = vec![
        "ledger-identity",
        "host-quota",
        "disk-quota",
        "gpu-oom",
        "source-io",
        "mask-io",
        "fields-io",
        "source-revision",
        "newfile-conflict",
        "accept-stale",
        "accept-rules8",
        "accept-cancel",
        "accept-file-modified",
        "accept-file-missing",
        "accept-shortread",
        "accept-other-device",
        "accept-working-modified",
        "accept-mask-missing",
        "accept-fields-shortread",
        "accept-pyramid-modified",
        "accept-pyramid-missing",
        "mask-revision",
        "fields-revision",
        "wrong-working",
    ];
    faults.extend([
        "cancel-init",
        "cancel-refine",
        "cancel-clean",
        "cancel-top",
        "cancel-direction",
        "cancel-majority",
        "cancel-directed",
        "cancel-up",
        "cancel-mask_gather",
        "cancel-finish",
        "cancel-upload",
        "cancel-submit",
    ]);
    let mut reports = vec![];
    for fault in faults {
        let dir = private(&base.join(fault));
        let input_dir = if matches!(
            fault,
            "accept-working-modified" | "accept-mask-missing" | "accept-fields-shortread"
        ) {
            let input_dir = private(&base.join(format!("{fault}-inputs")));
            for name in ["working.rgba8", "mask.rgba8", "fields.f32"] {
                fs::copy(fixture.join(name), input_dir.join(name)).unwrap();
            }
            input_dir
        } else {
            fixture.clone()
        };
        let mut source = FileReader::new(
            &input_dir.join("working.rgba8"),
            e.pyramid.working_descriptor(),
            4,
        );
        let pyramid = build_pyramid(&ctx, &mut pool, ledger.clone(), &e, &mut source, &dir);
        let mut mask = FileReader::new(&input_dir.join("mask.rgba8"), e.mask, 4);
        let mut fields = FileReader::new(&input_dir.join("fields.f32"), e.fields.unwrap(), 16);
        if fault == "source-io" {
            source.fail_after = Some(source.reads + 1);
        }
        if fault == "source-revision" {
            source.revise_after = Some(source.reads + 1);
        }
        if fault == "mask-io" {
            mask.fail_after = Some(1);
        }
        if fault == "fields-io" {
            fields.fail_after = Some(1);
        }
        if fault == "mask-revision" {
            mask.descriptor.identity.1 += 1;
        }
        if fault == "fields-revision" {
            fields.descriptor.identity.1 += 1;
        }
        if fault == "wrong-working" {
            source.descriptor = e.pyramid.prepared.descriptor(false);
        }
        let memory = plan.memory_plan().unwrap();
        let charged = *ledger.state.lock().unwrap();
        if fault == "host-quota" {
            ledger.limits.lock().unwrap().0 = charged.0 + memory.host_bytes - 1;
        }
        if fault == "disk-quota" {
            ledger.limits.lock().unwrap().1 = charged.1 + memory.spool_bytes - 1;
        }
        let gpu_pressure = if fault == "gpu-oom" {
            Some(
                pool.reserve_external(DEFAULT_TEXTURE_BUDGET - memory.buffer_bytes + 1)
                    .unwrap(),
            )
        } else {
            None
        };
        let conflict = dir.join("moisture-05-init.words");
        if fault == "newfile-conflict" {
            fs::write(&conflict, b"foreign sentinel").unwrap();
        }
        let mut inputs = ConsumerInputs {
            working: &mut source,
            mask: &mut mask,
            fields: Some(&mut fields),
        };
        let mut gpu_checks = 0;
        let foreign_ledger = Arc::new(Ledger::unlimited());
        *foreign_ledger.limits.lock().unwrap() = (0, 0);
        let call_ledger = if fault == "ledger-identity" {
            foreign_ledger.clone()
        } else {
            ledger.clone()
        };
        let result = plan.run(
            &ctx,
            &mut pool,
            pyramid,
            &mut inputs,
            &dir,
            call_ledger,
            |_, event| {
                if event.point == ConsumerPoint::GpuProgress {
                    if fault == format!("cancel-{}", event.entry) {
                        bail!("injected entry cancellation");
                    }
                    gpu_checks += 1;
                    if fault == "cancel-upload" && gpu_checks == 3
                        || fault == "cancel-submit" && gpu_checks == 5
                    {
                        bail!("injected in-flight cancellation");
                    }
                }
                Ok(())
            },
        );
        let mut attacked_guard: Option<(std::path::PathBuf,bool)> = None;
        let result: Result<()> = if fault.starts_with("accept-") {
            let mut candidate = result.unwrap();
            let mut current = e.clone();
            if fault == "accept-stale" {
                current.amount_bits[0] = 31f32.to_bits();
            }
            if fault == "accept-rules8" {
                current.rules8_current[0] ^= 1;
            }
            if matches!(
                fault,
                "accept-file-modified" | "accept-file-missing" | "accept-shortread"
            ) {
                let p = candidate.working().unwrap().path().to_owned();
                #[cfg(target_os="linux")]
                {
                    if fault == "accept-file-missing" {
                        assert!(fs::remove_file(&p).is_err());
                        std::os::unix::fs::symlink("unreachable-backing",&p).unwrap();
                    } else {fs::write(&p,b"changed").unwrap();}
                    attacked_guard=Some((p.clone(),fault == "accept-file-missing"));
                }
                #[cfg(not(target_os="linux"))]
                if fault == "accept-file-missing" {
                    fs::remove_file(p).unwrap();
                } else if fault == "accept-shortread" {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(p)
                        .unwrap()
                        .set_len(7)
                        .unwrap();
                } else {
                    fs::write(p, b"changed").unwrap();
                }
            }
            if fault == "accept-working-modified" {
                fs::write(input_dir.join("working.rgba8"), b"changed").unwrap();
            }
            if fault == "accept-mask-missing" {
                fs::remove_file(input_dir.join("mask.rgba8")).unwrap();
            }
            if fault == "accept-fields-shortread" {
                fs::OpenOptions::new()
                    .write(true)
                    .open(input_dir.join("fields.f32"))
                    .unwrap()
                    .set_len(7)
                    .unwrap();
            }
            if fault == "accept-pyramid-modified" {
                let p=dir.join("moisture-level-0.native2word");
                fs::write(&p, b"changed").unwrap();
                #[cfg(target_os="linux")]
                {attacked_guard=Some((p,false));}
            }
            if fault == "accept-pyramid-missing" {
                let p=dir.join("moisture-level-0.native2word");
                #[cfg(target_os="linux")]
                {
                    assert!(fs::remove_file(&p).is_err());
                    std::os::unix::fs::symlink("unreachable-backing",&p).unwrap();
                    attacked_guard=Some((p,true));
                }
                #[cfg(not(target_os="linux"))]
                fs::remove_file(p).unwrap();
            }
            if fault == "accept-other-device" {
                let other = GpuContext::new().unwrap();
                candidate.accept(
                    &other,
                    &current,
                    &inputs,
                    |_, _| Ok(()),
                    |c| {
                        accepted = Some(c);
                        Ok(())
                    },
                )
            } else {
                candidate.accept(
                    &ctx,
                    &current,
                    &inputs,
                    |_, _| {
                        if fault == "accept-cancel" {
                            bail!("cancel under publication lock");
                        }
                        Ok(())
                    },
                    |c| {
                        accepted = Some(c);
                        Ok(())
                    },
                )
            }
        } else {
            result.map(|_| ())
        };
        assert!(result.is_err(), "negative failure not exercised {fault}");
        assert_eq!(*foreign_ledger.state.lock().unwrap(), (0, 0));
        if fault == "ledger-identity" {
            assert!(result
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("same Arc ledger"));
            assert_eq!(gpu_checks, 0, "foreign ledger reached GPU work");
        }
        assert_eq!(
            *ledger.state.lock().unwrap(),
            retained,
            "quota changed after {fault}"
        );
        assert_eq!(fs::read_dir(&olddir).unwrap().count(), oldfiles);
        let mut r = accepted.as_mut().unwrap().working().unwrap();
        let mut b = vec![0; baseline.len()];
        r.read_window(
            SourceWindow {
                origin: [0, 0],
                extent: RenderExtent {
                    width: 65,
                    height: 67,
                },
            },
            &mut b,
        )
        .unwrap();
        assert_eq!(b, baseline, "old accepted unreadable after {fault}");
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            usize::from(fault == "newfile-conflict")+usize::from(attacked_guard.is_some())
        );
        if let Some((p,symlink))=attacked_guard {
            if symlink {assert!(fs::symlink_metadata(&p).unwrap().is_symlink());}
            else {assert_eq!(fs::read(&p).unwrap(),b"changed");}
            fs::remove_file(p).unwrap();
        }
        if fault == "newfile-conflict" {
            assert_eq!(fs::read(&conflict).unwrap(), b"foreign sentinel");
            fs::remove_file(conflict).unwrap();
        }
        drop(gpu_pressure);
        *ledger.limits.lock().unwrap() = (u64::MAX, u64::MAX);
        assert_eq!(pool.allocated_bytes(), 0);
        reports.push(format!("\"{fault}\""));
    }
    // Actual destroyed device rejected at entry, while old accepted bytes survive.
    let dead = GpuContext::new().unwrap();
    dead.device.destroy();
    dead.device.poll(wgpu::Maintain::Wait);
    let dir = private(&base.join("dead-device"));
    let pyramid = build_pyramid(&ctx, &mut pool, ledger.clone(), &e, &mut w, &dir);
    let mut inputs = ConsumerInputs {
        working: &mut w,
        mask: &mut m,
        fields: Some(&mut f),
    };
    assert!(plan
        .run(
            &dead,
            &mut pool,
            pyramid,
            &mut inputs,
            &dir,
            ledger.clone(),
            |_, _| Ok(())
        )
        .is_err());
    assert_eq!(*ledger.state.lock().unwrap(), retained);
    reports.push("\"device-lost\"".into());
    drop(accepted);
    assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
    fs::write(root().join("fault-report.json"),format!("{{\"old_accepted_read_after_every_failure\":true,\"same_arc_ledger\":true,\"failures\":[{}]}}\n",reports.join(","))).unwrap();
}
#[test]
#[ignore = "GPU + private ownership retention QA"]
fn unknown_delete_identity_retains_file_and_disk_charge() {
    let ctx = GpuContext::new().unwrap();
    let ledger = Arc::new(Ledger::unlimited());
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let e = epoch(1, 1, 1, 1, MaskProjection::OriginalCanvas, 100., 73.);
    let plan = ConsumerPlan::new(e.clone(), 97).unwrap();
    let dir = private(&root().join(format!("ownership-{}", std::process::id())));
    let fixture = root().join("one");
    let mut w = FileReader::new(
        &fixture.join("working.rgba8"),
        e.pyramid.working_descriptor(),
        4,
    );
    let pyramid = build_pyramid(&ctx, &mut pool, ledger.clone(), &e, &mut w, &dir);
    let mut m = FileReader::new(&fixture.join("mask.rgba8"), e.mask, 4);
    let mut f = FileReader::new(&fixture.join("fields.f32"), e.fields.unwrap(), 16);
    let mut inputs = ConsumerInputs {
        working: &mut w,
        mask: &mut m,
        fields: Some(&mut f),
    };
    let mut c = plan
        .run(
            &ctx,
            &mut pool,
            pyramid,
            &mut inputs,
            &dir,
            ledger.clone(),
            |_, _| Ok(()),
        )
        .unwrap();
    let original = c.working().unwrap().path().to_owned();
    let unknown = dir.join("quarantined.words");
    #[cfg(target_os="linux")]
    assert!(fs::rename(&original,&unknown).is_err());
    #[cfg(not(target_os="linux"))]
    fs::rename(&original, &unknown).unwrap();
    fs::write(&original, b"foreign sentinel").unwrap();
    assert!(c.working().is_err());
    drop(c);
    assert_eq!(unknown.exists(),!cfg!(target_os="linux"));
    assert_eq!(fs::read(&original).unwrap(), b"foreign sentinel");
    let retained = *ledger.state.lock().unwrap();
    let memory: CheckpointMemory = plan.memory_plan().unwrap();
    assert_eq!(retained, if cfg!(target_os="linux") {(0,0)} else {(memory.host_bytes, memory.spool_bytes)});
    fs::write(root().join("ownership-report.json"),format!("{{\"anonymous_backing_unreachable\":{},\"unknown_file_retained\":{},\"foreign_file_untouched\":true,\"retained_host_bytes\":{},\"retained_disk_bytes\":{}}}\n",cfg!(target_os="linux"),!cfg!(target_os="linux"),retained.0,retained.1)).unwrap();
}
