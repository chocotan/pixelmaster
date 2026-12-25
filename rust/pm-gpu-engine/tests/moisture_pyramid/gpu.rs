use crate as engine;
#[path = "support.rs"]
mod support;
use super::*;
use crate::{
    export::{portrait_checkpoint::CheckpointLedger, SourceWindow},
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
};
use anyhow::{bail, Result};
use pm_render_contract::RenderExtent;
use std::{
    fs,
    sync::{atomic::AtomicBool, Arc},
};
use support::*;

#[test]
fn epoch_pins_all_working_dependencies() {
    let e = epoch(83, 113);
    for field in 0..15 {
        let mut stale = e.clone();
        match field {
            0 => stale.prepared.key.source_id += 1,
            1 => stale.prepared.key.source_revision += 1,
            2 => stale.prepared.key.mask_revision += 1,
            3 => stale.prepared.key.geometry_revision += 1,
            4 => stale.prepared.key.repair_revision += 1,
            5 => stale.prepared.analysis_revision += 1,
            6 => stale.prepared.prepared_revision += 1,
            7 => stale.prepared.mip_level += 1,
            8 => stale.prepared.mip_revision += 1,
            9 => stale.prepared.mip_extent.width += 1,
            10 => stale.working_revision += 1,
            11 => stale.upstream_params[0] ^= 1,
            12 => stale.upstream_arithmetic[31] ^= 1,
            13 => stale.prepared.key.canvas[0] += 1,
            _ => stale.prepared.mip_extent.height += 1,
        }
        assert!(e.require(&stale).is_err(), "untracked epoch field {field}");
    }
    let mut invalid = e.clone();
    invalid.upstream_params = [0; 32];
    assert!(invalid.validate().is_err());
}
fn reserve(
    ledger: Arc<Ledger>,
    memory: crate::export::portrait_checkpoint::CheckpointMemory,
) -> Arc<Reservation> {
    ledger.reserve(&memory).unwrap();
    Arc::new(Reservation {
        ledger,
        memory,
        cleanup_failed: AtomicBool::new(false),
    })
}
#[test]
#[ignore = "GPU + current Native signed packed fixtures"]
fn native_signed_odd_row_carry_and_multiple_grids() {
    let ctx = crate::GpuContext::new().unwrap();
    let gpu = gpu::PyramidGpu::new(&ctx).unwrap();
    let base = root();
    let mut reports = Vec::new();
    for line in fs::read_to_string(base.join("packed-cases.tsv"))
        .unwrap()
        .lines()
    {
        let v: Vec<_> = line.split_whitespace().collect();
        let name = v[0];
        let w: u32 = v[1].parse().unwrap();
        let h: u32 = v[2].parse().unwrap();
        let edge: u32 = v[3].parse().unwrap();
        let dir = base.join(name);
        let input = RenderExtent {
            width: w,
            height: h,
        };
        let output = RenderExtent {
            width: w.div_ceil(2),
            height: h.div_ceil(2),
        };
        let bytes = fs::read(dir.join("input.native2word")).unwrap();
        let mut words = vec![NativeYuv::default(); input.pixels() as usize];
        bytemuck::cast_slice_mut(&mut words).copy_from_slice(&bytes);
        for edge in [edge, 17] {
            let private = directory(&dir.join(format!("private-{edge}")));
            let ledger = Arc::new(Ledger::unlimited());
            let lease = reserve(
                ledger.clone(),
                crate::export::portrait_checkpoint::CheckpointMemory {
                    spool_bytes: input.pixels() * 8,
                    ..Default::default()
                },
            );
            let mut spool = spool::PackedSpool::create(
                &private.join("signed.native2word"),
                PackedDescriptor {
                    epoch: epoch(w, h),
                    level: PyramidLevel::Level0,
                    extent: input,
                },
                1024,
                lease.clone(),
            )
            .unwrap();
            let full = SourceWindow {
                origin: [0, 0],
                extent: input,
            };
            assert!(spool.read(full, &mut words).is_err());
            spool.write_next(full, &words).unwrap();
            spool.seal().unwrap();
            let stage = PyramidStage {
                level: PyramidLevel::Level1,
                entry: "down",
                extent: output,
            };
            let mut actual = vec![NativeYuv::default(); output.pixels() as usize];
            let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
            // This is an internal IO fixture with intentionally odd dimensions, outside padded native schedules.
            let buffer_bound =
                ((2 * u64::from(edge) + 2).pow(2) * 8 + u64::from(edge).pow(2) * 16 + 512)
                    .max(4096);
            pool.reserve_pipeline_assets(buffer_bound).unwrap();
            for y in (0..output.height).step_by(edge as usize) {
                for x in (0..output.width).step_by(edge as usize) {
                    let core = SourceWindow {
                        origin: [x, y],
                        extent: RenderExtent {
                            width: edge.min(output.width - x),
                            height: edge.min(output.height - y),
                        },
                    };
                    let gather = PyramidPlan::down_window(input, core);
                    let data = compute::gather_packed(&mut spool, gather).unwrap();
                    let tile = gpu
                        .render(
                            &ctx,
                            &mut pool,
                            stage,
                            [w, h],
                            input,
                            core,
                            gather,
                            gpu::Upload::Packed(&data),
                            &mut || Ok(()),
                        )
                        .unwrap();
                    for (dy, row) in tile.chunks_exact(core.extent.width as usize).enumerate() {
                        let offset = (y as usize + dy) * output.width as usize + x as usize;
                        actual[offset..offset + row.len()].copy_from_slice(row);
                    }
                }
            }
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&actual),
                fs::read(dir.join("down.native2word")).unwrap(),
                "{name} grid={edge}"
            );
            fs::write(
                dir.join(format!("down.edge-{edge}.window-gpu.native2word")),
                bytemuck::cast_slice(&actual),
            )
            .unwrap();
            drop(spool);
            drop(lease);
            assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
            pool.reserve_pipeline_assets(0).unwrap();
            reports.push(format!(
                "{{\"case\":\"{name}\",\"edge\":{edge},\"word_mismatches\":0}}"
            ));
        }
    }
    fs::write(
        base.join("signed-report.json"),
        format!("[{}]\n", reports.join(",")),
    )
    .unwrap();
}
#[test]
#[ignore = "GPU + one-pixel working fixture"]
fn failures_preserve_old_accepted_and_shared_accounting() {
    let ctx = crate::GpuContext::new().unwrap();
    let base = root().join("faults");
    fs::create_dir_all(&base).unwrap();
    let input = root().join("one/working.rgba8");
    let e = epoch(1, 1);
    let p = plan(e.clone(), 17);
    let memory = p.memory_plan().unwrap();
    let ledger = Arc::new(Ledger::unlimited());
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let mut source = FileSource::new(&input, &e);
    let mut working = PreMoistureWorking::new(&mut source, e.clone()).unwrap();
    let olddir = directory(&base.join("old"));
    let old = p
        .run(
            &ctx,
            &mut pool,
            &mut working,
            &olddir,
            ledger.clone(),
            |_| Ok(()),
        )
        .unwrap();
    let mut accepted = None;
    old.accept(
        &ctx,
        &e,
        &working,
        |_| Ok(()),
        |c| {
            accepted = Some(c);
            Ok(())
        },
    )
    .unwrap();
    drop(working);
    let retained = *ledger.state.lock().unwrap();
    assert_eq!(retained, (memory.host_bytes, memory.spool_bytes));
    let mut failures = Vec::new();
    for fault in [
        "host-oom",
        "disk-oom",
        "gpu-oom",
        "cancel-upload",
        "cancel-submit",
        "source-io",
        "source-revision",
        "spool-io",
        "accept-stale",
        "accept-cancel",
        "accept-source",
        "accept-file-modified",
        "accept-file-missing",
    ] {
        let dir = directory(&base.join(fault));
        let mut s = FileSource::new(&input, &e);
        if fault == "source-io" {
            s.fail_after = Some(1);
        }
        if fault == "source-revision" {
            s.revise_after = Some(1);
        }
        if fault == "host-oom" {
            ledger.limits.lock().unwrap().0 = 2 * memory.host_bytes - 1;
        }
        if fault == "disk-oom" {
            ledger.limits.lock().unwrap().1 = 2 * memory.spool_bytes - 1;
        }
        if fault == "gpu-oom" {
            pool.reserve_assets(DEFAULT_TEXTURE_BUDGET - memory.buffer_bytes)
                .unwrap();
        }
        if fault == "spool-io" {
            fs::write(
                dir.join("moisture-level-2.native2word"),
                b"foreign sentinel",
            )
            .unwrap();
        }
        let mut work = PreMoistureWorking::new(&mut s, e.clone()).unwrap();
        let mut checks = 0;
        let result = p.run(&ctx, &mut pool, &mut work, &dir, ledger.clone(), |_| {
            checks += 1;
            if (fault == "cancel-upload" && checks == 6)
                || (fault == "cancel-submit" && checks == 8)
            {
                bail!("cancel with pending GPU work");
            }
            Ok(())
        });
        let mut attacked_guard: Option<(std::path::PathBuf,bool)> = None;
        let result: Result<()> = if fault.starts_with("accept-") {
            let mut c = result.unwrap();
            let mut current = e.clone();
            if fault == "accept-stale" {
                current.upstream_arithmetic[0] ^= 1;
            }
            if fault.starts_with("accept-file-") {
                let path = c.level(PyramidLevel::Level0).unwrap().path().to_owned();
                #[cfg(target_os="linux")]
                {
                    if fault == "accept-file-missing" {
                        assert!(fs::remove_file(&path).is_err());
                        std::os::unix::fs::symlink("unreachable-backing",&path).unwrap();
                    } else {fs::write(&path,b"corrupt changed candidate").unwrap();}
                    attacked_guard=Some((path,fault == "accept-file-missing"));
                }
                #[cfg(not(target_os="linux"))]
                if fault == "accept-file-modified" {fs::write(path,b"corrupt changed candidate").unwrap();}
                else {fs::remove_file(path).unwrap();}
            }
            if fault == "accept-source" {
                let mut different = e.clone();
                different.working_revision += 1;
                let mut other = FileSource::new(&input, &different);
                let other = PreMoistureWorking::new(&mut other, different).unwrap();
                c.accept(
                    &ctx,
                    &current,
                    &other,
                    |_| Ok(()),
                    |c| {
                        accepted = Some(c);
                        Ok(())
                    },
                )
            } else {
                c.accept(
                    &ctx,
                    &current,
                    &work,
                    |_| {
                        if fault == "accept-cancel" {
                            bail!("cancel at publication");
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
        assert!(result.is_err(), "fault was not exercised {fault}");
        assert!(accepted.is_some());
        assert_eq!(
            *ledger.state.lock().unwrap(),
            retained,
            "leaked or released old ledger on {fault}"
        );
        assert_eq!(
            fs::read_dir(&olddir).unwrap().count(),
            if cfg!(target_os="linux") {0} else {5},
            "old files changed on {fault}"
        );
        let files: Vec<_> = fs::read_dir(&dir).unwrap().collect();
        assert_eq!(files.len(), usize::from(fault == "spool-io")+usize::from(attacked_guard.is_some()));
        if let Some((path,symlink))=attacked_guard {
            if symlink {assert!(fs::symlink_metadata(&path).unwrap().is_symlink());}
            else {assert_eq!(fs::read(&path).unwrap(),b"corrupt changed candidate");}
            fs::remove_file(path).unwrap();
        }
        if fault == "spool-io" {
            let sentinel = dir.join("moisture-level-2.native2word");
            assert_eq!(fs::read(&sentinel).unwrap(), b"foreign sentinel");
            fs::remove_file(sentinel).unwrap();
        }
        *ledger.limits.lock().unwrap() = (u64::MAX, u64::MAX);
        pool.reserve_assets(0).unwrap();
        assert_eq!(pool.allocated_bytes(), 0);
        failures.push(format!("\"{fault}\""));
    }
    // Wrong ORIGINAL identity is refused before any GPU execution.
    let mut original = FileSource::new(&input, &e);
    original.descriptor = e.prepared.descriptor(false);
    assert!(PreMoistureWorking::new(&mut original, e.clone()).is_err());
    // Real device destruction must reject before publication and preserve old disk data.
    let dead = crate::GpuContext::new().unwrap();
    dead.device.destroy();
    dead.device.poll(wgpu::Maintain::Wait);
    let mut s = FileSource::new(&input, &e);
    let mut work = PreMoistureWorking::new(&mut s, e.clone()).unwrap();
    let dead_dir = directory(&base.join("device-lost"));
    assert!(p
        .run(
            &dead,
            &mut pool,
            &mut work,
            &dead_dir,
            ledger.clone(),
            |_| Ok(())
        )
        .is_err());
    assert_eq!(*ledger.state.lock().unwrap(), retained);
    assert_eq!(fs::read_dir(&olddir).unwrap().count(), if cfg!(target_os="linux") {0} else {5});
    failures.push("\"device-lost\"".to_owned());
    let replacement_dir = directory(&base.join("replacement"));
    let replacement = p
        .run(
            &ctx,
            &mut pool,
            &mut work,
            &replacement_dir,
            ledger.clone(),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        *ledger.state.lock().unwrap(),
        (2 * retained.0, 2 * retained.1)
    );
    replacement
        .accept(
            &ctx,
            &e,
            &work,
            |_| Ok(()),
            |c| {
                accepted = Some(c);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(*ledger.state.lock().unwrap(), retained);
    assert!(fs::read_dir(&olddir).unwrap().next().is_none());
    let old = accepted.as_mut().unwrap();
    let mut reader = old.level(PyramidLevel::Level0).unwrap();
    let mut out = [NativeYuv::default(); 1];
    reader
        .read_window(
            SourceWindow {
                origin: [0, 0],
                extent: RenderExtent {
                    width: 1,
                    height: 1,
                },
            },
            &mut out,
        )
        .unwrap();
    drop(accepted);
    assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
    assert!(fs::read_dir(olddir).unwrap().next().is_none());
    fs::write(
        root().join("fault-report.json"),
        format!(
            "{{\"old_accepted_preserved\":true,\"same_arc_ledger\":true,\"failures\":[{}]}}\n",
            failures.join(",")
        ),
    )
    .unwrap();
}
#[test]
#[ignore = "filesystem ownership QA"]
fn unknown_file_identity_retains_file_and_persistent_charge() {
    let dir = directory(&root().join(format!("ownership-{}", std::process::id())));
    let ledger = Arc::new(Ledger::unlimited());
    let lease = reserve(
        ledger.clone(),
        crate::export::portrait_checkpoint::CheckpointMemory {
            spool_bytes: 8,
            ..Default::default()
        },
    );
    let path = dir.join("packed.native2word");
    let mut spool = spool::PackedSpool::create(
        &path,
        PackedDescriptor {
            epoch: epoch(1, 1),
            level: PyramidLevel::Level0,
            extent: RenderExtent {
                width: 1,
                height: 1,
            },
        },
        1,
        lease.clone(),
    )
    .unwrap();
    let core = SourceWindow {
        origin: [0, 0],
        extent: RenderExtent {
            width: 1,
            height: 1,
        },
    };
    assert!(spool
        .write_next(
            SourceWindow {
                origin: [1, 0],
                ..core
            },
            &[NativeYuv::default()]
        )
        .is_err());
    spool.write_next(core, &[NativeYuv::default()]).unwrap();
    spool.seal().unwrap();
    let quarantine = dir.join("unknown-retained.native2word");
    #[cfg(target_os="linux")]
    assert!(fs::rename(&path,&quarantine).is_err());
    #[cfg(not(target_os="linux"))]
    fs::rename(&path, &quarantine).unwrap();
    fs::write(&path, b"foreign sentinel").unwrap();
    assert!(spool.check().is_err());
    drop(spool);
    drop(lease);
    assert_eq!(quarantine.exists(),!cfg!(target_os="linux"));
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
    assert_eq!(*ledger.state.lock().unwrap(), (0, if cfg!(target_os="linux") {0} else {8}));
    fs::write(root().join("ownership-report.json"),format!("{{\"anonymous_backing_unreachable\":{},\"unknown_identity_file_retained\":{},\"disk_charge_retained\":{},\"foreign_file_untouched\":true}}\n",cfg!(target_os="linux"),!cfg!(target_os="linux"),if cfg!(target_os="linux"){0}else{8})).unwrap();
}
