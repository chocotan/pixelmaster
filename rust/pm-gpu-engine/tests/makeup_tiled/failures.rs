use super::*;
pub fn failures() {
    let ctx = GpuContext::new().unwrap();
    let other = GpuContext::new().unwrap();
    let mut h = Harness::new(&ctx);
    let boundary = MakeupBoundary::NativeDisplaySrgbF32;
    let factory = MakeupTileFactory::new(&ctx, boundary).unwrap();
    let p = plan([129, 97], [43, 37], [43, 37], boundary, &params());
    let budget = MakeupTileBudget {
        external_gpu_bytes: 0,
        additional_asset_bytes: 8 * 1024 * 1024,
        upload_bytes: p.source_window.pixels() * 16,
        readback_bytes: 1024 * 1024,
        resident_host_bytes: 0,
        transient_host_bytes: 1024 * 1024,
        host_limit: 16 * 1024 * 1024,
    };
    let old = h
        .pool
        .acquire(&ctx.device, p.output_key().unwrap())
        .unwrap();
    let sentinel = vec![0x3fu8; p.output_window.pixels() as usize * 16];
    upload(&ctx, &old.texture, &sentinel, 16);
    let before = read(&ctx, &old.texture);
    let held = h.pool.allocated_bytes();
    let full = h
        .pool
        .reserve_external(DEFAULT_TEXTURE_BUDGET - held)
        .unwrap();
    assert!(p.preflight(&mut h.pool, budget).is_err());
    assert_eq!(h.pool.allocated_bytes(), DEFAULT_TEXTURE_BUDGET);
    drop(full);
    assert_eq!(read(&ctx, &old.texture), before);
    let reservation = p.preflight(&mut h.pool, budget).unwrap();
    let input = h
        .pool
        .acquire(&ctx.device, p.source_window.key(boundary.input_format()))
        .unwrap();
    let fields = h
        .pool
        .acquire(
            &ctx.device,
            p.source_window.key(wgpu::TextureFormat::Rgba32Float),
        )
        .unwrap();
    let output = h
        .pool
        .acquire(&ctx.device, p.output_key().unwrap())
        .unwrap();
    let scratch: Vec<_> = p
        .scratch_keys()
        .into_iter()
        .map(|k| h.pool.acquire(&ctx.device, k).unwrap())
        .collect();
    h.fields(&p, &input.texture, &fields.texture, 2);
    upload(&ctx, &input.texture, &pixels(p.source_window, boundary), 16);
    let masks = MakeupMasks {
        face: h.face.as_mask(),
        semantics: Some(h.sem.as_mask()),
        active_face: ActiveFace::All,
        has_coverage: true,
    };
    let inputs = MakeupTileInputs {
        full_source: FULL,
        producer: producer(),
        mask_owner: &ctx.device,
        masks,
        poses: Some(poses()),
        eye_highlight: None,
    };
    let wrap = |t, window| MakeupTileTexture::new(&ctx.device, t, window);
    let resources = MakeupResources {
        curves: &h.curves.texture,
        contour: &h.contour.texture,
        catchlight_raw: &scratch[0].texture,
        catchlight_horizontal: &scratch[1].texture,
    };
    let images = MakeupTileImages {
        source: wrap(&input.texture, p.source_window),
        source_fields: wrap(&fields.texture, p.source_window),
        output: wrap(&output.texture, p.output_window),
        resources,
        resource_owner: &ctx.device,
    };
    let mut malformed = p.clone();
    malformed.source_window.origin[0] += 1;
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &malformed,
            &params(),
            inputs,
            images,
            &reservation
        )
        .is_err());
    let mut stale = producer();
    stale.source_epoch += 1;
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            MakeupTileInputs {
                producer: stale,
                ..inputs
            },
            images,
            &reservation
        )
        .is_err());
    let missing = MakeupTileInputs {
        masks: MakeupMasks {
            semantics: None,
            ..masks
        },
        ..inputs
    };
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            missing,
            images,
            &reservation
        )
        .is_err());
    let mut badmask = masks.face;
    badmask.byte_len += 1;
    let malformed_mask = MakeupTileInputs {
        masks: MakeupMasks {
            face: badmask,
            ..masks
        },
        ..inputs
    };
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            malformed_mask,
            images,
            &reservation
        )
        .is_err());
    let mut badposes = poses();
    badposes[0].source_to_template[0][0] = f32::NAN;
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            MakeupTileInputs {
                poses: Some(badposes),
                ..inputs
            },
            images,
            &reservation
        )
        .is_err());
    let mut omitted = p.source_window;
    omitted.extent[0] -= 1;
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            inputs,
            MakeupTileImages {
                source: wrap(&input.texture, omitted),
                ..images
            },
            &reservation
        )
        .is_err());
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            inputs,
            MakeupTileImages {
                source_fields: images.source,
                ..images
            },
            &reservation
        )
        .is_err());
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            MakeupTileInputs {
                mask_owner: &other.device,
                ..inputs
            },
            images,
            &reservation
        )
        .is_err());
    assert!(factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            inputs,
            MakeupTileImages {
                resource_owner: &other.device,
                ..images
            },
            &reservation
        )
        .is_err());
    assert_eq!(h.registry.resident_bytes(), 0);
    let node = factory
        .prepare(
            &mut h.pool,
            &mut h.registry,
            &p,
            &params(),
            inputs,
            images,
            &reservation,
        )
        .unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(node
        .encode(&ctx.device, &mut encoder, &stale, |_| Ok(()))
        .is_err());
    assert!(node
        .encode(&other.device, &mut encoder, &producer(), |_| Ok(()))
        .is_err());
    assert!(node
        .encode(&ctx.device, &mut encoder, &producer(), |_| anyhow::bail!(
            "cancelled"
        ))
        .is_err());
    drop(encoder);
    assert!(node
        .submit(&producer(), |_| anyhow::bail!("cancelled before submit"))
        .is_err());
    let mut calls = 0;
    let accepted = std::cell::Cell::new(false);
    assert!(node
        .submit(&producer(), |_| {
            calls += 1;
            if calls >= 3 {
                anyhow::bail!("cancelled before queue submit");
            }
            Ok(())
        })
        .is_err());
    assert_eq!(read(&ctx, &old.texture), before);
    let candidate = node.submit(&producer(), |_| Ok(())).unwrap();
    assert!(candidate
        .accept(
            &stale,
            |_| Ok(()),
            |_| {
                accepted.set(true);
                Ok(())
            }
        )
        .is_err());
    assert!(!accepted.get());
    let candidate = node.submit(&producer(), |_| Ok(())).unwrap();
    assert!(candidate
        .accept(
            &producer(),
            |_| anyhow::bail!("cancelled at publish"),
            |_| {
                accepted.set(true);
                Ok(())
            }
        )
        .is_err());
    assert!(!accepted.get());
    assert_eq!(read(&ctx, &old.texture), before);
    let candidate = node.submit(&producer(), |_| Ok(())).unwrap();
    candidate
        .accept(
            &producer(),
            |_| Ok(()),
            |_| {
                accepted.set(true);
                Ok(())
            },
        )
        .unwrap();
    assert!(accepted.get());
    drop(node);
    assert!(h.registry.resident_bytes() <= 8 * 1024 * 1024);
    for t in scratch.into_iter().chain([input, fields, output, old]) {
        h.pool.discard(t);
    }
    drop(reservation);
    ctx.check().unwrap();
    other.check().unwrap();
    std::fs::write(directory().join("failures.json"),"{\"budget_oom_preserved_old\":true,\"malformed_plan_mask_window_pose_rejected\":true,\"stale_source_epoch_rejected\":true,\"foreign_device_rejected_before_encode\":true,\"guard_cancel_before_submit_and_at_publication_preserved_old\":true,\"real_device_loss_or_driver_oom_injected\":false}\n").unwrap();
}
