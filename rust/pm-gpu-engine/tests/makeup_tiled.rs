use pm_gpu_engine::passes::beauty_makeup::*;
#[path = "makeup_tiled/mod.rs"]
mod makeup_tiled;

#[test]
fn actual_window_sources_and_disk_hooks_validate() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let components = SHADER_COMPONENTS
        .iter()
        .map(|p| std::fs::read_to_string(root.join(p)).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    for boundary in [
        MakeupBoundary::LegacyLinearF16,
        MakeupBoundary::LegacyLinearF32,
        MakeupBoundary::NativeDisplaySrgbF32,
    ] {
        assert_eq!(
            production_shader_source(boundary),
            production_shader_from_components(boundary, &components)
        );
        let source = tile_shader_source(boundary);
        assert_eq!(source, tile_shader_from_components(boundary, &components));
        assert!(source.lines().count() <= 350);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(module.entry_points.len(), 3);
        for (_, ty) in module.types.iter() {
            if let naga::TypeInner::Struct { span, .. } = ty.inner {
                assert!(span <= 3792, "uniform reflection {span}");
            }
        }
        let dir = makeup_tiled::directory();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("actual-{boundary:?}.wgsl")), source).unwrap();
        std::fs::write(
            dir.join(format!("actual-whole-{boundary:?}.wgsl")),
            production_shader_from_components(boundary, &components),
        )
        .unwrap();
    }
}
#[test]
fn plans_use_full_canvas_taps_and_do_not_visit_100mp() {
    let params = makeup_tiled::params();
    for (canvas, detect, feather, negative, positive) in [
        ([1, 1], 0, 0, 2, 2),
        ([1080, 1080], 0, 0, 4, 4),
        ([1536, 1536], 0, 0, 6, 6),
        ([3072, 3072], 0, 0, 12, 12),
        ([10001, 10001], 0, 0, 12, 12),
    ] {
        let plan = makeup_tiled::plan(
            canvas,
            [0, 0],
            [1, 1],
            MakeupBoundary::NativeDisplaySrgbF32,
            &params,
        );
        assert_eq!(
            (
                plan.detect_radius,
                plan.feather_radius,
                plan.main_negative,
                plan.main_positive
            ),
            (detect, feather, negative, positive)
        );
        assert!(plan.source_window.extent[0] <= 65);
        assert!(plan.required_texture_bytes().unwrap() < 1024 * 1024);
    }
    let p = makeup_tiled::plan(
        [10001, 10001],
        [4999, 5001],
        [511, 509],
        MakeupBoundary::NativeDisplaySrgbF32,
        &params,
    );
    assert_eq!(p.horizontal_window.origin, [4999, 5001]);
    assert_eq!(p.detect_window.origin, [4999, 5001]);
    assert_eq!(p.source_window.origin, [4987, 4989]);
    assert!(p.required_texture_bytes().unwrap() < 32 * 1024 * 1024);
    let mut bad = p.domain;
    bad.mip_extent[0] += 1;
    assert!(MakeupTilePlan::new(bad, p.boundary, &params, true, p.producer).is_err());
    bad = p.domain;
    bad.render_origin = [4999, 5001];
    bad.render_extent = [511, 509];
    assert!(MakeupTilePlan::new(bad, p.boundary, &params, true, p.producer).is_err());
}
#[test]
fn exact_peak_preflight_preserves_old_reservations() {
    use pm_gpu_engine::texture_pool::TexturePool;
    let p = makeup_tiled::plan(
        [129, 97],
        [43, 37],
        [43, 37],
        MakeupBoundary::NativeDisplaySrgbF32,
        &makeup_tiled::params(),
    );
    let budget = MakeupTileBudget {
        external_gpu_bytes: 1232,
        additional_asset_bytes: 7864320,
        upload_bytes: 4096,
        readback_bytes: 8192,
        resident_host_bytes: 777,
        transient_host_bytes: 12345,
        host_limit: 16384,
    };
    let buffers = 3792 + 112 + 100 * 160_000;
    let total = 1232 + 4096 + 8192 + buffers + 7864320 + p.required_texture_bytes().unwrap();
    let mut pool = TexturePool::new(total + 9000);
    let old = pool.reserve_external(9000).unwrap();
    let reservation = p.preflight(&mut pool, budget).unwrap();
    assert_eq!(pool.allocated_bytes(), 9000 + 1232 + 4096 + 8192 + buffers);
    drop(reservation);
    assert_eq!(pool.allocated_bytes(), 9000);
    drop(old);
    let mut short = TexturePool::new(total + 9000 - 1);
    let old = short.reserve_external(9000).unwrap();
    assert!(p.preflight(&mut short, budget).is_err());
    assert_eq!(short.allocated_bytes(), 9000);
    drop(old);
    let mut pool = TexturePool::new(total);
    assert!(p
        .preflight(
            &mut pool,
            MakeupTileBudget {
                host_limit: 777 + 12345 - 1,
                ..budget
            }
        )
        .is_err());
    assert_eq!(pool.allocated_bytes(), 0);
}
#[test]
fn public_cache_key_covers_producers_and_rejects_mutated_plans() {
    use makeup_tiled::*;
    let p = plan(
        [129, 97],
        [43, 37],
        [43, 37],
        MakeupBoundary::NativeDisplaySrgbF32,
        &params(),
    );
    let expected = p.cache_key().unwrap();
    let key = producer();
    for changed in [
        MakeupTileProducerKey {
            source_id: key.source_id + 1,
            ..key
        },
        MakeupTileProducerKey {
            source_epoch: key.source_epoch + 1,
            ..key
        },
        MakeupTileProducerKey {
            source_fields: key.source_fields + 1,
            ..key
        },
        MakeupTileProducerKey {
            semantics: key.semantics + 1,
            ..key
        },
        MakeupTileProducerKey {
            selected_face: key.selected_face + 1,
            ..key
        },
        MakeupTileProducerKey {
            makeup_pose: key.makeup_pose + 1,
            ..key
        },
        MakeupTileProducerKey {
            input_domain: key.input_domain + 1,
            ..key
        },
    ] {
        let changed = MakeupTilePlan::new(p.domain, p.boundary, &params(), true, changed).unwrap();
        assert_ne!(expected, changed.cache_key().unwrap());
    }
    for boundary in [
        MakeupBoundary::LegacyLinearF16,
        MakeupBoundary::LegacyLinearF32,
    ] {
        assert_ne!(
            expected,
            MakeupTilePlan::new(p.domain, boundary, &params(), true, key)
                .unwrap()
                .cache_key()
                .unwrap()
        );
    }
    let mut corrupted = p.clone();
    corrupted.source_window.extent = [u32::MAX; 2];
    assert!(corrupted.required_texture_bytes().is_err());
    assert!(corrupted.cache_key().is_err());
    let identity =
        MakeupTilePlan::new(p.domain, p.boundary, &MakeupParams::default(), true, key).unwrap();
    let empty = MakeupTilePlan::new(p.domain, p.boundary, &params(), false, key).unwrap();
    assert_eq!(identity.required_texture_bytes().unwrap(), 0);
    assert_eq!(empty.required_texture_bytes().unwrap(), 0);
}
#[test]
#[ignore = "requires Vulkan; actual production whole/window raw-float seam acceptance"]
fn production_whole_and_two_tile_grids_are_bitexact() {
    makeup_tiled::gpu::seams();
}
#[test]
#[ignore = "requires Vulkan; preserves old candidate under malformed/stale/OOM/cancel/device errors"]
fn tile_failure_contracts_preserve_old_accepted() {
    makeup_tiled::gpu::failures();
}
#[test]
#[ignore = "requires Vulkan; sparse true windows in 100MP canvas domain, not a full 100MP execution"]
fn sparse_100mp_canvas_windows_are_bitexact() {
    makeup_tiled::gpu::sparse();
}
#[test]
#[ignore = "requires Vulkan; actual 4MP streamed S6, no whole image or host clone"]
fn actual_4mp_streamed() {
    makeup_tiled::gpu::streamed();
}
