//! Explicit local-artifact regression; no weights are shipped by this test.
use pm_ai::retouch_endpoint::{RetouchEndpointModel, RetouchPaths, RetouchPreset, SourceRgb};
use pm_sdk::{Backend, ExportOptions, PreviewOptions, Recipe, SdkConfig, Session};
use std::{path::PathBuf, time::Instant};

#[test]
#[ignore = "requires PM_RETOUCH_MODELS, ORT_DYLIB_PATH, PM_RETOUCH_TEST_IMAGE and a compatible wgpu device"]
fn actual_retouch_models_share_preview_region_export_and_match_untiled_ort() -> anyhow::Result<()> {
    let exports = PathBuf::from(std::env::var("PM_RETOUCH_MODELS")?).join("retouch");
    let root = PathBuf::from(std::env::var("PM_RETOUCH_TEST_OUTPUT")?);
    std::fs::create_dir_all(&root)?;
    let image = image::open(std::env::var("PM_RETOUCH_TEST_IMAGE")?)?.to_rgb8();
    // An odd extent crosses tile boundaries in both dimensions, including the last tile.
    let input = image::imageops::resize(&image, 577, 529, image::imageops::FilterType::Triangle);
    let input_path = root.join("runtime-input.png");
    input.save(&input_path)?;
    let mut config = SdkConfig::from_environment()?;
    config.backend = Backend::Cpu;
    config.cache_dir = None;
    let mut session = Session::new(config.clone())?;
    session.open(&input_path)?;
    let full = PreviewOptions {
        max_width: 0,
        max_height: 0,
        neutral_compare: false,
    };
    let recipe = Recipe::default();
    let base = session.render_preview(&recipe, full)?;
    image::save_buffer(
        root.join("baseline.png"),
        &base.rgba,
        base.width,
        base.height,
        image::ColorType::Rgba8,
    )?;
    let source = SourceRgb::new(
        base.width as usize,
        base.height as usize,
        base.rgba
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect(),
    )?;
    let specs = [
        (
            RetouchPreset::FaceTexturedSmooth,
            "face_textured_smooth.onnx",
        ),
        (
            RetouchPreset::FaceSkinUnify,
            "face_skin_unify.onnx",
        ),
    ];
    let mut measurements = Vec::new();
    for (index, (preset, filename)) in specs.into_iter().enumerate() {
        let mut enabled = recipe.clone();
        match index {
            0 => enabled.params.retouch_textured_smooth = 100.0,
            _ => enabled.params.retouch_face_skin_unify = 100.0,
        }
        let start = Instant::now();
        let endpoint = session.render_preview(&enabled, full)?;
        let cold_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut direct = RetouchEndpointModel::new_research(
            preset,
            RetouchPaths::from_model(exports.join(filename)),
        )?;
        let reference = direct.prepare(&source)?;
        let expected = reference.endpoint().pixels();
        let mut max_difference = 0u8;
        let mut changed = 0usize;
        for (i, (pixel, original)) in endpoint
            .rgba
            .chunks_exact(4)
            .zip(base.rgba.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(pixel[3], original[3]);
            for c in 0..3 {
                let target = (expected[i * 3 + c] * 255.0).round() as u8;
                max_difference = max_difference.max(pixel[c].abs_diff(target));
                changed += usize::from(pixel[c] != original[c]);
            }
        }
        assert!(
            max_difference <= 1,
            "{} tile/full difference {}",
            preset.key(),
            max_difference
        );
        assert!(changed > 0, "{} produced no visible effect", preset.key());
        let region = session.render_region(&enabled, 240, 245, 170, 155, false)?;
        for y in 0..155usize {
            let from = ((y + 245) * endpoint.width as usize + 240) * 4;
            assert_eq!(
                &region.rgba[y * 170 * 4..(y + 1) * 170 * 4],
                &endpoint.rgba[from..from + 170 * 4]
            );
        }
        let output = root.join(format!("{}-100.png", preset.key()));
        session.export(
            &enabled,
            ExportOptions {
                path: output.clone(),
                format: "png".into(),
                quality: 95,
                ..Default::default()
            },
        )?;
        assert_eq!(image::open(&output)?.to_rgba8().as_raw(), &endpoint.rgba);
        let mut half = enabled.clone();
        match index {
            0 => half.params.retouch_textured_smooth = 50.0,
            _ => half.params.retouch_face_skin_unify = 50.0,
        }
        let start = Instant::now();
        let middle = session.render_preview(&half, full)?;
        let warm_ms = start.elapsed().as_secs_f64() * 1000.0;
        for (i, p) in middle.rgba.chunks_exact(4).enumerate() {
            for c in 0..3 {
                let s = base.rgba[i * 4 + c] as f32 / 255.0;
                let target = ((s + (expected[i * 3 + c] - s) * 0.5) * 255.0).round() as u8;
                assert!(p[c].abs_diff(target) <= 1);
            }
        }
        assert_eq!(
            session.render_preview(&recipe, full)?.rgba,
            base.rgba,
            "zero must restore source"
        );
        assert_eq!(
            session
                .render_preview(
                    &enabled,
                    PreviewOptions {
                        neutral_compare: true,
                        ..full
                    }
                )?
                .rgba,
            base.rgba
        );
        let small = session.render_preview(
            &enabled,
            PreviewOptions {
                max_width: 231,
                max_height: 211,
                neutral_compare: false,
            },
        )?;
        let original =
            image::RgbaImage::from_raw(endpoint.width, endpoint.height, endpoint.rgba.clone())
                .unwrap();
        let expected_small = image::imageops::resize(
            &original,
            small.width,
            small.height,
            image::imageops::FilterType::Triangle,
        );
        assert_eq!(small.rgba, expected_small.into_raw());
        measurements.push(serde_json::json!({"preset":preset.key(),"changed_channels":changed,"max_u8_tile_full_difference":max_difference,"cold_ms":cold_ms,"cached_strength_ms":warm_ms}));
    }
    let mut combined = recipe.clone();
    combined.params.retouch_textured_smooth = 30.0;
    combined.params.retouch_face_skin_unify = 40.0;
    let combined = Recipe::from_file({
        let path = root.join("combined-recipe.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&combined)?)?;
        path
    })?;
    let combined_frame = session.render_preview(&combined, full)?;
    let mut cascade_source = source.clone();
    for (preset, filename, degree) in [
        (RetouchPreset::FaceSkinUnify, "face_skin_unify.onnx", combined.params.retouch_face_skin_unify),
        (RetouchPreset::FaceTexturedSmooth, "face_textured_smooth.onnx", combined.params.retouch_textured_smooth),
    ] {
        let mut model = RetouchEndpointModel::new_research(preset, RetouchPaths::from_model(exports.join(filename)))?;
        cascade_source = model.process(&cascade_source, degree)?;
    }
    for (pixel, reference) in combined_frame.rgba.chunks_exact(4).zip(cascade_source.pixels().chunks_exact(3)) {
        for c in 0..3 {
            let expected = (reference[c] * 255.0).round() as u8;
            assert!(pixel[c].abs_diff(expected) <= 1, "SDK cascade must match sequential float ORT reference");
        }
    }
    session.export(
        &combined,
        ExportOptions {
            path: root.join("combined.png"),
            format: "png".into(),
            quality: 95,
            ..Default::default()
        },
    )?;
    assert_eq!(
        image::open(root.join("combined.png"))?
            .to_rgba8()
            .into_raw(),
        combined_frame.rgba
    );
    let mut edited = combined.clone();
    edited.params.exposure = 0.5;
    assert_ne!(
        session.render_preview(&edited, full)?.rgba,
        combined_frame.rgba,
        "upstream edit must invalidate base"
    );
    let mut cropped = combined.clone();
    cropped.params.rotate = 90.0;
    let rotated = session.render_preview(&cropped, full)?;
    let rotated_region = session.render_region(&cropped, 20, 30, 70, 60, false)?;
    for y in 0..60usize {
        let start = ((y + 30) * rotated.width as usize + 20) * 4;
        assert_eq!(
            &rotated_region.rgba[y * 280..(y + 1) * 280],
            &rotated.rgba[start..start + 280]
        );
    }
    let mut contrast = recipe.clone();
    contrast.params.exposure = 0.5;
    contrast.curves[0] = vec![(0.0, 0.0), (0.3, 0.05), (0.6, 0.95), (1.0, 1.0)];
    let small_options = PreviewOptions {
        max_width: 213,
        max_height: 191,
        neutral_compare: false,
    };
    let zero = session.render_preview(&contrast, small_options)?;
    contrast.params.retouch_textured_smooth = 0.00001;
    let tiny = session.render_preview(&contrast, small_options)?;
    assert_eq!((zero.width, zero.height), (tiny.width, tiny.height));
    assert!(
        zero.rgba
            .iter()
            .zip(&tiny.rgba)
            .all(|(&a, &b)| a.abs_diff(b) <= 1),
        "zero/tiny preview changed its sampling or tone order"
    );
    session.open(&input_path)?;
    assert_eq!(session.render_preview(&recipe, full)?.rgba, base.rgba);
    let mut unavailable = config;
    unavailable.retouch_models_dir = None;
    let mut unavailable = Session::new(unavailable)?;
    unavailable.open(&input_path)?;
    assert_eq!(unavailable.render_preview(&recipe, full)?.rgba, base.rgba);
    assert!(unavailable
        .render_preview(&combined, full)
        .unwrap_err()
        .to_string()
        .contains("PM_RETOUCH_MODELS"));
    std::fs::write(
        root.join("sdk-retouch-results.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"status":"passed","models":measurements,"scope":"Actual ONNX; single-stage tile/full, sequential float cascade reference, zero, strengths, preview/region/PNG export, replay, edit/rotation/open invalidation, missing-model error"}),
        )?,
    )?;
    Ok(())
}

// The older whole-RGB ORT comparison above requires historical unmasked models.
// Current four-channel models must execute with real analysis and native masks.
#[test]
#[ignore = "requires DSC04494.jpg, production models, ORT and wgpu"]
fn masked_retouch_preview_region_and_export() -> anyhow::Result<()> {
    let root = PathBuf::from(std::env::var("PM_RETOUCH_TEST_OUTPUT")?);
    std::fs::create_dir_all(&root)?;
    let photo = PathBuf::from(std::env::var("PM_RETOUCH_TEST_IMAGE")?);
    let mut config = SdkConfig::from_environment()?;
    config.backend = Backend::Cpu;
    let mut session = Session::new(config)?;
    session.open(&photo)?;
    session.analyze(false)?;
    let preview = PreviewOptions {
        max_width: 2048,
        max_height: 2048,
        neutral_compare: false,
    };
    let mut recipe = Recipe::default();
    recipe.params.exposure = 0.25;
    let off = session.render_preview(&recipe, preview)?;
    // DSC04494, fixed image-space box around the face, independent of parser output.
    let (x, y, w, h) = (1750, 1440, 700, 900);
    let neutral = session.render_region(&recipe, x, y, w, h, false)?;
    recipe.params.retouch_blemish = 100.;
    let drag = session.render_preview_with_flags(&recipe, preview, true, true)?;
    let on = session.render_preview(&recipe, preview)?;
    let zoom = session.render_region(&recipe, x, y, w, h, false)?;
    let path = root.join("export.png");
    session.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    let exported = image::open(&path)?.into_rgba8();
    assert_eq!(exported.dimensions(), image::image_dimensions(&photo)?);
    let crop = image::imageops::crop_imm(&exported, x, y, w, h).to_image();
    let mut measurements = serde_json::Map::new();
    for (name, pixels, baseline, width, height) in [
        ("preview", &on.rgba, &off.rgba, on.width, on.height),
        ("drag", &drag.rgba, &off.rgba, drag.width, drag.height),
        ("zoom", &zoom.rgba, &neutral.rgba, w, h),
        ("export_roi", crop.as_raw(), &neutral.rgba, w, h),
    ] {
        assert_eq!(pixels.len(), baseline.len(), "{name}");
        let mut changed = 0;
        let mut outside = 0;
        let mut amplified = Vec::with_capacity(pixels.len());
        for (i, (p, q)) in pixels
            .chunks_exact(4)
            .zip(baseline.chunks_exact(4))
            .enumerate()
        {
            let d = [0, 1, 2].map(|j| p[j].abs_diff(q[j]));
            if *d.iter().max().unwrap() >= 3 {
                let (u, v) = (
                    (i as u32 % width) as f32 / width as f32,
                    (i as u32 / width) as f32 / height as f32,
                );
                if width == w || (0.37..0.55).contains(&u) && (0.19..0.35).contains(&v) {
                    changed += 1;
                } else {
                    outside += 1;
                }
            }
            amplified.extend(d.map(|c| c.saturating_mul(8)));
        }
        image::save_buffer(
            root.join(format!("{name}.png")),
            pixels,
            width,
            height,
            image::ColorType::Rgba8,
        )?;
        image::save_buffer(
            root.join(format!("{name}-x8.png")),
            &amplified,
            width,
            height,
            image::ColorType::Rgb8,
        )?;
        measurements.insert(
            name.to_owned(),
            serde_json::json!({"active":changed,"outside":outside}),
        );
    }
    let count = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x.abs_diff(**y) > 3).count();
    let zoom_gap = count(&zoom.rgba, crop.as_raw());
    let drag_gap = count(&drag.rgba, &on.rgba);
    std::fs::write(
        root.join("measurements.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"observations":measurements,"zoom_gap":zoom_gap,"drag_gap":drag_gap}),
        )?,
    )?;
    for (name, row) in measurements {
        assert!(
            row["active"].as_u64().unwrap() >= 20,
            "no visible response: {name} {row}"
        );
        assert_eq!(row["outside"], 0, "unexpected background changes: {name}");
    }
    assert_eq!(zoom_gap, 0, "1:1 region diverged from PNG");
    assert_eq!(drag_gap, 0, "drag and settle diverged");
    recipe.params.retouch_blemish = 0.;
    assert_eq!(session.render_preview(&recipe, preview)?.rgba, off.rgba);
    Ok(())
}
