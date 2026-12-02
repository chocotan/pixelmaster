use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};

#[test]
fn local_inverse_geometry_preserves_background_padding_and_export_coordinates() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("IGNORED: PM_HALIDE_WORKER absent; geometry worker pixels NOT verified");
        return;
    };
    let (width, height) = (256u32, 192u32);
    let mut pixels_f16 = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for value in [
                0.05 + 0.9 * x as f32 / (width - 1) as f32,
                0.05 + 0.9 * y as f32 / (height - 1) as f32,
                0.3,
                1.0,
            ] {
                pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
    }
    let source = DecodedImage {
        width,
        height,
        pixels_f16,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "geometry-ramp".into(),
        exif: ExifInfo::default(),
    };
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    engine.load_source(&source).unwrap();
    let params = AdjustParams::default();
    let baseline = engine
        .render_region_rgba(0, 0, width, height, &params)
        .unwrap()
        .rgba;
    let mut face = [[0.0f32; 4]; 64];
    let mut index = 0;
    for x in [0.35, 0.45] {
        for y in [0.4, 0.5, 0.6] {
            // Destination cheek -> outward source sample narrows the visible face.
            face[index] = [x, y, x + if x < 0.4 { -0.007 } else { 0.007 }, y];
            index += 1;
        }
    }
    engine.set_geometry_anchors(&[face]).unwrap();
    let actual = engine
        .render_region_rgba(0, 0, width, height, &params)
        .unwrap()
        .rgba;
    assert_ne!(actual, baseline, "local geometry must move pixels");
    let mut left = 0i32;
    let mut right = 0i32;
    for y in 0..height {
        for x in 0..width {
            let p = ((y * width + x) * 4) as usize;
            if x < 64 || x > 144 || y < 52 || y > 140 {
                assert_eq!(
                    &actual[p..p + 4],
                    &baseline[p..p + 4],
                    "distant background at {x},{y}"
                );
            }
            let delta = i32::from(actual[p]) - i32::from(baseline[p]);
            if (84..96).contains(&x) && (72..120).contains(&y) {
                left += delta;
            }
            if (110..122).contains(&x) && (72..120).contains(&y) {
                right += delta;
            }
        }
    }
    assert!(
        left < -20 && right > 20,
        "inverse shrink direction: left={left},right={right}"
    );
    let mut padded = vec![[[0.0; 4]; 64]; 8];
    padded[0] = face;
    engine.set_geometry_anchors(&padded).unwrap();
    assert_eq!(
        actual,
        engine
            .render_region_rgba(0, 0, width, height, &params)
            .unwrap()
            .rgba,
        "unselected/empty faces must not change the selected face"
    );
    assert_eq!(
        actual,
        engine.export_rgba(&params).unwrap().rgba,
        "preview/export"
    );
    assert_eq!(
        actual,
        engine.export_rgba_with_tile_edge(&params, 48).unwrap().rgba,
        "nonzero tile origins"
    );
    for row in face.iter_mut().take(index) {
        row[2] = 2.0 * row[0] - row[2];
    }
    engine.set_geometry_anchors(&[face]).unwrap();
    let expanded = engine
        .render_region_rgba(0, 0, width, height, &params)
        .unwrap()
        .rgba;
    assert_ne!(
        expanded, actual,
        "opposite displacement must change direction"
    );
    engine.set_geometry_anchors(&[]).unwrap();
    assert_eq!(
        baseline,
        engine
            .render_region_rgba(0, 0, width, height, &params)
            .unwrap()
            .rgba,
        "clearing geometry must restore exact source pixels"
    );
}

#[test]
fn pixcake_rigid_mls_pins_central_features_and_composes_with_beauty() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("IGNORED: PM_HALIDE_WORKER absent; PixCake MLS worker pixels NOT verified");
        return;
    };
    let (width, height) = (256u32, 192u32);
    let mut pixels_f16 = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for value in [
                0.08 + 0.84 * x as f32 / (width - 1) as f32,
                0.08 + 0.84 * y as f32 / (height - 1) as f32,
                0.32,
                1.0,
            ] {
                pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
    }
    let source = DecodedImage {
        width,
        height,
        pixels_f16,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "pixcake-mls-ramp".into(),
        exif: ExifInfo::default(),
    };
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    engine.load_source(&source).unwrap();
    let params = AdjustParams::default();
    let baseline = engine
        .render_region_rgba(0, 0, width, height, &params)
        .unwrap()
        .rgba;

    // Move only the left cheek inward while pinning nose midline and right cheek.
    let mut face = [[0.0f32; 4]; 64];
    let mut idx = 0;
    for y in [0.40f32, 0.50, 0.60] {
        face[idx] = [0.35, y, 0.343, y];
        idx += 1;
        face[idx] = [0.40, y, 0.40, y];
        idx += 1;
        face[idx] = [0.45, y, 0.45, y];
        idx += 1;
    }
    engine.set_geometry_anchors(&[face]).unwrap();
    let pinned_render = engine
        .render_region_rgba(0, 0, width, height, &params)
        .unwrap()
        .rgba;

    let mut left_cheek_delta = 0i32;
    let mut pinned_nose_abs = 0i32;
    for y in 78..114 {
        for x in 86..94 {
            let p = ((y * width + x) * 4) as usize;
            left_cheek_delta += i32::from(pinned_render[p]) - i32::from(baseline[p]);
        }
        let nose_p = ((y * width + 102) * 4) as usize;
        pinned_nose_abs = pinned_nose_abs
            .max((i32::from(pinned_render[nose_p]) - i32::from(baseline[nose_p])).abs());
    }
    assert!(
        left_cheek_delta < -20 && pinned_nose_abs <= 1,
        "PixCake Rigid MLS must move active left cheek ({left_cheek_delta}) while keeping pinned nose stationary ({pinned_nose_abs})"
    );

    // Verify composition with PixCake beauty portraiture (preview/export parity).
    let mut beauty = AdjustParams::default();
    beauty.skin_smooth = 60.0;
    beauty.skin_glow = 40.0;
    beauty.skin_whiten = 30.0;
    let beauty_preview = engine
        .render_region_rgba(0, 0, width, height, &beauty)
        .unwrap()
        .rgba;
    let beauty_export = engine.export_rgba(&beauty).unwrap().rgba;
    assert_eq!(beauty_preview.len(), (width * height * 4) as usize);
    assert_eq!(beauty_preview, beauty_export);
}
