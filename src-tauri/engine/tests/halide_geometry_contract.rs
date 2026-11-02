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
