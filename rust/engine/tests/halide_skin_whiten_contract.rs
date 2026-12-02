//! Pixel contract for original SkinAdjustV2.frag SKIN_WHITEN -> SKIN_RUDDY.
//! Run with PM_HALIDE_WORKER=/absolute/path/to/pm-halide-worker and --nocapture.
//! No worker means an explicitly reported skip, not verification of rendered pixels.

use half::f16;
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use sha2::{Digest, Sha256};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const LUT: &[u8; 512 * 512 * 3] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-whiten.rgb");
const RUDDY_LUT: &[u8; 512 * 512 * 3] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-ruddy.rgb");

// Independent scalar GL texture2D: normalized half-texel coordinates, bilinear
// filtering and CLAMP_TO_EDGE. No production Halide sampling helpers are used.
fn texture_2d(lut: &[u8], u: f32, v: f32) -> [f32; 3] {
    let x = u * 512.0 - 0.5;
    let y = v * 512.0 - 0.5;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let tx = x - x.floor();
    let ty = y - y.floor();
    let texel = |x: i32, y: i32, c: usize| {
        lut[(y.clamp(0, 511) as usize * 512 + x.clamp(0, 511) as usize) * 3 + c] as f32 / 255.0
    };
    std::array::from_fn(|c| {
        let top = texel(x0, y0, c) * (1.0 - tx) + texel(x0 + 1, y0, c) * tx;
        let bottom = texel(x0, y0 + 1, c) * (1.0 - tx) + texel(x0 + 1, y0 + 1, c) * tx;
        top * (1.0 - ty) + bottom * ty
    })
}

// Literal scalar equivalent of Lut3D in the original shader: two B planes,
// each addressed as an 8x8 atlas tile, then fract(B*63) interpolation.
fn shader_lut(lut: &[u8], rgb: [f32; 3]) -> [f32; 3] {
    let blue = rgb[2] * 63.0;
    let plane = |b: f32| {
        let row = (b / 8.0).floor();
        let column = b - row * 8.0;
        texture_2d(
            lut,
            column * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[0],
            row * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[1],
        )
    };
    let low = plane(blue.floor());
    let high = plane(blue.ceil());
    std::array::from_fn(|c| low[c] * (1.0 - blue.fract()) + high[c] * blue.fract())
}

fn source_chart() -> DecodedImage {
    // Constant 16x16 patches keep source filtering simple; all comparisons use
    // the same native 96x64 domain. Include unequal channels and both sides of
    // B-plane tile-row boundaries, as well as fractional R/G/B grid positions.
    let colors = [
        [0.0, 0.0, 0.0],
        [0.35, 0.24, 0.18],
        [0.52, 0.34, 0.27],
        [0.76, 0.57, 0.45],
        [0.18, 0.09, 0.055],
        [0.92, 0.75, 0.64],
        [0.012, 0.025, 0.006],
        [0.04, 0.02, 0.07],
        [0.4, 0.2, 0.1],
        [0.4, 0.7, 0.8],
        [0.1, 0.8, 0.3],
        [0.8, 0.1, 0.6],
        [0.31, 0.63, 7.0 / 63.0 - 0.0005],
        [0.31, 0.63, 7.0 / 63.0 + 0.0005],
        [0.61, 0.27, 8.0 / 63.0 - 0.0005],
        [0.61, 0.27, 8.0 / 63.0 + 0.0005],
        [0.21, 0.49, 15.0 / 63.0],
        [0.21, 0.49, 16.0 / 63.0],
        [0.0, 1.0, 55.0 / 63.0],
        [1.0, 0.0, 56.0 / 63.0],
        [0.73, 0.13, 0.997],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let mut pixels_f16 = Vec::with_capacity((WIDTH * HEIGHT * 8) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let rgb = colors[((y / 16) * 6 + x / 16) as usize];
            for value in [rgb[0], rgb[1], rgb[2], 1.0] {
                pixels_f16.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
        }
    }
    DecodedImage {
        width: WIDTH,
        height: HEIGHT,
        pixels_f16,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "original-whitening-contract".into(),
        exif: ExifInfo::default(),
    }
}

fn face_mask(red: u8, green: u8) -> Vec<u8> {
    [red, green, 0, 255].repeat((WIDTH * HEIGHT) as usize)
}

fn shader_apply(lut: &[u8], rgb: [f32; 3], mask: f32, amount: f32) -> [f32; 3] {
    let alpha = mask * (amount / 100.0).clamp(0.0, 1.0);
    if alpha <= 0.001 {
        return rgb;
    }
    let mapped = shader_lut(lut, rgb);
    std::array::from_fn(|c| rgb[c] * (1.0 - alpha) + mapped[c] * alpha)
}

fn expected_source(source: &DecodedImage, mask: &[u8], whiten: f32, ruddy: f32) -> DecodedImage {
    let mut expected = source_chart();
    expected.pixels_f16.copy_from_slice(&source.pixels_f16);
    for ((input, output), mask) in source
        .pixels_f16
        .chunks_exact(8)
        .zip(expected.pixels_f16.chunks_exact_mut(8))
        .zip(mask.chunks_exact(4))
    {
        // Consume actual source half values, not the unquantized chart literals.
        let rgb =
            std::array::from_fn(|c| f16::from_le_bytes([input[c * 2], input[c * 2 + 1]]).to_f32());
        let coverage =
            ((mask[0] as f32 / 255.0) * (1.0 - mask[1] as f32 / 255.0)).max(mask[2] as f32 / 255.0);
        let whitened = shader_apply(LUT, rgb, coverage, whiten);
        let result = shader_apply(RUDDY_LUT, whitened, coverage, ruddy);
        for c in 0..3 {
            output[c * 2..c * 2 + 2].copy_from_slice(&f16::from_f32(result[c]).to_le_bytes());
        }
    }
    expected
}

fn assert_pixels(label: &str, actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len(), "{label}: frame byte count");
    let mut total = 0u64;
    let mut maximum = 0u8;
    let mut worst = 0;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if index % 4 == 3 {
            assert_eq!(actual, expected, "{label}: alpha at pixel {}", index / 4);
            continue;
        }
        let difference = actual.abs_diff(expected);
        total += difference as u64;
        if difference > maximum {
            maximum = difference;
            worst = index;
        }
    }
    let mae = total as f64 / (actual.len() / 4 * 3) as f64;
    eprintln!(
        "{label}: RGB MAE={mae:.6} max={maximum} worst=({}, {}) channel={}",
        worst / 4 % WIDTH as usize,
        worst / 4 / WIDTH as usize,
        worst % 4
    );
    // The oracle re-encodes its mapped source to f16, while the worker retains
    // float working-linear values. One output byte allows that half roundtrip.
    assert!(
        maximum <= 1,
        "{label}: RGB MAE={mae:.6} max={maximum}, expected <=1 byte"
    );
}

#[test]
fn original_asset_and_scalar_shader_oracle_are_anchored() {
    assert_eq!(
        format!("{:x}", Sha256::digest(LUT)),
        "a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad",
        "original row-major RGB asset from assets/pixcake/source-manifest.json"
    );
    assert_eq!(shader_lut(LUT, [0.0; 3]), [0.0; 3]);
    assert_eq!(shader_lut(LUT, [1.0; 3]), [1.0; 3]);
    for b in [0usize, 7, 8, 15, 16, 55, 56, 63] {
        let rgb = [11.0 / 63.0, 47.0 / 63.0, b as f32 / 63.0];
        let offset = (((b / 8 * 64 + 47) * 512) + b % 8 * 64 + 11) * 3;
        for (c, value) in shader_lut(LUT, rgb).into_iter().enumerate() {
            assert!(
                (value - LUT[offset + c] as f32 / 255.0).abs() < 0.000002,
                "tile boundary b={b}, channel={c}"
            );
        }
    }
    let a = shader_lut(LUT, [0.4, 0.2, 0.1]);
    let b = shader_lut(LUT, [0.4, 0.7, 0.8]);
    assert!(
        (a[0] - b[0]).abs() > 0.005,
        "same red must produce different red when other source channels change"
    );
    let skin = [0.52, 0.34, 0.27];
    let mapped = shader_lut(LUT, skin);
    assert!(
        ((mapped[0] - skin[0]) - (mapped[2] - skin[2])).abs() > 0.02,
        "original LUT has channel-specific color effects beyond brightness"
    );
}

#[test]
fn original_ruddy_asset_and_chain_order_are_anchored() {
    assert_eq!(
        format!("{:x}", Sha256::digest(RUDDY_LUT)),
        "fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0"
    );
    for (rgb, offset) in [([0.0; 3], 0), ([1.0; 3], RUDDY_LUT.len() - 3)] {
        let expected = std::array::from_fn(|c| RUDDY_LUT[offset + c] as f32 / 255.0);
        assert_eq!(shader_lut(RUDDY_LUT, rgb), expected, "raw-derived endpoint");
    }
    let rgb = [0.784761727, 0.0917120054, 0.0147490511];
    let forward = shader_apply(
        RUDDY_LUT,
        shader_apply(LUT, rgb, 0.916019619, 100.0),
        0.916019619,
        100.0,
    );
    let reverse = shader_apply(
        LUT,
        shader_apply(RUDDY_LUT, rgb, 0.916019619, 100.0),
        0.916019619,
        100.0,
    );
    assert!(
        (forward[0] - reverse[0]).abs() > 0.1,
        "oracle must reject reversed LUT order"
    );
    assert_eq!(shader_apply(RUDDY_LUT, rgb, 1.0, 0.0), rgb);
    assert_eq!(shader_apply(RUDDY_LUT, rgb, 0.0, 100.0), rgb);
    assert_eq!(shader_apply(RUDDY_LUT, rgb, 1.0, 0.05), rgb);
}

#[test]
fn product_worker_matches_original_ruddy_and_whitening_chain() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!(
            "IGNORED: PM_HALIDE_WORKER absent; original ruddy/chain worker pixels were NOT checked"
        );
        return;
    };
    let engine = ProductHalideEngine::spawn(worker).expect("spawn supplied product worker");
    let source = source_chart();
    let neutral = AdjustParams::default();
    let render = |params: &AdjustParams| {
        engine
            .render_region_rgba(0, 0, WIDTH, HEIGHT, params)
            .unwrap()
            .rgba
    };
    engine.load_source(&source).unwrap();
    let baseline = render(&neutral);
    let full_mask = face_mask(255, 0);
    let mut mixed_mask = full_mask.clone();
    for (i, pixel) in mixed_mask.chunks_exact_mut(4).enumerate() {
        let x = i % WIDTH as usize;
        if x < 24 {
            pixel[0] = 0;
        } else if x >= 72 {
            pixel[1] = 255;
        }
    }
    let body_mask = [0, 255, 255, 255].repeat((WIDTH * HEIGHT) as usize);
    for (label, mask) in [
        ("full", full_mask),
        ("partial", face_mask(128, 0)),
        ("body only despite protected face", body_mask),
        ("background", face_mask(0, 0)),
        ("protected face", face_mask(255, 255)),
        ("mixed background/protection", mixed_mask),
    ] {
        for (whiten, ruddy) in [
            (0.0, 100.0),
            (0.0, 50.0),
            (100.0, 100.0),
            (35.0, 80.0),
            (100.0, 0.05),
            (0.05, 100.0),
        ] {
            engine.load_source(&source).unwrap();
            engine.set_face_mask_rgba(WIDTH, HEIGHT, &mask).unwrap();
            assert_eq!(render(&neutral), baseline, "{label}: both controls zero");
            let params = AdjustParams {
                skin_whiten: whiten,
                skin_ruddy: ruddy,
                ..Default::default()
            };
            let actual = render(&params);
            if label == "background" || label == "protected face" {
                assert_eq!(actual, baseline, "{label}: shared zero skin coverage");
            } else {
                assert_ne!(actual, baseline, "{label}: active original color LUT");
            }
            if label == "full" && whiten == 100.0 && ruddy == 100.0 {
                assert_eq!(
                    actual,
                    engine.export_rgba(&params).unwrap().rgba,
                    "chain preview/export parity"
                );
                assert!(engine.export_tile_plan(24).unwrap().tile_count > 1);
                assert_eq!(
                    actual,
                    engine.export_rgba_with_tile_edge(&params, 24).unwrap().rgba,
                    "chain nonzero tile origins"
                );
                let region = engine.render_region_rgba(19, 11, 37, 29, &params).unwrap();
                for y in 0..29usize {
                    let offset = ((y + 11) * WIDTH as usize + 19) * 4;
                    assert_eq!(
                        &region.rgba[y * 37 * 4..(y + 1) * 37 * 4],
                        &actual[offset..offset + 37 * 4]
                    );
                }
            }
            engine
                .load_source(&expected_source(&source, &mask, whiten, ruddy))
                .unwrap();
            assert_pixels(
                &format!("{label}: original white={whiten} ruddy={ruddy}"),
                &actual,
                &render(&neutral),
            );
        }
    }
    engine.load_source(&source).unwrap();
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &face_mask(255, 0))
        .unwrap();
    assert_eq!(
        render(&AdjustParams {
            skin_ruddy: 0.05,
            ..Default::default()
        }),
        baseline,
        "ruddy strict threshold"
    );
    engine.clear_face_mask().unwrap();
    assert_eq!(
        render(&AdjustParams {
            skin_whiten: 100.0,
            skin_ruddy: 100.0,
            ..Default::default()
        }),
        baseline,
        "absent mask"
    );
}

#[test]
fn product_whitening_preserves_linear_hdr_headroom() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("IGNORED: PM_HALIDE_WORKER absent; whitening HDR headroom was NOT checked");
        return;
    };
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    let pixel = [2.0f32, 1.5, 1.25, 1.0]
        .into_iter()
        .flat_map(|value| f16::from_f32(value).to_le_bytes())
        .collect::<Vec<_>>();
    let source = DecodedImage {
        width: WIDTH,
        height: HEIGHT,
        pixels_f16: pixel.repeat((WIDTH * HEIGHT) as usize),
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "whitening-hdr-headroom".into(),
        exif: ExifInfo::default(),
    };
    engine.load_source(&source).unwrap();
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &face_mask(255, 0))
        .unwrap();
    let params = AdjustParams {
        hdr_enabled: true,
        hdr_max_ev: 3.0,
        ..Default::default()
    };
    let before = engine.export_hdr_rgba(&params).unwrap();
    let mapped = [(100.0, 0.0), (0.0, 100.0), (100.0, 100.0)].map(|(whiten, ruddy)| {
        engine
            .export_hdr_rgba(&AdjustParams {
                skin_whiten: whiten,
                skin_ruddy: ruddy,
                ..params.clone()
            })
            .unwrap()
    });
    assert!(
        before
            .rgba
            .chunks_exact(4)
            .any(|pixel| pixel[..3].iter().any(|value| *value > 1.0)),
        "fixture must contain actual output HDR headroom"
    );
    for after in mapped {
        assert_eq!(
            after.rgba, before.rgba,
            "the raw-derived white endpoints must retain scene-linear HDR excess once"
        );
    }
}

#[test]
fn product_worker_matches_original_whitening_lut_and_mask_contract() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!(
            "IGNORED: PM_HALIDE_WORKER absent; original whitening worker pixels were NOT checked"
        );
        return;
    };
    // An explicitly supplied invalid worker must fail, never silently skip.
    let engine = ProductHalideEngine::spawn(worker).expect("spawn supplied product worker");
    let source = source_chart();
    engine
        .load_source(&source)
        .expect("load gamma-sRGB f16 chart");
    let neutral = AdjustParams::default();
    let render = |params: &AdjustParams| {
        engine
            .render_region_rgba(0, 0, WIDTH, HEIGHT, params)
            .expect("render native product preview")
            .rgba
    };
    let baseline = render(&neutral);
    let full_mask = face_mask(255, 0);
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &full_mask)
        .unwrap();
    assert_eq!(render(&neutral), baseline, "zero amount preserves source");
    let full_params = AdjustParams {
        skin_whiten: 100.0,
        ..Default::default()
    };
    let full = render(&full_params);
    assert_ne!(
        full, baseline,
        "nonzero skin colors must actually use the LUT"
    );
    let black = ((8 * WIDTH + 8) * 4) as usize;
    assert_eq!(&baseline[black..black + 3], &[0, 0, 0]);
    assert_eq!(
        &full[black..black + 3],
        &[0, 0, 0],
        "original LUT fixes black at black; the old linear 0.12 white push lifts it"
    );
    let threshold = AdjustParams {
        skin_whiten: 0.05,
        ..Default::default()
    };
    assert_eq!(
        render(&threshold),
        baseline,
        "alpha=0.0005 does not pass the shader's strict >0.001 threshold"
    );
    let half = render(&AdjustParams {
        skin_whiten: 50.0,
        ..Default::default()
    });
    assert_ne!(half, baseline, "half blend must be observable");
    assert_ne!(
        half, full,
        "half blend must differ from full LUT replacement"
    );

    assert_eq!(
        full,
        engine.export_rgba(&full_params).unwrap().rgba,
        "native preview/export whitening parity"
    );
    let plan = engine.export_tile_plan(24).unwrap();
    assert!(plan.tile_count > 1, "exercise nonzero tile origins");
    assert_eq!(
        full,
        engine
            .export_rgba_with_tile_edge(&full_params, 24)
            .unwrap()
            .rgba,
        "whitening must preserve parity across nonzero tile origins"
    );
    let region = engine
        .render_region_rgba(19, 11, 37, 29, &full_params)
        .unwrap();
    for y in 0..29usize {
        let offset = ((y + 11) * WIDTH as usize + 19) * 4;
        assert_eq!(
            &region.rgba[y * 37 * 4..(y + 1) * 37 * 4],
            &full[offset..offset + 37 * 4],
            "native region at nonzero origin, row {y}"
        );
    }

    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &face_mask(255, 255))
        .unwrap();
    assert_eq!(
        render(&full_params),
        baseline,
        "G255 protects full R coverage"
    );
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &face_mask(0, 0))
        .unwrap();
    assert_eq!(render(&full_params), baseline, "R0 background is unchanged");
    engine.clear_face_mask().unwrap();
    assert_eq!(
        render(&full_params),
        baseline,
        "absent mask leaves image unchanged"
    );

    let mut mixed_mask = full_mask.clone();
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let offset = (y * WIDTH as usize + x) * 4;
            if x < 24 {
                mixed_mask[offset] = 0;
            } else if x >= 72 {
                mixed_mask[offset + 1] = 255;
            }
        }
    }
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &mixed_mask)
        .unwrap();
    let mixed = render(&full_params);
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let offset = (y * WIDTH as usize + x) * 4;
            let expected = if (24..72).contains(&x) {
                &full
            } else {
                &baseline
            };
            assert_eq!(
                &mixed[offset..offset + 4],
                &expected[offset..offset + 4],
                "cached skin/protection mask coverage at {x},{y}"
            );
        }
    }
    let half_mask = face_mask(128, 0);
    engine
        .set_face_mask_rgba(WIDTH, HEIGHT, &half_mask)
        .unwrap();
    let mask_half = render(&full_params);

    // Feed independently mapped gamma-f16 sources through the same white=0
    // product pipeline. This isolates LUT/alpha behavior without duplicating
    // downstream color math or comparing different resize/color domains.
    for (label, amount, mask, actual) in [
        ("full original LUT", 100.0, &full_mask, &full),
        ("half amount in gamma space", 50.0, &full_mask, &half),
        ("half mask in gamma space", 100.0, &half_mask, &mask_half),
        ("background and G255 protection", 100.0, &mixed_mask, &mixed),
    ] {
        engine
            .load_source(&expected_source(&source, mask, amount, 0.0))
            .unwrap();
        let expected = render(&neutral);
        assert_pixels(label, actual, &expected);
    }
}
