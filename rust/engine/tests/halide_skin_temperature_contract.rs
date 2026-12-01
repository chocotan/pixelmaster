//! Original SkinAdjustV2.frag white -> ruddy -> temperature -> tint worker contract.
//! PM_HALIDE_WORKER must name a protocol-v44 worker; absent means SKIPPED pixels.
//! Only this test target is needed; no existing worker test module is included.
use half::f16;
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use sha2::{Digest, Sha256};

const WHITE: &[u8] = include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-whiten.rgb");
const RED: &[u8] = include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-ruddy.rgb");
const COLD: &[u8] = include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-cold.rgb");
const WARM: &[u8] = include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-warm.rgb");
const GREEN: &[u8] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-tint-green.rgb");
const MAGENTA: &[u8] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/skin-tint-magenta.rgb");

// Independent normalized GL texture2D, half-texel centers, bilinear CLAMP_TO_EDGE.
fn texture(lut: &[u8], u: f32, v: f32) -> [f32; 3] {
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

// Literal two-plane 64^3 shader lookup; production packed GPU buffers are unused.
fn lookup(lut: &[u8], rgb: [f32; 3]) -> [f32; 3] {
    let blue = rgb[2] * 63.0;
    let plane = |b: f32| {
        let row = (b / 8.0).floor();
        texture(
            lut,
            (b - row * 8.0) * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[0],
            row * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[1],
        )
    };
    let low = plane(blue.floor());
    let high = plane(blue.ceil());
    std::array::from_fn(|c| low[c] * (1.0 - blue.fract()) + high[c] * blue.fract())
}

fn apply(lut: &[u8], rgb: [f32; 3], coverage: f32, amount: f32) -> [f32; 3] {
    let alpha = coverage * (amount.abs() / 100.0).clamp(0.0, 1.0);
    if alpha <= 0.001 {
        return rgb;
    }
    let mapped = lookup(lut, rgb);
    std::array::from_fn(|c| rgb[c] * (1.0 - alpha) + mapped[c] * alpha)
}

fn chain(rgb: [f32; 3], coverage: f32, p: &AdjustParams) -> [f32; 3] {
    let rgb = apply(WHITE, rgb, coverage, p.skin_whiten);
    let rgb = apply(RED, rgb, coverage, p.skin_ruddy);
    let rgb = apply(
        if p.skin_temperature < 0.0 { COLD } else { WARM },
        rgb,
        coverage,
        p.skin_temperature,
    );
    apply(
        if p.skin_tint < 0.0 { GREEN } else { MAGENTA },
        rgb,
        coverage,
        p.skin_tint,
    )
}

fn image(
    width: u32,
    height: u32,
    encoding: SourceEncoding,
    pixel: impl Fn(u32, u32) -> [f32; 4],
) -> DecodedImage {
    let mut pixels_f16 = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            for value in pixel(x, y) {
                pixels_f16.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16,
        encoding,
        as_shot_wb: None,
        format: "original-skin-temperature-tint-contract".into(),
        exif: ExifInfo::default(),
    }
}

fn chart(width: u32, height: u32) -> DecodedImage {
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
    image(width, height, SourceEncoding::GammaSrgb, |x, y| {
        let rgb = colors[((y * 4 / height) * 6 + x * 6 / width) as usize];
        [
            rgb[0],
            rgb[1],
            rgb[2],
            [0.0, 0.125, 0.5, 0.875, 1.0][((x / 5 + y / 7) % 5) as usize],
        ]
    })
}

fn mask(source: &DecodedImage, rgba: [u8; 4]) -> Vec<u8> {
    rgba.repeat((source.width * source.height) as usize)
}

fn coverage(m: &[u8]) -> f32 {
    ((m[0] as f32 / 255.0) * (1.0 - m[1] as f32 / 255.0)).max(m[2] as f32 / 255.0)
}

fn expected(source: &DecodedImage, mask: &[u8], p: &AdjustParams) -> DecodedImage {
    let mut result = image(source.width, source.height, source.encoding, |_, _| {
        [0.0; 4]
    });
    result.pixels_f16.copy_from_slice(&source.pixels_f16);
    for ((input, output), m) in source
        .pixels_f16
        .chunks_exact(8)
        .zip(result.pixels_f16.chunks_exact_mut(8))
        .zip(mask.chunks_exact(4))
    {
        // Use actual uploaded half values, and preserve the original alpha bits.
        let original: [f32; 3] =
            std::array::from_fn(|c| f16::from_le_bytes([input[c * 2], input[c * 2 + 1]]).to_f32());
        let linear = matches!(source.encoding, SourceEncoding::LinearSrgb);
        let rgb = if linear {
            original
                .map(|v| {
                    if v <= 0.0031308 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1.0 / 2.4) - 0.055
                    }
                })
                .map(|v| v.clamp(0.0, 1.0))
        } else {
            original
        };
        let mapped = chain(rgb, coverage(m), p);
        for c in 0..3 {
            let value = if linear {
                let v = mapped[c];
                (if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }) + (original[c] - 1.0).max(0.0)
            } else {
                mapped[c]
            };
            output[c * 2..c * 2 + 2].copy_from_slice(&f16::from_f32(value).to_le_bytes());
        }
    }
    result
}

fn worker() -> Option<ProductHalideEngine> {
    let Some(path) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("SKIPPED: PM_HALIDE_WORKER absent; temperature/tint real worker pixels NOT VERIFIED (this is not a GPU PASS)");
        return None;
    };
    Some(ProductHalideEngine::spawn(path).expect(
        "supplied worker must support protocol v44; v43 rejection is not a new pixel regression",
    ))
}

fn render(engine: &ProductHalideEngine, source: &DecodedImage, p: &AdjustParams) -> Vec<u8> {
    engine
        .render_region_rgba(0, 0, source.width, source.height, p)
        .unwrap()
        .rgba
}

fn assert_pixels(label: &str, actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len(), "{label}: byte count");
    let mut max = 0;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if i % 4 == 3 {
            assert_eq!(a, b, "{label}: exact alpha pixel {}", i / 4);
        } else {
            max = max.max(a.abs_diff(b));
        }
    }
    eprintln!("{label}: max RGB byte error={max}; exact alpha");
    // Neutral oracle reuploads f16; active worker keeps intermediate float RGB.
    assert!(
        max <= 1,
        "{label}: RGB error {max} exceeds one half-roundtrip byte"
    );
}

fn controls(temperature: f32, tint: f32) -> AdjustParams {
    AdjustParams {
        skin_temperature: temperature,
        skin_tint: tint,
        ..Default::default()
    }
}

fn combined() -> AdjustParams {
    AdjustParams {
        skin_whiten: 50.0,
        skin_ruddy: 30.0,
        ..controls(40.0, -35.0)
    }
}

#[test]
fn original_assets_and_independent_shader_coordinates_are_anchored() {
    for (name, lut, sha) in [
        (
            "cold",
            COLD,
            "f8113b9bd53057d1ef58f817f973a5f57e67d927a3fb978f0d8a90e6a23fb712",
        ),
        (
            "warm",
            WARM,
            "83049ce75c2b68ea70d644b8037dd7231ad2cfd535e0ff7525ec7337d92afb11",
        ),
        (
            "green",
            GREEN,
            "6b2c95ea7c2f381383020a3444105e46a6968aba812b85ecb304614f0b18937a",
        ),
        (
            "magenta",
            MAGENTA,
            "da9d4ecb87b34e50fed98f0966bad8d6ca72e385aebfc7984e46a0c235e5f4d4",
        ),
    ] {
        assert_eq!(lut.len(), 512 * 512 * 3, "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(lut)),
            sha,
            "original {name} asset"
        );
        // Eight neutral anchors plus asymmetric nodes at all atlas row seams.
        for b in [0usize, 7, 8, 15, 16, 55, 56, 63] {
            for (r, g) in [(b, b), (11, 47), (0, 63), (63, 0)] {
                let rgb = [r as f32 / 63.0, g as f32 / 63.0, b as f32 / 63.0];
                let offset = ((b / 8 * 64 + g) * 512 + b % 8 * 64 + r) * 3;
                for (c, v) in lookup(lut, rgb).into_iter().enumerate() {
                    assert!(
                        (v - lut[offset + c] as f32 / 255.0).abs() < 0.000002,
                        "{name}: original 64^3 node {r},{g},{b} c={c}"
                    );
                }
            }
        }
    }
    let skin = [0.52, 0.34, 0.27];
    let cold = chain(skin, 1.0, &controls(-100.0, 0.0));
    let warm = chain(skin, 1.0, &controls(100.0, 0.0));
    assert!(
        warm[0] - warm[2] > cold[0] - cold[2],
        "signed temperature direction"
    );
    let green = chain(skin, 1.0, &controls(0.0, -100.0));
    let magenta = chain(skin, 1.0, &controls(0.0, 100.0));
    assert!(
        magenta[0] + magenta[2] - 2.0 * magenta[1] > green[0] + green[2] - 2.0 * green[1],
        "signed tint direction"
    );
    let mut order_difference = 0.0f32;
    let source = chart(96, 64);
    for pixel in source.pixels_f16.chunks_exact(8) {
        let rgb =
            std::array::from_fn(|c| f16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]]).to_f32());
        let forward = chain(rgb, 1.0, &combined());
        let reverse = apply(
            WHITE,
            apply(
                RED,
                apply(WARM, apply(GREEN, rgb, 1.0, 35.0), 1.0, 40.0),
                1.0,
                30.0,
            ),
            1.0,
            50.0,
        );
        for c in 0..3 {
            order_difference = order_difference.max((forward[c] - reverse[c]).abs());
        }
    }
    assert!(
        order_difference > 0.005,
        "fixture must reject reversed same-gamma chain: {order_difference}"
    );
    for amount in [-0.1, -0.099, 0.0, 0.099, 0.1] {
        assert_eq!(
            chain(skin, 1.0, &controls(amount, amount)),
            skin,
            "strict alpha <=0.001 threshold"
        );
    }
    assert_ne!(chain(skin, 1.0, &controls(0.101, -0.101)), skin);
}

#[test]
fn real_worker_signed_controls_match_original_scalar_oracle() {
    let Some(engine) = worker() else { return };
    for (width, height) in [(96, 64), (127, 95)] {
        let source = chart(width, height);
        for rgba in [
            [255, 0, 0, 255],
            [128, 0, 0, 255],
            [200, 97, 0, 255],
            [0, 255, 180, 255],
        ] {
            let mask = mask(&source, rgba);
            for p in [
                controls(-100.0, 0.0),
                controls(100.0, 0.0),
                controls(-37.0, 0.0),
                controls(37.0, 0.0),
                controls(0.0, -100.0),
                controls(0.0, 100.0),
                controls(0.0, -37.0),
                controls(0.0, 37.0),
                combined(),
            ] {
                engine.load_source(&source).unwrap();
                engine.set_face_mask_rgba(width, height, &mask).unwrap();
                let actual = render(&engine, &source, &p);
                let expected = expected(&source, &mask, &p);
                engine.load_source(&expected).unwrap();
                let neutral = render(&engine, &source, &AdjustParams::default());
                assert_pixels(
                    &format!(
                        "{width}x{height} mask={rgba:?} white={} red={} temp={} tint={}",
                        p.skin_whiten, p.skin_ruddy, p.skin_temperature, p.skin_tint
                    ),
                    &actual,
                    &neutral,
                );
            }
        }
    }
}

#[test]
fn real_worker_zero_protection_threshold_and_existing_white_red_are_exact() {
    let Some(engine) = worker() else { return };
    let source = chart(96, 64);
    let neutral = AdjustParams::default();
    engine.load_source(&source).unwrap();
    let baseline = render(&engine, &source, &neutral);
    for rgba in [[0, 0, 0, 255], [255, 255, 0, 255], [0, 0, 0, 0]] {
        engine
            .set_face_mask_rgba(source.width, source.height, &mask(&source, rgba))
            .unwrap();
        for p in [controls(-100.0, -100.0), controls(100.0, 100.0), combined()] {
            assert_eq!(
                render(&engine, &source, &p),
                baseline,
                "zero coverage {rgba:?}"
            );
        }
    }
    engine
        .set_face_mask_rgba(
            source.width,
            source.height,
            &mask(&source, [255, 0, 0, 255]),
        )
        .unwrap();
    assert_eq!(
        render(&engine, &source, &neutral),
        baseline,
        "all controls zero"
    );
    for amount in [-0.1, -0.099, 0.099, 0.1] {
        assert_eq!(
            render(&engine, &source, &controls(amount, amount)),
            baseline,
            "strict signed threshold {amount}"
        );
    }
    for p in [
        controls(-0.101, 0.0),
        controls(0.101, 0.0),
        controls(0.0, -0.101),
        controls(0.0, 0.101),
    ] {
        let actual = render(&engine, &source, &p);
        engine
            .load_source(&expected(&source, &mask(&source, [255, 0, 0, 255]), &p))
            .unwrap();
        assert_pixels(
            "just above signed threshold",
            &actual,
            &render(&engine, &source, &neutral),
        );
        engine.load_source(&source).unwrap();
        engine
            .set_face_mask_rgba(
                source.width,
                source.height,
                &mask(&source, [255, 0, 0, 255]),
            )
            .unwrap();
    }
    for (white, red) in [(50.0, 0.0), (0.0, 30.0), (50.0, 30.0)] {
        let old = AdjustParams {
            skin_whiten: white,
            skin_ruddy: red,
            ..Default::default()
        };
        let old_response = render(&engine, &source, &old);
        assert_ne!(
            old_response, baseline,
            "existing white/red fixture is active"
        );
        assert_eq!(
            render(
                &engine,
                &source,
                &AdjustParams {
                    skin_temperature: 0.0,
                    skin_tint: 0.0,
                    ..old
                }
            ),
            old_response,
            "new zero preserves existing white/red response"
        );
        engine
            .load_source(&expected(&source, &mask(&source, [255, 0, 0, 255]), &old))
            .unwrap();
        assert_pixels(
            "existing white/red independent oracle",
            &old_response,
            &render(&engine, &source, &neutral),
        );
        engine.load_source(&source).unwrap();
        engine
            .set_face_mask_rgba(
                source.width,
                source.height,
                &mask(&source, [255, 0, 0, 255]),
            )
            .unwrap();
    }
    let cold = render(&engine, &source, &controls(-100.0, 0.0));
    let warm = render(&engine, &source, &controls(100.0, 0.0));
    let green = render(&engine, &source, &controls(0.0, -100.0));
    let magenta = render(&engine, &source, &controls(0.0, 100.0));
    assert_ne!(cold, warm, "both temperature directions observable");
    assert_ne!(green, magenta, "both tint directions observable");
    engine.clear_face_mask().unwrap();
    assert_eq!(
        render(&engine, &source, &combined()),
        baseline,
        "absent mask"
    );
}

#[test]
fn real_worker_odd_tiles_and_nonzero_regions_are_bitwise_equal() {
    let Some(engine) = worker() else { return };
    let source = chart(127, 95);
    let mut mask = mask(&source, [177, 31, 0, 255]);
    for (i, m) in mask.chunks_exact_mut(4).enumerate() {
        let x = i % source.width as usize;
        let y = i / source.width as usize;
        if x < 19 || y < 13 {
            m[0] = 0;
        }
        if (43..68).contains(&x) && (29..51).contains(&y) {
            m[1] = 255;
        }
    }
    engine.load_source(&source).unwrap();
    engine
        .set_face_mask_rgba(source.width, source.height, &mask)
        .unwrap();
    let baseline = render(&engine, &source, &AdjustParams::default());
    for p in [controls(-100.0, 37.0), controls(100.0, -37.0), combined()] {
        let whole = render(&engine, &source, &p);
        assert_ne!(whole, baseline);
        assert_eq!(
            whole,
            engine.export_rgba(&p).unwrap().rgba,
            "native preview/export"
        );
        for edge in [17, 23] {
            assert!(engine.export_tile_plan(edge).unwrap().tile_count > 1);
            assert_eq!(
                whole,
                engine.export_rgba_with_tile_edge(&p, edge).unwrap().rgba,
                "odd tiles edge={edge}"
            );
        }
        let region = engine.render_region_rgba(19, 11, 53, 37, &p).unwrap();
        for y in 0..37usize {
            let start = ((y + 11) * source.width as usize + 19) * 4;
            assert_eq!(
                &region.rgba[y * 53 * 4..(y + 1) * 53 * 4],
                &whole[start..start + 53 * 4],
                "nonzero origin row {y}"
            );
        }
        for (i, m) in mask.chunks_exact(4).enumerate() {
            if coverage(m) == 0.0 {
                assert_eq!(
                    &whole[i * 4..i * 4 + 4],
                    &baseline[i * 4..i * 4 + 4],
                    "protected/background pixel {i}"
                );
            }
        }
    }
}

#[test]
fn real_worker_preview_mask_coverage_stays_in_source_coordinates() {
    let Some(engine) = worker() else { return };
    let source = image(96, 64, SourceEncoding::GammaSrgb, |_, _| {
        [0.52, 0.34, 0.27, 0.625]
    });
    let mut mask = mask(&source, [0, 0, 0, 255]);
    for y in 12..52usize {
        for x in 16..80usize {
            let m = &mut mask[(y * 96 + x) * 4..(y * 96 + x + 1) * 4];
            m[0] = 255;
            if (42..54).contains(&x) && (24..36).contains(&y) {
                m[1] = 255;
            }
        }
    }
    engine.load_source(&source).unwrap();
    engine.set_face_mask_rgba(96, 64, &mask).unwrap();
    for p in [
        controls(-100.0, 0.0),
        controls(100.0, 0.0),
        controls(0.0, -100.0),
        controls(0.0, 100.0),
    ] {
        let full = engine.render_rgba(96, 64, &p).unwrap().rgba;
        let half = engine.render_rgba(48, 32, &p).unwrap().rgba;
        let full_zero = engine
            .render_rgba(96, 64, &AdjustParams::default())
            .unwrap()
            .rgba;
        let half_zero = engine
            .render_rgba(48, 32, &AdjustParams::default())
            .unwrap()
            .rgba;
        for (x, y, active) in [
            (12, 10, true),
            (18, 20, true),
            (34, 21, true),
            (24, 15, false),
            (4, 4, false),
            (44, 20, false),
        ] {
            let a = (y * 48 + x) * 4;
            let b = ((y * 2) * 96 + x * 2) * 4;
            if active {
                let mut delta = 0;
                for c in 0..3 {
                    let small = half[a + c] as i32 - half_zero[a + c] as i32;
                    let large = full[b + c] as i32 - full_zero[b + c] as i32;
                    delta = delta.max(small.abs());
                    assert!(
                        (small - large).abs() <= 1,
                        "coverage at {x},{y} changed with preview extent: {small}/{large}"
                    );
                }
                assert!(delta > 2, "active interior must visibly respond at {x},{y}");
            } else {
                assert_eq!(
                    &half[a..a + 4],
                    &half_zero[a..a + 4],
                    "half protected/background {x},{y}"
                );
                assert_eq!(
                    &full[b..b + 4],
                    &full_zero[b..b + 4],
                    "full protected/background {x},{y}"
                );
            }
            assert_eq!(half[a + 3], half_zero[a + 3]);
            assert_eq!(full[b + 3], full_zero[b + 3]);
        }
    }
}

#[test]
fn real_worker_hdr_is_finite_preserves_alpha_and_matches_independent_oracle() {
    let Some(engine) = worker() else { return };
    let source = image(96, 64, SourceEncoding::LinearSrgb, |x, y| {
        let rgb = [[2.0, 1.5, 1.25], [1.4, 0.24, 0.09], [0.18, 0.09, 0.055]][(x / 32) as usize];
        [rgb[0], rgb[1], rgb[2], [0.125, 0.5, 1.0][(y % 3) as usize]]
    });
    let mask = mask(&source, [211, 19, 0, 255]);
    let neutral = AdjustParams {
        hdr_enabled: true,
        hdr_max_ev: 3.0,
        ..Default::default()
    };
    for p in [
        controls(-100.0, 0.0),
        controls(100.0, 0.0),
        controls(0.0, -100.0),
        controls(0.0, 100.0),
        combined(),
    ] {
        engine.load_source(&source).unwrap();
        engine.set_face_mask_rgba(96, 64, &mask).unwrap();
        let baseline = engine.export_hdr_rgba(&neutral).unwrap();
        let actual = engine
            .export_hdr_rgba(&AdjustParams {
                hdr_enabled: true,
                hdr_max_ev: 3.0,
                ..p
            })
            .unwrap();
        engine.load_source(&expected(&source, &mask, &p)).unwrap();
        let oracle = engine.export_hdr_rgba(&neutral).unwrap();
        let mut max = 0.0f32;
        assert_eq!(actual.rgba.len(), oracle.rgba.len());
        for (i, ((&a, &b), &zero)) in actual
            .rgba
            .iter()
            .zip(&oracle.rgba)
            .zip(&baseline.rgba)
            .enumerate()
        {
            assert!(a.is_finite(), "HDR finite channel {i}");
            if i % 4 == 3 {
                assert_eq!(a.to_bits(), b.to_bits(), "oracle alpha {i}");
                assert_eq!(a.to_bits(), zero.to_bits(), "unchanged alpha {i}");
            } else {
                assert!((0.0..=8.0).contains(&a), "HDR range channel {i}: {a}");
                max = max.max((a - b).abs());
            }
        }
        assert!(
            actual
                .rgba
                .chunks_exact(4)
                .any(|v| v[..3].iter().any(|v| *v > 1.0)),
            "actual output retains HDR headroom"
        );
        eprintln!(
            "HDR original scalar oracle temp={} tint={}: max float error={max}",
            p.skin_temperature, p.skin_tint
        );
        assert!(max <= 0.004, "HDR oracle half-roundtrip error {max}");
    }
}
