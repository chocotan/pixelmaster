//! Original WhitenTeethV3 pixel arithmetic with explicit target semantic-mask adaptation.
use half::f16;
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use sha2::{Digest, Sha256};
const W: u32 = 96;
const H: u32 = 64;
const WHITEN: &[u8] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/teeth-whiten.rgb");
const BRIGHT: &[u8] =
    include_bytes!("../../pm-halide-worker/halide/assets/pixcake/teeth-bright.rgb");
fn lookup(lut: &[u8], rgb: [f32; 3]) -> [f32; 3] {
    let blue = rgb[2] * 63.0;
    let plane = |slice: f32| {
        let row = (slice / 8.0).floor();
        let column = slice - row * 8.0;
        let x = (column * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[0]) * 512.0 - 0.5;
        let y = (row * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[1]) * 512.0 - 0.5;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let tx = x - x.floor();
        let ty = y - y.floor();
        let at = |xx: i32, yy: i32, c: usize| {
            lut[(yy.clamp(0, 511) as usize * 512 + xx.clamp(0, 511) as usize) * 3 + c] as f32
                / 255.0
        };
        std::array::from_fn::<_, 3, _>(|c| {
            let top = at(ix, iy, c) * (1.0 - tx) + at(ix + 1, iy, c) * tx;
            let bottom = at(ix, iy + 1, c) * (1.0 - tx) + at(ix + 1, iy + 1, c) * tx;
            top * (1.0 - ty) + bottom * ty
        })
    };
    let a = plane(blue.floor());
    let b = plane(blue.ceil());
    let f = blue - blue.floor();
    std::array::from_fn(|c| a[c] * (1.0 - f) + b[c] * f)
}
fn shader(mut rgb: [f32; 3], mask: f32, master: f32, whiten: f32, bright: f32) -> [f32; 3] {
    for (lut, weight) in [(WHITEN, whiten), (BRIGHT, bright)] {
        let alpha = mask * weight / 100.0 * master / 100.0;
        if alpha > 0.001 {
            let mapped = lookup(lut, rgb);
            rgb = std::array::from_fn(|c| rgb[c] * (1.0 - alpha) + mapped[c] * alpha);
        }
    }
    rgb
}
fn chart() -> DecodedImage {
    let colors = [
        [0.0, 0.0, 0.0],
        [0.9, 0.82, 0.53],
        [0.8, 0.61, 0.35],
        [0.6, 0.55, 0.4],
        [1.0, 1.0, 1.0],
        [0.25, 0.16, 0.07],
        [0.4, 0.7, 0.8],
        [0.8, 0.2, 0.1],
        [0.52, 0.34, 0.27],
        [0.31, 0.63, 7.99 / 63.0],
        [0.61, 0.27, 8.01 / 63.0],
        [0.2, 0.1, 0.3],
    ];
    let mut bytes = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let p = colors[((y / 32) * 6 + x / 16) as usize];
            for value in [p[0], p[1], p[2], 1.0] {
                bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
        }
    }
    DecodedImage {
        width: W,
        height: H,
        pixels_f16: bytes,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "teeth-lut-contract".into(),
        exif: ExifInfo::default(),
    }
}
fn mask(engine: &ProductHalideEngine, coverage: u8) {
    engine
        .set_face_mask_rgba(W, H, &[0, 255, 0, 255].repeat((W * H) as usize))
        .unwrap();
    let mut bank = vec![0u8; (W * H * 68) as usize];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[9] = coverage;
    }
    engine.set_local_mask_bank(W, H, 68, &bank).unwrap();
}
#[test]
fn original_teeth_assets_and_order_are_fixed() {
    assert_eq!(
        format!("{:x}", Sha256::digest(WHITEN)),
        "1c783ab2b335b8d036c77ce99347c18b73d0fc4b92edb3a39471210c339ba2ed"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(BRIGHT)),
        "112f2d16c36cfdfda00e902d7467820b0fd175b14b10f5c80ef611b21fb8a6f7"
    );
    let rgb = [0.9, 0.82, 0.53];
    assert_eq!(shader(rgb, 1.0, 0.0, 70.0, 70.0), rgb);
    assert_eq!(shader(rgb, 1.0, 100.0, 0.0, 0.0), rgb);
    assert_ne!(
        shader(rgb, 1.0, 100.0, 100.0, 0.0),
        shader(rgb, 1.0, 100.0, 0.0, 100.0)
    );
}
#[test]
fn product_teeth_matches_original_luts_and_independent_child_weights() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("IGNORED: PM_HALIDE_WORKER absent; teeth worker pixels NOT verified");
        return;
    };
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    let source = chart();
    let neutral = AdjustParams::default();
    engine.load_source(&source).unwrap();
    let baseline = engine
        .render_region_rgba(0, 0, W, H, &neutral)
        .unwrap()
        .rgba;
    for coverage in [0u8, 128, 255] {
        for (master, bright, whiten) in [
            (0.0, 70.0, 70.0),
            (100.0, 0.0, 0.0),
            (100.0, 0.0, 100.0),
            (100.0, 100.0, 0.0),
            (50.0, 70.0, 70.0),
            (100.0, 70.0, 70.0),
        ] {
            engine.load_source(&source).unwrap();
            mask(&engine, coverage);
            let params = AdjustParams {
                teeth_white: master,
                teeth_brightness: bright,
                teeth_desaturation: whiten,
                ..Default::default()
            };
            let actual = engine.render_region_rgba(0, 0, W, H, &params).unwrap().rgba;
            if coverage == 0 || master == 0.0 || (bright == 0.0 && whiten == 0.0) {
                assert_eq!(actual, baseline, "disabled/empty mask leaves source exact");
            } else {
                assert_ne!(
                    actual, baseline,
                    "active original teeth LUT must affect pixels"
                );
            }
            if coverage == 255 && master == 100.0 && bright == 70.0 && whiten == 70.0 {
                assert_eq!(
                    actual,
                    engine.export_rgba(&params).unwrap().rgba,
                    "preview/export"
                );
                assert_eq!(
                    actual,
                    engine.export_rgba_with_tile_edge(&params, 24).unwrap().rgba,
                    "nonzero tiled origins"
                );
            }
            let mut expected = chart();
            for (input, output) in source
                .pixels_f16
                .chunks_exact(8)
                .zip(expected.pixels_f16.chunks_exact_mut(8))
            {
                let rgb = std::array::from_fn(|c| {
                    f16::from_le_bytes([input[c * 2], input[c * 2 + 1]]).to_f32()
                });
                let result = shader(rgb, coverage as f32 / 255.0, master, whiten, bright);
                for c in 0..3 {
                    output[c * 2..c * 2 + 2]
                        .copy_from_slice(&f16::from_f32(result[c]).to_le_bytes());
                }
            }
            engine.load_source(&expected).unwrap();
            let reference = engine
                .render_region_rgba(0, 0, W, H, &neutral)
                .unwrap()
                .rgba;
            let max = actual
                .iter()
                .zip(&reference)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            eprintln!("teeth original masks={coverage} master={master} brightness={bright} whitening={whiten}: max={max}");
            assert!(
                max <= 1,
                "independent original GL/f16 oracle max difference {max} exceeds 1 byte"
            );
        }
    }
}
