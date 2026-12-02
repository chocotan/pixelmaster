//! Run against an actual worker with PM_HALIDE_WORKER; no worker is an explicit skip.
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use std::path::Path;

const W: u32 = 64;
const H: u32 = 64;

struct Inputs {
    source: DecodedImage,
    face: Vec<u8>,
    local: Vec<u8>,
    anchors: Vec<[[f32; 4]; 64]>,
    patch: Option<Vec<u8>>,
}

impl Inputs {
    fn new() -> Self {
        let mut pixels = Vec::with_capacity((W * H * 8) as usize);
        let mut face = vec![0; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let texture = if (x + y) % 2 == 0 { -0.035 } else { 0.035 };
                let spot = if (18..29).contains(&x) && (19..32).contains(&y) {
                    -0.13
                } else {
                    0.0
                };
                for value in [
                    0.52 + texture + spot,
                    0.34 + texture + spot,
                    0.27 + texture + spot,
                    1.0,
                ] {
                    pixels.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
                if (8..56).contains(&x) && (8..52).contains(&y) {
                    face[((y * W + x) * 4) as usize] = 255;
                }
            }
        }
        let mut local = vec![0; (W * H * 68) as usize];
        for pixel in local.chunks_exact_mut(68) {
            pixel[0] = 255;
        }
        Self {
            source: DecodedImage {
                width: W,
                height: H,
                pixels_f16: pixels,
                encoding: SourceEncoding::GammaSrgb,
                as_shot_wb: None,
                format: "portraiture-export-cache-contract".into(),
                exif: ExifInfo::default(),
            },
            face,
            local,
            anchors: Vec::new(),
            patch: None,
        }
    }

    fn install(&self, engine: &ProductHalideEngine) {
        engine.load_source(&self.source).unwrap();
        engine.set_face_mask_rgba(W, H, &self.face).unwrap();
        engine.set_local_mask_bank(W, H, 68, &self.local).unwrap();
        engine.set_geometry_anchors(&self.anchors).unwrap();
        if let Some(patch) = &self.patch {
            engine
                .set_inpaint_patches(&[([12, 14, 8, 8], patch)])
                .unwrap();
        }
    }

    fn check(
        &self,
        worker: &Path,
        engine: &ProductHalideEngine,
        params: &AdjustParams,
        label: &str,
    ) -> Vec<u8> {
        let fresh = ProductHalideEngine::spawn(worker).unwrap();
        self.install(&fresh);
        let reference = fresh.export_rgba(params).unwrap();
        for edge in [17, 23] {
            let actual = engine.export_rgba_with_tile_edge(params, edge).unwrap();
            assert_eq!(
                (actual.width, actual.height),
                (reference.width, reference.height),
                "{label}"
            );
            assert_eq!(
                actual.rgba, reference.rgba,
                "{label}, asymmetric tile edge {edge}"
            );
        }
        reference.rgba
    }
}

#[test]
fn portraiture_tiled_export_invalidates_changed_inputs_and_preserves_repeated_frames() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("SKIPPED actual portraiture export-cache pixels: set PM_HALIDE_WORKER");
        return;
    };
    let worker = Path::new(&worker);
    assert!(
        worker.is_file(),
        "PM_HALIDE_WORKER must select an actual worker"
    );
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    let mut inputs = Inputs::new();
    inputs.install(&engine);
    let mut params = AdjustParams {
        skin_smooth: 85.0,
        neutral_gray_stereoscopic: 70.0,
        lt_mask: 1.0,
        lt_semantic: 0.0,
        lt_dehaze: 45.0,
        ..AdjustParams::default()
    };
    let initial = inputs.check(worker, &engine, &params, "initial/repeated generation");

    params.skin_smooth = 35.0;
    params.keep_texture = 75.0;
    params.dehaze = 15.0;
    let changed_params = inputs.check(worker, &engine, &params, "parameter content");
    assert_ne!(
        changed_params, initial,
        "parameter fixture must change actual pixels"
    );

    inputs.local.fill(0);
    engine.set_local_mask_bank(W, H, 68, &inputs.local).unwrap();
    let changed_local = inputs.check(worker, &engine, &params, "local controls/coverage revision");
    assert_ne!(
        changed_local, changed_params,
        "local-mask fixture must change actual pixels"
    );

    for y in 0..H {
        for x in 32..W {
            inputs.face[((y * W + x) * 4) as usize] = 0;
        }
    }
    engine.set_face_mask_rgba(W, H, &inputs.face).unwrap();
    let changed_face = inputs.check(worker, &engine, &params, "face coverage revision");
    assert_ne!(
        changed_face, changed_local,
        "face-mask fixture must change actual pixels"
    );

    let mut face = [[0.0; 4]; 64];
    face[0] = [0.35, 0.42, 0.40, 0.42];
    inputs.anchors.push(face);
    engine.set_geometry_anchors(&inputs.anchors).unwrap();
    inputs.check(worker, &engine, &params, "warp revision");

    inputs.patch = Some([95, 25, 120, 255].repeat(8 * 8));
    engine
        .set_inpaint_patches(&[([12, 14, 8, 8], inputs.patch.as_ref().unwrap())])
        .unwrap();
    params.blemish = 90.0;
    inputs.check(worker, &engine, &params, "repair atlas and lookup revision");

    params.crop.quarter_turns = 1;
    params.crop.flip_h = true;
    inputs.check(worker, &engine, &params, "canvas geometry and crop affine");

    params.hdr_enabled = true;
    let fresh = ProductHalideEngine::spawn(worker).unwrap();
    inputs.install(&fresh);
    let reference_hdr = fresh.export_hdr_rgba(&params).unwrap();
    let actual_hdr = engine.export_hdr_rgba(&params).unwrap();
    assert_eq!(actual_hdr.width, reference_hdr.width);
    assert_eq!(actual_hdr.height, reference_hdr.height);
    assert_eq!(
        actual_hdr
            .rgba
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        reference_hdr
            .rgba
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "HDR float bytes"
    );
    params.hdr_enabled = false;
    inputs.check(worker, &engine, &params, "HDR-to-byte export");

    params.skin_smooth = 0.0;
    params.neutral_gray_stereoscopic = 0.0;
    inputs.check(worker, &engine, &params, "zero strength bypass");
    params.skin_smooth = 85.0;
    inputs.check(worker, &engine, &params, "restore nonzero strength");

    inputs.source.pixels_f16[..2].copy_from_slice(&half::f16::from_f32(0.9).to_le_bytes());
    inputs.install(&engine);
    inputs.check(
        worker,
        &engine,
        &params,
        "source replacement and sidecar replay",
    );
}

#[test]
fn legacy_local_tone_coverage_matches_the_modern_bank_instead_of_being_ignored() {
    let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("SKIPPED actual local-tone compatibility pixels: set PM_HALIDE_WORKER");
        return;
    };
    let worker = Path::new(&worker);
    let inputs = Inputs::new();
    let reference = ProductHalideEngine::spawn(worker).unwrap();
    inputs.install(&reference);
    let params = AdjustParams {
        lt_mask: 1.0,
        lt_semantic: 0.0,
        lt_exposure: 0.75,
        lt_dehaze: 35.0,
        skin_smooth: 70.0,
        ..AdjustParams::default()
    };
    let expected = reference.export_rgba(&params).unwrap();
    let mut disabled = params;
    disabled.lt_exposure = 0.0;
    disabled.lt_dehaze = 0.0;
    assert_ne!(
        expected.rgba,
        reference.export_rgba(&disabled).unwrap().rgba,
        "fixture must expose a missing local control"
    );
    for channels in [1u16, 20, 48] {
        let legacy = ProductHalideEngine::spawn(worker).unwrap();
        legacy.load_source(&inputs.source).unwrap();
        legacy.set_face_mask_rgba(W, H, &inputs.face).unwrap();
        let mut bank = vec![0; (W * H * u32::from(channels)) as usize];
        for pixel in bank.chunks_exact_mut(usize::from(channels)) {
            pixel[0] = 255;
        }
        legacy.set_local_mask_bank(W, H, channels, &bank).unwrap();
        let actual = legacy.export_rgba_with_tile_edge(&params, 17).unwrap();
        assert_eq!(
            actual.rgba, expected.rgba,
            "legacy LocalTone {channels} channels"
        );
    }
}
