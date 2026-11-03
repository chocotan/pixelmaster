//! CUDA native-loading before/after qualification; no alternate pixel implementation.
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use std::path::{Path, PathBuf};

const W: u32 = 127;
const H: u32 = 193;

fn fixture(encoding: SourceEncoding) -> DecodedImage {
    let mut pixels_f16 = Vec::with_capacity((W * H * 8) as usize);
    for y in 0..H {
        for x in 0..W {
            let t = ((x * 37 + y * 19) % 101) as f32 / 100.0;
            let high = if (x + y) % 13 == 0 { 3.25 } else { 0.0 };
            for value in [0.08 + t * 0.65 + high, 0.12 + t * 0.38, 0.04 + t * 0.24, t] {
                pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
    }
    DecodedImage {
        width: W,
        height: H,
        pixels_f16,
        encoding,
        as_shot_wb: None,
        format: "backend-upgrade-artificial-alpha-hdr".into(),
        exif: ExifInfo::default(),
    }
}

fn install(e: &ProductHalideEngine, source: &DecodedImage) {
    e.load_source(source).unwrap();
    let mut face = vec![0; (W * H * 4) as usize];
    let mut local = vec![0; (W * H * 68) as usize];
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if (12..111).contains(&x) && (15..173).contains(&y) {
                face[i * 4] = 255;
                local[i * 68] = ((x * 255) / W) as u8;
            }
        }
    }
    e.set_face_mask_rgba(W, H, &face).unwrap();
    e.set_local_mask_bank(W, H, 68, &local).unwrap();
}

fn compare(
    old: &ProductHalideEngine,
    new: &ProductHalideEngine,
    p: &AdjustParams,
    label: &str,
) -> Vec<u8> {
    let a = old.render_rgba(93, 141, p).unwrap();
    let b = new.render_rgba(93, 141, p).unwrap();
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "{label}: preview extent"
    );
    assert_eq!(a.rgba, b.rgba, "{label}: complete preview RGBA");
    let whole = old.export_rgba(p).unwrap();
    for edge in [31, 47] {
        let actual = new.export_rgba_with_tile_edge(p, edge).unwrap();
        assert_eq!(
            (actual.width, actual.height),
            (whole.width, whole.height),
            "{label}: tile extent"
        );
        assert_eq!(
            actual.rgba, whole.rgba,
            "{label}: complete RGBA edge={edge}"
        );
    }
    if p.hdr_enabled {
        let a = old.export_hdr_rgba(p).unwrap();
        let b = new.export_hdr_rgba(p).unwrap();
        assert_eq!(
            (a.width, a.height),
            (b.width, b.height),
            "{label}: HDR extent"
        );
        assert!(a.rgba.iter().all(|v| v.is_finite()), "{label}: finite HDR");
        let a: Vec<_> = a.rgba.iter().map(|v| v.to_bits()).collect();
        let b: Vec<_> = b.rgba.iter().map(|v| v.to_bits()).collect();
        assert_eq!(a, b, "{label}: complete HDR float bits");
    }
    whole.rgba
}

fn workers() -> Option<(PathBuf, PathBuf)> {
    let Some(candidate) = std::env::var_os("PM_HALIDE_WORKER") else {
        eprintln!("SKIPPED actual backend-upgrade pixels: set PM_HALIDE_WORKER and PM_HALIDE_REFERENCE_WORKER");
        return None;
    };
    let Some(reference) = std::env::var_os("PM_HALIDE_REFERENCE_WORKER") else {
        eprintln!("SKIPPED actual backend-upgrade pixels: set PM_HALIDE_REFERENCE_WORKER");
        return None;
    };
    let pair = (PathBuf::from(reference), PathBuf::from(candidate));
    assert!(
        pair.0.is_file() && pair.1.is_file(),
        "before/after workers must exist"
    );
    assert_ne!(
        std::fs::read(&pair.0).unwrap(),
        std::fs::read(&pair.1).unwrap(),
        "qualification must compare different worker binaries"
    );
    Some(pair)
}

fn run(reference: &Path, candidate: &Path, encoding: SourceEncoding) {
    let old = ProductHalideEngine::spawn(reference).unwrap();
    let new = ProductHalideEngine::spawn(candidate).unwrap();
    assert_eq!(old.backend_identity().backend, "cuda", "original CUDA worker");
    assert_eq!(new.backend_identity().backend, "cuda", "candidate CUDA worker");
    let source = fixture(encoding);
    install(&old, &source);
    install(&new, &source);
    let zero = compare(
        &old,
        &new,
        &AdjustParams::default(),
        "neutral varying alpha",
    );
    let alpha: std::collections::BTreeSet<_> = zero.chunks_exact(4).map(|p| p[3]).collect();
    assert!(alpha.len() > 20, "fixture must exercise nonconstant alpha");
    let mut p = AdjustParams {
        skin_smooth: 85.0,
        keep_texture: 35.0,
        lt_mask: 1.0,
        lt_semantic: 0.0,
        lt_exposure: 0.3,
        lt_dehaze: 25.0,
        ..AdjustParams::default()
    };
    let portrait = compare(&old, &new, &p, "nonzero Portraiture");
    assert_ne!(portrait, zero, "Portraiture fixture must change pixels");
    let mut anchors = [[0.0; 4]; 64];
    let mut i = 0;
    for x in [0.35, 0.45] {
        for y in [0.4, 0.5, 0.6] {
            anchors[i] = [x, y, x + if x < 0.4 { -0.012 } else { 0.012 }, y];
            i += 1;
        }
    }
    for e in [&old, &new] {
        e.set_geometry_anchors(&[anchors]).unwrap();
    }
    let warp = compare(&old, &new, &p, "active warp and prepared export");
    assert_ne!(warp, portrait, "warp fixture must move pixels");
    let patch = [95, 25, 120, 170].repeat(8 * 8);
    for e in [&old, &new] {
        e.set_inpaint_patches(&[([22, 26, 8, 8], &patch)]).unwrap();
    }
    p.blemish = 90.0;
    let repaired = compare(&old, &new, &p, "repair invalidates prepared input");
    assert_ne!(repaired, warp, "repair fixture must change pixels");
    p.crop.quarter_turns = 1;
    p.crop.flip_h = true;
    compare(&old, &new, &p, "rotated flipped non-square canvas");
    p.hdr_enabled = true;
    compare(&old, &new, &p, "HDR with source highlights above one");
    p.hdr_enabled = false;
    compare(&old, &new, &p, "HDR to SDR cache transition");
    for e in [&old, &new] {
        install(e, &source);
        e.set_geometry_anchors(&[]).unwrap();
        e.set_inpaint_patches(&[]).unwrap();
    }
    assert_eq!(
        compare(
            &old,
            &new,
            &AdjustParams::default(),
            "exact reset and source replay"
        ),
        zero
    );
}

#[test]
fn cuda_native_loading_preserves_complete_rgba_and_hdr_across_real_product_paths() {
    let Some((reference, candidate)) = workers() else {
        return;
    };
    for encoding in [SourceEncoding::GammaSrgb, SourceEncoding::LinearSrgb] {
        run(&reference, &candidate, encoding);
    }
}
