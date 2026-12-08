use pm_gpu_engine::lut_registry::*;
use pm_gpu_engine::{texture_pool, GpuContext};
use std::{path::PathBuf, process::Command, sync::OnceLock};
mod luts {
    pub mod gpu;
}

fn project() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn reference() -> &'static PathBuf {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let out = project().join("ml/qa/wgpu-luts");
        std::fs::create_dir_all(&out).unwrap();
        let exe = out.join("lut-reference");
        let status = Command::new("c++")
            .args(["-std=c++17", "-O2", "-ffp-contract=off"])
            .arg(project().join("ml/tools/verify_wgpu_lut_reference.cpp"))
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap();
        assert!(status.success());
        exe
    })
}

fn old_path(id: LutId) -> PathBuf {
    let folder = if id.metadata().edge == 33 {
        "portrait"
    } else {
        "reference"
    };
    project()
        .join("rust/pm-halide-worker/halide/assets")
        .join(folder)
        .join(id.metadata().name)
}

#[test]
fn migration_hashes_metadata_and_originals_match() {
    let output = Command::new("python3")
        .arg(project().join("ml/tools/migrate_wgpu_portrait_luts.py"))
        .arg("--check")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(ALL_LUTS.len(), 28);
    assert_eq!(ALL_CURVES.len(), 3);
    assert_eq!(
        ALL_LUTS.iter().map(|id| id.source().len()).sum::<usize>() + 3 * 256 + CONTOUR_SOURCE.len(),
        22_151_936
    );
    for id in ALL_LUTS {
        let meta = id.metadata();
        assert_eq!(meta.source_bytes, 512 * 512 * 3);
        assert_eq!(meta.sha256.len(), 64);
        assert_eq!(id.source().len(), meta.source_bytes);
    }
    for id in ALL_CURVES {
        assert_eq!(id.metadata().source_bytes, 256);
        assert_eq!(id.metadata().edge, 0);
        assert_eq!(id.metadata().sha256.len(), 64);
    }
}

#[test]
fn all_cube_bytes_and_preset_quantization_match_independent_cpp() {
    for id in ALL_LUTS {
        let rgba = decode_lut(id, id.source()).unwrap();
        let expected = Command::new(reference())
            .arg(old_path(id))
            .arg(id.metadata().edge.to_string())
            .env("PM_LUT_DUMP_PACKED", "1")
            .output()
            .unwrap();
        assert!(expected.status.success());
        assert_eq!(expected.stdout.len() / 3, rgba.len() / 4);
        for (index, (actual, expected)) in rgba
            .chunks_exact(4)
            .zip(expected.stdout.chunks_exact(3))
            .enumerate()
        {
            assert_eq!(&actual[..3], expected, "{id:?} cube vertex {index}");
            assert_eq!(actual[3], 255);
        }
    }
}

#[test]
fn atlas_axis_order_is_rgb_x_fastest_not_file_row_order() {
    let id = LutId::SkinWhiten;
    let source = id.source();
    let rgba = decode_lut(id, source).unwrap();
    for (r, g, b) in [
        (0, 0, 0),
        (63, 0, 0),
        (0, 63, 0),
        (0, 0, 63),
        (17, 35, 49),
        (63, 63, 63),
    ] {
        let atlas_index = (((b / 8) * 64 + g) * 512 + (b % 8) * 64 + r) * 3;
        let cube_index = ((b * 64 + g) * 64 + r) * 4;
        assert_eq!(
            &rgba[cube_index..cube_index + 3],
            &source[atlas_index..atlas_index + 3]
        );
    }
    let wrong = ((49 * 64 + 35) * 64 + 17) * 3;
    let correct = (((49 / 8) * 64 + 35) * 512 + (49 % 8) * 64 + 17) * 3;
    assert_ne!(&source[wrong..wrong + 3], &source[correct..correct + 3]);
}

#[test]
fn invalid_assets_are_rejected_before_upload() {
    let id = LutId::SkinWhiten;
    assert!(decode_lut(id, &id.source()[..100]).is_err());
    let mut corrupt = id.source().to_vec();
    corrupt[654] ^= 1;
    assert!(decode_lut(id, &corrupt).is_err());
    assert!(Curve256::parse(&[0; 255]).is_err());
    assert!(ContourAtlas::parse(&[0; 256]).is_err());
}

#[test]
fn curves_follow_normalized_gl_centers_and_clamp() {
    for id in ALL_CURVES {
        let curve = Curve256::load(id).unwrap();
        for i in 0..256 {
            assert_eq!(
                curve.sample((i as f32 + 0.5) / 256.0).unwrap(),
                id.source()[i] as f32 / 255.0
            );
        }
        assert_eq!(curve.samples(), id.source());
        assert_eq!(curve.sample(-1.0).unwrap(), id.source()[0] as f32 / 255.0);
        assert_eq!(curve.sample(2.0).unwrap(), id.source()[255] as f32 / 255.0);
        let mid = (id.source()[0] as f32 + id.source()[1] as f32) / 510.0;
        assert!((curve.sample(1.0 / 256.0).unwrap() - mid).abs() < 1e-7);
        assert!(curve.sample(f32::NAN).is_err());
    }
}

#[test]
fn contour_channels_uv_exterior_and_bilinear_are_separate_data() {
    let channels = [
        ContourChannel::FaceHighlight,
        ContourChannel::FaceShadow,
        ContourChannel::LeftEyeMakeup,
        ContourChannel::RightEyeMakeup,
        ContourChannel::LeftEyeStereoLuma,
        ContourChannel::LeftEyeStereoAlpha,
        ContourChannel::RightEyeStereoLuma,
        ContourChannel::RightEyeStereoAlpha,
    ];
    let contour = ContourAtlas::load().unwrap();
    assert_eq!(contour.bytes(), CONTOUR_SOURCE);
    for channel in channels {
        for (x, y) in [(0, 0), (127, 127), (37, 62)] {
            let expected = CONTOUR_SOURCE[(y * 128 + x) * 8 + channel as usize] as f32 / 255.0;
            assert!(
                (contour
                    .sample([x as f32 / 127.0, y as f32 / 127.0], channel, 0.0)
                    .unwrap()
                    - expected)
                    .abs()
                    < 1e-6
            );
        }
        assert_eq!(contour.sample([-0.01, 0.5], channel, 0.5).unwrap(), 0.5);
        let x = 37;
        let y = 62;
        let expected = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            .iter()
            .map(|(x, y)| CONTOUR_SOURCE[(y * 128 + x) * 8 + channel as usize] as f32 / 255.0)
            .sum::<f32>()
            / 4.0;
        assert!(
            (contour
                .sample(
                    [(x as f32 + 0.5) / 127.0, (y as f32 + 0.5) / 127.0],
                    channel,
                    0.0
                )
                .unwrap()
                - expected)
                .abs()
                < 1e-6
        );
    }
    assert!(contour
        .sample([f32::INFINITY, 0.0], ContourChannel::FaceHighlight, 0.0)
        .is_err());
}

#[test]
fn half_texel_coordinates_preserve_edges_and_every_center() {
    for edge in [33, 64] {
        for i in 0..edge {
            let rgb = [i as f32 / (edge - 1) as f32; 3];
            let uvw = lut_coordinates(rgb, edge).unwrap();
            assert!((uvw[0] * edge as f32 - 0.5 - i as f32).abs() < 1e-5);
        }
    }
    assert!(lut_coordinates([f32::NAN, 0.0, 0.0], 64).is_err());
    assert!(lut_coordinates([-0.1, 0.0, 0.0], 64).is_err());
    assert!(lut_coordinates([0.0; 3], 1).is_err());
}

#[test]
fn empty_registry_does_not_allocate_or_charge_unloaded_assets() {
    let registry = LutRegistry::default();
    assert_eq!(registry.resident_count(), 0);
    assert_eq!(registry.resident_bytes(), 0);
    assert!(registry.sampler().is_none());
    assert!(LutRegistry::new(0).is_err());
    assert!(LutRegistry::new(DEFAULT_LUT_BUDGET + 1).is_err());
}
