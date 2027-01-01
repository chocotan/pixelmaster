use pm_gpu_engine::lut_registry::*;
use pm_gpu_engine::{texture_pool, GpuContext};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::PathBuf};
mod luts {
    pub mod gpu;
}

fn project() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn migration_snapshot_and_catalog_match_public_assets() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/luts");
    // The migration inventory records historical upload sizes (including 33³).
    // Pin its source hashes and provenance independently of today's runtime edges.
    let manifest = include_str!("../assets/luts/manifest.json").replace("\r\n", "\n");
    assert_eq!(
        format!("{:x}", Sha256::digest(manifest.as_bytes())),
        "df90993b933352fb866026676a0bca2617ca156e6d620da12fb0d8c112f825ac",
        "audit the public LUT inventory and provenance if the snapshot changes"
    );
    assert_eq!(ALL_LUTS.len(), 32);
    assert_eq!(ALL_CURVES.len(), 3);
    let mut names = BTreeSet::new();
    let mut total = 0;
    let mut check = |id: &str, name: &str, bytes: &[u8], kind: &str, digest: &str| {
        let stem = name.split_once('.').unwrap().0.replace('-', "");
        assert!(
            stem.eq_ignore_ascii_case(id),
            "{id}: unexpected asset {name}"
        );
        assert!(names.insert(name.to_owned()), "duplicate LUT asset {name}");
        let file = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(file == bytes, "{name}: embedded payload differs from file");
        let hash = format!("{:x}", Sha256::digest(&file));
        assert_eq!(hash, digest, "{name}: catalog SHA-256");
        // The snapshot is one record per line. All fields must belong to this asset.
        let fields = [
            format!(r#""name": "{name}""#),
            format!(r#""sha256": "{hash}""#),
            format!(r#""bytes": {},"#, bytes.len()),
            format!(r#""kind": "{kind}""#),
        ];
        assert!(
            manifest
                .lines()
                .any(|line| fields.iter().all(|field| line.contains(field))),
            "{name}: inconsistent snapshot record"
        );
        total += bytes.len();
    };
    for id in ALL_LUTS {
        let meta = id.metadata();
        assert_eq!(meta.edge, 64, "{id:?}");
        assert_eq!(meta.source_bytes, 512 * 512 * 3);
        assert_eq!(id.source().len(), meta.source_bytes);
        check(
            &format!("{id:?}"),
            meta.name,
            id.source(),
            "cube",
            meta.sha256,
        );
    }
    for id in ALL_CURVES {
        let meta = id.metadata();
        assert_eq!(meta.edge, 0, "{id:?}");
        assert_eq!(meta.source_bytes, 256);
        assert_eq!(id.source().len(), meta.source_bytes);
        check(
            &format!("{id:?}"),
            meta.name,
            id.source(),
            "curve",
            meta.sha256,
        );
    }
    check(
        "PortraitContourMaps",
        "portrait-contour-maps.bin",
        CONTOUR_SOURCE,
        "contour",
        "5304ebaf3b724b16053e9c9d297e07dd1951ff3a1cdc0843c177454664e52ad1",
    );
    assert_eq!(total, 25_297_664);
    let shipped: BTreeSet<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".rgb") || name.ends_with(".lut") || name.ends_with(".bin"))
        .collect();
    assert_eq!(names, shipped);
}

#[test]
fn all_cube_bytes_match_independent_atlas_traversal() {
    for id in ALL_LUTS {
        let source = id.source();
        let rgba = decode_lut(id, source).unwrap();
        assert_eq!(source.len(), 512 * 512 * 3);
        assert_eq!(rgba.len(), 64 * 64 * 64 * 4);
        // Walk the original 2D image and invert its tile layout. Production
        // instead visits XYZ cube coordinates and gathers from the atlas.
        for (pixel, expected) in source.chunks_exact(3).enumerate() {
            let (x, y) = (pixel % 512, pixel / 512);
            let blue = (y / 64) * 8 + (x / 64);
            let offset = 4 * (blue * 4096 + (y % 64) * 64 + (x % 64));
            assert_eq!(
                &rgba[offset..offset + 3],
                expected,
                "{id:?} atlas ({x}, {y})"
            );
            assert_eq!(rgba[offset + 3], 255, "{id:?} alpha ({x}, {y})");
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
