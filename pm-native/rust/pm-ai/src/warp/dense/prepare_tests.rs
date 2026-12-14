//! Saved-analysis CPU preparation replay; never creates a model or device.
use super::filters::box_blur_f32;
use super::jacobian::enforce_jacobian_safety;
use super::prepare_reference as reference;
use super::{build_dense_warp_with_report, LiquifyParams};
use sha2::{Digest, Sha256};

fn assert_bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "f32 mismatch at {index}");
    }
}

#[test]
fn semantic_blur_row_traversal_preserves_scalar_f32_recurrence() {
    for (w, h) in [(1, 8), (2, 2), (3, 17), (31, 19), (129, 97)] {
        for radius in [0, 1, 3, 7, 14, 33] {
            let mut seed = 0x42u32;
            let values: Vec<_> = (0..w * h).map(|index| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if index % 17 == 0 { -0.0 } else { (seed as f32 / u32::MAX as f32 - 0.5) * 255.0 }
            }).collect();
            let mut expected = values.clone();
            let mut actual = values;
            reference::box_blur_f32(&mut expected, w, h, radius);
            box_blur_f32(&mut actual, w, h, radius);
            assert_bits_equal(&actual, &expected);
        }
    }
}

#[test]
fn jacobian_dirty_dependency_matches_full_scan_all_signed_strengths() {
    for raw in -100..=100 {
        let (w, h) = (31, 37);
        let gain = raw as f32 * 0.15;
        let values: Vec<_> = (0..w * h).flat_map(|index| {
            let (x, y) = (index % w, index / w);
            // Two separated folds, edge folds, and initially clean neighbours that become dirty.
            if (x < 10 && y < 12) || (x > 20 && y > 24) || x == 1 || y == h - 2 {
                [((x * 17 + y * 13) % 11) as f32 * gain,
                    ((x * 7 + y * 19) % 13) as f32 * -gain]
            } else { [0.0, -0.0] }
        }).collect();
        let mut expected = values.clone();
        let mut actual = values;
        reference::enforce_jacobian_safety(&mut expected, w, h, 1.25, 2.0);
        enforce_jacobian_safety(&mut actual, w, h, 1.25, 2.0);
        assert_bits_equal(&actual, &expected);
    }
    for (w, h) in [(2, 7), (5, 5), (7, 9), (65, 71), (129, 97)] {
        let values: Vec<_> = (0..w * h).flat_map(|i| [((i * 13) % 37) as f32, -(((i * 17) % 41) as f32)]).collect();
        let mut expected = values.clone();
        let mut actual = values;
        reference::enforce_jacobian_safety(&mut expected, w, h, 0.5, 0.75);
        enforce_jacobian_safety(&mut actual, w, h, 0.5, 0.75);
        assert_bits_equal(&actual, &expected);
    }
}


#[test]
#[ignore = "requires PM_GEOMETRY_QA_CACHE; saved analysis CPU replay only"]
fn cached_prepare_profile_and_float_digest() {
    use std::io::Read;
    let cache = std::path::PathBuf::from(std::env::var_os("PM_GEOMETRY_QA_CACHE").unwrap());
    let mut file = std::fs::File::open(&cache).unwrap();
    let read = |file: &mut std::fs::File, n: usize| {
        let mut bytes = vec![0; n];
        file.read_exact(&mut bytes).unwrap();
        bytes
    };
    assert_eq!(read(&mut file, 8), b"PMAIC11\0");
    let n = u32::from_le_bytes(read(&mut file, 4).try_into().unwrap()) as usize;
    read(&mut file, n);
    let n = u64::from_le_bytes(read(&mut file, 8).try_into().unwrap()) as usize;
    let photo = String::from_utf8(read(&mut file, n)).unwrap();
    read(&mut file, 16);
    let photo_digest = read(&mut file, 32).try_into().unwrap();
    let models_digest = read(&mut file, 32).try_into().unwrap();
    let key = crate::analysis_cache::AnalysisCacheKey::from_digests(
        std::path::Path::new(&photo), photo_digest, models_digest,
    ).unwrap();
    let a = crate::analysis_cache::read_in(&key, cache.parent().unwrap()).unwrap();
    eprintln!("warp_prepare_source photo={photo} source={}x{} proxy={}x{} faces={} poses={} materials={}",
        a.source_width, a.source_height, a.proxy_width, a.proxy_height,
        a.context.faces.len(), a.context.poses.len(), a.body_shaping_materials.len());
    let strengths: Vec<_> = if std::env::var_os("PM_WARP_QA_SWEEP").is_some() {
        (-100..=100).map(|v| v as f32).collect()
    } else { vec![-50.0, -100.0, 50.0, 100.0, 0.0, -50.0] };
    for feature in ["faceSmall", "eyeSize", "bodySlim", "thigh", "slimArm"] {
        for &strength in &strengths {
            let mut p = LiquifyParams::default();
            match feature {
                "faceSmall" => p.face_small = strength,
                "eyeSize" => p.eye_size = strength,
                "bodySlim" => p.body_slim = strength,
                "thigh" => p.thigh = strength,
                "slimArm" => p.slim_arm = strength,
                _ => unreachable!(),
            }
            let start = std::time::Instant::now();
            let build = build_dense_warp_with_report(&a, &p, None, 768).unwrap();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let mut hash = Sha256::new();
            hash.update(build.field.width.to_le_bytes());
            hash.update(build.field.height.to_le_bytes());
            for &value in &build.field.xy {
                assert!(value.is_finite());
                hash.update(value.to_bits().to_le_bytes());
            }
            hash.update(format!("{:?}", build.body_support));
            eprintln!("warp_prepare_result feature={feature} raw={strength} ms={elapsed_ms:.6} field={}x{} float_and_support_sha256={:x}",
                build.field.width, build.field.height, hash.finalize());
            if strength == 0.0 { assert!(build.field.is_identity()); }
        }
    }
}
