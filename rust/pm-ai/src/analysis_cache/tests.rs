use super::codec::body::{
    read_body_materials, write_body_materials, BODY_FIELD_BYTES, BODY_FLOW_VALUES, MAX_BODY_SECTION_BYTES,
};
use super::codec::read_bytes;
use super::identity::ANALYSIS_MODEL_FILES;
use super::*;
use crate::body_parser::{LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS};
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::body_shaping_materials::{validate_materials, BodyShapingPersonMaterial, ScopedBodyFeedback};
use crate::body_shaping_v1::BodyShapingFlowField;
use crate::pose::PoseInstance;
use crate::retouch::RetouchPatch;
use crate::{AIContext, Face};
use std::path::PathBuf;

/// Every test gets its own photo path, so entries never collide inside the
/// shared cache directory and can be removed through the key afterwards.
fn test_directory(name: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "pm-ai-cache-{name}-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(directory.join("models")).unwrap();
    directory
}

fn photo_key(photo: &Path) -> AnalysisCacheKey {
    AnalysisCacheKey::for_photo(photo, &photo.parent().unwrap().join("models")).unwrap()
}

fn sample_analysis(previews: bool) -> PhotoAnalysis {
    let pixels = 2 * 2;
    let mut bank = vec![0u8; pixels * LOCAL_TONE_CHANNELS];
    bank[LOCAL_TONE_PERSON_SLOTS * 0 + 0] = 200;
    bank[LOCAL_TONE_PERSON_SLOTS * 1 + 3] = 150;
    PhotoAnalysis {
        context: AIContext {
            faces: vec![Face {
                bbox: [10.0, 20.0, 110.0, 160.0],
                score: 0.98,
                kps: [
                    [40.0, 60.0],
                    [90.0, 60.0],
                    [65.0, 90.0],
                    [45.0, 120.0],
                    [85.0, 120.0],
                ],
                landmarks: vec![[1.5, 2.5], [3.5, 4.5]],
                landmarks_194: None,
                visibility_142: None,
                pose_euler: None,
                skin_tone: [0.8, 0.6, 0.5],
                regions: Some(crate::FaceRegions {
                    eye_l: [40.0, 60.0, 8.0],
                    eye_r: [90.0, 60.0, 8.0],
                    mouth: [65.0, 120.0, 20.0, 10.0],
                }),
                person_id: None,
                instance_id: None,
            }],
            poses: Vec::<PoseInstance>::new(),
            model: MODEL_REVISION.into(),
            source_key: None,
            identity_ledger: Vec::new(),
        },
        source_width: 4000,
        source_height: 3000,
        proxy_width: 2,
        proxy_height: 2,
        person_count: 1,
        face_mask_rgba: Some(vec![42; pixels * 4]),
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: vec![RetouchPatch {
            source_rect: [1, 2, 3, 4],
            rgba: vec![7; 3 * 4 * 4],
        }],
        slot_faces: [0, -1, -1, -1],
        person_previews: if previews {
            [
                Some(vec![0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3]),
                None,
                None,
                None,
            ]
        } else {
            [None, None, None, None]
        },
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    }
}

fn sample_body_analysis() -> PhotoAnalysis {
    let mut analysis = sample_analysis(false);
    analysis.proxy_width = 2048;
    analysis.proxy_height = 1536;
    analysis.face_mask_rgba = None;
    analysis.local_tone_bank = None;
    let sx = (analysis.source_width - 1) as f32 / (analysis.proxy_width - 1) as f32;
    let sy = (analysis.source_height - 1) as f32 / (analysis.proxy_height - 1) as f32;
    for pose_index in 0..2 {
        let proxy_bbox = [10.0 + pose_index as f32, 20.0, 13.0 + pose_index as f32, 22.0];
        let bbox = [proxy_bbox[0] * sx, proxy_bbox[1] * sy, proxy_bbox[2] * sx, proxy_bbox[3] * sy];
        let (x, y, side) = crate::body_shaping_v1_inputs::crop_for_bbox(2048, 1536, proxy_bbox).unwrap();
        let scale = (256.0 / f64::from(side)) as f32;
        let inverse = (f64::from(side) / 256.0) as f32;
        analysis.context.poses.push(PoseInstance {
            person_id: pose_index as u8, instance_id: None, bbox, score: 1.0,
            keypoints: [[0.0; 3]; 17], face_index: None, reliability: 1.0,
        });
        analysis.body_shaping_materials.push(BodyShapingPersonMaterial {
            pose_index, source_bbox: bbox, proxy_bbox, normal_condition: None,
            base_fields: Some(std::array::from_fn(|condition| {
                let mut interleaved_xy: Vec<_> = (0..BODY_FLOW_VALUES)
                    .map(|index| f32::from_bits(0x3e800000 + index as u32 + condition as u32)).collect();
                interleaved_xy[..3].copy_from_slice(&[-0.0, 1e-30, -1234.5678]);
                let mut field = BodyShapingFlowField {
                    width: 256, height: 256, condition: condition as i64,
                    flow_from_source: [scale, 0.0, (-f64::from(x) * 256.0 / f64::from(side) - 0.25) as f32,
                        0.0, scale, (-f64::from(y) * 256.0 / f64::from(side) - 0.25) as f32],
                    source_from_flow: [inverse, 0.0, 0.0, inverse], interleaved_xy,
                };
                field.scale_to_source(sx, sy).unwrap();
                field
            })),
            feedback_scopes: Vec::new(),
            local_mask: Some(LocalBodyShapingMask {
                width: 3, height: 2, encoded_labels: vec![0, 10, 50, 60, 90, 100],
                roi_origin: [proxy_bbox[0] * sx, proxy_bbox[1] * sy], source_from_mask: [sx, sy],
                source_width: analysis.source_width, source_height: analysis.source_height,
            }),
        });
    }
    analysis
}

fn add_test_feedback(analysis: &mut PhotoAnalysis) {
    let keys = crate::body_shaping_scene::reachable_scene_keys(&analysis.context.poses,
        &analysis.body_shaping_materials, &"a".repeat(64)).unwrap();
    for material in &mut analysis.body_shaping_materials { material.feedback_scopes.clear(); }
    for key in keys {
        for (&index, &code) in key.pose_indices.iter().zip(&key.condition_codes) {
            let material = &mut analysis.body_shaping_materials[index];
            let mut field = material.base_fields.as_ref().unwrap()[code as usize].clone();
            // Test-only independent raw prediction values, sharing crop metadata.
            field.interleaved_xy.fill(-0.9876543 - index as f32);
            field.interleaved_xy[0] = -0.0;
            material.feedback_scopes.push(ScopedBodyFeedback {
                key: key.clone(), stage_rgb_sha256: "b".repeat(64), field,
            });
        }
    }
}

#[test]
fn body_material_cache_round_trip_preserves_float_bits_geometry_and_optional_states() {
    let dir = test_directory("body-roundtrip");
    let photo = dir.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let root = dir.join("cache");
    let mut analysis = sample_body_analysis();
    analysis.context.faces.push(analysis.context.faces[0].clone());
    for (index, pose) in analysis.context.poses.iter_mut().enumerate() { pose.face_index = Some(index); }
    for normal_condition in [None, Some(0), Some(1)] {
        for empty in [false, true] {
            let mut analysis = analysis.clone();
            analysis.body_shaping_materials[0].normal_condition = normal_condition;
            analysis.body_shaping_materials[1].normal_condition = normal_condition.map(|value| 1 - value);
            if empty {
                analysis.body_shaping_materials[0].base_fields = None;
                analysis.body_shaping_materials[1].local_mask = None;
            } else {
                add_test_feedback(&mut analysis);
                assert!(analysis.body_shaping_materials.iter().all(|material|
                    material.feedback_scopes.len() == if normal_condition.is_some() { 4 } else { 2 }));
            }
            write_in(&key, &analysis, &root);
            let actual = read_in(&key, &root).unwrap();
            assert_same_analysis(actual.clone(), &analysis);
            let mut expected_bytes = Vec::new();
            let mut actual_bytes = Vec::new();
            write_body_materials(&mut expected_bytes, &analysis.body_shaping_materials).unwrap();
            write_body_materials(&mut actual_bytes, &actual.body_shaping_materials).unwrap();
            assert!(actual_bytes == expected_bytes, "all float bits, conditions, geometry and options must round-trip");
            assert_eq!(actual.body_shaping_materials[0].normal_condition, normal_condition);
            assert_eq!(actual.body_shaping_materials[1].normal_condition, normal_condition.map(|value| 1 - value));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn body_material_cache_rejects_corruption_and_unbounded_sections() {
    let analysis = sample_body_analysis();
    let mut valid = Vec::new();
    write_body_materials(&mut valid, &analysis.body_shaping_materials).unwrap();
    let decode = |bytes: &[u8]| read_body_materials(&mut &bytes[..], &analysis.context.poses, analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height);
    assert!(decode(&valid).is_some());
    const FIELD: usize = 8 + 4 + 4 + 32 + 1 + 1;
    let scope_count = FIELD + 3 * BODY_FIELD_BYTES;
    let local = scope_count + 5;
    let second_pose = local + 40 + 6;
    let changes: Vec<(usize, Vec<u8>)> = vec![
        (0, u64::MAX.to_le_bytes().to_vec()),
        (8, 65u32.to_le_bytes().to_vec()),
        (8, 1u32.to_le_bytes().to_vec()),
        (12, 9u32.to_le_bytes().to_vec()),
        (second_pose, 0u32.to_le_bytes().to_vec()),
        (16, f32::NAN.to_le_bytes().to_vec()),
        (16, 101.0f32.to_le_bytes().to_vec()),
        (32, 11.0f32.to_le_bytes().to_vec()),
        (FIELD - 2, vec![3]),
        (FIELD - 2, vec![255]),
        (FIELD - 1, vec![2]),
        (FIELD, 255u32.to_le_bytes().to_vec()),
        (FIELD + 8, (-1i64).to_le_bytes().to_vec()),
        (FIELD + 16, f32::INFINITY.to_le_bytes().to_vec()),
        (FIELD + 40, 9.0f32.to_le_bytes().to_vec()),
        (FIELD + 56, u64::MAX.to_le_bytes().to_vec()),
        (FIELD + 64, f32::NAN.to_le_bytes().to_vec()),
        (FIELD + BODY_FIELD_BYTES + 8, 0i64.to_le_bytes().to_vec()),
        (FIELD + BODY_FIELD_BYTES + 24, (-11.0f32).to_le_bytes().to_vec()),
        (scope_count, 5u32.to_le_bytes().to_vec()),
        (local - 1, vec![2]),
        (local, 513u32.to_le_bytes().to_vec()),
        (local + 8, (analysis.source_width + 1).to_le_bytes().to_vec()),
        (local + 16, f32::NAN.to_le_bytes().to_vec()),
        (local + 24, 0.0f32.to_le_bytes().to_vec()),
        (local + 32, u64::MAX.to_le_bytes().to_vec()),
        (local + 40, vec![1]),
        (local + 40, vec![110]),
    ];
    for (offset, bytes) in changes {
        let mut corrupt = valid.clone();
        corrupt[offset..offset + bytes.len()].copy_from_slice(&bytes);
        assert!(decode(&corrupt).is_none(), "accepted corrupted offset {offset}");
    }
    let mut wrong_source = valid.clone();
    for condition in 0..3 {
        let offset = FIELD + condition * BODY_FIELD_BYTES + 24;
        wrong_source[offset..offset + 4].copy_from_slice(&(-1000.0f32).to_le_bytes());
    }
    assert!(decode(&wrong_source).is_none(), "three matching invertible matrices still require the correct source crop");
    for length in [0, 7, 8, FIELD + 64, valid.len() - 1] {
        assert!(decode(&valid[..length]).is_none());
    }
    let mut oversized = ((MAX_BODY_SECTION_BYTES as u64) + 1).to_le_bytes().to_vec();
    oversized.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode(&oversized).is_none());
}

#[test]
fn body_material_cache_write_rejects_invalid_owned_data_without_replacing_valid_entry() {
    let dir = test_directory("body-write");
    let photo = dir.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let root = dir.join("cache");
    let analysis = sample_body_analysis();
    write_in(&key, &analysis, &root);
    let file = cache_file_in(&key, &root);
    let valid = std::fs::read(&file).unwrap();
    let changes: &[fn(&mut PhotoAnalysis)] = &[
        |a| a.body_shaping_materials[0].normal_condition = Some(2),
        |a| a.body_shaping_materials[0].normal_condition = Some(255),
        |a| a.body_shaping_materials[0].pose_index = 1,
        |a| a.body_shaping_materials[1].pose_index = 0,
        |a| { a.body_shaping_materials.pop(); },
        |a| a.body_shaping_materials[0].source_bbox[0] += 1.0,
        |a| a.body_shaping_materials[0].proxy_bbox[0] += 1.0,
        |a| { for field in a.body_shaping_materials[0].base_fields.as_mut().unwrap() { field.flow_from_source[2] += 1.0; } },
        |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().roi_origin[0] += 1.0,
        |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_from_mask[0] += 1.0,
        |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[1].condition = 0,
        |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].width = 255,
        |a| { a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy.pop(); },
        |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[0] = f32::NAN,
        |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].source_from_flow[0] = 9.0,
        |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[1].flow_from_source[2] += 1.0,
        |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_height += 1,
        |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().encoded_labels[0] = 1,
        |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_from_mask[1] = 0.0,
        |a| { add_test_feedback(a); a.body_shaping_materials[1].feedback_scopes.clear(); },
        |a| { add_test_feedback(a); a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "c".repeat(64); },
        |a| { add_test_feedback(a); a.body_shaping_materials[0].feedback_scopes[0].key.condition_codes[0] = 0; },
        |a| { add_test_feedback(a); a.body_shaping_materials[0].base_fields = None; },
        |a| { a.context.poses[0].bbox[2] = a.context.poses[0].bbox[0]; a.body_shaping_materials[0].source_bbox = a.context.poses[0].bbox; },
    ];
    for change in changes {
        let mut invalid = analysis.clone();
        change(&mut invalid);
        write_in(&key, &invalid, &root);
        assert!(std::fs::read(&file).unwrap() == valid, "invalid write replaced valid entry");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn scoped_feedback_cache_rejects_missing_peers_routes_hashes_and_bad_field_metadata() {
    let mut analysis = sample_body_analysis();
    add_test_feedback(&mut analysis);
    let decode = |bytes: &[u8]| read_body_materials(&mut &bytes[..], &analysis.context.poses,
        analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height);
    let mut valid = Vec::new();
    write_body_materials(&mut valid, &analysis.body_shaping_materials).unwrap();
    assert!(decode(&valid).is_some());
    let changes: &[fn(&mut PhotoAnalysis)] = &[
        |a| a.body_shaping_materials[1].feedback_scopes.clear(),
        |a| a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "c".repeat(64),
        |a| a.body_shaping_materials[1].feedback_scopes[0].key.source_rgb_sha256 = "c".repeat(64),
        |a| { let scope = a.body_shaping_materials[0].feedback_scopes[0].clone(); a.body_shaping_materials[0].feedback_scopes.push(scope); },
        |a| a.body_shaping_materials[0].feedback_scopes[0].field.condition = 0,
        |a| a.body_shaping_materials[0].feedback_scopes[0].field.flow_from_source[2] += 1.0,
        |a| a.body_shaping_materials[0].feedback_scopes[0].field.interleaved_xy[1] = f32::NAN,
        |a| a.body_shaping_materials[0].base_fields = None,
    ];
    for change in changes {
        let mut invalid = analysis.clone();
        change(&mut invalid);
        let mut bytes = Vec::new();
        write_body_materials(&mut bytes, &invalid.body_shaping_materials).unwrap();
        assert!(decode(&bytes).is_none());
    }
    const FIELD: usize = 8 + 4 + 4 + 32 + 1 + 1;
    let count = FIELD + 3 * BODY_FIELD_BYTES;
    let scope = count + 4;
    let source_hash = scope + 4 + 2 * 5;
    let field = source_hash + 128;
    for (offset, patch) in [
        (count, 5u32.to_le_bytes().to_vec()),
        (scope, 0u32.to_le_bytes().to_vec()),
        (scope, 65u32.to_le_bytes().to_vec()),
        (scope + 4, 1u32.to_le_bytes().to_vec()),
        (scope + 8, 0u32.to_le_bytes().to_vec()),
        (scope + 12, vec![3]),
        (source_hash, vec![b'G']),
        (source_hash + 64, vec![b'Z']),
        (field + 8, 0i64.to_le_bytes().to_vec()),
        (field + 56, u64::MAX.to_le_bytes().to_vec()),
        (field + 64, f32::NAN.to_le_bytes().to_vec()),
    ] {
        let mut bytes = valid.clone();
        bytes[offset..offset + patch.len()].copy_from_slice(&patch);
        assert!(decode(&bytes).is_none(), "accepted corrupted scope offset {offset}");
    }
    // A successful ordinary cache is tied to every selected person's route.
    analysis.body_shaping_materials[0].normal_condition = Some(0);
    analysis.body_shaping_materials[1].normal_condition = Some(1);
    add_test_feedback(&mut analysis);
    analysis.body_shaping_materials[0].normal_condition = Some(1);
    assert!(validate_materials(&analysis.body_shaping_materials, &analysis.context.poses,
        analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height).is_err());
}

#[test]
fn source_content_hash_invalidates_same_size_same_mtime_without_removing_old_cache() {
    let directory = test_directory("photo-content");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let modified = std::fs::metadata(&photo).unwrap().modified().unwrap();
    let first = photo_key(&photo);
    let root = directory.join("cache");
    write_in(&first, &sample_analysis(false), &root);
    std::fs::write(&photo, b"other").unwrap();
    std::fs::File::options().write(true).open(&photo).unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(modified)).unwrap();
    let second = photo_key(&photo);
    assert_eq!(first.photo_meta, second.photo_meta);
    assert_ne!(first.photo_sha256, second.photo_sha256);
    assert_ne!(cache_file_in(&first, &root), cache_file_in(&second, &root));
    assert!(read_in(&second, &root).is_none());
    assert!(cache_file_in(&first, &root).exists());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn body_model_content_hash_invalidates_same_size_same_mtime_weights() {
    let dir = test_directory("body-content-hash");
    let models = dir.join("models");
    for filename in [crate::body_condition_v1::MODEL_FILENAME, crate::body_shaping_v1::MODEL_FILENAME, crate::body_shaping_local_v1::MODEL_FILENAME] {
        let path = models.join(filename);
        let absent = modelset_key(&models).unwrap();
        std::fs::write(&path, b"first").unwrap();
        let original_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let before = modelset_key(&models).unwrap();
        assert_ne!(absent, before, "installing a candidate must invalidate the absent-model cache");
        std::fs::write(&path, b"other").unwrap();
        std::fs::File::options().write(true).open(&path).unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(original_mtime)).unwrap();
        assert_ne!(before, modelset_key(&models).unwrap(), "new weights must hash actual contents: {filename}");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(absent, modelset_key(&models).unwrap());
        std::fs::create_dir(&path).unwrap();
        assert!(modelset_key(&models).is_none(), "invalid installed directories cannot reuse absent-model caches");
        std::fs::remove_dir(&path).unwrap();
        #[cfg(unix)] {
            std::os::unix::fs::symlink("missing-candidate.onnx", &path).unwrap();
            assert!(modelset_key(&models).is_none(), "invalid installed symlinks cannot reuse absent-model caches");
            std::fs::remove_file(path).unwrap();
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn cleanup(directory: &Path, keys: &[AnalysisCacheKey]) {
    for key in keys {
        if let Some(file) = key.path() {
            let _ = std::fs::remove_file(file);
        }
    }
    let _ = std::fs::remove_dir_all(directory);
}

fn assert_same_analysis(actual: PhotoAnalysis, expected: &PhotoAnalysis) {
    assert_eq!(
        serde_json::to_vec(&actual.context).unwrap(),
        serde_json::to_vec(&expected.context).unwrap()
    );
    assert_eq!(actual.source_width, expected.source_width);
    assert_eq!(actual.source_height, expected.source_height);
    assert_eq!(actual.proxy_width, expected.proxy_width);
    assert_eq!(actual.proxy_height, expected.proxy_height);
    assert_eq!(actual.person_count, expected.person_count);
    assert_eq!(actual.face_mask_rgba, expected.face_mask_rgba);
    assert_eq!(actual.local_tone_bank, expected.local_tone_bank);
    assert_eq!(actual.retouch_patches.len(), expected.retouch_patches.len());
    for (patch, expected) in actual.retouch_patches.iter().zip(&expected.retouch_patches) {
        assert_eq!(patch.source_rect, expected.source_rect);
        assert_eq!(patch.rgba, expected.rgba);
    }
    assert_eq!(actual.slot_faces, expected.slot_faces);
    assert_eq!(actual.person_previews, expected.person_previews);
}

#[test]
fn explicit_cache_roots_are_isolated_without_environment_changes() {
    let dir = test_directory("explicit-roots");
    let photo = dir.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let a = dir.join("cache-a");
    let b = dir.join("cache-b");
    let before = std::env::var_os("PM_AI_CACHE_DIR");
    write_in(&key, &sample_analysis(false), &a);
    assert!(read_in(&key, &a).is_some());
    assert!(read_in(&key, &b).is_none());
    assert_ne!(cache_file_in(&key, &a), cache_file_in(&key, &b));
    assert_eq!(before, std::env::var_os("PM_AI_CACHE_DIR"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn concurrent_writers_publish_complete_cache_entries() {
    let dir = test_directory("concurrent");
    let photo = dir.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let root = dir.join("cache");
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let key = key.clone();
            let root = root.clone();
            std::thread::spawn(move || write_in(&key, &sample_analysis(false), &root))
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    assert_same_analysis(read_in(&key, &root).unwrap(), &sample_analysis(false));
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn round_trip_preserves_every_field() {
    let directory = test_directory("roundtrip");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let analysis = sample_analysis(true);
    write(&key, &analysis);
    assert!(key.path().unwrap().is_file());
    assert_same_analysis(read(&key).unwrap(), &analysis);
    cleanup(&directory, &[key]);
}

#[test]
fn round_trip_without_optional_payloads() {
    let directory = test_directory("minimal");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let mut analysis = sample_analysis(false);
    analysis.face_mask_rgba = None;
    analysis.local_tone_bank = None;
    analysis.retouch_patches.clear();
    analysis.slot_faces = [-1; 4];
    analysis.person_count = 0;
    write(&key, &analysis);
    assert_same_analysis(read(&key).unwrap(), &analysis);
    cleanup(&directory, &[key]);
}

#[test]
fn modelset_key_tracks_directory_and_model_metadata() {
    let directory = test_directory("modelset");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    std::fs::write(directory.join("other.png"), b"other").unwrap();
    let models = directory.join("models");
    let other_models = directory.join("other-models");
    std::fs::create_dir(&other_models).unwrap();
    let key = modelset_key(&models).unwrap();
    let other_key = modelset_key(&other_models).unwrap();
    assert_ne!(key, other_key);
    assert_eq!(key, modelset_key(&models.join(".")).unwrap());
    assert!(modelset_key(&directory.join("missing-models")).is_none());

    let key = photo_key(&photo);
    let other_dir_key = AnalysisCacheKey::for_photo(&photo, &other_models).unwrap();
    let other_photo_key = photo_key(&directory.join("other.png"));
    assert_ne!(key.path(), other_dir_key.path());
    assert_ne!(key.path(), other_photo_key.path());
    write(&key, &sample_analysis(false));
    assert!(
        read(&other_dir_key).is_none(),
        "another model set never reuses an entry"
    );
    assert!(
        read(&other_photo_key).is_none(),
        "another photo never reuses an entry"
    );
    assert_same_analysis(read(&key).unwrap(), &sample_analysis(false));
    cleanup(&directory, &[key]);
}

#[test]
fn installing_replacing_or_removing_a_model_invalidates_entries() {
    let directory = test_directory("metadata");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let models = directory.join("models");
    std::fs::write(models.join(ANALYSIS_MODEL_FILES[0]), b"detector").unwrap();
    let initial = photo_key(&photo);
    write(&initial, &sample_analysis(false));
    let mut written = vec![initial.clone()];
    // Every optional model must invalidate a detector-only cache when installed.
    for name in &ANALYSIS_MODEL_FILES[1..] {
        let model = models.join(name);
        std::fs::write(&model, b"model").unwrap();
        assert_ne!(initial.modelset, photo_key(&photo).modelset);
        assert!(read(&photo_key(&photo)).is_none());
        std::fs::remove_file(model).unwrap();
    }
    let model = models.join(ANALYSIS_MODEL_FILES[4]);
    std::fs::write(&model, b"model").unwrap();
    let added = photo_key(&photo);
    write(&added, &sample_analysis(false));
    written.push(added.clone());
    std::fs::write(&model, b"larger model").unwrap();
    assert_ne!(
        added.modelset,
        photo_key(&photo).modelset,
        "size change must invalidate"
    );
    assert!(read(&photo_key(&photo)).is_none());
    let model_file = std::fs::File::options().write(true).open(&model).unwrap();
    let modified = std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 1_000);
    model_file
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    let before = photo_key(&photo);
    write(&before, &sample_analysis(false));
    written.push(before.clone());
    model_file
        .set_times(
            std::fs::FileTimes::new()
                .set_modified(modified + std::time::Duration::from_micros(1)),
        )
        .unwrap();
    drop(model_file);
    assert_ne!(
        before.modelset,
        photo_key(&photo).modelset,
        "mtime change must invalidate"
    );
    assert!(read(&photo_key(&photo)).is_none());
    std::fs::remove_file(model).unwrap();
    assert_eq!(initial.modelset, photo_key(&photo).modelset);
    assert!(
        read(&photo_key(&photo)).is_some(),
        "restoring the original models restores the entry"
    );
    cleanup(&directory, &written);
}

#[test]
fn editing_the_photo_invalidates_its_entry() {
    let directory = test_directory("photo-meta");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    write(&key, &sample_analysis(false));
    assert!(read(&key).is_some());
    std::fs::write(&photo, b"photo, edited").unwrap();
    let edited = photo_key(&photo);
    assert_ne!(key, edited);
    assert!(
        read(&edited).is_none(),
        "changed bytes must not reuse the stale entry"
    );
    cleanup(&directory, &[key]);
}

#[test]
fn read_rejects_invalid_metadata_and_contents() {
    let directory = test_directory("invalid");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    write(&key, &sample_analysis(false));
    let file = key.path().unwrap();
    assert!(read(&AnalysisCacheKey {
        path: key.path.clone(),
        photo_meta: (key.photo_meta.0 + 1, key.photo_meta.1),
        photo_sha256: key.photo_sha256,
        modelset: key.modelset,
        scope: key.scope,
    })
    .is_none());
    assert!(read(&AnalysisCacheKey {
        path: key.path.clone(),
        photo_meta: (key.photo_meta.0, key.photo_meta.1 + 1),
        photo_sha256: key.photo_sha256,
        modelset: key.modelset,
        scope: key.scope,
    })
    .is_none());

    let valid = std::fs::read(&file).unwrap();
    let mut previous_format = valid.clone();
    previous_format[..8].copy_from_slice(b"PMAIC10\0");
    std::fs::write(&file, &previous_format).unwrap();
    assert!(read(&key).is_none(), "prior cache format cannot omit scoped RGB feedback");
    assert_eq!(std::fs::read(&file).unwrap(), previous_format, "rejected local caches are retained");
    let old_revision = b"scrfd_2.5g+lm106+sapiens2-pose308+sapiens2-seg1b-logits29+segnext22-protected+modelscope-retouch-b011563+eye-white-iris-v1+sapiens2-matting1b+pipeline-v29";
    let mut old = valid[..8].to_vec();
    old.extend_from_slice(&(old_revision.len() as u32).to_le_bytes());
    old.extend_from_slice(old_revision);
    old.extend_from_slice(&valid[12 + MODEL_REVISION.len()..]);
    std::fs::write(&file, &old).unwrap();
    assert!(
        read(&key).is_none(),
        "wrong detector/landmark coordinates from the prior revision cannot be reused"
    );
    // magic, revision string, photo path
    for offset in [0, 12, 12 + MODEL_REVISION.len() + 8] {
        let mut invalid = valid.clone();
        invalid[offset] ^= 1;
        std::fs::write(&file, invalid).unwrap();
        assert!(read(&key).is_none());
    }
    std::fs::write(&file, &valid[..valid.len() - 1]).unwrap();
    assert!(read(&key).is_none(), "truncated payloads are rejected");
    let mut trailing = valid.clone();
    trailing.push(0);
    std::fs::write(&file, trailing).unwrap();
    assert!(read(&key).is_none(), "trailing bytes are rejected");
    std::fs::write(&file, &valid).unwrap();
    assert!(read(&key).is_some());
    cleanup(&directory, &[key]);
}

#[test]
fn read_bytes_rejects_oversized_lengths_before_allocating() {
    assert_eq!(
        read_bytes(&mut &[1, 2, 3][..], 3).as_deref(),
        Some(&[1, 2, 3][..])
    );
    assert!(
        read_bytes(&mut &[1, 2, 3][..], 4).is_none(),
        "short payloads are rejected"
    );
    assert!(read_bytes(&mut &[][..], MAX_BLOB_BYTES + 1).is_none());
    assert!(read_bytes(&mut &[][..], usize::MAX).is_none());
}

#[test]
fn read_rejects_non_jpeg_person_previews() {
    let directory = test_directory("previews");
    let photo = directory.join("photo.png");
    std::fs::write(&photo, b"photo").unwrap();
    let key = photo_key(&photo);
    let mut analysis = sample_analysis(false);
    analysis.person_previews[1] = Some(vec![1, 2, 3]);
    write(&key, &analysis);
    assert!(
        read(&key).is_none(),
        "a preview that is not a JPEG is corruption"
    );
    cleanup(&directory, &[key]);
}

#[test]
fn missing_photo_or_model_directory_disables_caching() {
    let directory = test_directory("disabled");
    let photo = directory.join("photo.png");
    assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("models")).is_none());
    std::fs::write(&photo, b"photo").unwrap();
    assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("missing-models")).is_none());
    assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("models")).is_some());
    cleanup(&directory, &[]);
}

#[test]
fn no_face_background_channel_preserved_and_large_buffers_compress() {
    let directory = test_directory("pmaic11-no-face-bg");
    let photo = directory.join("bg.png");
    std::fs::write(&photo, b"no-face-photo").unwrap();
    let key = photo_key(&photo);

    let w = 256u32;
    let h = 256u32;
    let px = (w * h) as usize;
    // Simulate body_parser.rs:458 writing background probability into local_tone_bank while slot_faces is [-1; 4]!
    let mut bank = vec![0u8; px * LOCAL_TONE_CHANNELS];
    for i in 0..px {
        bank[i * LOCAL_TONE_CHANNELS + (LOCAL_TONE_CHANNELS - 1)] = 255;
    }
    let analysis = PhotoAnalysis {
        context: AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: MODEL_REVISION.into(),
            source_key: None,
            identity_ledger: Vec::new(),
        },
        source_width: 2560,
        source_height: 2560,
        proxy_width: w,
        proxy_height: h,
        person_count: 0,
        face_mask_rgba: Some(vec![0u8; px * 4]), // truly all-zero -> uses zero marker
        local_tone_bank: Some(bank.clone()),     // non-zero background despite slot_faces=[-1;4]
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [-1; 4],
        person_previews: [None, None, None, None],
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };

    write(&key, &analysis);
    let disk_len = std::fs::metadata(key.path().unwrap()).unwrap().len();
    let raw_len = (px * (4 + LOCAL_TONE_CHANNELS)) as u64;
    assert!(
        disk_len * 20 < raw_len,
        "expected >=20x compression on uniform/zero planes, got disk={disk_len}, raw={raw_len}"
    );

    let roundtrip = read(&key).expect("PMAIC11 read must succeed");
    assert_eq!(roundtrip.slot_faces, [-1; 4]);
    assert_eq!(roundtrip.face_mask_rgba.as_deref(), Some(vec![0u8; px * 4].as_slice()));
    assert_eq!(roundtrip.local_tone_bank.as_deref(), Some(bank.as_slice()));

    let req = AnalysisRequirements {
        components: vec![
            AnalysisComponent::FaceAndSkinMasks,
            AnalysisComponent::LocalToneBank,
        ],
    };
    assert!(photo_analysis_covers(&roundtrip, &req));
    cleanup(&directory, &[key]);
}
