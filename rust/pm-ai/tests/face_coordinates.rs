use pm_ai::analyzer::NativePhotoAnalyzer;
use pm_engine::{
    crop::{CropRect, CropSettings, SourceSize},
    AdjustParams, ProductHalideEngine,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[derive(Deserialize)]
struct Window {
    name: String,
    rect: [f32; 4],
}
#[derive(Deserialize)]
struct Reference {
    photo: String,
    sha256: String,
    source_size: [u32; 2],
    keypoint_windows: Vec<Window>,
    teeth_center_window: [f32; 4],
}
fn inside(point: [f32; 2], r: [f32; 4]) -> bool {
    point[0] >= r[0] && point[0] <= r[2] && point[1] >= r[1] && point[1] <= r[3]
}

#[test]
#[ignore = "requires PM_AI_MULTI_FACE_PHOTO, PM_MODELS and ORT_DYLIB_PATH; runs real face models without body/pose models"]
fn detected_faces_get_semantics_without_body_pose_models() {
    let photo = PathBuf::from(std::env::var_os("PM_AI_MULTI_FACE_PHOTO").expect("PM_AI_MULTI_FACE_PHOTO"));
    let models = PathBuf::from(std::env::var_os("PM_MODELS").expect("PM_MODELS"));
    let temporary = std::env::temp_dir().join(format!("pm-face-only-models-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&temporary).unwrap();
    for name in ["scrfd_2.5g_bnkps.onnx", "landmark_2d106.onnx", "face_parsing_segnext22.onnx"] {
        std::os::unix::fs::symlink(std::fs::canonicalize(models.join(name)).unwrap(), temporary.join(name)).unwrap();
    }
    let decoded = pm_engine::decode_file(&photo).unwrap();
    let result = NativePhotoAnalyzer::new(&temporary).analyze(&decoded);
    for entry in std::fs::read_dir(&temporary).unwrap() { std::fs::remove_file(entry.unwrap().path()).unwrap(); }
    std::fs::remove_dir(temporary).unwrap();
    let analysis = result.unwrap();
    assert!(analysis.context.faces.len() >= 2, "actual fixture must contain multiple faces");
    let covered = analysis.context.faces.len().min(4);
    assert_eq!(analysis.person_count as usize, covered);
    let bank = analysis.local_tone_bank.expect("face semantics must not depend on body/pose availability");
    for slot in 0..covered {
        assert_eq!(analysis.slot_faces[slot], slot as i32);
        for semantic in [3usize, 7, 12] {
            assert!(bank.chunks_exact(68).any(|pixel| pixel[slot*17+semantic] > 128),
                "face{slot} missing actual face semantic{semantic} without body model");
        }
    }
    eprintln!("actual face-only models: {} faces, {covered} supported semantic slots", analysis.context.faces.len());
}

#[test]
#[ignore = "requires repository RAW, PM_MODELS, PM_HALIDE_WORKER and ORT_DYLIB_PATH; runs real models"]
fn actual_anatomy_and_all_face_semantics_keep_their_source_positions() {
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/face-coordinate-reference.json")).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let photo = root.join(reference.photo);
    assert_eq!(
        format!("{:x}", Sha256::digest(std::fs::read(&photo).unwrap())),
        reference.sha256
    );
    let models = PathBuf::from(std::env::var_os("PM_MODELS").expect("PM_MODELS"));
    let worker = PathBuf::from(std::env::var_os("PM_HALIDE_WORKER").expect("PM_HALIDE_WORKER"));
    let decoded = pm_engine::decode_file(&photo).unwrap();
    assert_eq!([decoded.width, decoded.height], reference.source_size);
    let analysis = NativePhotoAnalyzer::new(models).analyze(&decoded).unwrap();
    assert_eq!(
        analysis.context.faces.len(),
        1,
        "reference contains one visible face"
    );
    let face = &analysis.context.faces[0];
    assert_eq!(face.landmarks.len(), 106);
    for (point, window) in face.kps.iter().zip(reference.keypoint_windows) {
        assert!(
            inside(*point, window.rect),
            "{} is at {:?}, outside visible-anatomy window {:?}",
            window.name,
            point,
            window.rect
        );
    }
    let bank = analysis
        .local_tone_bank
        .as_ref()
        .expect("actual semantic bank");
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    let plane = |semantic: usize| {
        bank.chunks_exact(68)
            .map(|pixel| {
                (0..4)
                    .map(|slot| pixel[slot * 17 + semantic])
                    .max()
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let iris = plane(16);
    let mut centers = [[0.0f64; 3]; 2];
    let split = (face.kps[0][0] + face.kps[1][0]) * 0.5;
    for y in 0..ph {
        for x in 0..pw {
            let weight = iris[(y * pw + x) as usize];
            if weight <= 128 {
                continue;
            }
            let sx = x as f64 * (decoded.width - 1) as f64 / (pw - 1) as f64;
            let sy = y as f64 * (decoded.height - 1) as f64 / (ph - 1) as f64;
            let eye = usize::from(sx > split as f64);
            centers[eye][0] += sx * f64::from(weight);
            centers[eye][1] += sy * f64::from(weight);
            centers[eye][2] += f64::from(weight);
        }
    }
    let face_width = face.bbox[2] - face.bbox[0];
    for (eye, center) in centers.iter().enumerate() {
        assert!(center[2] > 0.0);
        let target = [
            (center[0] / center[2]) as f32,
            (center[1] / center[2]) as f32,
        ];
        let error = (target[0] - face.kps[eye][0]).hypot(target[1] - face.kps[eye][1]);
        assert!(
            error < face_width * 0.06,
            "eye{eye} detector/independent iris separation {error}"
        );
        let points: Vec<_> = face
            .landmarks
            .iter()
            .filter(|point| (point[0] - target[0]).hypot(point[1] - target[1]) < face_width * 0.14)
            .collect();
        assert!(
            points.len() >= 8,
            "eye{eye} dense points do not cover the actual eye"
        );
        let mean = [
            points.iter().map(|p| p[0]).sum::<f32>() / points.len() as f32,
            points.iter().map(|p| p[1]).sum::<f32>() / points.len() as f32,
        ];
        assert!(
            (mean[0] - target[0]).hypot(mean[1] - target[1]) < face_width * 0.04,
            "eye{eye} dense points centered at {mean:?}, actual iris {target:?}"
        );
        eprintln!("actual eye{eye}: detector separation {error:.3} source pixels; dense center {mean:?}; iris {target:?}");
    }
    let teeth = plane(9);
    let mut centroid = [0.0f64; 3];
    for y in 0..ph {
        for x in 0..pw {
            let weight = teeth[(y * pw + x) as usize];
            if weight <= 128 {
                continue;
            }
            centroid[0] += x as f64 * f64::from(weight);
            centroid[1] += y as f64 * f64::from(weight);
            centroid[2] += f64::from(weight);
        }
    }
    assert!(centroid[2] > 0.0);
    let tooth_center = [
        (centroid[0] / centroid[2] * f64::from(decoded.width - 1) / f64::from(pw - 1)) as f32,
        (centroid[1] / centroid[2] * f64::from(decoded.height - 1) / f64::from(ph - 1)) as f32,
    ];
    assert!(
        inside(tooth_center, reference.teeth_center_window),
        "teeth mask shifted away from visible teeth: {tooth_center:?}"
    );

    let engine = ProductHalideEngine::spawn(worker).unwrap();
    engine.load_source(&decoded).unwrap();
    engine.set_local_mask_bank(pw, ph, 68, bank).unwrap();
    let source = SourceSize {
        width: decoded.width,
        height: decoded.height,
    };
    for (turns, flip, straighten) in [
        (0, false, 0.0),
        (1, false, 0.0),
        (2, true, 0.0),
        (3, true, 8.0),
    ] {
        let crop = CropSettings {
            rect: CropRect {
                x: 0.25,
                y: 0.15,
                width: 0.4,
                height: 0.4,
            },
            quarter_turns: turns,
            flip_h: flip,
            straighten,
            ..Default::default()
        };
        let params = AdjustParams {
            crop,
            ..Default::default()
        };
        let baseline = engine.render_rgba(768, 768, &params).unwrap();
        let mapping = crop.frame(source).unwrap();
        for semantic in [3usize, 6, 7, 8, 9, 12, 15, 16] {
            let coverage = plane(semantic);
            let mut adjusted = params;
            adjusted.lt_adjustment_bank[semantic * 12] = 1.0;
            let actual = engine.render_rgba(768, 768, &adjusted).unwrap();
            assert_eq!(
                (actual.width, actual.height),
                (baseline.width, baseline.height)
            );
            let mut changed = 0;
            let mut significant = 0;
            let mut outside_roundoff = 0;
            for y in 0..actual.height {
                for x in 0..actual.width {
                    let p = ((y * actual.width + x) * 4) as usize;
                    if actual.rgba[p..p + 3] == baseline.rgba[p..p + 3] {
                        continue;
                    }
                    changed += 1;
                    let xy = mapping
                        .pixel_to_source(x as f64, y as f64, actual.width, actual.height)
                        .unwrap();
                    let mx =
                        (xy[0] * f64::from(pw) / f64::from(decoded.width) - 0.5).round() as i32;
                    let my =
                        (xy[1] * f64::from(ph) / f64::from(decoded.height) - 0.5).round() as i32;
                    let supported = (-1..=1).any(|dy| {
                        (-1..=1).any(|dx| {
                            let xx = mx + dx;
                            let yy = my + dy;
                            xx >= 0
                                && yy >= 0
                                && xx < pw as i32
                                && yy < ph as i32
                                && coverage[(yy as u32 * pw + xx as u32) as usize] > 0
                        })
                    });
                    let delta = (0..3).map(|c| actual.rgba[p+c].abs_diff(baseline.rgba[p+c])).max().unwrap();
                significant += usize::from(delta > 1);
                outside_roundoff += usize::from(!supported);
                assert!(supported || delta <= 1, "semantic{semantic} turn{turns}/flip{flip}/straighten{straighten} changed wrong source location {:?} at output{x},{y}; mask{mx},{my}, before={:?},after={:?},maxDelta={delta}", xy, &baseline.rgba[p..p+4], &actual.rgba[p..p+4]);
                }
            }
            assert!(significant > 0, "semantic{semantic} has no visible effect");
            eprintln!("semantic{semantic} quarterTurns{turns} flip{flip} straighten{straighten}: {changed} changed, {significant} significant located pixels, {outside_roundoff} outside pixels differ by at most1byte");
        }
    }
}
