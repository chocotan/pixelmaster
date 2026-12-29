use anyhow::Result;
use pm_ai::{
    analysis_models::{AnalysisModel, AnalysisModelKind},
    analyzer::{analysis_proxy, primary_subjects},
    pose::{associate_faces, deduplicate_overlapping_poses},
};
use std::path::Path;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().collect();
    anyhow::ensure!(arguments.len() == 3, "用法: posedbg <models dir> <image>");
    let models = Path::new(&arguments[1]);
    let path = Path::new(&arguments[2]);
    let mut image = analysis_proxy(&pm_engine::decode_file(path)?)?;
    let ep = AnalysisModelKind::PersonDetector.providers(false)[0];
    let load = |kind: AnalysisModelKind| {
        kind.load(&kind.resolve_required_for_explicit_feature(models)?, ep)
    };
    let AnalysisModel::PersonDetector(mut detector) = load(AnalysisModelKind::PersonDetector)?
    else {
        unreachable!()
    };
    let AnalysisModel::Scrfd(mut scrfd) = load(AnalysisModelKind::Scrfd)? else {
        unreachable!()
    };
    let AnalysisModel::Pose(mut estimator) = load(AnalysisModelKind::Pose)? else {
        unreachable!()
    };
    let started = std::time::Instant::now();
    let boxes = detector.detect(&image)?;
    let mut faces = scrfd.detect(&image)?;
    let subjects = primary_subjects(&image, &faces, &boxes);
    let mut poses = estimator.estimate_for_boxes(&image, &subjects)?;
    associate_faces(&mut faces, &mut poses);
    deduplicate_overlapping_poses(&mut faces, &mut poses);
    println!(
        "{}",
        serde_json::json!({"ep":ep, "proxy":image.dimensions(), "boxes":boxes,
        "faces":faces, "subjects":subjects, "poses":poses})
    );
    eprintln!(
        "[pose] {} person(s), {}ms",
        poses.len(),
        started.elapsed().as_millis()
    );
    for pose in &poses {
        eprintln!(
            "[pose] id={} score={:.3} reliability={:.3} bbox={:?}",
            pose.person_id, pose.score, pose.reliability, pose.bbox
        );
        draw_box(&mut image, pose.bbox, [255, 64, 32]);
        for keypoint in pose.keypoints {
            if keypoint[2] >= 0.35 {
                draw_point(&mut image, keypoint[0], keypoint[1], [32, 255, 96]);
            }
        }
    }
    let output = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("PM_BUILD_ROOT")
                .map(|root| std::path::PathBuf::from(root).join("debug/ai"))
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| std::path::PathBuf::from("."))
                .join("build/debug/ai")
        })
        .join("pm_pose_debug.png");
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image.save(output)?;
    Ok(())
}

fn draw_box(image: &mut image::RgbImage, bbox: [f32; 4], color: [u8; 3]) {
    let x1 = bbox[0].round() as i32;
    let y1 = bbox[1].round() as i32;
    let x2 = bbox[2].round() as i32;
    let y2 = bbox[3].round() as i32;
    for x in x1..=x2 {
        put(image, x, y1, color);
        put(image, x, y2, color);
    }
    for y in y1..=y2 {
        put(image, x1, y, color);
        put(image, x2, y, color);
    }
}

fn draw_point(image: &mut image::RgbImage, x: f32, y: f32, color: [u8; 3]) {
    let (cx, cy) = (x.round() as i32, y.round() as i32);
    for offset in -3..=3 {
        put(image, cx + offset, cy, color);
        put(image, cx, cy + offset, color);
    }
}

fn put(image: &mut image::RgbImage, x: i32, y: i32, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < image.width() as i32 && y < image.height() as i32 {
        image.put_pixel(x as u32, y as u32, image::Rgb(color));
    }
}
