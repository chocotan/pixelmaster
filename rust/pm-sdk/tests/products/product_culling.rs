//! Exercise the gallery's background culling job and culling_verify's synchronous cache path.
//! Only private copies of photographs enter the batch. All analysis uses CPU ONNX sessions.
use crate::qa;

use anyhow::{Context, Result};
use image::{imageops, RgbImage};
use pm_sdk::{
    culling::{
        analyze_culling_batch, load_culling_proxy_rgb, spawn_culling_batch, CullingBatchReport,
        CullingBatchRequest, CullingConfig, CullingReason as Reason, CullingStatus as Status,
        PhotoCullingResult as Photo,
    },
    CancellationToken, SdkConfig,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, time::Duration};

// DSC09759 and DSC09754 were taken 1.385 seconds apart. The weaker frame
// deliberately comes first. The other scenes have visually confirmed closed eyes.
const REAL: [&str; 5] = [
    "DSC09759.jpg",
    "DSC07023.jpg",
    "DSC09754.jpg",
    "DSC00350.jpg",
    "duplicate.jpg",
];
const PORTRAIT: &str = "20250614_0034.jpg";

fn sources(out: &Path) -> Result<()> {
    let dir = out.join("inputs");
    fs::create_dir(&dir)?;
    for name in REAL[..4].iter().copied().chain([PORTRAIT]) {
        fs::copy(qa::photo(name)?, dir.join(name))?;
    }
    fs::copy(dir.join(REAL[2]), dir.join(REAL[4]))?;
    fs::write(
        dir.join("DSC09754.xmp"),
        b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>",
    )?;
    fs::write(dir.join("broken.jpg"), b"truncated image")?;
    let sharp = load_culling_proxy_rgb(&dir.join(PORTRAIT), 1280)?;
    sharp.save(dir.join("sharp.png"))?;
    imageops::blur(&sharp, 4.).save(dir.join("blur.png"))?;
    for (name, gain, offset) in [("near", 0.76, 0.), ("dark", 0.1, 0.), ("bright", 1., 160.)] {
        let mut variant = sharp.clone();
        for channel in variant.as_mut() {
            *channel = (f32::from(*channel) * gain + offset).round() as u8;
        }
        variant.save(dir.join(format!("{name}.png")))?;
    }
    Ok(())
}

fn snapshot(dir: &Path) -> Result<BTreeMap<String, Value>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let modified = entry.metadata()?.modified()?;
        let digest = Sha256::digest(fs::read(entry.path())?);
        files.insert(
            entry.file_name().to_string_lossy().into_owned(),
            json!({
                "sha256":format!("{digest:x}"), "mtime":modified
            }),
        );
    }
    Ok(files)
}

fn request(out: &Path, names: &[&str]) -> Result<CullingBatchRequest> {
    let cfg = SdkConfig::from_environment()?;
    let paths = names
        .iter()
        .map(|name| out.join("inputs").join(name))
        .collect();
    Ok(
        CullingBatchRequest::new(paths, cfg.models_dir.context("missing PM_MODELS")?)
            .with_cache_dir(Some(out.join("cache")))
            .with_ort_library(cfg.ort_library)
            .with_config(CullingConfig::default()),
    )
}

fn batch(out: &Path, name: &str, req: CullingBatchRequest) -> Result<CullingBatchReport> {
    let report = analyze_culling_batch(req, &CancellationToken::default(), None)?;
    fs::write(
        out.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

fn photo(report: &CullingBatchReport, index: usize) -> Result<&Photo> {
    let entry = report.items.get(index).context("missing photo result")?;
    entry
        .result
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{}: {error}", entry.path.display()))
}

fn best(p: &Photo) -> bool {
    p.status == Status::Pick && p.is_group_best && !p.eyes_closed && !p.is_blurry
}

fn real_photos(out: &Path) -> Result<()> {
    let req = request(out, &REAL)?;
    let job = spawn_culling_batch(req.clone(), None)?;
    let cold = job.result_rx.recv_timeout(Duration::from_secs(120))??;
    fs::write(out.join("cold.json"), serde_json::to_vec_pretty(&cold)?)?;
    let progress: Vec<_> = job.progress_rx.try_iter().collect();
    // Workers may deliver progress in different orders.
    let mut steps: Vec<_> = progress.iter().map(|p| p.completed).collect();
    steps.sort_unstable();
    let mut seen: Vec<_> = progress
        .iter()
        .filter_map(|p| p.current_file.as_deref())
        .collect();
    seen.sort_unstable();
    let mut expected = REAL;
    expected.sort_unstable();
    qa::record(
        out,
        "culling.progress",
        "后台选片逐张报告进度并覆盖全部文件",
        steps.iter().copied().eq(1..=REAL.len())
            && seen == expected
            && progress
                .iter()
                .all(|p| p.total == REAL.len() && p.cached_hits == 0 && p.failed == 0),
        json!({"events":progress}),
    )?;
    qa::record(
        out,
        "culling.cold",
        "首次分析按图库顺序返回全部有效结果",
        cold.failed == 0
            && !cold.cancelled
            && cold.analyzed_fresh == REAL.len()
            && cold.cached_hits == 0
            && cold
                .items
                .iter()
                .map(|item| &item.path)
                .eq(req.paths.iter())
            && cold
                .items
                .iter()
                .all(|item| !item.from_cache && item.result.is_ok()),
        json!({"fresh":cold.analyzed_fresh,"failed":cold.failed,"ms":cold.elapsed_ms,"report":"cold.json"}),
    )?;

    let weak = photo(&cold, 0)?;
    let closed = photo(&cold, 1)?;
    let sharp = photo(&cold, 2)?;
    let group = photo(&cold, 3)?;
    let copy = photo(&cold, 4)?;
    let gap = weak
        .capture_timestamp_ms
        .zip(sharp.capture_timestamp_ms)
        .map(|(a, b)| a - b);
    qa::record(
        out,
        "culling.burst",
        "按实拍毫秒时间与图像相似性分组，隔离其他场景",
        gap == Some(1385)
            && cold.group_count == 1
            && sharp.group_id.is_some()
            && [sharp, copy, weak]
                .iter()
                .all(|p| p.group_id == sharp.group_id && p.group_size == Some(3))
            && [closed, group]
                .iter()
                .all(|p| p.group_id.is_none() && p.group_rank.is_none() && p.group_size.is_none()),
        json!({"gapMs":gap,"groups":cold.group_count,"groupIds":[weak.group_id,closed.group_id,sharp.group_id,group.group_id,copy.group_id]}),
    )?;
    qa::record(
        out,
        "culling.pick",
        "近似帧择优且完全重复的照片只精选一次",
        cold.pick_count == 1
            && best(sharp)
            && sharp.used_eye_focus
            && sharp.min_ear > 0.2
            && sharp.group_rank == Some(1)
            && sharp.reasons.is_empty()
            && sharp.overall_score > weak.overall_score
            && copy.group_rank == Some(2)
            && weak.group_rank == Some(3)
            && [weak, copy].iter().all(|p| {
                !p.is_group_best
                    && p.status == Status::Normal
                    && p.reasons == [Reason::DuplicateSuboptimal]
            }),
        json!({"picks":cold.pick_count,"order":[REAL[2],REAL[4],REAL[0]],"ranks":[sharp.group_rank,copy.group_rank,weak.group_rank],"scores":[sharp.overall_score,copy.overall_score,weak.overall_score]}),
    )?;

    for (id, label, p, multi) in [
        (
            "culling.closed",
            "唯一可评人脸闭眼时，清晰照片仍不得精选",
            closed,
            false,
        ),
        (
            "culling.closed_group",
            "合照中有人闭眼时保留其他睁眼人脸的判定",
            group,
            true,
        ),
    ] {
        let closed_faces = p.faces.iter().filter(|f| f.eyes_closed).count();
        qa::record(
            out,
            id,
            label,
            p.eyes_closed
                && p.status == Status::Reject
                && !p.is_group_best
                && !p.is_blurry
                && p.used_eye_focus
                && p.reasons == [Reason::ClosedEye]
                && closed_faces == 1
                && if multi {
                    p.faces.len() >= 3
                        && p.faces
                            .iter()
                            .filter(|f| !f.eyes_closed && f.min_ear > 0.2)
                            .count()
                            >= 2
                } else {
                    p.faces.len() == 1
                },
            json!({"faceCount":p.face_count,"closedFaces":closed_faces,"focus":p.focus_score,"status":p.status,"faces":p.faces}),
        )?;
    }
    qa::record(
        out,
        "culling.counts",
        "精选、闭眼、模糊和瑕疵数量与实际照片一致",
        cold.pick_count == 1
            && cold.closed_eye_count == 2
            && cold.blurry_count == 0
            && cold.reject_count == 2,
        json!({"picks":cold.pick_count,"closed":cold.closed_eye_count,"blurry":cold.blurry_count,"rejected":cold.reject_count}),
    )?;

    let warm = batch(out, "warm", req.clone())?;
    qa::record(
        out,
        "culling.cache",
        "再次分析全部命中磁盘缓存且评分和结论逐图不变",
        warm.cached_hits == REAL.len()
            && warm.analyzed_fresh == 0
            && warm.failed == 0
            && !warm.cancelled
            && warm.items.len() == cold.items.len()
            && warm.items.iter().zip(&cold.items).all(|(a, b)| {
                a.path == b.path
                    && a.from_cache
                    && a.result.is_ok()
                    && json!(a.result) == json!(b.result)
            }),
        json!({"hits":warm.cached_hits,"fresh":warm.analyzed_fresh,"ms":warm.elapsed_ms,"report":"warm.json"}),
    )?;

    let subset = batch(out, "subset", request(out, &[REAL[0]])?)?;
    let single = photo(&subset, 0)?;
    qa::record(
        out,
        "culling.regroup",
        "只保留原组次优帧后重新评选，缓存不残留旧组次序",
        subset.cached_hits == 1
            && subset.group_count == 0
            && subset.pick_count == 1
            && best(single)
            && single.group_id.is_none()
            && single.group_rank.is_none()
            && single.group_size.is_none()
            && !single.reasons.contains(&Reason::DuplicateSuboptimal),
        json!({"hits":subset.cached_hits,"status":single.status,"group":single.group_id,"reasons":single.reasons}),
    )?;

    let mut strict = request(out, &[REAL[0]])?;
    strict.config.pick_score_threshold = 100.;
    let updated = batch(out, "threshold", strict)?;
    let rescored = photo(&updated, 0)?;
    qa::record(
        out,
        "culling.threshold",
        "提高精选分数门槛后失效旧配置的缓存并更新判定",
        updated.cached_hits == 0
            && updated.analyzed_fresh == 1
            && updated.pick_count == 0
            && rescored.status == Status::Normal
            && !rescored.is_group_best,
        json!({"hits":updated.cached_hits,"threshold":100,"score":rescored.overall_score,"status":rescored.status}),
    )?;

    let cancel = CancellationToken::default();
    cancel.cancel();
    let stopped = analyze_culling_batch(req, &cancel, None)?;
    qa::record(
        out,
        "culling.cancel",
        "已取消的批次不返回精选或复用既有分析",
        stopped.cancelled
            && stopped.analyzed_fresh == 0
            && stopped.cached_hits == 0
            && stopped.pick_count == 0
            && stopped.items.len() == REAL.len()
            && stopped.items.iter().all(|item| item.result.is_err()),
        json!({"cancelled":stopped.cancelled,"hits":stopped.cached_hits,"fresh":stopped.analyzed_fresh,"picks":stopped.pick_count}),
    )?;

    let partial = batch(out, "partial", request(out, &["broken.jpg", REAL[0]])?)?;
    qa::record(
        out,
        "culling.isolation",
        "坏图单独报错，正常照片继续参与精选",
        partial.failed == 1
            && partial.cached_hits == 1
            && partial.items.len() == 2
            && partial.items[0].result.is_err()
            && partial.pick_count == 1
            && partial.reject_count == 0
            && best(photo(&partial, 1)?),
        json!({"failed":partial.failed,"hits":partial.cached_hits,"picks":partial.pick_count,"report":"partial.json"}),
    )?;
    Ok(())
}

// Manually placed on the face in the original portrait, independent of predicted face boxes.
fn face_luma(image: &RgbImage) -> (f64, f64) {
    let patch = imageops::crop_imm(image, 557, 262, 128, 141);
    let mut sum = 0.;
    let mut clipped = 0;
    for pixel in patch.to_image().pixels() {
        let [r, g, b] = pixel.0.map(f64::from);
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        sum += y;
        clipped += usize::from(y >= 246.);
    }
    let count = 128. * 141.;
    (sum / count, clipped as f64 / count)
}

fn controlled_photos(out: &Path) -> Result<()> {
    let group = batch(
        out,
        "focus",
        request(out, &["blur.png", "near.png", "sharp.png"])?,
    )?;
    let blur = photo(&group, 0)?;
    let near = photo(&group, 1)?;
    let sharp = photo(&group, 2)?;
    qa::record(
        out,
        "culling.focus",
        "高斯失焦降低眼部清晰度并淘汰，清晰原图保持精选",
        best(sharp)
            && sharp.used_eye_focus
            && blur.focus_score + 30. < sharp.focus_score
            && blur.is_blurry
            && !blur.eyes_closed
            && !blur.is_group_best
            && blur.status == Status::Reject
            && blur.reasons.contains(&Reason::Blurry)
            && group.blurry_count == 1
            && group.reject_count == 1,
        json!({"sigma":4,"focus":[sharp.focus_score,blur.focus_score],"reasons":blur.reasons,"report":"focus.json"}),
    )?;
    qa::record(
        out,
        "culling.visual",
        "无拍摄时间的同源曝光和失焦变体归入一组且仅选清晰原图",
        group.group_count == 1
            && group.pick_count == 1
            && sharp.group_id.is_some()
            && [sharp, near, blur].iter().all(|p| {
                p.capture_timestamp_ms.is_none()
                    && p.group_id == sharp.group_id
                    && p.group_size == Some(3)
            })
            && sharp.group_rank == Some(1)
            && near.group_rank == Some(2)
            && blur.group_rank == Some(3)
            && !near.is_blurry
            && !near.eyes_closed
            && near.reasons == [Reason::DuplicateSuboptimal]
            && blur.reasons.contains(&Reason::DuplicateSuboptimal),
        json!({"gain":0.76,"ranks":[sharp.group_rank,near.group_rank,blur.group_rank],"picks":group.pick_count,"groups":group.group_count}),
    )?;

    let names = ["sharp.png", "dark.png", "bright.png"];
    let exposure = batch(out, "exposure", request(out, &names)?)?;
    let reference = photo(&exposure, 0)?;
    let base = image::open(out.join("inputs").join(names[0]))?.into_rgb8();
    let (mean, clipped) = face_luma(&base);
    for (i, id, label) in [
        (1, "culling.dark", "欠曝人像的曝光分和综合分下降"),
        (2, "culling.bright", "严重过曝人像保留待定，不能自动精选"),
    ] {
        let variant = image::open(out.join("inputs").join(names[i]))?.into_rgb8();
        let (variant_mean, variant_clipped) = face_luma(&variant);
        let test = photo(&exposure, i)?;
        let severe = if i == 1 {
            variant_mean < 25.
        } else {
            variant_clipped > 0.9
        };
        qa::record(
            out,
            id,
            label,
            severe
                && clipped < 0.01
                && mean > 90.
                && mean < 225.
                && best(reference)
                && !best(test)
                && (i != 2 || test.status == Status::Review)
                && reference.exposure_score > test.exposure_score + 25.
                && reference.overall_score > test.overall_score + 5.,
            json!({"image":names[i],"faceXYWH":[557,262,128,141],"faceMean":[mean,variant_mean],"highClip":[clipped,variant_clipped],
                "exposure":[reference.exposure_score,test.exposure_score],"quality":[reference.overall_score,test.overall_score],
                "status":test.status,"picked":test.is_group_best,"board":format!("inputs/{}",names[i])}),
        )?;
    }
    let burst = batch(
        out,
        "clipped_burst",
        request(out, &["bright.png", "clipped-copy.png"])?,
    )?;
    let a = photo(&burst, 0)?;
    let b = photo(&burst, 1)?;
    qa::record(
        out,
        "culling.clipped_burst",
        "连拍组的首张也不能绕过严重过曝限制",
        burst.group_count == 1
            && burst.pick_count == 0
            && burst.reject_count == 0
            && [a, b]
                .iter()
                .all(|p| !p.is_group_best && p.status == Status::Review),
        json!({"picks":burst.pick_count,"groups":burst.group_count,"status":[a.status,b.status]}),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn gallery_culling() -> Result<()> {
    qa::run("culling", |out| {
        sources(out)?;
        let dir = out.join("inputs");
        fs::copy(dir.join("bright.png"), dir.join("clipped-copy.png"))?;
        let before = snapshot(&dir)?;
        let checks = real_photos(out).and_then(|_| controlled_photos(out));
        let after = snapshot(&dir)?;
        qa::record(
            out,
            "culling.originals",
            "选片前后原片、旁车和目录内容逐字节一致且修改时间不变",
            before == after,
            json!({"before":before,"after":after}),
        )?;
        checks
    })
}
