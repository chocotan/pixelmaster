//! 2.5D Depth-Aware Lens Blur (`#24`):
//! - Lazily runs `DepthEstimator` (Depth Anything V2 Small) on demand when `lens_blur_amount > 0`
//!   (zero cost otherwise), caching the normalized depth map on `LoadedDocument` per source SHA-256.
//! - Elevates foreground person masks from `PhotoAnalysis` to protect subject silhouettes.
//! - Executes GPU Vogel golden-angle disk gather via `RenderBackend::run_lens_blur_rgba8`
//!   with transparent `rayon` CPU fallback for headless/non-GPU contexts.

use std::sync::Arc;

use image::RgbImage;
use pm_ai::{
    analyzer::PhotoAnalysis,
    body_parser::LocalToneSemantic,
    depth::{DepthEstimator, DepthMap},
};
use pm_engine::AdjustParams;
use rayon::prelude::*;

#[inline]
fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127i32 - 15 + 1;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

pub(crate) fn resolve_depth_model_path(models_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let candidates = [
        models_dir.join("pretrained/depth/depth_anything_v2_small.onnx"),
        models_dir.join("pretrained/depth/depth_anything_v2_vits.onnx"),
        models_dir.join("depth_anything_v2_small.onnx"),
    ];
    if let Ok(catalog) = pm_ai::model_paths::ModelCatalogSnapshot::current_runtime() {
        if let Ok(binding) = catalog.verified_runtime_binding(models_dir, "depth_anything_v2") {
            return Some(binding.path);
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let enc = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (enc * 255.0).round().clamp(0.0, 255.0) as u8
}

pub(crate) fn build_depth_probe_rgb(
    session: Option<&crate::Session>,
    fallback_rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
) -> RgbImage {
    const MAX_DIM: u32 = 518;
    if let Some(decoded) = session.and_then(|s| s.doc.decoded.as_ref()) {
        let sw = decoded.width.max(1);
        let sh = decoded.height.max(1);
        let scale = (MAX_DIM as f32 / sw.max(sh) as f32).min(1.0);
        let dw = ((sw as f32 * scale).round() as u32).clamp(16, MAX_DIM);
        let dh = ((sh as f32 * scale).round() as u32).clamp(16, MAX_DIM);
        let linear = decoded.is_linear();
        let mut img = RgbImage::new(dw, dh);
        for y in 0..dh {
            let sy = ((y as u64 * sh as u64) / dh as u64).min((sh - 1) as u64) as usize;
            for x in 0..dw {
                let sx = ((x as u64 * sw as u64) / dw as u64).min((sw - 1) as u64) as usize;
                let off = (sy * sw as usize + sx) * 8;
                let r = f16_to_f32(decoded.pixels_f16[off], decoded.pixels_f16[off + 1]);
                let g = f16_to_f32(decoded.pixels_f16[off + 2], decoded.pixels_f16[off + 3]);
                let b = f16_to_f32(decoded.pixels_f16[off + 4], decoded.pixels_f16[off + 5]);
                let px = if linear {
                    [linear_to_srgb_u8(r), linear_to_srgb_u8(g), linear_to_srgb_u8(b)]
                } else {
                    [
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                    ]
                };
                img.put_pixel(x, y, image::Rgb(px));
            }
        }
        return img;
    }

    let fw = frame_w.max(1);
    let fh = frame_h.max(1);
    let scale = (MAX_DIM as f32 / fw.max(fh) as f32).min(1.0);
    let dw = ((fw as f32 * scale).round() as u32).clamp(16, MAX_DIM);
    let dh = ((fh as f32 * scale).round() as u32).clamp(16, MAX_DIM);
    if fallback_rgba.len() < (fw as usize).saturating_mul(fh as usize).saturating_mul(4) {
        return RgbImage::from_pixel(dw, dh, image::Rgb([128, 128, 128]));
    }
    let mut img = RgbImage::new(dw, dh);
    for y in 0..dh {
        let sy = ((y as u64 * fh as u64) / dh as u64).min((fh - 1) as u64) as usize;
        for x in 0..dw {
            let sx = ((x as u64 * fw as u64) / dw as u64).min((fw - 1) as u64) as usize;
            let off = (sy * fw as usize + sx) * 4;
            img.put_pixel(
                x,
                y,
                image::Rgb([fallback_rgba[off], fallback_rgba[off + 1], fallback_rgba[off + 2]]),
            );
        }
    }
    img
}

/// Analytic foreground-centered falloff map (without person-mask cliff reinforcement)
/// used when ONNX depth weights are not present or while async depth warms up.
pub(crate) fn fallback_raw_depth_map(analysis: Option<&PhotoAnalysis>, w: u32, h: u32) -> DepthMap {
    let dw = w.min(256).max(32);
    let dh = h.min(256).max(32);
    let mut values = Vec::with_capacity((dw * dh) as usize);
    let faces: Vec<[f32; 4]> = analysis
        .map(|a| {
            let sw = a.source_width.max(1) as f32;
            let sh = a.source_height.max(1) as f32;
            a.context
                .faces
                .iter()
                .map(|f| [f.bbox[0] / sw, f.bbox[1] / sh, f.bbox[2] / sw, f.bbox[3] / sh])
                .collect()
        })
        .unwrap_or_default();
    for y in 0..dh {
        let ny = (y as f32 + 0.5) / dh as f32;
        for x in 0..dw {
            let nx = (x as f32 + 0.5) / dw as f32;
            let dx = nx - 0.5;
            let dy = ny - 0.48;
            // Lower third slightly closer, edges & top background farther away.
            let radial = (-(dx * dx * 2.4 + dy * dy * 1.8)).exp();
            let mut base = (0.15 + 0.55 * radial + 0.15 * ny).clamp(0.0, 1.0);
            for fb in &faces {
                let cx = (fb[0] + fb[2]) * 0.5;
                let cy = (fb[1] + fb[3]) * 0.5;
                let rx = ((fb[2] - fb[0]) * 1.35).max(0.08);
                let ry = ((fb[3] - fb[1]) * 1.6).max(0.10);
                // Face ellipse + soft torso drop below face center.
                let fx = (nx - cx) / rx;
                let fy = (ny - cy) / ry;
                let face_w = (-(fx * fx + fy * fy)).exp();
                let tx = (nx - cx) / (rx * 1.45);
                let ty = (ny - (cy + ry * 1.5)) / (ry * 2.2);
                let torso_w = if ny >= cy {
                    (-(tx * tx + ty * ty)).exp() * 0.85
                } else {
                    0.0
                };
                let subj = face_w.max(torso_w);
                base = base.max(0.85 * subj + 0.15 * base);
            }
            values.push(base.clamp(0.0, 1.0));
        }
    }
    DepthMap {
        width: dw,
        height: dh,
        values,
    }
}

/// Analytic foreground-centered falloff map reinforced by `PhotoAnalysis` person masks for lens blur.
pub(crate) fn fallback_depth_map(analysis: Option<&PhotoAnalysis>, w: u32, h: u32) -> DepthMap {
    let mut dm = fallback_raw_depth_map(analysis, w, h);
    reinforce_with_person_mask(&mut dm, analysis);
    dm
}

pub(crate) fn reinforce_with_person_mask(depth: &mut DepthMap, analysis: Option<&PhotoAnalysis>) {
    let Some(analysis) = analysis else {
        return;
    };
    let Some(bank) = crate::masks::semantic_bank(analysis) else {
        return;
    };
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    if pw == 0 || ph == 0 {
        return;
    }
    let person_mask = crate::masks::union_mask(bank, pw, ph, &[LocalToneSemantic::WholePerson]);
    if person_mask.len() < pw * ph {
        return;
    }
    let mut fg_depths = Vec::new();
    for py in 0..ph {
        let dy = ((py * depth.height as usize) / ph).min(depth.height as usize - 1);
        for px in 0..pw {
            let cov = person_mask[py * pw + px];
            if cov >= 128 {
                let dx = ((px * depth.width as usize) / pw).min(depth.width as usize - 1);
                fg_depths.push(depth.values[dy * depth.width as usize + dx]);
            }
        }
    }
    if fg_depths.is_empty() {
        return;
    }
    fg_depths.sort_by(|a, b| a.total_cmp(b));
    let fg_floor = fg_depths[(fg_depths.len() * 65) / 100].clamp(0.45, 0.98);
    let dw = depth.width as usize;
    let dh = depth.height as usize;
    for dy in 0..dh {
        let py = ((dy * ph) / dh).min(ph - 1);
        for dx in 0..dw {
            let px = ((dx * pw) / dw).min(pw - 1);
            let cov = f32::from(person_mask[py * pw + px]) / 255.0;
            if cov > 0.1 {
                let idx = dy * dw + dx;
                depth.values[idx] =
                    depth.values[idx].max(cov * fg_floor + depth.values[idx] * (1.0 - cov));
            }
        }
    }
}

static SHARED_DEPTH_ESTIMATOR: std::sync::OnceLock<
    std::sync::Mutex<Option<(std::path::PathBuf, DepthEstimator)>>,
> = std::sync::OnceLock::new();
static IN_FLIGHT_DEPTH: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<[u8; 32]>>,
> = std::sync::OnceLock::new();
static FAILED_DEPTH_SHAS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<[u8; 32]>>,
> = std::sync::OnceLock::new();
static FAILED_DEPTH_MODELS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<std::path::PathBuf>>,
> = std::sync::OnceLock::new();

pub(crate) fn unload_depth_estimator() {
    if let Some(lock) = SHARED_DEPTH_ESTIMATOR.get() {
        let mut guard = lock.lock().unwrap_or_else(|e| {
            let mut g = e.into_inner();
            *g = None;
            g
        });
        *guard = None;
    }
}

struct InFlightGuard([u8; 32]);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Some(lock) = IN_FLIGHT_DEPTH.get() {
            let mut set = lock.lock().unwrap_or_else(|e| e.into_inner());
            set.remove(&self.0);
        }
    }
}

fn is_depth_failed(sha: Option<[u8; 32]>, model_path: &std::path::Path) -> bool {
    if let Some(lock) = FAILED_DEPTH_MODELS.get() {
        let set = lock.lock().unwrap_or_else(|e| e.into_inner());
        if set.contains(model_path) {
            return true;
        }
    }
    if let Some(sha) = sha {
        if let Some(lock) = FAILED_DEPTH_SHAS.get() {
            let set = lock.lock().unwrap_or_else(|e| e.into_inner());
            if set.contains(&sha) {
                return true;
            }
        }
    }
    false
}

fn mark_failed_model(model_path: &std::path::Path) {
    let lock = FAILED_DEPTH_MODELS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let mut set = lock.lock().unwrap_or_else(|e| e.into_inner());
    if set.len() > 32 {
        set.clear();
    }
    set.insert(model_path.to_path_buf());
}

fn mark_failed_sha(sha: [u8; 32]) {
    let lock = FAILED_DEPTH_SHAS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let mut set = lock.lock().unwrap_or_else(|e| e.into_inner());
    if set.len() > 256 {
        set.clear();
    }
    set.insert(sha);
}

fn run_shared_depth(
    model_path: &std::path::Path,
    probe: &RgbImage,
    sha_opt: Option<[u8; 32]>,
) -> Option<DepthMap> {
    if is_depth_failed(sha_opt, model_path) {
        return None;
    }
    let lock = SHARED_DEPTH_ESTIMATOR.get_or_init(|| std::sync::Mutex::new(None));
    let mut guard = lock.lock().unwrap_or_else(|e| {
        let mut g = e.into_inner();
        *g = None;
        g
    });
    let needs_reload = guard
        .as_ref()
        .is_none_or(|(cached_path, _)| cached_path != model_path);
    if needs_reload {
        let Some(path_str) = model_path.to_str() else {
            mark_failed_model(model_path);
            return None;
        };
        match DepthEstimator::new(path_str) {
            Ok(est) => *guard = Some((model_path.to_path_buf(), est)),
            Err(_) => {
                *guard = None;
                mark_failed_model(model_path);
                return None;
            }
        }
    }
    let (_, est) = guard.as_mut()?;
    match est.estimate(probe) {
        Ok(dm) => Some(dm),
        Err(_) => {
            if let Some(sha) = sha_opt {
                mark_failed_sha(sha);
            }
            None
        }
    }
}

pub(crate) fn cached_depth_for_sha(
    cache: &std::sync::Mutex<Option<([u8; 32], Arc<DepthMap>)>>,
    sha: [u8; 32],
) -> Option<Arc<DepthMap>> {
    let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    let (cached_sha, dm) = guard.as_ref()?;
    (*cached_sha == sha).then(|| Arc::clone(dm))
}

struct DepthWakeupHooks {
    progress: Option<crate::ProgressHandler>,
    listeners: Vec<crate::runtime::events::EventListener>,
    wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl DepthWakeupHooks {
    fn from_session(session: &crate::Session) -> Self {
        Self {
            progress: session.progress.clone(),
            listeners: session.events.listeners_snapshot(),
            wakeup: session.depth_wakeup.clone(),
        }
    }

    fn notify(&self, sha: [u8; 32]) {
        if let Some(handler) = &self.progress {
            handler(crate::Progress {
                operation: "depth".into(),
                stage: "ready".into(),
                fraction: 1.0,
                cancellation_generation: None,
            });
        }
        if !self.listeners.is_empty() {
            let ev = crate::DomainEvent::DepthMapReady { sha256: sha };
            for listener in &self.listeners {
                listener(&ev);
            }
        }
        if let Some(wakeup) = &self.wakeup {
            wakeup();
        }
    }
}

fn spawn_async_depth_warmup(
    cache: Arc<std::sync::Mutex<Option<([u8; 32], Arc<DepthMap>)>>>,
    generation: Arc<std::sync::atomic::AtomicU64>,
    expected_gen: u64,
    sha: [u8; 32],
    model_path: std::path::PathBuf,
    probe: RgbImage,
    hooks: DepthWakeupHooks,
) {
    if is_depth_failed(Some(sha), &model_path) {
        return;
    }
    let inflight = IN_FLIGHT_DEPTH.get_or_init(|| std::sync::Mutex::new(Default::default()));
    {
        let mut set = inflight.lock().unwrap_or_else(|e| e.into_inner());
        if !set.insert(sha) {
            return;
        }
    }
    let spawn_res = std::thread::Builder::new()
        .name("pm-depth-async".into())
        .spawn(move || {
            let _guard = InFlightGuard(sha);
            if generation.load(std::sync::atomic::Ordering::Acquire) != expected_gen {
                return;
            }
            if let Some(dm) = run_shared_depth(&model_path, &probe, Some(sha)) {
                let mut wrote = false;
                {
                    let mut cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                    if generation.load(std::sync::atomic::Ordering::Acquire) == expected_gen {
                        *cache_guard = Some((sha, Arc::new(dm)));
                        wrote = true;
                    }
                }
                if wrote {
                    hooks.notify(sha);
                }
            }
        });
    if spawn_res.is_err() {
        let mut set = inflight.lock().unwrap_or_else(|e| e.into_inner());
        set.remove(&sha);
    }
}

/// Acquire the raw monocular depth map without `reinforce_with_person_mask` segmentation cliffs,
/// suitable for smooth 3D portrait relighting normals and height-field shadows.
pub(crate) fn acquire_raw_depth_map(
    session: Option<&crate::Session>,
    analysis: Option<&PhotoAnalysis>,
    rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    allow_async: bool,
) -> Arc<DepthMap> {
    if let Some(session) = session {
        if let Some(sha) = session.doc.source_sha256 {
            if let Some(hit) = cached_depth_for_sha(&session.doc.depth_map, sha) {
                return hit;
            }
        }

        if let Some(models_dir) = session.config.models_dir.as_deref() {
            if let Some(path) = resolve_depth_model_path(models_dir) {
                let sha_opt = session.doc.source_sha256;
                if is_depth_failed(sha_opt, &path) {
                    return Arc::new(fallback_raw_depth_map(analysis, frame_w, frame_h));
                }
                let probe = build_depth_probe_rgb(Some(session), rgba, frame_w, frame_h);
                if allow_async {
                    if let Some(sha) = sha_opt {
                        let expected_gen = session
                            .doc
                            .depth_generation
                            .load(std::sync::atomic::Ordering::Acquire);
                        spawn_async_depth_warmup(
                            Arc::clone(&session.doc.depth_map),
                            Arc::clone(&session.doc.depth_generation),
                            expected_gen,
                            sha,
                            path,
                            probe,
                            DepthWakeupHooks::from_session(session),
                        );
                    }
                    return Arc::new(fallback_raw_depth_map(analysis, frame_w, frame_h));
                }
                if let Some(dm) = run_shared_depth(&path, &probe, sha_opt) {
                    let arc = Arc::new(dm);
                    if let Some(sha) = sha_opt {
                        let mut cache_guard =
                            session.doc.depth_map.lock().unwrap_or_else(|e| e.into_inner());
                        *cache_guard = Some((sha, Arc::clone(&arc)));
                    }
                    return arc;
                }
            }
        }
    }
    Arc::new(fallback_raw_depth_map(analysis, frame_w, frame_h))
}

pub(crate) fn acquire_depth_map(
    session: Option<&crate::Session>,
    analysis: Option<&PhotoAnalysis>,
    rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    allow_async: bool,
) -> Arc<DepthMap> {
    let raw = acquire_raw_depth_map(session, analysis, rgba, frame_w, frame_h, allow_async);
    if analysis.is_some() {
        let mut reinforced = (*raw).clone();
        reinforce_with_person_mask(&mut reinforced, analysis);
        return Arc::new(reinforced);
    }
    raw
}

pub(crate) fn sample_depth_at_uv(session: &crate::Session, uv_x: f64, uv_y: f64) -> f32 {
    let dm = if let Some(sha) = session.doc.source_sha256 {
        if let Some(hit) = cached_depth_for_sha(&session.doc.depth_map, sha) {
            let mut reinforced = (*hit).clone();
            reinforce_with_person_mask(&mut reinforced, session.doc.analysis.as_deref());
            Arc::new(reinforced)
        } else {
            if let Some(models_dir) = session.config.models_dir.as_deref() {
                if let Some(path) = resolve_depth_model_path(models_dir) {
                    if let Some(decoded) = session.doc.decoded.as_ref() {
                        let probe = build_depth_probe_rgb(
                            Some(session),
                            &[],
                            decoded.width,
                            decoded.height,
                        );
                        let expected_gen = session
                            .doc
                            .depth_generation
                            .load(std::sync::atomic::Ordering::Acquire);
                        spawn_async_depth_warmup(
                            Arc::clone(&session.doc.depth_map),
                            Arc::clone(&session.doc.depth_generation),
                            expected_gen,
                            sha,
                            path,
                            probe,
                            DepthWakeupHooks::from_session(session),
                        );
                    }
                }
            }
            Arc::new(fallback_depth_map(
                session.doc.analysis.as_deref(),
                256,
                256,
            ))
        }
    } else {
        Arc::new(fallback_depth_map(
            session.doc.analysis.as_deref(),
            256,
            256,
        ))
    };
    sample_depth_median(&dm, uv_x, uv_y)
}

pub(crate) fn sample_depth_median(dm: &DepthMap, uv_x: f64, uv_y: f64) -> f32 {
    let dw = dm.width.max(1) as i32;
    let dh = dm.height.max(1) as i32;
    let cx = ((uv_x.clamp(0.0, 1.0) as f32) * (dw - 1) as f32).round() as i32;
    let cy = ((uv_y.clamp(0.0, 1.0) as f32) * (dh - 1) as f32).round() as i32;
    let mut neighborhood = Vec::with_capacity(9);
    for dy in -1..=1 {
        let py = (cy + dy).clamp(0, dh - 1) as usize;
        for dx in -1..=1 {
            let px = (cx + dx).clamp(0, dw - 1) as usize;
            neighborhood.push(dm.values[py * dw as usize + px]);
        }
    }
    neighborhood.sort_by(|a, b| a.total_cmp(b));
    neighborhood[neighborhood.len() / 2].clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_lens_blur_overlay(
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    origin_x: u32,
    origin_y: u32,
    region_w: u32,
    region_h: u32,
    full_w: u32,
    full_h: u32,
    analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
    mapper: &crate::masks::OutputToSourceMapper,
    session: Option<&crate::Session>,
    allow_async_depth: bool,
) {
    if params.lens_blur_amount <= 0.1 || frame_w < 2 || frame_h < 2 {
        return;
    }
    let amount = (params.lens_blur_amount / 100.0).clamp(0.0, 1.0);
    let mut focus = params.lens_blur_focus.clamp(0.0, 1.0);
    let range = params.lens_blur_range.clamp(0.05, 0.5);
    let catseye = (params.lens_blur_catseye / 100.0).clamp(0.0, 1.0);

    let dm = acquire_depth_map(session, analysis, rgba, frame_w, frame_h, allow_async_depth);
    if (params.lens_blur_focus - 0.5).abs() < 1e-4 {
        if let Some(a) = analysis {
            if let Some(face) = a.context.faces.first() {
                let sw = a.source_width.max(1) as f32;
                let sh = a.source_height.max(1) as f32;
                let bbox_norm = [
                    face.bbox[0] / sw,
                    face.bbox[1] / sh,
                    face.bbox[2] / sw,
                    face.bbox[3] / sh,
                ];
                focus = dm.median_in_box(bbox_norm).clamp(0.15, 0.98);
            }
        }
    }
    // The cached depth, person mask and autofocus box are all in source
    // coordinates. Reproject only the small, reinforced map after autofocus.
    // Both gather implementations then sample the same full-canvas depth,
    // including when rendering a subregion or exporting a cropped image.
    let dm = if mapper.is_identity() {
        dm
    } else {
        let (width, height) = if params.crop.quarter_turns % 2 == 0 {
            (dm.width, dm.height)
        } else {
            (dm.height, dm.width)
        };
        let mut values = vec![0.; (width * height) as usize];
        values.par_chunks_mut(width as usize).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for (x, value) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / width as f32;
                let (su, sv) = mapper.map_output_norm(u, v);
                *value = sample_depth(&dm, su, sv);
            }
        });
        Arc::new(DepthMap { width, height, values })
    };
    let scale_x = frame_w as f32 / region_w.max(1) as f32;
    let max_radius_px = (full_w.max(full_h) as f32 * 0.022 * scale_x).clamp(2.0, 48.0);
    let region = [
        origin_x as f32 / full_w.max(1) as f32,
        origin_y as f32 / full_h.max(1) as f32,
        region_w as f32 / full_w.max(1) as f32,
        region_h as f32 / full_h.max(1) as f32,
    ];
    let controls = [amount, focus, range, catseye];
    let scale = [max_radius_px, full_w as f32, full_h as f32, 0.0];

    if let Some(engine) = session.and_then(|s| s.engine.as_deref()) {
        if engine
            .run_lens_blur_rgba8(
                rgba,
                frame_w,
                frame_h,
                dm.width,
                dm.height,
                &dm.values,
                controls,
                region,
                scale,
            )
            .is_ok()
        {
            return;
        }
    }

    // Parallel CPU Vogel golden-angle bokeh fallback (for headless / CPU tests).
    cpu_lens_blur(rgba, frame_w, frame_h, &dm, controls, region, max_radius_px);
}

#[inline]
fn srgb_u8_to_lin(c: u8) -> f32 {
    let v = f32::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_depth(dm: &DepthMap, u: f32, v: f32) -> f32 {
    let dw = dm.width as usize;
    let dh = dm.height as usize;
    let fx = (u * dw as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
    let fy = (v * dh as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(dw - 1);
    let y1 = (y0 + 1).min(dh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let top = dm.values[y0 * dw + x0] * (1.0 - tx) + dm.values[y0 * dw + x1] * tx;
    let bot = dm.values[y1 * dw + x0] * (1.0 - tx) + dm.values[y1 * dw + x1] * tx;
    (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0)
}

fn cpu_lens_blur(
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    dm: &DepthMap,
    controls: [f32; 4],
    region: [f32; 4],
    max_radius_px: f32,
) {
    let [amount, focus, range, catseye] = controls;
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    let src = rgba.to_vec();
    let coc = |d: f32| amount * smoothstep(range * 0.45, range + 0.28, (d - focus).abs()) * max_radius_px;

    let mut taps = [(0.0f32, 0.0f32, 0.0f32); 24];
    for (i, tap) in taps.iter_mut().enumerate() {
        let frac = ((i as f32 + 0.5) / 24.0).sqrt();
        let angle = i as f32 * 2.39996323;
        *tap = (frac, angle.cos(), angle.sin());
    }

    rgba.par_chunks_mut(fw * 4).enumerate().for_each(|(y, row)| {
        let v_tile = (y as f32 + 0.5) / fh as f32;
        let full_v = region[1] + v_tile * region[3];
        for x in 0..fw {
            let u_tile = (x as f32 + 0.5) / fw as f32;
            let full_u = region[0] + u_tile * region[2];
            let d_center = sample_depth(dm, full_u, full_v);
            let r_center = coc(d_center);
            if r_center <= 0.35 {
                continue;
            }
            let base_off = (y * fw + x) * 4;
            let mut acc = [
                srgb_u8_to_lin(src[base_off]),
                srgb_u8_to_lin(src[base_off + 1]),
                srgb_u8_to_lin(src[base_off + 2]),
            ];
            let mut w_sum = 1.0f32;
            let max_r = r_center.max(0.5);
            let rx = full_u - 0.5;
            let ry = full_v - 0.5;
            let rlen = rx.hypot(ry);
            let (rdir_x, rdir_y) = if rlen > 1e-4 { (rx / rlen, ry / rlen) } else { (0.0, 0.0) };
            let cat_clip = catseye * (rlen * std::f32::consts::SQRT_2).clamp(0.0, 1.0);

            for &(frac, dx, dy) in &taps {
                let proj = (dx * rdir_x + dy * rdir_y).abs();
                let cat_w = 1.0 - smoothstep(0.65 - 0.45 * cat_clip, 1.05 - 0.40 * cat_clip, frac * (0.55 + 0.45 * proj));
                if cat_clip > 0.05 && cat_w <= 1e-3 {
                    continue;
                }
                let qx = (x as f32 + dx * frac * max_r).round().clamp(0.0, (fw - 1) as f32) as usize;
                let qy = (y as f32 + dy * frac * max_r).round().clamp(0.0, (fh - 1) as f32) as usize;
                let qu = region[0] + ((qx as f32 + 0.5) / fw as f32) * region[2];
                let qv = region[1] + ((qy as f32 + 0.5) / fh as f32) * region[3];
                let d_tap = sample_depth(dm, qu, qv);
                let r_tap = coc(d_tap);
                // Match lens_blur.wgsl: larger depth means closer, and the
                // direction away from focus reverses for a defocused foreground.
                let away = if d_center > focus { d_tap - d_center } else { d_center - d_tap };
                let allow = smoothstep(-0.08, 0.04, away + 0.06);
                let tap_coc_match = (r_tap / (max_r * 0.45).max(0.5)).clamp(0.15, 1.0);
                let mut w = tap_coc_match * allow;
                if away > 0.04 {
                    w = w * (1.0 - 0.85) + 0.85;
                }
                if cat_clip > 0.05 {
                    w *= cat_w;
                }
                let qoff = (qy * fw + qx) * 4;
                acc[0] += srgb_u8_to_lin(src[qoff]) * w;
                acc[1] += srgb_u8_to_lin(src[qoff + 1]) * w;
                acc[2] += srgb_u8_to_lin(src[qoff + 2]) * w;
                w_sum += w;
            }
            let out_off = x * 4;
            for c in 0..3 {
                row[out_off + c] = linear_to_srgb_u8(acc[c] / w_sum.max(1e-6));
            }
        }
    });
}
