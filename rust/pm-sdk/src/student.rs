use super::*;
use pm_ai::student_endpoint::{SourceRgb, StudentEndpointModel, StudentPaths, StudentPreset};
use std::io::{Read, Seek, SeekFrom, Write};

#[path = "student_features.rs"]
mod features;
pub(crate) use features::{features_enabled, validate_feature_geometry};
const COUNT: usize = 8;
const PRESETS: [StudentPreset; COUNT] = [
    StudentPreset::Blemish,
    StudentPreset::Textured,
    StudentPreset::NeutralGray,
    StudentPreset::Flw,
    StudentPreset::FaceSkinUnify,
    StudentPreset::BodyHLSmooth,
    StudentPreset::BodyNeutralGray,
    StudentPreset::EyeHxs,
];
const FILES: [&str; COUNT] = [
    "blemish-v6-strength100-effectcrop128-3080.onnx",
    "textured-v4-strength100-10k-5090.onnx",
    "neutral_gray-v4-strength100-10k-5090.onnx",
    "../runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx",
    "face-skin-unify-v7-strength100-ffhq10k.onnx",
    "../runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx",
    "../runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx",
    "eye-hxs-v8-strength100-ffhq3k.onnx",
];
const CORE: u32 = 256;
// Keep pooling grids aligned and supply context beyond this fixed U-Net's receptive radius.
const HALO: u32 = 160;
const PREVIEW_EDGE: u32 = 1024;
pub(crate) const REGION_EDGE: u32 = 1536;

#[derive(Clone, Copy)]
pub(crate) enum View {
    Preview,
    Comparison,
    Full,
    Region {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}
impl View {
    fn slot(self) -> usize {
        match self {
            Self::Preview => 0,
            Self::Full => 1,
            Self::Region { .. } => 2,
            Self::Comparison => 3,
        }
    }
}
fn preview_extent(w: u32, h: u32) -> (u32, u32) {
    let scale = (PREVIEW_EDGE as f64 / w.max(h) as f64).min(1.0);
    (
        ((w as f64 * scale).floor() as u32).max(1),
        ((h as f64 * scale).floor() as u32).max(1),
    )
}

#[derive(Default)]
pub(crate) struct Students {
    models: [Option<StudentEndpointModel>; COUNT],
    caches: [Option<Cache>; 4],
}
struct Cache {
    key: String,
    base: Frame,
    stages: [Option<Stage>; COUNT],
    features: Option<features::Context>,
}
struct Stage {
    upstream: Vec<f32>,
    endpoint: Pixels,
    body_mask: Option<Pixels>,
}
// At most 32 MiB per map; larger maps spill without rounding.
const DELTA_MEMORY_BYTES: usize = 32 * 1024 * 1024;
enum Pixels {
    Memory(Vec<f32>),
    Disk { file: fs::File, len: usize },
}
impl Pixels {
    fn new(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .context("student delta extent overflow")?;
        if bytes <= DELTA_MEMORY_BYTES {
            return Ok(Self::Memory(vec![0.0; len]));
        }
        let file = tempfile::tempfile().context("create large student endpoint cache")?;
        file.set_len(bytes as u64)
            .context("allocate student endpoint cache")?;
        Ok(Self::Disk { file, len })
    }
    fn len(&self) -> usize {
        match self {
            Self::Memory(v) => v.len(),
            Self::Disk { len, .. } => *len,
        }
    }
    fn write(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "student delta write outside extent"
        );
        match self {
            Self::Memory(v) => v[offset..offset + values.len()].copy_from_slice(values),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                file.write_all(&bytes)
                    .context("write student endpoint cache")?;
            }
        }
        Ok(())
    }
    fn read(&mut self, offset: usize, values: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "student delta read outside extent"
        );
        match self {
            Self::Memory(v) => values.copy_from_slice(&v[offset..offset + values.len()]),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let mut bytes = vec![0; values.len() * 4];
                file.read_exact(&mut bytes)
                    .context("read student endpoint cache")?;
                for (v, b) in values.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(())
    }
}
pub(crate) fn degrees(p: &AdjustParams) -> [f32; COUNT] {
    [
        p.student_blemish,
        p.student_textured,
        p.student_neutral_gray,
        p.student_flw,
        p.student_face_skin_unify,
        p.student_body_hlsmooth,
        p.student_body_neutral_gray,
        p.student_eye_hxs,
    ]
}
pub(crate) fn enabled(p: &AdjustParams) -> bool {
    degrees(p).iter().any(|&d| d != 0.0)
}
fn without_students(recipe: &Recipe) -> Recipe {
    let mut base = recipe.clone();
    base.params.student_textured = 0.0;
    base.params.student_neutral_gray = 0.0;
    base.params.student_blemish = 0.0;
    base.params.student_flw = 0.0;
    base.params.student_face_skin_unify = 0.0;
    base.params.student_body_hlsmooth = 0.0;
    base.params.student_body_neutral_gray = 0.0;
    base.params.student_eye_hxs = 0.0;
    base
}
fn recipe_key(recipe: &Recipe) -> Result<String> {
    let base = without_students(recipe);
    let local: std::collections::BTreeMap<_, _> = base.local_curves.iter().collect();
    Ok(serde_json::to_string(&(
        base.params,
        base.curves,
        local,
        base.dcp_profile_path,
    ))?)
}
impl Students {
    pub(crate) fn clear(&mut self) {
        self.caches = std::array::from_fn(|_| None);
    }
}
impl Session {
    pub(crate) fn render_students(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
    ) -> Result<Frame> {
        let started = Instant::now();
        self.cancel.check()?;
        let path = self.current_path.as_ref().context("no photo loaded")?;
        if Some(source_stamp(path)?) != self.source_stamp {
            bail!("source changed since open; reopen before student retouch");
        }
        let dir = self.config.student_models_dir.clone();
        if enabled(params) && dir.is_none() {
            bail!("自训练模型未配置：请设置 studentModelsDir 或 PM_STUDENT_MODELS，指向 ml/exports");
        }
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(params)?;
        let feature_context = if features_enabled(params) {
            Some(features::Context::new(
                self.analysis.clone().context("新增模型需要人像蒙版分析")?,
                params,
                match view {
                    View::Preview | View::Comparison => preview_extent(full_w, full_h),
                    _ => (full_w, full_h),
                },
            )?)
        } else {
            None
        };
        let (mut x, mut y, mut width, mut height) = match view {
            View::Full => (0, 0, full_w, full_h),
            View::Preview | View::Comparison => {
                let (w, h) = preview_extent(full_w, full_h);
                (0, 0, w, h)
            }
            View::Region {
                x,
                y,
                width,
                height,
            } => {
                // Every enabled stage widens the dependency on surrounding pixels.
                let context =
                    HALO * degrees(params).iter().filter(|&&d| d != 0.0).count().max(1) as u32;
                let left = x.saturating_sub(context) / 16 * 16;
                let top = y.saturating_sub(context) / 16 * 16;
                (
                    left,
                    top,
                    (x + width + context).min(full_w) - left,
                    (y + height + context).min(full_h) - top,
                )
            }
        };
        if matches!(view, View::Region { .. }) {
            if let Some(context) = &feature_context {
                // Include complete ROIs so a zoomed view receives the same model context as export.
                let mut right = x + width;
                let mut bottom = y + height;
                for rect in context.rects(params) {
                    x = x.min(rect[0].saturating_sub(HALO * 3) / 16 * 16);
                    y = y.min(rect[1].saturating_sub(HALO * 3) / 16 * 16);
                    right = right.max((rect[2] + HALO * 3).min(full_w));
                    bottom = bottom.max((rect[3] + HALO * 3).min(full_h));
                }
                width = right - x;
                height = bottom - y;
            }
        }
        let slot = view.slot();
        let key = format!(
            "{}:{x}:{y}:{width}:{height}:{}",
            self.student_revision.load(Ordering::Acquire),
            recipe_key(recipe)?
        );
        if self.students.caches[slot].as_ref().map(|c| &c.key) != Some(&key) {
            self.students.caches[slot] = None;
            self.notify("render", "student-base", 0.1);
            let base = run_with_renderer_retry(self, params, |engine| match view {
                View::Full => engine.export_rgba(params),
                View::Preview | View::Comparison => engine.render_rgba(width, height, params),
                View::Region { .. } => render_base_region(engine, x, y, width, height, params),
            })?;
            self.cancel.check()?;
            self.students.caches[slot] = Some(Cache {
                key,
                base,
                stages: std::array::from_fn(|_| None),
                features: None,
            });
        }
        if let Some(mut context) = feature_context {
            context.origin = [x, y];
            self.students.caches[slot].as_mut().unwrap().features = Some(context);
        }
        let strengths = degrees(params);
        for (i, degree) in strengths.into_iter().enumerate() {
            if degree == 0.0
                || stage_matches(
                    &self.students.caches[slot].as_ref().unwrap().stages[i],
                    &strengths[..i],
                )
            {
                continue;
            }
            self.configure_ai_runtime()?;
            if self.students.models[i].is_none() {
                self.students.models[i] = Some(
                    StudentEndpointModel::new_accelerated(
                        PRESETS[i],
                        StudentPaths::from_model(dir.as_ref().unwrap().join(FILES[i])),
                    )
                    .with_context(|| format!("load self-trained {}", PRESETS[i].key()))?,
                );
            }
            self.notify("render", PRESETS[i].key(), 0.2 + i as f32 * 0.09);
            let cache = self.students.caches[slot].as_mut().unwrap();
            cache.stages[i] = None;
            let model = self.students.models[i].as_mut().unwrap();
            let (endpoint, body_mask) = if i >= 3 {
                features::endpoint(model, cache, i, &strengths, &self.cancel)?
            } else {
                (
                    match view {
                        View::Preview | View::Comparison => {
                            let source = stage_input(
                                &cache.base,
                                &mut cache.stages[..i],
                                &strengths[..i],
                                [0, 0, cache.base.width, cache.base.height],
                            )?;
                            Pixels::Memory(model.prepare(&source)?.endpoint().pixels().to_vec())
                        }
                        _ => tiled_endpoint(model, cache, i, &strengths, &self.cancel)?,
                    },
                    None,
                )
            };
            self.cancel.check()?;
            cache.stages[i] = Some(Stage {
                upstream: strengths[..i].to_vec(),
                endpoint,
                body_mask,
            });
        }
        let cache = self.students.caches[slot].as_mut().unwrap();
        let rgba = compose(&cache.base.rgba, &mut cache.stages, strengths)?;
        let frame = Frame {
            width: cache.base.width,
            height: cache.base.height,
            rgba,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        };
        Ok(match view {
            View::Region {
                x: ox,
                y: oy,
                width: w,
                height: h,
            } => crop_frame(&frame, ox - x, oy - y, w, h),
            _ => frame,
        })
    }
}

fn render_base_region(
    engine: &ProductHalideEngine,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if pm_render_contract::RenderExtent::preview(width, height).is_ok() {
        return engine.render_region_rgba(x, y, width, height, params);
    }
    let mut rgba = vec![0; width as usize * height as usize * 4];
    let mut gpu_ms = 0.0;
    for top in (0..height).step_by(1024) {
        for left in (0..width).step_by(1024) {
            let tile = engine.render_region_rgba(
                x + left,
                y + top,
                (width - left).min(1024),
                (height - top).min(1024),
                params,
            )?;
            gpu_ms += tile.gpu_ms;
            for row in 0..tile.height {
                let to = ((top + row) as usize * width as usize + left as usize) * 4;
                let from = row as usize * tile.width as usize * 4;
                rgba[to..to + tile.width as usize * 4]
                    .copy_from_slice(&tile.rgba[from..from + tile.width as usize * 4]);
            }
        }
    }
    Ok(Frame {
        width,
        height,
        rgba,
        gpu_ms,
        mip: 0,
    })
}
fn stage_matches(stage: &Option<Stage>, upstream: &[f32]) -> bool {
    stage.as_ref().is_some_and(|s| s.upstream == upstream)
}
fn mix_stage(source: &mut [f32], endpoint: &[f32], degree: f32) {
    for (s, &e) in source.iter_mut().zip(endpoint) {
        *s = if degree == 100.0 {
            e
        } else {
            (*s + (e - *s) * (degree / 100.0)).clamp(0.0, 1.0)
        };
    }
}
fn apply_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    let mut endpoint = vec![0.0; source.len()];
    for (i, degree) in strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid student degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = stages[i]
            .as_mut()
            .context("missing student stage endpoint")?;
        anyhow::ensure!(
            stage.upstream == strengths[..i],
            "stale downstream student endpoint"
        );
        stage.endpoint.read(offset, &mut endpoint)?;
        if let Some(mask) = &mut stage.body_mask {
            let mut values = vec![0.0; source.len() / 3];
            mask.read(offset / 3, &mut values)?;
            for ((s, e), m) in source
                .chunks_exact_mut(3)
                .zip(endpoint.chunks_exact(3))
                .zip(values)
            {
                let denominator = (2.0 * m).clamp(0.0, 1.0);
                if denominator > 0.0 {
                    let ratio = (2.0 * m * degree / 100.0).clamp(0.0, 1.0) / denominator;
                    for c in 0..3 {
                        s[c] = (s[c] + (e[c] - s[c]) * ratio).clamp(0.0, 1.0);
                    }
                }
            }
        } else {
            mix_stage(source, &endpoint, degree);
        }
    }
    Ok(())
}
fn stage_input(
    base: &Frame,
    stages: &mut [Option<Stage>],
    strengths: &[f32],
    rect: [u32; 4],
) -> Result<SourceRgb> {
    let [left, top, right, bottom] = rect;
    let w = (right - left) as usize;
    let mut rgb = Vec::with_capacity(w * (bottom - top) as usize * 3);
    for y in top..bottom {
        let start = (y as usize * base.width as usize + left as usize) * 4;
        let mut row: Vec<f32> = base.rgba[start..start + w * 4]
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_stages(
            &mut row,
            stages,
            strengths,
            (y as usize * base.width as usize + left as usize) * 3,
        )?;
        rgb.extend(row);
    }
    SourceRgb::new(w, (bottom - top) as usize, rgb)
}
fn tiled_endpoint(
    model: &mut StudentEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    cancel: &CancellationToken,
) -> Result<Pixels> {
    let (width, height) = (cache.base.width, cache.base.height);
    let n = (width as usize)
        .checked_mul(height as usize)
        .context("student extent overflow")?;
    anyhow::ensure!(
        cache.base.rgba.len() == n * 4,
        "student frame extent mismatch"
    );
    let mut pixels = Pixels::new(n * 3)?;
    for y in (0..height).step_by(CORE as usize) {
        for x in (0..width).step_by(CORE as usize) {
            cancel.check()?;
            let rect @ [left, top, right, _] = tile_bounds(width, height, x, y);
            let source = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &strengths[..stage],
                rect,
            )?;
            let prepared = model.prepare(&source)?;
            let endpoint = prepared.endpoint().pixels();
            let tile_width = (right - left) as usize;
            for py in y..(y + CORE).min(height) {
                let from = ((py - top) as usize * tile_width + (x - left) as usize) * 3;
                let len = (x + CORE).min(width) as usize - x as usize;
                pixels.write(
                    (py as usize * width as usize + x as usize) * 3,
                    &endpoint[from..from + len * 3],
                )?;
            }
        }
    }
    Ok(pixels)
}
fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
}
fn compose<const N: usize>(
    base: &[u8],
    stages: &mut [Option<Stage>; N],
    strengths: [f32; N],
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid student RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    for (chunk_index, chunk) in out.chunks_mut(4096 * 4).enumerate() {
        let mut rgb: Vec<f32> = chunk
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_stages(&mut rgb, stages, &strengths, chunk_index * 4096 * 3)?;
        for (i, pixel) in chunk.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(out)
}
pub(crate) fn full_preview(w: u32, h: u32, options: PreviewOptions) -> bool {
    (options.max_width == 0 && options.max_height == 0)
        || (options.max_width >= w && options.max_height >= h)
}
pub(crate) fn fit_frame(frame: Frame, options: PreviewOptions) -> Frame {
    let cap_w = if options.max_width == 0 {
        pm_render_contract::MAX_PREVIEW_WIDTH
    } else {
        options.max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
    };
    let cap_h = if options.max_height == 0 {
        pm_render_contract::MAX_PREVIEW_HEIGHT
    } else {
        options
            .max_height
            .min(pm_render_contract::MAX_PREVIEW_HEIGHT)
    };
    if full_preview(frame.width, frame.height, options) {
        return frame;
    }
    let mut scale = (cap_w as f64 / frame.width as f64)
        .min(cap_h as f64 / frame.height as f64)
        .min(1.0);
    let pixels = frame.width as f64 * frame.height as f64 * scale * scale;
    if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
        scale *= (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
    }
    let (w, h) = (
        ((frame.width as f64 * scale).floor() as u32).max(1),
        ((frame.height as f64 * scale).floor() as u32).max(1),
    );
    if (w, h) == (frame.width, frame.height) {
        return frame;
    }
    let input = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
        .expect("validated renderer frame");
    Frame {
        width: w,
        height: h,
        rgba: image::imageops::resize(&input, w, h, image::imageops::FilterType::Triangle)
            .into_raw(),
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}
pub(crate) fn crop_frame(frame: &Frame, x: u32, y: u32, w: u32, h: u32) -> Frame {
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for row in y..y + h {
        let start = (row as usize * frame.width as usize + x as usize) * 4;
        rgba.extend_from_slice(&frame.rgba[start..start + w as usize * 4]);
    }
    Frame {
        width: w,
        height: h,
        rgba,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cascade_uses_previous_mixed_result_and_preserves_alpha() {
        let base = vec![100, 120, 140, 17, 10, 20, 30, 255];
        let a = [120, 110, 140, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let b = [90, 115, 150, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let mut stages = [
            Some(Stage {
                upstream: vec![],
                endpoint: Pixels::Memory(a),
                body_mask: None,
            }),
            Some(Stage {
                upstream: vec![50.0],
                endpoint: Pixels::Memory(b),
                body_mask: None,
            }),
            None,
        ];
        assert_eq!(compose(&base, &mut stages, [0.0; 3]).unwrap(), base);
        assert_eq!(
            compose(&base, &mut stages, [50.0, 100.0, 0.0]).unwrap(),
            vec![90, 115, 150, 17, 10, 20, 30, 255]
        );
        let frame = Frame {
            width: 2,
            height: 1,
            rgba: base.clone(),
            gpu_ms: 0.0,
            mip: 0,
        };
        let input = stage_input(&frame, &mut stages[..1], &[50.0], [0, 0, 2, 1]).unwrap();
        assert!((input.pixels()[0] - 110.0 / 255.0).abs() < 1e-7);
        assert!((input.pixels()[1] - 115.0 / 255.0).abs() < 1e-7);
        assert!(compose(&base, &mut stages, [25.0, 100.0, 0.0])
            .unwrap_err()
            .to_string()
            .contains("stale downstream"));
        assert!(compose(&base, &mut stages, [0.0, 0.0, 1.0]).is_err());
        assert!(compose(&base, &mut stages, [f32::NAN, 0.0, 0.0]).is_err());
    }
    #[test]
    fn stage_cache_tracks_only_earlier_strengths() {
        let first = Some(Stage {
            upstream: vec![],
            endpoint: Pixels::Memory(vec![0.5; 3]),
            body_mask: None,
        });
        let last = Some(Stage {
            upstream: vec![30.0, 40.0],
            endpoint: Pixels::Memory(vec![0.5; 3]),
            body_mask: None,
        });
        assert!(stage_matches(&first, &[]));
        assert!(stage_matches(&last, &[30.0, 40.0]));
        assert!(!stage_matches(&last, &[30.0, 41.0]));
        let params = AdjustParams {
            student_blemish: 30.0,
            student_textured: 40.0,
            student_neutral_gray: 50.0,
            ..AdjustParams::default()
        };
        assert_eq!(
            degrees(&params),
            [30.0, 40.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            PRESETS,
            [
                StudentPreset::Blemish,
                StudentPreset::Textured,
                StudentPreset::NeutralGray,
                StudentPreset::Flw,
                StudentPreset::FaceSkinUnify,
                StudentPreset::BodyHLSmooth,
                StudentPreset::BodyNeutralGray,
                StudentPreset::EyeHxs,
            ]
        );
    }
    #[test]
    fn large_endpoint_cache_spills_and_reads_without_precision_loss() {
        let mut disk = Pixels::new(DELTA_MEMORY_BYTES / 4 + 1).unwrap();
        assert!(matches!(disk, Pixels::Disk { .. }));
        let expected = [0.12345679, -0.0000001, 0.0, 1.0];
        disk.write(123, &expected).unwrap();
        let mut actual = [0.0; 4];
        disk.read(123, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(disk.read(disk.len(), &mut actual).is_err());
        assert!(disk.write(disk.len(), &expected).is_err());
    }
    #[test]
    fn preview_work_is_bounded_and_independent_of_the_viewport() {
        assert_eq!(preview_extent(8000, 12000), (682, 1024));
        assert_eq!(preview_extent(577, 529), (577, 529));
        assert_ne!(View::Preview.slot(), View::Full.slot());
        assert_ne!(View::Preview.slot(), View::Comparison.slot());
        assert_ne!(
            View::Preview.slot(),
            View::Region {
                x: 0,
                y: 0,
                width: 1,
                height: 1
            }
            .slot()
        );
    }
    #[test]
    fn full_requests_keep_the_same_extent_above_preview_caps() {
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 6000,
                max_height: 4000,
                neutral_compare: false
            }
        ));
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 0,
                max_height: 0,
                neutral_compare: false
            }
        ));
        assert!(!full_preview(6000, 4000, PreviewOptions::default()));
    }
    #[test]
    fn recipe_key_sorts_local_curve_records_across_requests() {
        let mut a = Recipe::default();
        let mut b = Recipe::default();
        a.local_curves.insert(0, a.curves.clone());
        a.local_curves.insert(2, a.curves.clone());
        b.local_curves.insert(2, b.curves.clone());
        b.local_curves.insert(0, b.curves.clone());
        assert_eq!(recipe_key(&a).unwrap(), recipe_key(&b).unwrap());
        b.local_curves.get_mut(&2).unwrap()[0][1].1 = 0.7;
        assert_ne!(recipe_key(&a).unwrap(), recipe_key(&b).unwrap());
    }
    #[test]
    fn recipe_cache_ignores_student_strength_but_tracks_upstream_edits() {
        let a = Recipe::default();
        let mut b = a.clone();
        b.params.student_blemish = 100.0;
        assert_eq!(
            serde_json::to_string(&without_students(&a)).unwrap(),
            serde_json::to_string(&without_students(&b)).unwrap()
        );
        b.params.exposure = 1.0;
        assert_ne!(
            serde_json::to_string(&without_students(&a)).unwrap(),
            serde_json::to_string(&without_students(&b)).unwrap()
        );
    }
    #[test]
    fn tiles_keep_global_pooling_grid_and_outer_image_edges() {
        for (w, h) in [(1, 1), (513, 529), (1151, 1739)] {
            for y in (0..h).step_by(CORE as usize) {
                for x in (0..w).step_by(CORE as usize) {
                    let [l, t, r, b] = tile_bounds(w, h, x, y);
                    assert_eq!(l % 16, 0);
                    assert_eq!(t % 16, 0);
                    assert!(l <= x && t <= y && r >= (x + CORE).min(w) && b >= (y + CORE).min(h));
                    assert!(r - l <= CORE + 2 * HALO && b - t <= CORE + 2 * HALO);
                }
            }
        }
    }
    #[test]
    fn region_and_fit_use_completed_frame_without_another_model_pass() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: (0..16).collect(),
            gpu_ms: 0.0,
            mip: 0,
        };
        assert_eq!(
            crop_frame(&frame, 1, 0, 1, 2).rgba,
            vec![4, 5, 6, 7, 12, 13, 14, 15]
        );
        let small = fit_frame(
            frame,
            PreviewOptions {
                max_width: 1,
                max_height: 1,
                neutral_compare: false,
            },
        );
        assert_eq!((small.width, small.height, small.rgba.len()), (1, 1, 4));
    }
}
