use super::*;
use anyhow::Context as _;
use pm_ai::{analyzer::PhotoAnalysis, student_endpoint::SourceMask};
use pm_engine::crop::{CropFrame, SourceSize};

pub(crate) fn features_enabled(p: &AdjustParams) -> bool {
    degrees(p)[3..].iter().any(|&d| d != 0.0)
}
pub(crate) fn validate_feature_geometry(p: &AdjustParams) -> Result<()> {
    let active: Vec<_> = [
        ("faceSlim", p.face_slim),
        ("faceSmall", p.face_small),
        ("vFace", p.v_face),
        ("chinLen", p.chin_len),
        ("chinSharp", p.chin_sharp),
        ("eyeSize", p.eye_size),
        ("eyeDist", p.eye_dist),
        ("noseSize", p.nose_size),
        ("mouthSize", p.mouth_size),
        ("mouthWidth", p.mouth_width),
        ("bodySlim", p.body_slim),
        ("longLegs", p.long_legs),
    ]
    .into_iter()
    .filter(|(_, v)| *v != 0.0)
    .map(|(key, _)| key)
    .collect();
    anyhow::ensure!(
        active.is_empty(),
        "新增局部自训练模型暂不支持非线性变形，请先归零：{}",
        active.join(", ")
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Roi {
    rect: [u32; 4],
    slot: usize,
    semantic: usize,
    iris: bool,
}
pub(super) struct Context {
    analysis: Arc<PhotoAnalysis>,
    crop: CropFrame,
    canvas: (u32, u32),
    pub(super) origin: [u32; 2],
    heads: Vec<Roi>,
    bodies: Vec<Roi>,
    eyes: Vec<Roi>,
}
impl Context {
    pub(super) fn new(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        validate_feature_geometry(p)?;
        let expected = analysis.proxy_width as usize * analysis.proxy_height as usize * 68;
        anyhow::ensure!(
            expected > 0
                && analysis
                    .local_tone_bank
                    .as_ref()
                    .is_some_and(|b| b.len() == expected),
            "新增局部模型需要有效的人像语义蒙版，请重新执行AI分析"
        );
        let crop = p
            .crop
            .frame(SourceSize {
                width: analysis.source_width,
                height: analysis.source_height,
            })
            .map_err(|e| anyhow!(e))?;
        let mut context = Self {
            analysis,
            crop,
            canvas,
            origin: [0, 0],
            heads: vec![],
            bodies: vec![],
            eyes: vec![],
        };
        for slot in 0..4 {
            let face_id = context.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
            if p.active_face >= 0.0 && face_id != p.active_face as i32 {
                continue;
            }
            if let Some(rect) = context.semantic_bounds(slot, 3, 1.4) {
                context.heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                });
            }
            if let Some(rect) = context.semantic_bounds(slot, 4, 1.1) {
                context.bodies.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                });
            }
            if let Some(regions) = usize::try_from(face_id)
                .ok()
                .and_then(|id| context.analysis.context.faces.get(id))
                .and_then(|f| f.regions)
            {
                for [cx, cy, radius] in [regions.eye_l, regions.eye_r] {
                    if radius <= 0.0 {
                        continue;
                    }
                    // The current 106-landmark eye regions replace training's 68-point eye crop.
                    let r = radius as f64 * 2.0;
                    if let Some(rect) = context.project(
                        [
                            cx as f64 + 0.5 - r,
                            cy as f64 + 0.5 - r,
                            cx as f64 + 0.5 + r,
                            cy as f64 + 0.5 + r,
                        ],
                        1.0,
                    ) {
                        context.eyes.push(Roi {
                            rect,
                            slot,
                            semantic: 15,
                            iris: true,
                        });
                    }
                }
            }
        }
        Ok(context)
    }
    pub(super) fn rects(&self, p: &AdjustParams) -> Vec<[u32; 4]> {
        (3..COUNT)
            .filter(|&i| degrees(p)[i] != 0.0)
            .flat_map(|i| self.rois(i).iter().map(|roi| roi.rect))
            .collect()
    }
    fn rois(&self, stage: usize) -> &[Roi] {
        match stage {
            3 | 4 => &self.heads,
            5 | 6 => &self.bodies,
            7 => &self.eyes,
            _ => &[],
        }
    }
    fn semantic_bounds(&self, slot: usize, semantic: usize, expansion: f64) -> Option<[u32; 4]> {
        let a = &self.analysis;
        let bank = a.local_tone_bank.as_deref()?;
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                if bank[(y * w + x) * 68 + slot * 17 + semantic] > 12 {
                    l = l.min(x);
                    t = t.min(y);
                    r = r.max(x + 1);
                    b = b.max(y + 1);
                }
            }
        }
        if r <= l || b <= t {
            return None;
        }
        self.project(
            [
                l as f64 * a.source_width as f64 / w as f64,
                t as f64 * a.source_height as f64 / h as f64,
                r as f64 * a.source_width as f64 / w as f64,
                b as f64 * a.source_height as f64 / h as f64,
            ],
            expansion,
        )
    }
    fn project(&self, source: [f64; 4], expansion: f64) -> Option<[u32; 4]> {
        let [l, t, r, b] = source;
        let corners = [[l, t], [r, t], [l, b], [r, b]].map(|xy| self.crop.source_to_output(xy));
        let left = corners
            .iter()
            .map(|p| p[0] * self.canvas.0 as f64)
            .fold(f64::INFINITY, f64::min);
        let right = corners
            .iter()
            .map(|p| p[0] * self.canvas.0 as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let top = corners
            .iter()
            .map(|p| p[1] * self.canvas.1 as f64)
            .fold(f64::INFINITY, f64::min);
        let bottom = corners
            .iter()
            .map(|p| p[1] * self.canvas.1 as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let half = (right - left).max(bottom - top) * expansion * 0.5;
        let (cx, cy) = ((left + right) * 0.5, (top + bottom) * 0.5);
        let rect = [
            (cx - half).floor().clamp(0.0, self.canvas.0 as f64) as u32,
            (cy - half).floor().clamp(0.0, self.canvas.1 as f64) as u32,
            (cx + half).ceil().clamp(0.0, self.canvas.0 as f64) as u32,
            (cy + half).ceil().clamp(0.0, self.canvas.1 as f64) as u32,
        ];
        (rect[2] > rect[0] && rect[3] > rect[1]).then_some(rect)
    }
    // x/y are output pixel indices in the full canvas, including region origin.
    fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.crop.output_to_source([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ]);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let bank = a.local_tone_bank.as_deref().unwrap();
        bilinear(
            mx,
            my,
            a.proxy_width as usize,
            a.proxy_height as usize,
            |x, y| {
                bank[(y * a.proxy_width as usize + x) * 68 + slot * 17 + semantic] as f32 / 255.0
            },
        )
    }
    fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
        let m = self.mask(x, y, roi.slot, roi.semantic);
        if (roi.iris && self.mask(x, y, roi.slot, 16) > 0.0)
            || (roi.semantic == 4 && self.mask(x, y, roi.slot, 12) > 0.0)
        {
            0.0
        } else {
            m
        }
    }
}
fn bilinear(x: f64, y: f64, w: usize, h: usize, sample: impl Fn(usize, usize) -> f32) -> f32 {
    let (x, y) = (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64));
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let top = sample(ix, iy) * (1.0 - tx) + sample((ix + 1).min(w - 1), iy) * tx;
    let bottom = sample(ix, (iy + 1).min(h - 1)) * (1.0 - tx)
        + sample((ix + 1).min(w - 1), (iy + 1).min(h - 1)) * tx;
    top * (1.0 - ty) + bottom * ty
}
// Resample the float cascade using two source rows, even for a very large native ROI.
fn resized_source(
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    rect: [u32; 4],
    edge: usize,
) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    let width = (r - l) as usize;
    let mut pixels = Vec::with_capacity(edge * edge * 3);
    for y in 0..edge {
        let fy =
            ((y as f64 + 0.5) * (b - t) as f64 / edge as f64 - 0.5).clamp(0.0, (b - t - 1) as f64);
        let iy = fy.floor() as u32;
        let rows = stage_input(
            &cache.base,
            &mut cache.stages[..stage],
            &strengths[..stage],
            [l, t + iy, r, (t + iy + 2).min(b)],
        )?;
        let row_height = rows.height();
        for x in 0..edge {
            let fx = (x as f64 + 0.5) * width as f64 / edge as f64 - 0.5;
            for c in 0..3 {
                pixels.push(bilinear(fx, fy - iy as f64, width, row_height, |px, py| {
                    rows.pixels()[(py * width + px) * 3 + c]
                }));
            }
        }
    }
    SourceRgb::new(edge, edge, pixels)
}

pub(super) fn endpoint(
    model: &mut StudentEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    cancel: &CancellationToken,
) -> Result<(Pixels, Option<Pixels>)> {
    let (w, h) = (cache.base.width, cache.base.height);
    let n = w as usize * h as usize;
    let mut result = Pixels::new(n * 3)?;
    let mut body_mask = if stage == 6 {
        Some(Pixels::new(n)?)
    } else {
        None
    };
    for y in 0..h {
        cancel.check()?;
        let input = stage_input(
            &cache.base,
            &mut cache.stages[..stage],
            &strengths[..stage],
            [0, y, w, y + 1],
        )?;
        result.write(y as usize * w as usize * 3, input.pixels())?;
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let rois = context.rois(stage).to_vec();
    let origin = context.origin;
    let edge = if stage == 7 { 256 } else { 512 };
    for roi in rois {
        cancel.check()?;
        let rect = [
            roi.rect[0].saturating_sub(origin[0]),
            roi.rect[1].saturating_sub(origin[1]),
            roi.rect[2].saturating_sub(origin[0]).min(w),
            roi.rect[3].saturating_sub(origin[1]).min(h),
        ];
        let [l, t, r, b] = rect;
        if r <= l || b <= t {
            continue;
        }
        let input = resized_source(cache, stage, strengths, rect, edge)?;
        let context = cache.features.as_ref().unwrap();
        let mut mask = Vec::with_capacity(edge * edge);
        let mut preserved = Vec::with_capacity(edge * edge);
        for y in 0..edge {
            for x in 0..edge {
                let px =
                    (l + origin[0]) as f64 + (x as f64 + 0.5) * (r - l) as f64 / edge as f64 - 0.5;
                let py =
                    (t + origin[1]) as f64 + (y as f64 + 0.5) * (b - t) as f64 / edge as f64 - 0.5;
                mask.push(context.allowed(px, py, roi));
                preserved.push(if roi.iris {
                    context.mask(px, py, roi.slot, 16)
                } else {
                    0.0
                });
            }
        }
        if mask.iter().all(|&m| m == 0.0) {
            continue;
        }
        let mask = SourceMask::new(edge, edge, mask)?;
        let preserved = SourceMask::new(edge, edge, preserved)?;
        let prepared = model.prepare_masked(&input, &mask, roi.iris.then_some(&preserved))?;
        let delta: Vec<f32> = prepared
            .endpoint()
            .pixels()
            .iter()
            .zip(input.pixels())
            .map(|(e, s)| e - s)
            .collect();
        for y in t..b {
            cancel.check()?;
            let input_row = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &strengths[..stage],
                [l, y, r, y + 1],
            )?;
            let mut row = vec![0.0; (r - l) as usize * 3];
            let offset = (y as usize * w as usize + l as usize) * 3;
            result.read(offset, &mut row)?;
            let mut mask_row = vec![0.0; (r - l) as usize];
            if let Some(m) = &mut body_mask {
                m.read(offset / 3, &mut mask_row)?;
            }
            for x in l..r {
                let context = cache.features.as_ref().unwrap();
                if context.allowed((x + origin[0]) as f64, (y + origin[1]) as f64, roi) == 0.0 {
                    continue;
                }
                let mx = (x - l) as usize;
                let fx = (x - l) as f64 * edge as f64 / (r - l) as f64
                    + (0.5 * edge as f64 / (r - l) as f64)
                    - 0.5;
                let fy = (y - t) as f64 * edge as f64 / (b - t) as f64
                    + (0.5 * edge as f64 / (b - t) as f64)
                    - 0.5;
                for c in 0..3 {
                    let d = bilinear(fx, fy, edge, edge, |px, py| delta[(py * edge + px) * 3 + c]);
                    row[mx * 3 + c] = (input_row.pixels()[mx * 3 + c] + d).clamp(0.0, 1.0);
                }
                mask_row[mx] = bilinear(fx, fy, edge, edge, |px, py| mask.pixels()[py * edge + px]);
            }
            result.write(offset, &row)?;
            if let Some(m) = &mut body_mask {
                m.write(offset / 3, &mask_row)?;
            }
        }
    }
    Ok((result, body_mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn analysis(w: u32, h: u32) -> Arc<PhotoAnalysis> {
        let mut bank = vec![0; w as usize * h as usize * 68];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &mut bank[(y * w as usize + x) * 68..][..68];
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 8
                    && y < h as usize / 2
                {
                    p[3] = 220;
                    p[12] = 255;
                }
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 2
                    && y < 7 * h as usize / 8
                {
                    p[4] = 190;
                }
                for cx in [w as usize * 3 / 8, w as usize * 5 / 8] {
                    if x.abs_diff(cx) < w as usize / 20
                        && y.abs_diff(h as usize / 3) < h as usize / 40
                    {
                        p[15] = 255;
                    }
                    if x.abs_diff(cx) < w as usize / 80
                        && y.abs_diff(h as usize / 3) < h as usize / 60
                    {
                        p[16] = 255;
                    }
                }
            }
        }
        let face = pm_ai::Face {
            bbox: [
                w as f32 / 4.0,
                h as f32 / 8.0,
                3.0 * w as f32 / 4.0,
                h as f32 / 2.0,
            ],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: vec![],
            skin_tone: [0.5; 3],
            person_id: None,
            instance_id: None,
            regions: Some(pm_ai::FaceRegions {
                eye_l: [w as f32 * 3.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                eye_r: [w as f32 * 5.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                mouth: [0.0; 4],
            }),
        };
        Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: vec![face],
                ..Default::default()
            },
            source_width: w,
            source_height: h,
            proxy_width: w,
            proxy_height: h,
            person_count: 1,
            local_tone_bank: Some(bank),
            face_mask_rgba: None,
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
        })
    }
    #[test]
    fn masks_follow_crop_rotation_flip_and_preserve_iris() -> Result<()> {
        let a = analysis(96, 128);
        let mut p = AdjustParams::default();
        for turn in 0..4 {
            p.crop.quarter_turns = turn;
            for flip in [false, true] {
                p.crop.flip_h = flip;
                let c = Context::new(a.clone(), &p, (384, 512))?;
                let point = c.crop.source_to_output([36.5, 43.5]);
                let (x, y) = (point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5);
                assert!(c.mask(x, y, 0, 15) > 0.0);
                let roi = Roi {
                    rect: [0, 0, 384, 512],
                    slot: 0,
                    semantic: 15,
                    iris: true,
                };
                assert_eq!(c.allowed(x, y, roi), 0.0);
                let point = c.crop.source_to_output([28.5, 90.5]);
                assert!(c.mask(point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5, 0, 4) > 0.0);
            }
        }
        p.active_face = 1.0;
        let c = Context::new(a, &p, (384, 512))?;
        assert!(c.heads.is_empty() && c.eyes.is_empty() && c.bodies.is_empty());
        Ok(())
    }
    #[test]
    #[ignore = "requires local student models, CPU worker and GPU ORT"]
    fn actual_features_sdk_preview_region_export_and_cache() -> Result<()> {
        let output = PathBuf::from(std::env::var("PM_FEATURE_SDK_OUTPUT")?);
        fs::create_dir_all(&output)?;
        let (w, h) = (384, 288);
        let input = image::imageops::resize(
            &image::open(std::env::var("PM_STUDENT_TEST_IMAGE")?)?.to_rgb8(),
            w,
            h,
            image::imageops::FilterType::Triangle,
        );
        let path = output.join("input.png");
        input.save(&path)?;
        let mut config = SdkConfig::from_environment();
        config.backend = Backend::Cpu;
        config.cache_dir = None;
        let mut session = Session::new(config)?;
        session.open(&path)?;
        let a = analysis(w, h);
        install_analysis(&mut session, a.clone())?;
        let full = PreviewOptions {
            max_width: 0,
            max_height: 0,
            neutral_compare: false,
        };
        let base = session.render_preview(&Recipe::default(), full)?;
        let mut results = vec![];
        for i in 3..COUNT {
            let mut recipe = Recipe::default();
            match i {
                3 => recipe.params.student_flw = 100.0,
                4 => recipe.params.student_face_skin_unify = 100.0,
                5 => recipe.params.student_body_hlsmooth = 100.0,
                6 => recipe.params.student_body_neutral_gray = 100.0,
                _ => recipe.params.student_eye_hxs = 100.0,
            };
            let start = Instant::now();
            let frame = session.render_preview(&recipe, full)?;
            let cold = start.elapsed().as_secs_f64() * 1000.0;
            let c = Context::new(a.clone(), &recipe.params, (w, h))?;
            let mut changed = 0;
            for y in 0..h {
                for x in 0..w {
                    let offset = (y * w + x) as usize * 4;
                    let allowed = c.rois(i).iter().any(|r| {
                        x >= r.rect[0]
                            && x < r.rect[2]
                            && y >= r.rect[1]
                            && y < r.rect[3]
                            && c.allowed(x as f64, y as f64, *r) > 0.0
                    });
                    if !allowed {
                        assert_eq!(
                            &frame.rgba[offset..offset + 4],
                            &base.rgba[offset..offset + 4],
                            "protected pixel {i}:{x},{y}"
                        );
                    }
                    if frame.rgba[offset..offset + 3] != base.rgba[offset..offset + 3] {
                        changed += 1;
                    }
                }
            }
            if i != 7 {
                assert!(changed > 0, "model {} made no change", PRESETS[i].key());
            }
            let model = session.students.models[i].as_ref().unwrap();
            assert_eq!(
                model.execution_provider(),
                Some(pm_ai::student_endpoint::StudentExecutionProvider::Cuda)
            );
            let start = Instant::now();
            let repeat = session.render_preview(&recipe, full)?;
            assert_eq!(repeat.rgba, frame.rgba);
            let warm = start.elapsed().as_secs_f64() * 1000.0;
            let region = session.render_region(&recipe, 90, 60, 170, 130, false)?;
            assert_eq!(
                region.rgba,
                crop_frame(
                    &Frame {
                        width: w,
                        height: h,
                        rgba: frame.rgba.clone(),
                        gpu_ms: 0.0,
                        mip: 0
                    },
                    90,
                    60,
                    170,
                    130
                )
                .rgba
            );
            let exported = output.join(format!("{}.png", PRESETS[i].key()));
            session.export(
                &recipe,
                ExportOptions {
                    path: exported.clone(),
                    format: "png".into(),
                    quality: 100,
                },
            )?;
            assert_eq!(image::open(exported)?.to_rgba8().into_raw(), frame.rgba);
            results.push(serde_json::json!({"preset":PRESETS[i].key(),"cold_ms":cold,"cached_ms":warm,"changed_pixels":changed,"provider":"Cuda","protected_exact":true,"region_export_exact":true}));
        }
        let mut cascade = Recipe::default();
        cascade.params.student_blemish = 30.0;
        cascade.params.student_textured = 40.0;
        cascade.params.student_neutral_gray = 50.0;
        cascade.params.student_flw = 60.0;
        cascade.params.student_face_skin_unify = 70.0;
        cascade.params.student_body_hlsmooth = 80.0;
        cascade.params.student_body_neutral_gray = 90.0;
        cascade.params.student_eye_hxs = 100.0;
        let all = session.render_preview(&cascade, full)?;
        for (i, stage) in session.students.caches[1]
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .enumerate()
        {
            assert!(stage_matches(stage, &degrees(&cascade.params)[..i]));
        }
        cascade.params.student_eye_hxs = 50.0;
        let strength_changed = session.render_preview(&cascade, full)?;
        assert_eq!((strength_changed.width, strength_changed.height), (w, h));
        let original = session.render_preview(
            &cascade,
            PreviewOptions {
                neutral_compare: true,
                ..full
            },
        )?;
        assert_eq!(original.rgba, base.rgba);
        let mut rotated = cascade.clone();
        rotated.params.crop.quarter_turns = 1;
        let rotated_frame = session.render_preview(&rotated, full)?;
        let rotated_region = session.render_region(&rotated, 50, 80, 130, 170, false)?;
        assert_eq!(
            rotated_region.rgba,
            crop_frame(
                &Frame {
                    width: rotated_frame.width,
                    height: rotated_frame.height,
                    rgba: rotated_frame.rgba,
                    gpu_ms: 0.0,
                    mip: 0
                },
                50,
                80,
                130,
                170
            )
            .rgba
        );
        image::save_buffer(
            output.join("cascade.png"),
            &all.rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )?;
        fs::write(
            output.join("results.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"models":results,"all_eight_cascade":true,"original_exact":true,"rotated_region_exact":true}),
            )?,
        )?;
        Ok(())
    }
    #[test]
    fn new_features_refuse_unmapped_shape_but_accept_crop() {
        let mut p = AdjustParams::default();
        p.crop.quarter_turns = 1;
        assert!(validate_feature_geometry(&p).is_ok());
        p.long_legs = 20.0;
        assert!(validate_feature_geometry(&p)
            .unwrap_err()
            .to_string()
            .contains("longLegs"));
        p.long_legs = 0.0;
        p.face_slim = 1.0;
        assert!(validate_feature_geometry(&p)
            .unwrap_err()
            .to_string()
            .contains("faceSlim"));
    }
    #[test]
    fn sdk_body_neutral_mix_uses_cached_condition_and_all_degrees() -> Result<()> {
        let masks = [0.0f32, 0.25, 0.75, 1.0];
        let mut stages = [Some(Stage {
            upstream: vec![],
            endpoint: Pixels::Memory(vec![0.8; 12]),
            body_mask: Some(Pixels::Memory(masks.to_vec())),
        })];
        for degree in 0..=100 {
            let mut source = vec![0.2; 12];
            apply_stages(&mut source, &mut stages, &[degree as f32], 0)?;
            for (i, m) in masks.iter().copied().enumerate() {
                let ratio = if m == 0.0 {
                    0.0
                } else {
                    (2.0 * m * degree as f32 / 100.0).min(1.0) / (2.0 * m).min(1.0)
                };
                assert!((source[i * 3] - (0.2 + 0.6 * ratio)).abs() < 1e-6);
            }
        }
        Ok(())
    }
    #[test]
    fn resampling_preserves_constant_and_pixel_centers() {
        let a = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(bilinear(0.0, 0.0, 2, 2, |x, y| a[y * 2 + x]), 0.0);
        assert_eq!(bilinear(0.5, 0.5, 2, 2, |x, y| a[y * 2 + x]), 1.5);
        assert_eq!(bilinear(-9.0, 9.0, 2, 2, |x, y| a[y * 2 + x]), 2.0);
        assert_eq!(bilinear(0.3, 0.8, 2, 2, |_, _| 0.375), 0.375);
    }
}
