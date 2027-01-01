//! Native dual-head HYQ. The pinned template beside the graph opts into this ABI.
use super::*;
use crate::masks::hlf::{box_blur_reflect101, erode_rect_5x5, fill_polygon_u8};
use anyhow::ensure;
use geometry::{resize_gray, Eye, Geometry, Points};
use pm_render_contract::semantics::LocalToneSemantic;
use sha2::{Digest, Sha256};

mod geometry;

const TEMPLATE_SHA: &str = "a3e2cb86380cf5050eac56c0430296f97be033de3f00fbbc8f53d92ee386cd06";

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn template(path: &Path) -> Result<Points> {
    let template = pm_ai::model_paths::eye_dark_circles_template(path)
        .context("missing HYQ alignment template")?;
    let raw = fs::read(template)?;
    ensure!(
        raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
        "HYQ requires the pinned 1536 LM194 template"
    );
    let mut points = [[0.; 2]; 194];
    for (v, bytes) in points.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    Ok(points)
}

fn protection(
    ctx: &Context,
    slot: usize,
    points: &Points,
    [x, y, r, b]: [u32; 4],
    full: (u32, u32),
) -> Result<Vec<u8>> {
    let (w, h) = ((r - x) as usize, (b - y) as usize);
    // PM classifies both the frame and the transparent lens as EyeGlasses.
    // Keep that plane separate until we can exclude the rim from skin support.
    let mut skin = vec![0; 512 * 512];
    let mut lens = vec![0; 512 * 512];
    skin.par_chunks_mut(512)
        .zip(lens.par_chunks_mut(512))
        .enumerate()
        .for_each(|(j, (row, glass))| {
            let cy = (y as f64 + j as f64 * h as f64 / 512. + 0.5) * ctx.canvas.1 as f64
                / full.1 as f64
                - 0.5;
            for (i, p) in row.iter_mut().enumerate() {
                let cx = (x as f64 + i as f64 * w as f64 / 512. + 0.5) * ctx.canvas.0 as f64
                    / full.0 as f64
                    - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let glass_skin = (point
                    .fine_mask(slot, pm_ai::body_parser::FineSemantic::EyeGlasses)
                    * (1.0
                        - point
                            .mask(slot, LocalToneSemantic::Eyes.as_usize())
                            .max(point.mask(slot, LocalToneSemantic::Brows.as_usize()))))
                .clamp(0.0, 1.0);
                *p =
                    (point.mask(slot, LocalToneSemantic::FaceSkin.as_usize()) * 255.).round() as u8;
                glass[i] = (glass_skin * 255.).round() as u8;
            }
        });
    ensure!(
        skin.iter().any(|&s| s > 0),
        "HYQ missing FaceSkin support for slot {slot}"
    );
    if lens.iter().any(|&v| v != 0) {
        // The lens extends past thin rims. Reserve four pixels where it meets
        // skin, without enlarging the iris and brow cutouts inside the lens.
        let non_skin: Vec<_> = skin.iter().map(|s| 255 - s).collect();
        let interior = erode_rect_5x5(&non_skin, 512, 512);
        let interior = erode_rect_5x5(&interior, 512, 512);
        for ((s, glass), inner) in skin.iter_mut().zip(lens).zip(interior) {
            *s = (*s).max(glass.min(inner));
        }
    }
    let mut mask = erode_rect_5x5(&skin, 512, 512);
    for p in &mut mask {
        *p = 255 - *p;
    }
    let dist = |i: usize| {
        let dx = f64::from(points[i][0] - points[i + 4][0]);
        let dy = f64::from(points[i][1] - points[i + 4][1]);
        (dx * dx + dy * dy).sqrt()
    };
    ensure!(dist(18) > 0. && dist(36) > 0., "HYQ degenerate eyelid");
    if [18, 36].into_iter().any(|i| dist(i) > 5. * dist(i + 2)) {
        let mut lids = vec![0; w * h];
        for i in [18, 36] {
            let poly: [[f32; 2]; 8] = std::array::from_fn(|j| {
                let [u, v] = points[i + j];
                [(u - x as f32).trunc(), (v - y as f32).trunc()]
            });
            fill_polygon_u8(&mut lids, w, h, &poly, 255);
        }
        let mut dilated = vec![0; 512 * 512];
        for (i, a) in resize_gray(&lids, w, h, 512, 512).into_iter().enumerate() {
            if a <= 16 {
                continue;
            }
            let (u, v) = (i % 512, i / 512);
            for row in v.saturating_sub(5)..=(v + 5).min(511) {
                dilated[row * 512 + u.saturating_sub(5)..=row * 512 + (u + 5).min(511)].fill(255);
            }
        }
        for (p, a) in mask
            .iter_mut()
            .zip(box_blur_reflect101(&dilated, 512, 512, 5))
        {
            *p = (*p).max(a);
        }
    }
    Ok(resize_gray(&mask, 512, 512, w, h))
}

struct Face {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mask: Vec<u8>,
    eyes: Vec<(Eye, Vec<f32>)>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct Hyq {
    faces: Vec<Face>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl Hyq {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(|dir| {
            let paths = pm_ai::model_paths::resolve_retouch_paths(dir, "eye_dark_circles");
            pm_ai::model_paths::eye_dark_circles_template(&paths.model).is_some()
        })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.mask.len()
                    + 2 * f.delta.len()
                    + f.eyes
                        .iter()
                        .map(|(eye, d)| eye.rgb.len() + 4 * d.len())
                        .sum::<usize>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn detect(
        model: &mut RetouchEndpointModel,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let target = template(model.model_path())?;
        if pm_ai::portrait_trace::active() {
            let sha = digest(&fs::read(model.model_path())?);
            pm_ai::portrait_trace::event(
                "hyq_model",
                || serde_json::json!({"sha256":sha,"template":TEMPLATE_SHA,"full":full}),
            );
        }
        let mut faces = Vec::new();
        for (id, face) in ctx.analysis.context.faces.iter().enumerate() {
            if !ctx.face_selected(id as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(id as i32, StageId::EyeDarkCircles);
            if role_scale <= 1e-4 {
                continue;
            }
            cancel.check()?;
            let mut points = Points::try_from(face.landmarks_194.as_deref().unwrap_or_default())
                .with_context(|| format!("HYQ face {id} requires LM194"))?;
            ensure!(
                points.iter().flatten().all(|v| v.is_finite()),
                "invalid HYQ landmarks for face {id}"
            );
            if !ctx.geometry.is_identity() {
                for p in &mut points {
                    let (u, v) = ctx.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
                    *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                }
            }
            let Some(geo) = Geometry::new(&points, &target, full)? else {
                pm_ai::portrait_trace::event("hyq_empty_roi", || serde_json::json!({"face":id}));
                continue;
            };
            let rect = geo.rect;
            let src = fetch(rect)?;
            let aligned = geo.eyes(&src)?;
            if aligned.is_empty() {
                continue;
            }
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&idx| idx == id as i32)
                .with_context(|| format!("HYQ face {id} has no semantic owner"))?;
            let mask = protection(ctx, slot, &points, rect, full)?;
            pm_ai::portrait_trace::event(
                "hyq_face",
                || serde_json::json!({"face":id,"roi":rect,"mask_sha256":digest(&mask),"lm194":points.as_slice()}),
            );
            let mut eyes = Vec::new();
            for mut eye in aligned {
                cancel.check()?;
                let mut out = model.infer_hyq_eye(&eye.rgb)?;
                pm_ai::portrait_trace::event(
                    "hyq_eye",
                    || serde_json::json!({"face":id,"side":eye.side,"rgb_sha256":digest(&eye.rgb)}),
                );
                for ((d, x), a) in out
                    .rgb
                    .chunks_exact_mut(3)
                    .zip(eye.rgb.chunks_exact(3))
                    .zip(out.mask)
                {
                    for c in 0..3 {
                        d[c] = (d[c] - x[c] as f32) * a;
                    }
                }
                eye.rgb = Vec::new();
                eyes.push((eye, out.rgb));
            }
            faces.push(Face {
                rect,
                role_scale,
                src,
                mask,
                eyes,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            faces,
            full,
            applied: None,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let d = degree / 100.;
        ensure!(d > 0.001 && d <= 1., "invalid active HYQ degree");
        if self.applied == Some(d) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            let stride = (f.rect[2] - f.rect[0]) as usize;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let fd = d * f.role_scale;
            if fd <= 0.001 {
                continue;
            }
            for (eye, residual) in &f.eyes {
                cancel.check()?;
                let ([x, y, w, h], q) = eye.encode(residual, fd)?;
                for j in 0..h {
                    for i in 0..w {
                        let p = (j + y) * stride + i + x;
                        let m = f.mask[p] as f32 * (1. / 255.);
                        for c in 0..3 {
                            let code = q[3 * (j * w + i) + c] as f32;
                            let corrected = ((80. * m - code * m) + code) as i16 - 80;
                            let k = p * 3 + c;
                            let before = f.src[k] as i16;
                            f.delta[k] = (before + f.delta[k] + corrected).clamp(0, 255) - before;
                        }
                    }
                }
                pm_ai::portrait_trace::event(
                    "hyq_apply",
                    || serde_json::json!({"degree":degree,"side":eye.side,"window":[x,y,w,h],"encoded_sha256":digest(&q)}),
                );
            }
        }
        self.applied = Some(d);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native HYQ material");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native HYQ material");
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
