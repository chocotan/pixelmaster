//! Native textured smoothing using optional FP17 or the installed FaceSkin plane.
use super::*;
use anyhow::ensure;
use sha2::{Digest, Sha256};

mod parser;

const W: usize = 288;
const H: usize = 384;
const TEMPLATE_SHA: &str = "6d2f69d12416a7f8037838084a976115dde9ec4aa6c0d1e39a1cec21e4aec1a8";
type Points = [[f32; 2]; 142];

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn template(model: &mut RetouchEndpointModel) -> Result<Points> {
    let identity = model.identity();
    // The pool's actual_model_sha256 is a FileStamp identity, not a content digest.
    let sha = digest(&fs::read(model.model_path())?);
    ensure!(
        sha == identity.model_sha256,
        "Textured candidate SHA mismatch or retired RGB graph"
    );
    let report = model.model_path().with_extension("onnx.export.json");
    ensure!(
        digest(&fs::read(report)?) == identity.report_sha256,
        "Textured diagnostic report SHA mismatch"
    );
    let json: serde_json::Value = serde_json::from_slice(&fs::read(
        model.model_path().with_extension("template.json"),
    )?)?;
    let pts: Vec<[f32; 2]> = serde_json::from_value(json["points"].clone())?;
    let bytes: Vec<_> = pts.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
    ensure!(
        digest(&bytes) == TEMPLATE_SHA,
        "wrong Textured primary template"
    );
    pts.try_into()
        .map_err(|_| anyhow!("Textured requires exactly 142 points"))
}

#[derive(Clone, Copy)]
struct Fit {
    a: f64,
    b: f64,
    y_sign: f64,
    tx: f64,
    ty: f64,
}

impl Fit {
    // A single reflected canvas axis reverses the winding of the ordered
    // landmarks. Restore it before fitting, and include it in both warps.
    fn new(src: &Points, dst: &Points, y_sign: f64) -> Result<Self> {
        let mean = |p: &Points, c: usize| p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 142.;
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0., 0., 0., 0., 0.);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (s[0] as f64 - sx, y_sign * (s[1] as f64 - sy));
            let (u, v) = (t[0] as f64 - dx, t[1] as f64 - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy - xy * xy > 1e-8, "degenerate primary landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        ensure!(
            a.hypot(b).is_finite() && a.hypot(b) > 1e-9,
            "invalid similarity scale"
        );
        Ok(Self {
            a,
            b,
            y_sign,
            tx: dx - a * sx + b * y_sign * sy,
            ty: dy - b * sx - a * y_sign * sy,
        })
    }
    fn project(self, x: f64, y: f64) -> [f64; 2] {
        let y = self.y_sign * y;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }
    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.y_sign * self.b / det);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }
    fn roi(self, full: (u32, u32)) -> [u32; 4] {
        let inv = self.inverse();
        let mut rect = [full.0 - 1, full.1 - 1, 0, 0];
        for x in [0., W as f64] {
            for y in [0., H as f64] {
                let p = inv.project(x, y);
                for (i, n) in [full.0, full.1].into_iter().enumerate() {
                    let q = (p[i] as f32).floor();
                    rect[i] = rect[i].min(q as u32);
                    rect[i + 2] = rect[i + 2].max(((q + 1.) as u32).min(n - 1));
                }
            }
        }
        rect
    }
    // OpenCV INTER_LINEAR uses a 10-bit affine accumulator and 5-bit sample fractions.
    fn warp(self, src: &[u8], sw: usize, dw: usize, dh: usize, border: u8) -> Vec<u8> {
        let sh = src.len() / 3 / sw;
        let fixed = |v: f64| (v * 1024.).round_ties_even() as i64;
        let mut out = vec![0; dw * dh * 3];
        out.par_chunks_exact_mut(dw * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let y = self.y_sign * y as f64;
                let ox = fixed(self.tx - self.b * y) + 16;
                let oy = fixed(self.ty + self.a * y) + 16;
                for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                    let fx = (ox + fixed(self.a * x as f64)) >> 5;
                    let fy = (oy + fixed(self.b * x as f64)) >> 5;
                    let (i, j) = (fx >> 5, fy >> 5);
                    let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
                    let mut acc = [512u32; 3];
                    for (px, py, w) in [
                        (i, j, (32 - u) * (32 - v)),
                        (i + 1, j, u * (32 - v)),
                        (i, j + 1, (32 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        let q = if (px as usize) < sw && (py as usize) < sh {
                            &src[(py as usize * sw + px as usize) * 3..][..3]
                        } else {
                            &[border; 3]
                        };
                        for c in 0..3 {
                            acc[c] += q[c] as u32 * w;
                        }
                    }
                    for c in 0..3 {
                        pixel[c] = (acc[c] >> 10) as u8;
                    }
                }
            });
        out
    }
    fn align(self, src: &[u8], width: usize, k: usize) -> Vec<u8> {
        let scale = (1 << k) as f64;
        let m = Self {
            a: self.a * scale,
            b: self.b * scale,
            y_sign: self.y_sign,
            tx: self.tx * scale,
            ty: self.ty * scale,
        };
        let mut data = m.inverse().warp(src, width, W << k, H << k, 0);
        for level in (0..k).rev() {
            let w = W << level;
            let mut dst = vec![0; w * (H << level) * 3];
            for (p, rgb) in dst.chunks_exact_mut(3).enumerate() {
                let i = (p / w * 4 * w + p % w * 2) * 3;
                for c in 0..3 {
                    let j = i + c;
                    rgb[c] = ((data[j] as u16
                        + data[j + 3] as u16
                        + data[j + 6 * w] as u16
                        + data[j + 6 * w + 3] as u16
                        + 2)
                        >> 2) as u8;
                }
            }
            data = dst;
        }
        data
    }
}

struct Face {
    rect: [u32; 4],
    role_scale: f32,
    fit: Fit,
    k: usize,
    src: Vec<u8>,
    after: Vec<u8>,
    opacity: Vec<u8>,
    protection: Vec<u8>,
    delta: Vec<i16>,
    trace_active_px: usize,
    trace_max_u8: u8,
}

pub(in crate::retouch) struct Textured {
    faces: Vec<Face>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl Textured {
    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.after.len()
                    + f.opacity.len()
                    + f.protection.len()
                    + 2 * f.delta.len()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            if !f.delta.is_empty() {
                for d in f.delta.chunks_exact(3) {
                    let m = d[0]
                        .unsigned_abs()
                        .max(d[1].unsigned_abs())
                        .max(d[2].unsigned_abs())
                        .min(255) as u8;
                    if m >= 1 {
                        active_px += 1;
                    }
                    if m > max_u8 {
                        max_u8 = m;
                    }
                }
            } else {
                active_px += f.trace_active_px;
                if f.trace_max_u8 > max_u8 {
                    max_u8 = f.trace_max_u8;
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect(
        model: &mut RetouchEndpointModel,
        ctx: &Context,
        models: &Path,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let mut parser = pm_ai::parser::TexturedParser::open(models).ok();
        let target = template(model)?;
        let (_, flip_h, flip_v) = ctx.crop_orientation;
        let y_sign = if flip_h ^ flip_v { -1. } else { 1. };
        let mut faces = Vec::new();
        for (index, face) in ctx.analysis.context.faces.iter().enumerate() {
            if !ctx.face_selected(index as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(index as i32, StageId::FaceTexturedSmooth);
            if role_scale <= 1e-4 {
                continue;
            }
            cancel.check()?;
            let lm = face
                .landmarks_194
                .as_ref()
                .filter(|x| x.len() == 194)
                .with_context(|| format!("Textured face {index} requires native LM194"))?;
            let mut points = Points::try_from(&lm[..142]).unwrap();
            if !ctx.geometry.is_identity() {
                for p in &mut points {
                    let (u, v) = ctx.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
                    *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                }
            }
            let rect = Fit::new(&points, &target, y_sign)?.roi(full);
            let [x, y, r, b] = rect;
            if r <= x || b <= y {
                pm_ai::portrait_trace::event(
                    "textured_empty_roi",
                    || serde_json::json!({"face":index}),
                );
                continue;
            }
            let (w, h) = ((r - x) as usize, (b - y) as usize);
            let local = points.map(|[px, py]| [px - x as f32, py - y as f32]);
            let fit = Fit::new(&local, &target, y_sign)?;
            let k = (-(fit.a.hypot(fit.b) as f32).log2()).clamp(0., 2.) as usize;
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&id| id == index as i32)
                .context("Textured face has no semantic owner")?;
            let parsed = parser
                .as_mut()
                .map(|p| parser::protection(p, &points, y_sign, full, rect, &mut fetch))
                .transpose()
                .with_context(|| format!("Textured face {index} parsing"))?;
            let protection = parser::visible_skin(ctx, slot, full, rect, parsed, cancel)
                .with_context(|| format!("Textured face {index}"))?;
            if protection.iter().all(|&a| a == 255) {
                pm_ai::portrait_trace::event(
                    "textured_protected_roi",
                    || serde_json::json!({"face":index,"slot":slot,"roi":rect}),
                );
                continue;
            }
            let src = fetch(rect)?;
            ensure!(
                src.len() == w * h * 3,
                "Textured native RGB extent mismatch"
            );
            let aligned = fit.align(&src, w, k);
            cancel.check()?;
            let pred = model
                .prepare_textured_aligned(&aligned)
                .with_context(|| format!("Textured face {index} inference"))?;
            let after: Vec<u8> = aligned
                .iter()
                .zip(&pred.proposal_rgb)
                .enumerate()
                .map(|(i, (&s, &p))| {
                    let m = pred.mask[i / 3];
                    (s as f32 * (1. - m) + p * m) as u8
                })
                .collect();
            let opacity: Vec<u8> = pred.mask.iter().map(|m| (m * 255.) as u8).collect();
            let mut trace_active_px = 0usize;
            let mut trace_max_u8 = 0u8;
            for (p, (a_px, b_px)) in aligned
                .chunks_exact(3)
                .zip(after.chunks_exact(3))
                .enumerate()
            {
                if opacity[p] == 0 {
                    continue;
                }
                let d = a_px[0]
                    .abs_diff(b_px[0])
                    .max(a_px[1].abs_diff(b_px[1]))
                    .max(a_px[2].abs_diff(b_px[2]));
                if d >= 1 {
                    trace_active_px += 1;
                }
                if d > trace_max_u8 {
                    trace_max_u8 = d;
                }
            }
            pm_ai::portrait_trace::event("textured_aligned142", || {
                serde_json::json!({
                    "face":index,"slot":slot,"full":full,"roi":rect,"k":k,"fit":[fit.a,fit.b,fit.tx,fit.ty],"y_sign":y_sign,
                    "model_sha256":model.identity().model_sha256,"template_sha256":TEMPLATE_SHA,"parser":if parser.is_some() { "FP17" } else { "FaceSkin" },
                    "rgb_sha256":digest(&aligned),"after_sha256":digest(&after),"mask_sha256":digest(&opacity),"a512_sha256":digest(&protection)
                })
            });
            faces.push(Face {
                rect,
                role_scale,
                fit,
                k,
                src,
                after,
                opacity,
                protection,
                delta: Vec::new(),
                trace_active_px,
                trace_max_u8,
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
        ensure!(d > 0.01 && d <= 1., "invalid active Textured strength");
        if self.applied == Some(d) {
            return Ok(());
        }
        self.applied = None;
        for i in 0..self.faces.len() {
            cancel.check()?;
            let (previous, current) = self.faces.split_at_mut(i);
            let f = &mut current[0];
            let [x, y, r, b] = f.rect;
            let (w, h) = ((r - x) as usize, (b - y) as usize);
            let mut src = f.src.clone();
            for prev in previous {
                let [l, t, right, bottom] = prev.rect;
                for py in y.max(t)..b.min(bottom) {
                    for px in x.max(l)..r.min(right) {
                        let j = (((py - y) * (r - x) + px - x) * 3) as usize;
                        let q = (((py - t) * (right - l) + px - l) * 3) as usize;
                        for c in 0..3 {
                            src[j + c] =
                                (src[j + c] as i16 + prev.delta[q + c]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
            let before = f.fit.align(&src, w, f.k);
            let fd = d * f.role_scale;
            let es: Vec<_> = f
                .after
                .iter()
                .zip(before)
                .map(|(&a, s)| {
                    let e = (a as i16 - s as i16 + 127).clamp(0, 255);
                    ((e as f32 * fd) as f64 + (1. - fd as f64) * 127.) as u8
                })
                .collect();
            let er = f.fit.warp(&es, W, w, h, 127);
            f.delta.resize(w * h * 3, 0);
            f.delta
                .par_chunks_exact_mut(3 * w)
                .enumerate()
                .for_each(|(py, row)| {
                    for (px, p) in row.chunks_exact_mut(3).enumerate() {
                        let a = super::super::dsp::bilinear(
                            (px as f64 + 0.5) * 512. / w as f64 - 0.5,
                            (py as f64 + 0.5) * 512. / h as f64 - 0.5,
                            512,
                            512,
                            |u, v| f.protection[v * 512 + u] as f32,
                        )
                        .round() as u32;
                        for c in 0..3 {
                            let j = (py * w + px) * 3 + c;
                            let v = er[j] as u32 * (255 - a) + 127 * a;
                            let ep = ((v + (v >> 8) + 1) >> 8) as i16;
                            let s = src[j] as i16;
                            p[c] = (s + ep - 127).clamp(0, 255) - s;
                        }
                    }
                });
            pm_ai::portrait_trace::event(
                "textured_apply127",
                || serde_json::json!({"roi":f.rect,"degree":degree,"es_sha256":digest(&es)}),
            );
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
        ensure!(self.applied.is_some(), "Textured apply incomplete");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )?;
        pm_ai::portrait_trace::event(
            "textured_project",
            || serde_json::json!({"canvas":canvas,"origin":origin,"extent":[frame.width,frame.height]}),
        );
        Ok(())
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
        ensure!(self.applied.is_some(), "Textured apply incomplete");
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
