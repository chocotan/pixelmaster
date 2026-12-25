//! Native SkinDB V2 (`flat_768` for 2.1 `skin_smooth` & `stereo_768` for 2.2 `neutral_gray_stereoscopic`).
//! Opted in when `retouch/skin_db.template.bin` and the corresponding ONNX model are installed.
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::skin_db::{self, Role, SKIN_DB_PIXELS, SKIN_DB_SIDE};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};

const TEMPLATE_SHA: &str = "c539587dc1aa28aae0441fa42db065b1a3885b1a41fae591242998e28bc339ce";
type Points194 = [[f32; 2]; 194];

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn load_template(dir: &Path) -> Result<Points194> {
    let path = skin_db::template_path(dir).context("missing SkinDB V2 template.bin")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
        "SkinDB V2 requires the pinned 194-pt 768 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "SkinDB V2 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Fit194 {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
}

impl Fit194 {
    fn new(src: &Points194, dst: &Points194) -> Result<Self> {
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, f64::from(s[1]) - sy);
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy - xy * xy > 1e-8, "SkinDB V2 degenerate 194 landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "SkinDB V2 singular similarity");
        Ok(Self {
            a,
            b,
            tx: dx - a * sx + b * sy,
            ty: dy - b * sx - a * sy,
        })
    }

    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.b / det);
        Self {
            a,
            b,
            tx: -a * self.tx + b * self.ty,
            ty: -b * self.tx - a * self.ty,
        }
    }

    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            (self.a * f64::from(x) - self.b * f64::from(y) + self.tx) as f32,
            (self.b * f64::from(x) + self.a * f64::from(y) + self.ty) as f32,
        ]
    }

    fn roi(self, full: (u32, u32)) -> Result<[u32; 4]> {
        let inv = self.inverse();
        let s = SKIN_DB_SIDE as f64;
        let (mut x0, mut y0, mut x1, mut y1) = (full.0 as i64 - 1, full.1 as i64 - 1, 0_i64, 0_i64);
        for (cx, cy) in [(0.0, 0.0), (s, 0.0), (0.0, s), (s, s)] {
            let px = (inv.a * cx - inv.b * cy + inv.tx).floor() as i64;
            let py = (inv.b * cx + inv.a * cy + inv.ty).floor() as i64;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px + 1);
            y1 = y1.max(py + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        ensure!(r.saturating_sub(l) >= 10 && b.saturating_sub(t) >= 10, "SkinDB V2 tiny ROI");
        Ok([l, t, r, b])
    }

    fn warp_u8(
        self,
        src: &[u8],
        sw: usize,
        sh: usize,
        dw: usize,
        dh: usize,
        ch: usize,
        border: u8,
    ) -> Vec<u8> {
        let inv = self.inverse();
        let fixed = |v: f64| (v * 1024.0).round_ties_even() as i64;
        let mut out = vec![border; dw * dh * ch];
        out.par_chunks_exact_mut(dw * ch)
            .enumerate()
            .for_each(|(y, row)| {
                let ox = fixed(inv.tx - inv.b * y as f64) + 16;
                let oy = fixed(inv.ty + inv.a * y as f64) + 16;
                for x in 0..dw {
                    let fx = (ox + fixed(inv.a * x as f64)) >> 5;
                    let fy = (oy + fixed(inv.b * x as f64)) >> 5;
                    let (i, j) = (fx >> 5, fy >> 5);
                    let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
                    let dst = &mut row[x * ch..(x + 1) * ch];
                    let mut acc = [512u32; 3];
                    for (px, py, w) in [
                        (i, j, (32 - u) * (32 - v)),
                        (i + 1, j, u * (32 - v)),
                        (i, j + 1, (32 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        if px >= 0 && (px as usize) < sw && py >= 0 && (py as usize) < sh {
                            let s = (py as usize * sw + px as usize) * ch;
                            for c in 0..ch {
                                acc[c] += u32::from(src[s + c]) * w;
                            }
                        } else {
                            for c in 0..ch {
                                acc[c] += u32::from(border) * w;
                            }
                        }
                    }
                    for c in 0..ch {
                        dst[c] = (acc[c] >> 10).min(255) as u8;
                    }
                }
            });
        out
    }
}

fn build_skin_mask(
    ctx: &Context,
    slot: usize,
    rect: [u32; 4],
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut mask = vec![0u8; w * h];
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;
    mask.par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            if y & 63 == 0 {
                cancel.check()?;
            }
            let cy = (t as f64 + y as f64 + 0.5) * scale_y - 0.5;
            for (x, out) in row.iter_mut().enumerate() {
                let cx = (l as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let skin = point.mask(slot, Sem::FaceSkin.as_usize());
                if skin <= 0.05 {
                    continue;
                }
                let mut veto = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    for sem in [
                        Sem::Eyes,
                        Sem::Brows,
                        Sem::Hair,
                        Sem::Clothes,
                        Sem::Background,
                        Sem::Mouth,
                        Sem::Teeth,
                        Sem::Lips,
                        Sem::NeckSkin,
                    ] {
                        veto = veto.max(point.mask(owner, sem.as_usize()));
                    }
                    for fine in [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::LeftLowArm,
                        FineSemantic::RightLowArm,
                        FineSemantic::EyeGlasses,
                    ] {
                        veto = veto.max(point.fine_mask(owner, fine));
                    }
                }
                let allow = (skin * (1.0 - veto)).clamp(0.0, 1.0);
                if allow > 0.02 {
                    *out = (allow * 255.0).round() as u8;
                }
            }
            Ok(())
        })?;
    Ok(mask)
}

fn box_blur_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let k = (2 * radius + 1) as f32;
    let inv_k = 1.0 / k;
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, trow)| {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                let mut acc = 0u32;
                for d in -(radius as isize)..=(radius as isize) {
                    let sx = (x as isize + d).clamp(0, w as isize - 1) as usize;
                    acc += u32::from(row[sx]);
                }
                trow[x] = acc as f32 * inv_k;
            }
        });
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, orow)| {
            for x in 0..w {
                let mut acc = 0.0_f32;
                for d in -(radius as isize)..=(radius as isize) {
                    let sy = (y as isize + d).clamp(0, h as isize - 1) as usize;
                    acc += tmp[sy * w + x];
                }
                orow[x] = (acc * inv_k).round().clamp(0.0, 255.0) as u8;
            }
        });
    out
}

struct FaceControl {
    rect: [u32; 4],
    src: Vec<u8>,
    mask: Vec<u8>,
    /// Control image on ROI grid encoded around neutral `127` (`delta = control - 127`).
    control: Vec<u8>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct SkinDbStage {
    role: Role,
    faces: Vec<FaceControl>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl SkinDbStage {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>, role: Role) -> bool {
        dir.is_some_and(|d| skin_db::is_installed(d, role))
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.mask.len()
                    + f.control.len()
                    + f.delta.len() * std::mem::size_of::<i16>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let base = p * 3;
                let mut m_px = 0u8;
                for c in 0..3 {
                    let d = (i16::from(f.control[base + c]) - 127).unsigned_abs().min(255) as u8;
                    if d > m_px {
                        m_px = d;
                    }
                }
                if m_px >= 1 {
                    active_px += 1;
                }
                if m_px > max_u8 {
                    max_u8 = m_px;
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        role: Role,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template(dir)?;
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if let Some(sel) = ctx.active_face {
                if sel != fi as i32 {
                    continue;
                }
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            let Some(slot) = ctx
                .analysis
                .slot_faces()
                .iter()
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };
            let pts: Points194 = std::array::from_fn(|i| [lm194[i][0] * sx, lm194[i][1] * sy]);
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let Ok(fit_full) = Fit194::new(&pts, &tpl) else {
                continue;
            };
            let Ok(rect) = fit_full.roi(full) else {
                continue;
            };
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);
            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "SkinDB V2 ROI RGB size mismatch");
            let mask = build_skin_mask(ctx, slot, rect, full, cancel)?;
            if !mask.iter().any(|&v| v > 0) {
                continue;
            }
            let local_pts: Points194 =
                std::array::from_fn(|i| [pts[i][0] - rect[0] as f32, pts[i][1] - rect[1] as f32]);
            let fit_local = Fit194::new(&local_pts, &tpl)?;
            let face_768 = fit_local.warp_u8(&src, rw, rh, SKIN_DB_SIDE, SKIN_DB_SIDE, 3, 0);
            let out = skin_db::infer_in(dir, role, &face_768)?;

            let control_768 = match role {
                Role::Flat768 => {
                    let mut ctrl = vec![127u8; SKIN_DB_PIXELS * 3];
                    for i in 0..SKIN_DB_PIXELS {
                        let a = (out.weight_a[i] * 255.0).round_ties_even().clamp(0.0, 255.0)
                            * (1.0 / 255.0);
                        let base = i * 3;
                        let mut c_rgb = [127i32; 3];
                        for c in 0..3 {
                            let b = ((out.rgb[base + c] + 1.0) * 127.5)
                                .round_ties_even()
                                .clamp(0.0, 255.0);
                            let after = (f32::from(face_768[base + c]) + (b - 127.0) * a)
                                .clamp(0.0, 255.0) as i32;
                            c_rgb[c] = (after - i32::from(face_768[base + c]) + 127).clamp(0, 255);
                        }
                        let total = c_rgb[0] + c_rgb[1] + c_rgb[2];
                        let roll = (1.0 - (((total * 0x5556) >> 16) as f32 - 132.0) / 50.0)
                            .clamp(0.0, 1.0);
                        let gain = if c_rgb[0] >= 128 && total >= 399 {
                            roll
                        } else {
                            1.0
                        };
                        for c in 0..3 {
                            ctrl[base + c] =
                                (c_rgb[c] as f32 * gain + (1.0 - gain) * 127.0).clamp(0.0, 255.0)
                                    as u8;
                        }
                    }
                    ctrl
                }
                Role::Stereo768 => {
                    let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
                    let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
                    let side = dl.min(dr) <= 0.0 || {
                        let yaw = (100.0 * dl / dr + 0.5).floor() / 100.0;
                        yaw < 0.1 || yaw > 10.0
                    };
                    let mut nose_raw = vec![0u8; SKIN_DB_PIXELS];
                    const NOSE_IDS: [usize; 11] = [59, 60, 61, 62, 63, 64, 71, 70, 69, 68, 67];
                    let nose_poly: Vec<[f32; 2]> = NOSE_IDS
                        .iter()
                        .map(|&idx| fit_local.project(local_pts[idx]))
                        .collect();
                    fill_polygon_u8(&mut nose_raw, SKIN_DB_SIDE, SKIN_DB_SIDE, &nose_poly, 255);
                    let nose_blur = box_blur_u8(&nose_raw, SKIN_DB_SIDE, SKIN_DB_SIDE, 7);
                    let g_768 =
                        fit_local.warp_u8(&mask, rw, rh, SKIN_DB_SIDE, SKIN_DB_SIDE, 1, 0);
                    let weight_b = out.weight_b.as_deref().unwrap_or(&out.weight_a);
                    let mut ctrl = vec![127u8; SKIN_DB_PIXELS * 3];
                    for i in 0..SKIN_DB_PIXELS {
                        let base = i * 3;
                        let mut s = [0.0_f32; 3];
                        let mut min_abs = f32::INFINITY;
                        for c in 0..3 {
                            let mut code = ((f64::from(out.rgb[base + c]) + 1.0) * 127.5 + 0.5)
                                .clamp(0.0, 255.0) as u8;
                            if (126..=129).contains(&code) {
                                code = 127;
                            }
                            let diff = f32::from(code) - 127.0;
                            s[c] = diff;
                            min_abs = min_abs.min(diff.abs());
                        }
                        let q_w = |raw: f32| -> f32 {
                            let u = (raw * 255.0).clamp(0.0, 255.0) as u8;
                            let w = f32::from(u) * (1.0 / 255.0) * 0.4_f32;
                            (w * 100.0 + 0.5).floor() / 100.0
                        };
                        let mut a = q_w(out.weight_a[i]);
                        let mut b = q_w(weight_b[i]);
                        let bright = s[0] * a > 0.0;
                        let g_f = f32::from(g_768[i]) * (1.0 / 255.0);
                        let nose_f = f32::from(nose_blur[i]) * (1.0 / 255.0);
                        a *= if bright {
                            g_f
                        } else if side {
                            1.0
                        } else {
                            1.0 - 0.3 * nose_f
                        };
                        let gain = if bright {
                            if side { 1.0 } else { 1.2 }
                        } else if side {
                            2.0
                        } else {
                            1.0
                        };
                        if min_abs < 2.0 {
                            b = 0.0;
                        }
                        let contour = if side && s[0] * b < 0.0 { 2.0 } else { 1.0 };
                        for c in 0..3 {
                            let step1 = (127.0 + s[c] * a * gain).clamp(0.0, 255.0) as i32;
                            let step2 =
                                (step1 as f32 + s[c] * b * contour).clamp(0.0, 255.0) as u8;
                            ctrl[base + c] = step2;
                        }
                    }
                    ctrl
                }
            };
            let control = fit_local.inverse().warp_u8(
                &control_768,
                SKIN_DB_SIDE,
                SKIN_DB_SIDE,
                rw,
                rh,
                3,
                127,
            );
            faces.push(FaceControl {
                rect,
                src,
                mask,
                control,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            role,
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
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        if self.applied == Some(strength) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            if strength <= 0.0 {
                continue;
            }
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let alpha = f32::from(m) * (1.0 / 255.0);
                let w = strength * alpha;
                let base = p * 3;
                for c in 0..3 {
                    let s = i16::from(f.src[base + c]);
                    let d = f32::from(i16::from(f.control[base + c]) - 127) * w;
                    let q = (f32::from(s) + d).round_ties_even().clamp(0.0, 255.0) as i16;
                    f.delta[base + c] = q - s;
                }
            }
        }
        self.applied = Some(strength);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(
            self.applied.is_some(),
            "missing native SkinDB V2 {:?} material",
            self.role
        );
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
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
        ensure!(
            self.applied.is_some(),
            "missing native SkinDB V2 {:?} material",
            self.role
        );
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
