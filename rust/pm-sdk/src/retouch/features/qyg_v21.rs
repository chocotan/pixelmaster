//! Native QYG V2.1 (`rgb_skin [1,4,640,512] -> signed_residual [1,3,640,512]`) 142-pt aligned de-oil.
//! Requires the matching `face_deoil.onnx` and `face_deoil.template.bin` pair.
use super::affine::digest;
use super::occlusion::{hand_guard, GLASSES_SUPPORT, HAND_CUTOFF};
use super::*;
use anyhow::ensure;
use pm_ai::qyg_v21::{self, QYG_V21_HEIGHT, QYG_V21_PIXELS, QYG_V21_WIDTH};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};

const TEMPLATE_SHA: &str = "91425d08e72dcac1f6ca3e6f5436e88869583d920826358723ae9f98060dc5e9";
const SKIN_FLOOR: u8 = 16;
type Points142 = [[f32; 2]; 142];

fn load_template(dir: &Path) -> Result<Points142> {
    let path = qyg_v21::template_path(dir).context("missing QYG V2.1 template.bin")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 142 * 8 && digest(&raw) == TEMPLATE_SHA,
        "QYG V2.1 requires the pinned 142-pt template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 142];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "QYG V2.1 non-finite template"
    );
    Ok(pts)
}

fn build_skin_support(
    ctx: &Context,
    slot: usize,
    rect: [u32; 4],
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut mask = vec![0u8; w * h];
    let hands = hand_guard(ctx, slot, &|| cancel.check())?;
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
                if skin <= f32::from(SKIN_FLOOR) / 255.0 {
                    continue;
                }
                if let Some(coverage) = &hands {
                    let hand = point.face_occlusion(coverage, [0.0; 2]);
                    if (hand * 255.0).round() as u8 > HAND_CUTOFF {
                        continue;
                    }
                }
                let mut veto = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    // Match the glasses stage's own support threshold at thin rims.
                    let glasses = point.fine_mask(owner, FineSemantic::EyeGlasses);
                    if glasses > GLASSES_SUPPORT {
                        veto = 1.0;
                        break;
                    }
                    veto = veto.max(glasses);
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
                    ] {
                        veto = veto.max(point.fine_mask(owner, fine));
                    }
                }
                // Apply the cutoff to coverage, never to signed highlight intensity.
                let allow = (skin * (1.0 - veto) * 255.0).round() as u8;
                if allow > SKIN_FLOOR {
                    *out = allow;
                }
            }
            Ok(())
        })?;
    Ok(mask)
}

struct FaceEntry {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mask: Vec<u8>,
    residual: Vec<f32>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct QygV21 {
    faces: Vec<FaceEntry>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl QygV21 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(qyg_v21::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.mask.len()
                    + f.residual.len() * std::mem::size_of::<f32>()
                    + f.delta.len() * std::mem::size_of::<i16>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let a = f32::from(m) * (1.0 / 255.0);
                let base = p * 3;
                let mut m_px = 0.0_f32;
                for c in 0..3 {
                    m_px = m_px.max((f.residual[base + c] * a).abs() * 255.0);
                }
                if m_px >= 1.0 {
                    active_px += 1;
                }
                let q = m_px.round().clamp(0.0, 255.0) as u8;
                if q > max_u8 {
                    max_u8 = q;
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
        target: &mut pm_ai::session::standalone::StandaloneTarget,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template(dir)?;
        // The pixels and support already live in output space. Keep the model's
        // anatomical order even if a single crop flip reverses the canvas.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let y_sign = if (u - x) * (q - y) < (p - x) * (v - y) {
            -1.0
        } else {
            1.0
        };
        let mut faces = Vec::new();
        for fi in 0..ctx.analysis.context.faces.len() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::FaceDeoil);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(points) = ctx.strip_landmarks(fi as i32, full)? else {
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
            let pts: Points142 = points
                .try_into()
                .map_err(|_| anyhow!("QYG V2.1 requires 142 projected landmarks"))?;
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let Ok(fit_full) = affine::fit_template(&pts, &tpl, y_sign, "QYG V2.1") else {
                continue;
            };
            let rect = affine::projected_roi(
                fit_full,
                [(QYG_V21_WIDTH * 2) as f64, (QYG_V21_HEIGHT * 2) as f64],
                full,
                [false; 2],
            );
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                continue;
            }
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);
            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "QYG V2.1 ROI RGB size mismatch");
            let mask = build_skin_support(ctx, slot, rect, full, cancel)?;
            if !mask.iter().any(|&v| v > 0) {
                continue;
            }
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
            );
            for &[x, y] in &pts {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let big = (max_x - min_x).max(max_y - min_y) > 512.0;
            let local_pts = pts.map(|[x, y]| [x - rect[0] as f32, y - rect[1] as f32]);
            let local_tpl: Points142 = if big {
                tpl
            } else {
                std::array::from_fn(|i| [tpl[i][0] * 0.5, tpl[i][1] * 0.5])
            };
            let fit_local = affine::fit_template(&local_pts, &local_tpl, y_sign, "QYG V2.1")?;
            let (gw, gh) = if big {
                (QYG_V21_WIDTH * 2, QYG_V21_HEIGHT * 2)
            } else {
                (QYG_V21_WIDTH, QYG_V21_HEIGHT)
            };
            let warped_rgb = affine::warp_u8::<3>(fit_local, &src, [rw, rh], [gw, gh], 0);
            let warped_mask = affine::warp_u8::<1>(fit_local, &mask, [rw, rh], [gw, gh], 0);
            let (rgb_640, mask_640) = if big {
                (
                    resize::downsample_2x_u8::<3>(&warped_rgb, gw, gh),
                    resize::downsample_2x_u8::<1>(&warped_mask, gw, gh),
                )
            } else {
                (warped_rgb, warped_mask)
            };
            let mut nchw = vec![0.0_f32; 4 * QYG_V21_PIXELS];
            for i in 0..QYG_V21_PIXELS {
                nchw[i] = f32::from(rgb_640[i * 3]) * (1.0 / 255.0);
                nchw[QYG_V21_PIXELS + i] = f32::from(rgb_640[i * 3 + 1]) * (1.0 / 255.0);
                nchw[2 * QYG_V21_PIXELS + i] = f32::from(rgb_640[i * 3 + 2]) * (1.0 / 255.0);
                // A partial interpolation footprint can reintroduce sub-floor support.
                if mask_640[i] >= SKIN_FLOOR {
                    nchw[3 * QYG_V21_PIXELS + i] = f32::from(mask_640[i]) * (1.0 / 255.0);
                }
            }
            let res_640 = qyg_v21::infer_on(dir, &nchw, target)?;
            let res_grid = if big {
                resize::upsample_2x_f32::<3>(&res_640, QYG_V21_WIDTH, QYG_V21_HEIGHT)
            } else {
                res_640
            };
            // Keep the native round trip through the stored inverse fit.
            let mut residual =
                affine::warp_f32_rgb(fit_local.inverse(), &res_grid, [gw, gh], [rw, rh]);
            crate::retouch::refiners::face_skin_guard::attenuate_qyg_v21_paint_gap_residual(
                &src,
                &mask,
                rw,
                rh,
                &mut residual,
            );
            faces.push(FaceEntry {
                rect,
                role_scale,
                src,
                mask,
                residual,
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
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        if self.applied == Some(strength) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.0 {
                continue;
            }
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let alpha = f32::from(m) * (1.0 / 255.0);
                let w = f_strength * alpha;
                let base = p * 3;
                for c in 0..3 {
                    let s = f32::from(f.src[base + c]) * (1.0 / 255.0);
                    let out = (s - w * f.residual[base + c]).clamp(0.0, 1.0);
                    let q = (out * 255.0 + 0.5).floor().clamp(0.0, 255.0) as i16;
                    f.delta[base + c] = q - i16::from(f.src[base + c]);
                }
            }
        }
        self.applied = Some(strength);
        Ok(())
    }
}

impl NativePatches for QygV21 {
    fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    fn patches(&self) -> Result<impl Iterator<Item = ([u32; 4], &[i16])>> {
        ensure!(self.applied.is_some(), "missing native QYG V2.1 material");
        Ok(self.faces.iter().map(|f| (f.rect, f.delta.as_slice())))
    }
}
