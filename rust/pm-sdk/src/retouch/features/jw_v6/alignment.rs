//! JW alignment converts output pixels to an upright view for the neck fit,
//! then samples RGB and protection on the same roll-normalized HD canvas.
use crate::retouch::features::{
    affine::{self, Affine2x3},
    Context,
};
use crate::CancellationToken;
use anyhow::{ensure, Context as _, Result};
use pm_ai::jw_v6::{JW_HD_H, JW_HD_W};

mod masks;
use masks::{build_view_masks, ViewMasks, VIEW_SIDE};

pub(super) struct UprightCanvas<'a> {
    ctx: &'a Context,
    full: (u32, u32),
    upright_size: (u32, u32),
    full_to_upright: Affine2x3,
    upright_to_full: Affine2x3,
    upright_to_canvas: Affine2x3,
}

pub(super) struct AlignedNeck {
    pub(super) rect: [u32; 4],
    pub(super) src: Vec<u8>,
    pub(super) rgb_hd: Vec<u8>,
    pub(super) neck_hd: Vec<u8>,
    pub(super) alpha_hd: Vec<f32>,
    pub(super) roi_to_hd: Affine2x3,
}

impl<'a> UprightCanvas<'a> {
    pub(super) fn new(ctx: &'a Context, full: (u32, u32)) -> Result<Self> {
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "JW v6 requires nonempty native and semantic canvases"
        );
        let (upright_size, full_to_upright) = output_to_upright(ctx.crop_orientation, full)?;
        let upright_to_full =
            affine::inverse_lip_or_neck(full_to_upright).context("invalid JW orientation")?;
        let sx = f64::from(ctx.canvas.0) / f64::from(full.0);
        let sy = f64::from(ctx.canvas.1) / f64::from(full.1);
        let upright_to_canvas = Affine2x3 {
            m: [[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)]],
        }
        .compose(&upright_to_full);
        Ok(Self {
            ctx,
            full,
            upright_size,
            full_to_upright,
            upright_to_full,
            upright_to_canvas,
        })
    }

    pub(super) fn align(
        &self,
        fi: usize,
        slot: usize,
        fetch: &mut impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Option<AlignedNeck>> {
        let Some(mut lm142) = self.ctx.strip_landmarks(fi as i32, self.full)? else {
            return Ok(None);
        };
        for p in &mut lm142 {
            *p = self.full_to_upright.apply_f32(*p);
        }
        if !lm142.iter().flatten().all(|v| v.is_finite()) {
            return Ok(None);
        }

        let Some(masks) = build_view_masks(
            self.ctx,
            slot,
            &lm142,
            self.upright_size,
            self.upright_to_canvas,
            cancel,
        )?
        else {
            return Ok(None);
        };
        let Some(upright_to_hd) = compute_jw_affine(&lm142, &masks) else {
            return Ok(None);
        };
        let Some(hd_to_upright) = affine::inverse_lip_or_neck(upright_to_hd) else {
            return Ok(None);
        };
        // Compose once, keeping RGB sampling and delta writeback in the
        // output frame while the downward-shifted neck view stays upright.
        let front_hd = upright_to_hd.compose(&self.full_to_upright);
        let hd_to_full = self.upright_to_full.compose(&hd_to_upright);
        let Some(rect @ [l, t, r, b]) = source_roi(hd_to_full, self.full) else {
            return Ok(None);
        };
        let (rw, rh) = ((r - l) as usize, (b - t) as usize);
        let src = fetch(rect)?;
        ensure!(src.len() == rw * rh * 3, "JW v6 fetched ROI size mismatch");
        cancel.check()?;

        // Project both directions from the original fits. Inverting the composed map changes the sampling phase.
        let full_to_roi = Affine2x3 {
            m: [[1.0, 0.0, -(l as f64)], [0.0, 1.0, -(t as f64)]],
        };
        let hd_to_roi = full_to_roi.compose(&hd_to_full);
        let rgb_hd = affine::warp_affine_u8::<3>(&src, [rw, rh], [JW_HD_W, JW_HD_H], hd_to_roi, 0);
        let (neck_hd, alpha_hd) = masks.warp_to_hd(hd_to_upright);

        let roi_to_full = Affine2x3 {
            m: [[1.0, 0.0, l as f64], [0.0, 1.0, t as f64]],
        };
        let roi_to_hd = front_hd.compose(&roi_to_full);
        Ok(Some(AlignedNeck {
            rect,
            src,
            rgb_hd,
            neck_hd,
            alpha_hd,
            roi_to_hd,
        }))
    }
}

fn source_roi(hd_to_full: Affine2x3, full: (u32, u32)) -> Option<[u32; 4]> {
    const HALO: i64 = 2;
    const MIN_SIDE: u32 = 8;
    // Tight ROI rectangle covering the 1536x1280 canvas in full-image coordinates.
    let corners = [
        hd_to_full.apply(0.0, 0.0),
        hd_to_full.apply(JW_HD_W as f64 - 1.0, 0.0),
        hd_to_full.apply(0.0, JW_HD_H as f64 - 1.0),
        hd_to_full.apply(JW_HD_W as f64 - 1.0, JW_HD_H as f64 - 1.0),
    ];
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for [px, py] in corners {
        x0 = x0.min(px);
        y0 = y0.min(py);
        x1 = x1.max(px);
        y1 = y1.max(py);
    }
    let l = (x0.floor() as i64 - HALO).clamp(0, full.0 as i64 - 1) as u32;
    let t = (y0.floor() as i64 - HALO).clamp(0, full.1 as i64 - 1) as u32;
    let r = (x1.ceil() as i64 + 1 + HALO).clamp(l as i64 + 1, full.0 as i64) as u32;
    let b = (y1.ceil() as i64 + 1 + HALO).clamp(t as i64 + 1, full.1 as i64) as u32;
    (r - l >= MIN_SIDE && b - t >= MIN_SIDE).then_some([l, t, r, b])
}

/// Undo only the output-axis flips and quarter turns. The fitted crop,
/// straightening, lens and warp geometry remain in the projected landmarks.
fn output_to_upright(
    (quarter_turns, flip_h, flip_v): (u8, bool, bool),
    full: (u32, u32),
) -> Result<((u32, u32), Affine2x3)> {
    use pm_engine::crop::{CropSettings, SourceSize};
    let orientation =
        pm_render_contract::orientation::Orientation::new((quarter_turns, flip_h, flip_v));
    let size = orientation.axes(full.0, full.1);
    let crop = CropSettings {
        quarter_turns,
        flip_h,
        flip_v,
        ..Default::default()
    };
    let frame = crop
        .frame(SourceSize {
            width: size.0,
            height: size.1,
        })
        .map_err(anyhow::Error::msg)?;
    // CropFrame maps normalized pixel boundaries. The HD fit uses pixel indices.
    let [a, b, c, d, e, f] = frame.affine;
    let row = |x: f64, y: f64, offset: f64| {
        let (x, y) = (x / f64::from(full.0), y / f64::from(full.1));
        [x, y, offset + 0.5 * (x + y - 1.0)]
    };
    Ok((
        size,
        Affine2x3 {
            m: [row(a, b, c), row(d, e, f)],
        },
    ))
}

/// OpenCV anchors an even kernel one cell closer to the right edge.
fn morph_open_binary(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    use crate::retouch::dsp::morphology::binary;
    use pm_render_contract::raster::{BoxWindow, Morphology};
    if k <= 1 {
        return src.to_vec();
    }
    let kernel = BoxWindow::anchored(k);
    let eroded = binary(src, [w, h], kernel, Morphology::Erode);
    binary(&eroded, [w, h], kernel, Morphology::Dilate)
}

fn compute_jw_affine(lm142: &[[f32; 2]], masks: &ViewMasks) -> Option<Affine2x3> {
    let scale_v = VIEW_SIDE as f64 / masks.d;
    let mut loc = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut m00 = 0.0_f64;
    let mut m10 = 0.0_f64;
    let mut m01 = 0.0_f64;
    for y in 0..VIEW_SIDE {
        for x in 0..VIEW_SIDE {
            let i = y * VIEW_SIDE + x;
            if masks.neck_clean_384[i] >= 128 {
                loc[i] = 1;
                m00 += 1.0;
                m10 += x as f64;
                m01 += y as f64;
            }
        }
    }
    if m00 < 16.0 {
        return None;
    }
    let cx = masks.vx + (m10 / m00).round() / scale_v;
    let cy = masks.vy + (m01 / m00).round() / scale_v;

    let [bw, bh] = masks.face_size;
    let radius = bw.max(bh) * 0.5;
    let d_chin = ((f64::from(lm142[89][0]) - f64::from(lm142[125][0]))
        .hypot(f64::from(lm142[89][1]) - f64::from(lm142[125][1])))
    .max(0.0);
    let dx = f64::from(lm142[138][0]) - f64::from(lm142[112][0]);
    let dy = f64::from(lm142[138][1]) - f64::from(lm142[112][1]);
    if d_chin <= 1.0 || (dx.abs() < 1e-4 && dy.abs() < 1e-4) {
        return None;
    }
    let mut angle_deg = (dy / if dx.abs() > 1e-6 { dx } else { 0.001 })
        .atan()
        .to_degrees();
    if dx < 0.0 && dy != 0.0 {
        angle_deg += 180.0;
    }
    let rad = angle_deg.to_radians();
    let alpha = rad.cos();
    let beta = rad.sin();
    // Exact OpenCV getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    let rot = Affine2x3 {
        m: [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
        ],
    };

    let k = ((0.1 * bw * scale_v) as usize).clamp(3, 13);
    let active = morph_open_binary(&loc, VIEW_SIDE, VIEW_SIDE, k);
    let (mut rx_min, mut ry_min) = (f64::INFINITY, f64::INFINITY);
    let (mut rx_max, mut ry_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for y in 0..VIEW_SIDE {
        let sy = masks.vy + y as f64 / scale_v;
        for x in 0..VIEW_SIDE {
            if active[y * VIEW_SIDE + x] == 0 {
                continue;
            }
            let sx = masks.vx + x as f64 / scale_v;
            let [rx, ry] = rot.apply(sx, sy);
            rx_min = rx_min.min(rx);
            ry_min = ry_min.min(ry);
            rx_max = rx_max.max(rx);
            ry_max = ry_max.max(ry);
        }
    }
    if !rx_min.is_finite() {
        return None;
    }
    let (bx, by) = (rx_min.floor(), ry_min.floor());
    let (bcw, bch) = (
        (rx_max.floor() + 1.0 - bx).max(1.0),
        (ry_max.floor() + 1.0 - by).max(1.0),
    );

    let mut l = cx - radius - d_chin;
    let mut t = cy - radius - d_chin;
    let mut r = cx + radius + d_chin;
    let mut b = cy + radius + d_chin;
    if by <= t {
        t = by - 0.5 * d_chin;
    }
    if by + bch >= b {
        b += 0.5 * d_chin;
    }
    if bx <= l {
        l -= 0.5 * d_chin;
    }
    if bx + bcw >= r {
        r += 0.5 * d_chin;
    }
    if l + d_chin < bx {
        l += d_chin;
    }
    if t + d_chin < by {
        t += d_chin;
    }
    if r - d_chin > bx + bcw {
        r -= d_chin;
    }
    if b - d_chin > by + bch {
        b -= d_chin;
    }

    let span = (r - l).max(1.25 * (b - t)).max(32.0);
    let sx = JW_HD_W as f64 / span;
    let sy = JW_HD_H as f64 * 1.25 / span;
    let t_mat = Affine2x3 {
        m: [
            [sx, 0.0, JW_HD_W as f64 * 0.5 - sx * cx],
            [0.0, sy, JW_HD_H as f64 * 0.5 - sy * cy],
        ],
    };
    Some(t_mat.compose(&rot))
}
