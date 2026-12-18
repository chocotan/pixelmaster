use anyhow::Result;
use pm_ai::body_parser::{
    LocalToneSemantic, LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
};
use pm_ai::pose::PoseInstance;

use crate::retouch::features::Context;

const BOUND_SCAN_CLASSES: [LocalToneSemantic; 4] = [
    LocalToneSemantic::Clothes,
    LocalToneSemantic::FaceSkin,
    LocalToneSemantic::BodySkin,
    LocalToneSemantic::Hair,
];

/// Clamp a desired square `(cx, cy, side)` strictly inside `[0, w] x [0, h]` without aspect distortion.
#[inline]
pub(in crate::retouch::features) fn clamp_square_to_source(
    cx: f64,
    cy: f64,
    side: f64,
    w: f64,
    h: f64,
) -> [f64; 4] {
    let s = side.min(w.min(h)).max(1.0);
    let x0 = (cx - s * 0.5).clamp(0.0, (w - s).max(0.0));
    let y0 = (cy - s * 0.5).clamp(0.0, (h - s).max(0.0));
    [x0, y0, (x0 + s).min(w), (y0 + s).min(h)]
}

impl Context {
    pub(in crate::retouch::features) fn project_raw_bound(
        &self,
        slot: usize,
        cls_idx: usize,
        exp: f64,
    ) -> Option<[u32; 4]> {
        let [l, t, r, b] = self.raw_bounds[slot][cls_idx];
        if r <= l || b <= t {
            return None;
        }
        let a = &self.analysis;
        let (w, h) = (a.proxy_width as f64, a.proxy_height as f64);
        self.project(
            [
                l as f64 * a.source_width as f64 / w,
                t as f64 * a.source_height as f64 / h,
                r as f64 * a.source_width as f64 / w,
                b as f64 * a.source_height as f64 / h,
            ],
            exp,
        )
    }

    /// Scan `local_tone_bank` once for all 4 slots and the 4 semantic classes
    /// (`Clothes`, `FaceSkin`, `BodySkin`, `Hair`) so `Context::new` avoids 24+ full-bank passes.
    pub(in crate::retouch::features) fn scan_semantic_bounds(&self) -> [[[usize; 4]; 4]; 4] {
        let a = &self.analysis;
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let mut bounds = [[[w, h, 0, 0]; 4]; 4];
        let Some(bank) = a.local_tone_bank.as_deref() else {
            return bounds;
        };
        for y in 0..h {
            let row = y * w * LOCAL_TONE_CHANNELS;
            for x in 0..w {
                let px = row + x * LOCAL_TONE_CHANNELS;
                for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                    let sbase = px + slot * LOCAL_TONE_SEMANTICS;
                    for (ci, &sem) in BOUND_SCAN_CLASSES.iter().enumerate() {
                        if bank[sbase + sem as usize] > 12 {
                            let b = &mut bounds[slot][ci];
                            if x < b[0] {
                                b[0] = x;
                            }
                            if y < b[1] {
                                b[1] = y;
                            }
                            if x + 1 > b[2] {
                                b[2] = x + 1;
                            }
                            if y + 1 > b[3] {
                                b[3] = y + 1;
                            }
                        }
                    }
                }
            }
        }
        bounds
    }

    pub(in crate::retouch::features) fn project(
        &self,
        source: [f64; 4],
        expansion: f64,
    ) -> Option<[u32; 4]> {
        let bounds = match self.geometry.project_source_rect(source) {
            Ok(bounds) => bounds?,
            Err(error) => {
                *self.projection_error.lock().unwrap() = Some(error.to_string());
                return None;
            }
        };
        let [l, t, r, b] = bounds;
        let left = l * self.canvas.0 as f64;
        let right = r * self.canvas.0 as f64;
        let top = t * self.canvas.1 as f64;
        let bottom = b * self.canvas.1 as f64;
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

    /// Project a rectangular source box directly to output canvas pixels without forcing a square.
    pub(in crate::retouch::features) fn project_rect(&self, source: [f64; 4]) -> Option<[u32; 4]> {
        let bounds = match self.geometry.project_source_rect(source) {
            Ok(bounds) => bounds?,
            Err(error) => {
                *self.projection_error.lock().unwrap() = Some(error.to_string());
                return None;
            }
        };
        let [l, t, r, b] = bounds;
        let rect = [
            (l * self.canvas.0 as f64).floor().clamp(0.0, self.canvas.0 as f64) as u32,
            (t * self.canvas.1 as f64).floor().clamp(0.0, self.canvas.1 as f64) as u32,
            (r * self.canvas.0 as f64).ceil().clamp(0.0, self.canvas.0 as f64) as u32,
            (b * self.canvas.1 as f64).ceil().clamp(0.0, self.canvas.1 as f64) as u32,
        ];
        (rect[2] > rect[0] && rect[3] > rect[1]).then_some(rect)
    }

    pub(in crate::retouch::features) fn check_projection(&self) -> Result<()> {
        if let Some(error) = self.projection_error.lock().unwrap().take() {
            anyhow::bail!("当前局部特征无法可靠投影人像几何：{error}");
        }
        Ok(())
    }

    /// Analysis points are source pixel-center indices; ROI coordinates are boundaries.
    pub(crate) fn source_to_output(&self, xy: [f64; 2]) -> Option<[f64; 2]> {
        let p = [xy[0] as f32 + 0.5, xy[1] as f32 + 0.5];
        match self.geometry.source_to_output_norm(p[0], p[1]) {
            Ok((u, v)) => Some([u as f64, v as f64]),
            Err(_) if !self.geometry.source_is_visible(p) => None,
            Err(error) => {
                *self.projection_error.lock().unwrap() = Some(error.to_string());
                None
            }
        }
    }

    #[inline]
    pub(in crate::retouch::features) fn output_to_warped_source(&self, x: f64, y: f64) -> [f64; 2] {
        self.geometry.output_to_source_boundary([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ])
    }

    pub(crate) fn pose_for_slot(&self, slot: usize, face_id: i32) -> Option<&PoseInstance> {
        let faces = &self.analysis.context.faces;
        let poses = &self.analysis.context.poses;
        if poses.is_empty() {
            return None;
        }
        let face_idx = usize::try_from(face_id).ok();
        let face_opt = face_idx.and_then(|id| faces.get(id));
        face_idx
            .and_then(|fid| poses.iter().find(|p| p.face_index == Some(fid)))
            .or_else(|| {
                face_opt
                    .and_then(|f| f.person_id)
                    .and_then(|pid| poses.iter().find(|p| p.person_id == pid))
            })
            .or_else(|| poses.iter().find(|p| p.person_id as usize == slot))
            .or_else(|| (poses.len() == 1 && slot == 0).then(|| &poses[0]))
    }
}
