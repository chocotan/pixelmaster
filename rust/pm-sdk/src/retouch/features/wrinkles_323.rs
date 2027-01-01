//! Eight facial wrinkle controls share one prediction per face. Combine the
//! overlapping soft selectors on the aligned grid and project the result once.

mod alignment;
mod cache;
mod detect;
mod filters;
mod material;
mod overlap;
mod partition;
mod projection;
mod selectors;

use crate::retouch::params::SparseSubParams;
use crate::retouch::registry::StageId;
#[cfg(test)]
use crate::CancellationToken;
pub(crate) use cache::clear_shared_cache;
pub(in crate::retouch) use material::WrinkleMaterial;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

#[cfg(test)]
use self::{
    filters::euclidean_distance_transform_outside, partition::build_anatomical_pou_1024,
    selectors::select_flw_combined,
};
#[cfg(test)]
use crate::Frame;
#[cfg(test)]
use pm_ai::wrinkles_323::{WRINKLES_323_PIXELS, WRINKLES_323_SIDE};
#[cfg(test)]
use std::fs;

const NOSTRIL_RING_IDX: [usize; 7] = [62, 63, 64, 57, 69, 70, 71];
const POU_ZONE_COUNT: usize = 9;

const POU_IDX_TTW: usize = 0;
const POU_IDX_CZW: usize = 1;
const POU_IDX_YZW: usize = 2;
const POU_IDX_BBW: usize = 3;
const POU_IDX_LJW: usize = 4;
const POU_IDX_MOW: usize = 5;
const POU_IDX_ZZW: usize = 6;
const POU_IDX_FLW_L: usize = 7;
const POU_IDX_FLW_R: usize = 8;

type Points194 = [[f32; 2]; 194];

// Bind stage identity and mask slot together. Neither follows execution order.
macro_rules! define_zones {
    ($($zone:ident => $stage:ident, $plane:ident);+ $(;)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in crate::retouch) enum Wrinkle323Zone { $($zone),+ }

        impl Wrinkle323Zone {
            const ALL: &'static [Self] = &[$(Self::$zone),+];

            pub(in crate::retouch) const fn from_stage_id(id: StageId) -> Option<Self> {
                match id {
                    $(StageId::$stage => Some(Self::$zone),)+
                    _ => None,
                }
            }

            pub(in crate::retouch) const fn to_stage_id(self) -> StageId {
                match self { $(Self::$zone => StageId::$stage),+ }
            }

            fn mask_indices(self) -> (usize, Option<usize>) {
                let primary = match self { $(Self::$zone => $plane),+ };
                (primary, (self == Self::Flw).then_some(POU_IDX_FLW_R))
            }
        }
    };
}

define_zones! {
    Ttw => ForeheadWrinkles, POU_IDX_TTW;
    Czw => FrownWrinkles, POU_IDX_CZW;
    Yzw => CrowFeet, POU_IDX_YZW;
    Bbw => NasalWrinkles, POU_IDX_BBW;
    Ljw => CheekWrinkles, POU_IDX_LJW;
    Mow => MarionetteLines, POU_IDX_MOW;
    Zzw => PerioralWrinkles, POU_IDX_ZZW;
    Flw => NasolabialFolds, POU_IDX_FLW_L;
}

impl Wrinkle323Zone {
    fn gains(self, degree: f32, sub: SparseSubParams) -> (f32, f32) {
        match self {
            Self::Flw => (
                wrinkle_gain(sub.flw_left, false),
                wrinkle_gain(sub.flw_right, false),
            ),
            Self::Ttw | Self::Czw | Self::Mow => (wrinkle_gain(degree / 100.0, true), 0.0),
            Self::Yzw | Self::Bbw | Self::Ljw | Self::Zzw => {
                (wrinkle_gain(degree / 100.0, false), 0.0)
            }
        }
    }
}

#[inline]
fn wrinkle_gain(strength: f32, linear: bool) -> f32 {
    let x = strength.clamp(0.0, 1.0);
    if x <= 0.001 {
        return 0.0;
    }
    if linear {
        return x;
    }
    let s = x * x;
    // The worker checks the effective gain again before dispatching the zone.
    if s <= 0.001 {
        return 0.0;
    }
    if s > 0.4 && s < 0.8 {
        let t = (s - 0.4) / 0.4;
        return 0.4 + 0.4 * (t * t * (3.0 - 2.0 * t));
    }
    s
}

/// Completed source and output bytes used by frame and strip projection.
struct FaceWrinkle323 {
    rect: [u32; 4],
    roi_src: Arc<Vec<u8>>,
    out_roi: Vec<u8>,
}

pub(in crate::retouch) struct Wrinkles323Stage {
    faces: Vec<FaceWrinkle323>,
    full: [u32; 2],
}

fn write_correction(out: &mut [u8], source: &[u8], delta_q16: &[i16], gain: f32) {
    let scale = gain * (1.0_f32 / 16.0_f32);
    out.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let d = f32::from(delta_q16[i]) * scale;
        *dst = (f32::from(source[i]) + d).round().clamp(0.0, 255.0) as u8;
    });
}

impl Wrinkles323Stage {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(pm_ai::wrinkles_323::is_installed)
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        self.full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_stage_id_roundtrip() {
        for z in [
            Wrinkle323Zone::Ttw,
            Wrinkle323Zone::Czw,
            Wrinkle323Zone::Yzw,
            Wrinkle323Zone::Bbw,
            Wrinkle323Zone::Ljw,
            Wrinkle323Zone::Mow,
            Wrinkle323Zone::Zzw,
            Wrinkle323Zone::Flw,
        ] {
            assert_eq!(Wrinkle323Zone::from_stage_id(z.to_stage_id()), Some(z));
        }
    }

    #[test]
    fn euclidean_dt_matches_bruteforce_and_handles_empty() {
        let (w, h) = (17, 13);
        let empty = vec![0u8; w * h];
        assert!(euclidean_distance_transform_outside(&empty, w, h)
            .iter()
            .all(|&v| v > 1e5));

        let mut mask = vec![0u8; w * h];
        let seeds = [(3usize, 4usize), (11, 2), (9, 10)];
        for &(sx, sy) in &seeds {
            mask[sy * w + sx] = 255;
        }
        let dt = euclidean_distance_transform_outside(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = seeds
                    .iter()
                    .map(|&(sx, sy)| (x as f32 - sx as f32).hypot(y as f32 - sy as f32))
                    .fold(f32::INFINITY, f32::min);
                assert!((dt[y * w + x] - best).abs() < 1e-4, "mismatch at ({x},{y})");
            }
        }
    }

    #[test]
    fn pou_partition_of_unity_and_zero_core_overlap_on_pinned_template() {
        let tpl_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/retouch/face_wrinkles.template.bin");
        if !tpl_path.exists() {
            return;
        }
        let raw = fs::read(&tpl_path).expect("read template");
        assert_eq!(raw.len(), 194 * 8);
        let mut tpl: Points194 = [[0.0; 2]; 194];
        for (v, bytes) in tpl.iter_mut().flatten().zip(raw.chunks_exact(4)) {
            *v = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        let (w_pou, organ_allow) = build_anatomical_pou_1024(&tpl);
        let npix = WRINKLES_323_PIXELS;

        // 1. Exact algebraic Partition of Unity: sum_z W_z(x, y) == 1.0 everywhere.
        let mut min_sum = f32::INFINITY;
        let mut max_sum = f32::NEG_INFINITY;
        for i in 0..npix {
            let s: f32 = (0..POU_ZONE_COUNT).map(|z| w_pou[z][i]).sum();
            min_sum = min_sum.min(s);
            max_sum = max_sum.max(s);
        }
        assert!(
            min_sum >= 0.999_99 && max_sum <= 1.000_01,
            "PoU sum drifted: [{min_sum}, {max_sum}]"
        );

        // 2. Zero core territory overlap (W_z > 0.50) across all 8 semantic zones,
        //    and every zone (including Ljw!) has substantial core area.
        let mut w8: Vec<Vec<f32>> = vec![
            w_pou[POU_IDX_TTW].clone(),
            w_pou[POU_IDX_CZW].clone(),
            w_pou[POU_IDX_YZW].clone(),
            w_pou[POU_IDX_BBW].clone(),
            w_pou[POU_IDX_LJW].clone(),
            w_pou[POU_IDX_MOW].clone(),
            w_pou[POU_IDX_ZZW].clone(),
        ];
        let w_flw: Vec<f32> = w_pou[POU_IDX_FLW_L]
            .iter()
            .zip(&w_pou[POU_IDX_FLW_R])
            .map(|(&l, &r)| l + r)
            .collect();
        w8.push(w_flw);

        for (zi, w) in w8.iter().enumerate() {
            let core_px = w.iter().filter(|&&v| v > 0.5).count();
            assert!(core_px > 5_000, "zone {zi} core unexpectedly small: {core_px}");
        }
        for a in 0..8 {
            for b in (a + 1)..8 {
                let both = w8[a]
                    .iter()
                    .zip(&w8[b])
                    .filter(|&(&va, &vb)| va > 0.5 && vb > 0.5)
                    .count();
                assert_eq!(both, 0, "zones {a} and {b} core overlapped on {both} pixels");
            }
        }

        // 3. Organ guard protects outer-lip center and eye centers.
        let lip_cx = (tpl[73..95].iter().map(|p| p[0]).sum::<f32>() / 22.0 / 1.5).round() as usize;
        let lip_cy = (tpl[73..95].iter().map(|p| p[1]).sum::<f32>() / 22.0 / 1.5).round() as usize;
        assert!(
            organ_allow[lip_cy * WRINKLES_323_SIDE + lip_cx] < 0.05,
            "lip center must be protected by organ guard"
        );
    }

    #[test]
    fn select_flw_combined_is_continuous_and_preserves_three_lobes() {
        let n = WRINKLES_323_SIDE;
        let gate = vec![1.0_f32; n * n];
        let c6 = vec![0.0_f32; n * n];

        // 1. Small perturbation around c4 = 0.5 must produce a tiny, continuous envelope change
        //    (no binary threshold jump at 128/255).
        let mut c4_lo = vec![0.0_f32; n * n];
        let mut c4_hi = vec![0.0_f32; n * n];
        for y in 400..440 {
            for x in 300..340 {
                c4_lo[y * n + x] = 0.49;
                c4_hi[y * n + x] = 0.51;
            }
        }
        let env_lo = select_flw_combined(&gate, &c4_lo, &c6);
        let env_hi = select_flw_combined(&gate, &c4_hi, &c6);
        let max_jump = env_lo
            .iter()
            .zip(&env_hi)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_jump < 0.15,
            "select_flw_combined jumped discontinuously around c4=0.5: max_jump={max_jump:.4}"
        );
        assert!(
            env_lo[420 * n + 320] > 0.5 && env_hi[420 * n + 320] > 0.5,
            "envelope at c4≈0.5 should remain active without binary dropout"
        );

        // 2. Fragmented 3-component nasolabial folds must keep all 3 lobes (no 2-largest drop!).
        let mut c4_three = vec![0.0_f32; n * n];
        let lobes = [
            (260..310, 420..470), // large lobe 1
            (700..750, 420..470), // large lobe 2
            (270..295, 540..565), // smaller lower fragment (3rd component)
        ];
        for (xr, yr) in lobes {
            for y in yr {
                for x in xr.clone() {
                    c4_three[y * n + x] = 0.90;
                }
            }
        }
        let env_three = select_flw_combined(&gate, &c4_three, &c6);
        assert!(
            env_three[445 * n + 285] > 0.9,
            "lobe 1 must be preserved"
        );
        assert!(
            env_three[445 * n + 725] > 0.9,
            "lobe 2 must be preserved"
        );
        assert!(
            env_three[552 * n + 282] > 0.9,
            "3rd fragmented lobe must NOT be dropped: got {:.4}",
            env_three[552 * n + 282]
        );
    }

    #[test]
    fn project_conserves_energy_on_downscale_without_nn_aliasing() {
        // 1-px vertical stripe (alternating +40 / 0 u8 delta) across a 64×64 ROI on a 64×64 full
        // image. Downscaled 2× to 32×32, nearest-neighbor would either drop the entire stripe (0)
        // or double it (+40); exact area-averaging yields +20 everywhere and conserves energy!
        let full = [64u32, 64u32];
        let (rw, rh) = (64usize, 64usize);
        let roi_src = vec![100u8; rw * rh * 3];
        let mut out_roi = roi_src.clone();
        for y in 0..rh {
            for x in 0..rw {
                if x % 2 == 0 {
                    let k = (y * rw + x) * 3;
                    out_roi[k] = 140;
                    out_roi[k + 1] = 120;
                    out_roi[k + 2] = 60;
                }
            }
        }
        let stage = Wrinkles323Stage {
            faces: vec![FaceWrinkle323 {
                rect: [0, 0, 64, 64],
                roi_src: Arc::new(roi_src),
                out_roi,
            }],
            full,
        };

        // Test `project` (u8 RGBA Frame) at 2× downscale.
        let mut frame = Frame {
            width: 32,
            height: 32,
            rgba: vec![100u8; 32 * 32 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        let cancel = CancellationToken::default();
        stage
            .project(&mut frame, [32, 32], [0, 0], &cancel)
            .expect("project 2x downscale");
        for px in frame.rgba.chunks_exact(4) {
            assert_eq!(px[0], 120, "expected area-averaged R=120, got {}", px[0]);
            assert_eq!(px[1], 110, "expected area-averaged G=110, got {}", px[1]);
            assert_eq!(px[2], 80, "expected area-averaged B=80, got {}", px[2]);
        }

        // Test `project_rgb_f32` at non-integer downscale (64 -> 37): total integrated delta
        // energy must match the full-res mean (+20/255, +10/255, -20/255) without aliasing!
        let (dw, dh) = (37usize, 37usize);
        let base = 100.0_f32 / 255.0_f32;
        let mut rgb = vec![base; dw * dh * 3];
        stage
            .project_rgb_f32(&mut rgb, dw, 0, dh, [dw as u32, dh as u32], [0, 0])
            .expect("project_rgb_f32 non-integer downscale");
        let mut mean_d = [0.0_f64; 3];
        for px in rgb.chunks_exact(3) {
            for c in 0..3 {
                mean_d[c] += (px[c] - base) as f64 * 255.0;
            }
        }
        let npix = (dw * dh) as f64;
        for c in 0..3 {
            mean_d[c] /= npix;
        }
        assert!(
            (mean_d[0] - 20.0).abs() < 0.05
                && (mean_d[1] - 10.0).abs() < 0.05
                && (mean_d[2] + 20.0).abs() < 0.05,
            "non-integer downscale did not conserve delta energy: mean_d={mean_d:?}"
        );
    }
}
