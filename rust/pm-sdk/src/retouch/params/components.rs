//! Effective component values shared by sparse execution and its cache keys.
use super::AdjustParams;
use crate::retouch::registry::StageId;
use pm_render_contract::gpu_abi::retouch_constants as blend;

#[derive(Clone, Copy, Debug)]
pub(in crate::retouch) struct SparseSubParams {
    pub(in crate::retouch) wocan_keep: f32,
    pub(in crate::retouch) hair_replacement: f32,
    pub(in crate::retouch) sxb_master: f32,
    pub(in crate::retouch) sxb_cd: f32,
    pub(in crate::retouch) sxb_yy: f32,
    pub(in crate::retouch) blemish_acne: f32,
    pub(in crate::retouch) blemish_spot: f32,
    pub(in crate::retouch) flw_left: f32,
    pub(in crate::retouch) flw_right: f32,
    pub(in crate::retouch) sypt_left: f32,
    pub(in crate::retouch) sypt_right: f32,
    /// Explicit auxiliary-mask weight for low-level QhqProtect compositing.
    /// Document controls only drive the independent group restore.
    pub(in crate::retouch) huxu_protect: f32,
    pub(in crate::retouch) clothes_coarse_top: f32,
    pub(in crate::retouch) clothes_coarse_bottom: f32,
    pub(in crate::retouch) clothes_detail_top: f32,
    pub(in crate::retouch) clothes_detail_bottom: f32,
    pub(in crate::retouch) stereo_wg: f32,
    pub(in crate::retouch) stereo_lk: f32,
    pub(in crate::retouch) eyelid_style: f32,
    pub(in crate::retouch) eyelid_full_removal: bool,
    pub(in crate::retouch) eyelid_width: f32,
    pub(in crate::retouch) eyelid_length: f32,
    pub(in crate::retouch) eyelid_medial_height: f32,
    pub(in crate::retouch) eyelid_lateral_height: f32,
    pub(in crate::retouch) eyelid_medial_length: f32,
    pub(in crate::retouch) eyelid_lateral_length: f32,
}

impl Default for SparseSubParams {
    fn default() -> Self {
        Self {
            wocan_keep: 0.0,
            hair_replacement: 1.0,
            sxb_master: 0.0,
            sxb_cd: 1.0,
            sxb_yy: 0.0,
            blemish_acne: 1.0,
            blemish_spot: 1.0,
            flw_left: 0.0,
            flw_right: 0.0,
            sypt_left: 0.0,
            sypt_right: 0.0,
            huxu_protect: 0.0,
            clothes_coarse_top: 0.0,
            clothes_coarse_bottom: 0.0,
            clothes_detail_top: 0.0,
            clothes_detail_bottom: 0.0,
            stereo_wg: 0.0,
            stereo_lk: 0.0,
            eyelid_style: 0.0,
            eyelid_full_removal: false,
            eyelid_width: 50.0,
            eyelid_length: 50.0,
            eyelid_medial_height: 50.0,
            eyelid_lateral_height: 50.0,
            eyelid_medial_length: 50.0,
            eyelid_lateral_length: 50.0,
        }
    }
}

impl SparseSubParams {
    pub(in crate::retouch) fn from_params(p: &AdjustParams) -> Self {
        let [[clothes_coarse_top, clothes_detail_top], [clothes_coarse_bottom, clothes_detail_bottom]] =
            p.clothes_bands();
        // Preserve the editor's previous crease settings, but don't invalidate
        // a remover-only material when a hidden geometry value changes.
        let eyelid_full_removal = p.full_monolid_mode() && p.retouch_eyelid > 0.0;
        let crease = |value: f32| if eyelid_full_removal { 50.0 } else { value.clamp(0.0, 100.0) };
        let [stereo_wg, stereo_lk] = p.stereo_channels();
        Self {
            wocan_keep: (p.retouch_aegyosal_keep / 100.0).clamp(0.0, 1.0),
            hair_replacement: if p.hair_smooth_degree() > 0.0 {
                p.retouch_hair_remove_frizzy / 100.0
            } else {
                1.0
            },
            sxb_master: (p.retouch_double_chin / 100.0).clamp(0.0, 1.0),
            sxb_cd: (p.retouch_double_chin_fold / 100.0).clamp(0.0, 1.0),
            sxb_yy: (p.retouch_double_chin_shadow / 100.0).clamp(0.0, 1.0),
            blemish_acne: (p.retouch_acne / 100.0).clamp(0.0, 1.0),
            blemish_spot: (p.retouch_spot / 100.0).clamp(0.0, 1.0),
            flw_left: (p
                .retouch_nasolabial_folds
                .max(p.retouch_nasolabial_folds_left)
                / 100.0)
                .clamp(0.0, 1.0),
            flw_right: (p
                .retouch_nasolabial_folds
                .max(p.retouch_nasolabial_folds_right)
                / 100.0)
                .clamp(0.0, 1.0),
            sypt_left: ((p.retouch_eyelid_tape + p.retouch_eyelid_tape_left) / 100.0)
                .clamp(0.0, 1.0),
            sypt_right: ((p.retouch_eyelid_tape + p.retouch_eyelid_tape_right) / 100.0)
                .clamp(0.0, 1.0),
            clothes_coarse_top,
            clothes_coarse_bottom,
            clothes_detail_top,
            clothes_detail_bottom,
            stereo_wg,
            stereo_lk,
            eyelid_style: p.retouch_eyelid_style.clamp(0.0, 100.0),
            eyelid_full_removal,
            eyelid_width: crease(p.retouch_eyelid_width),
            eyelid_length: crease(p.retouch_eyelid_length),
            eyelid_medial_height: crease(p.retouch_eyelid_medial_height),
            eyelid_lateral_height: crease(p.retouch_eyelid_lateral_height),
            eyelid_medial_length: crease(p.retouch_eyelid_medial_length),
            eyelid_lateral_length: crease(p.retouch_eyelid_lateral_length),
            ..Self::default()
        }
    }

    /// Only callers supplying both a QHQ weight and their own auxiliary plane
    /// can request this low-level operation. A cached plane alone has no effect.
    pub(in crate::retouch) fn qhq_weight(self, stage: StageId) -> Option<f32> {
        let weight = self.huxu_protect.clamp(0., 1.);
        (matches!(stage, StageId::BeardShadow | StageId::BeardStubble)
            && weight > blend::QHQ_PROTECT_MIN).then_some(weight)
    }

    pub(in crate::retouch) fn auxiliary_keep(self, stage: usize) -> f32 {
        match StageId::from_index(stage) {
            Some(id @ (StageId::BeardShadow | StageId::BeardStubble)) => {
                self.qhq_weight(id).unwrap_or(0.) * blend::QHQ_PROTECT_STRENGTH
            }
            _ => self.wocan_keep.clamp(0., 1.),
        }
    }

    /// The style byte keeps its legacy value. A separate byte distinguishes
    /// full removal from a role-scaled legacy result at the same degree.
    pub(in crate::retouch) fn eyelid_style_key(self) -> u32 {
        let style = self.eyelid_style.round().clamp(0.0, 100.0) as u8;
        u32::from_le_bytes([style, u8::from(self.eyelid_full_removal), 0, 0])
    }

    pub(in crate::retouch) fn cache_key(self) -> crate::retouch::CompositionKey {
        [
            (self.wocan_keep.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_master.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_cd.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_yy.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_acne.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_spot.clamp(0.0, 1.0) * 1000.0).round() as u32,
            // The stage degree can stay fixed while the weaker side changes.
            self.flw_left.clamp(0.0, 1.0).to_bits(),
            self.flw_right.clamp(0.0, 1.0).to_bits(),
            (self.sypt_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            self.clothes_coarse_top.to_bits(),
            self.clothes_coarse_bottom.to_bits(),
            self.clothes_detail_top.to_bits(),
            self.clothes_detail_bottom.to_bits(),
            self.stereo_wg.to_bits(),
            self.stereo_lk.to_bits(),
            self.eyelid_style_key(),
            (self.eyelid_width.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            self.hair_replacement.to_bits(),
        ]
    }
}
