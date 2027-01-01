//! Effective component values shared by sparse execution and its cache keys.
use super::{stereo_channels, AdjustParams};

#[derive(Clone, Copy, Debug)]
pub(in crate::retouch) struct SparseSubParams {
    pub(in crate::retouch) wocan_keep: f32,
    pub(in crate::retouch) sxb_master: f32,
    pub(in crate::retouch) sxb_cd: f32,
    pub(in crate::retouch) sxb_yy: f32,
    pub(in crate::retouch) blemish_acne: f32,
    pub(in crate::retouch) blemish_spot: f32,
    pub(in crate::retouch) flw_left: f32,
    pub(in crate::retouch) flw_right: f32,
    pub(in crate::retouch) sypt_left: f32,
    pub(in crate::retouch) sypt_right: f32,
    pub(in crate::retouch) huxu_protect: f32,
    pub(in crate::retouch) clothes_coarse_top: f32,
    pub(in crate::retouch) clothes_coarse_bottom: f32,
    pub(in crate::retouch) clothes_detail_top: f32,
    pub(in crate::retouch) clothes_detail_bottom: f32,
    pub(in crate::retouch) stereo_wg: f32,
    pub(in crate::retouch) stereo_lk: f32,
    pub(in crate::retouch) eyelid_style: f32,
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
        let [stereo_wg, stereo_lk] = stereo_channels(p);
        Self {
            wocan_keep: (p.retouch_aegyosal_keep / 100.0).clamp(0.0, 1.0),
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
            huxu_protect: (p.retouch_beard_protect / 100.0).clamp(0.0, 1.0),
            clothes_coarse_top,
            clothes_coarse_bottom,
            clothes_detail_top,
            clothes_detail_bottom,
            stereo_wg,
            stereo_lk,
            eyelid_style: p.retouch_eyelid_style.clamp(0.0, 100.0),
            eyelid_width: p.retouch_eyelid_width.clamp(0.0, 100.0),
            eyelid_length: p.retouch_eyelid_length.clamp(0.0, 100.0),
            eyelid_medial_height: p.retouch_eyelid_medial_height.clamp(0.0, 100.0),
            eyelid_lateral_height: p.retouch_eyelid_lateral_height.clamp(0.0, 100.0),
            eyelid_medial_length: p.retouch_eyelid_medial_length.clamp(0.0, 100.0),
            eyelid_lateral_length: p.retouch_eyelid_lateral_length.clamp(0.0, 100.0),
        }
    }

    pub(in crate::retouch) fn cache_key(self) -> [u32; 24] {
        [
            (self.wocan_keep.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_master.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_cd.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_yy.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_acne.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_spot.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.huxu_protect.clamp(0.0, 1.0) * 1000.0).round() as u32,
            self.clothes_coarse_top.to_bits(),
            self.clothes_coarse_bottom.to_bits(),
            self.clothes_detail_top.to_bits(),
            self.clothes_detail_bottom.to_bits(),
            (self.stereo_wg.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.stereo_lk.clamp(0.0, 1.0) * 1000.0).round() as u32,
            self.eyelid_style.round().clamp(0.0, 100.0) as u32,
            (self.eyelid_width.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_length.clamp(0.0, 100.0) * 10.0).round() as u32,
        ]
    }
}
