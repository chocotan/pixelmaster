//! Geodesic ownership for overlapping person crops. Active planes follow logical
//! slot order, including unassociated bodies. Cells use the same pixel centers
//! during coverage projection and seed selection.

mod assignment;
mod coverage;
mod seeds;

use anyhow::Result;
use image::RgbImage;
use crate::anatomy::{goliath29, Coco17Keypoint, COCO_KEYPOINT_COUNT};

use super::contract::bilinear;
use super::garment::ClippedEdges;
use super::{PersonCrop, LOCAL_TONE_PERSON_SLOTS};

const GRID_MAX_EDGE: u32 = 512;

#[derive(Debug, Clone, Default)]
pub(super) struct SlotAnchor {
    pub pose_bbox: Option<[f32; 4]>,
    pub keypoints: Option<[[f32; 3]; COCO_KEYPOINT_COUNT]>,
    pub face_bbox: Option<[f32; 4]>,
}

/// RGB guidance on the ownership grid, retained only for multiple people.
pub(super) struct ProxyRgb {
    gw: u32,
    gh: u32,
    /// Normalized `[0.0, 1.0]` RGB per grid cell (`gw * gh`).
    rgb: Vec<[f32; 3]>,
}

impl ProxyRgb {
    pub(super) fn from_image(img: &RgbImage) -> Self {
        let (iw, ih) = img.dimensions();
        let (gw, gh) = grid_dims(iw, ih);
        let mut rgb = vec![[0.0f32; 3]; (gw * gh) as usize];
        let raw = img.as_raw();
        let iw_us = iw as usize;
        for gy in 0..gh {
            let y0 = ((gy as u64 * ih as u64) / gh as u64) as usize;
            let y1 = ((((gy + 1) as u64 * ih as u64).div_ceil(gh as u64)) as usize)
                .clamp(y0 + 1, ih as usize);
            for gx in 0..gw {
                let x0 = ((gx as u64 * iw as u64) / gw as u64) as usize;
                let x1 = ((((gx + 1) as u64 * iw as u64).div_ceil(gw as u64)) as usize)
                    .clamp(x0 + 1, iw_us);
                let mut sum = [0u64; 3];
                let mut cnt = 0u64;
                for y in y0..y1 {
                    let row = y * iw_us;
                    for x in x0..x1 {
                        let off = (row + x) * 3;
                        sum[0] += raw[off] as u64;
                        sum[1] += raw[off + 1] as u64;
                        sum[2] += raw[off + 2] as u64;
                        cnt += 1;
                    }
                }
                let inv = 1.0 / (cnt.max(1) as f32 * 255.0);
                rgb[(gy * gw + gx) as usize] = [
                    sum[0] as f32 * inv,
                    sum[1] as f32 * inv,
                    sum[2] as f32 * inv,
                ];
            }
        }
        Self { gw, gh, rgb }
    }
}

fn grid_dims(iw: u32, ih: u32) -> (u32, u32) {
    let max_dim = iw.max(ih);
    if max_dim <= GRID_MAX_EDGE {
        (iw.max(1), ih.max(1))
    } else {
        let scale = GRID_MAX_EDGE as f64 / max_dim as f64;
        (
            ((iw as f64 * scale).round() as u32).max(1),
            ((ih as f64 * scale).round() as u32).max(1),
        )
    }
}

struct ActiveOwner<'a> {
    slot: usize,
    crop: &'a PersonCrop,
    face: Option<&'a crate::parser::FaceMask>,
    anchor: Option<&'a SlotAnchor>,
}

struct Grid {
    image_w: u32,
    image_h: u32,
    gw: u32,
    gh: u32,
    px: Vec<u32>,
    py: Vec<u32>,
}

impl Grid {
    fn new(image_w: u32, image_h: u32, gw: u32, gh: u32) -> Self {
        let centers = |image: u32, grid: u32| {
            (0..grid)
                .map(|i| {
                    (((i as f32 + 0.5) * image as f32 / grid as f32 - 0.5)
                        .clamp(0.0, (image - 1) as f32))
                    .round() as u32
                })
                .collect()
        };
        Self {
            image_w,
            image_h,
            gw,
            gh,
            px: centers(image_w, gw),
            py: centers(image_h, gh),
        }
    }

    fn len(&self) -> usize {
        (self.gw * self.gh) as usize
    }
}

/// Per-slot weights sampled bilinearly during face fusion and garment extension.
pub(super) struct OwnershipMap {
    image_w: u32,
    image_h: u32,
    gw: u32,
    gh: u32,
    slot_to_plane: [Option<u8>; LOCAL_TONE_PERSON_SLOTS],
    weights: Vec<Vec<f32>>,
}

impl OwnershipMap {
    pub(super) fn build(
        image_w: u32,
        image_h: u32,
        proxy_rgb: Option<&ProxyRgb>,
        crops: &[Option<PersonCrop>; LOCAL_TONE_PERSON_SLOTS],
        garments: &[(usize, ClippedEdges, PersonCrop)],
        face_masks: &[Option<crate::parser::FaceMask>; LOCAL_TONE_PERSON_SLOTS],
        anchors: &[Option<SlotAnchor>; LOCAL_TONE_PERSON_SLOTS],
    ) -> Result<Option<Self>> {
        let owners: Vec<_> = crops
            .iter()
            .enumerate()
            .filter_map(|(slot, crop)| {
                Some(ActiveOwner {
                    slot,
                    crop: crop.as_ref()?,
                    face: face_masks[slot].as_ref(),
                    anchor: anchors[slot].as_ref(),
                })
            })
            .collect();
        if owners.len() < 2 || image_w == 0 || image_h == 0 {
            return Ok(None);
        }

        let (gw, gh, fallback_rgb);
        let rgb: &[[f32; 3]] = if let Some(p) = proxy_rgb {
            gw = p.gw;
            gh = p.gh;
            &p.rgb
        } else {
            let dims = grid_dims(image_w, image_h);
            gw = dims.0;
            gh = dims.1;
            fallback_rgb = vec![[0.5f32; 3]; (gw * gh) as usize];
            &fallback_rgb
        };
        let grid = Grid::new(image_w, image_h, gw, gh);
        let coverage = coverage::Coverage::collect(&grid, &owners, garments)?;
        let seeds = seeds::resolve(&grid, &owners, &coverage.slots);
        let weights = grid.assign(&coverage, &seeds, rgb);

        let mut slot_to_plane = [None; LOCAL_TONE_PERSON_SLOTS];
        for (plane, owner) in owners.iter().enumerate() {
            slot_to_plane[owner.slot] = Some(plane as u8);
        }

        Ok(Some(Self {
            image_w,
            image_h,
            gw,
            gh,
            slot_to_plane,
            weights,
        }))
    }

    #[inline]
    pub(super) fn sample_weight(&self, slot: usize, x: u32, y: u32) -> f32 {
        let Some(plane_idx) = self.slot_to_plane.get(slot).copied().flatten() else {
            return 1.0;
        };
        let plane = &self.weights[plane_idx as usize];
        let fx = ((x as f32 + 0.5) * self.gw as f32 / self.image_w as f32 - 0.5)
            .clamp(0.0, (self.gw - 1) as f32);
        let fy = ((y as f32 + 0.5) * self.gh as f32 / self.image_h as f32 - 0.5)
            .clamp(0.0, (self.gh - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.gw as usize - 1);
        let y1 = (y0 + 1).min(self.gh as usize - 1);
        let gw = self.gw as usize;
        let w00 = plane[y0 * gw + x0];
        let w10 = plane[y0 * gw + x1];
        let w01 = plane[y1 * gw + x0];
        let w11 = plane[y1 * gw + x1];
        if w00 == w10 && w00 == w01 && w00 == w11 {
            return w00;
        }
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let top = w00 + (w10 - w00) * tx;
        let bot = w01 + (w11 - w01) * tx;
        (top + (bot - top) * ty).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_parser::contract::{Calibration, CropGeometry, OUTPUT_HW};

    fn synthetic_crop(
        rect: [u32; 4],
        person_fn: impl Fn(u32, u32) -> f32,
    ) -> PersonCrop {
        let out_w = OUTPUT_HW[1];
        let out_h = OUTPUT_HW[0];
        let plane = (out_w * out_h) as usize;
        let geom = CropGeometry::new(rect[2] - rect[0], rect[3] - rect[1]).unwrap();
        let mut task_logits = vec![-20.0f32; goliath29::TASK_LOGITS * plane];
        let [rh, rw] = geom.resized_hw;
        let [pl, pt, _, _] = geom.pad_ltrb;
        let cw = rect[2] - rect[0];
        let ch = rect[3] - rect[1];
        for oy in 0..out_h {
            let iy = ((oy as f32 + 0.5) * 2.0 - pt as f32) / (rh.max(1) as f32) * ch as f32;
            let py = (rect[1] as f32 + iy).round().clamp(0.0, 10_000.0) as u32;
            for ox in 0..out_w {
                let ix = ((ox as f32 + 0.5) * 2.0 - pl as f32) / (rw.max(1) as f32) * cw as f32;
                let px = (rect[0] as f32 + ix).round().clamp(0.0, 10_000.0) as u32;
                let p = person_fn(px, py).clamp(1e-5, 1.0 - 1e-5);
                let logit = (p / (1.0 - p)).ln();
                let idx = (oy * out_w + ox) as usize;
                task_logits[goliath29::TASK_PERSON * plane + idx] = logit;
                task_logits[goliath29::TASK_CLOTHES * plane + idx] = logit;
            }
        }
        PersonCrop {
            rect,
            classes: vec![0u8; plane],
            logits: vec![0.0f32; goliath29::NUM_CLASSES * plane],
            task_logits,
            out_width: out_w,
            out_height: out_h,
            geometry: geom,
            calibration: Calibration {
                a: [1.0; 4],
                b: [0.0; 4],
            },
        }
    }

    #[test]
    fn distant_slot_cannot_teleport_across_background_gap_onto_neighbor_fringe() {
        // Reproduces 383A0158.CR3: Slot 1 (left person x=40..120) and Slot 0 (right person x=220..300)
        // separated by an empty background gap (x=124..219). Slot 0's crop overlaps x=100..320 and
        // predicts 0.35 on Slot 1's right silhouette fringe (x=120..123) where Slot 1 predicts 0.12.
        // Slot 0 MUST NOT teleport across the gap onto x=120..123 or bleed onto x=115..119!
        let (iw, ih) = (320u32, 200u32);
        let img = RgbImage::from_pixel(iw, ih, image::Rgb([60, 60, 60]));
        let proxy = ProxyRgb::from_image(&img);

        let crop0 = synthetic_crop([100, 10, 320, 190], |x, y| {
            if !(20..180).contains(&y) {
                return 0.0;
            }
            if (220..300).contains(&x) {
                0.98
            } else if (100..120).contains(&x) {
                0.95
            } else if (120..=123).contains(&x) {
                0.35
            } else {
                0.0
            }
        });
        let crop1 = synthetic_crop([20, 10, 160, 190], |x, y| {
            if !(20..180).contains(&y) {
                return 0.0;
            }
            if (40..120).contains(&x) {
                0.98
            } else if (120..=123).contains(&x) {
                0.12
            } else {
                0.0
            }
        });

        let mut crops: [Option<PersonCrop>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        crops[0] = Some(crop0);
        crops[1] = Some(crop1);
        let face_masks: [Option<crate::parser::FaceMask>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        let mut anchors: [Option<SlotAnchor>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        anchors[0] = Some(SlotAnchor {
            pose_bbox: Some([220.0, 20.0, 300.0, 180.0]),
            keypoints: None,
            face_bbox: Some([245.0, 30.0, 275.0, 65.0]),
        });
        anchors[1] = Some(SlotAnchor {
            pose_bbox: Some([40.0, 20.0, 120.0, 180.0]),
            keypoints: None,
            face_bbox: Some([65.0, 30.0, 95.0, 65.0]),
        });

        let own = OwnershipMap::build(iw, ih, Some(&proxy), &crops, &[], &face_masks, &anchors)
            .unwrap()
            .expect("multi-person ownership map");

        // Slot 0 must have ZERO weight on Slot 1's body AND right silhouette fringe!
        for x in 105..=123 {
            let w0 = own.sample_weight(0, x, 100);
            assert!(
                w0 < 0.01,
                "Slot 0 teleported across background gap to x={x}: w0={w0}"
            );
        }
        // Slot 0 still owns its own body solidly, Slot 1 owns its own body solidly.
        assert!(own.sample_weight(0, 260, 100) > 0.99);
        assert!(own.sample_weight(1, 80, 100) > 0.99);
    }

    #[test]
    fn knee_connected_slot_cannot_walk_up_body_to_steal_neighbors_upper_hair_fringe() {
        // Exact 383A0158.CR3 topology: two seated people touch at the knees (y=260..360)
        // while separated by a dark gap at head/torso (y=30..259). Slot 0's expanded crop
        // overlaps Slot 1's right hair edge (x=120..124, y=60..140) and predicts 0.50 where
        // Slot 1 predicts 0.12. Even though a continuous foreground path exists via the knees,
        // Slot 0 must NOT walk up Slot 1's entire body to steal Slot 1's upper hair fringe!
        let (iw, ih) = (320u32, 380u32);
        let img = RgbImage::from_fn(iw, ih, |x, y| {
            // Distinct colors for Slot 1 vs Slot 0 clothes to mirror real RGB edges along knees
            if x < 160 {
                image::Rgb([20 + (y % 40) as u8, 25, 30])
            } else {
                image::Rgb([210, 175, 110])
            }
        });
        let proxy = ProxyRgb::from_image(&img);

        let crop0 = synthetic_crop([100, 10, 320, 370], |x, y| {
            if !(30..360).contains(&y) {
                return 0.0;
            }
            if (260..360).contains(&y) && (40..300).contains(&x) {
                0.98
            } else if (210..300).contains(&x) {
                0.98
            } else if (100..120).contains(&x) {
                0.95
            } else if (120..=124).contains(&x) && (60..140).contains(&y) {
                0.50
            } else {
                0.0
            }
        });
        let crop1 = synthetic_crop([20, 10, 175, 370], |x, y| {
            if !(30..360).contains(&y) {
                return 0.0;
            }
            if (260..360).contains(&y) && (40..175).contains(&x) {
                0.98
            } else if (40..120).contains(&x) {
                0.98
            } else if (120..=124).contains(&x) && (60..140).contains(&y) {
                0.12
            } else {
                0.0
            }
        });

        let mut crops: [Option<PersonCrop>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        crops[0] = Some(crop0);
        crops[1] = Some(crop1);
        let face_masks: [Option<crate::parser::FaceMask>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        let mut anchors: [Option<SlotAnchor>; LOCAL_TONE_PERSON_SLOTS] =
            std::array::from_fn(|_| None);
        anchors[0] = Some(SlotAnchor {
            pose_bbox: Some([210.0, 30.0, 300.0, 360.0]),
            keypoints: None,
            face_bbox: Some([240.0, 40.0, 275.0, 85.0]),
        });
        anchors[1] = Some(SlotAnchor {
            pose_bbox: Some([40.0, 30.0, 120.0, 360.0]),
            keypoints: None,
            face_bbox: Some([65.0, 40.0, 100.0, 85.0]),
        });

        let own = OwnershipMap::build(iw, ih, Some(&proxy), &crops, &[], &face_masks, &anchors)
            .unwrap()
            .expect("multi-person ownership map");

        for x in 105..=124 {
            let w0 = own.sample_weight(0, x, 100);
            assert!(
                w0 < 0.01,
                "Slot 0 walked up via knees to steal Slot 1 upper hair fringe at x={x}: w0={w0}"
            );
        }
        assert!(own.sample_weight(0, 255, 310) > 0.99);
        assert!(own.sample_weight(1, 80, 310) > 0.99);
    }
}
