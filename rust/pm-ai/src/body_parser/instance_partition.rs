//! Geodesic multi-person instance ownership partitioning for semantic `body_parser.onnx` crops.
//!
//! Because v5 `body_parser.onnx` is a semantic (not instance) segmenter, overlapping expanded
//! person crops predict `WholePerson = 1.0` for neighboring people inside each crop box.
//! On multi-person photos (`active_crops >= 2`), this module builds a `~320px` working grid
//! of foreground coverage, skin/clothes semantic state, and proxy RGB, then runs multi-source
//! geodesic Dijkstra from each slot's face interior and skeleton bone anchors.
//!
//! Empty background gaps carry a large barrier (`+500.0`), preventing ownership from jumping
//! across walls/sofas onto disconnected hair or limbs, while RGB color edges and skin-vs-clothes
//! transitions align boundaries tightly along true garment/skin contours.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use anyhow::Result;
use image::RgbImage;
use rayon::prelude::*;

use crate::anatomy::{goliath29, Coco17Keypoint, COCO_KEYPOINT_COUNT};

use super::contract::bilinear;
use super::garment::ClippedEdges;
use super::{PersonCrop, LOCAL_TONE_PERSON_SLOTS};

const GRID_MAX_EDGE: u32 = 512;
const BG_FOREGROUND_THRESHOLD: f32 = 0.20;
const BG_BARRIER_COST: f32 = 2500.0;
const RGB_EDGE_WEIGHT: f32 = 10.0;
const SKIN_CLOTH_WEIGHT: f32 = 2.5;
const WEAK_FG_WEIGHT: f32 = 4.0;
const VALID_REASSIGN_MARGIN: f32 = 120.0;
const POSE_KP_MIN_SCORE: f32 = 0.30;
const ISOLATED_LIMB_MIN_SCORE: f32 = 0.50;
const OWN_SEED_COV_MIN: f32 = 0.50;
const OWN_BONE_COV_MIN: f32 = 0.35;
const EMIT_PRIMARY_COV_MIN: f32 = 0.15;
const GARMENT_GROW_COV_MIN: f32 = 0.50;
const FACE_SEED_THRESHOLD: u8 = 160;
const FACE_EXCLUDE_THRESHOLD: u8 = 140;

const TORSO_KEYPOINTS: [Coco17Keypoint; 4] = [
    Coco17Keypoint::LeftShoulder,
    Coco17Keypoint::RightShoulder,
    Coco17Keypoint::LeftHip,
    Coco17Keypoint::RightHip,
];

const TORSO_BONES: [(Coco17Keypoint, Coco17Keypoint); 6] = [
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::RightShoulder),
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::LeftHip),
    (Coco17Keypoint::RightShoulder, Coco17Keypoint::RightHip),
    (Coco17Keypoint::LeftHip, Coco17Keypoint::RightHip),
    (Coco17Keypoint::Nose, Coco17Keypoint::LeftShoulder),
    (Coco17Keypoint::Nose, Coco17Keypoint::RightShoulder),
];

/// Directed limb chains `(parent -> child)` seeded only when the bone traverses the slot's
/// own foreground without jumping a background gap or entering another person's face box.
const LIMB_CHAINS: [(Coco17Keypoint, Coco17Keypoint); 8] = [
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::LeftElbow),
    (Coco17Keypoint::LeftElbow, Coco17Keypoint::LeftWrist),
    (Coco17Keypoint::RightShoulder, Coco17Keypoint::RightElbow),
    (Coco17Keypoint::RightElbow, Coco17Keypoint::RightWrist),
    (Coco17Keypoint::LeftHip, Coco17Keypoint::LeftKnee),
    (Coco17Keypoint::LeftKnee, Coco17Keypoint::LeftAnkle),
    (Coco17Keypoint::RightHip, Coco17Keypoint::RightKnee),
    (Coco17Keypoint::RightKnee, Coco17Keypoint::RightAnkle),
];

const NEIGHBORS_8: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

#[derive(Debug, Clone, Default)]
pub(super) struct SlotAnchor {
    pub pose_bbox: Option<[f32; 4]>,
    pub keypoints: Option<[[f32; 3]; COCO_KEYPOINT_COUNT]>,
    pub face_bbox: Option<[f32; 4]>,
}

/// Downsampled `~320px` RGB image stored on `ParsedPersons` only for multi-person photos.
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

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    idx: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.idx == other.idx
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Per-slot ownership weight planes on the `~320px` working grid, bilinearly sampled
/// during `ParsedPersons::finish()` and `extend_garment()`.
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
        let active_slots: Vec<usize> = (0..LOCAL_TONE_PERSON_SLOTS)
            .filter(|&s| crops[s].is_some())
            .collect();
        if active_slots.len() < 2 || image_w == 0 || image_h == 0 {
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
        let n = (gw * gh) as usize;
        let num_active = active_slots.len();

        // Exact pixel-center mapping from grid cells to proxy coordinates.
        let grid_px: Vec<u32> = (0..gw)
            .map(|gx| {
                (((gx as f32 + 0.5) * image_w as f32 / gw as f32 - 0.5)
                    .clamp(0.0, (image_w - 1) as f32))
                .round() as u32
            })
            .collect();
        let grid_py: Vec<u32> = (0..gh)
            .map(|gy| {
                (((gy as f32 + 0.5) * image_h as f32 / gh as f32 - 0.5)
                    .clamp(0.0, (image_h - 1) as f32))
                .round() as u32
            })
            .collect();

        let mut union_person = vec![0.0f32; n];
        let mut max_skin = vec![0.0f32; n];
        let mut max_clothes = vec![0.0f32; n];
        // Coverage from each slot's primary crop + face mask (directly emitted in `finish()`).
        let mut primary_cov = vec![vec![0.0f32; n]; num_active];
        // Whether pixel is inside the slot's primary crop rect (used to detect explicit crop rejection).
        let mut in_primary_rect = vec![vec![false; n]; num_active];
        // Whether pixel can be emitted by this slot (either via primary crop/face OR reachable garment).
        let mut slot_emits = vec![vec![false; n]; num_active];
        // Combined coverage emitted by this slot (primary + reachable garment).
        let mut slot_cov = vec![vec![0.0f32; n]; num_active];
        let mut face_interior = vec![vec![0u8; n]; num_active];

        for (k, &slot) in active_slots.iter().enumerate() {
            let mut primary_cloth = vec![0.0f32; n];
            if let Some(crop) = &crops[slot] {
                accumulate_crop_grid(
                    crop,
                    gw,
                    &grid_px,
                    &grid_py,
                    &mut union_person,
                    &mut max_skin,
                    &mut max_clothes,
                    &mut primary_cov[k],
                    &mut primary_cloth,
                    Some(&mut in_primary_rect[k]),
                )?;
            }
            if let Some(fm) = &face_masks[slot] {
                accumulate_face_grid(
                    fm,
                    gw,
                    &grid_px,
                    &grid_py,
                    &mut union_person,
                    &mut max_skin,
                    &mut primary_cov[k],
                    &mut face_interior[k],
                );
            }
            for p in 0..n {
                slot_cov[k][p] = primary_cov[k][p];
                if primary_cov[k][p] >= EMIT_PRIMARY_COV_MIN {
                    slot_emits[k][p] = true;
                }
            }

            // Include ONLY the connected foreground region of `garments` actually reachable
            // from `crops[slot]`'s clipped edge(s), matching `garment.rs::extend_garment`.
            let orig_rect = crops[slot].as_ref().unwrap().rect;
            for (g_slot, crossed, extra) in garments {
                if *g_slot != slot {
                    continue;
                }
                let mut g_person = vec![0.0f32; n];
                let mut g_cloth = vec![0.0f32; n];
                accumulate_crop_grid(
                    extra,
                    gw,
                    &grid_px,
                    &grid_py,
                    &mut union_person,
                    &mut max_skin,
                    &mut max_clothes,
                    &mut g_person,
                    &mut g_cloth,
                    None,
                )?;
                let has_side_clip = crossed.has_person_clip();
                let g_metric: &[f32] = if has_side_clip { &g_person } else { &g_cloth };
                let reachable = trace_reachable_garment(
                    orig_rect,
                    extra.rect,
                    *crossed,
                    gw,
                    gh,
                    &grid_px,
                    &grid_py,
                    &primary_cov[k],
                    &primary_cloth,
                    g_metric,
                );
                for p in 0..n {
                    if reachable[p] {
                        slot_emits[k][p] = true;
                        slot_cov[k][p] = slot_cov[k][p].max(g_metric[p]);
                    }
                }
            }
        }

        let skin_flag: Vec<f32> = (0..n)
            .map(|p| if max_skin[p] > max_clothes[p] { 1.0 } else { 0.0 })
            .collect();

        // Collect per-slot face bounding boxes (expanded slightly for keypoint exclusion).
        let face_boxes: Vec<Option<[f32; 4]>> = active_slots
            .iter()
            .enumerate()
            .map(|(k, &slot)| {
                anchors[slot]
                    .as_ref()
                    .and_then(|a| a.face_bbox)
                    .or_else(|| infer_face_bbox_from_grid(&face_interior[k], gw, gh, &grid_px, &grid_py))
            })
            .collect();

        // Build per-slot seed lists with conflict resolution (face seeds take priority over pose).
        let mut face_seed_owner = vec![u8::MAX; n];
        let mut face_seed_strength = vec![0u8; n];
        for (k, &slot) in active_slots.iter().enumerate() {
            if face_masks[slot].is_some() {
                for p in 0..n {
                    let s = face_interior[k][p];
                    if s >= FACE_SEED_THRESHOLD && s > face_seed_strength[p] {
                        face_seed_strength[p] = s;
                        face_seed_owner[p] = k as u8;
                    }
                }
            } else if let Some([fx0, fy0, fx1, fy1]) = face_boxes[k] {
                let mx = (fx1 - fx0) * 0.15;
                let my = (fy1 - fy0) * 0.15;
                let (x0, x1) = (fx0 + mx, fx1 - mx);
                let (y0, y1) = (fy0 + my, fy1 - my);
                for gy in 0..gh {
                    let py = grid_py[gy as usize] as f32;
                    if py < y0 || py > y1 {
                        continue;
                    }
                    for gx in 0..gw {
                        let px = grid_px[gx as usize] as f32;
                        if px < x0 || px > x1 {
                            continue;
                        }
                        let p = (gy * gw + gx) as usize;
                        if face_seed_owner[p] == u8::MAX {
                            face_seed_owner[p] = k as u8;
                            face_seed_strength[p] = 200;
                        }
                    }
                }
            }
        }

        // Pose seeds: ONLY seed pixels where `slot k`'s OWN primary crop predicts foreground
        // (`primary_cov[k] >= 0.50`) so occluded/mislocated limb keypoints landing on another
        // person's dress (where `crops[k]` itself outputs `0.0`) can NEVER corrupt ownership!
        let mut pose_seed_owner = vec![u8::MAX; n];
        let mut pose_seed_conflict = vec![false; n];
        let mut slot_pose_seeds: Vec<Vec<usize>> = vec![Vec::new(); num_active];

        let in_other_face = |k: usize, px: f32, py: f32, cell: Option<usize>| -> bool {
            if let Some(p) = cell {
                for (j, fi) in face_interior.iter().enumerate() {
                    if j != k && fi[p] >= FACE_EXCLUDE_THRESHOLD {
                        return true;
                    }
                }
            }
            for (j, fbox) in face_boxes.iter().enumerate() {
                if j == k {
                    continue;
                }
                if let Some([x0, y0, x1, y1]) = *fbox {
                    let mx = (x1 - x0) * 0.08;
                    let my = (y1 - y0) * 0.08;
                    if px >= x0 - mx && px <= x1 + mx && py >= y0 - my && py <= y1 + my {
                        return true;
                    }
                }
            }
            false
        };

        // Compact per-slot torso cores from visible shoulders & hips so an isolated
        // (disconnected-bone) limb keypoint of slot `k` cannot plant a seed inside another
        // person's torso core on overlapping poses.
        let torso_cores: Vec<Option<[f32; 4]>> = active_slots
            .iter()
            .map(|&slot| {
                let kps = anchors[slot].as_ref()?.keypoints?;
                let mut pts = Vec::with_capacity(4);
                for kp in TORSO_KEYPOINTS {
                    let p = kps[kp as usize];
                    if p[2] >= POSE_KP_MIN_SCORE {
                        pts.push(p);
                    }
                }
                if pts.len() < 3 {
                    return None;
                }
                let mut x0 = f32::INFINITY;
                let mut y0 = f32::INFINITY;
                let mut x1 = f32::NEG_INFINITY;
                let mut y1 = f32::NEG_INFINITY;
                for p in pts {
                    x0 = x0.min(p[0]);
                    y0 = y0.min(p[1]);
                    x1 = x1.max(p[0]);
                    y1 = y1.max(p[1]);
                }
                let inset_x = (x1 - x0) * 0.10;
                let inset_y = (y1 - y0) * 0.10;
                (x1 - x0 > 4.0 && y1 - y0 > 4.0)
                    .then_some([x0 + inset_x, y0 + inset_y, x1 - inset_x, y1 - inset_y])
            })
            .collect();

        let in_other_torso = |k: usize, px: f32, py: f32| -> bool {
            torso_cores.iter().enumerate().any(|(j, core)| {
                j != k
                    && core.is_some_and(|[x0, y0, x1, y1]| {
                        px >= x0 && px <= x1 && py >= y0 && py <= y1
                    })
            })
        };

        let to_grid = |px: f32, py: f32| -> Option<(usize, usize)> {
            if !px.is_finite() || !py.is_finite() {
                return None;
            }
            if px < 0.0 || py < 0.0 || px >= image_w as f32 || py >= image_h as f32 {
                return None;
            }
            let gx = (((px + 0.5) * gw as f32 / image_w as f32 - 0.5)
                .round()
                .clamp(0.0, (gw - 1) as f32)) as usize;
            let gy = (((py + 0.5) * gh as f32 / image_h as f32 - 0.5)
                .round()
                .clamp(0.0, (gh - 1) as f32)) as usize;
            Some((gx, gy))
        };

        for (k, &slot) in active_slots.iter().enumerate() {
            let Some(anchor) = anchors[slot].as_ref() else {
                continue;
            };
            let Some(kps) = anchor.keypoints else {
                continue;
            };
            let own_cov = &primary_cov[k];
            let has_own_fg = |gx: usize, gy: usize| -> bool {
                let p = gy * gw as usize + gx;
                own_cov[p] >= OWN_SEED_COV_MIN
            };
            let kp_ok = |kp: Coco17Keypoint, min_score: f32| -> Option<(usize, usize)> {
                let [x, y, score] = kps[kp as usize];
                if score < min_score {
                    return None;
                }
                let (gx, gy) = to_grid(x, y)?;
                let p = gy * gw as usize + gx;
                if in_other_face(k, x, y, Some(p)) || !has_own_fg(gx, gy) {
                    return None;
                }
                Some((gx, gy))
            };

            let mut add_seed = |p: usize| {
                if face_seed_owner[p] != u8::MAX && face_seed_owner[p] as usize != k {
                    return;
                }
                if own_cov[p] < OWN_SEED_COV_MIN {
                    return;
                }
                slot_pose_seeds[k].push(p);
            };

            // 1. Seed core torso joints directly.
            for kp in TORSO_KEYPOINTS {
                if let Some((gx, gy)) = kp_ok(kp, POSE_KP_MIN_SCORE) {
                    add_seed(gy * gw as usize + gx);
                }
            }

            // Rasterize bone only through this slot's own foreground (never across gaps or
            // pixels rejected by `crops[k]`).
            let rasterize_bone = |a: (usize, usize),
                                  b: (usize, usize),
                                  max_bg_run: usize,
                                  out: &mut Vec<usize>|
             -> bool {
                let dx = b.0 as f32 - a.0 as f32;
                let dy = b.1 as f32 - a.1 as f32;
                let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
                let mut pts = Vec::with_capacity(steps + 1);
                let mut bg_run = 0usize;
                let mut bg_total = 0usize;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let gx = (a.0 as f32 + dx * t).round().clamp(0.0, (gw - 1) as f32) as usize;
                    let gy = (a.1 as f32 + dy * t).round().clamp(0.0, (gh - 1) as f32) as usize;
                    let p = gy * gw as usize + gx;
                    let px = grid_px[gx] as f32;
                    let py = grid_py[gy] as f32;
                    if in_other_face(k, px, py, Some(p)) {
                        return false;
                    }
                    if own_cov[p] < OWN_BONE_COV_MIN {
                        bg_run += 1;
                        bg_total += 1;
                        if bg_run > max_bg_run {
                            return false;
                        }
                    } else {
                        bg_run = 0;
                        if own_cov[p] >= OWN_SEED_COV_MIN {
                            pts.push(p);
                        }
                    }
                }
                if bg_total * 5 > steps + 1 {
                    return false;
                }
                out.extend_from_slice(&pts);
                true
            };

            let mut bone_pts = Vec::new();
            // 2. Torso & neck bones.
            for (ka, kb) in TORSO_BONES {
                if let (Some(a), Some(b)) = (kp_ok(ka, POSE_KP_MIN_SCORE), kp_ok(kb, POSE_KP_MIN_SCORE)) {
                    bone_pts.clear();
                    if rasterize_bone(a, b, 2, &mut bone_pts) {
                        for &p in &bone_pts {
                            add_seed(p);
                        }
                    }
                }
            }

            // 3. Limb chains (shoulders -> elbows -> wrists, hips -> knees -> ankles).
            let mut connected = [false; COCO_KEYPOINT_COUNT];
            for kp in TORSO_KEYPOINTS {
                if kp_ok(kp, POSE_KP_MIN_SCORE).is_some() {
                    connected[kp as usize] = true;
                }
            }
            for (parent, child) in LIMB_CHAINS {
                let child_pt = kp_ok(child, POSE_KP_MIN_SCORE);
                if let (true, Some(a), Some(b)) = (
                    connected[parent as usize],
                    kp_ok(parent, POSE_KP_MIN_SCORE),
                    child_pt,
                ) {
                    bone_pts.clear();
                    if rasterize_bone(a, b, 1, &mut bone_pts) {
                        connected[child as usize] = true;
                        for &p in &bone_pts {
                            add_seed(p);
                        }
                        add_seed(b.1 * gw as usize + b.0);
                    }
                } else if let Some((gx, gy)) = kp_ok(child, ISOLATED_LIMB_MIN_SCORE) {
                    let [x, y, _] = kps[child as usize];
                    let in_own_box = anchor.pose_bbox.is_some_and(|b| {
                        x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
                    });
                    if in_own_box && !in_other_torso(k, x, y) {
                        connected[child as usize] = true;
                        add_seed(gy * gw as usize + gx);
                    }
                }
            }
        }

        for (k, seeds) in slot_pose_seeds.iter().enumerate() {
            for &p in seeds {
                if pose_seed_owner[p] == u8::MAX {
                    pose_seed_owner[p] = k as u8;
                } else if pose_seed_owner[p] as usize != k {
                    pose_seed_conflict[p] = true;
                }
            }
        }

        let mut per_slot_seeds: Vec<Vec<usize>> = vec![Vec::new(); num_active];
        for p in 0..n {
            let fo = face_seed_owner[p];
            if fo != u8::MAX {
                per_slot_seeds[fo as usize].push(p);
                continue;
            }
            let po = pose_seed_owner[p];
            if po != u8::MAX && !pose_seed_conflict[p] {
                per_slot_seeds[po as usize].push(p);
            }
        }

        // Fallback seed if any active slot had neither face nor reliable pose keypoints.
        for (k, &slot) in active_slots.iter().enumerate() {
            if !per_slot_seeds[k].is_empty() {
                continue;
            }
            let rect = anchors[slot]
                .as_ref()
                .and_then(|a| a.pose_bbox)
                .unwrap_or_else(|| {
                    let r = crops[slot].as_ref().unwrap().rect;
                    [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32]
                });
            let cx = 0.5 * (rect[0] + rect[2]);
            let cy = 0.5 * (rect[1] + rect[3]);
            let mut best: Option<(f32, usize)> = None;
            for gy in 0..gh {
                let dy = grid_py[gy as usize] as f32 - cy;
                for gx in 0..gw {
                    let p = (gy * gw + gx) as usize;
                    if primary_cov[k][p] < 0.5 || face_seed_owner[p] != u8::MAX {
                        continue;
                    }
                    let dx = grid_px[gx as usize] as f32 - cx;
                    let d2 = dx * dx + dy * dy;
                    if best.is_none_or(|(bd, _)| d2 < bd) {
                        best = Some((d2, p));
                    }
                }
            }
            if let Some((_, p)) = best {
                per_slot_seeds[k].push(p);
            }
        }

        // Run parallel geodesic Dijkstra per active slot.
        let gw_i = gw as i32;
        let gh_i = gh as i32;
        let gw_u = gw as usize;
        let dists: Vec<Vec<f32>> = per_slot_seeds
            .par_iter()
            .map(|seeds| {
                let mut dist = vec![f32::INFINITY; n];
                let mut heap = BinaryHeap::with_capacity(seeds.len().saturating_mul(4).max(256));
                for &s in seeds {
                    if dist[s] > 0.0 {
                        dist[s] = 0.0;
                        heap.push(HeapItem {
                            dist: 0.0,
                            idx: s as u32,
                        });
                    }
                }
                while let Some(HeapItem { dist: d, idx }) = heap.pop() {
                    let u = idx as usize;
                    if d > dist[u] {
                        continue;
                    }
                    let ux = (u % gw_u) as i32;
                    let uy = (u / gw_u) as i32;
                    let rgb_u = rgb[u];
                    let skin_u = skin_flag[u];
                    for (dx, dy, step_len) in NEIGHBORS_8 {
                        let vx = ux + dx;
                        let vy = uy + dy;
                        if vx < 0 || vx >= gw_i || vy < 0 || vy >= gh_i {
                            continue;
                        }
                        let v = vy as usize * gw_u + vx as usize;
                        let fg_v = union_person[v];
                        let diag_pinch = dx != 0
                            && dy != 0
                            && union_person[uy as usize * gw_u + vx as usize] < BG_FOREGROUND_THRESHOLD
                            && union_person[vy as usize * gw_u + ux as usize] < BG_FOREGROUND_THRESHOLD;
                        let edge_cost = if fg_v < BG_FOREGROUND_THRESHOLD || diag_pinch {
                            step_len * BG_BARRIER_COST
                        } else {
                            let dr = rgb_u[0] - rgb[v][0];
                            let dg = rgb_u[1] - rgb[v][1];
                            let db = rgb_u[2] - rgb[v][2];
                            let rgb_dist = (dr * dr + dg * dg + db * db).sqrt();
                            let skin_diff = (skin_u - skin_flag[v]).abs();
                            step_len
                                * (1.0
                                    + RGB_EDGE_WEIGHT * rgb_dist
                                    + SKIN_CLOTH_WEIGHT * skin_diff
                                    + WEAK_FG_WEIGHT * (1.0 - fg_v))
                        };
                        let nd = d + edge_cost;
                        if nd < dist[v] {
                            dist[v] = nd;
                            heap.push(HeapItem {
                                dist: nd,
                                idx: v as u32,
                            });
                        }
                    }
                }
                dist
            })
            .collect();

        // Assign hard geodesic owner per pixel.
        // Only slots that can actually emit foreground at `p` (`slot_emits[k][p]`) should claim
        // foreground pixels — never let a slot whose own `body_parser` rejected `p` (`0.0`) steal
        // `p` from a slot that genuinely predicted it (which would punch a hole in `所有人`).
        let mut winner = vec![u8::MAX; n];
        for p in 0..n {
            let mut global_best: Option<(usize, f32)> = None;
            let mut valid_best: Option<(usize, f32)> = None;
            for k in 0..num_active {
                let d = dists[k][p];
                if !d.is_finite() {
                    continue;
                }
                if global_best.is_none_or(|(_, bd)| d < bd) {
                    global_best = Some((k, d));
                }
                if slot_emits[k][p] && valid_best.is_none_or(|(_, bd)| d < bd) {
                    valid_best = Some((k, d));
                }
            }
            if let Some((gk, gd)) = global_best {
                if slot_emits[gk][p] {
                    winner[p] = gk as u8;
                } else if let Some((vk, vd)) = valid_best {
                    // Never teleport ownership across a background gap or across another person's
                    // entire body via a distant knee/hem contact. Allow reassignment only when
                    // `vk` is within a bounded continuous geodesic margin of `gk` (and on explicit
                    // rejection, require `vk` to predict solid foreground rather than a faint fringe).
                    let vk_crossed_extra_bg = vd >= gd + BG_BARRIER_COST * 0.80;
                    let gk_explicitly_rejected =
                        in_primary_rect[gk][p] && primary_cov[gk][p] < 0.15;
                    let within_normal_margin =
                        vd < gd + VALID_REASSIGN_MARGIN && vd < gd * 1.8 + 40.0;
                    let within_reject_margin = gk_explicitly_rejected
                        && slot_cov[vk][p] >= 0.70
                        && vd < gd + VALID_REASSIGN_MARGIN * 1.8
                        && vd < gd * 2.2 + 60.0;
                    if !vk_crossed_extra_bg && (within_normal_margin || within_reject_margin) {
                        winner[p] = vk as u8;
                    } else {
                        winner[p] = gk as u8;
                    }
                } else {
                    winner[p] = gk as u8;
                }
            }
        }

        // Convert to per-slot ownership weights (`0.0` / `1.0`), adding a 1-grid-cell (~3px at
        // proxy res) one-sided overlap ONLY along foreground pixels where two distinct owners
        // physically touch. Pick the side whose primary crop has full coverage (`>= 0.85 * union`)
        // on the opposite boundary cell so `max_s (w_s * cov_s)` stays completely seamless in
        // `所有人`, `一键主体`, and `背景 (AI)` with ZERO dip or gap.
        let mut weights = vec![vec![0.0f32; n]; num_active];
        for p in 0..n {
            let w = winner[p] as usize;
            if w < num_active {
                weights[w][p] = 1.0;
            }
        }
        for gy in 0..gh_i {
            for gx in 0..gw_i {
                let p = gy as usize * gw_u + gx as usize;
                let a = winner[p] as usize;
                if a >= num_active || union_person[p] < BG_FOREGROUND_THRESHOLD {
                    continue;
                }
                for (dx, dy, _) in NEIGHBORS_8 {
                    let nx = gx + dx;
                    let ny = gy + dy;
                    if nx < 0 || nx >= gw_i || ny < 0 || ny >= gh_i {
                        continue;
                    }
                    let q = ny as usize * gw_u + nx as usize;
                    let b = winner[q] as usize;
                    if b >= num_active || b == a || union_person[q] < BG_FOREGROUND_THRESHOLD {
                        continue;
                    }
                    // Never stamp a 1-cell overlap across a diagonal background pinch.
                    if dx != 0
                        && dy != 0
                        && union_person[gy as usize * gw_u + nx as usize] < BG_FOREGROUND_THRESHOLD
                        && union_person[ny as usize * gw_u + gx as usize] < BG_FOREGROUND_THRESHOLD
                    {
                        continue;
                    }
                    if a < b {
                        let b_strong_on_p = primary_cov[b][p] >= 0.85 * union_person[p];
                        let a_strong_on_q = primary_cov[a][q] >= 0.85 * union_person[q];
                        if b_strong_on_p {
                            weights[b][p] = 1.0;
                        } else if a_strong_on_q {
                            weights[a][q] = 1.0;
                        } else if slot_cov[b][p] >= slot_cov[a][q] && slot_cov[b][p] >= 0.50 * union_person[p] {
                            weights[b][p] = 1.0;
                        } else if slot_cov[a][q] >= 0.50 * union_person[q] {
                            weights[a][q] = 1.0;
                        }
                    }
                }
            }
        }

        let mut slot_to_plane = [None; LOCAL_TONE_PERSON_SLOTS];
        for (k, &slot) in active_slots.iter().enumerate() {
            slot_to_plane[slot] = Some(k as u8);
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

#[allow(clippy::too_many_arguments)]
fn trace_reachable_garment(
    orig_rect: [u32; 4],
    extra_rect: [u32; 4],
    crossed: ClippedEdges,
    gw: u32,
    gh: u32,
    grid_px: &[u32],
    grid_py: &[u32],
    primary_person: &[f32],
    primary_cloth: &[f32],
    garment_metric: &[f32],
) -> Vec<bool> {
    let n = (gw * gh) as usize;
    let mut visited = vec![false; n];
    let [ox0, oy0, ox1, oy1] = orig_rect;
    let [ex0, ey0, ex1, ey1] = extra_rect;
    let has_side_clip = crossed.has_person_clip();
    let start_y = if has_side_clip {
        ey0
    } else {
        oy1.saturating_sub((oy1 - oy0).div_ceil(4))
    };

    // Find grid coordinate bounds corresponding to `orig_rect` clipped borders.
    let gx_in = |gx: u32| grid_px[gx as usize] >= ox0 && grid_px[gx as usize] < ox1;
    let gy_in = |gy: u32| grid_py[gy as usize] >= oy0 && grid_py[gy as usize] < oy1;
    let gx_lo = (0..gw).find(|&gx| gx_in(gx));
    let gx_hi = (0..gw).rev().find(|&gx| gx_in(gx));
    let gy_lo = (0..gh).find(|&gy| gy_in(gy));
    let gy_hi = (0..gh).rev().find(|&gy| gy_in(gy));

    let mut queue = VecDeque::new();
    for gy in 0..gh {
        let py = grid_py[gy as usize];
        if py < start_y || py >= ey1 {
            continue;
        }
        for gx in 0..gw {
            let px = grid_px[gx as usize];
            if px < ex0 || px >= ex1 {
                continue;
            }
            let p = (gy * gw + gx) as usize;
            if garment_metric[p] < GARMENT_GROW_COV_MIN {
                continue;
            }
            let on_bottom = crossed.bottom
                && gy_hi == Some(gy)
                && gx_in(gx)
                && primary_cloth[p] >= GARMENT_GROW_COV_MIN;
            let on_top = crossed.top
                && gy_lo == Some(gy)
                && gx_in(gx)
                && primary_person[p] >= GARMENT_GROW_COV_MIN;
            let on_left = crossed.left
                && gx_lo == Some(gx)
                && gy_in(gy)
                && primary_person[p] >= GARMENT_GROW_COV_MIN;
            let on_right = crossed.right
                && gx_hi == Some(gx)
                && gy_in(gy)
                && primary_person[p] >= GARMENT_GROW_COV_MIN;
            if on_bottom || on_top || on_left || on_right {
                visited[p] = true;
                queue.push_back((gx, gy));
            }
        }
    }

    while let Some((gx, gy)) = queue.pop_front() {
        for (nx, ny) in [
            (gx.wrapping_sub(1), gy),
            (gx + 1, gy),
            (gx, gy.wrapping_sub(1)),
            (gx, gy + 1),
        ] {
            if nx >= gw || ny >= gh {
                continue;
            }
            let px = grid_px[nx as usize];
            let py = grid_py[ny as usize];
            if px < ex0 || px >= ex1 || py < start_y || py >= ey1 {
                continue;
            }
            let q = (ny * gw + nx) as usize;
            if !visited[q] && garment_metric[q] >= GARMENT_GROW_COV_MIN {
                visited[q] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    visited
}

#[allow(clippy::too_many_arguments)]
fn accumulate_crop_grid(
    crop: &PersonCrop,
    gw: u32,
    grid_px: &[u32],
    grid_py: &[u32],
    union_person: &mut [f32],
    max_skin: &mut [f32],
    max_clothes: &mut [f32],
    out_person: &mut [f32],
    out_clothes: &mut [f32],
    mut in_rect: Option<&mut [bool]>,
) -> Result<()> {
    let [x0, y0, x1, y1] = crop.rect;
    let cw = x1 - x0;
    let ch = y1 - y0;
    let out_w = crop.out_width as usize;
    let plane = out_w * crop.out_height as usize;

    let mut xs: Vec<(usize, (usize, usize, f32))> = Vec::new();
    for (gx, &px) in grid_px.iter().enumerate() {
        if px >= x0 && px < x1 {
            let tap = crop
                .geometry
                .output_axis(px - x0, cw, crop.out_width, false)?;
            xs.push((gx, tap));
        }
    }
    if xs.is_empty() {
        return Ok(());
    }
    for (gy, &py) in grid_py.iter().enumerate() {
        if py < y0 || py >= y1 {
            continue;
        }
        let yt = crop
            .geometry
            .output_axis(py - y0, ch, crop.out_height, true)?;
        let row = gy * gw as usize;
        for &(gx, xt) in &xs {
            let p = row + gx;
            if let Some(flags) = in_rect.as_deref_mut() {
                flags[p] = true;
            }
            let person_z = bilinear(&crop.task_logits, out_w, plane, goliath29::TASK_PERSON, xt, yt);
            let person = crop.calibration.probability(goliath29::TASK_PERSON, person_z)?;
            let skin_z =
                bilinear(&crop.task_logits, out_w, plane, goliath29::TASK_BODY_SKIN, xt, yt);
            let skin = crop
                .calibration
                .probability(goliath29::TASK_BODY_SKIN, skin_z)?
                .min(person);
            let cloth_z =
                bilinear(&crop.task_logits, out_w, plane, goliath29::TASK_CLOTHES, xt, yt);
            let cloth = crop
                .calibration
                .probability(goliath29::TASK_CLOTHES, cloth_z)?
                .min(person);
            if person > out_person[p] {
                out_person[p] = person;
            }
            if cloth > out_clothes[p] {
                out_clothes[p] = cloth;
            }
            if person > union_person[p] {
                union_person[p] = person;
            }
            if skin > max_skin[p] {
                max_skin[p] = skin;
            }
            if cloth > max_clothes[p] {
                max_clothes[p] = cloth;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_face_grid(
    face: &crate::parser::FaceMask,
    gw: u32,
    grid_px: &[u32],
    grid_py: &[u32],
    union_person: &mut [f32],
    max_skin: &mut [f32],
    out_person: &mut [f32],
    face_interior: &mut [u8],
) {
    let [fx0, fy0, side] = face.rect;
    let fx1 = fx0 + side;
    let fy1 = fy0 + side;
    let fw = face.width as usize;
    let fh = face.height as usize;
    for (gy, &py) in grid_py.iter().enumerate() {
        if py < fy0 || py >= fy1 {
            continue;
        }
        let my = (((py - fy0) as u64 * fh as u64) / side.max(1) as u64)
            .min(fh.saturating_sub(1) as u64) as usize;
        let row = gy * gw as usize;
        for (gx, &px) in grid_px.iter().enumerate() {
            if px < fx0 || px >= fx1 {
                continue;
            }
            let mx = (((px - fx0) as u64 * fw as u64) / side.max(1) as u64)
                .min(fw.saturating_sub(1) as u64) as usize;
            let parts = face.soft_parts[my * fw + mx];
            let all_face = parts[crate::parser::SOFT_ALL_FACE];
            let face_skin = parts[crate::parser::SOFT_FACE_SKIN] as f32 / 255.0;
            let neck = parts[crate::parser::SOFT_NECK] as f32 / 255.0;
            let hair = parts[crate::parser::SOFT_HAIR] as f32 / 255.0;
            let hat = parts[crate::parser::SOFT_HAT] as f32 / 255.0;
            let cov = (all_face as f32 / 255.0).max(neck).max(hair).max(hat);
            let p = row + gx;
            if cov > out_person[p] {
                out_person[p] = cov;
            }
            if cov > union_person[p] {
                union_person[p] = cov;
            }
            let sk = face_skin.max(neck);
            if sk > max_skin[p] {
                max_skin[p] = sk;
            }
            if all_face > face_interior[p] {
                face_interior[p] = all_face;
            }
        }
    }
}

fn infer_face_bbox_from_grid(
    face_interior: &[u8],
    gw: u32,
    gh: u32,
    grid_px: &[u32],
    grid_py: &[u32],
) -> Option<[f32; 4]> {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for gy in 0..gh {
        let py = grid_py[gy as usize];
        let row = (gy * gw) as usize;
        for gx in 0..gw {
            if face_interior[row + gx as usize] >= FACE_EXCLUDE_THRESHOLD {
                let px = grid_px[gx as usize];
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
    }
    (min_x < max_x && min_y < max_y).then_some([
        min_x as f32,
        min_y as f32,
        max_x as f32,
        max_y as f32,
    ])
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
