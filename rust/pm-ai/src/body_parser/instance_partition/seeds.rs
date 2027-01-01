//! Resolve face seeds before pose seeds. Competing pose seeds are discarded,
//! and a slot without either kind can still start inside its primary foreground.
use super::*;
use coverage::SlotCoverage;

const POSE_KP_MIN_SCORE: f32 = 0.30;
const ISOLATED_LIMB_MIN_SCORE: f32 = 0.50;
const OWN_SEED_COV_MIN: f32 = 0.50;
const OWN_BONE_COV_MIN: f32 = 0.35;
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

type Bounds = [f32; 4];
type Cell = (usize, usize);
type Keypoints = [[f32; 3]; COCO_KEYPOINT_COUNT];

pub(super) fn resolve(
    grid: &Grid,
    owners: &[ActiveOwner<'_>],
    coverage: &[SlotCoverage],
) -> Vec<Vec<usize>> {
    let face_boxes: Vec<_> = owners
        .iter()
        .zip(coverage)
        .map(|(owner, slot)| {
            owner
                .anchor
                .and_then(|a| a.face_bbox)
                .or_else(|| grid.face_bounds(&slot.face_interior))
        })
        .collect();
    let face_seeds = grid.face_seeds(owners, coverage, &face_boxes);
    let torso_cores: Vec<_> = owners
        .iter()
        .map(|owner| torso_core(owner.anchor?.keypoints.as_ref()?))
        .collect();
    let geometry = SeedGeometry {
        grid,
        coverage,
        face_boxes: &face_boxes,
        torso_cores: &torso_cores,
        face_seeds: &face_seeds,
    };
    let mut poses = Vec::with_capacity(owners.len());
    for (k, owner) in owners.iter().enumerate() {
        let seeds = match owner.anchor {
            Some(anchor) => geometry.pose_seeds(k, anchor),
            _ => Vec::new(),
        };
        poses.push(seeds);
    }
    let mut seeds = resolve_conflicts(&face_seeds, &poses);
    for (k, owner) in owners.iter().enumerate() {
        if seeds[k].is_empty() {
            if let Some(point) = grid.fallback_seed(owner, &coverage[k], &face_seeds) {
                seeds[k].push(point);
            }
        }
    }
    seeds
}

fn resolve_conflicts(face_seed_owner: &[u8], slot_pose_seeds: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = face_seed_owner.len();
    let num_active = slot_pose_seeds.len();
    let mut pose_seed_owner = vec![u8::MAX; n];
    let mut pose_seed_conflict = vec![false; n];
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
    per_slot_seeds
}

fn torso_core(kps: &Keypoints) -> Option<Bounds> {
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
    (x1 - x0 > 4.0 && y1 - y0 > 4.0).then_some([
        x0 + inset_x,
        y0 + inset_y,
        x1 - inset_x,
        y1 - inset_y,
    ])
}

impl Grid {
    fn face_bounds(&self, face_interior: &[u8]) -> Option<Bounds> {
        let (gw, gh, grid_px, grid_py) = (self.gw, self.gh, &self.px, &self.py);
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

    fn face_seeds(
        &self,
        owners: &[ActiveOwner<'_>],
        coverage: &[SlotCoverage],
        face_boxes: &[Option<Bounds>],
    ) -> Vec<u8> {
        let (gw, gh, grid_px, grid_py) = (self.gw, self.gh, &self.px, &self.py);
        let n = self.len();
        let mut face_seed_owner = vec![u8::MAX; n];
        let mut face_seed_strength = vec![0u8; n];
        for (k, owner) in owners.iter().enumerate() {
            if owner.face.is_some() {
                for p in 0..n {
                    let s = coverage[k].face_interior[p];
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
        face_seed_owner
    }

    fn nearest_cell(&self, px: f32, py: f32) -> Option<Cell> {
        let (gw, gh, image_w, image_h) = (self.gw, self.gh, self.image_w, self.image_h);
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
    }

    fn fallback_seed(
        &self,
        owner: &ActiveOwner<'_>,
        coverage: &SlotCoverage,
        face_seed_owner: &[u8],
    ) -> Option<usize> {
        let (gw, gh, grid_px, grid_py) = (self.gw, self.gh, &self.px, &self.py);
        let rect = owner
            .anchor
            .and_then(|a| a.pose_bbox)
            .unwrap_or_else(|| owner.crop.rect.map(|v| v as f32));
        let cx = 0.5 * (rect[0] + rect[2]);
        let cy = 0.5 * (rect[1] + rect[3]);
        let mut best: Option<(f32, usize)> = None;
        for gy in 0..gh {
            let dy = grid_py[gy as usize] as f32 - cy;
            for gx in 0..gw {
                let p = (gy * gw + gx) as usize;
                if coverage.primary[p] < OWN_SEED_COV_MIN || face_seed_owner[p] != u8::MAX {
                    continue;
                }
                let dx = grid_px[gx as usize] as f32 - cx;
                let d2 = dx * dx + dy * dy;
                if best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, p));
                }
            }
        }
        best.map(|(_, point)| point)
    }
}

struct SeedGeometry<'a> {
    grid: &'a Grid,
    coverage: &'a [SlotCoverage],
    face_boxes: &'a [Option<Bounds>],
    torso_cores: &'a [Option<Bounds>],
    face_seeds: &'a [u8],
}

impl SeedGeometry<'_> {
    fn in_other_face(&self, k: usize, px: f32, py: f32, p: usize) -> bool {
        for (j, owner) in self.coverage.iter().enumerate() {
            if j != k && owner.face_interior[p] >= FACE_EXCLUDE_THRESHOLD {
                return true;
            }
        }
        for (j, fbox) in self.face_boxes.iter().enumerate() {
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
    }

    fn in_other_torso(&self, k: usize, px: f32, py: f32) -> bool {
        self.torso_cores.iter().enumerate().any(|(j, core)| {
            j != k
                && core.is_some_and(|[x0, y0, x1, y1]| px >= x0 && px <= x1 && py >= y0 && py <= y1)
        })
    }

    // Do not emit any points until the entire segment passes the gap and face checks.
    fn bone(&self, k: usize, a: Cell, b: Cell, max_bg_run: usize) -> Option<Vec<usize>> {
        let (gw, gh) = (self.grid.gw, self.grid.gh);
        let (grid_px, grid_py) = (&self.grid.px, &self.grid.py);
        let own_cov = &self.coverage[k].primary;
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
            if self.in_other_face(k, px, py, p) {
                return None;
            }
            if own_cov[p] < OWN_BONE_COV_MIN {
                bg_run += 1;
                bg_total += 1;
                if bg_run > max_bg_run {
                    return None;
                }
            } else {
                bg_run = 0;
                if own_cov[p] >= OWN_SEED_COV_MIN {
                    pts.push(p);
                }
            }
        }
        if bg_total * 5 > steps + 1 {
            return None;
        }
        Some(pts)
    }

    fn pose_seeds(&self, k: usize, anchor: &SlotAnchor) -> Vec<usize> {
        let Some(kps) = anchor.keypoints.as_ref() else {
            return Vec::new();
        };
        let gw = self.grid.gw;
        let own_cov = &self.coverage[k].primary;
        let mut seeds = Vec::new();
        let has_own_fg = |gx: usize, gy: usize| -> bool {
            let p = gy * gw as usize + gx;
            own_cov[p] >= OWN_SEED_COV_MIN
        };
        let kp_ok = |kp: Coco17Keypoint, min_score: f32| -> Option<(usize, usize)> {
            let [x, y, score] = kps[kp as usize];
            if score < min_score {
                return None;
            }
            let (gx, gy) = self.grid.nearest_cell(x, y)?;
            let p = gy * gw as usize + gx;
            if self.in_other_face(k, x, y, p) || !has_own_fg(gx, gy) {
                return None;
            }
            Some((gx, gy))
        };

        let mut add_seed = |p: usize| {
            if self.face_seeds[p] != u8::MAX && self.face_seeds[p] as usize != k {
                return;
            }
            if own_cov[p] < OWN_SEED_COV_MIN {
                return;
            }
            seeds.push(p);
        };

        // 1. Seed core torso joints directly.
        for kp in TORSO_KEYPOINTS {
            if let Some((gx, gy)) = kp_ok(kp, POSE_KP_MIN_SCORE) {
                add_seed(gy * gw as usize + gx);
            }
        }
        // 2. Torso & neck bones.
        for (ka, kb) in TORSO_BONES {
            if let (Some(a), Some(b)) = (kp_ok(ka, POSE_KP_MIN_SCORE), kp_ok(kb, POSE_KP_MIN_SCORE))
            {
                if let Some(bone_pts) = self.bone(k, a, b, 2) {
                    for p in bone_pts {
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
                if let Some(bone_pts) = self.bone(k, a, b, 1) {
                    connected[child as usize] = true;
                    for p in bone_pts {
                        add_seed(p);
                    }
                    add_seed(b.1 * gw as usize + b.0);
                }
            } else if let Some((gx, gy)) = kp_ok(child, ISOLATED_LIMB_MIN_SCORE) {
                let [x, y, _] = kps[child as usize];
                let in_own_box = anchor
                    .pose_bbox
                    .is_some_and(|b| x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]);
                if in_own_box && !self.in_other_torso(k, x, y) {
                    connected[child as usize] = true;
                    add_seed(gy * gw as usize + gx);
                }
            }
        }
        seeds
    }
}
