//! Landmark-derived control points for the GPU face warp.
//! No fixed 106-index table is required: the jaw comes from the lower convex
//! hull and features come from SCRFD-keypoint-centered landmark clusters.

use crate::Face;
use anyhow::{bail, Result};
use pm_render_contract::MAX_WARP_ANCHORS;

/// Fixed-layout metadata passed to the worker. `anchor_count` remains the actual
/// number of rows; the native bridge pads this table to Halide's 4x512 input.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpAnchorTable {
    pub anchor_count: u32,
    pub rgba_f32: Vec<u8>,
}

impl WarpAnchorTable {
    pub fn from_anchors<I>(anchors: I) -> Result<Self>
    where
        I: IntoIterator<Item = ([f32; 2], [f32; 2])>,
    {
        let mut rgba_f32 = Vec::new();
        let mut anchor_count = 0u32;
        for (origin, target) in anchors {
            if anchor_count >= MAX_WARP_ANCHORS {
                bail!("warp anchor capacity exceeds {MAX_WARP_ANCHORS}");
            }
            let row = [origin[0], origin[1], target[0], target[1]];
            if !row.into_iter().all(f32::is_finite) {
                bail!("warp anchor metadata contains a non-finite coordinate");
            }
            for value in row {
                rgba_f32.extend_from_slice(&value.to_le_bytes());
            }
            anchor_count += 1;
        }
        Ok(Self {
            anchor_count,
            rgba_f32,
        })
    }
}

/// Liquify params (all -100..100), subset of AdjustParams used here.
pub struct LiquifyParams {
    pub face_slim: f32,
    pub face_small: f32,
    pub v_face: f32,
    pub chin_len: f32,
    pub chin_sharp: f32,
    pub eye_size: f32,
    pub eye_dist: f32,
    pub nose_size: f32,
    pub mouth_size: f32,
    pub mouth_width: f32,
}

impl LiquifyParams {
    pub fn any_active(&self) -> bool {
        [
            self.face_slim,
            self.face_small,
            self.v_face,
            self.chin_len,
            self.chin_sharp,
            self.eye_size,
            self.eye_dist,
            self.nose_size,
            self.mouth_size,
            self.mouth_width,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }
}

/// Convex hull (Andrew monotone chain), returns indices into `pts`.
fn convex_hull(pts: &[[f32; 2]]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    idx.sort_by(|&a, &b| {
        pts[a][0]
            .partial_cmp(&pts[b][0])
            .unwrap()
            .then(pts[a][1].partial_cmp(&pts[b][1]).unwrap())
    });
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull = Vec::new();
    for &i in &idx {
        while hull.len() >= 2
            && cross(pts[hull[hull.len() - 2]], pts[hull[hull.len() - 1]], pts[i]) <= 0.0
        {
            hull.pop();
        }
        hull.push(i);
    }
    let lower = hull.len();
    for &i in idx.iter().rev() {
        while hull.len() > lower
            && cross(pts[hull[hull.len() - 2]], pts[hull[hull.len() - 1]], pts[i]) <= 0.0
        {
            hull.pop();
        }
        hull.push(i);
    }
    hull.pop();
    hull
}

fn cluster(pts: &[[f32; 2]], c: [f32; 2], r: f32) -> Vec<usize> {
    pts.iter()
        .enumerate()
        .filter(|(_, p)| (p[0] - c[0]).hypot(p[1] - c[1]) < r)
        .map(|(i, _)| i)
        .collect()
}

fn add(disp: &mut [[f32; 2]], i: usize, dx: f32, dy: f32) {
    disp[i][0] += dx;
    disp[i][1] += dy;
}

fn moved(d: [f32; 2]) -> bool {
    d[0].abs() + d[1].abs() > 0.01
}

/// Select an evenly distributed subset so every active semantic group retains
/// controls when the fixed GPU budget is shared by several sliders.
fn take_even(group: &[usize], count: usize) -> Vec<usize> {
    if count >= group.len() {
        return group.to_vec();
    }
    (0..count)
        .map(|i| group[((i as f32 + 0.5) * group.len() as f32 / count as f32) as usize])
        .collect()
}

/// Build unique `(original, target)` pairs in source-image pixels for one face.
pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    let lm = &face.landmarks;
    if lm.len() < 100 || !p.any_active() {
        return Vec::new();
    }

    let bw = (face.bbox[2] - face.bbox[0]).max(1.0);
    let cx = face.kps[2][0];
    let cy = face.kps[2][1];
    let eye_y = (face.kps[0][1] + face.kps[1][1]) * 0.5;
    let mut disp = vec![[0.0f32; 2]; lm.len()];

    let hull = convex_hull(lm);
    let jaw: Vec<usize> = hull
        .iter()
        .copied()
        .filter(|&i| lm[i][1] > eye_y + bw * 0.05)
        .collect();
    let chin_i = jaw
        .iter()
        .copied()
        .max_by(|&a, &b| lm[a][1].partial_cmp(&lm[b][1]).unwrap());

    let slim_k = p.face_slim / 100.0 * 0.14 * bw;
    let small_k = p.face_small / 100.0 * 0.12;
    let v_k = p.v_face / 100.0 * 0.12 * bw;
    let chin_len_k = p.chin_len / 100.0 * 0.12 * bw;
    let chin_sharp_k = p.chin_sharp / 100.0 * 0.10 * bw;
    for &i in &jaw {
        let (x, y) = (lm[i][0], lm[i][1]);
        let side = (x - cx).signum();
        let depth = ((y - eye_y) / bw).clamp(0.0, 1.0);
        let mut dx = 0.0;
        let mut dy = 0.0;
        if (x - cx).abs() > bw * 0.18 {
            dx -= side * slim_k * depth;
        }
        if y > cy {
            dx -= side * v_k * (x - cx).abs() / bw;
        }
        if small_k.abs() > 0.001 {
            dx += (cx - x) * small_k;
            dy += (cy - y) * small_k * 0.7;
        }
        if let Some(ci) = chin_i {
            let d_chin = (x - lm[ci][0]).abs();
            if y > cy + bw * 0.2 && d_chin < bw * 0.3 && d_chin > bw * 0.05 {
                dx -= side * chin_sharp_k * (1.0 - d_chin / (bw * 0.3));
            }
            if d_chin < bw * 0.18 && y > cy + bw * 0.25 {
                dy += chin_len_k * (1.0 - d_chin / (bw * 0.18));
            }
        }
        add(&mut disp, i, dx, dy);
    }

    let eye_l = cluster(lm, face.kps[0], bw * 0.20);
    let eye_r = cluster(lm, face.kps[1], bw * 0.20);
    let eye_size = p.eye_size / 100.0 * 0.32;
    let eye_dist = p.eye_dist / 100.0 * 0.09 * bw;
    for (group, center, sign) in [
        (&eye_l, face.kps[0], 1.0f32),
        (&eye_r, face.kps[1], -1.0f32),
    ] {
        for &i in group {
            add(
                &mut disp,
                i,
                (lm[i][0] - center[0]) * eye_size + sign * eye_dist,
                (lm[i][1] - center[1]) * eye_size,
            );
        }
    }

    let nose = cluster(lm, face.kps[2], bw * 0.13);
    let nose_size = p.nose_size / 100.0 * 0.24;
    for &i in &nose {
        add(
            &mut disp,
            i,
            (lm[i][0] - face.kps[2][0]) * nose_size,
            (lm[i][1] - face.kps[2][1]) * nose_size,
        );
    }

    let mouth_center = [
        (face.kps[3][0] + face.kps[4][0]) * 0.5,
        (face.kps[3][1] + face.kps[4][1]) * 0.5,
    ];
    let mouth = cluster(lm, mouth_center, bw * 0.20);
    let mouth_size = p.mouth_size / 100.0 * 0.24;
    let mouth_width = p.mouth_width / 100.0 * 0.24;
    for &i in &mouth {
        add(
            &mut disp,
            i,
            (lm[i][0] - mouth_center[0]) * ((1.0 + mouth_size) * (1.0 + mouth_width) - 1.0),
            (lm[i][1] - mouth_center[1]) * mouth_size,
        );
    }

    let mut groups = vec![jaw, eye_l, eye_r, nose, mouth];
    for group in &mut groups {
        group.retain(|&i| moved(disp[i]));
        group.sort_unstable();
        group.dedup();
    }
    let active = groups.iter().filter(|g| !g.is_empty()).count();
    if active == 0 {
        return Vec::new();
    }

    let mut selected = vec![false; lm.len()];
    let mut indices = Vec::with_capacity(64);
    let quota = (64 / active).max(1);
    for group in &groups {
        if group.is_empty() {
            continue;
        }
        for i in take_even(group, quota.min(group.len())) {
            if !selected[i] {
                selected[i] = true;
                indices.push(i);
            }
        }
    }
    // Spend remaining budget on the strongest unselected controls.
    let mut remaining: Vec<usize> = (0..lm.len())
        .filter(|&i| moved(disp[i]) && !selected[i])
        .collect();
    remaining.sort_by(|&a, &b| {
        disp[b][0]
            .hypot(disp[b][1])
            .partial_cmp(&disp[a][0].hypot(disp[a][1]))
            .unwrap()
    });
    indices.extend(remaining.into_iter().take(64 - indices.len()));

    indices
        .into_iter()
        .map(|i| {
            let origin = lm[i];
            (origin, [origin[0] + disp[i][0], origin[1] + disp[i][1]])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn anchor_table_preserves_actual_count_and_fixed_row_layout() {
        let table = WarpAnchorTable::from_anchors([
            ([1.0, 2.0], [3.0, 4.0]),
            ([5.0, 6.0], [7.0, 8.0]),
            ([9.0, 10.0], [11.0, 12.0]),
        ])
        .unwrap();
        assert_eq!(table.anchor_count, 3);
        assert_eq!(table.rgba_f32.len(), 3 * 4 * size_of::<f32>());
        let decoded = table
            .rgba_f32
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            decoded,
            (1..=12).map(|value| value as f32).collect::<Vec<_>>()
        );
        assert!(WarpAnchorTable::from_anchors([([f32::NAN, 0.0], [0.0, 0.0])]).is_err());
    }

    #[test]
    fn anchor_table_rejects_capacity_overflow() {
        let anchors = std::iter::repeat_n(([0.0, 0.0], [0.0, 0.0]), MAX_WARP_ANCHORS as usize + 1);
        assert!(WarpAnchorTable::from_anchors(anchors).is_err());
    }

    fn synthetic_face(points: usize) -> Face {
        let landmarks = (0..points)
            .map(|i| {
                let a = i as f32 / points.max(1) as f32 * std::f32::consts::TAU;
                [500.0 + a.cos() * 280.0, 500.0 + a.sin() * 360.0]
            })
            .collect();
        Face {
            bbox: [180.0, 100.0, 820.0, 900.0],
            score: 1.0,
            kps: [
                [390.0, 420.0],
                [610.0, 420.0],
                [500.0, 560.0],
                [430.0, 690.0],
                [570.0, 690.0],
            ],
            landmarks,
            skin_tone: [0.72, 0.54, 0.46],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    #[test]
    fn combined_controls_emit_unique_bounded_anchors() {
        let face = synthetic_face(106);
        let params = LiquifyParams {
            face_slim: 60.0,
            face_small: 30.0,
            v_face: 40.0,
            chin_len: 25.0,
            chin_sharp: 35.0,
            eye_size: 40.0,
            eye_dist: 15.0,
            nose_size: -20.0,
            mouth_size: 25.0,
            mouth_width: 20.0,
        };
        let anchors = build_anchors(&face, &params);
        let unique: HashSet<(u32, u32)> = anchors
            .iter()
            .map(|(origin, _)| (origin[0].to_bits(), origin[1].to_bits()))
            .collect();
        assert!(!anchors.is_empty());
        assert!(anchors.len() <= 64);
        assert_eq!(unique.len(), anchors.len());
        assert!(anchors.iter().all(|(origin, target)| origin != target));
    }

    #[test]
    fn inactive_or_incomplete_face_has_no_anchors() {
        let zero = LiquifyParams {
            face_slim: 0.0,
            face_small: 0.0,
            v_face: 0.0,
            chin_len: 0.0,
            chin_sharp: 0.0,
            eye_size: 0.0,
            eye_dist: 0.0,
            nose_size: 0.0,
            mouth_size: 0.0,
            mouth_width: 0.0,
        };
        assert!(build_anchors(&synthetic_face(106), &zero).is_empty());
        let active = LiquifyParams {
            face_slim: 50.0,
            ..zero
        };
        assert!(build_anchors(&synthetic_face(99), &active).is_empty());
    }
}
