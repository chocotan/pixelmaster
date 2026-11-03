//! Landmark-derived control points for the GPU face warp.
//! Uses the installed 106-point topology and an eye-aligned face coordinate frame.

use crate::{landmark, Face};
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

fn add(disp: &mut [[f32; 2]], i: usize, dx: f32, dy: f32) {
    disp[i][0] += dx;
    disp[i][1] += dy;
}

fn moved(d: [f32; 2]) -> bool {
    d[0] != 0.0 || d[1] != 0.0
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
    if face.landmarks.len() != 106 || !p.any_active() ||
        !face.landmarks.iter().flatten().chain(face.kps.iter().flatten()).all(|v| v.is_finite()) {
        return Vec::new();
    }
    let center = |range: std::ops::Range<usize>| {
        let points = &face.landmarks[range];
        [points.iter().map(|v| v[0]).sum::<f32>() / points.len() as f32,
         points.iter().map(|v| v[1]).sum::<f32>() / points.len() as f32]
    };
    let left = center(landmark::LEFT_EYE);
    let right = center(landmark::RIGHT_EYE);
    let eye_distance = (right[0] - left[0]).hypot(right[1] - left[1]);
    if eye_distance < 1e-4 { return Vec::new(); }
    let horizontal = [(right[0] - left[0]) / eye_distance, (right[1] - left[1]) / eye_distance];
    let vertical = [-horizontal[1], horizontal[0]];
    let origin = [(left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5];
    let local = |point: [f32; 2]| {
        let x = point[0] - origin[0]; let y = point[1] - origin[1];
        [x * horizontal[0] + y * horizontal[1], x * vertical[0] + y * vertical[1]]
    };
    let lm: Vec<_> = face.landmarks.iter().copied().map(local).collect();
    let kps = face.kps.map(local);
    let outline = &lm[landmark::OUTLINE];
    let bw = outline.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max) -
             outline.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min);
    if bw < 1e-4 { return Vec::new(); }
    let cx = kps[2][0];
    let cy = kps[2][1];
    let eye_y = 0.0;
    let mut disp = vec![[0.0f32; 2]; lm.len()];

    let jaw: Vec<usize> = landmark::OUTLINE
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

    let eye_l: Vec<_> = landmark::LEFT_EYE.collect();
    let eye_r: Vec<_> = landmark::RIGHT_EYE.collect();
    let eye_size = p.eye_size / 100.0 * 0.32;
    let eye_dist = p.eye_dist / 100.0 * 0.09 * bw;
    for (group, center, sign) in [
        (&eye_l, local(left), 1.0f32),
        (&eye_r, local(right), -1.0f32),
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

    let nose: Vec<_> = landmark::NOSE.collect();
    let nose_size = p.nose_size / 100.0 * 0.24;
    for &i in &nose {
        add(
            &mut disp,
            i,
            (lm[i][0] - kps[2][0]) * nose_size,
            (lm[i][1] - kps[2][1]) * nose_size,
        );
    }

    let mouth_center = local(center(landmark::MOUTH));
    let mouth: Vec<_> = landmark::MOUTH.collect();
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
            let origin = face.landmarks[i];
            (origin, [origin[0] + disp[i][0] * horizontal[0] + disp[i][1] * vertical[0],
                      origin[1] + disp[i][0] * horizontal[1] + disp[i][1] * vertical[1]])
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
        let mut face: Face = serde_json::from_str(include_str!("../tests/fixtures/landmark106-face.json")).unwrap();
        for point in &mut face.landmarks { *point = [point[0] * 640.0 + 180.0, point[1] * 640.0 + 100.0]; }
        for point in &mut face.kps { *point = [point[0] * 640.0 + 180.0, point[1] * 640.0 + 100.0]; }
        face.bbox = [180.0, 100.0, 820.0, 100.0 + face.bbox[3] * 640.0];
        face.landmarks.truncate(points);
        face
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
    fn each_control_moves_only_its_anatomical_landmarks() {
        let face = synthetic_face(106);
        let fields = [
            (|p: &mut LiquifyParams| p.face_slim = 50.0) as fn(&mut LiquifyParams),
            |p| p.face_small = 50.0, |p| p.v_face = 50.0, |p| p.chin_len = 50.0,
            |p| p.chin_sharp = 50.0, |p| p.eye_size = 50.0, |p| p.eye_dist = 50.0,
            |p| p.nose_size = 50.0, |p| p.mouth_size = 50.0, |p| p.mouth_width = 50.0,
        ];
        for (field, activate) in fields.into_iter().enumerate() {
            let mut params = zero_params(); activate(&mut params);
            let anchors = build_anchors(&face, &params);
            assert!(!anchors.is_empty(), "control {field} has actual anatomy to move");
            for (origin, _) in anchors {
                let index = face.landmarks.iter().position(|point| *point == origin).unwrap();
                let allowed = match field {
                    0..=4 => index < 33,
                    5..=6 => landmark::LEFT_EYE.contains(&index) || landmark::RIGHT_EYE.contains(&index),
                    7 => landmark::NOSE.contains(&index),
                    _ => landmark::MOUTH.contains(&index),
                };
                assert!(allowed, "control {field} moved landmark{index} from another feature");
            }
        }
        let regions = crate::derive_regions(&face).unwrap();
        let mean = |range: std::ops::Range<usize>| {
            let pts = &face.landmarks[range];
            [pts.iter().map(|p|p[0]).sum::<f32>()/pts.len() as f32, pts.iter().map(|p|p[1]).sum::<f32>()/pts.len() as f32]
        };
        for (actual, expected) in [(&regions.eye_l[..2], mean(landmark::LEFT_EYE)),
            (&regions.eye_r[..2], mean(landmark::RIGHT_EYE)), (&regions.mouth[..2], mean(landmark::MOUTH))] {
            assert!((actual[0]-expected[0]).hypot(actual[1]-expected[1]) < 0.001);
        }
    }

    #[test]
    fn face_edits_follow_rotation_scale_and_translation() {
        let face = synthetic_face(106);
        let params = LiquifyParams { face_slim: 50.0, face_small: 25.0, v_face: 40.0,
            chin_len: 35.0, chin_sharp: 25.0, eye_size: 50.0, eye_dist: -30.0,
            nose_size: 45.0, mouth_size: 35.0, mouth_width: -20.0 };
        let anchors = build_anchors(&face, &params);
        for angle in [-2.4f32, -0.5, 0.0, 0.4, 1.8] {
            for scale in [0.5f32, 2.0] {
                let (sin, cos) = angle.sin_cos();
                let map = |p: [f32; 2]| [scale * (p[0]*cos-p[1]*sin)+1700.0,
                                        scale * (p[0]*sin+p[1]*cos)+1300.0];
                let mut transformed = face.clone();
                transformed.landmarks = face.landmarks.iter().copied().map(map).collect();
                transformed.kps = face.kps.map(map);
                let actual = build_anchors(&transformed, &params);
                assert_eq!(actual.len(), anchors.len());
                for (origin, target) in &anchors {
                    let origin = map(*origin); let expected = map(*target);
                    let (_, target) = actual.iter().find(|(p, _)| (p[0]-origin[0]).hypot(p[1]-origin[1]) < 0.002).expect("same anatomical control after rotation");
                    assert!((target[0]-expected[0]).hypot(target[1]-expected[1]) < 0.01,
                        "edit did not rotate with face: angle{angle} scale{scale}");
                }
            }
        }
        let mut invalid = face.clone(); invalid.landmarks[60][0] = f32::NAN;
        assert!(build_anchors(&invalid, &params).is_empty());
        assert!(crate::derive_regions(&invalid).is_none());
    }

    fn zero_params() -> LiquifyParams {
        LiquifyParams { face_slim:0.0, face_small:0.0, v_face:0.0, chin_len:0.0, chin_sharp:0.0,
            eye_size:0.0, eye_dist:0.0, nose_size:0.0, mouth_size:0.0, mouth_width:0.0 }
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
