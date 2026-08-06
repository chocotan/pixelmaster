//! Liquify anchor generation: landmark-derived control point pairs for the
//! GPU IDW warp shader. No fixed index tables — jaw = convex hull of lower
//! landmarks, features = kps-anchored clusters (same strategy as regions).

use crate::Face;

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
            self.face_slim, self.face_small, self.v_face, self.chin_len, self.chin_sharp,
            self.eye_size, self.eye_dist, self.nose_size, self.mouth_size, self.mouth_width,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }
}

/// convex hull (Andrew monotone chain), returns indices into pts
fn convex_hull(pts: &[[f32; 2]]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    idx.sort_by(|&a, &b| {
        pts[a][0].partial_cmp(&pts[b][0]).unwrap().then(pts[a][1].partial_cmp(&pts[b][1]).unwrap())
    });
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<usize> = Vec::new();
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

/// Build (orig, target) anchor pairs in source-image pixels for one face.
pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    let lm = &face.landmarks;
    if lm.len() < 100 || !p.any_active() {
        return Vec::new();
    }
    let bw = (face.bbox[2] - face.bbox[0]).max(1.0);
    let cx = face.kps[2][0]; // nose
    let cy = face.kps[2][1];
    let eye_y = (face.kps[0][1] + face.kps[1][1]) / 2.0;

    let mut out: Vec<([f32; 2], [f32; 2])> = Vec::new();
    // ---- 脸型：下颌凸包（只取眉眼以下） ----
    let hull = convex_hull(lm);
    let jaw: Vec<usize> = hull
        .iter()
        .copied()
        .filter(|&i| lm[i][1] > eye_y + bw * 0.05)
        .collect();
    let slim_k = p.face_slim / 100.0 * 0.14 * bw;
    let small_k = p.face_small / 100.0 * 0.12;
    let v_k = p.v_face / 100.0 * 0.12 * bw;
    let chin_len_k = p.chin_len / 100.0 * 0.12 * bw;
    let chin_sharp_k = p.chin_sharp / 100.0 * 0.10 * bw;

    // 下巴最低点
    let chin_i = jaw.iter().copied().max_by(|&a, &b| lm[a][1].partial_cmp(&lm[b][1]).unwrap());

    for &i in &jaw {
        let (x, y) = (lm[i][0], lm[i][1]);
        let side = (x - cx).signum();
        let depth = ((y - eye_y) / bw).clamp(0.0, 1.0); // 越深越动
        let mut dx = 0.0;
        let mut dy = 0.0;
        // 瘦脸：侧脸内收（下巴尖除外）
        if (x - cx).abs() > bw * 0.18 {
            dx -= side * slim_k * depth;
        }
        // V脸：鼻子以下内收
        if y > cy {
            dx -= side * v_k * (x - cx).abs() / bw;
        }
        // 尖下巴：下巴两侧内收
        if let Some(ci) = chin_i {
            let d_chin = (x - lm[ci][0]).abs();
            if y > cy + bw * 0.2 && d_chin < bw * 0.3 && d_chin > bw * 0.05 {
                dx -= side * chin_sharp_k * (1.0 - d_chin / (bw * 0.3));
            }
        }
        // 下巴长短：下巴中部上下
        if let Some(ci) = chin_i {
            if (x - lm[ci][0]).abs() < bw * 0.18 && y > cy + bw * 0.25 {
                dy += chin_len_k * (1.0 - (x - lm[ci][0]).abs() / (bw * 0.18));
            }
        }
        if dx.abs() > 0.01 || dy.abs() > 0.01 {
            out.push(([x, y], [x + dx, y + dy]));
        }
    }
    // 小脸：下颌整体向中心缩
    if small_k.abs() > 0.001 {
        for &i in &jaw {
            let (x, y) = (lm[i][0], lm[i][1]);
            out.push(([x, y], [x + (cx - x) * small_k, y + (cy - y) * small_k * 0.7]));
        }
    }

    // ---- 眼睛 ----
    let eye_r = bw * 0.20;
    for (ek, sign) in [(face.kps[0], 1.0f32), (face.kps[1], -1.0f32)] {
        let cl = cluster(lm, ek, eye_r);
        let k_size = p.eye_size / 100.0 * 0.32;
        for &i in &cl {
            let (x, y) = (lm[i][0], lm[i][1]);
            // 大眼：绕眼心放大
            if k_size.abs() > 0.001 {
                out.push(([x, y], [ek[0] + (x - ek[0]) * (1.0 + k_size), ek[1] + (y - ek[1]) * (1.0 + k_size)]));
            }
            // 眼距：整簇平移（左眼 sign=+ 向左为远？ 以鼻为中线：sign 决定左右）
            let k_dist = p.eye_dist / 100.0 * 0.09 * bw;
            if k_dist.abs() > 0.01 {
                out.push(([x, y], [x + sign * k_dist, y]));
            }
        }
    }

    // ---- 鼻子：绕鼻尖缩放 ----
    let k_nose = p.nose_size / 100.0 * 0.24;
    if k_nose.abs() > 0.001 {
        let cl = cluster(lm, face.kps[2], bw * 0.13);
        for &i in &cl {
            let (x, y) = (lm[i][0], lm[i][1]);
            out.push(([x, y], [face.kps[2][0] + (x - face.kps[2][0]) * (1.0 + k_nose), face.kps[2][1] + (y - face.kps[2][1]) * (1.0 + k_nose)]));
        }
    }

    // ---- 嘴巴 ----
    let mc = [(face.kps[3][0] + face.kps[4][0]) / 2.0, (face.kps[3][1] + face.kps[4][1]) / 2.0];
    let cl = cluster(lm, mc, bw * 0.20);
    let k_ms = p.mouth_size / 100.0 * 0.24;
    let k_mw = p.mouth_width / 100.0 * 0.24;
    for &i in &cl {
        let (x, y) = (lm[i][0], lm[i][1]);
        let sx = (1.0 + k_ms) * (1.0 + k_mw);
        let sy = 1.0 + k_ms;
        if k_ms.abs() > 0.001 || k_mw.abs() > 0.001 {
            out.push(([x, y], [mc[0] + (x - mc[0]) * sx, mc[1] + (y - mc[1]) * sy]));
        }
    }

    out.truncate(64);
    out
}
