//! Shared subject ranking. Candidate and face coordinates are normalized xyxy.
use crate::{depth::DepthMap, Face};
use image::RgbImage;

pub(crate) trait RankingPolicy {
    fn depth(&self) -> Option<&DepthMap> {
        None
    }
    fn weights(&self, horizontal_group: bool) -> [f32; 5];
}

pub(crate) struct AnalysisRankingPolicy;
impl RankingPolicy for AnalysisRankingPolicy {
    fn weights(&self, horizontal_group: bool) -> [f32; 5] {
        if horizontal_group {
            [0.08, 0.0, 0.16, 0.60, 0.16]
        } else {
            [0.49, 0.0, 0.06, 0.13, 0.32]
        }
    }
}

pub(crate) struct PasserbyRankingPolicy<'a>(pub Option<&'a DepthMap>);
impl RankingPolicy for PasserbyRankingPolicy<'_> {
    fn depth(&self) -> Option<&DepthMap> {
        self.0
    }
    fn weights(&self, group: bool) -> [f32; 5] {
        if self.0.is_some() {
            [0.34, 0.28, 0.18, 0.12, 0.08]
        } else {
            AnalysisRankingPolicy.weights(group)
        }
    }
}
impl PasserbyRankingPolicy<'_> {
    pub fn protect(&self, p: &SubjectProminence, best: &SubjectProminence, count: usize) -> bool {
        (p.score >= best.score * 0.72 && p.area_ratio >= best.area_ratio * 0.35)
            || (count >= 3
                && self.0.is_some()
                && p.depth >= best.depth * 0.84
                && p.sharpness >= best.sharpness * 0.72
                && p.area_ratio >= best.area_ratio * 0.22)
    }
}

pub(crate) enum FaceLink {
    ByCenter,
    Associated(Option<usize>),
    Presence(bool),
}

pub(crate) struct Candidate {
    pub bbox: [f32; 4],
    pub confidence: f32,
    pub link: FaceLink,
}

pub(crate) struct SubjectProminence {
    pub index: usize,
    pub score: f32,
    pub area_ratio: f32,
    pub depth: f32,
    pub sharpness: f32,
    pub center: f32,
    pub face: f32,
}

pub(crate) fn area([l, t, r, b]: [f32; 4]) -> f32 {
    (r - l).max(0.0) * (b - t).max(0.0)
}

pub(crate) fn intersection_area(a: [f32; 4], b: [f32; 4]) -> f32 {
    area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

/// Check whether a candidate contains the face center, including its edges.
/// Both xyxy boxes must use the same coordinates. Ownership stays with the caller.
#[inline]
pub fn covers(candidate: [f32; 4], face: [f32; 4]) -> bool {
    let [l, t, r, b] = candidate;
    let [x, y, u, v] = face;
    (l..=r).contains(&((x + u) * 0.5)) && (t..=b).contains(&((y + v) * 0.5))
}

fn face_prominence(bbox: [f32; 4], score: f32, largest: f32) -> f32 {
    0.70 * (area(bbox) / largest).sqrt() + 0.30 * score
}

pub(crate) fn rank_faces(faces: &mut [Face]) {
    let largest = faces.iter().map(|f| area(f.bbox)).fold(1.0, f32::max);
    let score = |f: &Face| face_prominence(f.bbox, f.score, largest);
    faces.sort_by(|a, b| {
        score(b)
            .total_cmp(&score(a))
            .then_with(|| b.score.total_cmp(&a.score))
    });
}

pub(crate) fn rank(
    rgb: &RgbImage,
    candidates: &[Candidate],
    faces: &[([f32; 4], f32)],
    policy: &impl RankingPolicy,
    horizontal_group: Option<bool>,
) -> (Vec<SubjectProminence>, bool) {
    let depth = policy.depth();
    let largest = candidates
        .iter()
        .map(|p| area(p.bbox))
        .fold(f32::EPSILON, f32::max);
    let pixel = 1.0 / (rgb.width().max(1) as f32 * rgb.height().max(1) as f32);
    let biggest_face = faces.iter().map(|f| area(f.0)).fold(pixel, f32::max);
    let mut sharpest = 0.001f32;
    let mut closest = 0.001f32;
    let mut large_faces = 0;
    let mut ranked = Vec::with_capacity(candidates.len());
    for (index, p) in candidates.iter().enumerate() {
        let [l, t, r, b] = p.bbox;
        let area_ratio = area(p.bbox);
        let mut links = 0;
        let mut best = 0.0;
        let mut linked = None;
        for &(bbox, score) in faces.iter().filter(|f| covers(p.bbox, f.0)) {
            links += 1;
            let weight = area(bbox) * score;
            if weight > best {
                best = weight;
                linked = Some((bbox, score));
            }
        }
        // Detect horizontal groups from coverage before applying one-to-one face links.
        if (area_ratio / largest).sqrt() > 0.55 && linked.is_some() {
            large_faces += 1;
        }
        let mut cx = (l + r) * 0.5;
        let face = match p.link {
            FaceLink::ByCenter => linked,
            FaceLink::Associated(i) => i.and_then(|i| faces.get(i).copied()),
            FaceLink::Presence(_) => None,
        };
        let face = if let Some((bbox, score)) = face {
            cx = (cx + (bbox[0] + bbox[2]) * 0.5) * 0.5;
            face_prominence(bbox, score, biggest_face)
        } else if matches!(p.link, FaceLink::Presence(true)) {
            1.0
        } else {
            0.0
        };
        let center = (1.0 - 2.0 * (cx - 0.5).abs() - 0.35 * ((t + b) * 0.5 - 0.52).abs()).max(0.0);
        let sharpness = box_sharpness(rgb, p.bbox);
        sharpest = sharpest.max(sharpness);
        let near = depth.map_or(0.0, |d| d.median_in_box(p.bbox));
        closest = closest.max(near);
        // An uncertain composite detection can cover several better-supported subjects.
        let penalty = if depth.is_none() && links >= 2 {
            (p.confidence / 0.65).clamp(0.0, 1.0)
        } else {
            1.0
        };
        ranked.push(SubjectProminence {
            index,
            score: penalty,
            area_ratio,
            depth: near,
            sharpness,
            center,
            face,
        });
    }
    let ys = faces.iter().map(|f| (f.0[1] + f.0[3]) * 0.5);
    let group = horizontal_group.unwrap_or(
        large_faces >= 3
            && faces.len() >= 3
            && ys.clone().fold(f32::NEG_INFINITY, f32::max) - ys.fold(f32::INFINITY, f32::min)
                < 0.20,
    );
    let [a, d, s, c, f] = policy.weights(group);
    for p in &mut ranked {
        let size = (p.area_ratio / largest).sqrt();
        p.sharpness /= sharpest;
        p.depth = if depth.is_some() {
            p.depth / closest
        } else {
            size
        };
        p.score *= a * size + d * p.depth + s * p.sharpness + c * p.center + f * p.face;
    }
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    if depth.is_none() && !group && ranked.len() >= 2 {
        let (a, b) = (&ranked[0], &ranked[1]);
        // For two equally focused faces, prefer the left one unless the leader dominates.
        if a.score - b.score < 0.04
            && a.face.min(b.face) > 0.0
            && a.sharpness.min(b.sharpness) >= 0.8
            && (a.area_ratio < b.area_ratio || a.sharpness < b.sharpness || a.face < b.face)
            && candidates[a.index].bbox[0] > candidates[b.index].bbox[0]
        {
            ranked.swap(0, 1);
        }
    }
    (ranked, group)
}

/// Compute local focus sharpness (normalized Laplacian energy) inside a normalized bbox.
pub fn box_sharpness(rgb: &RgbImage, bbox_norm: [f32; 4]) -> f32 {
    let w = rgb.width();
    let h = rgb.height();
    if w < 4 || h < 4 {
        return 0.0;
    }
    let x0 = ((bbox_norm[0].clamp(0.0, 1.0) * w as f32) as u32).clamp(1, w - 2);
    let y0 = ((bbox_norm[1].clamp(0.0, 1.0) * h as f32) as u32).clamp(1, h - 2);
    let x1 = ((bbox_norm[2].clamp(0.0, 1.0) * w as f32) as u32).clamp(x0 + 1, w - 1);
    let y1 = ((bbox_norm[3].clamp(0.0, 1.0) * h as f32) as u32).clamp(y0 + 1, h - 1);

    let step_x = ((x1 - x0) / 36).max(1);
    let step_y = ((y1 - y0) / 36).max(1);
    let luma = |x: u32, y: u32| -> f32 {
        let p = rgb.get_pixel(x, y).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    let mut sum_sq = 0.0f64;
    let mut cnt = 0u64;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let c = luma(x, y);
            let lap = luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1) - 4.0 * c;
            sum_sq += (lap * lap) as f64;
            cnt += 1;
            x += step_x;
        }
        y += step_y;
    }
    if cnt == 0 {
        0.0
    } else {
        (sum_sq / cnt as f64).sqrt() as f32
    }
}
