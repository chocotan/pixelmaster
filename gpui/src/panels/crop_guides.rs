//! Adapted from LightCraft ui-egui/panels/crop_overlay.rs at b70ae174 (MIT).
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/third-party/lightcraft-LICENSE-MIT.txt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CropGuide {
    #[default]
    Thirds,
    Grid,
    Golden,
    Diagonal,
    Triangle,
    Spiral,
    None,
}
impl CropGuide {
    pub const ALL: [(Self, &'static str); 7] = [
        (Self::Thirds, "三分"),
        (Self::Grid, "网格"),
        (Self::Golden, "黄金分割"),
        (Self::Diagonal, "对角"),
        (Self::Triangle, "三角"),
        (Self::Spiral, "螺旋"),
        (Self::None, "无"),
    ];
}
pub fn paths(kind: CropGuide, orient: u8, w: f32, h: f32) -> Vec<Vec<(f32, f32)>> {
    let (w, h) = (w.max(1e-3), h.max(1e-3));
    let lines = |fracs: &[f32]| {
        fracs
            .iter()
            .flat_map(|&f| [vec![(f, 0.0), (f, 1.0)], vec![(0.0, f), (1.0, f)]])
            .collect()
    };
    let out: Vec<Vec<(f32, f32)>> = match kind {
        CropGuide::None => vec![],
        CropGuide::Thirds => lines(&[1.0 / 3.0, 2.0 / 3.0]),
        CropGuide::Grid => lines(&(1..8).map(|i| i as f32 / 8.0).collect::<Vec<_>>()),
        CropGuide::Golden => lines(&[0.382, 0.618]),
        CropGuide::Diagonal => {
            let (du, dv) = (w.min(h) / w, w.min(h) / h);
            vec![
                vec![(0.0, 0.0), (du, dv)],
                vec![(1.0, 0.0), (1.0 - du, dv)],
                vec![(0.0, 1.0), (du, 1.0 - dv)],
                vec![(1.0, 1.0), (1.0 - du, 1.0 - dv)],
            ]
        }
        CropGuide::Triangle => {
            let foot = |px: f32, py: f32| {
                let n = (w * w + h * h).sqrt();
                let (dx, dy) = (w / n, h / n);
                let t = px * dx + py * dy;
                (t * dx / w, t * dy / h)
            };
            vec![
                vec![(0.0, 0.0), (1.0, 1.0)],
                vec![(1.0, 0.0), foot(w, 0.0)],
                vec![(0.0, 1.0), foot(0.0, h)],
            ]
        }
        CropGuide::Spiral => spiral(w, h),
    };
    if matches!(kind, CropGuide::Triangle | CropGuide::Spiral) {
        out.into_iter()
            .map(|l| {
                l.into_iter()
                    .map(|(u, v)| {
                        (
                            if orient & 1 == 1 { 1.0 - u } else { u },
                            if orient & 2 == 2 { 1.0 - v } else { v },
                        )
                    })
                    .collect()
            })
            .collect()
    } else {
        out
    }
}
fn spiral(w: f32, h: f32) -> Vec<Vec<(f32, f32)>> {
    let portrait = h > w;
    let (rw, rh) = if portrait { (h, w) } else { (w, h) };
    let (mut x, mut y, mut cw, mut ch) = (0.0f32, 0.0f32, rw, rh);
    let mut curve = Vec::new();
    let mut squares = Vec::new();
    for k in 0..10 {
        let s = cw.min(ch);
        if s < rw.min(rh) * 0.01 {
            break;
        }
        let (sx, sy, cx, cy, a0) = match k % 4 {
            0 => (x, y, x + s, y + s, 180.0f32),
            1 => (x, y, x, y + s, 270.0),
            2 => (x + cw - s, y, x + cw - s, y, 0.0),
            _ => (x, y + ch - s, x + s, y + ch - s, 90.0),
        };
        for i in 0..=12 {
            let a = (a0 + 90.0 * i as f32 / 12.0).to_radians();
            curve.push((cx + s * a.cos(), cy + s * a.sin()));
        }
        squares.push(vec![
            (sx, sy),
            (sx + s, sy),
            (sx + s, sy + s),
            (sx, sy + s),
            (sx, sy),
        ]);
        match k % 4 {
            0 => {
                x += s;
                cw -= s
            }
            1 => {
                y += s;
                ch -= s
            }
            2 => cw -= s,
            _ => ch -= s,
        }
    }
    squares.push(curve);
    squares
        .into_iter()
        .map(|l| {
            l.into_iter()
                .map(|(px, py)| {
                    if portrait {
                        (py / rh, px / rw)
                    } else {
                        (px / rw, py / rh)
                    }
                })
                .collect()
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_guides_remain_inside_frame() {
        for (kind, _) in CropGuide::ALL {
            for (w, h) in [(3.0, 2.0), (2.0, 3.0), (1.0, 1.0), (16.0, 9.0)] {
                for orient in 0..4 {
                    assert!(paths(kind, orient, w, h)
                        .iter()
                        .flatten()
                        .all(|&(x, y)| (-1e-4..=1.0001).contains(&x)
                            && (-1e-4..=1.0001).contains(&y)));
                }
            }
        }
    }
}
