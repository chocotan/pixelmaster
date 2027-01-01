//! Constraints at a silhouette and at foreground gaps around a held object.
//! All distances are in the compact protection lattice, never screen pixels.
use super::BodyProtectMasks;
use crate::{analyzer::PhotoAnalysis, geometry::edt_sq_2d};

fn ramp(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn distance(bits: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mask = image::GrayImage::from_fn(w as u32, h as u32, |x, y| {
        image::Luma([u8::from(bits[y as usize * w + x as usize]) * 255])
    });
    let mut d = edt_sq_2d(&mask);
    for v in &mut d {
        *v = v.sqrt();
    }
    d
}

pub(super) struct Boundary {
    signed: Vec<f32>,
    held: Vec<f32>,
}

impl Boundary {
    pub(super) fn build(
        a: &PhotoAnalysis,
        fg: &[bool],
        hand: &[bool],
        w: usize,
        h: usize,
        protect: bool,
    ) -> Self {
        let mut held = vec![false; fg.len()];
        let mut interior = fg.to_vec();
        if hand.iter().any(|&v| v) && !a.context.faces.is_empty() {
            let sx = w as f32 / a.source_width.max(1) as f32;
            let sy = h as f32 / a.source_height.max(1) as f32;
            let handed = distance(hand, w, h);
            let mut work = Vec::new();
            let mut visited = fg.to_vec();
            // A pocket of non-person pixels touching a hand inside the upper
            // body is often a prop. Background between people stays open to
            // the image boundary. Reject pinholes and narrow arm/torso slits.
            for seed in 0..fg.len() {
                if visited[seed] {
                    continue;
                }
                visited[seed] = true;
                work.clear();
                work.push(seed);
                let mut bounds = [w, h, 0, 0];
                let mut nearest = f32::INFINITY;
                let mut pos = 0;
                while pos < work.len() {
                    let i = work[pos];
                    pos += 1;
                    let (x, y) = (i % w, i / w);
                    bounds[0] = bounds[0].min(x);
                    bounds[1] = bounds[1].min(y);
                    bounds[2] = bounds[2].max(x);
                    bounds[3] = bounds[3].max(y);
                    nearest = nearest.min(handed[i]);
                    for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let n = ny * w + nx;
                            if !visited[n] {
                                visited[n] = true;
                                work.push(n);
                            }
                        }
                    }
                }
                let [left, top, right, bottom] = bounds;
                if left == 0 || top == 0 || right + 1 == w || bottom + 1 == h || work.len() < 10 {
                    continue;
                }
                let width = (right - left + 1) as f32;
                let height = (bottom - top + 1) as f32;
                if width.min(height) < width.max(height) * 0.22 {
                    continue;
                }
                let cx = (left + right) as f32 * 0.5;
                let cy = (top + bottom) as f32 * 0.5;
                if a.context.faces.iter().any(|face| {
                    let [l, _, r, b] = face.bbox;
                    let span = (r - l) * sx;
                    let dy = cy - b * sy;
                    span > 2.
                        && (cx - (r + l) * 0.5 * sx).abs() < span * 0.85
                        && (-0.12 * span..2.1 * span).contains(&dy)
                        && nearest <= (0.16 * span).max(2.)
                        && width.min(height) > span * 0.08
                }) {
                    for &i in &work {
                        held[i] = true;
                        interior[i] = true;
                    }
                }
            }
        }
        let held = if held.iter().any(|&b| b) {
            distance(&held, w, h)
        } else {
            Vec::new()
        };
        let signed = if protect {
            let mut d = distance(&interior, w, h);
            for b in &mut interior {
                *b = !*b;
            }
            for (s, inside) in d.iter_mut().zip(distance(&interior, w, h)) {
                *s -= inside;
            }
            d
        } else {
            Vec::new()
        };
        Self { signed, held }
    }
}

impl BodyProtectMasks {
    /// Blend into the translation of a rigid upper body during torso extension.
    pub(crate) fn carried(&self, x: f32, y: f32) -> f32 {
        if self.boundary.held.is_empty() {
            return 0.;
        }
        let d = self.sample_raw(&self.boundary.held, x, y);
        1. - ramp((d - 2.5) / 7.)
    }

    pub(crate) fn constrain_local(&self, q: [f32; 2], source: [f32; 2], torso: bool) -> [f32; 2] {
        let d = [source[0] - q[0], source[1] - q[1]];
        if d[0].abs() + d[1].abs() < 1e-6 {
            return source;
        }
        let mut k = 1.;
        if !torso && !self.boundary.held.is_empty() {
            let near = self.sample_raw(&self.boundary.held, q[0], q[1]);
            k = ramp((near - 1.75) / 3.0);
        }
        if k > 0. && !self.boundary.signed.is_empty() {
            let sdf = |p: [f32; 2]| self.sample_raw(&self.boundary.signed, p[0], p[1]);
            let (a, b) = (sdf(q), sdf(source));
            // A backward sample can cross a silhouette in either direction.
            // Reserve room to compress a shrinking edge, or extend a growing
            // one only as far as the newly visible foreground reaches.
            let length = (d[0] * self.w as f32 / self.sw).hypot(d[1] * self.h as f32 / self.sh);
            if torso {
                let falloff = if d[1] < 0. {
                    2. + length * 2.2
                } else {
                    2.0 + length * 0.45
                };
                k *= 1. - ramp((b - 1.) / falloff);
            } else {
                let falloff = 1.8 + length * 0.8;
                k *= 1. - ramp((a.min(b) - 1.0) / falloff);
            }
        }
        if k >= 1. {
            source
        } else {
            [q[0] + d[0] * k, q[1] + d[1] * k]
        }
    }
}
