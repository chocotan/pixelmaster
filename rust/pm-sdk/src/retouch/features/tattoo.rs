//! Tattoo-specific protection for the deployed, already blended RGB endpoint.
use super::Context;
use pm_ai::body_parser::FineSemantic::{LeftHand, LeftUpArm, RightHand, RightUpArm, Torso};

impl Context {
    pub(super) fn protect_tattoo(
        &self,
        slot: usize,
        rect: [u32; 4],
        skin: &[f32],
        delta: &mut [f32],
        edge: usize,
    ) {
        // The endpoint already includes its alpha. An RGB difference which
        // rounds to zero in all channels must not count as another repair
        // when overlap normalization sums the weights of nonempty tiles.
        let mut support = Vec::with_capacity(skin.len());
        for d in delta.chunks_exact_mut(3) {
            let visible = d.iter().any(|c| c.abs() >= 0.5 / 255.);
            if !visible {
                d.fill(0.);
            }
            support.push(u8::from(visible));
        }
        if !support.contains(&1) {
            return;
        }
        if lighting_only(skin, delta, edge) {
            delta.fill(0.);
            return;
        }
        if self.analysis.fine_masks[slot].is_none() {
            return;
        }

        // A narrow axillary fold can form a separate predicted stroke next
        // to an actual tattoo. Only veto an isolated component that follows
        // the parsed arm/trunk seam, never a band across the whole shoulder.
        let [l, t, r, b] = rect;
        let sample = |x: usize, y: usize| {
            let cx = f64::from(l + self.origin[0])
                + (x as f64 + 0.5) * f64::from(r - l) / edge as f64
                - 0.5;
            let cy = f64::from(t + self.origin[1])
                + (y as f64 + 0.5) * f64::from(b - t) / edge as f64
                - 0.5;
            let p = self.semantic_point(cx, cy);
            (
                p.fine_mask(slot, LeftUpArm)
                    .max(p.fine_mask(slot, RightUpArm)),
                p.fine_mask(slot, Torso),
            )
        };
        for_each_component(
            &mut support,
            edge,
            edge,
            0,
            |component, [x0, y0, x1, y1]| {
                let (w, h) = (x1 - x0, y1 - y0);
                if component.len() < 40 || w.max(h) < 2 * w.min(h) {
                    return;
                }
                let (mut energy, mut seam) = (0f64, 0f64);
                for &i in component {
                    let (x, y) = (i % edge, i / edge);
                    let d = &delta[i * 3..i * 3 + 3];
                    let e = f64::from(d[0].abs().max(d[1].abs()).max(d[2].abs())).powi(2);
                    energy += e;
                    let (a, b) = if h > w {
                        (
                            sample(x.saturating_sub(8), y),
                            sample((x + 8).min(edge - 1), y),
                        )
                    } else {
                        (
                            sample(x, y.saturating_sub(8)),
                            sample(x, (y + 8).min(edge - 1)),
                        )
                    };
                    if (a.0 >= 0.5 && b.1 >= 0.5) || (b.0 >= 0.5 && a.1 >= 0.5) {
                        seam += e;
                    }
                }
                if seam >= 0.9 * energy {
                    for &i in component {
                        delta[i * 3..i * 3 + 3].fill(0.);
                    }
                    // Interpolation can separate tiny tails of the same
                    // crease from its core. Keep other visible components.
                    for y in y0.saturating_sub(8)..(y1 + 8).min(edge) {
                        for x in x0.saturating_sub(8)..(x1 + 8).min(edge) {
                            let p = (y * edge + x) * 3;
                            let rgb = &mut delta[p..p + 3];
                            if rgb.iter().all(|v| v.abs() < 3. / 255.) {
                                rgb.fill(0.);
                            }
                        }
                    }
                }
            },
        );
    }

    /// Only distant hands are protected. An isolated hand close-up can itself
    /// be the intended tattoo target. Measure boxes on the uncropped proxy.
    pub(super) fn tattoo_hand_mask(&self) -> &[u8] {
        self.tattoo_hands.get_or_init(|| {
            let a = &self.analysis;
            let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
            if w == 0 || h == 0 || a.fine_masks.iter().all(Option::is_none) {
                return Vec::new();
            }
            let mut hands = vec![0u8; w * h];
            let mut boxes = Vec::new();
            let mut plane = vec![0u8; w * h];
            for part in [LeftHand, RightHand] {
                plane.fill(0);
                for fine in a.fine_masks.iter().flatten() {
                    let Some(stride) = fine.pixel_stride() else {
                        continue;
                    };
                    let [x, y, r, b] = fine.rect.map(|v| v as usize);
                    if x >= r || y >= b || r > w || b > h {
                        continue;
                    }
                    for (j, row) in fine.data.chunks_exact((r - x) * stride).enumerate() {
                        let dst = &mut plane[(y + j) * w + x..(y + j) * w + r];
                        for (v, channels) in dst.iter_mut().zip(row.chunks_exact(stride)) {
                            *v = v.saturating_add(channels[part as usize]);
                        }
                    }
                }
                for (v, &sample) in hands.iter_mut().zip(&plane) {
                    *v = v.saturating_add(sample);
                }
                for_each_component(&mut plane, w, h, 16, |_, bounds| {
                    let [l, t, r, b] = bounds;
                    // Strictly less than 0.4% of the original image area.
                    if (r - l) * (b - t) * 250 < w * h {
                        boxes.push(bounds);
                    }
                });
            }
            if boxes.is_empty() {
                return Vec::new();
            }
            plane.fill(0);
            for [x, y, r, b] in boxes {
                let l = x.saturating_sub(2);
                let t = y.saturating_sub(2);
                let end = (l + r - x + 4).min(w);
                for j in t..(t + b - y + 4).min(h) {
                    let row = j * w + l..j * w + end;
                    plane[row.clone()].copy_from_slice(&hands[row]);
                }
            }
            plane
        })
    }
}

/// Eight-connected foreground pixels and the half-open bounds in the same grid.
fn for_each_component(
    plane: &mut [u8],
    w: usize,
    h: usize,
    threshold: u8,
    mut visit: impl FnMut(&[usize], [usize; 4]),
) {
    let mut pixels = Vec::new();
    for i in 0..plane.len() {
        if plane[i] <= threshold {
            continue;
        }
        plane[i] = 0;
        pixels.clear();
        pixels.push(i);
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        let mut head = 0;
        while head < pixels.len() {
            let p = pixels[head];
            head += 1;
            let (x, y) = (p % w, p / w);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for k in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let q = j * w + k;
                    if plane[q] > threshold {
                        plane[q] = 0;
                        pixels.push(q);
                    }
                }
            }
        }
        visit(&pixels, [l, t, r, b]);
    }
}

/// A smooth wash of colored light cut off by a skin boundary can trigger
/// the whole exposed limb. Check for two-sided stroke contrast on skin
/// before accepting such an edit. Leave small and weak responses alone.
fn lighting_only(skin: &[f32], delta: &[f32], edge: usize) -> bool {
    const STEP: usize = 4;
    const VISIBLE: f32 = 3.0 / 255.0;
    if edge <= 2 * STEP {
        return false;
    }
    let luma = |p: usize| {
        let i = 3 * p;
        0.299 * delta[i] + 0.587 * delta[i + 1] + 0.114 * delta[i + 2]
    };
    let (mut boundary_energy, mut strokes, mut boundary) = (0f64, 0f64, 0usize);
    for (i, d) in delta.chunks_exact(3).enumerate() {
        let peak = d[0].abs().max(d[1].abs()).max(d[2].abs());
        if peak < VISIBLE {
            continue;
        }
        let energy = f64::from(peak).powi(2);
        let (x, y) = (i % edge, i / edge);
        let mut at_border = false;
        let mut stroke = false;
        // A change cut off by the support within four samples is
        // boundary evidence. An interior peak falling by a quarter on
        // *both* sides within two samples is evidence for fine ink.
        let threshold = luma(i) - (peak * 0.25).max(VISIBLE);
        for (coord, stride) in [(x, 1), (y, edge)] {
            if coord >= STEP && coord + STEP < edge {
                let offset = STEP * stride;
                at_border |= skin[i - offset] <= 0. || skin[i + offset] <= 0.;
            }
            if coord >= STEP / 2 && coord + STEP / 2 < edge {
                let offset = STEP / 2 * stride;
                stroke |= skin[i - offset] > 0.
                    && skin[i + offset] > 0.
                    && luma(i - offset).max(luma(i + offset)) < threshold;
            }
        }
        if at_border {
            boundary_energy += energy;
        }
        if stroke {
            strokes += energy;
        }
        boundary += usize::from(at_border);
    }
    boundary >= 40 && strokes * 16. < boundary_energy
}
