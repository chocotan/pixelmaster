//! The deployed RGBM endpoint predicts a composed correction. Keep its
//! input in the same framing as the training crops, with separate ownership masks.
use super::{bounds::BoundsClass, Context, MaskMode, Roi};
use pm_ai::body_parser::{FineSemantic as Part, LocalToneSemantic as Sem};

pub(super) struct StretchMarks {
    pub(super) rois: Vec<Roi>,
    masks: Vec<Option<Coverage>>,
    width: usize,
}

// Temporary labels distinguish admitted seeds from undecided adjacent skin.
// Only admitted labels survive in the final output gate.
const WAIST_SKIN: u8 = 1;
const LIMB_SKIN: u8 = 2;
const UPPER_SKIN: u8 = 3;

struct Coverage {
    rect: [usize; 4],
    alpha: Vec<u8>,
}

impl StretchMarks {
    pub(super) fn allows(&self, slot: usize, i: usize) -> bool {
        let Some(mask) = self.masks[slot].as_ref() else {
            return false;
        };
        let [l, t, r, b] = mask.rect;
        let (x, y) = (i % self.width, i / self.width);
        if x < l || y < t || x >= r || y >= b {
            return false;
        }
        mask.alpha[(y - t) * (r - l) + x - l] != 0
    }
}

impl Context {
    pub(super) fn stretch_marks(&self) -> &StretchMarks {
        self.stretch_marks.get_or_init(|| {
            let mut marks = StretchMarks {
                width: self.analysis.proxy_width as usize,
                masks: (0..self.slot_count()).map(|_| None).collect(),
                rois: Vec::new(),
            };
            for &body in &self.bodies {
                let regions = self.separate_leg_regions(body.slot);
                let Some((source, coverage)) = self.stretch_support(body.slot, regions.is_some())
                else {
                    continue;
                };
                for &region in regions.as_deref().unwrap_or(std::slice::from_ref(&source)) {
                    if let Some(rect) = self.project_rect(region) {
                        marks.rois.push(Roi {
                            rect,
                            mode: MaskMode::StretchMarks,
                            ..body
                        });
                    }
                }
                marks.masks[body.slot] = Some(coverage);
            }
            marks
        })
    }

    /// Isolated legs in a headless crop can form two disjoint proposals.
    /// Sample exposed skin at short edge 128. Both knees must land on
    /// independent components or the original single ROI is retained.
    fn separate_leg_regions(&self, slot: usize) -> Option<Vec<[f64; 4]>> {
        let a = &self.analysis;
        if !a.context.faces.is_empty() || self.bodies.len() != 1 {
            return None;
        }
        let pts = &self.pose_for_slot(slot, self.slot_faces[slot])?.keypoints;
        if pts[5..=10].iter().any(|point| point[2] >= 0.25)
            || [13, 14]
                .iter()
                .any(|&i| pts[i][2] < 0.25 || !pts[i].iter().all(|v| v.is_finite()))
        {
            return None;
        }
        let (sw, sh) = (f64::from(a.source_width), f64::from(a.source_height));
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        let scale = pw.min(ph) as f64 / 128.;
        let (w, h) = ((pw as f64 / scale) as usize, (ph as f64 / scale) as usize);
        let mut active = vec![false; w * h];
        for (i, flag) in active.iter_mut().enumerate() {
            let cx = (i % w) as f64 + 0.5;
            let cy = (i / w) as f64 + 0.5;
            *flag = crate::retouch::dsp::bilinear(
                cx * pw as f64 / w as f64 - 0.5,
                cy * ph as f64 / h as f64 - 0.5,
                pw,
                ph,
                |x, y| f32::from(self.slot_pixel(y * pw + x, slot)[Sem::BodySkin as usize]),
            ) > 32.;
        }
        let mut out = Vec::with_capacity(2);
        for &[x, y, _] in &pts[13..15] {
            let (x, y) = (
                (f64::from(x) * w as f64 / sw) as usize,
                (f64::from(y) * h as f64 / sh) as usize,
            );
            if x >= w || y >= h || !active[y * w + x] {
                return None;
            }
            let mut bounds = [x, y, x, y];
            active[y * w + x] = false;
            let mut stack = vec![(x, y)];
            let mut count = 0;
            while let Some((u, v)) = stack.pop() {
                count += 1;
                bounds = [
                    bounds[0].min(u),
                    bounds[1].min(v),
                    bounds[2].max(u),
                    bounds[3].max(v),
                ];
                for j in v.saturating_sub(1)..=(v + 1).min(h - 1) {
                    for i in u.saturating_sub(1)..=(u + 1).min(w - 1) {
                        if std::mem::take(&mut active[j * w + i]) {
                            stack.push((i, j))
                        }
                    }
                }
            }
            if count < 64 {
                return None;
            }
            let [l, t, r, b] = bounds;
            let left = l.saturating_sub(6);
            let top = t.saturating_sub(6);
            out.push([
                left as f64 * sw / w as f64,
                top as f64 * sh / h as f64,
                (left + r - l + 13).min(w) as f64 * sw / w as f64,
                (top + b - t + 13).min(h) as f64 * sh / h as f64,
            ]);
        }
        Some(out)
    }

    fn stretch_support(&self, slot: usize, paired_legs: bool) -> Option<([f64; 4], Coverage)> {
        use Part::*;
        let a = &self.analysis;
        let fine = a.fine_masks[slot].as_deref()?;
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        let (w, h) = (f64::from(a.source_width), f64::from(a.source_height));
        let (sx, sy) = (w / pw as f64, h / ph as f64);
        let [l, t, r, b] = self.owner_bounds[slot].rect(BoundsClass::BodySkin).edges();
        if l >= r || t >= b {
            return None;
        }
        let mut alpha = vec![0u8; (r - l) * (b - t)];
        let mut trunk_pixels = 0;

        let face = self.slot_faces[slot];
        let pose = self.pose_for_slot(slot, face);
        let closeup = a.context.faces.is_empty() && self.bodies.len() == 1;
        // In a framed portrait, a visible shoulder or chest alone does not
        // locate the waist. Project the 17-point shoulder / hip candidate in
        // source coordinates; crop rotation is applied by project_rect.
        let mut source = [0., 0., w, h];
        let anchors = pose.and_then(|pose| {
            let k = &pose.keypoints;
            let midpoint = |i: usize| {
                let [p, q] = [k[i], k[i + 1]];
                [p, q]
                    .iter()
                    .all(|v| v[2] >= 0.25 && v[0].is_finite() && v[1].is_finite())
                    .then_some((
                        f64::from((p[0] + q[0]) * 0.5),
                        f64::from((p[1] + q[1]) * 0.5),
                    ))
            };
            Some((midpoint(5)?, midpoint(11)?))
        });
        let mut waist = None;
        if let Some(((ax, ay), (bx, by))) = anchors {
            let d = (bx - ax).hypot(by - ay);
            if d < 1. {
                return None;
            }
            let (cx, cy) = (0.5 * (ax + bx), 0.4 * ay + 0.6 * by);
            if !closeup {
                source = [
                    (cx - 0.625 * d).trunc().max(0.),
                    (cy - 0.5 * d).trunc().max(0.),
                    (cx + 0.625 * d).trunc().min(w - 1.),
                    (cy + 0.5 * d).trunc().min(h - 1.),
                ];
            }
            waist = Some(((ax + bx) * 0.5, (ay + by) * 0.5, bx - ax, by - ay));
        } else if !closeup {
            return None;
        }

        // Use the original parser confidence as the fourth input channel.
        // Keep only the owner's clean torso/upper-leg skin. Without a head,
        // the parser may classify an isolated thigh as an arm and vice versa.
        // One visible hip does not locate a torso. A knee or a single
        // shoulder often survives on cropped thighs and must not veto them.
        let isolated_limb = closeup && anchors.is_none();
        let mut limb_pixels = 0;
        for y in t..b {
            for x in l..r {
                let i = y * pw + x;
                let px = self.slot_pixel(i, slot);
                let body = px[Sem::BodySkin as usize];
                if body < 64 {
                    continue;
                }
                let mut above_waist = false;
                if let Some((mx, my, dx, dy)) = waist {
                    let (u, v) = ((x as f64 + 0.5) * sx, (y as f64 + 0.5) * sy);
                    if u < source[0] || v < source[1] || u >= source[2] || v >= source[3] {
                        continue;
                    }
                    above_waist = (u - mx) * dx + (v - my) * dy < 0.;
                }
                let sample = |part| fine.sample(x as u32, y as u32, part);
                if [Sem::Hair, Sem::AllFace, Sem::Clothes, Sem::NeckSkin]
                    .into_iter()
                    .any(|k| px[k as usize] >= 26)
                    || [UpperCloth, LowerCloth].into_iter().any(|p| sample(p) >= 26)
                    // Headless paired thighs can be mislabeled entirely as hands.
                    // Trust separate knee components only with no upper limbs in pose.
                    || (!paired_legs && [LeftHand, RightHand].into_iter().any(|p| sample(p) >= 26))
                    || (0..self.slot_count()).any(|s| {
                        s != slot && self.slot_pixel(i, s)[Sem::WholePerson as usize] >= 26
                    })
                {
                    continue;
                }
                let idx = (y - t) * (r - l) + x - l;
                let torso = sample(Torso)
                    .saturating_add(sample(LeftUpLeg))
                    .saturating_add(sample(RightUpLeg));
                if paired_legs || torso >= 128 {
                    alpha[idx] = if above_waist { UPPER_SKIN } else { WAIST_SKIN };
                    trunk_pixels += usize::from(!above_waist);
                } else if isolated_limb
                    && [
                        LeftLowArm,
                        RightLowArm,
                        LeftUpArm,
                        RightUpArm,
                        LeftLowLeg,
                        RightLowLeg,
                    ]
                    .into_iter()
                    .any(|p| sample(p) >= 128)
                {
                    alpha[idx] = LIMB_SKIN;
                    limb_pixels += 1;
                }
            }
        }
        // Evaluate exposure inside the proposed crop, not over unrelated
        // bare arms or neck. Small edge fragments cannot admit a portrait.
        let area = (source[2] - source[0]) * (source[3] - source[1]) / (sx * sy);
        let ref_area = usize::try_from(face)
            .ok()
            .and_then(|id| a.context.faces.get(id))
            .map(|f| {
                let [x, y, r, b] = f.bbox;
                f64::from((r - x).max(0.) * (b - y).max(0.)) / (sx * sy)
            })
            .unwrap_or(0.);
        let use_limb = limb_pixels > trunk_pixels && (limb_pixels as f64) >= 0.08 * area;
        if area <= 0. || (!use_limb && (trunk_pixels as f64) < (0.02 * area).max(0.5 * ref_area)) {
            return None;
        }
        if waist.is_some() {
            join_waist_skin(&mut alpha, r - l);
        }
        if limb_pixels > 0 && !use_limb {
            alpha
                .iter_mut()
                .filter(|v| **v == LIMB_SKIN)
                .for_each(|v| *v = 0);
        }
        Some((
            source,
            Coverage {
                rect: [l, t, r, b],
                alpha,
            },
        ))
    }
}

/// The waist marks the seed region, not the edge of a repair. Follow
/// connected skin up to the garment or silhouette. This avoids a straight
/// seam through upper striae without admitting a separate chest region.
fn join_waist_skin(alpha: &mut [u8], stride: usize) {
    let mut stack = Vec::new();
    let neighbors = |i: usize| {
        [
            i.wrapping_sub(stride),
            i + stride,
            if !i.is_multiple_of(stride) {
                i - 1
            } else {
                usize::MAX
            },
            if i % stride + 1 < stride {
                i + 1
            } else {
                usize::MAX
            },
        ]
    };
    for i in 0..alpha.len() {
        if alpha[i] == UPPER_SKIN
            && neighbors(i)
                .iter()
                .any(|&n| alpha.get(n) == Some(&WAIST_SKIN))
        {
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        if alpha[i] != UPPER_SKIN {
            continue;
        }
        alpha[i] = WAIST_SKIN;
        for n in neighbors(i) {
            if alpha.get(n) == Some(&UPPER_SKIN) {
                stack.push(n);
            }
        }
    }
    for pixel in alpha {
        if *pixel == UPPER_SKIN {
            *pixel = 0;
        }
    }
}

/// A repeated illumination pattern that continues onto clothing can look
/// like striae. Require the same spacing in skin and across the skin edge:
/// a regular pattern confined to skin can itself be the intended edit.
pub(super) fn protect_cast_shadows(rgb: &[f32], skin: &[f32], delta: &mut [f32], edge: usize) {
    use crate::retouch::dsp::{bilinear, dilate_blur_2d};
    const GRID: usize = 128;
    if edge < GRID || !edge.is_multiple_of(GRID) {
        return;
    }
    // Box means are independent of the quarter-turn or mirror direction.
    let block = edge / GRID;
    let mut samples = vec![(0., 0.); GRID * GRID];
    for (i, sample) in samples.iter_mut().enumerate() {
        let start = (i / GRID * edge + i % GRID) * block;
        let (mut luma, mut coverage) = (0f64, 0f64);
        for dy in 0..block {
            for dx in 0..block {
                let p = start + dy * edge + dx;
                luma += 0.299 * f64::from(rgb[3 * p])
                    + 0.587 * f64::from(rgb[3 * p + 1])
                    + 0.114 * f64::from(rgb[3 * p + 2]);
                coverage += f64::from(skin[p]);
            }
        }
        let scale = 255. / (block * block) as f64;
        *sample = ((luma * scale) as f32, (coverage * scale) as f32);
    }

    let mut shadow = vec![0f32; GRID * GRID];
    let mut windows = Vec::new();
    for (pitch, step) in [(GRID, 1), (1, GRID)] {
        // Test three full cycles at each scale. One or two skin edges alone
        // cannot explain six alternating, similarly contrasted half-cycles.
        for half in 2..=GRID / 8 {
            windows.clear();
            let mut skin_lines = 0;
            let mut crossings = 0;
            let span = 6 * half;
            for row in 0..GRID {
                let (mut on_skin, mut crosses) = (false, false);
                for col in 0..GRID - span {
                    let first = row * pitch + col * step;
                    let mut prev = samples[first];
                    let mut n_skin = usize::from(prev.1 > 128.);
                    let mut n_other = usize::from(prev.1 < 64.);
                    let mut transitions = 0;
                    let mut sign = 0f32;
                    let (mut lo, mut hi) = (255f32, 0f32);
                    for k in 1..=6 {
                        let cur = samples[first + k * half * step];
                        let d = cur.0 - prev.0;
                        if d.abs() < 10. || d * sign > 0. {
                            lo = 0.;
                            break;
                        }
                        lo = lo.min(d.abs());
                        hi = hi.max(d.abs());
                        transitions += usize::from((cur.1 > 128.) != (prev.1 > 128.));
                        n_skin += usize::from(cur.1 > 128.);
                        n_other += usize::from(cur.1 < 64.);
                        sign = d;
                        prev = cur;
                    }
                    if lo == 0. || lo * 3. < hi {
                        continue;
                    }
                    let crossing = n_skin >= 2 && n_other >= 2 && transitions == 1;
                    on_skin |= n_skin >= 6;
                    crosses |= crossing;
                    if n_skin >= 6 || crossing {
                        windows.push(first);
                    }
                }
                skin_lines += usize::from(on_skin);
                crossings += usize::from(crosses);
            }
            if skin_lines < 8 || crossings < 3 {
                continue;
            }
            let mut field = vec![0f32; GRID * GRID];
            for &start in &windows {
                for k in 0..=span {
                    field[start + k * step] = 1.;
                }
            }
            // Carry the guard two periods beyond the high-contrast core and
            // feather its edge. Leave corrections elsewhere untouched.
            let blurred = dilate_blur_2d(&field, GRID, 4 * half, half);
            for (s, v) in shadow.iter_mut().zip(blurred) {
                *s = s.max(v);
            }
        }
    }
    if shadow.iter().all(|&v| v == 0.) {
        return;
    }
    let center = |p: usize| (p as f64 + 0.5) / block as f64 - 0.5;
    for (i, d) in delta.chunks_exact_mut(3).enumerate() {
        let protect = bilinear(center(i % edge), center(i / edge), GRID, GRID, |x, y| {
            shadow[y * GRID + x]
        });
        for v in d {
            *v *= 1. - protect;
        }
    }
}
