//! Per-person Body High/Low Frequency (HLF) mask plane, ROI and low-frequency edge-retreat
//! permission (`state318`) builder, plus the Face+Body atlas packer consumed by S3 per-person ROIs.
//!
//! Pipeline stages per person:
//! - Pure body skin mask: `max(BodySkin, NeckSkin)` minus `FaceSkin`/`AllFace`/`Hair`/`Clothes`,
//!   noise gate `skin >= 11`, inward-only `tri_blur(r=5)` feather;
//! - Low-frequency edge-retreat permission (`state318`):
//!   `tri_blur(r=11)(erode_rect_9x9(feathered))`, blended as
//!   `low_final = mix(low, surface, state318)` so low-frequency smoothing retreats from borders;
//! - Collar-bone 3D shading protection: attenuate the mask along the ridge;
//! - Per-person ROI: active skin bbox (`>= 4`) padded `+-25px` at reference scale then `1.125x`;
//!   `detailScale` derives from the person's face area, or `1.0` when no face is detected.
//!
//! Atlas layout (`height = 2 * plane_height`): top plane = Face (see `hlf.rs`), bottom plane = Body with
//! `R` feathered/protected body mask, `G` `state318`, `B` 1-based owner, `A` reserved.

use pm_ai::{analyzer::PhotoAnalysis, anatomy::lm194};
use pm_render_contract::semantics::{
    Bank, FaceHlfRegion, HlfRegionKind, LocalToneSemantic, FACE_MASK_CHANNELS,
    HLF_NO_FACE_AREA_PCT,
};

use super::{hlf::build_face_hlf_data, semantic_bank};

/// Reference mask-buffer long side (`~1000px`); kernel radii are specified at this scale.
const REFERENCE_LONG_SIDE: f32 = 1000.0;
const FEATHER_RADIUS: f32 = 5.0;
const ERODE_RADIUS: f32 = 4.0;
const STATE318_RADIUS: f32 = 11.0;
const ROI_MARGIN: f32 = 25.0;
const ROI_EXPAND: f32 = 1.125;
const NOISE_GATE: u8 = 11;
const ROI_GATE: u8 = 4;
const COLLAR_WEIGHT: f32 = 0.7;
/// COCO-17 shoulder keypoints and the pose confidence gate shared with the clavicle ROI.
const SHOULDERS: [usize; 2] = [5, 6];
const SHOULDER_CONF: f32 = 0.30;
/// Minimum proxy-pixel shoulder distance for a meaningful collar arc.
const MIN_SHOULDER_SPAN: f32 = 8.0;

/// Published Face+Body HLF sidecar (`rgba` is `width x height` with `height = 2 * plane_height`).
pub(crate) struct HlfAtlas {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub regions: Vec<FaceHlfRegion>,
}

/// Build the Face+Body atlas. `None` only when the analysis has no semantic bank (legacy fallback).
pub(crate) fn build_hlf_atlas(
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
    makeup_protect: bool,
) -> Option<HlfAtlas> {
    let bank = semantic_bank(analysis)?;
    let (fw, fh, face_rgba, mut regions) =
        build_face_hlf_data(analysis, bank, active_face, decoded, makeup_protect)?;
    let (pw, ph) = (analysis.proxy_width as usize, analysis.proxy_height as usize);
    let plane_bytes = pw * ph * FACE_MASK_CHANNELS;
    let mut rgba = Vec::with_capacity(plane_bytes * 2);
    if (fw as usize, fh as usize) == (pw, ph) {
        rgba.extend_from_slice(&face_rgba);
    } else {
        rgba.extend(std::iter::repeat([0u8, 255, 0, 0]).take(pw * ph).flatten());
    }
    let (body_plane, body_regions) = build_body_plane(analysis, bank, active_face)?;
    rgba.extend_from_slice(&body_plane);
    regions.extend(body_regions);
    Some(HlfAtlas {
        width: pw as u32,
        height: 2 * ph as u32,
        rgba,
        regions,
    })
}

struct Person {
    slot: usize,
    face: Option<usize>,
}

/// Returns the proxy-sized Body plane (`R` mask, `G` state318, `B` owner) and its regions.
fn build_body_plane(
    analysis: &PhotoAnalysis,
    bank: Bank<'_>,
    active_face: f32,
) -> Option<(Vec<u8>, Vec<FaceHlfRegion>)> {
    let (pw, ph) = (analysis.proxy_width as usize, analysis.proxy_height as usize);
    let (sw, sh) = (analysis.source_width as f32, analysis.source_height as f32);
    if pw == 0 || ph == 0 || sw <= 0.0 || sh <= 0.0 {
        return None;
    }
    // Body `state318` defaults to 0 outside segmented body skin so low-frequency smoothing retreats at edges.
    let mut plane = vec![0u8; pw * ph * FACE_MASK_CHANNELS];
    let mut regions = Vec::new();
    let slot_faces = analysis.slot_faces();
    let headless = analysis.context.faces.is_empty();
    // The no-face fallback also runs on charts. Keep a real cropped torso
    // even without a pose, but reject a frame with no foreground evidence.
    if headless && analysis.person_count == 0 && analysis.context.poses.is_empty()
        && !(0..bank.slots()).any(|slot| {
            super::slot_pixels(bank, pw, slot).any(|i| {
                bank.slot(i, slot)[LocalToneSemantic::WholePerson.as_usize()] >= 128
            })
        })
    {
        return Some((plane, regions));
    }
    let kernel = Kernel::for_proxy(pw, ph);
    // A duplicate pose crop can call another owner's hair or garment skin.
    let mut face = super::union_mask(bank, pw, ph, &[LocalToneSemantic::FaceSkin, LocalToneSemantic::AllFace]);
    exclude_face_contours(analysis, &mut face, pw, ph);
    let occluder = super::union_mask(bank, pw, ph, &[LocalToneSemantic::Hair, LocalToneSemantic::Clothes]);
    let permission: Vec<_> = face.iter().zip(&occluder).map(|(&f, &o)| {
        let skin = 1.0 - f32::from(f) / 255.0;
        skin * skin * (1.0 - f32::from(o) / 255.0)
    }).collect();
    let min_active = 32usize.min((pw * ph / 64).max(1));
    // With no detected face, all skin shares one bounding box, one mean
    // and unit detail gain. Face-indexed frames keep a separate owner per ROI.
    let owner_count = if headless { 1 } else { bank.slots() };
    for slot in 0..owner_count {
        let face = usize::try_from(slot_faces[slot]).ok().filter(|&i| i < analysis.context.faces.len());
        // The headless fallback is a frame mode. Mixing an unmatched pose
        // into a face-indexed frame also retouches figures on stage screens.
        if (!headless && face.is_none())
            || (active_face >= 0.0 && face != Some(active_face as usize))
        {
            continue;
        }
        let person = Person { slot, face };
        let source = Crop::new(if headless { [0, 0, pw, ph] } else { bank.rect(slot) });
        if source.w == 0 || source.h == 0 {
            continue;
        }
        let raw = if headless {
            let mut skin = super::union_mask(bank, pw, ph, &[LocalToneSemantic::BodySkin, LocalToneSemantic::NeckSkin]);
            for (v, &weight) in skin.iter_mut().zip(&permission) {
                *v = (f32::from(*v) * weight).round() as u8;
            }
            skin
        } else {
            person_raw_mask(bank, &permission, slot, pw)
        };
        let Some([l, t, r, b]) = gate_bounds(&raw, source.w, source.h, ROI_GATE) else {
            continue;
        };
        let bounds = [l + source.x0, t + source.y0, r + source.x0, b + source.y0];
        let roi = expand_roi(bounds, kernel.margin, pw, ph);
        let crop = Crop::new(roi);
        let skin = crop.gather(&raw, &source);
        let clean: Vec<u8> = skin.iter().map(|&v| if v >= NOISE_GATE { v } else { 0 }).collect();
        if clean.iter().filter(|&&v| v > 0).count() < min_active {
            continue;
        }
        let feathered = tri_blur(&clean, crop.w, crop.h, kernel.feather);
        // Thin fingers and neck strips can lose their entire core to the reference erosion.
        let mut core = erode_rect(&feathered, crop.w, crop.h, kernel.erode);
        let mass = |a: &[u8]| a.iter().map(|&v| u64::from(v)).sum::<u64>();
        if mass(&core) * 3 < mass(&feathered) {
            core = erode_rect(&feathered, crop.w, crop.h, (kernel.erode / 2).max(1));
        }
        let state318 = tri_blur(&core, crop.w, crop.h, kernel.state);
        // Feather inward only: the soft mask never reaches past the segmented skin (zero leak).
        let mut mask: Vec<u8> = feathered.iter().zip(&clean).map(|(&f, &c)| f.min(c)).collect();
        let mut collar = collar_band(analysis, &person, &crop, pw, ph);
        if headless {
            // Merge measured shoulders before applying the protection once.
            for i in 1..analysis.context.poses.len() {
                let Some(slot) = analysis.owner_for_pose(i) else { continue };
                let owner = Person { slot, face: None };
                let band = collar_band(analysis, &owner, &crop, pw, ph);
                for (v, other) in collar.iter_mut().zip(band) {
                    *v = (*v).max(other);
                }
            }
        }
        for (m, &cb) in mask.iter_mut().zip(&collar) {
            if cb > 0 {
                let keep = 1.0 - f32::from(cb) * COLLAR_WEIGHT / 255.0;
                *m = (f32::from(*m) * keep) as u8;
            }
        }

        let norm = [
            roi[0] as f32 / pw as f32,
            roi[1] as f32 / ph as f32,
            roi[2] as f32 / pw as f32,
            roi[3] as f32 / ph as f32,
        ];
        let full_w = ((norm[2] - norm[0]) * sw).round().max(1.0) as u32;
        let full_h = ((norm[3] - norm[1]) * sh).round().max(1.0) as u32;
        let region = FaceHlfRegion {
            roi_norm: norm,
            full_roi_side: full_w.max(full_h),
            face_area_pct: person
                .face
                .map_or(HLF_NO_FACE_AREA_PCT, |fi| face_area_pct(analysis, fi)),
            kind: HlfRegionKind::Body,
        };
        if !region.is_valid() {
            continue;
        }
        let owner = regions.len() as u8 + 1;
        crop.scatter_mask(&mut plane, pw, &mask, &state318, owner);
        regions.push(region);
    }
    Some((plane, regions))
}

/// A neck prediction can cross the jaw, especially on a profile or a dark chin.
/// Exclude every face before both the body bounding box and the skin gate.
fn exclude_face_contours(analysis: &PhotoAnalysis, mask: &mut [u8], pw: usize, ph: usize) {
    let source = [analysis.source_width as f32, analysis.source_height as f32];
    let proxy = [pw as f32, ph as f32];
    for face in &analysis.context.faces {
        let Some(lm) = face.landmarks_194.as_deref()
            .filter(|lm| lm.len() >= lm194::TOTAL && lm.iter().flatten().all(|v| v.is_finite()))
        else { continue };
        let mid = [(lm[21][0] + lm[39][0]) * 0.5, (lm[21][1] + lm[39][1]) * 0.5];
        let dist = |i: usize| (mid[0] - lm[i][0]).hypot(mid[1] - lm[i][1]);
        let ratio = dist(lm194::JAW.start) / (dist(lm194::JAW.end - 1) + 1e-6);
        let pivot = if ratio >= 4.0 {
            lm194::LEFT_EYE_OUTER
        } else if ratio <= 0.25 {
            lm194::RIGHT_EYE_OUTER
        } else {
            lm194::NOSE_BRIDGE_TOP
        };
        let point = |i: usize, scale: f32| {
            std::array::from_fn(|axis| {
                let center = lm[pivot][axis];
                let coord = center + (lm[i][axis] - center) * scale;
                coord.clamp(0., source[axis] - 1.) * proxy[axis] / source[axis]
            })
        };
        let outline: Vec<_> = lm194::OUTER_CONTOUR
            .map(|i| point(i, if lm194::JAW.contains(&i) { 1.01 } else { 1.2 }))
            .collect();
        super::hlf::fill_polygon_u8(mask, pw, ph, &outline, 255);
        if pivot != lm194::NOSE_BRIDGE_TOP {
            let nose = [54, 59, 62, 63, 64, 65, 58, 72, 71, 70, 69].map(|i| point(i, 1.0));
            super::hlf::fill_polygon_u8(mask, pw, ph, &nose, 255);
        }
    }
}

fn face_area_pct(analysis: &PhotoAnalysis, face: usize) -> f32 {
    let bbox = analysis.context.faces[face].bbox;
    let area = (bbox[2] - bbox[0]).max(0.0) * (bbox[3] - bbox[1]).max(0.0);
    (area * 100.0 / (analysis.source_width as f32 * analysis.source_height as f32).max(1.0))
        .clamp(0.0, 100.0)
}

/// Kernel radii scaled from the 1000px reference mask grid to the analysis proxy.
struct Kernel {
    feather: usize,
    erode: usize,
    state: usize,
    margin: f32,
}
impl Kernel {
    fn for_proxy(pw: usize, ph: usize) -> Self {
        let scale = (pw.max(ph) as f32 / REFERENCE_LONG_SIDE).clamp(0.5, 2.5);
        let radius = |base: f32| ((base * scale).round() as usize).max(1);
        Self {
            feather: radius(FEATHER_RADIUS),
            erode: radius(ERODE_RADIUS),
            state: radius(STATE318_RADIUS),
            margin: ROI_MARGIN * scale,
        }
    }
}

/// Require the owning skin and exclude the strongest visible occluder across all slots.
fn person_raw_mask(bank: Bank<'_>, permission: &[f32], slot: usize, w: usize) -> Vec<u8> {
    super::slot_pixels(bank, w, slot).map(|i| {
        let pixel = bank.slot(i, slot);
        let skin = pixel[LocalToneSemantic::BodySkin.as_usize()]
            .max(pixel[LocalToneSemantic::NeckSkin.as_usize()]);
        (f32::from(skin) * permission[i]).round().clamp(0.0, 255.0) as u8
    }).collect()
}

fn gate_bounds(mask: &[u8], w: usize, h: usize, gate: u8) -> Option<[usize; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        for (x, &v) in mask[y * w..(y + 1) * w].iter().enumerate() {
            if v >= gate {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

/// `+-margin` outward, then `1.125x` about the center, clamped to the proxy: `[x0, y0, x1, y1]`.
fn expand_roi(bounds: [usize; 4], margin: f32, pw: usize, ph: usize) -> [usize; 4] {
    let m = margin.round();
    let axis = |lo: usize, hi: usize, limit: usize| {
        let (a, b) = (lo as f32 - m, hi as f32 + m);
        let (c, half) = (0.5 * (a + b), 0.5 * (b - a) * ROI_EXPAND);
        let start = (c - half).round().clamp(0.0, (limit - 1) as f32) as usize;
        let end = ((c + half).round() as usize).clamp(start + 1, limit);
        (start, end)
    };
    let (x0, x1) = axis(bounds[0], bounds[2], pw);
    let (y0, y1) = axis(bounds[1], bounds[3], ph);
    [x0, y0, x1, y1]
}

/// Axis-aligned proxy crop with gather/scatter helpers.
struct Crop {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}
impl Crop {
    fn new(roi: [usize; 4]) -> Self {
        Self { x0: roi[0], y0: roi[1], w: roi[2] - roi[0], h: roi[3] - roi[1] }
    }
    fn gather(&self, raw: &[u8], source: &Crop) -> Vec<u8> {
        let mut out = vec![0; self.w * self.h];
        let left = self.x0.max(source.x0);
        let width = (self.x0 + self.w).min(source.x0 + source.w).saturating_sub(left);
        for y in self.y0.max(source.y0)..(self.y0 + self.h).min(source.y0 + source.h) {
            let src = (y - source.y0) * source.w + (left - source.x0);
            let dst = (y - self.y0) * self.w + (left - self.x0);
            out[dst..dst + width].copy_from_slice(&raw[src..src + width]);
        }
        out
    }
    /// Overlapping persons: the stronger non-zero mask wins `R/G/B`; zero-mask background stays unowned (`0`).
    fn scatter_mask(&self, plane: &mut [u8], stride: usize, mask: &[u8], state: &[u8], owner: u8) {
        for y in 0..self.h {
            for x in 0..self.w {
                let i = y * self.w + x;
                if mask[i] == 0 {
                    continue;
                }
                let out = ((self.y0 + y) * stride + self.x0 + x) * FACE_MASK_CHANNELS;
                if mask[i] > plane[out] {
                    plane[out..out + 3].copy_from_slice(&[mask[i], state[i], owner]);
                }
            }
        }
    }
}

/// Collar-bone protection band `cb` (`0..=255`) over the crop, derived from COCO shoulder keypoints:
/// a slightly sagging arc `t in [0.18, 0.82]` toward the sternal notch. Keep a full-strength
/// ridge for measured shoulders; the less certain face estimate has no plateau.
fn collar_band(
    analysis: &PhotoAnalysis,
    person: &Person,
    crop: &Crop,
    pw: usize,
    ph: usize,
) -> Vec<u8> {
    let mut band = vec![0u8; crop.w * crop.h];
    let Some(arc) = collar_arc(analysis, person, pw, ph) else {
        return band;
    };
    // Center the measured shoulder ribbon at 7.5% of the span and feather
    // across the proxy's blur support. The estimated arc has no plateau.
    let (width, feather) = if arc.from_pose {
        let radius = (0.075 * arc.span).max(1.);
        let fade = (0.0125 * pw.min(ph) as f32).clamp(1., radius);
        (radius + fade, 2. * fade)
    } else {
        let radius = (0.065 * arc.span).max(1.);
        (radius, radius)
    };
    let (lo, hi) = arc.points.iter().fold(([f32::MAX; 2], [f32::MIN; 2]), |(lo, hi), p| {
        ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])])
    });
    let x_range = (lo[0] - width).floor().max(crop.x0 as f32) as usize..((hi[0] + width).ceil() as usize + 1).min(crop.x0 + crop.w);
    let y_range = (lo[1] - width).floor().max(crop.y0 as f32) as usize..((hi[1] + width).ceil() as usize + 1).min(crop.y0 + crop.h);
    for y in y_range {
        for x in x_range.clone() {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let dist = arc
                .points
                .windows(2)
                .map(|s| segment_distance(p, s[0], s[1]))
                .fold(f32::MAX, f32::min);
            let v = ((width - dist) / feather).clamp(0.0, 1.0);
            band[(y - crop.y0) * crop.w + (x - crop.x0)] = (255.0 * v * v * (3.0 - 2.0 * v)).round() as u8;
        }
    }
    band
}

struct Arc {
    points: Vec<[f32; 2]>,
    span: f32,
    from_pose: bool,
}

fn collar_arc(analysis: &PhotoAnalysis, person: &Person, pw: usize, ph: usize) -> Option<Arc> {
    let to_proxy = |x: f32, y: f32| {
        [
            x * (pw.saturating_sub(1)) as f32 / (analysis.source_width.max(2) - 1) as f32,
            y * (ph.saturating_sub(1)) as f32 / (analysis.source_height.max(2) - 1) as f32,
        ]
    };
    let face = person.face.map(|fi| &analysis.context.faces[fi]);
    let poses = &analysis.context.poses;
    let pose = poses.iter().enumerate().find_map(|(i, pose)| {
        (analysis.owner_for_pose(i) == Some(person.slot)).then_some(pose)
    });
    let mut shoulders = pose.and_then(|p| {
        let [l, r] = SHOULDERS.map(|i| p.keypoints[i]);
        (l[2] >= SHOULDER_CONF && r[2] >= SHOULDER_CONF && [l[0], l[1], r[0], r[1]].iter().all(|v| v.is_finite()))
            .then(|| [to_proxy(l[0], l[1]), to_proxy(r[0], r[1])])
    });
    let from_pose = shoulders.is_some();
    let mut away_from_head = [0.0f32, 1.0];
    if shoulders.is_none() {
        // Face-box estimate: shoulders ~ 2.6 face widths apart, one face height below the chin.
        let f = face?;
        let (a, b) = (to_proxy(f.bbox[0], f.bbox[1]), to_proxy(f.bbox[2], f.bbox[3]));
        let (fw, fh) = (b[0] - a[0], b[1] - a[1]);
        let cx = 0.5 * (a[0] + b[0]);
        let y = b[1] + 0.9 * fh;
        shoulders = Some([[cx - 1.3 * fw, y], [cx + 1.3 * fw, y]]);
    } else if let Some(f) = face {
        let (a, b) = (to_proxy(f.bbox[0], f.bbox[1]), to_proxy(f.bbox[2], f.bbox[3]));
        let [l, r] = shoulders.unwrap();
        let mid = [0.5 * (l[0] + r[0]), 0.5 * (l[1] + r[1])];
        let head = [0.5 * (a[0] + b[0]) - mid[0], 0.5 * (a[1] + b[1]) - mid[1]];
        let dir = [r[0] - l[0], r[1] - l[1]];
        let mut normal = [-dir[1], dir[0]];
        if normal[0] * head[0] + normal[1] * head[1] > 0.0 {
            normal = [-normal[0], -normal[1]];
        }
        let len = normal[0].hypot(normal[1]).max(1e-6);
        away_from_head = [normal[0] / len, normal[1] / len];
    }
    let [l, r] = shoulders?;
    let span = (r[0] - l[0]).hypot(r[1] - l[1]);
    if span < MIN_SHOULDER_SPAN {
        return None;
    }
    let sag = 0.055 * span;
    let points = (0..=24)
        .map(|i| {
            let t = 0.18 + 0.64 * i as f32 / 24.0;
            let offset = (2.0 * t - 1.0).abs();
            let drop = sag * (1.0 - if from_pose { offset } else { offset * offset });
            [
                l[0] + (r[0] - l[0]) * t + away_from_head[0] * drop,
                l[1] + (r[1] - l[1]) * t + away_from_head[1] * drop,
            ]
        })
        .collect();
    Some(Arc { points, span, from_pose })
}

fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-9);
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0);
    (p[0] - a[0] - ab[0] * t).hypot(p[1] - a[1] - ab[1] * t)
}

/// Exact separable triangular blur (`weights = r + 1 - |k|`, `denominator = (r + 1)^2` per axis,
/// edge clamp, `u8` truncation after each axis) evaluated with two sliding box sums per line.
fn tri_blur(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    let mut line = vec![0u8; w.max(h)];
    let mut out_line = vec![0u8; w.max(h)];
    for y in 0..h {
        tri_blur_line(&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w], radius);
    }
    let mut dst = vec![0u8; w * h];
    for x in 0..w {
        for y in 0..h {
            line[y] = tmp[y * w + x];
        }
        tri_blur_line(&line[..h], &mut out_line[..h], radius);
        for y in 0..h {
            dst[y * w + x] = out_line[y];
        }
    }
    dst
}

fn tri_blur_line(src: &[u8], dst: &mut [u8], radius: usize) {
    let n = src.len();
    let r = radius;
    let denom = ((r + 1) * (r + 1)) as u32;
    // p[j] = src[clamp(j - r)] for j in 0..n + 2r; tri(x) = sum_{i=0..=r} B[x + i], B[y] = sum_{j=0..=r} p[y + j].
    let p = |j: usize| u32::from(src[j.saturating_sub(r).min(n - 1)]);
    let mut boxed = vec![0u32; n + r];
    let mut sum: u32 = (0..=r).map(p).sum();
    boxed[0] = sum;
    for y in 1..n + r {
        sum = sum + p(y + r) - p(y - 1);
        boxed[y] = sum;
    }
    let mut acc: u32 = boxed[..=r].iter().sum();
    dst[0] = (acc / denom) as u8;
    for x in 1..n {
        acc = acc + boxed[x + r] - boxed[x - 1];
        dst[x] = (acc / denom) as u8;
    }
}

/// `cv::erode(MORPH_RECT, (2r+1)x(2r+1))` with replicated borders.
fn erode_rect(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let r = radius as isize;
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (-r..=r)
                .map(|d| src[y * w + (x as isize + d).clamp(0, w as isize - 1) as usize])
                .min()
                .unwrap_or(0);
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            dst[y * w + x] = (-r..=r)
                .map(|d| tmp[(y as isize + d).clamp(0, h as isize - 1) as usize * w + x])
                .min()
                .unwrap_or(0);
        }
    }
    dst
}
