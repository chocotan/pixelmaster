use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::warp::LiquifyParams;
use pm_engine::{AdjustParams, RenderBackend};

/// Person-major `local_tone_bank` layout: 4 person slots × 17 semantic channels = 68 bytes/pixel.
const PERSON_SLOTS: usize = 4;
const SEMANTICS_PER_SLOT: usize = 17;
const BANK_STRIDE: usize = PERSON_SLOTS * SEMANTICS_PER_SLOT;

/// Named semantic channel indices inside each 17-channel slot of `PhotoAnalysis::local_tone_bank`.
mod semantic {
    pub const FACE_SKIN: usize = 3;
    pub const BODY_SKIN: usize = 4;
    pub const BACKGROUND: usize = 11;
    pub const NECK_OR_EXTRA_SKIN: usize = 13;
    /// Facial features protected during skin retouching (eyes, brows, lips, teeth, hair/accessories).
    pub const FACE_PROTECTION: [usize; 8] = [6, 7, 8, 9, 10, 14, 15, 16];
    /// Complete face mask channels (skin + facial features) for AI Face Freeze.
    pub const FACE_FREEZE: [usize; 10] = [3, 6, 7, 8, 9, 10, 13, 14, 15, 16];
}

fn under_eye_alpha(x: f32, y: f32, eye: [f32; 3], horizontal: [f32; 2]) -> u8 {
    if eye[2] <= 0.0 {
        return 0;
    }
    let dx = ((x - eye[0]) * horizontal[0] + (y - eye[1]) * horizontal[1]) / (eye[2] * 1.6);
    let dy = (-(x - eye[0]) * horizontal[1] + (y - eye[1]) * horizontal[0] - eye[2] * 0.9)
        / (eye[2] * 0.75);
    ((1.0 - ((dx * dx + dy * dy).sqrt() - 0.7) / 0.3).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Build RGBA8 portrait mask bank (`[skin, protection, body, under_eye_pouch]`).
pub fn build_portrait_mask_rgba(
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> Option<(u32, u32, Vec<u8>)> {
    if active_face < 0.0 {
        if let Some(rgba) = analysis.face_mask_rgba.as_ref() {
            if rgba.len() == (analysis.proxy_width as usize) * (analysis.proxy_height as usize) * 4
            {
                return Some((analysis.proxy_width, analysis.proxy_height, rgba.clone()));
            }
        }
    }
    let bank = analysis.local_tone_bank.as_deref()?;
    let width = analysis.proxy_width as usize;
    let height = analysis.proxy_height as usize;
    if bank.len() != width.checked_mul(height)?.checked_mul(BANK_STRIDE)? {
        return None;
    }
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };
    let eyes: Vec<_> = analysis
        .context
        .faces
        .iter()
        .enumerate()
        .filter(|(index, _)| active_face < 0.0 || *index == active_face as usize)
        .filter_map(|(_, face)| face.regions)
        .flat_map(|regions| {
            let dx = regions.eye_r[0] - regions.eye_l[0];
            let dy = regions.eye_r[1] - regions.eye_l[1];
            let length = dx.hypot(dy).max(1e-6);
            [
                (regions.eye_l, [dx / length, dy / length]),
                (regions.eye_r, [dx / length, dy / length]),
            ]
        })
        .collect();
    let mut rgba = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * BANK_STRIDE;
            let mut coverage = 0u8;
            let mut body = 0u8;
            let mut protection = 0u8;
            for slot in 0..PERSON_SLOTS {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let slot_base = base + slot * SEMANTICS_PER_SLOT;
                coverage = coverage
                    .max(bank[slot_base + semantic::FACE_SKIN])
                    .max(bank[slot_base + semantic::NECK_OR_EXTRA_SKIN]);
                body = body.max(bank[slot_base + semantic::BODY_SKIN]);
                for sem in semantic::FACE_PROTECTION {
                    protection = protection.max(bank[slot_base + sem]);
                }
            }
            let out = (y * width + x) * 4;
            let under_eye = if coverage == 0 {
                0
            } else {
                let sx = (x as f32 + 0.5) * analysis.source_width as f32 / width as f32 - 0.5;
                let sy = (y as f32 + 0.5) * analysis.source_height as f32 / height as f32 - 0.5;
                eyes.iter()
                    .map(|(eye, horizontal)| under_eye_alpha(sx, sy, *eye, *horizontal))
                    .max()
                    .unwrap_or(0)
            };
            rgba[out..out + 4].copy_from_slice(&[coverage, protection, body, under_eye]);
        }
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Build visual ruby overlay RGBA for inspecting a local mask channel or semantic slot.
pub fn build_local_overlay_rgba(
    analysis: &PhotoAnalysis,
    mask: u8,
    semantic: u8,
) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    if mask >= 6 || semantic as usize >= SEMANTICS_PER_SLOT || bank.len() % BANK_STRIDE != 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(bank.len() / SEMANTICS_PER_SLOT);
    for pixel in bank.chunks_exact(BANK_STRIDE) {
        let coverage = match mask {
            0 => (0..PERSON_SLOTS)
                .map(|slot| pixel[slot * SEMANTICS_PER_SLOT + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => pixel[semantic::BACKGROUND],
            _ => pixel[(mask as usize - 2) * SEMANTICS_PER_SLOT + semantic as usize],
        };
        let alpha = ((coverage as u16 * 140) / 255) as u8;
        rgba.extend_from_slice(&[255, 64, 96, alpha]);
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Maps settled output normalized `(u, v)` coordinates back into uncropped,
/// unwarped source normalized `(u_src, v_src)` coordinates for aligned mask overlays.
pub(crate) struct OutputToSourceMapper {
    crop: pm_engine::crop::CropFrame,
    field: std::sync::Arc<pm_ai::warp::DenseWarpBuild>,
    lens: [f32; 3],
    sw: f32,
    sh: f32,
    dense_identity: bool,
    geometry_identity: bool,
    identity: bool,
}

impl OutputToSourceMapper {
    pub(crate) fn new(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<Self> {
        Self::with_max_edge(analysis, params, 768)
    }

    fn with_max_edge(analysis: &PhotoAnalysis, params: &AdjustParams, max_edge: u32) -> Result<Self> {
        let crop = params.crop.frame(pm_engine::crop::SourceSize {
            width: analysis.source_width,
            height: analysis.source_height,
        }).map_err(anyhow::Error::msg)?;
        let lens = [params.distortion, params.keystone_v, params.keystone_h];
        anyhow::ensure!(lens.iter().all(|v| v.is_finite()), "non-finite lens geometry parameter");
        let field = build_dense_warp_cached(analysis, params, max_edge)?;
        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let [a, b, c, d, e, f] = crop.affine;
        let crop_identity = (a - sw as f64).abs() < 1e-4
            && b.abs() < 1e-4 && c.abs() < 1e-4 && d.abs() < 1e-4
            && (e - sh as f64).abs() < 1e-4 && f.abs() < 1e-4;
        // The shared field is immutable; scanning it per mask sample makes preparation quadratic.
        let dense_identity = field.field.is_identity();
        let mut mapper = Self { crop, field, lens, sw, sh, dense_identity, geometry_identity: false, identity: false };
        mapper.geometry_identity = dense_identity && mapper.lens_coefficients().iter().all(|v| v.abs() <= 1e-4);
        mapper.identity = crop_identity && mapper.geometry_identity;
        Ok(mapper)
    }

    fn lens_coefficients(&self) -> [f32; 3] {
        [
            (self.lens[0] / 100.0).clamp(-1.0, 1.0),
            (self.lens[1] / 100.0).clamp(-1.0, 1.0) * 0.35,
            (self.lens[2] / 100.0).clamp(-1.0, 1.0) * 0.35,
        ]
    }

    #[inline]
    fn geometry_is_identity(&self) -> bool {
        self.geometry_identity
    }

    #[inline]
    pub(crate) fn is_identity(&self) -> bool { self.identity }

    #[inline]
    pub(crate) fn output_fit(&self, max_w: u32, max_h: u32) -> (u32, u32) {
        self.crop.fit(max_w.max(1), max_h.max(1)).unwrap_or((max_w.max(1), max_h.max(1)))
    }

    /// S1 order: crop boundary -> lens -> pixel-center dense backmap -> source boundary.
    fn map_boundary(&self, p: [f32; 2]) -> [f32; 2] {
        let p = pm_render_contract::geometry::lens_backmap(p, [self.sw, self.sh], self.lens_coefficients());
        let (x, y) = eval_dense_inverse_warp(&self.field.field, 0.0, p[0], p[1], self.sh);
        [x, y]
    }

    pub(crate) fn output_to_source_boundary(&self, uv: [f64; 2]) -> [f64; 2] {
        let p = self.crop.output_to_source(uv);
        if self.geometry_is_identity() { return p; }
        self.map_boundary(p.map(|v| v as f32)).map(f64::from)
    }

    /// Invert the dense field, then the monotone lens backmap, then crop.
    fn source_preimages(&self, sx: f32, sy: f32) -> Result<Vec<[f64; 2]>> {
        anyhow::ensure!(sx.is_finite() && sy.is_finite(), "non-finite source geometry point");
        let source = [sx, sy];
        let mut p = source;
        if !self.dense_identity {
            let residual = |p: [f32; 2]| {
                let q = eval_dense_inverse_warp(&self.field.field, 0.0, p[0], p[1], self.sh);
                [q.0 - source[0], q.1 - source[1]]
            };
            let norm = |r: [f32; 2]| r[0].abs().max(r[1].abs());
            let mut converged = false;
            for _ in 0..32 {
                let r = residual(p);
                if norm(r) <= 0.01 { converged = true; break; }
                let h = 0.25;
                let rx = residual([p[0] + h, p[1]]);
                let lx = residual([p[0] - h, p[1]]);
                let ry = residual([p[0], p[1] + h]);
                let ly = residual([p[0], p[1] - h]);
                let (a, c) = ((rx[0]-lx[0])/(2.0*h), (rx[1]-lx[1])/(2.0*h));
                let (b, d) = ((ry[0]-ly[0])/(2.0*h), (ry[1]-ly[1])/(2.0*h));
                let det = a*d-b*c;
                anyhow::ensure!(det.is_finite() && det > 1e-6, "source dense geometry has no reliable inverse (folded/singular backmap)");
                let step = [(d*r[0]-b*r[1])/det, (a*r[1]-c*r[0])/det];
                let mut gain = 1.0;
                let mut next = None;
                for _ in 0..12 {
                    let q = [p[0]-step[0]*gain, p[1]-step[1]*gain];
                    if q.iter().all(|v| v.is_finite()) && norm(residual(q)) < norm(r) { next = Some(q); break; }
                    gain *= 0.5;
                }
                p = next.ok_or_else(|| anyhow::anyhow!("source dense geometry inverse did not converge"))?;
            }
            anyhow::ensure!(converged || norm(residual(p)) <= 0.01, "source dense geometry inverse did not converge");
        }
        let p = pm_render_contract::geometry::lens_inverse_backmap(
            p.map(f64::from), [self.sw, self.sh], self.lens_coefficients());
        Ok(vec![self.crop.source_to_output(p)])
    }

    fn output_contains(uv: [f64; 2]) -> bool {
        uv.iter().all(|v| (-1e-6..=1.0+1e-6).contains(v))
    }

    /// Point consumers require one visible branch; ROI consumers use all branches instead.
    pub(crate) fn source_to_output_norm(&self, sx: f32, sy: f32) -> Result<(f32, f32)> {
        let preimages = self.source_preimages(sx, sy)?;
        let visible: Vec<_> = preimages.iter().copied().filter(|uv| Self::output_contains(*uv)).collect();
        anyhow::ensure!(visible.len() <= 1, "source geometry point has multiple visible preimages; landmark/shape feature is not applicable");
        let uv = visible.first().or_else(|| (preimages.len() == 1).then(|| &preimages[0]))
            .ok_or_else(|| anyhow::anyhow!("source geometry point has no unique inverse"))?;
        let p = self.crop.output_to_source(*uv).map(|v| v as f32);
        let rx = self.map_boundary([p[0]+0.25, p[1]]);
        let lx = self.map_boundary([p[0]-0.25, p[1]]);
        let ry = self.map_boundary([p[0], p[1]+0.25]);
        let ly = self.map_boundary([p[0], p[1]-0.25]);
        let det = ((rx[0]-lx[0])*(ry[1]-ly[1]) - (ry[0]-ly[0])*(rx[1]-lx[1]))*4.0;
        anyhow::ensure!(det.is_finite() && det.abs() > 1e-6, "source geometry point has a singular inverse; landmark/shape feature is not applicable");
        Ok((uv[0] as f32, uv[1] as f32))
    }

    pub(crate) fn source_is_visible(&self, p: [f32; 2]) -> bool {
        self.source_preimages(p[0], p[1]).map_or(true, |points| points.into_iter().any(Self::output_contains))
    }

    /// Nonlinear ROI extrema need boundary samples, not just four crop-transformed corners.
    /// None means no intersection with the visible image; inversion failures remain errors.
    pub(crate) fn project_source_rect(&self, rect: [f64; 4]) -> Result<Option<[f64; 4]>> {
        let [l, t, r, b] = rect;
        if self.geometry_is_identity() {
            let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for p in [[l, t], [r, t], [l, b], [r, b]] {
                for uv in self.source_preimages(p[0] as f32, p[1] as f32)? {
                    bounds[0] = bounds[0].min(uv[0]);
                    bounds[1] = bounds[1].min(uv[1]);
                    bounds[2] = bounds[2].max(uv[0]);
                    bounds[3] = bounds[3].max(uv[1]);
                }
            }
            return Ok(bounds.iter().all(|v| v.is_finite()).then_some(bounds));
        }
        let nx = (((r-l).abs() * self.field.field.width as f64 / self.sw as f64 * 0.5).ceil() as usize).clamp(12, 48);
        let ny = (((b-t).abs() * self.field.field.height as f64 / self.sh as f64 * 0.5).ceil() as usize).clamp(12, 48);
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (count, horizontal) in [(nx, true), (ny, false)] {
            for i in 0..=count {
                let s = i as f64 / count as f64;
                let points = if horizontal { [[l+(r-l)*s, t], [l+(r-l)*s, b]] }
                             else { [[l, t+(b-t)*s], [r, t+(b-t)*s]] };
                for p in points {
                    for uv in self.source_preimages(p[0] as f32, p[1] as f32)? {
                        if !self.geometry_is_identity() && !Self::output_contains(uv) { continue; }
                        bounds[0] = bounds[0].min(uv[0]); bounds[1] = bounds[1].min(uv[1]);
                        bounds[2] = bounds[2].max(uv[0]); bounds[3] = bounds[3].max(uv[1]);
                    }
                }
            }
        }
        if !self.geometry_is_identity() {
            // A source ROI can cross/enclose the visible image without any visible source corner.
            for side in 0..4 {
                for i in 0..=48 {
                    let s = i as f64 / 48.0;
                    let uv = match side { 0 => [s, 0.0], 1 => [1.0, s], 2 => [1.0-s, 1.0], _ => [0.0, 1.0-s] };
                    let p = self.output_to_source_boundary(uv);
                    if p[0] >= l && p[0] <= r && p[1] >= t && p[1] <= b {
                        bounds[0] = bounds[0].min(uv[0]); bounds[1] = bounds[1].min(uv[1]);
                        bounds[2] = bounds[2].max(uv[0]); bounds[3] = bounds[3].max(uv[1]);
                    }
                }
            }
        }
        Ok(bounds.iter().all(|v| v.is_finite()).then_some(bounds))
    }

    #[inline]
    pub(crate) fn map_output_norm(&self, u_out: f32, v_out: f32) -> (f32, f32) {
        if self.identity { return (u_out, v_out); }
        let p = self.output_to_source_boundary([u_out as f64, v_out as f64]);
        (p[0] as f32 / self.sw, p[1] as f32 / self.sh)
    }
}

/// Build visual ruby overlay RGBA projected into the current crop + warp output domain so
/// settled mask inspection aligns pixel-for-pixel with cropped/warped preview frames.
pub fn build_local_overlay_rgba_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    mask: u8,
    semantic: u8,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    let Some(bank) = analysis.local_tone_bank.as_deref() else { return Ok(None); };
    if mask >= 6 || semantic as usize >= SEMANTICS_PER_SLOT || bank.len() % BANK_STRIDE != 0 {
        return Ok(None);
    }
    let mapper = OutputToSourceMapper::new(analysis, params)?;
    if mapper.is_identity() {
        return Ok(build_local_overlay_rgba(analysis, mask, semantic));
    }
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
        return Ok(None);
    }
    let max_edge = analysis.proxy_width.max(analysis.proxy_height).max(1);
    let (out_w, out_h) = mapper.output_fit(max_edge, max_edge);
    let ow = out_w as usize;
    let oh = out_h as usize;
    let mut rgba = vec![0u8; ow * oh * 4];
    let read_cov = |x: usize, y: usize| -> f32 {
        let base = (y * pw + x) * BANK_STRIDE;
        let cov = match mask {
            0 => (0..PERSON_SLOTS)
                .map(|slot| bank[base + slot * SEMANTICS_PER_SLOT + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => bank[base + semantic::BACKGROUND],
            _ => bank[base + (mask as usize - 2) * SEMANTICS_PER_SLOT + semantic as usize],
        };
        cov as f32
    };
    {
        use rayon::prelude::*;
        rgba.par_chunks_exact_mut(ow * 4).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / oh as f32;
            for x in 0..ow {
                let u = (x as f32 + 0.5) / ow as f32;
                let (su, sv) = mapper.map_output_norm(u, v);
                let idx = x * 4;
                if su < 0.0 || su > 1.0 || sv < 0.0 || sv > 1.0 {
                    row[idx..idx + 4].copy_from_slice(&[255, 64, 96, 0]);
                    continue;
                }
                let fx = (su * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
                let fy = (sv * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
                let x0 = fx.floor() as usize;
                let y0 = fy.floor() as usize;
                let x1 = (x0 + 1).min(pw - 1);
                let y1 = (y0 + 1).min(ph - 1);
                let tx = fx - x0 as f32;
                let ty = fy - y0 as f32;
                let top = read_cov(x0, y0) * (1.0 - tx) + read_cov(x1, y0) * tx;
                let bot = read_cov(x0, y1) * (1.0 - tx) + read_cov(x1, y1) * tx;
                let cov = top * (1.0 - ty) + bot * ty;
                let alpha = ((cov * 140.0) / 255.0).round().clamp(0.0, 255.0) as u8;
                row[idx..idx + 4].copy_from_slice(&[255, 64, 96, alpha]);
            }
        });
    }
    Ok(Some((out_w, out_h, rgba)))
}

/// Build single-channel `0..255` alpha mask covering all detected faces (skin + facial features)
/// for one-click AI Face Freeze inside manual Liquify.
pub fn build_face_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    if let Some(bank) = analysis.local_tone_bank.as_deref() {
        if bank.len() == w * h * BANK_STRIDE {
            let mut mask = vec![0u8; w * h];
            for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
                let mut v = 0u8;
                for slot in 0..PERSON_SLOTS {
                    let base = slot * SEMANTICS_PER_SLOT;
                    for sem in semantic::FACE_FREEZE {
                        v = v.max(pixel[base + sem]);
                    }
                }
                mask[i] = v;
            }
            if mask.iter().any(|&v| v > 8) {
                return Some((analysis.proxy_width, analysis.proxy_height, mask));
            }
        }
    }
    if let Some(rgba) = analysis.face_mask_rgba.as_deref() {
        if rgba.len() == w * h * 4 {
            let mask: Vec<u8> = rgba
                .chunks_exact(4)
                .map(|p| p[0].max(p[1]))
                .collect();
            if mask.iter().any(|&v| v > 8) {
                return Some((analysis.proxy_width, analysis.proxy_height, mask));
            }
        }
    }
    None
}

/// Build single-channel `0..255` alpha mask covering the background channel in `local_tone_bank`
/// for one-click AI Background Freeze inside manual Liquify.
pub fn build_background_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mask: Vec<u8> = bank
        .chunks_exact(BANK_STRIDE)
        .map(|p| p[semantic::BACKGROUND])
        .collect();
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

/// Build single-channel `0..255` alpha mask covering facial organs (brows, eyes, lips, teeth)
/// so users can freely sculpt cheeks/jawline without accidentally warping eyes or mouth.
pub fn build_organs_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            let base = slot * SEMANTICS_PER_SLOT;
            for sem in semantic::FACE_PROTECTION {
                v = v.max(pixel[base + sem]);
            }
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

/// Build single-channel `0..255` alpha mask covering the whole person silhouette (`WholePerson`).
pub fn build_person_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            v = v.max(pixel[slot * SEMANTICS_PER_SLOT]);
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

pub fn liquify_params_from_adjust(params: &AdjustParams) -> LiquifyParams {
    LiquifyParams {
        face_slim: params.face_slim,
        face_slim_left: params.face_slim_left,
        face_slim_right: params.face_slim_right,
        face_fluency: params.face_fluency,
        face_small: params.face_small,
        v_face: params.v_face,
        chin_len: params.chin_len,
        chin_sharp: params.chin_sharp,
        eye_size: params.eye_size,
        eye_dist: params.eye_dist,
        nose_size: params.nose_size,
        mouth_size: params.mouth_size,
        mouth_width: params.mouth_width,
        body_slim: params.body_slim,
        quangu: params.quangu,
        hegu: params.hegu,
        face_width: params.face_width,
        temple: params.temple,
        dianxiaba: params.dianxiaba,
        shouxiaba: params.shouxiaba,
        sym_liquify: params.sym_liquify,
        eye_width: params.eye_width,
        eye_height: params.eye_height,
        eye_tilt: params.eye_tilt,
        eye_corner_in: params.eye_corner_in,
        eye_corner_out: params.eye_corner_out,
        eye_lid_down: params.eye_lid_down,
        nose_len: params.nose_len,
        nose_tip: params.nose_tip,
        nose_wing: params.nose_wing,
        nose_bridge: params.nose_bridge,
        nose_root: params.nose_root,
        mouth_pos: params.mouth_pos,
        upper_lip: params.upper_lip,
        lower_lip: params.lower_lip,
        smile: params.smile,
        brow_height: params.brow_height,
        brow_thick: params.brow_thick,
        brow_len: params.brow_len,
        brow_tilt: params.brow_tilt,
        brow_tail: params.brow_tail,
        hairline: params.hairline,
        hair_crown: params.hair_crown,
        hair_volume: params.hair_volume,
        hair_volume_left: params.hair_volume_left,
        hair_volume_right: params.hair_volume_right,
        body_slim_inc: params.body_slim_inc,
        body_height: params.body_height,
        long_legs: params.long_legs,
        little_head: params.little_head,
        neck_len: params.neck_len,
        slim_neck: params.slim_neck,
        swan_neck: params.swan_neck,
        right_shoulder: params.right_shoulder,
        slim_arm: params.slim_arm,
        slim_waist: params.slim_waist,
        hips: params.hips,
        thigh: params.thigh,
        calf: params.calf,
        pregnant_protect: params.pregnant_protect,
        // Keep submental double-chin removal (`retouch_sxb` / `retouch_sxb_cd`) strictly
        // in the AI retouch model (`sxb.onnx`) instead of pushing the chin geometry upward.
        double_chin: 0.0,
        v_face_left: params.v_face_left,
        v_face_right: params.v_face_right,
        temple_left: params.temple_left,
        temple_right: params.temple_right,
        face_width_left: params.face_width_left,
        face_width_right: params.face_width_right,
        quangu_left: params.quangu_left,
        quangu_right: params.quangu_right,
        hegu_left: params.hegu_left,
        hegu_right: params.hegu_right,
        chin_sharp_left: params.chin_sharp_left,
        chin_sharp_right: params.chin_sharp_right,
        short_face: params.short_face,
        chin_tuck: params.chin_tuck,
        philtrum: params.philtrum,
        mid_face: params.mid_face,
        lower_face: params.lower_face,
        forehead_width: params.forehead_width,
        forehead_height: params.forehead_height,
        pupil_size: params.pupil_size,
        eye_pos: params.eye_pos,
        nose_shift: params.nose_shift,
        mouth_shift: params.mouth_shift,
        mouth_m: params.mouth_m,
        mouth_tilt: params.mouth_tilt,
        brow_dist: params.brow_dist,
        brow_shape: params.brow_shape,
        body_fluency: params.body_fluency,
        chest_enlarge: params.chest_enlarge,
        chest_lift: params.chest_lift,
        shoulder_width: params.shoulder_width,
        waist_len: params.waist_len,
        upper_body_len: params.upper_body_len,
        long_legs_thigh: params.long_legs_thigh,
        long_legs_calf: params.long_legs_calf,
        eye_size_left: params.eye_size_left,
        eye_size_right: params.eye_size_right,
        pupil_size_left: params.pupil_size_left,
        pupil_size_right: params.pupil_size_right,
        eye_height_left: params.eye_height_left,
        eye_height_right: params.eye_height_right,
        eye_width_left: params.eye_width_left,
        eye_width_right: params.eye_width_right,
        eye_pos_left: params.eye_pos_left,
        eye_pos_right: params.eye_pos_right,
        eye_corner_in_left: params.eye_corner_in_left,
        eye_corner_in_right: params.eye_corner_in_right,
        eye_corner_out_left: params.eye_corner_out_left,
        eye_corner_out_right: params.eye_corner_out_right,
        eye_lid_down_left: params.eye_lid_down_left,
        eye_lid_down_right: params.eye_lid_down_right,
        eye_tilt_left: params.eye_tilt_left,
        eye_tilt_right: params.eye_tilt_right,
        brow_thick_left: params.brow_thick_left,
        brow_thick_right: params.brow_thick_right,
        brow_tilt_left: params.brow_tilt_left,
        brow_tilt_right: params.brow_tilt_right,
        brow_height_left: params.brow_height_left,
        brow_height_right: params.brow_height_right,
        brow_shape_left: params.brow_shape_left,
        brow_shape_right: params.brow_shape_right,
        brow_len_left: params.brow_len_left,
        brow_len_right: params.brow_len_right,
        brow_tail_left: params.brow_tail_left,
        brow_tail_right: params.brow_tail_right,
        gum_reduce: params.gum_reduce,
        gum_reduce_left: params.gum_reduce_left,
        gum_reduce_right: params.gum_reduce_right,
        eye_sym: params.eye_sym,
        eye_sym_hori: params.eye_sym_hori,
        eye_sym_size: params.eye_sym_size,
        eye_sym_ref: params.eye_sym_ref,
        face3d_pitch: params.face3d_pitch,
        face3d_yaw: params.face3d_yaw,
        face3d_roll: params.face3d_roll,
        smile_3d: params.smile_3d,
    }
}

#[allow(dead_code)]
pub fn build_geometry_tables_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Vec<[[f32; 4]; 64]> {
    let liquify = liquify_params_from_adjust(params);
    if !liquify.any_active() {
        return Vec::new();
    }
    let active_face = if params.active_face >= 0.0 {
        Some(params.active_face as usize)
    } else {
        None
    };
    let face_count = active_face
        .map_or(analysis.context.faces.len(), |idx| {
            (idx + 1).min(analysis.context.faces.len())
        })
        .min(8);
    let mut faces: Vec<[[f32; 4]; 64]> = Vec::with_capacity(face_count.min(8));
    for (idx, face) in analysis.context.faces.iter().take(face_count).enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        for table in pm_ai::warp::build_geometry_tables(
            face,
            &liquify,
            analysis.source_width,
            analysis.source_height,
        ) {
            if faces.len() >= 8 {
                break;
            }
            faces.push(table);
        }
    }
    if faces
        .iter()
        .all(|face| face.iter().all(|anchor| anchor == &[0.0; 4]))
    {
        return Vec::new();
    }
    faces
}

#[derive(Clone, PartialEq, Eq)]
struct WarpFieldCacheKey {
    analysis_key: String,
    source_w: u32,
    source_h: u32,
    max_edge: u32,
    active_face: Option<usize>,
    sig_bits: Vec<u32>,
}

#[cfg(test)]
thread_local! {
    static DENSE_WARP_BUILD_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn build_dense_warp_cached(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    max_edge: u32,
) -> Result<std::sync::Arc<pm_ai::warp::DenseWarpBuild>> {
    use std::sync::{Arc, Mutex, OnceLock};
    let liquify = liquify_params_from_adjust(params);
    let active_face = if params.active_face >= 0.0 {
        Some(params.active_face as usize)
    } else {
        None
    };
    let sig_bits: Vec<u32> = liquify.as_sig_vec().into_iter().map(f32::to_bits).collect();
    let key = WarpFieldCacheKey {
        analysis_key: crate::snapshot::analysis_payload_key(analysis),
        source_w: analysis.source_width,
        source_h: analysis.source_height,
        max_edge,
        active_face,
        sig_bits,
    };
    static CACHE: OnceLock<Mutex<Vec<(WarpFieldCacheKey, Arc<pm_ai::warp::DenseWarpBuild>)>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(6)));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let item = guard.remove(pos);
            let out = item.1.clone();
            guard.push(item);
            return Ok(out);
        }
    }
    #[cfg(test)]
    DENSE_WARP_BUILD_COUNT.with(|count| count.set(count.get() + 1));
    let built = Arc::new(pm_ai::warp::build_dense_warp_with_report(
        analysis,
        &liquify,
        active_face,
        max_edge,
    )?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 6 {
            guard.remove(0);
        }
        guard.push((key, built.clone()));
    }
    Ok(built)
}

pub fn body_support_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::BodySupportReport> {
    Ok(build_dense_warp_cached(analysis, params, 768)?.body_support.clone())
}

pub fn build_dense_warp_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::DenseWarpField> {
    Ok(build_dense_warp_cached(analysis, params, 768)?.field.clone())
}

pub fn upload_geometry_anchors(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::BodySupportReport> {
    let built = pm_render_contract::span_timing::measure(
        "prepare.denseWarpBuild",
        "prepare.geometry",
        || build_dense_warp_cached(analysis, params, 768),
    )?;
    let field = &built.field;
    pm_render_contract::span_timing::measure("prepare.warpUpload", "prepare.geometry", || {
        if field.is_identity() {
            engine.set_warp_field(1, 1, &[0.0, 0.0])
        } else {
            engine.set_warp_field(field.width, field.height, &field.xy)
        }
    })?;
    Ok(built.body_support.clone())
}

/// Exact CPU mirror of Halide `warp_cache.cpp` Mode B (Native `OP_SCALE` + `OP_PUSH` with
/// two-sided organ protection) for generating real-time WebGL2 preview displacement grids.
#[allow(dead_code)]
fn eval_mode_b_inverse_warp(
    tables: &[[[f32; 4]; 64]],
    gx: f32,
    gy: f32,
    sw: f32,
    sh: f32,
) -> (f32, f32) {
    if tables.is_empty() {
        return (0.0, 0.0);
    }
    let min_ext = sw.min(sh).max(1.0);
    let mut px = gx;
    let mut py = gy;
    for table in tables {
        let hdr = table[0];
        if hdr[0] >= -5.0 {
            continue;
        }
        let n_ops = (hdr[1].round() as i32).clamp(0, 30) as usize;
        if n_ops == 0 {
            continue;
        }
        let rlen = hdr[2].hypot(hdr[3]);
        let (cos_t, sin_t) = if rlen > 1e-4 {
            (hdr[2] / rlen, hdr[3] / rlen)
        } else {
            (1.0, 0.0)
        };
        for op_idx in 0..n_ops {
            let row_a = table[4 + 2 * op_idx];
            let row_b = table[5 + 2 * op_idx];
            let op_type = row_a[0];
            let op_is_scale = (op_type - 1.0).abs() < 0.25;
            let op_is_push = (op_type - 2.0).abs() < 0.25;
            if !op_is_scale && !op_is_push {
                continue;
            }
            let cx = row_a[1] * sw;
            let cy = row_a[2] * sh;
            let pmask = (row_a[3].round() as i32).clamp(0, 15);
            let rx = (row_b[0].abs() * min_ext).max(1e-3);
            let ry = (row_b[1].abs() * min_ext).max(1e-3);
            let dxp = px - cx;
            let dyp = py - cy;
            let lx = dxp * cos_t + dyp * sin_t;
            let ly = -dxp * sin_t + dyp * cos_t;
            let inv_rx = 1.0 / rx;
            let inv_ry = 1.0 / ry;
            let u = lx * inv_rx;
            let v = ly * inv_ry;
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let (rdx, rdy) = if op_is_scale {
                let strength = row_b[2].clamp(-0.25, 0.25);
                let edge_s = (1.0 - r2).max(0.0);
                let scale_delta = -strength * edge_s * edge_s;
                (dxp * scale_delta, dyp * scale_delta)
            } else {
                let push_dx = row_b[2] * min_ext;
                let push_dy = row_b[3] * min_ext;
                let plx = push_dx * cos_t + push_dy * sin_t;
                let ply = -push_dx * sin_t + push_dy * cos_t;
                let du = (plx * inv_rx).clamp(-0.40, 0.40);
                let dv = (ply * inv_ry).clamp(-0.40, 0.40);
                let edge_p = (1.0 - r2).max(0.0);
                let msq = (u - du) * (u - du) + (v - dv) * (v - dv);
                let factor = edge_p / (msq + edge_p + 1e-6);
                let w_push = factor * factor;
                (-w_push * push_dx, -w_push * push_dy)
            };
            let w_eff = if pmask % 8 != 0 {
                let eval_keep = |sx: f32, sy: f32| -> f32 {
                    let mut prod = 1.0f32;
                    for z in 0..3 {
                        if ((pmask >> z) & 1) == 0 {
                            continue;
                        }
                        let zrow = table[1 + z];
                        let zrx = zrow[2] * min_ext;
                        let zry = zrow[3] * min_ext;
                        if zrx <= 1e-4 || zry <= 1e-4 {
                            continue;
                        }
                        let zcx = zrow[0] * sw;
                        let zcy = zrow[1] * sh;
                        let zlx = (sx - zcx) * cos_t + (sy - zcy) * sin_t;
                        let zly = -(sx - zcx) * sin_t + (sy - zcy) * cos_t;
                        let zd2 = (zlx / zrx).powi(2) + (zly / zry).powi(2);
                        let zt = ((zd2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
                        prod *= zt * zt * (3.0 - 2.0 * zt);
                    }
                    let prot_strength = if pmask >= 8 { 0.65 } else { 1.0 };
                    1.0 - prot_strength * (1.0 - prod)
                };
                let w_dst = eval_keep(px, py);
                let w_src = eval_keep(px + rdx * w_dst, py + rdy * w_dst);
                w_dst * w_src
            } else {
                1.0
            };
            let ddx = rdx * w_eff;
            let ddy = rdy * w_eff;
            if ddx.is_finite() && ddy.is_finite() {
                px += ddx;
                py += ddy;
            }
        }
    }
    let edge_pad = 16.0f32.min(min_ext * 0.015).max(1.0);
    let border_dist = gx.min(sw - 1.0 - gx).min(gy.min(sh - 1.0 - gy));
    let border_t = (border_dist / edge_pad).clamp(0.0, 1.0);
    let border_smooth = border_t * border_t * (3.0 - 2.0 * border_t);
    let raw_dx = (px - gx) * border_smooth;
    let raw_dy = (py - gy) * border_smooth;
    let mag = raw_dx.hypot(raw_dy);
    let max_move = (min_ext * 0.12).max(2.0);
    let scale = if mag > max_move { max_move / mag } else { 1.0 };
    (raw_dx * scale, raw_dy * scale)
}

// All SDK consumers use BodyProgram; unavailable geometry remains unavailable.
pub(crate) fn eval_leg_stretch_y(sy: f32, _sh: f32, _leg_k: f32) -> f32 { sy }

/// Backend uniforms must never reapply a fixed-band body fallback, even without analysis.
#[inline]
pub(crate) fn strip_halide_vertical_stretch_if_pose(
    _analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
) -> AdjustParams {
    let mut out = *params;
    out.long_legs = 0.0;
    out.body_height = 0.0;
    out
}

#[inline]
pub(crate) fn effective_leg_k_for_analysis(
    _analysis: &PhotoAnalysis,
    _params: &AdjustParams,
) -> f32 { 0.0 }

#[inline]
fn eval_dense_inverse_warp(
    field: &pm_ai::warp::DenseWarpField,
    leg_k: f32,
    sx: f32,
    sy: f32,
    sh: f32,
) -> (f32, f32) {
    let sy_s = eval_leg_stretch_y(sy, sh, leg_k);
    if field.width <= 1 && field.height <= 1 {
        return (sx, sy_s);
    }
    // Crop/lens coordinates are pixel boundaries; dense fields use pixel-center indices.
    let (dx, dy) = field.sample_at_source(sx - 0.5, sy_s - 0.5);
    (sx + dx, sy_s + dy)
}

/// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` pairs)
/// that warps an already-rendered `base_params` preview texture directly into `live_params`
/// in WebGL2 at 120 FPS without re-running ONNX or transferring full RGBA frames.
pub fn compute_relative_warp_grid(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    Ok(compute_relative_warp_grid_with_support(
        analysis, base_params, live_params, grid_w, grid_h,
    )?.0)
}

/// Return support from the same checked, drag-resolution live build as the grid.
pub fn compute_relative_warp_grid_with_support(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(Vec<f32>, pm_ai::warp::BodySupportReport)> {
    use rayon::prelude::*;
    let gw = grid_w.clamp(16, 256) as usize;
    let gh = grid_h.clamp(16, 256) as usize;
    // Interactive WebGL2 drag grid only needs 256px resolution (~9x faster than 768px) and
    // caches `base_field` so repeated slider drag ticks skip rebuilding base completely!
    let drag_edge = (gw.max(gh) as u32).clamp(192, 256);
    let base = OutputToSourceMapper::with_max_edge(analysis, base_params, drag_edge)?;
    let live = OutputToSourceMapper::with_max_edge(analysis, live_params, drag_edge)?;
    let mut out = vec![0.0f32; gw * gh * 2];
    if (base.is_identity() && live.is_identity())
        || (base.crop.affine == live.crop.affine && base.lens == live.lens
            && base.field.field.width == live.field.field.width
            && base.field.field.height == live.field.field.height
            && base.field.field.xy == live.field.field.xy)
    {
        return Ok((out, live.field.body_support.clone()));
    }
    out.par_chunks_exact_mut(gw * 2)
        .enumerate()
        .try_for_each(|(gy_i, row)| -> Result<()> {
            let v = (gy_i as f64 + 0.5) / gh as f64;
            for gx_i in 0..gw {
                let u = (gx_i as f64 + 0.5) / gw as f64;
                let source = live.output_to_source_boundary([u, v]);
                anyhow::ensure!(base.source_is_visible(source.map(|v| v as f32)),
                    "relative preview requires source pixels outside the base geometry; exact render required");
                let (bu, bv) = base.source_to_output_norm(source[0] as f32, source[1] as f32)
                    .map_err(|error| anyhow::anyhow!("relative preview cannot select a unique base pixel; exact render required: {error}"))?;
                row[gx_i * 2] = bu - u as f32;
                row[gx_i * 2 + 1] = bv - v as f32;
            }
            Ok(())
        })?;
    Ok((out, live.field.body_support.clone()))
}

pub fn histogram_rgba_bins(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut r = vec![0u32; 256];
    let mut g = vec![0u32; 256];
    let mut b = vec![0u32; 256];
    let mut luma = vec![0u32; 256];
    let step = if width.max(height) > 1024 { 4 } else { 2 };
    let w = width as usize;
    let h = height as usize;
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let offset = (y * w + x) * 4;
            if let Some(px) = rgba.get(offset..offset + 3) {
                r[px[0] as usize] += 1;
                g[px[1] as usize] += 1;
                b[px[2] as usize] += 1;
                let lum = ((px[0] as u32 * 54 + px[1] as u32 * 183 + px[2] as u32 * 19) >> 8)
                    .min(255) as usize;
                luma[lum] += 1;
            }
        }
    }
    (r, g, b, luma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pm_ai::{analyzer::PhotoAnalysis, AIContext};

    fn dummy_analysis_with_face() -> PhotoAnalysis {
        let mut landmarks = vec![[500.0f32, 560.0]; 106];
        for pt in &mut landmarks[33..=42] { *pt = [435.0, 470.0]; }
        for pt in &mut landmarks[43..=51] { *pt = [435.0, 428.0]; }
        for pt in &mut landmarks[52..=71] { *pt = [500.0, 645.0]; }
        for pt in &mut landmarks[72..=86] { *pt = [500.0, 565.0]; }
        for pt in &mut landmarks[87..=96] { *pt = [565.0, 470.0]; }
        for pt in &mut landmarks[97..=105] { *pt = [565.0, 428.0]; }
        landmarks[1] = [360.0, 460.0];
        landmarks[15] = [382.0, 610.0];
        landmarks[16] = [392.0, 635.0];
        landmarks[0] = [500.0, 752.0];
        landmarks[31] = [618.0, 610.0];
        landmarks[32] = [608.0, 635.0];
        landmarks[17] = [640.0, 460.0];
        landmarks[35] = [405.0, 470.0];
        landmarks[39] = [465.0, 470.0];
        landmarks[38] = [435.0, 470.0];
        landmarks[89] = [535.0, 470.0];
        landmarks[93] = [595.0, 470.0];
        landmarks[88] = [565.0, 470.0];
        landmarks[72] = [500.0, 465.0];
        landmarks[77] = [465.0, 580.0];
        landmarks[83] = [535.0, 580.0];
        landmarks[52] = [455.0, 645.0];
        landmarks[61] = [545.0, 645.0];
        let face = pm_ai::Face {
            bbox: [360.0, 380.0, 640.0, 760.0],
            score: 0.99,
            kps: [[435.0, 470.0], [565.0, 470.0], [500.0, 565.0], [455.0, 645.0], [545.0, 645.0]],
            landmarks,
            landmarks_194: None,
            pose_euler: None,
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        };
        PhotoAnalysis {
            source_width: 1000,
            source_height: 1500,
            proxy_width: 0,
            proxy_height: 0,
            context: AIContext {
                faces: vec![face],
                poses: Vec::new(),
                ..AIContext::default()
            },
            local_tone_bank: None,
            face_mask_rgba: None,
            slot_faces: [-1; 4],
            person_count: 1,
            person_previews: [None, None, None, None],
            retouch_patches: Vec::new(),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }
    }

    #[test]
    fn large_zero_dense_grid_reuses_identity_without_rescanning_for_each_mask_sample() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let params = AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..Default::default() };
        let mut mapper = OutputToSourceMapper::new(&analysis, &params)?;
        assert!(mapper.dense_identity);
        assert!(mapper.field.field.xy.iter().all(|v| *v == 0.0));
        assert!(!mapper.geometry_identity);
        let expected: Vec<_> = (0..128 * 128).map(|i| mapper.output_to_source_boundary([
            ((i % 128) as f64 + 0.5) / 128.0, ((i / 128) as f64 + 0.5) / 128.0,
        ])).collect();
        // Replacing an identity build with an equivalent large identity preserves the cached predicate.
        let mut build = (*mapper.field).clone();
        build.field = pm_ai::warp::DenseWarpField { width: 768, height: 768,
            source_width: analysis.source_width, source_height: analysis.source_height, xy: vec![0.0; 768 * 768 * 2] };
        mapper.field = std::sync::Arc::new(build);
        let started = std::time::Instant::now();
        for (i, expected) in expected.into_iter().enumerate() {
            assert_eq!(mapper.output_to_source_boundary([
                ((i % 128) as f64 + 0.5) / 128.0, ((i / 128) as f64 + 0.5) / 128.0,
            ]), expected);
        }
        assert!(started.elapsed().as_secs() < 5, "mask sampling must not rescan 1.1M dense values for every pixel");
        Ok(())
    }

    #[test]
    fn mixed_lens_backmap_remains_available_for_output_sampling() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let params = AdjustParams {
            distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
            ..Default::default()
        };
        let mapper = OutputToSourceMapper::new(&analysis, &params)?;
        for y in 0..=32 {
            for x in 0..=32 {
                let source = mapper.output_to_source_boundary([x as f64 / 32.0, y as f64 / 32.0]);
                assert!(source.iter().all(|v| v.is_finite()));
            }
        }
        assert_eq!((params.distortion, params.keystone_v, params.keystone_h), (50.0, 50.0, 50.0));
        Ok(())
    }

    #[test]
    fn lens_signs_combinations_and_reset_preserve_sampling_and_unique_points() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let neutral = AdjustParams::default();
        let initial = OutputToSourceMapper::new(&analysis, &neutral)?;
        for (kd, kv, kh) in [(-50.0,0.0,0.0), (50.0,0.0,0.0), (0.0,-50.0,0.0),
            (0.0,50.0,0.0), (0.0,0.0,-50.0), (0.0,0.0,50.0), (50.0,50.0,50.0)] {
            let params = AdjustParams { distortion: kd, keystone_v: kv, keystone_h: kh, ..neutral };
            let mapper = OutputToSourceMapper::new(&analysis, &params)?;
            for uv in [[0.25,0.25], [0.5,0.5], [0.7,0.7]] {
                let source = mapper.output_to_source_boundary(uv);
                let point = mapper.source_to_output_norm(source[0] as f32, source[1] as f32)?;
                assert!((point.0 as f64-uv[0]).abs()*1000.0 < 0.02, "{kd},{kv},{kh}: {point:?}");
                assert!((point.1 as f64-uv[1]).abs()*1500.0 < 0.02, "{kd},{kv},{kh}: {point:?}");
            }
            assert!(compute_relative_warp_grid(&analysis, &params, &params, 32, 32)?.iter().all(|v| *v == 0.0));
            // Settled reset samples the original source, including pixels absent from the old texture.
            let reset = OutputToSourceMapper::new(&analysis, &neutral)?;
            for uv in [[0.0,0.0], [0.5,0.5], [1.0,1.0]] {
                assert_eq!(reset.output_to_source_boundary(uv), initial.output_to_source_boundary(uv));
            }
        }
        Ok(())
    }

    #[test]
    fn lens_full_signed_domain_has_unique_roundtrips_and_visible_rois() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let params = AdjustParams { distortion: 50.0, ..Default::default() };
        let mut mapper = OutputToSourceMapper::new(&analysis, &params)?;
        for signed in -100..=100 {
            for kv in [-100.0,0.0,100.0] {
                for kh in [-100.0,0.0,100.0] {
                    mapper.lens = [signed as f32,kv,kh];
                    for y in 0..=8 {
                        for x in 0..=8 {
                            let uv = [x as f64/8.0,y as f64/8.0];
                            let source = mapper.output_to_source_boundary(uv);
                            let preimages = mapper.source_preimages(source[0] as f32,source[1] as f32)?;
                            assert_eq!(preimages.len(),1,"{signed},{kv},{kh}: {uv:?}");
                            let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
                            assert!((u as f64-uv[0]).abs()*1000.0 < 0.02,"{signed},{kv},{kh}: {uv:?}");
                            assert!((v as f64-uv[1]).abs()*1500.0 < 0.02,"{signed},{kv},{kh}: {uv:?}");
                            let p = mapper.crop.output_to_source(uv).map(|v| v as f32);
                            let rx = mapper.map_boundary([p[0]+0.25,p[1]]);
                            let lx = mapper.map_boundary([p[0]-0.25,p[1]]);
                            let ry = mapper.map_boundary([p[0],p[1]+0.25]);
                            let ly = mapper.map_boundary([p[0],p[1]-0.25]);
                            let det = (rx[0]-lx[0])*(ry[1]-ly[1])-(ry[0]-ly[0])*(rx[1]-lx[1]);
                            assert!(det > 0.0,"lens fold at {signed},{kv},{kh}: {uv:?}");
                        }
                    }
                    if signed % 50 == 0 {
                        let uv = [0.89,0.89];
                        let source = mapper.output_to_source_boundary(uv);
                        assert!(mapper.source_is_visible(source.map(|v| v as f32)));
                        let rect = [source[0]-0.5,source[1]-0.5,source[0]+0.5,source[1]+0.5];
                        let [l,t,r,b] = mapper.project_source_rect(rect)?.expect("source ROI is visible");
                        assert!(uv[0] >= l && uv[0] <= r && uv[1] >= t && uv[1] <= b,"{signed},{kv},{kh}: {uv:?} outside {:?}",[l,t,r,b]);
                    }
                }
            }
        }
        mapper.lens = [50.0;3];
        assert!(mapper.project_source_rect([2000.0,3000.0,2100.0,3100.0])?.is_none());
        Ok(())
    }

    #[test]
    fn lens_semantic_overlays_and_feature_centers_remain_aligned() -> Result<()> {
        let mut analysis = dummy_analysis_with_face();
        analysis.proxy_width = 64;
        analysis.proxy_height = 96;
        let mut bank = vec![0u8;64*96*BANK_STRIDE];
        for pixel in bank.chunks_exact_mut(BANK_STRIDE) {
            for semantic in [3,4,5,8,16] { pixel[semantic] = 255; }
        }
        analysis.local_tone_bank = Some(bank);
        analysis.slot_faces = [0,-1,-1,-1];
        let lens = AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..Default::default() };
        let mapper = OutputToSourceMapper::new(&analysis,&lens)?;
        let p = mapper.output_to_source_boundary([0.89,0.89]);
        let (u,v) = mapper.source_to_output_norm(p[0] as f32,p[1] as f32)?;
        assert!((u as f64-0.89).abs()*1000.0 < 0.02);
        assert!((v as f64-0.89).abs()*1500.0 < 0.02);
        analysis.context.faces[0].regions = Some(pm_ai::FaceRegions {
            eye_l: [p[0] as f32-0.5,p[1] as f32-0.5,80.0],
            eye_r: [p[0] as f32-80.5,p[1] as f32-0.5,80.0],
            mouth: [p[0] as f32-0.5,p[1] as f32-0.5,60.0,30.0],
        });
        let overlay = build_local_overlay_rgba_for_params(&analysis,&lens,0,3)?.unwrap();
        assert!(overlay.2.chunks_exact(4).any(|p| p[3] > 0));
        for params in [
            AdjustParams { hair_color_preset: 3.0, hair_color_amount: 50.0, ..lens },
            AdjustParams { eyelight_preset: 1.0, eyelight_amount: 50.0, eyelight_left: 100.0, eyelight_right: 100.0, ..lens },
            AdjustParams { makeup_lip_color: 1.0, makeup_lip_amount: 50.0, ..lens },
            AdjustParams { makeup_blush_color: 1.0, makeup_blush_amount: 50.0, ..lens },
            AdjustParams { makeup_contact_preset: 1.0, makeup_contact_amount: 50.0, ..lens },
        ] {
            let original: Vec<_> = (0..64*96).flat_map(|_| [90u8,100,110,255]).collect();
            let mut rgba = original.clone();
            crate::overlays::apply_frame_overlays(&mut rgba,64,96,0,0,64,96,64,96,Some(&analysis),&params)?;
            assert_ne!(rgba,original,"active semantic overlay must actually change pixels");
            assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
        }
        Ok(())
    }

    #[test]
    fn s1_lens_numeric_roundtrip_and_relative_reset() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let neutral = AdjustParams::default();
        let lens = AdjustParams { distortion: 50.0, ..neutral };
        let mapper = OutputToSourceMapper::new(&analysis, &lens)?;
        let source = mapper.output_to_source_boundary([0.25, 0.75]);
        // At this point normalized r²=0.5, so +50 has radius 1/(1+0.175*0.5).
        assert!((source[0] - 270.1149425287356).abs() < 0.001, "{source:?}");
        assert!((source[1] - 1094.8275862068965).abs() < 0.001, "{source:?}");
        for params in [lens, AdjustParams { distortion: 25.0, keystone_v: -31.0, keystone_h: 23.0, ..neutral }] {
            let mapper = OutputToSourceMapper::new(&analysis, &params)?;
            for uv in [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]] {
                let p = mapper.output_to_source_boundary(uv);
                let (u, v) = mapper.source_to_output_norm(p[0] as f32, p[1] as f32)?;
                assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
                assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
            }
        }
        let forward = compute_relative_warp_grid(&analysis, &neutral, &lens, 32, 32)?;
        assert!(forward.iter().any(|v| v.abs() > 0.005));
        // Removing distortion reveals border pixels absent from the old rendered texture.
        // Reprojection must request an exact render, never clamp/repeat its stale border.
        let reset = compute_relative_warp_grid(&analysis, &lens, &neutral, 32, 32).unwrap_err();
        assert!(reset.to_string().contains("exact render required"));
        let identity = compute_relative_warp_grid(&analysis, &neutral, &neutral, 32, 32)?;
        assert!(identity.iter().all(|v| *v == 0.0));
        Ok(())
    }

    #[test]
    fn mixed_lens_shape_and_crop_share_one_pixel_center_chain() -> Result<()> {
        let analysis = dummy_analysis_with_face();
        let shaped = AdjustParams {
            distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
            face_slim: 50.0, face_small: 50.0, face_width: 50.0, v_face: 50.0,
            eye_size: 50.0, eye_dist: 50.0, nose_size: 50.0, mouth_size: 50.0,
            chin_len: 50.0, chin_sharp: 50.0, quangu: 50.0, hegu: 50.0,
            ..Default::default()
        };
        for turn in [0,1] {
            let mut params = shaped;
            params.crop.quarter_turns = turn;
            params.crop.flip_h = turn == 1;
            params.crop.straighten = if turn == 1 { 7.0 } else { 0.0 };
            if turn == 1 {
                params.crop.rect = pm_engine::crop::CropRect { x: 0.1, y: 0.1, width: 0.8, height: 0.8 };
            }
            let mapper = OutputToSourceMapper::new(&analysis,&params)?;
            let lens = OutputToSourceMapper::new(&analysis,&AdjustParams {
                crop: params.crop, distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
                ..Default::default()
            })?;
            assert!(!mapper.field.field.is_identity());
            for uv in [[0.4,0.3], [0.5,0.4], [0.6,0.5]] {
                let before = lens.output_to_source_boundary(uv);
                let delta = mapper.field.field.sample_at_source(before[0] as f32-0.5,before[1] as f32-0.5);
                let source = mapper.output_to_source_boundary(uv);
                assert!((source[0]-before[0]-delta.0 as f64).abs() < 0.001);
                assert!((source[1]-before[1]-delta.1 as f64).abs() < 0.001);
                let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
                assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
                assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
            }
        }
        Ok(())
    }

    #[test]
    fn lens_and_leg_use_the_same_boundary_center_contract() -> Result<()> {
        let mut analysis = dummy_analysis_with_face();
        let mut keypoints = [[0.0; 3]; 17];
        for (i, x, y) in [(5,420.0,520.0),(6,580.0,520.0),(11,440.0,870.0),(12,560.0,870.0),
            (13,445.0,1110.0),(14,555.0,1110.0),(15,450.0,1350.0),(16,550.0,1350.0)] {
            keypoints[i] = [x,y,0.95];
        }
        analysis.context.poses.push(pm_ai::pose::PoseInstance { bbox: [360.0,380.0,640.0,1420.0],
            keypoints, score: 0.98, reliability: 0.95, person_id: 0, face_index: Some(0), instance_id: None });
        let p = AdjustParams { distortion: 25.0, keystone_h: 17.0, long_legs: 50.0, ..Default::default() };
        let mapper = OutputToSourceMapper::new(&analysis, &p)?;
        let lens_only = OutputToSourceMapper::new(&analysis, &AdjustParams { long_legs: 0.0, ..p })?;
        for uv in [[0.4,0.7], [0.5,0.8], [0.6,0.9]] {
            let before = lens_only.output_to_source_boundary(uv);
            let delta = mapper.field.field.sample_at_source(before[0] as f32-0.5, before[1] as f32-0.5);
            let source = mapper.output_to_source_boundary(uv);
            assert!((source[0]-before[0]-delta.0 as f64).abs() < 0.001);
            assert!((source[1]-before[1]-delta.1 as f64).abs() < 0.001);
            let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
            assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
            assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
        }
        Ok(())
    }

    #[test]
    fn long_legs_and_body_height_elongate_lower_body_with_positive_sign() {
        let analysis = dummy_analysis_with_face();
        let base = AdjustParams::default();
        let mut live_legs = AdjustParams::default();
        live_legs.long_legs = 100.0;
        let grid = compute_relative_warp_grid(&analysis, &base, &live_legs, 64, 64).unwrap();
        let nonzero = grid.iter().filter(|v| v.abs() > 1e-4).count();
        assert_eq!(nonzero, 0, "no real lower-body material means no fabricated fixed band");
        assert!(body_support_for_params(&analysis, &live_legs).unwrap().features.iter()
            .any(|s| s.feature_key == "longLegs" && s.status == pm_ai::warp::BodySupportStatus::NotApplicable));

        let mut live_h = AdjustParams::default();
        live_h.body_height = 100.0;
        let grid_h = compute_relative_warp_grid(&analysis, &base, &live_h, 64, 64).unwrap();
        let nonzero_h = grid_h.iter().filter(|v| v.abs() > 1e-4).count();
        assert_eq!(nonzero_h, 0, "height requires real selected pose items");

        // Identity check: base == live must return exact zero everywhere.
        let grid_id = compute_relative_warp_grid(&analysis, &live_legs, &live_legs, 64, 64).unwrap();
        let max_err = grid_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "identical base & live leg stretch must invert to ~0, got {max_err}");

        // Pose-anchored vertical stretch: when a standing COCO-17 pose is detected (hips at 0.58H,
        // ankles at 0.90H), `DenseWarpField` takes over dynamically and Halide's hardcoded
        // `[0.48, 0.92]` uniform is stripped to 0.0 (zero double-stacking!).
        let mut analysis_pose = dummy_analysis_with_face();
        let mut kps = [[0.0f32; 3]; 17];
        kps[5] = [420.0, 520.0, 0.95]; // LShoulder (0.347H)
        kps[6] = [580.0, 520.0, 0.95]; // RShoulder
        kps[11] = [440.0, 870.0, 0.95]; // LHip (0.580H)
        kps[12] = [560.0, 870.0, 0.95]; // RHip
        kps[13] = [445.0, 1110.0, 0.95]; // LKnee (0.740H)
        kps[14] = [555.0, 1110.0, 0.95]; // RKnee
        kps[15] = [450.0, 1350.0, 0.95]; // LAnkle (0.900H)
        kps[16] = [550.0, 1350.0, 0.95]; // RAnkle
        analysis_pose.context.poses.push(pm_ai::pose::PoseInstance {
            bbox: [360.0, 380.0, 640.0, 1420.0],
            score: 0.98,
            keypoints: kps,
            person_id: 0,
            face_index: Some(0),
            instance_id: None,
            reliability: 0.95,
        });
        assert!(body_support_for_params(&analysis_pose, &live_legs).unwrap().features.iter()
            .any(|s| s.feature_key == "longLegs" && s.applied));
        let stripped = strip_halide_vertical_stretch_if_pose(Some(&analysis_pose), &live_legs);
        assert_eq!(stripped.long_legs, 0.0, "Halide legacy band must be zeroed when pose handles stretch");
        assert_eq!(effective_leg_k_for_analysis(&analysis_pose, &live_legs), 0.0);

        let wf = build_dense_warp_for_params(&analysis_pose, &live_legs).unwrap();
        assert!(!wf.is_identity(), "pose-anchored long_legs must populate DenseWarpField");
        // Verify source span mapped to [hip=0.58H, ankle=0.90H] narrows (elongating legs in output)
        let (_, dy_hip) = wf.sample_at_source(500.0, 870.0);
        let (_, dy_ank) = wf.sample_at_source(500.0, 1350.0);
        assert!(dy_hip.abs() < 0.5, "recovered strip fixes the hip, dy_hip={dy_hip}");
        assert!(dy_ank < -12.0, "ankle should shift up in source to elongate legs: dy_ank={dy_ank}");

        let (grid_pose_id, pose_support) = compute_relative_warp_grid_with_support(
            &analysis_pose, &live_legs, &live_legs, 64, 64,
        ).unwrap();
        let leg_support = pose_support.features.iter().find(|s| s.feature_key == "longLegs").unwrap();
        assert_eq!(leg_support.status, pm_ai::warp::BodySupportStatus::Applied);
        assert_eq!(leg_support.raw_value, 100.0);
        let pose_err = grid_pose_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(pose_err < 1e-4, "pose-anchored leg stretch must invert cleanly, got {pose_err}");
    }

    #[test]
    fn relative_grid_reports_live_requests_even_when_identity_without_extra_builds() {
        let mut analysis = dummy_analysis_with_face();
        analysis.source_width = 997;
        let base = AdjustParams { body_slim: 38.125, ..AdjustParams::default() };
        let live = AdjustParams {
            body_slim: -73.25,
            body_slim_inc: 28.5,
            slim_waist: 42.0,
            long_legs: -55.0,
            body_height: 37.0,
            ..AdjustParams::default()
        };
        DENSE_WARP_BUILD_COUNT.with(|count| count.set(0));
        let (grid, report) = compute_relative_warp_grid_with_support(
            &analysis, &base, &live, 64, 64,
        ).unwrap();
        assert!(grid.iter().all(|&v| v == 0.0));
        assert_eq!(DENSE_WARP_BUILD_COUNT.with(|count| count.get()), 2,
            "support must reuse base/live builds, never add a 768px build");
        for (key, raw) in [
            ("bodySlim", -73.25), ("bodySlimInc", 28.5), ("slimWaist", 42.0),
            ("longLegs", -55.0), ("bodyHeight", 37.0),
        ] {
            let feature = report.features.iter().find(|f| f.feature_key == key).unwrap();
            assert_eq!(feature.raw_value, raw);
            assert_eq!(feature.status, pm_ai::warp::BodySupportStatus::NotApplicable);
            assert!(!feature.applied);
            assert!(!feature.reason.is_empty());
        }
        assert_eq!(live.body_slim, -73.25);
        let (_, cleared) = compute_relative_warp_grid_with_support(
            &analysis, &live, &AdjustParams::default(), 64, 64,
        ).unwrap();
        assert!(cleared.features.iter().all(|f| f.raw_value == 0.0
            && f.status == pm_ai::warp::BodySupportStatus::Inactive));
    }

    #[test]
    fn relative_warp_grid_inversion_handles_full_face_slim_reversal() {
        let analysis = dummy_analysis_with_face();
        let mut pos = AdjustParams::default();
        pos.face_slim = 100.0;
        let mut neg = AdjustParams::default();
        neg.face_slim = -100.0;

        let id = compute_relative_warp_grid(&analysis, &pos, &pos, 64, 64).unwrap();
        let max_id = id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_id < 5e-4, "5-step Picard inversion must keep base==live near zero: {max_id}");

        let rev = compute_relative_warp_grid(&analysis, &pos, &neg, 64, 64).unwrap();
        assert!(rev.iter().all(|v| v.is_finite()));
        assert!(rev.iter().any(|v| v.abs() > 0.005));
    }

    #[test]
    fn retouch_sxb_never_triggers_geometric_chin_lifting() {
        let mut p = AdjustParams::default();
        p.retouch_sxb = 100.0;
        p.retouch_sxb_cd = 100.0;
        let lp = liquify_params_from_adjust(&p);
        assert_eq!(lp.double_chin, 0.0);
        assert!(!lp.contour_active());
    }

    #[test]
    fn build_local_overlay_rgba_tracks_crop_and_rotation() {
        let mut analysis = dummy_analysis_with_face();
        analysis.source_width = 100;
        analysis.source_height = 100;
        analysis.proxy_width = 10;
        analysis.proxy_height = 10;
        let mut bank = vec![0u8; 10 * 10 * BANK_STRIDE];
        // Paint only top-left source quadrant (0..5, 0..5) on slot 0 semantic 0 (WholePerson).
        for y in 0..5 {
            for x in 0..5 {
                bank[(y * 10 + x) * BANK_STRIDE] = 255;
            }
        }
        analysis.local_tone_bank = Some(bank);

        let mut params = AdjustParams::default();
        // Crop strictly to the bottom-right empty quadrant: must produce all-zero overlay alpha.
        params.crop.rect = pm_engine::crop::CropRect {
            x: 0.6,
            y: 0.6,
            width: 0.4,
            height: 0.4,
        };
        let (ow, oh, rgba) = build_local_overlay_rgba_for_params(&analysis, &params, 0, 0).unwrap().unwrap();
        assert_eq!((ow, oh), (10, 10));
        assert!(rgba.chunks_exact(4).all(|px| px[3] == 0));

        // Rotate 90 degrees CW without cropping: top-left painted source moves to top-right output!
        params.crop.rect = pm_engine::crop::CropRect { x: 0.0, y: 0.0, width: 1.0, height: 1.0 };
        params.crop.quarter_turns = 1;
        let (rw, rh, r_rgba) = build_local_overlay_rgba_for_params(&analysis, &params, 0, 0).unwrap().unwrap();
        assert_eq!((rw, rh), (10, 10));
        let top_left_alpha = r_rgba[(1 * 10 + 1) * 4 + 3];
        let top_right_alpha = r_rgba[(1 * 10 + 8) * 4 + 3];
        assert_eq!(top_left_alpha, 0);
        assert!(top_right_alpha > 100, "90-deg CW must map painted TL into TR: alpha={top_right_alpha}");
    }
}
