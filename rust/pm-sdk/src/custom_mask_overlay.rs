use crate::masks::{project_overlay, sample_channel, semantic_bank, OutputToSourceMapper};
use crate::{AdjustParams, OverlayFrame, Session};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{CustomMaskDocument, CUSTOM_MASK_PROXY_EDGE};
use std::path::Path;

// Same integer rounding and no upsampling as CustomMaskRequest::proxy_extent.
fn proxy_size(width: u32, height: u32) -> (usize, usize) {
    let long = u64::from(width.max(height).max(1));
    let edge = long.min(u64::from(CUSTOM_MASK_PROXY_EDGE));
    let scale = |n| ((u64::from(n) * edge + long / 2) / long).max(1) as usize;
    (scale(width), scale(height))
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let mant = (frac << shift) & 0x03ff;
            let e = 127 - 14 - shift;
            sign | (e << 23) | (mant << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Immutable canvas coordinates. A stroke need not hold the renderer lock or copy undo history.
pub struct MaskProjection {
    mapper: OutputToSourceMapper,
    manual: Option<pm_ai::warp::DenseWarpField>,
    size: [f32; 2],
}

impl MaskProjection {
    fn unwarp(&self, [u, v]: [f32; 2]) -> [f32; 2] {
        let Some(field) = &self.manual else { return [u, v] };
        let (du, dv) = field.sample_at_source(u - 0.5, v - 0.5);
        [(u + du).clamp(0., 1.), (v + dv).clamp(0., 1.)]
    }

    pub fn source(&self, uv: [f32; 2]) -> Option<[f32; 2]> {
        if !uv.iter().all(|v| (0.0..=1.0).contains(v)) { return None; }
        let [u, v] = self.unwarp(uv);
        self.mapper.map_display_norm(u, v, None).map(|(x, y)| [x, y])
    }

    pub fn display(&self, [x, y]: [f32; 2]) -> Option<[f32; 2]> {
        let (u, v) = self.mapper.source_to_output_norm(x * self.size[0], y * self.size[1]).ok()?;
        if self.manual.is_none() || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Some([u, v]);
        }
        // Only guides need the forward direction. Never store an approximate inverse as a stroke.
        let mut p = [u, v];
        let mut best_p = p;
        let mut best_err = f32::INFINITY;
        for _ in 0..16 {
            let [a, b] = self.unwarp(p);
            let err = (a - u).abs().max((b - v).abs());
            if err < best_err {
                best_err = err;
                best_p = p;
            }
            if err < 1e-5 {
                return Some(p);
            }
            p = [(p[0] + (u - a)).clamp(0., 1.), (p[1] + (v - b)).clamp(0., 1.)];
        }
        // Damped fallback (0.5 step) prevents oscillation under steep manual Liquify warps.
        p = best_p;
        for _ in 0..48 {
            let [a, b] = self.unwarp(p);
            let err = (a - u).abs().max((b - v).abs());
            if err < best_err {
                best_err = err;
                best_p = p;
            }
            if err < 1e-5 {
                return Some(p);
            }
            p = [
                (p[0] + 0.5 * (u - a)).clamp(0., 1.),
                (p[1] + 0.5 * (v - b)).clamp(0., 1.),
            ];
        }
        best_err.is_finite().then_some(best_p)
    }
}

impl Session {
    pub fn mask_warp_signature(params: &AdjustParams) -> Vec<f32> {
        crate::pipeline::geometry_sig(params)
    }

    pub fn mask_projection(&self, params: &AdjustParams) -> Result<MaskProjection> {
        let (w, h) = self.doc.source_dimensions()?;
        let optical = self.resolve_optical_lut_for_params(params);
        let mapper = OutputToSourceMapper::for_source(self.doc.analysis.as_deref(), params, w, h)?
            .with_optical(optical);
        let liquify = &self.tools.liquify;
        let manual = liquify.is_active().then(|| {
            let (width, height) = liquify.field_dimensions();
            let (dx, dy) = liquify.displacement_planes();
            // Unit source extent keeps both the native texel centers and offsets in UV units.
            pm_ai::warp::DenseWarpField {
                width, height, source_width: 1, source_height: 1,
                xy: dx.iter().zip(dy).flat_map(|(&x, &y)| [x, y]).collect(),
            }
        });
        Ok(MaskProjection { mapper, manual, size: [w as f32, h as f32] })
    }

    /// Read the applied slot's source-proxy alpha, then project it exactly once.
    pub fn custom_mask_overlay_for_params(
        &self,
        document_json: &str,
        slot: u8,
        params: &AdjustParams,
        source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        ensure!(
            usize::from(slot) < pm_render_contract::CUSTOM_MASK_SLOTS,
            "custom mask slot {slot} out of range (expected 0..{})",
            pm_render_contract::CUSTOM_MASK_SLOTS - 1
        );
        let Some(decoded) = self.doc.decoded.as_ref() else {
            return Ok(None);
        };
        if let Some(requested_path) = source_path {
            let loaded_path = self
                .doc
                .path
                .as_deref()
                .context("no photo is currently loaded for custom mask overlay")?;
            if loaded_path != requested_path {
                let loaded_canon = std::fs::canonicalize(loaded_path).ok();
                let req_canon = std::fs::canonicalize(requested_path).ok();
                ensure!(
                    loaded_canon.is_some() && loaded_canon == req_canon,
                    "custom mask overlay source mismatch"
                );
            }
        }
        let doc: CustomMaskDocument = serde_json::from_str(document_json)?;
        doc.validate_source(decoded.width, decoded.height)?;
        let layer = &doc.slots[slot as usize];
        if !layer.visible || layer.amount == 0.0 || (layer.components.is_empty() && !layer.invert) {
            return Ok(None);
        }
        let Some(engine) = self.engine.as_ref() else {
            return Ok(None);
        };
        let analysis = self.doc.analysis.as_deref();
        ensure!(!doc.requires_semantics() || analysis.and_then(semantic_bank).is_some(),
            "semantic custom mask requires the current analysis bank");
        let optical = self.resolve_optical_lut_for_params(params);
        let mapper = OutputToSourceMapper::for_source(analysis, params, decoded.width, decoded.height)?
            .with_optical(optical);
        // A read-only diagnostic must still correspond to the currently applied document.
        let applied = *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner());
        let digest = |crop: Option<&pm_engine::crop::CropSettings>| -> Result<_> {
            Ok(pm_cache::sha256_bytes(&serde_json::to_vec(&(&doc, crop))?))
        };
        ensure!(applied == digest(Some(&params.crop))? || applied == digest(None)?,
            "custom mask overlay no longer matches the applied document");
        self.cancel.check()?;
        let Some(source) = engine.set_custom_mask_document_for_crop(doc, Some(slot), None)? else {
            return Ok(None);
        };
        let (pw, ph) = proxy_size(decoded.width, decoded.height);
        ensure!(source.len() == pw * ph * 4, "invalid custom mask proxy extent");
        let (width, height, rgba) = if mapper.is_identity() && !self.tools.liquify.is_active() {
            let mut out = Vec::with_capacity(pw * ph * 4);
            for pixel in source.chunks_exact(4) {
                let alpha = ((u16::from(pixel[3]) * 140 + 127) / 255) as u8;
                out.extend_from_slice(&[238, 43, 75, alpha]);
            }
            (pw as u32, ph as u32, out)
        } else {
            let edge = CUSTOM_MASK_PROXY_EDGE.min(decoded.width.max(decoded.height).max(1));
            project_overlay(
                &mapper,
                Some(&self.tools.liquify),
                edge,
                [238, 43, 75],
                |u, v| sample_channel(&source, pw, ph, u, v, 4, 3),
            )
        };
        self.cancel.check()?;
        Ok(Some(OverlayFrame {
            width,
            height,
            rgba,
        }))
    }

    /// Sample the immutable scene-linear source at the selected mask-proxy texel center.
    pub fn pick_custom_mask_sample(&self, nx: f64, ny: f64, params: &AdjustParams) -> Result<[f32; 4]> {
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .context("no photo loaded for custom mask sample")?;
        let (sw, sh) = (decoded.width as usize, decoded.height as usize);
        ensure!(sw > 0 && sh > 0 && sw.checked_mul(sh).and_then(|n| n.checked_mul(8)) == Some(decoded.pixels_f16.len()),
            "custom mask source pixels unavailable");
        ensure!((0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny), "sample outside image");
        let optical = self.resolve_optical_lut_for_params(params);
        let mapper = OutputToSourceMapper::for_source(
            self.doc.analysis.as_deref(), params, decoded.width, decoded.height,
        )?
        .with_optical(optical);
        let (su, sv) = mapper.map_display_norm(nx as f32, ny as f32, Some(&self.tools.liquify))
            .context("sample outside valid source")?;
        let (pw, ph) = proxy_size(decoded.width, decoded.height);
        let index = |uv: f32, proxy: usize, size: usize| {
            let texel = ((uv * proxy as f32).floor() as usize).min(proxy - 1);
            (((texel as f32 + 0.5) * size as f32 / proxy as f32).floor() as usize).min(size - 1)
        };
        let base = (index(sv, ph, sh) * sw + index(su, pw, sw)) * 8;
        let [r, g, b] = std::array::from_fn(|c| {
            let i = base + c * 2;
            let bits = u16::from_le_bytes([decoded.pixels_f16[i], decoded.pixels_f16[i + 1]]);
            let value = f16_bits_to_f32(bits);
            let value = if value.is_finite() { value.max(0.0) } else { 0.0 };
            if decoded.is_linear() { value } else { pm_engine::srgb_to_linear(value).min(65504.0) }
        });
        let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
        Ok([r, g, b, luma])
    }
}
