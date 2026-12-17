use crate::masks::OutputToSourceMapper;
use crate::{AdjustParams, OverlayFrame, Session};
use anyhow::{anyhow, ensure, Context, Result};
use pm_engine::crop::SourceSize;
use pm_render_contract::CustomMaskDocument;
use std::path::Path;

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

impl Session {
    /// Rasterize the active cropped diagnostic Rubylith overlay for custom mask `slot` (0..8)
    /// directly via the WGPU sidecar custom-mask pipeline without CPU full-image readback.
    pub fn custom_mask_overlay_for_params(
        &self,
        document_json: &str,
        slot: u8,
        params: &AdjustParams,
        source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        ensure!(slot < 8, "custom mask slot {slot} out of range (expected 0..7)");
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
        let Some(engine) = self.engine.as_ref() else {
            return Ok(None);
        };
        let frame = params
            .crop
            .frame(SourceSize {
                width: decoded.width,
                height: decoded.height,
            })
            .map_err(|e| anyhow!("{e}"))?;
        let (width, height) = frame.fit(1024, 1024).map_err(|e| anyhow!("{e}"))?;
        let Some(mut rgba) = engine.set_custom_mask_document_for_crop(
            doc,
            Some(slot),
            Some(params.crop.clone()),
        )? else {
            return Ok(None);
        };
        if rgba.len() != (width as usize) * (height as usize) * 4 {
            return Ok(None);
        }
        // Tint raw overlay alpha as PixCake-aligned translucent Rubylith crimson matching AI overlays.
        for px in rgba.chunks_exact_mut(4) {
            let cov = px[3] as u16;
            px[0] = 238;
            px[1] = 43;
            px[2] = 75;
            px[3] = ((cov * 140) / 255) as u8;
        }
        Ok(Some(OverlayFrame {
            width,
            height,
            rgba,
        }))
    }

    /// Sample scene-linear `[r, g, b, luma]` from the immutable source buffer at cropped output
    /// normalized `(nx, ny)` so custom-mask ColorRange and LuminanceRange pickers match GPU evaluation 1:1.
    pub fn pick_custom_mask_sample(&self, nx: f64, ny: f64, params: &AdjustParams) -> Result<[f32; 4]> {
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .context("no photo loaded for custom mask sample")?;
        let (sw, sh) = (decoded.width as usize, decoded.height as usize);
        if sw == 0 || sh == 0 || decoded.pixels_f16.len() < sw * sh * 8 {
            return Ok([0.5, 0.5, 0.5, 0.5]);
        }
        let u_out = (nx as f32).clamp(0.0, 1.0);
        let v_out = (ny as f32).clamp(0.0, 1.0);
        let (su, sv) = if let Some(analysis) = self.doc.analysis.as_deref() {
            let mapper = OutputToSourceMapper::new(analysis, params)?;
            mapper.map_output_norm(u_out, v_out)
        } else {
            let frame = params
                .crop
                .frame(SourceSize {
                    width: decoded.width,
                    height: decoded.height,
                })
                .map_err(|e| anyhow!("{e}"))?;
            let [sx, sy] = frame.output_to_source([u_out as f64, v_out as f64]);
            (
                (sx as f32 / decoded.width.max(1) as f32),
                (sy as f32 / decoded.height.max(1) as f32),
            )
        };
        let cx = (su.clamp(0.0, 1.0) * (sw.saturating_sub(1) as f32)).round() as isize;
        let cy = (sv.clamp(0.0, 1.0) * (sh.saturating_sub(1) as f32)).round() as isize;
        let mut acc = [0.0f64; 3];
        let mut count = 0.0f64;
        let needs_linearize = !decoded.is_linear();
        for dy in -1..=1 {
            let y = (cy + dy).clamp(0, sh as isize - 1) as usize;
            for dx in -1..=1 {
                let x = (cx + dx).clamp(0, sw as isize - 1) as usize;
                let base = (y * sw + x) * 8;
                for c in 0..3 {
                    let b = base + c * 2;
                    let bits = u16::from_le_bytes([decoded.pixels_f16[b], decoded.pixels_f16[b + 1]]);
                    let v = f16_bits_to_f32(bits);
                    if v.is_finite() {
                        let clamped = v.max(0.0);
                        let lin = if needs_linearize {
                            pm_engine::srgb_to_linear(clamped.min(1.0))
                        } else {
                            clamped
                        };
                        acc[c] += f64::from(lin);
                    }
                }
                count += 1.0;
            }
        }
        let inv = if count > 0.0 { 1.0 / count } else { 1.0 };
        let r = (acc[0] * inv) as f32;
        let g = (acc[1] * inv) as f32;
        let b = (acc[2] * inv) as f32;
        let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
        Ok([r, g, b, luma])
    }
}
