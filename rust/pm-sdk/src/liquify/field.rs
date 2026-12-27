//! Displacement field storage, freeze-mask integration, state serialization,
//! and bilinear field sampling for manual Liquify.

use serde::{Deserialize, Serialize};

use super::LiquifyState;

const MAX_FIELD_EDGE: u32 = 1024;
const MIN_SCALED_FIELD_EDGE: f64 = 32.0;
const DENSITY_LUT_LEN: usize = 1000;
pub(super) const DISPLACEMENT_ACTIVE_EPSILON: f32 = 1e-6;
const FREEZE_ACTIVE_THRESHOLD: f32 = 0.995;
const SAVED_STATE_VERSION_V2: u32 = 2;
const SAVED_STATE_VERSION_V3: u32 = 3;
const SCALE_WARP_MAX: f32 = 2.0;
const FREEZE_OVERLAY_VISIBLE_EPSILON: f32 = 0.01;
const FREEZE_OVERLAY_RGB: [u8; 3] = [238, 43, 91];
const FREEZE_OVERLAY_MAX_ALPHA: f32 = 128.0;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LiquifySavedStateV2 {
    width: u32,
    height: u32,
    pin_edges: bool,
    dx: Vec<f32>,
    dy: Vec<f32>,
    freeze: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LiquifySavedStateV3 {
    version: u32,
    width: u32,
    height: u32,
    pin_edges: bool,
    data: String,
}

impl LiquifyState {
    pub fn reset_for_source(&mut self, source_w: u32, source_h: u32) {
        let (fw, fh) = compute_field_size(source_w, source_h);
        let n = (fw as usize) * (fh as usize);
        self.width = fw;
        self.height = fh;
        self.dx = vec![0.0; n];
        self.dy = vec![0.0; n];
        self.freeze = vec![1.0; n];
        self.density_key = 250;
        self.density_lut = build_density_lut(liquify_density_gamma(25.0));
        self.pin_edges = false;
        self.dirty = false;
        self.has_freeze = false;
        self.revision = self.revision.wrapping_add(1);
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.session_snapshot = None;
        self.session_undo_base = None;
        self.mask_stroke = None;
        self.compare_held = false;
    }

    pub fn ensure_initialized(&mut self, source_w: u32, source_h: u32) {
        let (fw, fh) = compute_field_size(source_w, source_h);
        let new_n = (fw as usize) * (fh as usize);
        if self.width == fw && self.height == fh && self.dx.len() == new_n {
            return;
        }
        let (old_w, old_h) = (self.width as usize, self.height as usize);
        if old_w > 0
            && old_h > 0
            && (self.dirty || self.has_freeze)
            && self.dx.len() == old_w * old_h
            && self.dy.len() == old_w * old_h
            && self.freeze.len() == old_w * old_h
        {
            self.dx = resample_plane_bilinear(&self.dx, old_w, old_h, fw as usize, fh as usize);
            self.dy = resample_plane_bilinear(&self.dy, old_w, old_h, fw as usize, fh as usize);
            self.freeze =
                resample_plane_bilinear(&self.freeze, old_w, old_h, fw as usize, fh as usize);
            self.width = fw;
            self.height = fh;
            if self.density_lut.len() != DENSITY_LUT_LEN {
                self.density_key = 250;
                self.density_lut = build_density_lut(liquify_density_gamma(25.0));
            }
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.session_snapshot = None;
            self.session_undo_base = None;
            self.mask_stroke = None;
            self.revision = self.revision.wrapping_add(1);
        } else {
            self.reset_for_source(source_w, source_h);
        }
    }

    /// Clear only the freeze mask while keeping the accumulated warp displacement intact.
    pub fn clear_freeze(&mut self) {
        self.mask_stroke = None;
        if !self.has_freeze || self.width == 0 || self.height == 0 {
            return;
        }
        self.push_undo_snapshot();
        self.freeze.fill(1.0);
        self.has_freeze = false;
        self.revision = self.revision.wrapping_add(1);
    }

    /// Invert the freeze mask (`frozen <-> movable`).
    pub fn invert_freeze(&mut self, source_w: u32, source_h: u32) {
        self.ensure_initialized(source_w, source_h);
        self.mask_stroke = None;
        self.push_undo_snapshot();
        for f in &mut self.freeze {
            *f = (1.0 - *f).clamp(0.0, 1.0);
        }
        self.recompute_has_freeze();
        self.revision = self.revision.wrapping_add(1);
    }

    /// Uniformly scale the accumulated manual liquify displacement (`0.0` = reset, `1.0` = unchanged).
    pub fn scale_warp(&mut self, factor: f32) {
        self.mask_stroke = None;
        if !self.dirty || self.width == 0 || self.height == 0 {
            return;
        }
        let k = factor.clamp(0.0, SCALE_WARP_MAX);
        self.push_undo_snapshot();
        for v in &mut self.dx {
            *v *= k;
        }
        for v in &mut self.dy {
            *v *= k;
        }
        self.recompute_dirty();
        self.revision = self.revision.wrapping_add(1);
    }

    /// Populate the freeze mask from an external single-channel `0..255` alpha mask
    /// (e.g. AI face or subject silhouette). When `invert == false`, high alpha freezes pixels;
    /// when `invert == true`, low alpha freezes pixels (protect background).
    pub fn freeze_from_mask(
        &mut self,
        source_w: u32,
        source_h: u32,
        mask: &[u8],
        mw: u32,
        mh: u32,
        invert: bool,
    ) -> bool {
        if mw == 0 || mh == 0 || mask.len() < (mw as usize) * (mh as usize) {
            return false;
        }
        self.ensure_initialized(source_w, source_h);
        self.mask_stroke = None;
        self.push_undo_snapshot();

        let (fw, fh) = (self.width as usize, self.height as usize);
        let (mwf, mhf) = (mw as f32, mh as f32);
        let (mw_u, mh_u) = (mw as usize, mh as usize);

        for y in 0..fh {
            let v = (y as f32 + 0.5) / fh as f32;
            let fy = (v * mhf - 0.5).clamp(0.0, (mh_u - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(mh_u - 1);
            let ty = fy - y0 as f32;
            for x in 0..fw {
                let u = (x as f32 + 0.5) / fw as f32;
                let fx = (u * mwf - 0.5).clamp(0.0, (mw_u - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(mw_u - 1);
                let tx = fx - x0 as f32;
                let m00 = mask[y0 * mw_u + x0] as f32;
                let m10 = mask[y0 * mw_u + x1] as f32;
                let m01 = mask[y1 * mw_u + x0] as f32;
                let m11 = mask[y1 * mw_u + x1] as f32;
                let top = m00 + (m10 - m00) * tx;
                let bot = m01 + (m11 - m01) * tx;
                let alpha = ((top + (bot - top) * ty) / 255.0).clamp(0.0, 1.0);
                let frozen_strength = if invert { 1.0 - alpha } else { alpha };
                let movable = (1.0 - frozen_strength).clamp(0.0, 1.0);
                let idx = y * fw + x;
                // Union with existing freeze protection so combining presets or manual freeze works.
                self.freeze[idx] = self.freeze[idx].min(movable);
            }
        }
        self.recompute_has_freeze();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Save the actual output-space field as compact v3 binary-LE base64 JSON (~2 ms for 1024 grid).
    pub fn export_state_json(&self) -> Option<String> {
        if self.width == 0
            || self.height == 0
            || (!self.dirty && !self.has_freeze && !self.pin_edges)
        {
            return None;
        }
        let n = self.width as usize * self.height as usize;
        let mut raw = Vec::with_capacity(n * 3 * 4);
        for plane in [&self.dx, &self.dy, &self.freeze] {
            for &v in plane {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let saved = LiquifySavedStateV3 {
            version: SAVED_STATE_VERSION_V3,
            width: self.width,
            height: self.height,
            pin_edges: self.pin_edges,
            data: base64_encode(&raw),
        };
        serde_json::to_string(&saved).ok()
    }

    /// Restore normalized fields exactly (supporting both compact v3 and legacy v2 JSON),
    /// resampling only for cross-photo dimensions.
    pub fn import_state_json(
        &mut self,
        source_w: u32,
        source_h: u32,
        json: Option<&str>,
    ) -> anyhow::Result<()> {
        let Some(raw) = json.map(str::trim).filter(|s| !s.is_empty()) else {
            self.reset_for_source(source_w, source_h);
            return Ok(());
        };
        let value: serde_json::Value = serde_json::from_str(raw)?;
        let version = value.get("version").and_then(|v| v.as_u64());
        let (saved_w, saved_h, saved_pin, saved_dx, saved_dy, saved_freeze) = match version {
            Some(v) if v == u64::from(SAVED_STATE_VERSION_V3) => {
                let saved: LiquifySavedStateV3 = serde_json::from_value(value)?;
                anyhow::ensure!(
                    (1..=MAX_FIELD_EDGE).contains(&saved.width)
                        && (1..=MAX_FIELD_EDGE).contains(&saved.height),
                    "invalid liquify saved field dimensions"
                );
                let n = saved.width as usize * saved.height as usize;
                let bytes = base64_decode(&saved.data)
                    .ok_or_else(|| anyhow::anyhow!("invalid liquify v3 base64 payload"))?;
                anyhow::ensure!(bytes.len() == n * 3 * 4, "invalid liquify saved field length");
                let mut planes = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
                for (pi, plane) in planes.iter_mut().enumerate() {
                    let start = pi * n * 4;
                    for chunk in bytes[start..start + n * 4].chunks_exact(4) {
                        plane.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                }
                let [dx, dy, freeze] = planes;
                (saved.width, saved.height, saved.pin_edges, dx, dy, freeze)
            }
            Some(v) if v == u64::from(SAVED_STATE_VERSION_V2) => {
                let saved: LiquifySavedStateV2 = serde_json::from_value(value)?;
                anyhow::ensure!(
                    (1..=MAX_FIELD_EDGE).contains(&saved.width)
                        && (1..=MAX_FIELD_EDGE).contains(&saved.height),
                    "invalid liquify saved field dimensions"
                );
                let n = saved.width as usize * saved.height as usize;
                anyhow::ensure!(
                    saved.dx.len() == n && saved.dy.len() == n && saved.freeze.len() == n,
                    "invalid liquify saved field length"
                );
                (saved.width, saved.height, saved.pin_edges, saved.dx, saved.dy, saved.freeze)
            }
            _ => anyhow::bail!("unsupported liquify saved-state version"),
        };
        anyhow::ensure!(
            saved_dx.iter().chain(&saved_dy).all(|v| v.is_finite())
                && saved_freeze.iter().all(|v| (0.0..=1.0).contains(v)),
            "invalid liquify saved field values"
        );
        self.reset_for_source(source_w, source_h);
        if (self.width, self.height) == (saved_w, saved_h) {
            self.dx = saved_dx;
            self.dy = saved_dy;
            self.freeze = saved_freeze;
        } else {
            for (src, dst) in [
                (&saved_dx, &mut self.dx),
                (&saved_dy, &mut self.dy),
                (&saved_freeze, &mut self.freeze),
            ] {
                for y in 0..self.height {
                    for x in 0..self.width {
                        dst[(y * self.width + x) as usize] = sample_channel_bilinear(
                            src,
                            saved_w,
                            saved_h,
                            (x as f32 + 0.5) / self.width as f32,
                            (y as f32 + 0.5) / self.height as f32,
                        );
                    }
                }
            }
        }
        self.pin_edges = saved_pin;
        self.recompute_dirty();
        self.recompute_has_freeze();
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    /// Ensure the 1000-entry raised-cosine radial falloff LUT matches `density_pct` (`0..=100`).
    /// Returns the resolved exponent `gamma in [0.5, 2.5]` with zero allocation on cache hit.
    pub(super) fn ensure_density_lut(&mut self, density_pct: f32) -> f32 {
        let clamped = density_pct.clamp(0.0, 100.0);
        let key = (clamped * 10.0).round() as u16;
        let gamma = liquify_density_gamma(clamped);
        if self.density_lut.len() != DENSITY_LUT_LEN || self.density_key != key {
            self.density_lut = build_density_lut(gamma);
            self.density_key = key;
        }
        gamma
    }

    /// Map the final output through the manual field once, after recipe geometry rendering.
    pub(crate) fn map_output_norm(&self, u: f32, v: f32) -> (f32, f32) {
        if !self.is_active() {
            return (u, v);
        }
        let (du, dv) = self.sample_field_bilinear(u, v);
        ((u + du).clamp(0.0, 1.0), (v + dv).clamp(0.0, 1.0))
    }

    #[inline]
    pub(super) fn sample_field_bilinear(&self, u: f32, v: f32) -> (f32, f32) {
        (
            sample_channel_bilinear(&self.dx, self.width, self.height, u, v),
            sample_channel_bilinear(&self.dy, self.width, self.height, u, v),
        )
    }

    /// Render semi-transparent ruby overlay of frozen pixels (`1.0 - freeze`) for canvas preview.
    pub fn freeze_overlay_rgba(&self) -> Option<(u32, u32, Vec<u8>)> {
        if !self.has_freeze || self.width == 0 || self.height == 0 {
            return None;
        }
        let mut rgba = vec![0u8; self.freeze.len() * 4];
        for (i, &f) in self.freeze.iter().enumerate() {
            let frozen = (1.0 - f).clamp(0.0, 1.0);
            if frozen > FREEZE_OVERLAY_VISIBLE_EPSILON {
                let off = i * 4;
                rgba[off..off + 3].copy_from_slice(&FREEZE_OVERLAY_RGB);
                rgba[off + 3] = (frozen * FREEZE_OVERLAY_MAX_ALPHA).round() as u8;
            }
        }
        Some((self.width, self.height, rgba))
    }

    pub(super) fn recompute_dirty(&mut self) {
        self.dirty = self.dx.iter().zip(self.dy.iter()).any(|(&a, &b)| {
            a.abs() > DISPLACEMENT_ACTIVE_EPSILON || b.abs() > DISPLACEMENT_ACTIVE_EPSILON
        });
    }

    pub(super) fn recompute_has_freeze(&mut self) {
        self.has_freeze = self.freeze.iter().any(|&v| v < FREEZE_ACTIVE_THRESHOLD);
    }
}

#[inline]
pub(super) fn sample_channel_bilinear(data: &[f32], width: u32, height: u32, u: f32, v: f32) -> f32 {
    let (w, h) = (width as usize, height as usize);
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let top = data[y0 * w + x0] + (data[y0 * w + x1] - data[y0 * w + x0]) * tx;
    let bot = data[y1 * w + x0] + (data[y1 * w + x1] - data[y1 * w + x0]) * tx;
    top + (bot - top) * ty
}

fn resample_plane_bilinear(
    src: &[f32],
    old_w: usize,
    old_h: usize,
    new_w: usize,
    new_h: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; new_w * new_h];
    let (ow, oh) = (old_w as f32, old_h as f32);
    for y in 0..new_h {
        let sy = (((y as f32 + 0.5) / new_h as f32) * oh - 0.5).clamp(0.0, (old_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(old_h - 1);
        let ty = sy - y0 as f32;
        for x in 0..new_w {
            let sx = (((x as f32 + 0.5) / new_w as f32) * ow - 0.5).clamp(0.0, (old_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(old_w - 1);
            let tx = sx - x0 as f32;
            let top = src[y0 * old_w + x0] * (1.0 - tx) + src[y0 * old_w + x1] * tx;
            let bot = src[y1 * old_w + x0] * (1.0 - tx) + src[y1 * old_w + x1] * tx;
            out[y * new_w + x] = top * (1.0 - ty) + bot * ty;
        }
    }
    out
}

fn compute_field_size(source_w: u32, source_h: u32) -> (u32, u32) {
    let (sw, sh) = (source_w.max(1), source_h.max(1));
    let long_edge = sw.max(sh);
    if long_edge <= MAX_FIELD_EDGE {
        return (sw, sh);
    }
    let scale = MAX_FIELD_EDGE as f64 / long_edge as f64;
    let fw = (sw as f64 * scale)
        .round()
        .clamp(MIN_SCALED_FIELD_EDGE, MAX_FIELD_EDGE as f64) as u32;
    let fh = (sh as f64 * scale)
        .round()
        .clamp(MIN_SCALED_FIELD_EDGE, MAX_FIELD_EDGE as f64) as u32;
    (fw, fh)
}

/// Reference density exponent mapping (`density_pct in 0..=100 -> gamma in [0.5, 2.5]`).
#[inline]
pub(super) fn liquify_density_gamma(density_pct: f32) -> f32 {
    let d = (density_pct.clamp(0.0, 100.0) / 100.0).sqrt();
    let c = (0.5 * std::f32::consts::PI * d).cos();
    2.0 * (1.0 - c) + 0.5
}

/// 1000-entry raised-cosine radial falloff LUT indexed by `t = (dist / radius)^2 in [0, 1]`.
/// Guarantees strict C1 zero derivative at `r = 1` (`w'(1) = 0`) for smooth crease-free pushing.
fn build_density_lut(gamma: f32) -> Vec<f32> {
    (0..DENSITY_LUT_LEN)
        .map(|i| {
            let t = i as f32 / (DENSITY_LUT_LEN - 1) as f32;
            let r = t.sqrt();
            let s = 0.5 * (1.0 - (std::f32::consts::PI * r).cos());
            (1.0 - s.powf(gamma)).clamp(0.0, 1.0)
        })
        .collect()
}

fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = ((c[0] as u32) << 16)
            | ((*c.get(1).unwrap_or(&0) as u32) << 8)
            | (*c.get(2).unwrap_or(&0) as u32);
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let (mut buf, mut bits) = (0u32, 0u8);
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}
