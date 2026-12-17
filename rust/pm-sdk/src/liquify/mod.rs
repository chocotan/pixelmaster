//! Interactive manual Liquify engine.
//!
//! Implements a GPU-style differential UV warp field on CPU:
//! - Differential UV warp field `(du, dv)` on a proportional high-res mesh (max edge 512)
//! - Per-texel freeze mask (`1.0` unfrozen, `0.0` frozen)
//! - 256-entry smooth radial density LUT
//! - Modes: Forward Push, Push-Left, Reconstruct, Twirl, Pucker, Bloat, Freeze, Thaw
//! - Edge pinning and 16-tap Catmull-Rom resampling

use serde::{Deserialize, Serialize};

const MAX_FIELD_EDGE: u32 = 512;
const DENSITY_LUT_LEN: usize = 256;
const MAX_HISTORY: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LiquifyBrushMode {
    Push,
    PushLeft,
    Reconstruct,
    Smooth,
    Twirl,
    Pucker,
    Bloat,
    Freeze,
    Thaw,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiquifyDab {
    pub mode: LiquifyBrushMode,
    /// Normalized brush center in `[0, 1]` image coordinates.
    pub x: f32,
    pub y: f32,
    /// Normalized delta from previous dab (for `Push` / `PushLeft`).
    #[serde(default)]
    pub dx: f32,
    #[serde(default)]
    pub dy: f32,
    /// Brush radius relative to `min(width, height)` in `(0, 0.5]`.
    pub radius: f32,
    /// Pressure `[0, 1]` (maps from UI `1..100`).
    #[serde(default = "default_half")]
    pub pressure: f32,
    /// Rate / density `[0, 1]` (maps from UI `1..100`).
    #[serde(default = "default_rate")]
    pub rate: f32,
    /// `+1.0` or `-1.0` (e.g. Alt reverses twirl / push-left).
    #[serde(default = "default_one")]
    pub direction: f32,
    /// Lock outer image boundary to zero displacement (`DEF_PIN_EDGES`).
    #[serde(default)]
    pub pin_edges: bool,
}

fn default_half() -> f32 {
    0.5
}
fn default_rate() -> f32 {
    0.6
}
fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LiquifySavedState {
    version: u32,
    width: u32,
    height: u32,
    pin_edges: bool,
    dx: Vec<f32>,
    dy: Vec<f32>,
    freeze: Vec<f32>,
}

#[derive(Clone, Debug)]
struct FieldSnapshot {
    dx: Vec<f32>,
    dy: Vec<f32>,
    freeze: Vec<f32>,
    pin_edges: bool,
    dirty: bool,
    has_freeze: bool,
}

/// Transient base for one continuous freeze or thaw pass, never saved in history.
#[derive(Clone, Debug, Default)]
struct MaskStroke {
    mode: Option<LiquifyBrushMode>,
    base: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct LiquifyState {
    width: u32,
    height: u32,
    /// Differential warp field in normalized UV units (`result_uv = uv + (dx, dy)`).
    dx: Vec<f32>,
    dy: Vec<f32>,
    /// Freeze mask in `[0, 1]`: `1.0` = movable, `0.0` = frozen/protected.
    freeze: Vec<f32>,
    density_lut: Vec<f32>,
    pin_edges: bool,
    dirty: bool,
    has_freeze: bool,
    revision: u64,
    undo_stack: Vec<FieldSnapshot>,
    redo_stack: Vec<FieldSnapshot>,
    session_snapshot: Option<FieldSnapshot>,
    session_undo_base: Option<usize>,
    mask_stroke: Option<MaskStroke>,
    compare_held: bool,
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
        self.density_lut = build_density_lut();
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
        let old_w = self.width as usize;
        let old_h = self.height as usize;
        if old_w > 0
            && old_h > 0
            && (self.dirty || self.has_freeze)
            && self.dx.len() == old_w * old_h
            && self.dy.len() == old_w * old_h
            && self.freeze.len() == old_w * old_h
        {
            let resample = |src: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; new_n];
                let ow = old_w as f32;
                let oh = old_h as f32;
                for y in 0..fh as usize {
                    let sy = (((y as f32 + 0.5) / fh as f32) * oh - 0.5).clamp(0.0, (old_h - 1) as f32);
                    let y0 = sy.floor() as usize;
                    let y1 = (y0 + 1).min(old_h - 1);
                    let ty = sy - y0 as f32;
                    for x in 0..fw as usize {
                        let sx = (((x as f32 + 0.5) / fw as f32) * ow - 0.5).clamp(0.0, (old_w - 1) as f32);
                        let x0 = sx.floor() as usize;
                        let x1 = (x0 + 1).min(old_w - 1);
                        let tx = sx - x0 as f32;
                        let top = src[y0 * old_w + x0] * (1.0 - tx) + src[y0 * old_w + x1] * tx;
                        let bot = src[y1 * old_w + x0] * (1.0 - tx) + src[y1 * old_w + x1] * tx;
                        out[y * fw as usize + x] = top * (1.0 - ty) + bot * ty;
                    }
                }
                out
            };
            self.dx = resample(&self.dx);
            self.dy = resample(&self.dy);
            self.freeze = resample(&self.freeze);
            self.width = fw;
            self.height = fh;
            if self.density_lut.is_empty() {
                self.density_lut = build_density_lut();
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

    pub fn is_active(&self) -> bool {
        !self.compare_held && self.dirty && self.width > 0 && self.height > 0
    }

    pub fn set_compare(&mut self, held: bool) {
        if self.compare_held != held {
            self.compare_held = held;
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub fn has_freeze_mask(&self) -> bool {
        self.has_freeze
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Canonical digest of active warp displacement, invariant across source resets and `importState`.
    pub fn content_digest(&self) -> [u8; 32] {
        use sha2::Digest;
        if !self.is_active() {
            return [0u8; 32];
        }
        let mut h = sha2::Sha256::new();
        h.update(self.width.to_le_bytes());
        h.update(self.height.to_le_bytes());
        h.update([u8::from(self.pin_edges)]);
        for slice in [&self.dx, &self.dy] {
            h.update((slice.len() as u64).to_le_bytes());
            for &v in slice {
                h.update(v.to_bits().to_le_bytes());
            }
        }
        h.finalize().into()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }

    fn snapshot(&self) -> FieldSnapshot {
        FieldSnapshot {
            dx: self.dx.clone(),
            dy: self.dy.clone(),
            freeze: self.freeze.clone(),
            pin_edges: self.pin_edges,
            dirty: self.dirty,
            has_freeze: self.has_freeze,
        }
    }

    fn restore(&mut self, snap: FieldSnapshot) {
        self.mask_stroke = None;
        self.dx = snap.dx;
        self.dy = snap.dy;
        self.freeze = snap.freeze;
        self.pin_edges = snap.pin_edges;
        self.dirty = snap.dirty;
        self.has_freeze = snap.has_freeze;
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn begin_session(&mut self, source_w: u32, source_h: u32) {
        self.mask_stroke = None;
        self.set_compare(false);
        self.ensure_initialized(source_w, source_h);
        if self.session_snapshot.is_none() {
            self.session_snapshot = Some(self.snapshot());
            self.session_undo_base = Some(self.undo_stack.len());
        }
    }

    pub fn commit_session(&mut self) {
        self.mask_stroke = None;
        self.set_compare(false);
        let base = self.session_undo_base.take().unwrap_or(self.undo_stack.len());
        if let Some(snap) = self.session_snapshot.take() {
            let changed = self.dirty != snap.dirty
                || self.has_freeze != snap.has_freeze
                || self.pin_edges != snap.pin_edges
                || self.dx != snap.dx
                || self.dy != snap.dy
                || self.freeze != snap.freeze;
            self.undo_stack.truncate(base.min(self.undo_stack.len()));
            if changed {
                if self.undo_stack.len() >= MAX_HISTORY {
                    self.undo_stack.remove(0);
                }
                self.undo_stack.push(snap);
                self.redo_stack.clear();
            }
        }
    }

    pub fn cancel_session(&mut self) -> bool {
        self.mask_stroke = None;
        self.set_compare(false);
        let base = self.session_undo_base.take();
        if let Some(snap) = self.session_snapshot.take() {
            self.restore(snap);
            match base {
                Some(b) => self.undo_stack.truncate(b.min(self.undo_stack.len())),
                None => self.undo_stack.clear(),
            }
            self.redo_stack.clear();
            return true;
        }
        false
    }

    pub fn begin_stroke(&mut self, source_w: u32, source_h: u32) {
        self.ensure_initialized(source_w, source_h);
        self.mask_stroke = Some(MaskStroke::default());
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop() {
            let cur = self.snapshot();
            self.redo_stack.push(cur);
            self.restore(prev);
            return true;
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop() {
            let cur = self.snapshot();
            self.undo_stack.push(cur);
            self.restore(next);
            return true;
        }
        false
    }

    pub fn clear(&mut self) {
        self.mask_stroke = None;
        if self.width == 0 || self.height == 0 {
            return;
        }
        if self.dirty || self.has_freeze {
            let snap = self.snapshot();
            if self.undo_stack.len() >= MAX_HISTORY {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(snap);
            self.redo_stack.clear();
        }
        self.dx.fill(0.0);
        self.dy.fill(0.0);
        self.freeze.fill(1.0);
        self.dirty = false;
        self.has_freeze = false;
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn set_pin_edges(&mut self, pin: bool) {
        if self.pin_edges != pin {
            self.pin_edges = pin;
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Clear only the freeze mask while keeping the accumulated warp displacement intact.
    pub fn clear_freeze(&mut self) {
        self.mask_stroke = None;
        if !self.has_freeze || self.width == 0 || self.height == 0 {
            return;
        }
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
        self.freeze.fill(1.0);
        self.has_freeze = false;
        self.revision = self.revision.wrapping_add(1);
    }

    /// Invert the freeze mask (`frozen <-> movable`).
    pub fn invert_freeze(&mut self, source_w: u32, source_h: u32) {
        self.ensure_initialized(source_w, source_h);
        self.mask_stroke = None;
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
        for f in &mut self.freeze {
            *f = (1.0 - *f).clamp(0.0, 1.0);
        }
        self.has_freeze = self.freeze.iter().any(|&v| v < 0.995);
        self.revision = self.revision.wrapping_add(1);
    }

    /// Uniformly scale the accumulated manual liquify displacement (`0.0` = reset, `1.0` = unchanged).
    pub fn scale_warp(&mut self, factor: f32) {
        self.mask_stroke = None;
        if !self.dirty || self.width == 0 || self.height == 0 {
            return;
        }
        let k = factor.clamp(0.0, 2.0);
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
        for v in &mut self.dx {
            *v *= k;
        }
        for v in &mut self.dy {
            *v *= k;
        }
        self.dirty = self
            .dx
            .iter()
            .zip(self.dy.iter())
            .any(|(&a, &b)| a.abs() > 1e-6 || b.abs() > 1e-6);
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn field_dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Native row-major UV offsets at texel centers; no resampling or history copies.
    pub fn displacement_planes(&self) -> (&[f32], &[f32]) {
        (&self.dx, &self.dy)
    }

    pub fn pin_edges(&self) -> bool {
        self.pin_edges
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
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();

        let fw = self.width as usize;
        let fh = self.height as usize;
        let mwf = mw as f32;
        let mhf = mh as f32;
        let mw_u = mw as usize;
        let mh_u = mh as usize;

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
        self.has_freeze = self.freeze.iter().any(|&v| v < 0.995);
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Export a compact interleaved `(du, dv)` RG32F warp grid suitable for real-time WebGL2
    /// preview and mesh visualization. Returns `None` only when uninitialized.
    pub fn export_warp_grid(&self, max_edge: u32) -> Option<(u32, u32, Vec<f32>)> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let cap = max_edge.clamp(16, 512);
        let long_edge = self.width.max(self.height);
        let (gw, gh) = if long_edge <= cap {
            (self.width, self.height)
        } else {
            let scale = cap as f64 / long_edge as f64;
            (
                (self.width as f64 * scale).round().clamp(16.0, cap as f64) as u32,
                (self.height as f64 * scale).round().clamp(16.0, cap as f64) as u32,
            )
        };
        let mut out = vec![0.0f32; (gw as usize) * (gh as usize) * 2];
        if self.is_active() {
            let inv_w = 1.0 / gw as f32;
            let inv_h = 1.0 / gh as f32;
            for y in 0..gh as usize {
                let v = (y as f32 + 0.5) * inv_h;
                for x in 0..gw as usize {
                    let u = (x as f32 + 0.5) * inv_w;
                    let (du, dv) = self.sample_field_bilinear(u, v);
                    let off = (y * gw as usize + x) * 2;
                    out[off] = du;
                    out[off + 1] = dv;
                }
            }
        }
        Some((gw, gh, out))
    }

    /// Maximum absolute UV displacement across the warp field, used to pad 100% region tiles
    /// so cross-tile pixels are sampled seamlessly without clamping artifacts.
    pub fn max_displacement_uv(&self) -> (f32, f32) {
        if !self.is_active() {
            return (0.0, 0.0);
        }
        let mut max_du = 0.0f32;
        let mut max_dv = 0.0f32;
        for (&dx, &dy) in self.dx.iter().zip(self.dy.iter()) {
            let adx = dx.abs();
            let ady = dy.abs();
            if adx > max_du {
                max_du = adx;
            }
            if ady > max_dv {
                max_dv = ady;
            }
        }
        (max_du, max_dv)
    }

    /// Save the actual output-space field, including automatic masks and edits without dabs.
    pub fn export_state_json(&self) -> Option<String> {
        if self.width == 0 || self.height == 0 || (!self.dirty && !self.has_freeze && !self.pin_edges) {
            return None;
        }
        let saved = LiquifySavedState {
            version: 2,
            width: self.width,
            height: self.height,
            pin_edges: self.pin_edges,
            dx: self.dx.clone(),
            dy: self.dy.clone(),
            freeze: self.freeze.clone(),
        };
        serde_json::to_string(&saved).ok()
    }

    /// Restore normalized fields exactly, resampling only for cross-photo dimensions.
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
        anyhow::ensure!(value.get("version").and_then(|v| v.as_u64()) == Some(2), "unsupported liquify saved-state version");
        let saved: LiquifySavedState = serde_json::from_value(value)?;
        anyhow::ensure!((1..=MAX_FIELD_EDGE).contains(&saved.width) && (1..=MAX_FIELD_EDGE).contains(&saved.height), "invalid liquify saved field dimensions");
        let n = saved.width as usize * saved.height as usize;
        anyhow::ensure!(saved.dx.len() == n && saved.dy.len() == n && saved.freeze.len() == n, "invalid liquify saved field length");
        anyhow::ensure!(saved.dx.iter().chain(&saved.dy).all(|v| v.is_finite()) && saved.freeze.iter().all(|v| (0.0..=1.0).contains(v)), "invalid liquify saved field values");
        self.reset_for_source(source_w, source_h);
        if (self.width, self.height) == (saved.width, saved.height) {
            self.dx = saved.dx;
            self.dy = saved.dy;
            self.freeze = saved.freeze;
        } else {
            for (src, dst) in [(&saved.dx, &mut self.dx), (&saved.dy, &mut self.dy), (&saved.freeze, &mut self.freeze)] {
                for y in 0..self.height {
                    for x in 0..self.width {
                        dst[(y * self.width + x) as usize] = sample_channel_bilinear(src, saved.width, saved.height,
                            (x as f32 + 0.5) / self.width as f32, (y as f32 + 0.5) / self.height as f32);
                    }
                }
            }
        }
        self.pin_edges = saved.pin_edges;
        self.dirty = self.dx.iter().zip(&self.dy).any(|(&x, &y)| x.abs() > 1e-6 || y.abs() > 1e-6);
        self.has_freeze = self.freeze.iter().any(|&v| v < 0.995);
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    /// Apply one brush dab directly to the differential warp field.
    pub fn apply_dab(&mut self, source_w: u32, source_h: u32, dab: &LiquifyDab) -> bool {
        self.apply_dabs(source_w, source_h, std::slice::from_ref(dab))
    }

    /// Desktop submits one complete gesture per batch. Streaming callers use
    /// begin_stroke to keep the same mask baseline across multiple commands.
    pub(crate) fn apply_dabs(&mut self, source_w: u32, source_h: u32, dabs: &[LiquifyDab]) -> bool {
        if dabs.is_empty() {
            return false;
        }
        self.ensure_initialized(source_w, source_h);
        let streaming = self.mask_stroke.is_some();
        let mut stroke = self.mask_stroke.take().unwrap_or_default();
        let mut changed = false;
        let mut painted = false;
        for dab in dabs {
            painted |= matches!(dab.mode, LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw);
            changed |= self.apply_stroke_dab(dab, &mut stroke);
        }
        if painted {
            self.has_freeze = self.freeze.iter().any(|&v| v < 0.995);
        }
        if streaming {
            self.mask_stroke = Some(stroke);
        }
        changed
    }

    fn apply_stroke_dab(&mut self, dab: &LiquifyDab, stroke: &mut MaskStroke) -> bool {
        self.pin_edges = dab.pin_edges;

        let fw = self.width as usize;
        let fh = self.height as usize;
        let mesh_w = fw as f32;
        let mesh_h = fh as f32;
        let min_dim = mesh_w.min(mesh_h);

        let radius = (dab.radius.clamp(0.0002, 0.5) * min_dim).max(2.0);
        let radius2 = radius * radius;
        let cx = dab.x * mesh_w;
        let cy = dab.y * mesh_h;
        let pressure = dab.pressure.clamp(0.01, 1.0);
        let rate = dab.rate.clamp(0.01, 1.0);
        let direction = if dab.direction < 0.0 { -1.0 } else { 1.0 };

        let x0 = ((cx - radius).floor() as i32).clamp(0, fw as i32 - 1) as usize;
        let x1 = ((cx + radius).ceil() as i32).clamp(0, fw as i32 - 1) as usize;
        let y0 = ((cy - radius).floor() as i32).clamp(0, fh as i32 - 1) as usize;
        let y1 = ((cy + radius).ceil() as i32).clamp(0, fh as i32 - 1) as usize;
        if x0 > x1 || y0 > y1 {
            return false;
        }

        // Freeze / Thaw brush paints `freeze` mask directly (1.0 = unfrozen, 0.0 = frozen).
        if matches!(dab.mode, LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw) {
            // Alt can reverse the brush midway: start a new pass at the current mask.
            if stroke.mode != Some(dab.mode) {
                stroke.base.clone_from(&self.freeze);
                stroke.mode = Some(dab.mode);
            }
            let freezing = dab.mode == LiquifyBrushMode::Freeze;
            let strength = (0.35 + 0.65 * pressure).clamp(0.05, 1.0);
            let mut modified = false;
            for y in y0..=y1 {
                let sy = y as f32 + 0.5;
                for x in x0..=x1 {
                    let sx = x as f32 + 0.5;
                    let dl = (sx - cx).hypot(sy - cy);
                    if dl > radius {
                        continue;
                    }
                    let d2 = (dl * dl / radius2).clamp(0.0, 1.0);
                    let dens = sample_lut(&self.density_lut, d2);
                    let w = (dens * strength).clamp(0.0, 1.0);
                    let idx = y * fw + x;
                    // The strongest dab wins; overlap never compounds opacity.
                    let base = stroke.base[idx];
                    let value = &mut self.freeze[idx];
                    let next = if freezing {
                        value.min(base * (1.0 - w))
                    } else {
                        value.max(base * (1.0 - w) + w)
                    };
                    modified |= next != *value;
                    *value = next;
                }
            }
            if modified {
                self.revision = self.revision.wrapping_add(1);
            }
            return modified;
        }
        stroke.mode = None;

        // Snapshot only the affected bounding box from the previous field so reads inside the
        // circle see the exact prior field (matching `LiquifyRunWarp.frag` sampling `s_texture`).
        let bw = x1 - x0 + 1;
        let bh = y1 - y0 + 1;
        let mut next_dx = vec![0.0f32; bw * bh];
        let mut next_dy = vec![0.0f32; bw * bh];
        for ry in 0..bh {
            let src_off = (y0 + ry) * fw + x0;
            let dst_off = ry * bw;
            next_dx[dst_off..dst_off + bw].copy_from_slice(&self.dx[src_off..src_off + bw]);
            next_dy[dst_off..dst_off + bw].copy_from_slice(&self.dy[src_off..src_off + bw]);
        }

        let point_diff_x = dab.dx * mesh_w;
        let point_diff_y = dab.dy * mesh_h;
        // Responsive Photoshop-grade push feel: high follow-through at default pressure without over-diffusion.
        let eff_pressure_push = (0.14 + 0.86 * pressure.powf(0.65)).clamp(0.14, 1.0);
        let eff_pressure_radial = (0.01 + 0.23 * pressure * rate).clamp(0.01, 0.35);
        let eff_pressure_twirl = (0.01 + 0.18 * pressure * rate).clamp(0.01, 0.25);
        let eff_pressure_reconstruct = (0.03 + 0.64 * pressure).clamp(0.02, 0.75);
        let eff_pressure_smooth = (0.03 + 0.58 * pressure).clamp(0.02, 0.65);

        // Precompute PixCake `u_diffAVG` & `u_diffSD` statistics inside the Smooth circle.
        let smooth_stats = if matches!(dab.mode, LiquifyBrushMode::Smooth) {
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut count = 0.0f64;
            for y in y0..=y1 {
                let sy = y as f32 + 0.5;
                for x in x0..=x1 {
                    let sx = x as f32 + 0.5;
                    if (sx - cx).hypot(sy - cy) <= radius {
                        let idx = y * fw + x;
                        sum_x += f64::from(self.dx[idx]);
                        sum_y += f64::from(self.dy[idx]);
                        count += 1.0;
                    }
                }
            }
            if count > 0.0 {
                let avg_x = (sum_x / count) as f32;
                let avg_y = (sum_y / count) as f32;
                let mut var_x = 0.0f64;
                let mut var_y = 0.0f64;
                for y in y0..=y1 {
                    let sy = y as f32 + 0.5;
                    for x in x0..=x1 {
                        let sx = x as f32 + 0.5;
                        if (sx - cx).hypot(sy - cy) <= radius {
                            let idx = y * fw + x;
                            let vx = f64::from(self.dx[idx] - avg_x);
                            let vy = f64::from(self.dy[idx] - avg_y);
                            var_x += vx * vx;
                            var_y += vy * vy;
                        }
                    }
                }
                let sd_px_x = ((var_x / count).sqrt() as f32 * mesh_w).min(6.0);
                let sd_px_y = ((var_y / count).sqrt() as f32 * mesh_h).min(6.0);
                let gain_x = (1.5_f32.powf(sd_px_x) - 0.9).clamp(0.05, 0.95);
                let gain_y = (1.5_f32.powf(sd_px_y) - 0.9).clamp(0.05, 0.95);
                (avg_x, avg_y, gain_x, gain_y)
            } else {
                (0.0, 0.0, 0.1, 0.1)
            }
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let mut modified = false;
        for y in y0..=y1 {
            let sy = y as f32 + 0.5;
            let v = sy / mesh_h;
            for x in x0..=x1 {
                let sx = x as f32 + 0.5;
                let dl = (sx - cx).hypot(sy - cy);
                if dl > radius {
                    continue;
                }
                let u = sx / mesh_w;
                let d2_rate = (dl * dl / radius2).clamp(0.0, 1.0);
                let density = sample_lut(&self.density_lut, d2_rate);
                let idx = y * fw + x;
                let freeze_w = self.freeze[idx];
                if freeze_w <= 1e-4 {
                    continue;
                }
                let edge_w = if self.pin_edges {
                    edge_pin_weight(u, v)
                } else {
                    1.0
                };
                if edge_w <= 1e-4 {
                    continue;
                }
                let mask = freeze_w * edge_w * direction;
                let src_u = self.dx[idx] + u;
                let src_v = self.dy[idx] + v;

                let out_idx = (y - y0) * bw + (x - x0);
                match dab.mode {
                    LiquifyBrushMode::Reconstruct => {
                        // Reconstruct mode: smoothly decays warp field back toward identity
                        let density3 = density * (1.0 + d2_rate * d2_rate);
                        let scale3 = (density3 * eff_pressure_reconstruct * freeze_w).clamp(0.0, 1.0);
                        let dst_u = src_u - (src_u - u) * scale3;
                        let dst_v = src_v - (src_v - v) * scale3;
                        next_dx[out_idx] = dst_u - u;
                        next_dy[out_idx] = dst_v - v;
                        modified = true;
                        continue;
                    }
                    LiquifyBrushMode::Smooth => {
                        // PixCake `LiquifyRunWarp.frag` Smooth: relax toward brush mean scaled by std dev.
                        let density4 = density * (1.0 + d2_rate * d2_rate);
                        let scale4 = (density4 * eff_pressure_smooth * freeze_w * edge_w).clamp(0.0, 1.0);
                        next_dx[out_idx] =
                            self.dx[idx] - (self.dx[idx] - smooth_stats.0) * scale4 * smooth_stats.2;
                        next_dy[out_idx] =
                            self.dy[idx] - (self.dy[idx] - smooth_stats.1) * scale4 * smooth_stats.3;
                        modified = true;
                        continue;
                    }
                    LiquifyBrushMode::Push => {
                        let scale1 = density.sqrt() * eff_pressure_push * freeze_w * edge_w;
                        let dst_u = u - (point_diff_x * scale1 / mesh_w);
                        let dst_v = v - (point_diff_y * scale1 / mesh_h);
                        let (res_u, res_v) = self.compose_warp(u, v, src_u, src_v, dst_u, dst_v);
                        next_dx[out_idx] = res_u - u;
                        next_dy[out_idx] = res_v - v;
                        modified = true;
                    }
                    LiquifyBrushMode::PushLeft => {
                        let scale2 = density.sqrt() * eff_pressure_push * mask;
                        // Perpendicular (-dy, +dx) in pixel space converted cleanly to normalized (u, v).
                        let dst_u = u - (point_diff_y * scale2 / mesh_w);
                        let dst_v = v + (point_diff_x * scale2 / mesh_h);
                        let (res_u, res_v) = self.compose_warp(u, v, src_u, src_v, dst_u, dst_v);
                        next_dx[out_idx] = res_u - u;
                        next_dy[out_idx] = res_v - v;
                        modified = true;
                    }
                    LiquifyBrushMode::Twirl => {
                        // Twirl mode: radial rotational displacement
                        let density5 = density * (1.0 - d2_rate.powi(5)) * (1.0 + d2_rate * d2_rate);
                        let scale5 = density5 * eff_pressure_twirl * mask;
                        let dx5 = sx - cx;
                        let dy5 = sy - cy;
                        let dst_u = u - (-dy5 / mesh_w) * scale5;
                        let dst_v = v - (dx5 / mesh_h) * scale5;
                        let (res_u, res_v) = self.compose_warp(u, v, src_u, src_v, dst_u, dst_v);
                        next_dx[out_idx] = res_u - u;
                        next_dy[out_idx] = res_v - v;
                        modified = true;
                    }
                    LiquifyBrushMode::Pucker => {
                        // Pucker mode: pull pixels inward toward brush center
                        let dl_safe = dl.max(1e-4);
                        let dx6 = u - cx / mesh_w;
                        let dy6 = v - cy / mesh_h;
                        let _dlr6 = (1.0 - dl / radius).clamp(0.0, 1.0);
                        let scale6 = density * eff_pressure_radial * freeze_w * edge_w;
                        let density_rate6 = (1.0
                            - _dlr6.powf((1.0 - rate) * 30.0 + 3.25)
                            - (4.0f32.powf(-_dlr6)).powi(2) * (1.0 - rate))
                            .max(0.0);
                        let max_diff_x6 = (radius * dx6 / dl_safe - dx6) * mesh_w * density_rate6;
                        let max_diff_y6 = (radius * dy6 / dl_safe - dy6) * mesh_h * density_rate6;
                        let step_x6 = max_diff_x6 / mesh_w - (src_u - u);
                        let step_y6 = max_diff_y6 / mesh_h - (src_v - v);
                        let mut dlr6 = 1.0 - _dlr6;
                        if dlr6 > 0.3391 {
                            dlr6 = 36.0 * (dlr6 + 0.0694 - 0.4).powi(2) + 0.25 - 0.0434;
                        } else {
                            dlr6 = 0.446 * dlr6.max(0.0).powf(0.7);
                        }
                        dlr6 = (dlr6 + 0.1) * 2.0;
                        dlr6 = rate * dlr6 + 1.0 - rate;
                        let dst_u = u + step_x6 * scale6 * dlr6;
                        let dst_v = v + step_y6 * scale6 * dlr6;
                        let (res_u, res_v) = self.compose_warp(u, v, src_u, src_v, dst_u, dst_v);
                        next_dx[out_idx] = res_u - u;
                        next_dy[out_idx] = res_v - v;
                        modified = true;
                    }
                    LiquifyBrushMode::Bloat => {
                        // Bloat mode: expand pixels outward from brush center
                        let dx7 = sx - cx;
                        let dy7 = sy - cy;
                        let scale7 = density * eff_pressure_radial * freeze_w * edge_w;
                        let dlr7 = (dl / radius).clamp(0.0, 1.0);
                        let density_rate7 = 1.0 - dlr7.powf(rate * rate * 12.0 + 2.5);
                        let max_diff_x7 = -dx7 / mesh_w * density_rate7;
                        let max_diff_y7 = -dy7 / mesh_h * density_rate7;
                        let step_x7 = max_diff_x7 - (src_u - u);
                        let step_y7 = max_diff_y7 - (src_v - v);
                        let dst_u = u + step_x7 * scale7;
                        let dst_v = v + step_y7 * scale7;
                        let (res_u, res_v) = self.compose_warp(u, v, src_u, src_v, dst_u, dst_v);
                        next_dx[out_idx] = res_u - u;
                        next_dy[out_idx] = res_v - v;
                        modified = true;
                    }
                    LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw => unreachable!(),
                }
            }
        }

        if modified {
            for ry in 0..bh {
                let dst_off = (y0 + ry) * fw + x0;
                let src_off = ry * bw;
                self.dx[dst_off..dst_off + bw].copy_from_slice(&next_dx[src_off..src_off + bw]);
                self.dy[dst_off..dst_off + bw].copy_from_slice(&next_dy[src_off..src_off + bw]);
            }
            self.dirty = self
                .dx
                .iter()
                .zip(self.dy.iter())
                .any(|(&a, &b)| a.abs() > 1e-6 || b.abs() > 1e-6);
            self.revision = self.revision.wrapping_add(1);
        }
        modified
    }

    /// Differential warp-field composition with boundary clamping.
    #[inline]
    fn compose_warp(
        &self,
        u: f32,
        v: f32,
        src_u: f32,
        src_v: f32,
        dst_u: f32,
        dst_v: f32,
    ) -> (f32, f32) {
        let cu = dst_u.clamp(0.0, 1.0);
        let cv = dst_v.clamp(0.0, 1.0);
        let (fdu, fdv) = self.sample_field_bilinear(cu, cv);
        let mut res_u = cu + fdu;
        let mut res_v = cv + fdv;
        if dst_u >= 1.0 || dst_u <= 0.0 {
            res_u = src_u - (u - dst_u);
        }
        if dst_v >= 1.0 || dst_v <= 0.0 {
            res_v = src_v - (v - dst_v);
        }
        // Keep field finite and bounded.
        (res_u.clamp(-0.5, 1.5), res_v.clamp(-0.5, 1.5))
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
    fn sample_field_bilinear(&self, u: f32, v: f32) -> (f32, f32) {
        (sample_channel_bilinear(&self.dx, self.width, self.height, u, v),
         sample_channel_bilinear(&self.dy, self.width, self.height, u, v))
    }

    /// Render semi-transparent ruby overlay of frozen pixels (`1.0 - freeze`) for canvas preview.
    pub fn freeze_overlay_rgba(&self) -> Option<(u32, u32, Vec<u8>)> {
        if !self.has_freeze || self.width == 0 || self.height == 0 {
            return None;
        }
        let mut rgba = vec![0u8; self.freeze.len() * 4];
        for (i, &f) in self.freeze.iter().enumerate() {
            let frozen = (1.0 - f).clamp(0.0, 1.0);
            if frozen > 0.01 {
                let off = i * 4;
                rgba[off] = 238;
                rgba[off + 1] = 43;
                rgba[off + 2] = 91;
                rgba[off + 3] = (frozen * 128.0).round() as u8;
            }
        }
        Some((self.width, self.height, rgba))
    }

    /// Warp an entire RGBA8 frame using the accumulated differential warp field.
    /// Uses Catmull-Rom 16-tap when `high_quality == true`, fast bilinear when interactive.
    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn warp_rgba_sampled(&self, origin: [u32; 2], extent: [u32; 2], full: [u32; 2],
        mut pixel: impl FnMut(u32, u32) -> anyhow::Result<[u8; 4]>) -> anyhow::Result<Vec<u8>> {
        let mut out = vec![0; extent[0] as usize * extent[1] as usize * 4];
        let inv_w = 1. / full[0] as f32; let inv_h = 1. / full[1] as f32;
        for y in 0..extent[1] { for x in 0..extent[0] {
            let gx = origin[0] + x; let gy = origin[1] + y;
            let u = (gx as f32 + 0.5) * inv_w; let v = (gy as f32 + 0.5) * inv_h;
            let (du, dv) = self.sample_field_bilinear(u, v);
            let rgba = if du.abs() < 1e-6 && dv.abs() < 1e-6 { pixel(gx, gy)? } else {
                let sx = ((u + du).clamp(0., 1.) * full[0] as f32 - 0.5).clamp(0., (full[0] - 1) as f32);
                let sy = ((v + dv).clamp(0., 1.) * full[1] as f32 - 0.5).clamp(0., (full[1] - 1) as f32);
                sample_rgba_catmull_rom_with(full[0] as usize, full[1] as usize, sx, sy, |x, y| pixel(x as u32, y as u32))?
            };
            let at = ((y * extent[0] + x) * 4) as usize; out[at..at + 4].copy_from_slice(&rgba);
        }}
        Ok(out)
    }

    pub fn warp_rgba_full(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        high_quality: bool,
    ) -> Vec<u8> {
        if !self.is_active() || width == 0 || height == 0 {
            return src.to_vec();
        }
        self.warp_rgba_region(src, width, height, 0, 0, width, height, high_quality)
    }

    /// Warp a cropped region `[origin_x..origin_x+w, origin_y..origin_y+h]` of a full frame
    /// whose total extent is `(full_w, full_h)`. Coordinates are clamped cleanly to `src`.
    pub fn warp_rgba_region(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
        high_quality: bool,
    ) -> Vec<u8> {
        if !self.is_active() || width == 0 || height == 0 || full_w == 0 || full_h == 0 {
            return src.to_vec();
        }
        let w = width as usize;
        let h = height as usize;
        let mut out = vec![0u8; w * h * 4];
        let inv_fw = 1.0 / full_w as f32;
        let inv_fh = 1.0 / full_h as f32;
        let ox = origin_x as f32;
        let oy = origin_y as f32;
        let fw_f = full_w as f32;
        let fh_f = full_h as f32;

        use rayon::prelude::*;
        out.par_chunks_exact_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (oy + y as f32 + 0.5) * inv_fh;
                for x in 0..w {
                    let u = (ox + x as f32 + 0.5) * inv_fw;
                    let (du, dv) = self.sample_field_bilinear(u, v);
                    let dst_off = x * 4;
                    let src_off = (y * w + x) * 4;
                    if du.abs() < 1e-6 && dv.abs() < 1e-6 {
                        row[dst_off..dst_off + 4].copy_from_slice(&src[src_off..src_off + 4]);
                        continue;
                    }
                    let su = (u + du).clamp(0.0, 1.0);
                    let sv = (v + dv).clamp(0.0, 1.0);
                    let lx = (su * fw_f - ox - 0.5).clamp(0.0, (w - 1) as f32);
                    let ly = (sv * fh_f - oy - 0.5).clamp(0.0, (h - 1) as f32);
                    let rgba = if high_quality {
                        sample_rgba_catmull_rom(src, w, h, lx, ly)
                    } else {
                        sample_rgba_bilinear(src, w, h, lx, ly)
                    };
                    row[dst_off..dst_off + 4].copy_from_slice(&rgba);
                }
            });
        out
    }
}

#[inline]
fn sample_channel_bilinear(data: &[f32], width: u32, height: u32, u: f32, v: f32) -> f32 {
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

fn compute_field_size(source_w: u32, source_h: u32) -> (u32, u32) {
    let sw = source_w.max(1);
    let sh = source_h.max(1);
    let long_edge = sw.max(sh);
    if long_edge <= MAX_FIELD_EDGE {
        return (sw, sh);
    }
    let scale = MAX_FIELD_EDGE as f64 / long_edge as f64;
    let fw = (sw as f64 * scale).round().clamp(32.0, MAX_FIELD_EDGE as f64) as u32;
    let fh = (sh as f64 * scale).round().clamp(32.0, MAX_FIELD_EDGE as f64) as u32;
    (fw, fh)
}

fn build_density_lut() -> Vec<f32> {
    // Smooth radial bell curve indexed by d^2 / r^2 in [0, 1]: 1 at center, C1 zero at edge.
    (0..DENSITY_LUT_LEN)
        .map(|i| {
            let t = i as f32 / (DENSITY_LUT_LEN - 1) as f32; // d^2 / r^2
            let s = (1.0 - t).clamp(0.0, 1.0);
            s * s * (3.0 - 2.0 * s)
        })
        .collect()
}

#[inline]
fn sample_lut(lut: &[f32], t: f32) -> f32 {
    if lut.is_empty() {
        return (1.0 - t).clamp(0.0, 1.0);
    }
    let pos = t.clamp(0.0, 1.0) * (lut.len() - 1) as f32;
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(lut.len() - 1);
    let f = pos - i0 as f32;
    lut[i0] + (lut[i1] - lut[i0]) * f
}

#[inline]
fn edge_pin_weight(u: f32, v: f32) -> f32 {
    let margin = 0.04f32;
    let d = u.min(1.0 - u).min(v).min(1.0 - v);
    let t = (d / margin).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_rgba_bilinear(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> [u8; 4] {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let o00 = (y0 * w + x0) * 4;
    let o10 = (y0 * w + x1) * 4;
    let o01 = (y1 * w + x0) * 4;
    let o11 = (y1 * w + x1) * 4;
    let mut out = [0u8; 4];
    for c in 0..4 {
        let top = src[o00 + c] as f32 + (src[o10 + c] as f32 - src[o00 + c] as f32) * tx;
        let bot = src[o01 + c] as f32 + (src[o11 + c] as f32 - src[o01 + c] as f32) * tx;
        out[c] = (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[inline]
fn catmull_rom_weights(f: f32) -> [f32; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    [
        -0.5 * f + f2 - 0.5 * f3,
        1.0 - 2.5 * f2 + 1.5 * f3,
        0.5 * f + 2.0 * f2 - 1.5 * f3,
        -0.5 * f2 + 0.5 * f3,
    ]
}

#[inline]
fn sample_rgba_catmull_rom(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> [u8; 4] {
    sample_rgba_catmull_rom_with(w, h, x, y, |sx, sy| {
        let at = (sy * w + sx) * 4; Ok(src[at..at + 4].try_into().unwrap())
    }).expect("validated in-memory liquify samples")
}
fn sample_rgba_catmull_rom_with(w: usize, h: usize, x: f32, y: f32,
    mut pixel: impl FnMut(usize, usize) -> anyhow::Result<[u8; 4]>) -> anyhow::Result<[u8; 4]> {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let wx = catmull_rom_weights(x - ix as f32);
    let wy = catmull_rom_weights(y - iy as f32);
    let max_x = (w as i32) - 1;
    let max_y = (h as i32) - 1;
    let mut acc = [0.0f32; 4];
    for (ky, &wy_k) in wy.iter().enumerate() {
        let sy = (iy + ky as i32 - 1).clamp(0, max_y) as usize;
        for (kx, &wx_k) in wx.iter().enumerate() {
            let sx = (ix + kx as i32 - 1).clamp(0, max_x) as usize;
            let weight = wx_k * wy_k;
            let rgba = pixel(sx, sy)?;
            acc[0] += rgba[0] as f32 * weight;
            acc[1] += rgba[1] as f32 * weight;
            acc[2] += rgba[2] as f32 * weight;
            acc[3] += rgba[3] as f32 * weight;
        }
    }
    Ok([
        acc[0].round().clamp(0.0, 255.0) as u8,
        acc[1].round().clamp(0.0, 255.0) as u8,
        acc[2].round().clamp(0.0, 255.0) as u8,
        acc[3].round().clamp(0.0, 255.0) as u8,
    ])
}

#[cfg(test)]
mod tests;
