//! Interactive manual Liquify engine.
//!
//! Implements a GPU-style differential UV warp field on CPU:
//! - Differential UV warp field `(du, dv)` on a proportional high-res mesh (max edge 512)
//! - Per-texel freeze mask (`1.0` unfrozen, `0.0` frozen)
//! - 256-entry smooth radial density LUT
//! - Modes: Forward Push, Push-Left, Reconstruct, Twirl, Pucker, Bloat, Freeze, Thaw
//! - Edge pinning and 16-tap Catmull-Rom resampling

mod dab;
mod field;
mod warp;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};
use sha2::Digest;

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
    /// Rate `[0, 1]` (maps from UI `1..100`).
    #[serde(default = "default_rate")]
    pub rate: f32,
    /// Radial density `[0, 1]` (maps from UI `0..100`; default `0.25` for Forward Push).
    #[serde(default = "default_density")]
    pub density: f32,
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
    0.8
}

fn default_density() -> f32 {
    0.25
}

fn default_one() -> f32 {
    1.0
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
    density_key: u16,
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

    pub fn set_pin_edges(&mut self, pin: bool) {
        if self.pin_edges != pin {
            self.pin_edges = pin;
            self.revision = self.revision.wrapping_add(1);
        }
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

    fn push_undo_snapshot(&mut self) {
        let snap = self.snapshot();
        if self.undo_stack.len() >= MAX_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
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
        self.push_undo_snapshot();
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
            self.push_undo_snapshot();
        }
        self.dx.fill(0.0);
        self.dy.fill(0.0);
        self.freeze.fill(1.0);
        self.dirty = false;
        self.has_freeze = false;
        self.revision = self.revision.wrapping_add(1);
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
            self.recompute_has_freeze();
        }
        if streaming {
            self.mask_stroke = Some(stroke);
        }
        changed
    }
}
