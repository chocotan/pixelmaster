//! Clone Stamp + Seamless Frequency-Matched Healing & Auto-Spot Repair engine.
//!
//! Combines:
//! - Multi-mode clone blending (Normal / Multiply / Screen / Darken / Lighten)
//! - 48-candidate ring-border auto-source search (`Spot`)
//! - Seamless Gaussian boundary-difference illumination correction (`Spot` & `Patch` healing)
//! - Resolution-independent normalized `[0, 1]` stroke geometry so Preview, 100% Region,
//!   and Full-Res Export produce identical results with unlimited strokes and full Undo/Redo.

use pm_render_contract::ViewportRect;
use serde::{Deserialize, Serialize};

const MAX_REPAIR_STROKES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RepairMode {
    Spot,
    Patch,
    Stamp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum CloneBlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Darken,
    Lighten,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepairStroke {
    pub mode: RepairMode,
    #[serde(default)]
    pub blend_mode: CloneBlendMode,
    /// Polyline points in normalized `[0, 1]` image coordinates.
    pub points: Vec<[f32; 2]>,
    /// Brush radius relative to `min(full_w, full_h)` in `(0, 0.35]`.
    pub radius: f32,
    /// Edge softness `[0, 1]` (0 = hard, 1 = soft).
    #[serde(default = "default_feather")]
    pub feather: f32,
    /// Brush opacity `[0, 1]`.
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    /// Normalized source offset `(src_u - dst_u, src_v - dst_v)`.
    /// Required for `Patch`/`Stamp` (if omitted, falls back to auto-scored source).
    /// Auto-resolved and persisted on first apply for `Spot`.
    #[serde(default)]
    pub source_offset: Option<[f32; 2]>,
}

impl RepairStroke {
    fn bounds(&self, [w, h]: [u32; 2]) -> ViewportRect {
        let radius = (self.radius * w.min(h) as f32).max(1.5);
        let margin = if self.mode == RepairMode::Stamp { 2.0 } else { (radius * 0.45 + 6.0).min(48.0) };
        let pad = (radius + margin).ceil();
        let axis = |i: usize, size: u32| {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for p in &self.points {
                let v = p[i] * size as f32;
                lo = lo.min(v);
                hi = hi.max(v);
            }
            ((lo - pad).floor() as u32, ((hi + pad).ceil() as u32).saturating_add(1).min(size))
        };
        let (x0, x1) = axis(0, w);
        let (y0, y1) = axis(1, h);
        ViewportRect::from_bounds(x0, y0, x1, y1)
    }

    // A heal reads the complete solver boundary. A stamp only reads the requested overlap.
    fn reads(&self, dest: ViewportRect, [w, h]: [u32; 2]) -> [ViewportRect; 2] {
        let Some([u, v]) = self.source_offset else {
            // Automatic matching searches globally against the preceding operations.
            return [ViewportRect::new(0, 0, w, h), ViewportRect::default()];
        };
        let axis = |lo: u32, end: u32, offset: f32, size: u32| {
            let delta = offset * size as f32;
            let sample = |x: u32| (x as f32 + 0.5 + delta - 0.5).clamp(0.0, (size - 1) as f32);
            (sample(lo).floor() as u32, sample(end - 1).ceil() as u32 + 1)
        };
        let (x0, x1) = axis(dest.x, dest.right(), u, w);
        let (y0, y1) = axis(dest.y, dest.bottom(), v, h);
        let source = ViewportRect::from_bounds(x0, y0, x1, y1);
        let boundary = if self.mode == RepairMode::Stamp { ViewportRect::default() } else { dest };
        [source, boundary]
    }
}

fn default_feather() -> f32 {
    0.35
}
fn default_opacity() -> f32 {
    0.9
}

/// A precomputed feathered RGBA8 inpainting patch (from AI object / passerby removal),
/// stored in resolution-independent normalized `[x0, y0, x1, y1]` coordinates so Preview,
/// 100% Zoom Region, Undo/Redo, and Full-Res Export composite it in <1 ms without re-running ONNX.
#[derive(Clone, Debug)]
pub struct AiInpaintPatch {
    pub rect_norm: [f32; 4],
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Optional original alpha snapshot (lazily populated on first erase-back stroke)
    /// so post-apply mask erase-back supports both Subtract (restore original) and Add (restore erased).
    pub base_alpha: Option<Vec<u8>>,
    /// Cached lossless PNG Base64 payload to avoid re-encoding unchanged patches on every `export_state_json`.
    pub cached_png_b64: Option<String>,
    /// Cached lossless grayscale PNG Base64 for `base_alpha` to avoid re-encoding on every save.
    pub cached_base_alpha_b64: Option<String>,
    /// Crop settings active when this patch was synthesized, used to reproject cleanly if the user
    /// later crops, rotates, or flips the photo.
    pub source_crop: Option<pm_engine::crop::CropSettings>,
}

#[derive(Clone, Debug)]
enum RepairOp {
    Stroke(RepairStroke),
    AiPatches(Vec<AiInpaintPatch>),
}

#[cfg(feature = "wgpu-backend")]
impl RepairOp {
    fn bounds(&self, full: [u32; 2], crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>) -> ViewportRect {
        match self {
            Self::Stroke(stroke) => stroke.bounds(full),
            Self::AiPatches(patches) => patches.iter().fold(ViewportRect::default(), |rect, patch| {
                let rect_norm = patch_display_bounds_norm(patch, crop_ctx);
                let [x0, y0, x1, y1] = rect_norm;
                let [w, h] = full.map(|size| size as f32);
                rect.union(ViewportRect::from_bounds((x0 * w).floor() as u32, (y0 * h).floor() as u32,
                    (x1 * w).ceil() as u32, (y1 * h).ceil() as u32).clamp_to_canvas(full[0], full[1]))
            }),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RepairState {
    ops: Vec<RepairOp>,
    redo_ops: Vec<RepairOp>,
    revision: u64,
    /// Transient render-time source dimensions + active crop used to reproject `AiInpaintPatch`
    /// instances authored under an earlier crop/rotation/flip. Not serialized.
    render_crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
}

impl RepairState {
    pub fn reset(&mut self) {
        self.ops.clear();
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn is_active(&self) -> bool {
        !self.ops.is_empty()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Canonical digest of active repair ops, invariant across source resets and `importState`.
    pub fn content_digest(&self) -> [u8; 32] {
        use sha2::Digest;
        if self.ops.is_empty() {
            return [0u8; 32];
        }
        let mut h = sha2::Sha256::new();
        h.update((self.ops.len() as u64).to_le_bytes());
        for op in &self.ops {
            match op {
                RepairOp::Stroke(s) => {
                    h.update([1u8]);
                    if let Ok(bytes) = serde_json::to_vec(s) {
                        h.update((bytes.len() as u64).to_le_bytes());
                        h.update(&bytes);
                    }
                }
                RepairOp::AiPatches(patches) => {
                    h.update([2u8]);
                    h.update((patches.len() as u64).to_le_bytes());
                    for p in patches {
                        for c in p.rect_norm {
                            h.update(c.to_bits().to_le_bytes());
                        }
                        h.update(p.width.to_le_bytes());
                        h.update(p.height.to_le_bytes());
                        h.update((p.rgba.len() as u64).to_le_bytes());
                        h.update(&p.rgba);
                    }
                }
            }
        }
        h.finalize().into()
    }

    pub fn set_render_crop_context(
        &mut self,
        source_size: [u32; 2],
        crop: pm_engine::crop::CropSettings,
    ) {
        self.render_crop_ctx = Some((source_size, crop));
    }

    pub fn at_capacity(&self) -> bool {
        self.ops.len() >= MAX_REPAIR_STROKES
    }

    pub fn max_operations() -> usize {
        MAX_REPAIR_STROKES
    }

    pub fn ai_patch_op_count(&self) -> usize {
        self.ops
            .iter()
            .filter(|op| matches!(op, RepairOp::AiPatches(p) if !p.is_empty()))
            .count()
    }

    /// Clear only AI removal patch batches while preserving manual Spot/Patch/Stamp strokes.
    pub fn clear_ai_patches(&mut self) -> bool {
        let before = self.ops.len();
        self.ops.retain(|op| !matches!(op, RepairOp::AiPatches(_)));
        if self.ops.len() != before {
            self.redo_ops.clear();
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn count(&self) -> usize {
        self.ops.len()
    }

    pub fn can_undo(&self) -> bool {
        !self.ops.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_ops.is_empty()
    }

    pub fn undo_depth(&self) -> usize {
        self.ops.len()
    }

    pub fn redo_depth(&self) -> usize {
        self.redo_ops.len()
    }

    pub fn strokes(&self) -> Vec<RepairStroke> {
        self.ops
            .iter()
            .filter_map(|op| match op {
                RepairOp::Stroke(s) => Some(s.clone()),
                RepairOp::AiPatches(_) => None,
            })
            .collect()
    }

    /// Push a batch of AI inpaint patches as a single atomic undoable operation.
    pub fn push_ai_patches(&mut self, mut patches: Vec<AiInpaintPatch>) -> bool {
        if patches.is_empty() {
            return false;
        }
        for p in &mut patches {
            if p.cached_png_b64.is_none() {
                p.cached_png_b64 = encode_rgba_png_b64(p.width, p.height, &p.rgba);
            }
        }
        if self.ops.len() >= MAX_REPAIR_STROKES {
            self.ops.remove(0);
        }
        self.ops.push(RepairOp::AiPatches(patches));
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// True if any active repair op contains a non-empty batch of AI inpaint patches.
    pub fn has_recent_ai_patches(&self) -> bool {
        self.ops
            .iter()
            .rev()
            .any(|op| matches!(op, RepairOp::AiPatches(p) if !p.is_empty()))
    }

    /// Post-apply mask erase-back brush across ALL active AI inpaint patch batches
    /// (most recent first) so users can restore original pixels from any earlier AI erasure.
    /// Encoding of modified PNG payloads is deferred until `export_state_json()` so dragging
    /// stays smooth and non-stuttering.
    pub fn erase_back_last_ai_patch(
        &mut self,
        points: &[[f32; 2]],
        radius: f32,
        feather: f32,
        opacity: f32,
        restore: bool,
        canvas_w: u32,
        canvas_h: u32,
    ) -> bool {
        if points.is_empty() || !radius.is_finite() {
            return false;
        }
        let cw = canvas_w.max(1) as f32;
        let ch = canvas_h.max(1) as f32;
        let r_norm = radius.clamp(0.002, 0.35);
        let r_px = (r_norm * cw.min(ch)).max(1.0);
        let r_norm_x = r_px / cw;
        let r_norm_y = r_px / ch;
        let feather_c = feather.clamp(0.0, 1.0);
        let opacity_c = opacity.clamp(0.01, 1.0);
        let crop_ctx = self.render_crop_ctx;
        let mut modified = false;

        for op in self.ops.iter_mut().rev() {
            let RepairOp::AiPatches(patches) = op else {
                continue;
            };
            for patch in patches.iter_mut() {
                if patch.width == 0 || patch.height == 0 {
                    continue;
                }
                let mapped_points: Vec<[f32; 2]> = points
                    .iter()
                    .filter_map(|&p| map_current_to_patch_crop(p, patch.source_crop, crop_ctx))
                    .collect();
                if mapped_points.is_empty() {
                    continue;
                }
                let [nx0, ny0, nx1, ny1] = patch.rect_norm;
                let nw = (nx1 - nx0).max(1e-6);
                let nh = (ny1 - ny0).max(1e-6);

                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for p in &mapped_points {
                    min_x = min_x.min(p[0]);
                    min_y = min_y.min(p[1]);
                    max_x = max_x.max(p[0]);
                    max_y = max_y.max(p[1]);
                }
                if max_x + r_norm_x < nx0
                    || min_x - r_norm_x > nx1
                    || max_y + r_norm_y < ny0
                    || min_y - r_norm_y > ny1
                {
                    continue;
                }

                if patch.base_alpha.is_none() {
                    let mut orig = Vec::with_capacity((patch.width * patch.height) as usize);
                    for chunk in patch.rgba.chunks_exact(4) {
                        orig.push(chunk[3]);
                    }
                    patch.base_alpha = Some(orig);
                    patch.cached_base_alpha_b64 = None;
                }
                let base_alpha = patch.base_alpha.as_ref().unwrap();
                let pts_px: Vec<[f32; 2]> = mapped_points.iter().map(|p| [p[0] * cw, p[1] * ch]).collect();
                let pw = patch.width as usize;
                let ph = patch.height as usize;
                let mut patch_modified = false;

                for py in 0..ph {
                    let ny = ny0 + ((py as f32 + 0.5) / ph as f32) * nh;
                    if ny + r_norm_y < min_y || ny - r_norm_y > max_y {
                        continue;
                    }
                    let cy = ny * ch;
                    for px in 0..pw {
                        let nx = nx0 + ((px as f32 + 0.5) / pw as f32) * nw;
                        if nx + r_norm_x < min_x || nx - r_norm_x > max_x {
                            continue;
                        }
                        let w = stroke_alpha([nx * cw, cy], &pts_px, r_px, feather_c, opacity_c);
                        if w <= 1e-4 {
                            continue;
                        }
                        let idx = py * pw + px;
                        let cur = patch.rgba[idx * 4 + 3] as f32;
                        let target = if restore { base_alpha[idx] as f32 } else { 0.0 };
                        let next = (cur + (target - cur) * w).round().clamp(0.0, 255.0) as u8;
                        if next != patch.rgba[idx * 4 + 3] {
                            patch.rgba[idx * 4 + 3] = next;
                            patch_modified = true;
                            modified = true;
                        }
                    }
                }
                if patch_modified {
                    // Defer PNG re-encoding until serialization so interactive strokes stay snappy.
                    patch.cached_png_b64 = None;
                }
            }
        }

        if modified {
            self.revision = self.revision.wrapping_add(1);
        }
        modified
    }

    /// Add a repair stroke. If `source_offset` is `None` and a reference RGBA frame is available,
    /// resolves the optimal 48-candidate ring-border offset right away so it stays deterministic
    /// across Preview, Region, and Export.
    pub fn push_stroke(
        &mut self,
        mut stroke: RepairStroke,
        ref_rgba: Option<(&[u8], u32, u32)>,
    ) -> bool {
        if stroke.points.is_empty() || !stroke.radius.is_finite() {
            return false;
        }
        stroke.radius = stroke.radius.clamp(0.0001, 0.35);
        stroke.feather = stroke.feather.clamp(0.0, 1.0);
        stroke.opacity = stroke.opacity.clamp(0.01, 1.0);
        stroke
            .points
            .retain(|p| p[0].is_finite() && p[1].is_finite());
        if stroke.points.is_empty() {
            return false;
        }
        for p in &mut stroke.points {
            p[0] = p[0].clamp(0.0, 1.0);
            p[1] = p[1].clamp(0.0, 1.0);
        }
        if stroke.source_offset.is_none() {
            if let Some((rgba, w, h)) = ref_rgba {
                stroke.source_offset = Some(find_best_source_offset(rgba, w, h, &stroke));
            }
        }
        if self.ops.len() >= MAX_REPAIR_STROKES {
            self.ops.remove(0);
        }
        self.ops.push(RepairOp::Stroke(stroke));
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn undo(&mut self) -> bool {
        if let Some(last) = self.ops.pop() {
            self.redo_ops.push(last);
            self.revision = self.revision.wrapping_add(1);
            return true;
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_ops.pop() {
            self.ops.push(next);
            self.revision = self.revision.wrapping_add(1);
            return true;
        }
        false
    }

    pub fn clear(&mut self) -> bool {
        if self.ops.is_empty() {
            return false;
        }
        self.ops.clear();
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Export all repair operations (manual strokes + AI inpaint patches in chronological order)
    /// as compact JSON (`version: 2`, lossless PNG-compressed patches) for `.pmproj` persistence.
    pub fn export_state_json(&self) -> Option<String> {
        if self.ops.is_empty() {
            return None;
        }
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct SavedAiPatch {
            rect_norm: [f32; 4],
            width: u32,
            height: u32,
            png_b64: String,
            #[serde(skip_serializing_if = "Option::is_none")]
            base_alpha_b64: Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            source_crop: Option<pm_engine::crop::CropSettings>,
        }
        #[derive(Serialize)]
        #[serde(tag = "kind", rename_all = "camelCase")]
        enum SavedOp<'a> {
            Stroke { stroke: &'a RepairStroke },
            AiPatches { patches: Vec<SavedAiPatch> },
        }
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Saved<'a> {
            version: u32,
            ops: Vec<SavedOp<'a>>,
        }

        let mut ops = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            match op {
                RepairOp::Stroke(stroke) => ops.push(SavedOp::Stroke { stroke }),
                RepairOp::AiPatches(patches) => {
                    let mut saved = Vec::with_capacity(patches.len());
                    for p in patches {
                        let png_b64 = p
                            .cached_png_b64
                            .clone()
                            .or_else(|| encode_rgba_png_b64(p.width, p.height, &p.rgba));
                        if let Some(png_b64) = png_b64 {
                            let base_alpha_b64 = p
                                .cached_base_alpha_b64
                                .clone()
                                .or_else(|| {
                                    p.base_alpha
                                        .as_deref()
                                        .and_then(|ba| encode_gray_png_b64(p.width, p.height, ba))
                                });
                            saved.push(SavedAiPatch {
                                rect_norm: p.rect_norm,
                                width: p.width,
                                height: p.height,
                                png_b64,
                                base_alpha_b64,
                                source_crop: p.source_crop,
                            });
                        }
                    }
                    if !saved.is_empty() {
                        ops.push(SavedOp::AiPatches { patches: saved });
                    }
                }
            }
        }
        if ops.is_empty() {
            return None;
        }
        serde_json::to_string(&Saved { version: 2, ops }).ok()
    }

    /// Restore repair operations from compact JSON (supports both v2 chronological ops and v1 strokes).
    /// Validates the serialized payload completely before mutating the current repair state so
    /// corrupted or unsupported states never degrade silently to empty.
    pub fn import_state_json(&mut self, json: Option<&str>) -> anyhow::Result<()> {
        let Some(raw) = json.map(str::trim).filter(|s| !s.is_empty()) else {
            self.reset();
            return Ok(());
        };
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct SavedAiPatch {
            rect_norm: [f32; 4],
            width: u32,
            height: u32,
            png_b64: String,
            #[serde(default)]
            base_alpha_b64: Option<String>,
            #[serde(default)]
            source_crop: Option<pm_engine::crop::CropSettings>,
        }
        #[derive(Deserialize)]
        #[serde(tag = "kind", rename_all = "camelCase")]
        enum SavedOp {
            Stroke { stroke: RepairStroke },
            AiPatches { patches: Vec<SavedAiPatch> },
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Saved {
            #[serde(default)]
            version: Option<u32>,
            #[serde(default)]
            ops: Option<Vec<SavedOp>>,
            #[serde(default)]
            strokes: Option<Vec<RepairStroke>>,
        }
        let mut staged = RepairState::default();
        let value: serde_json::Value = serde_json::from_str(raw)?;
        if value.is_array() {
            let strokes: Vec<RepairStroke> = serde_json::from_value(value)?;
            for stroke in strokes.into_iter().take(MAX_REPAIR_STROKES) {
                staged.push_stroke(stroke, None);
            }
        } else if value.is_object() {
            let saved: Saved = serde_json::from_value(value)?;
            if let Some(version) = saved.version {
                anyhow::ensure!(
                    version == 1 || version == 2,
                    "unsupported repair saved-state version: {version}"
                );
            }
            if let Some(ops) = saved.ops {
                for op in ops.into_iter().take(MAX_REPAIR_STROKES) {
                    match op {
                        SavedOp::Stroke { stroke } => {
                            staged.push_stroke(stroke, None);
                        }
                        SavedOp::AiPatches { patches } => {
                            let mut decoded = Vec::with_capacity(patches.len());
                            for p in patches {
                                let (w, h, rgba) = decode_rgba_png_b64(&p.png_b64)
                                    .ok_or_else(|| anyhow::anyhow!("corrupted repair AI patch PNG data"))?;
                                anyhow::ensure!(
                                    w == p.width && h == p.height,
                                    "repair AI patch dimension mismatch"
                                );
                                let base_alpha = p
                                    .base_alpha_b64
                                    .as_deref()
                                    .and_then(decode_gray_png_b64)
                                    .filter(|(bw, bh, _)| *bw == w && *bh == h)
                                    .map(|(_, _, g)| g);
                                decoded.push(AiInpaintPatch {
                                    rect_norm: p.rect_norm,
                                    width: w,
                                    height: h,
                                    rgba,
                                    base_alpha,
                                    cached_png_b64: Some(p.png_b64),
                                    cached_base_alpha_b64: p.base_alpha_b64,
                                    source_crop: p.source_crop,
                                });
                            }
                            staged.push_ai_patches(decoded);
                        }
                    }
                }
            } else if let Some(strokes) = saved.strokes {
                for stroke in strokes.into_iter().take(MAX_REPAIR_STROKES) {
                    staged.push_stroke(stroke, None);
                }
            } else {
                anyhow::bail!("invalid repair saved state: missing ops or strokes");
            }
        } else {
            anyhow::bail!("invalid repair saved state payload");
        }
        self.ops = staged.ops;
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    /// Compute asymmetric pixel padding `(pad_left, pad_top, pad_right, pad_bottom)` required
    /// when rendering a 100% region tile `[origin_x..origin_x+w, origin_y..origin_y+h]` so
    /// repair/clone strokes overlapping the tile can sample their source pixels across tile
    /// boundaries without edge clamping artifacts.
    pub fn padding_for_region(
        &self,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        full_w: u32,
        full_h: u32,
    ) -> (u32, u32, u32, u32) {
        if self.ops.is_empty() || width == 0 || height == 0 || full_w == 0 || full_h == 0 {
            return (0, 0, 0, 0);
        }
        let output = ViewportRect::new(origin_x, origin_y, width, height);
        let needed = self.region_reads(output, [full_w, full_h]).into_iter().flatten()
            .fold(output, ViewportRect::union);
        (output.x - needed.x, output.y - needed.y,
            needed.right() - output.right(), needed.bottom() - output.bottom())
    }

    fn region_reads(&self, output: ViewportRect, full: [u32; 2]) -> Vec<[ViewportRect; 2]> {
        let mut reads = vec![[ViewportRect::default(); 2]; self.ops.len()];
        // Walk backwards so a later clone's source is itself an output required of earlier strokes.
        for (index, op) in self.ops.iter().enumerate().rev() {
            let RepairOp::Stroke(stroke) = op else { continue };
            let bounds = stroke.bounds(full);
            let overlap = reads[index + 1..].iter().flatten().fold(bounds.intersect(output),
                |area, read| area.union(bounds.intersect(*read)));
            if overlap.is_empty() { continue; }
            let dest = if stroke.mode == RepairMode::Stamp { overlap } else { bounds };
            reads[index] = stroke.reads(dest, full);
        }
        reads
    }

    /// Apply all repair operations sequentially in-place to a full RGBA8 image.
    pub fn apply_full(&mut self, rgba: &mut [u8], width: u32, height: u32) {
        if self.ops.is_empty() || width < 2 || height < 2 {
            return;
        }
        self.apply_region(rgba, width, height, 0, 0, width, height);
    }

    /// Apply all repair operations sequentially to a region `[origin_x..origin_x+w, origin_y..origin_y+h]`
    /// inside a frame of full dimensions `(full_w, full_h)`.
    pub fn apply_region(
        &mut self,
        rgba: &mut [u8],
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
    ) {
        self.apply_ops(rgba, ViewportRect::new(origin_x, origin_y, width, height), [full_w, full_h], true);
    }

    pub(crate) fn apply_for_histogram(&mut self, rgba: &mut [u8], w: u32, h: u32) {
        // Mip-3 source matching must not change the saved stroke or a later full-size export.
        self.apply_ops(rgba, ViewportRect::new(0, 0, w, h), [w, h], false);
    }

    fn apply_ops(&mut self, rgba: &mut [u8], region: ViewportRect, [full_w, full_h]: [u32; 2], persist: bool) {
        let ViewportRect { x: origin_x, y: origin_y, width, height } = region;
        if region.is_empty() || full_w < 2 || full_h < 2 { return; }
        let crop_ctx = self.render_crop_ctx;
        for op in &mut self.ops {
            match op {
                RepairOp::Stroke(stroke) => {
                    let offset = match stroke.source_offset {
                        Some(offset) => offset,
                        None if width == full_w && height == full_h && origin_x == 0 && origin_y == 0 => {
                            let offset = find_best_source_offset(rgba, width, height, stroke);
                            if persist { stroke.source_offset = Some(offset); }
                            offset
                        }
                        None => [2.4 * stroke.radius, 0.0],
                    };
                    apply_single_stroke(rgba, region, [full_w, full_h], stroke, offset);
                }
                RepairOp::AiPatches(patches) => {
                    for patch in patches.iter() {
                        apply_ai_patch_region_with_crop(
                            rgba, width, height, origin_x, origin_y, full_w, full_h, patch, crop_ctx,
                        );
                    }
                }
            }
        }
    }
}

fn map_current_to_patch_crop(
    uv: [f32; 2],
    patch_crop: Option<pm_engine::crop::CropSettings>,
    crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
) -> Option<[f32; 2]> {
    let (Some(old_crop), Some((src_size, cur_crop))) = (patch_crop, crop_ctx) else {
        return Some(uv);
    };
    if old_crop == cur_crop {
        return Some(uv);
    }
    let size = pm_engine::crop::SourceSize {
        width: src_size[0].max(1),
        height: src_size[1].max(1),
    };
    let cur_frame = cur_crop.frame(size).ok()?;
    let old_frame = old_crop.frame(size).ok()?;
    let src_pt = cur_frame.output_to_source([uv[0] as f64, uv[1] as f64]);
    let old_uv = old_frame.source_to_output(src_pt);
    Some([old_uv[0] as f32, old_uv[1] as f32])
}

fn patch_display_bounds_norm(
    patch: &AiInpaintPatch,
    crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
) -> [f32; 4] {
    let (Some(old_crop), Some((src_size, cur_crop))) = (patch.source_crop, crop_ctx) else {
        return patch.rect_norm;
    };
    if old_crop == cur_crop {
        return patch.rect_norm;
    }
    let size = pm_engine::crop::SourceSize {
        width: src_size[0].max(1),
        height: src_size[1].max(1),
    };
    let (Ok(old_frame), Ok(cur_frame)) = (old_crop.frame(size), cur_crop.frame(size)) else {
        return patch.rect_norm;
    };
    let [nx0, ny0, nx1, ny1] = patch.rect_norm;
    let corners = [
        [nx0 as f64, ny0 as f64],
        [nx1 as f64, ny0 as f64],
        [nx0 as f64, ny1 as f64],
        [nx1 as f64, ny1 as f64],
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for c in corners {
        let src_pt = old_frame.output_to_source(c);
        let cur_uv = cur_frame.source_to_output(src_pt);
        min_x = min_x.min(cur_uv[0] as f32);
        min_y = min_y.min(cur_uv[1] as f32);
        max_x = max_x.max(cur_uv[0] as f32);
        max_y = max_y.max(cur_uv[1] as f32);
    }
    [
        min_x.clamp(0.0, 1.0),
        min_y.clamp(0.0, 1.0),
        max_x.clamp(0.0, 1.0),
        max_y.clamp(0.0, 1.0),
    ]
}

fn apply_ai_patch_region_with_crop(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    origin_x: u32,
    origin_y: u32,
    full_w: u32,
    full_h: u32,
    patch: &AiInpaintPatch,
    crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
) {
    let reproject = match (patch.source_crop, crop_ctx) {
        (Some(old_crop), Some((src_size, cur_crop))) if old_crop != cur_crop => {
            let size = pm_engine::crop::SourceSize {
                width: src_size[0].max(1),
                height: src_size[1].max(1),
            };
            match (cur_crop.frame(size), old_crop.frame(size)) {
                (Ok(cf), Ok(of)) => Some((cf, of)),
                _ => None,
            }
        }
        _ => None,
    };
    let Some((cur_frame, old_frame)) = reproject else {
        apply_ai_patch_region(rgba, width, height, origin_x, origin_y, full_w, full_h, patch);
        return;
    };
    if patch.width == 0
        || patch.height == 0
        || patch.rgba.len() < (patch.width * patch.height * 4) as usize
    {
        return;
    }
    let [bx0, by0, bx1, by1] = patch_display_bounds_norm(patch, crop_ctx);
    let dx0 = (bx0 * full_w as f32).floor() as i64;
    let dy0 = (by0 * full_h as f32).floor() as i64;
    let dx1 = (bx1 * full_w as f32).ceil() as i64;
    let dy1 = (by1 * full_h as f32).ceil() as i64;
    let rx0 = origin_x as i64;
    let ry0 = origin_y as i64;
    let ix0 = dx0.max(rx0);
    let iy0 = dy0.max(ry0);
    let ix1 = dx1.min(rx0 + width as i64);
    let iy1 = dy1.min(ry0 + height as i64);
    if ix0 >= ix1 || iy0 >= iy1 {
        return;
    }
    let [nx0, ny0, nx1, ny1] = patch.rect_norm;
    let nw = (nx1 - nx0).max(1e-6);
    let nh = (ny1 - ny0).max(1e-6);
    let pw = patch.width as usize;
    let ph = patch.height as usize;
    let pw_f = patch.width as f32;
    let ph_f = patch.height as f32;
    let inv_fw = 1.0 / full_w.max(1) as f64;
    let inv_fh = 1.0 / full_h.max(1) as f64;
    for gy in iy0..iy1 {
        let ly = (gy - ry0) as usize;
        let v = (gy as f64 + 0.5) * inv_fh;
        for gx in ix0..ix1 {
            let u = (gx as f64 + 0.5) * inv_fw;
            let src_pt = cur_frame.output_to_source([u, v]);
            let old_uv = old_frame.source_to_output(src_pt);
            let ou = old_uv[0] as f32;
            let ov = old_uv[1] as f32;
            if ou < nx0 || ou > nx1 || ov < ny0 || ov > ny1 {
                continue;
            }
            let fx = (((ou - nx0) / nw) * pw_f - 0.5).clamp(0.0, (pw - 1) as f32);
            let fy = (((ov - ny0) / nh) * ph_f - 0.5).clamp(0.0, (ph - 1) as f32);
            let px0 = fx.floor() as usize;
            let py0 = fy.floor() as usize;
            let px1 = (px0 + 1).min(pw - 1);
            let py1 = (py0 + 1).min(ph - 1);
            let tx = fx - px0 as f32;
            let ty = fy - py0 as f32;
            let itx = 1.0 - tx;
            let ity = 1.0 - ty;
            let i00 = (py0 * pw + px0) * 4;
            let i10 = (py0 * pw + px1) * 4;
            let i01 = (py1 * pw + px0) * 4;
            let i11 = (py1 * pw + px1) * 4;
            let alpha = ((patch.rgba[i00 + 3] as f32 * itx + patch.rgba[i10 + 3] as f32 * tx) * ity
                + (patch.rgba[i01 + 3] as f32 * itx + patch.rgba[i11 + 3] as f32 * tx) * ty)
                / 255.0;
            if alpha <= 1e-4 {
                continue;
            }
            let lx = (gx - rx0) as usize;
            let di = (ly * width as usize + lx) * 4;
            let inv = 1.0 - alpha;
            for c in 0..3 {
                let top = patch.rgba[i00 + c] as f32 * itx + patch.rgba[i10 + c] as f32 * tx;
                let bot = patch.rgba[i01 + c] as f32 * itx + patch.rgba[i11 + c] as f32 * tx;
                let pv = top * ity + bot * ty;
                rgba[di + c] = (rgba[di + c] as f32 * inv + pv * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn apply_ai_patch_region(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    origin_x: u32,
    origin_y: u32,
    full_w: u32,
    full_h: u32,
    patch: &AiInpaintPatch,
) {
    if patch.width == 0 || patch.height == 0 || patch.rgba.len() < (patch.width * patch.height * 4) as usize {
        return;
    }
    let [nx0, ny0, nx1, ny1] = patch.rect_norm;
    let dx0 = (nx0 * full_w as f32).floor() as i64;
    let dy0 = (ny0 * full_h as f32).floor() as i64;
    let dx1 = (nx1 * full_w as f32).ceil() as i64;
    let dy1 = (ny1 * full_h as f32).ceil() as i64;
    // Rounded destination bounds are for clipping only. Scaling to those bounds
    // changes the sampling grid inside an unchanged patch when feather adds padding.
    let x0 = nx0 * full_w as f32;
    let y0 = ny0 * full_h as f32;
    let dw = (nx1 * full_w as f32 - x0).max(f32::EPSILON);
    let dh = (ny1 * full_h as f32 - y0).max(f32::EPSILON);

    let rx0 = origin_x as i64;
    let ry0 = origin_y as i64;
    let rx1 = rx0 + width as i64;
    let ry1 = ry0 + height as i64;

    let ix0 = dx0.max(rx0);
    let iy0 = dy0.max(ry0);
    let ix1 = dx1.min(rx1);
    let iy1 = dy1.min(ry1);
    if ix0 >= ix1 || iy0 >= iy1 {
        return;
    }

    let pw = patch.width as usize;
    let ph = patch.height as usize;
    let pw_f = patch.width as f32;
    let ph_f = patch.height as f32;

    for gy in iy0..iy1 {
        let ly = (gy - ry0) as usize;
        let fy = ((gy as f32 + 0.5 - y0) * ph_f / dh - 0.5).clamp(0.0, (ph - 1) as f32);
        let py0 = fy.floor() as usize;
        let py1 = (py0 + 1).min(ph - 1);
        let ty = fy - py0 as f32;
        let ity = 1.0 - ty;
        for gx in ix0..ix1 {
            let lx = (gx - rx0) as usize;
            let fx = ((gx as f32 + 0.5 - x0) * pw_f / dw - 0.5).clamp(0.0, (pw - 1) as f32);
            let px0 = fx.floor() as usize;
            let px1 = (px0 + 1).min(pw - 1);
            let tx = fx - px0 as f32;
            let itx = 1.0 - tx;

            let i00 = (py0 * pw + px0) * 4;
            let i10 = (py0 * pw + px1) * 4;
            let i01 = (py1 * pw + px0) * 4;
            let i11 = (py1 * pw + px1) * 4;

            let a00 = patch.rgba[i00 + 3] as f32;
            let a10 = patch.rgba[i10 + 3] as f32;
            let a01 = patch.rgba[i01 + 3] as f32;
            let a11 = patch.rgba[i11 + 3] as f32;
            let alpha = ((a00 * itx + a10 * tx) * ity + (a01 * itx + a11 * tx) * ty) / 255.0;
            if alpha <= 1e-4 {
                continue;
            }
            let di = (ly * width as usize + lx) * 4;
            let inv = 1.0 - alpha;
            for c in 0..3 {
                let top = patch.rgba[i00 + c] as f32 * itx + patch.rgba[i10 + c] as f32 * tx;
                let bot = patch.rgba[i01 + c] as f32 * itx + patch.rgba[i11 + c] as f32 * tx;
                let pv = top * ity + bot * ty;
                rgba[di + c] = (rgba[di + c] as f32 * inv + pv * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// 48-candidate deterministic ring-border MSE auto-source finder (ported from `remove.h::source_scores`).
pub fn find_best_source_offset(rgba: &[u8], w: u32, h: u32, stroke: &RepairStroke) -> [f32; 2] {
    find_best_source_offset_with(w, h, stroke, |x, y| Ok(sample_rgb_f32(rgba, w as usize, h as usize, x, y)))
        .expect("validated in-memory repair samples")
}

pub(crate) fn find_best_source_offset_with(w: u32, h: u32, stroke: &RepairStroke,
    mut sample: impl FnMut(f32, f32) -> anyhow::Result<[f32; 3]>) -> anyhow::Result<[f32; 2]> {
    let wf = w as f32;
    let hf = h as f32;
    let min_dim = wf.min(hf);
    let r = (stroke.radius * min_dim).max(2.0);

    // Centroid of stroke points
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    for p in &stroke.points {
        cx += p[0] * wf;
        cy += p[1] * hf;
    }
    cx /= stroke.points.len().max(1) as f32;
    cy /= stroke.points.len().max(1) as f32;

    // Also measure stroke half-span so elongated strokes search beyond their own mask
    let mut max_span = r;
    for p in &stroke.points {
        let d = (p[0] * wf - cx).hypot(p[1] * hf - cy) + r;
        if d > max_span {
            max_span = d;
        }
    }
    let search_r = max_span.min(min_dim * 0.22);

    // Precompute polyline points in pixel space first for contour ring sampling + overlap rejection.
    let stroke_px: Vec<[f32; 2]> = stroke
        .points
        .iter()
        .map(|p| [p[0] * wf, p[1] * hf])
        .collect();

    // Sample border pixels along the dilated polyline contour (falls back cleanly to radial rings for spots).
    const ANGLES: usize = 16;
    const RING_ANGLES: usize = 20;
    let inner_radii = [0.25 * r, 0.65 * r];

    let mut target_ring = Vec::with_capacity(RING_ANGLES * 3);
    let mut target_luma_sum = 0.0f32;
    let linear_luma = |c: [f32; 3]| -> f32 { 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] };
    if stroke_px.len() > 1 {
        let anchors = 8usize.min(stroke_px.len());
        let contour_radii = [1.18 * r, 1.48 * r];
        for i in 0..anchors {
            let idx = (i * (stroke_px.len() - 1)) / (anchors - 1).max(1);
            let [ax, ay] = stroke_px[idx];
            for &rr in &contour_radii {
                for a in 0..8 {
                    let ang = (a as f32) * std::f32::consts::TAU / 8.0;
                    let sx = ax + ang.cos() * rr;
                    let sy = ay + ang.sin() * rr;
                    if dist_to_polyline(sx, sy, &stroke_px) < r * 1.06 {
                        continue;
                    }
                    let ox = sx - cx;
                    let oy = sy - cy;
                    let c = sample(cx + ox, cy + oy)?;
                    target_luma_sum += linear_luma(c);
                    target_ring.push((ox, oy, c));
                }
            }
        }
    }
    if target_ring.is_empty() {
        let ring_radii = [1.08 * search_r, 1.38 * search_r];
        for &rr in &ring_radii {
            for a in 0..RING_ANGLES {
                let ang = (a as f32) * std::f32::consts::TAU / RING_ANGLES as f32;
                let ox = ang.cos() * rr;
                let oy = ang.sin() * rr;
                let c = sample(cx + ox, cy + oy)?;
                target_luma_sum += linear_luma(c);
                target_ring.push((ox, oy, c));
            }
        }
    }
    let target_mean = target_luma_sum / target_ring.len().max(1) as f32;

    let mut best_score = f32::INFINITY;
    let mut best_dx = (2.4 * search_r).min(wf * 0.25);
    let mut best_dy = 0.0f32;
    let g_step = (r * 0.18).clamp(1.0, 4.0);

    let mut eval_candidate = |dx: f32, dy: f32, min_clear: f32| -> anyhow::Result<Option<f32>> {
        let sx = cx + dx;
        let sy = cy + dy;
        if sx - r * 1.1 < 1.0
            || sy - r * 1.1 < 1.0
            || sx + r * 1.1 >= wf - 1.0
            || sy + r * 1.1 >= hf - 1.0
            || dist_to_polyline(sx, sy, &stroke_px) < min_clear
        {
            return Ok(None);
        }
        let mut ring_pairs = Vec::with_capacity(target_ring.len());
        let mut cand_luma_sum = 0.0f32;
        for &(ox, oy, tc) in &target_ring {
            let sc = sample(sx + ox, sy + oy)?;
            cand_luma_sum += linear_luma(sc);
            ring_pairs.push((tc, sc));
        }
        let cand_mean = cand_luma_sum / ring_pairs.len().max(1) as f32;
        let luma_shift = target_mean - cand_mean;
        let mut err = 0.0f32;
        for (tc, sc) in ring_pairs {
            let d0 = (tc[0] - linear_luma(tc)) - (sc[0] - linear_luma(sc));
            let d1 = (tc[1] - linear_luma(tc)) - (sc[1] - linear_luma(sc));
            let d2 = (tc[2] - linear_luma(tc)) - (sc[2] - linear_luma(sc));
            let dl_pair = (linear_luma(tc) - (linear_luma(sc) + luma_shift)) * 0.5;
            err += d0 * d0 + d1 * d1 + d2 * d2 + dl_pair * dl_pair;
        }
        let mut inner_pen = 0.0f32;
        let mut grad_pen = 0.0f32;
        for &ir in &inner_radii {
            for b in 0..12 {
                let bang = (b as f32) * std::f32::consts::TAU / 12.0;
                let px = sx + bang.cos() * ir;
                let py = sy + bang.sin() * ir;
                let sc = sample(px, py)?;
                let dl = linear_luma(sc) - cand_mean;
                inner_pen += dl * dl;
                let sc_x = sample(px + g_step, py)?;
                let sc_y = sample(px, py + g_step)?;
                let gx = linear_luma(sc_x) - linear_luma(sc);
                let gy = linear_luma(sc_y) - linear_luma(sc);
                grad_pen += gx * gx + gy * gy;
            }
        }
        let exposure_pen = luma_shift * luma_shift * 0.25;
        Ok(Some(err + inner_pen * 0.5 + grad_pen * 0.85 + exposure_pen))
    };

    let mut candidate_dists = Vec::with_capacity(6);
    if stroke_px.len() > 1 && max_span > r * 1.8 {
        candidate_dists.extend_from_slice(&[2.1 * r, 2.8 * r, 3.6 * r]);
    }
    for dm in [2.2f32, 3.0, 4.0] {
        candidate_dists.push(dm * search_r);
    }
    // Prefer zero self-overlap (center clearance >= 2.05 * r); fall back to 1.45 * r on small canvases.
    for min_clear in [r * 2.05, r * 1.45] {
        for &dist in &candidate_dists {
            for a in 0..ANGLES {
                let ang = (a as f32) * std::f32::consts::TAU / ANGLES as f32;
                let dx = ang.cos() * dist;
                let dy = ang.sin() * dist;
                if let Some(score) = eval_candidate(dx, dy, min_clear)? {
                    if score < best_score {
                        best_score = score;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }
        if best_score.is_finite() {
            // Fine 2D sub-grid refinement using the identical objective and clearance constraint.
            let fine_step = (r * 0.35).clamp(2.0, 12.0);
            for oy in -2..=2 {
                for ox in -2..=2 {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let dx = best_dx + ox as f32 * fine_step;
                    let dy = best_dy + oy as f32 * fine_step;
                    if let Some(score) = eval_candidate(dx, dy, min_clear)? {
                        if score < best_score {
                            best_score = score;
                            best_dx = dx;
                            best_dy = dy;
                        }
                    }
                }
            }
            break;
        }
    }

    // Clamp fallback inside image if near corner
    if !best_score.is_finite() {
        best_dx = if cx > wf * 0.5 { -2.2 * r } else { 2.2 * r };
        best_dy = if cy > hf * 0.5 { -1.2 * r } else { 1.2 * r };
    }
    Ok([best_dx / wf, best_dy / hf])
}

fn apply_single_stroke(
    rgba: &mut [u8],
    region: ViewportRect,
    full: [u32; 2],
    stroke: &RepairStroke,
    [off_u, off_v]: [f32; 2],
) {
    let bounds = stroke.bounds(full).intersect(region);
    if bounds.is_empty() { return; }
    let w = region.width as usize;
    let h = region.height as usize;
    let [fw, fh] = full.map(|size| size as f32);
    let r = (stroke.radius * fw.min(fh)).max(1.5);
    let dx = off_u * fw;
    let dy = off_v * fh;
    let pts: Vec<[f32; 2]> = stroke.points.iter().map(|p| [p[0] * fw, p[1] * fh]).collect();
    let heal_mode = stroke.mode != RepairMode::Stamp;
    let bx0 = (bounds.x - region.x) as usize;
    let by0 = (bounds.y - region.y) as usize;
    let rw = bounds.width as usize;
    let rh = bounds.height as usize;

    let mut alpha = vec![0.0f32; rw * rh];
    let mut sampled = vec![[0.0f32; 3]; rw * rh];
    let mut dest_orig = vec![[0.0f32; 3]; rw * rh];

    for ly in 0..rh {
        let py = (bounds.y + ly as u32) as f32 + 0.5;
        for lx in 0..rw {
            let px = (bounds.x + lx as u32) as f32 + 0.5;
            let idx = ly * rw + lx;
            alpha[idx] = stroke_alpha([px, py], &pts, r, stroke.feather, stroke.opacity);
            let off = ((by0 + ly) * w + (bx0 + lx)) * 4;
            dest_orig[idx] = [
                rgba[off] as f32 / 255.0,
                rgba[off + 1] as f32 / 255.0,
                rgba[off + 2] as f32 / 255.0,
            ];
            sampled[idx] = sample_rgb_f32(rgba, w, h, px + dx - region.x as f32, py + dy - region.y as f32);
        }
    }

    if !heal_mode {
        // Multi-mode clone stamp blending
        for ly in 0..rh {
            for lx in 0..rw {
                let idx = ly * rw + lx;
                let a = alpha[idx];
                if a <= 1e-4 {
                    continue;
                }
                let src = sampled[idx];
                let dst = dest_orig[idx];
                let blended = clone_blend(src, dst, stroke.blend_mode);
                let out_off = ((by0 + ly) * w + (bx0 + lx)) * 4;
                for c in 0..3 {
                    let v = dst[c] + (blended[c] - dst[c]) * a;
                    rgba[out_off + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        return;
    }

    // Seamless Poisson Healing (Spot / Patch):
    // Solve Laplace's equation Delta(C) = 0 on the masked interior with exact Dirichlet boundary
    // C = (dest - sampled) on the surrounding ring (Membrane Interpolation / Poisson Cloning).
    // Preserves 100% of high-frequency source texture with zero halo across sharp lighting gradients.
    let (ds, gw, gh, c_field) =
        poisson::solve_harmonic_correction(rw, rh, &alpha, &dest_orig, &sampled, r);

    for ly in 0..rh {
        let fy = (ly as f32 + 0.5) / ds as f32 - 0.5;
        for lx in 0..rw {
            let idx = ly * rw + lx;
            let a = alpha[idx];
            if a <= 1e-4 {
                continue;
            }
            let corr = if ds == 1 {
                c_field[ly * gw + lx]
            } else {
                let fx = (lx as f32 + 0.5) / ds as f32 - 0.5;
                poisson::sample_rgb3_bilinear(&c_field, gw, gh, fx, fy)
            };
            let rep = [
                (sampled[idx][0] + corr[0]).clamp(0.0, 1.0),
                (sampled[idx][1] + corr[1]).clamp(0.0, 1.0),
                (sampled[idx][2] + corr[2]).clamp(0.0, 1.0),
            ];
            let dst = dest_orig[idx];
            let out_off = ((by0 + ly) * w + (bx0 + lx)) * 4;
            for c in 0..3 {
                let v = dst[c] + (rep[c] - dst[c]) * a;
                rgba[out_off + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

#[inline]
fn clone_blend(src: [f32; 3], dst: [f32; 3], mode: CloneBlendMode) -> [f32; 3] {
    match mode {
        CloneBlendMode::Normal => src,
        CloneBlendMode::Multiply => [src[0] * dst[0], src[1] * dst[1], src[2] * dst[2]],
        CloneBlendMode::Screen => [
            1.0 - (1.0 - src[0]) * (1.0 - dst[0]),
            1.0 - (1.0 - src[1]) * (1.0 - dst[1]),
            1.0 - (1.0 - src[2]) * (1.0 - dst[2]),
        ],
        CloneBlendMode::Darken => [
            src[0].min(dst[0]),
            src[1].min(dst[1]),
            src[2].min(dst[2]),
        ],
        CloneBlendMode::Lighten => [
            src[0].max(dst[0]),
            src[1].max(dst[1]),
            src[2].max(dst[2]),
        ],
    }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The nearest segment gives maximum coverage for the whole stroke, even at
/// self-intersections. Only separate operations blend on top of prior output.
#[inline]
fn stroke_alpha([x, y]: [f32; 2], points: &[[f32; 2]], radius: f32, feather: f32, opacity: f32) -> f32 {
    let d = dist_to_polyline(x, y, points);
    if d >= radius {
        0.0
    } else if feather <= 1e-4 {
        opacity
    } else {
        let inner = radius * (1.0 - feather * 0.85);
        (1.0 - smoothstep(inner, radius, d)) * opacity
    }
}

#[inline]
fn dist_to_polyline(px: f32, py: f32, pts: &[[f32; 2]]) -> f32 {
    if pts.len() == 1 {
        return (px - pts[0][0]).hypot(py - pts[0][1]);
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        let [ax, ay] = seg[0];
        let [bx, by] = seg[1];
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let d = if len2 < 1e-6 {
            (px - ax).hypot(py - ay)
        } else {
            let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
            (px - (ax + t * abx)).hypot(py - (ay + t * aby))
        };
        if d < best {
            best = d;
        }
    }
    best
}

#[inline]
fn sample_rgb_f32(rgba: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let sx = (x - 0.5).clamp(0.0, (w - 1) as f32);
    let sy = (y - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;
    let o00 = (y0 * w + x0) * 4;
    let o10 = (y0 * w + x1) * 4;
    let o01 = (y1 * w + x0) * 4;
    let o11 = (y1 * w + x1) * 4;
    let inv = 1.0 / 255.0;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = rgba[o00 + c] as f32 + (rgba[o10 + c] as f32 - rgba[o00 + c] as f32) * tx;
        let bot = rgba[o01 + c] as f32 + (rgba[o11 + c] as f32 - rgba[o01 + c] as f32) * tx;
        out[c] = (top + (bot - top) * ty) * inv;
    }
    out
}

mod codec;
#[cfg(feature = "wgpu-backend")]
pub(crate) mod bounded;
mod poisson;
use codec::{
    decode_gray_png_b64, decode_rgba_png_b64, encode_gray_png_b64, encode_rgba_png_b64,
};

#[cfg(test)]
mod tests;
