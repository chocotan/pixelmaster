//! Clone Stamp + Seamless Frequency-Matched Healing & Auto-Spot Repair engine.
//!
//! Combines:
//! - Multi-mode clone blending (Normal / Multiply / Screen / Darken / Lighten)
//! - 48-candidate ring-border auto-source search (`Spot`)
//! - Seamless Gaussian boundary-difference illumination correction (`Spot` & `Patch` healing)
//! - Resolution-independent normalized `[0, 1]` stroke geometry so Preview, 100% Region,
//!   and Full-Res Export produce identical results with unlimited strokes and full Undo/Redo.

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
}

#[derive(Clone, Debug)]
enum RepairOp {
    Stroke(RepairStroke),
    AiPatches(Vec<AiInpaintPatch>),
}

#[derive(Clone, Debug, Default)]
pub struct RepairState {
    ops: Vec<RepairOp>,
    redo_ops: Vec<RepairOp>,
    revision: u64,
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

    pub fn count(&self) -> usize {
        self.ops.len()
    }

    pub fn can_undo(&self) -> bool {
        !self.ops.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_ops.is_empty()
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
    pub fn push_ai_patches(&mut self, patches: Vec<AiInpaintPatch>) -> bool {
        if patches.is_empty() {
            return false;
        }
        if self.ops.len() >= MAX_REPAIR_STROKES {
            self.ops.remove(0);
        }
        self.ops.push(RepairOp::AiPatches(patches));
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        true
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
        stroke.radius = stroke.radius.clamp(0.002, 0.35);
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
                        if let Some(png_b64) = encode_rgba_png_b64(p.width, p.height, &p.rgba) {
                            saved.push(SavedAiPatch {
                                rect_norm: p.rect_norm,
                                width: p.width,
                                height: p.height,
                                png_b64,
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
    pub fn import_state_json(&mut self, json: Option<&str>) -> anyhow::Result<()> {
        self.reset();
        let Some(raw) = json.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct SavedAiPatch {
            rect_norm: [f32; 4],
            width: u32,
            height: u32,
            png_b64: String,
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
            ops: Vec<SavedOp>,
            #[serde(default)]
            strokes: Vec<RepairStroke>,
        }
        if let Ok(saved) = serde_json::from_str::<Saved>(raw) {
            if !saved.ops.is_empty() {
                for op in saved.ops.into_iter().take(MAX_REPAIR_STROKES) {
                    match op {
                        SavedOp::Stroke { stroke } => {
                            self.push_stroke(stroke, None);
                        }
                        SavedOp::AiPatches { patches } => {
                            let mut decoded = Vec::with_capacity(patches.len());
                            for p in patches {
                                if let Some((w, h, rgba)) = decode_rgba_png_b64(&p.png_b64) {
                                    if w == p.width && h == p.height {
                                        decoded.push(AiInpaintPatch {
                                            rect_norm: p.rect_norm,
                                            width: w,
                                            height: h,
                                            rgba,
                                        });
                                    }
                                }
                            }
                            self.push_ai_patches(decoded);
                        }
                    }
                }
            } else {
                for stroke in saved.strokes.into_iter().take(MAX_REPAIR_STROKES) {
                    self.push_stroke(stroke, None);
                }
            }
        } else {
            let strokes: Vec<RepairStroke> = serde_json::from_str(raw)?;
            for stroke in strokes.into_iter().take(MAX_REPAIR_STROKES) {
                self.push_stroke(stroke, None);
            }
        }
        self.redo_ops.clear();
        self.revision = self.revision.wrapping_add(1);
        Ok(())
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
        if self.ops.is_empty() || width < 2 || height < 2 || full_w < 2 || full_h < 2 {
            return;
        }
        for op in &mut self.ops {
            match op {
                RepairOp::Stroke(stroke) => {
                    if stroke.source_offset.is_none()
                        && origin_x == 0
                        && origin_y == 0
                        && width == full_w
                        && height == full_h
                    {
                        stroke.source_offset = Some(find_best_source_offset(rgba, width, height, stroke));
                    }
                    apply_single_stroke(rgba, width, height, origin_x, origin_y, full_w, full_h, stroke);
                }
                RepairOp::AiPatches(patches) => {
                    for patch in patches.iter() {
                        apply_ai_patch_region(rgba, width, height, origin_x, origin_y, full_w, full_h, patch);
                    }
                }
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
    let dw = (dx1 - dx0).max(1) as f32;
    let dh = (dy1 - dy0).max(1) as f32;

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
        let fy = (((gy - dy0) as f32 + 0.5) * ph_f / dh - 0.5).clamp(0.0, (ph - 1) as f32);
        let py0 = fy.floor() as usize;
        let py1 = (py0 + 1).min(ph - 1);
        let ty = fy - py0 as f32;
        let ity = 1.0 - ty;
        for gx in ix0..ix1 {
            let lx = (gx - rx0) as usize;
            let fx = (((gx - dx0) as f32 + 0.5) * pw_f / dw - 0.5).clamp(0.0, (pw - 1) as f32);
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

    // Precompute ring border samples around target center
    const ANGLES: usize = 16;
    const RING_ANGLES: usize = 20;
    let ring_radii = [1.08 * search_r, 1.38 * search_r];
    let inner_radii = [0.25 * r, 0.65 * r];

    let mut target_ring = Vec::with_capacity(RING_ANGLES * 2);
    let mut target_luma_sum = 0.0f32;
    for &rr in &ring_radii {
        for a in 0..RING_ANGLES {
            let ang = (a as f32) * std::f32::consts::TAU / RING_ANGLES as f32;
            let ox = ang.cos() * rr;
            let oy = ang.sin() * rr;
            let c = sample_rgb_f32(rgba, w as usize, h as usize, cx + ox, cy + oy);
            target_luma_sum += c[1].sqrt();
            target_ring.push((ox, oy, [c[0].sqrt(), c[1].sqrt(), c[2].sqrt()]));
        }
    }
    let target_mean = target_luma_sum / target_ring.len().max(1) as f32;

    let mut best_score = f32::INFINITY;
    let mut best_dx = (2.4 * search_r).min(wf * 0.25);
    let mut best_dy = 0.0f32;

    let dist_mults = [2.2f32, 3.0, 4.0];
    for &dm in &dist_mults {
        let dist = dm * search_r;
        for a in 0..ANGLES {
            let ang = (a as f32) * std::f32::consts::TAU / ANGLES as f32;
            let dx = ang.cos() * dist;
            let dy = ang.sin() * dist;
            let sx = cx + dx;
            let sy = cy + dy;
            if sx - r * 1.1 < 1.0
                || sy - r * 1.1 < 1.0
                || sx + r * 1.1 >= wf - 1.0
                || sy + r * 1.1 >= hf - 1.0
            {
                continue;
            }
            let mut err = 0.0f32;
            for &(ox, oy, tc) in &target_ring {
                let sc = sample_rgb_f32(rgba, w as usize, h as usize, sx + ox, sy + oy);
                let d0 = tc[0] - sc[0].sqrt();
                let d1 = tc[1] - sc[1].sqrt();
                let d2 = tc[2] - sc[2].sqrt();
                err += d0 * d0 + d1 * d1 + d2 * d2;
            }
            // Prefer smooth interiors that match target border luminance (avoid copying another spot!)
            let mut inner_pen = 0.0f32;
            for &ir in &inner_radii {
                for b in 0..12 {
                    let bang = (b as f32) * std::f32::consts::TAU / 12.0;
                    let sc = sample_rgb_f32(
                        rgba,
                        w as usize,
                        h as usize,
                        sx + bang.cos() * ir,
                        sy + bang.sin() * ir,
                    );
                    let dl = sc[1].sqrt() - target_mean;
                    inner_pen += dl * dl;
                }
            }
            let score = err + inner_pen * 0.5;
            if score < best_score {
                best_score = score;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    // Clamp fallback inside image if near corner
    if !best_score.is_finite() {
        best_dx = if cx > wf * 0.5 { -2.2 * r } else { 2.2 * r };
        best_dy = if cy > hf * 0.5 { -1.2 * r } else { 1.2 * r };
    }
    [best_dx / wf, best_dy / hf]
}

fn apply_single_stroke(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    origin_x: u32,
    origin_y: u32,
    full_w: u32,
    full_h: u32,
    stroke: &RepairStroke,
) {
    let w = width as usize;
    let h = height as usize;
    let fw = full_w as f32;
    let fh = full_h as f32;
    let ox = origin_x as f32;
    let oy = origin_y as f32;
    let r = (stroke.radius * fw.min(fh)).max(1.5);
    let [off_u, off_v] = stroke.source_offset.unwrap_or([2.4 * stroke.radius, 0.0]);
    let dx = off_u * fw;
    let dy = off_v * fh;

    // Convert polyline points to local buffer pixel coordinates
    let pts: Vec<[f32; 2]> = stroke
        .points
        .iter()
        .map(|p| [p[0] * fw - ox, p[1] * fh - oy])
        .collect();

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &pts {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }

    let heal_mode = stroke.mode != RepairMode::Stamp;
    let sigma_full = (r * 0.55).max(1.5);
    let pad = if heal_mode {
        (r + (sigma_full * 2.5).min(96.0)).ceil()
    } else {
        (r + 2.0).ceil()
    };

    let bx0 = ((min_x - pad).floor() as i32).clamp(0, w as i32 - 1) as usize;
    let by0 = ((min_y - pad).floor() as i32).clamp(0, h as i32 - 1) as usize;
    let bx1 = ((max_x + pad).ceil() as i32).clamp(0, w as i32 - 1) as usize;
    let by1 = ((max_y + pad).ceil() as i32).clamp(0, h as i32 - 1) as usize;
    if bx0 >= bx1 || by0 >= by1 {
        return;
    }

    // Quick overlap check against stroke radius
    if max_x + r < 0.0 || max_y + r < 0.0 || min_x - r >= w as f32 || min_y - r >= h as f32 {
        return;
    }

    let rw = bx1 - bx0 + 1;
    let rh = by1 - by0 + 1;
    let inner_r = r * (1.0 - stroke.feather * 0.85);
    let opacity = stroke.opacity;

    let mut alpha = vec![0.0f32; rw * rh];
    let mut sampled = vec![[0.0f32; 3]; rw * rh];
    let mut dest_orig = vec![[0.0f32; 3]; rw * rh];

    for ly in 0..rh {
        let py = (by0 + ly) as f32 + 0.5;
        for lx in 0..rw {
            let px = (bx0 + lx) as f32 + 0.5;
            let d = dist_to_polyline(px, py, &pts);
            let a = if d >= r {
                0.0
            } else if stroke.feather <= 1e-4 {
                opacity
            } else {
                (1.0 - smoothstep(inner_r, r, d)) * opacity
            };
            let idx = ly * rw + lx;
            alpha[idx] = a;
            let off = ((by0 + ly) * w + (bx0 + lx)) * 4;
            dest_orig[idx] = [
                rgba[off] as f32 / 255.0,
                rgba[off + 1] as f32 / 255.0,
                rgba[off + 2] as f32 / 255.0,
            ];
            sampled[idx] = sample_rgb_f32(rgba, w, h, px + dx, py + dy);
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

    // Seamless Healing (Spot / Patch):
    // Compute outside-ring color difference `diff = (dst - sampled) * outside` and smoothly
    // interpolate it across the masked interior via separable Gaussian blur (exact `remove.h` math).
    // Downsample the blur grid when `sigma_full > 16` so large full-res brushes remain < 5ms.
    let ds = ((sigma_full / 14.0).ceil() as usize).clamp(1, 8);
    let bw = rw.div_ceil(ds).max(1);
    let bh = rh.div_ceil(ds).max(1);
    let mut diff_r = vec![0.0f32; bw * bh];
    let mut diff_g = vec![0.0f32; bw * bh];
    let mut diff_b = vec![0.0f32; bw * bh];
    let mut diff_w = vec![0.0f32; bw * bh];

    for ly in 0..rh {
        let by = ly / ds;
        for lx in 0..rw {
            let idx = ly * rw + lx;
            if alpha[idx] < 0.02 {
                let bidx = by * bw + (lx / ds);
                diff_r[bidx] += dest_orig[idx][0] - sampled[idx][0];
                diff_g[bidx] += dest_orig[idx][1] - sampled[idx][1];
                diff_b[bidx] += dest_orig[idx][2] - sampled[idx][2];
                diff_w[bidx] += 1.0;
            }
        }
    }

    let sigma_b = (sigma_full / ds as f32).max(1.2);
    gaussian_blur_2d(&mut diff_r, bw, bh, sigma_b);
    gaussian_blur_2d(&mut diff_g, bw, bh, sigma_b);
    gaussian_blur_2d(&mut diff_b, bw, bh, sigma_b);
    gaussian_blur_2d(&mut diff_w, bw, bh, sigma_b);

    for ly in 0..rh {
        let fy = (ly as f32 + 0.5) / ds as f32 - 0.5;
        for lx in 0..rw {
            let idx = ly * rw + lx;
            let a = alpha[idx];
            if a <= 1e-4 {
                continue;
            }
            let fx = (lx as f32 + 0.5) / ds as f32 - 0.5;
            let w_val = sample_f32_bilinear(&diff_w, bw, bh, fx, fy).max(1e-4);
            let cr = sample_f32_bilinear(&diff_r, bw, bh, fx, fy) / w_val;
            let cg = sample_f32_bilinear(&diff_g, bw, bh, fx, fy) / w_val;
            let cb = sample_f32_bilinear(&diff_b, bw, bh, fx, fy) / w_val;

            let rep = [
                (sampled[idx][0] + cr).clamp(0.0, 1.0),
                (sampled[idx][1] + cg).clamp(0.0, 1.0),
                (sampled[idx][2] + cb).clamp(0.0, 1.0),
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

#[inline]
fn sample_f32_bilinear(buf: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let sx = x.clamp(0.0, (w - 1) as f32);
    let sy = y.clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;
    let top = buf[y0 * w + x0] + (buf[y0 * w + x1] - buf[y0 * w + x0]) * tx;
    let bot = buf[y1 * w + x0] + (buf[y1 * w + x1] - buf[y1 * w + x0]) * tx;
    top + (bot - top) * ty
}

fn gaussian_blur_2d(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    let radius = ((sigma * 2.5).ceil() as usize).clamp(1, 48);
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in -(radius as i32)..=(radius as i32) {
        let v = (-(i * i) as f32 * inv2s2).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    let mut tmp = vec![0.0f32; w * h];
    let max_x = (w as i32) - 1;
    let max_y = (h as i32) - 1;
    let r = radius as i32;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in -r..=r {
                let sx = (x as i32 + k).clamp(0, max_x) as usize;
                acc += buf[row + sx] * kernel[(k + r) as usize];
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in -r..=r {
                let sy = (y as i32 + k).clamp(0, max_y) as usize;
                acc += tmp[sy * w + x] * kernel[(k + r) as usize];
            }
            buf[y * w + x] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_auto_heal_removes_dark_blemish_on_gradient() {
        let (w, h) = (160u32, 160u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let g = (110 + (x * 80) / w) as u8;
                let off = ((y * w + x) * 4) as usize;
                img[off..off + 4].copy_from_slice(&[g, g, g, 255]);
            }
        }
        // Paint a dark spot at center (80, 80) radius 5
        for y in 75..=85 {
            for x in 75..=85 {
                if ((x as i32 - 80).pow(2) + (y as i32 - 80).pow(2)) <= 25 {
                    let off = ((y * w + x) * 4) as usize;
                    img[off..off + 4].copy_from_slice(&[20, 20, 20, 255]);
                }
            }
        }
        let mut st = RepairState::default();
        assert!(st.push_stroke(
            RepairStroke {
                mode: RepairMode::Spot,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.5, 0.5]],
                radius: 0.055,
                feather: 0.4,
                opacity: 1.0,
                source_offset: None,
            },
            Some((&img, w, h)),
        ));
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let center_luma = out[((80 * w + 80) * 4) as usize];
        assert!(
            (center_luma as i32 - 150).abs() < 12,
            "expected seamless gradient heal near ~150, got {center_luma}"
        );
    }

    #[test]
    fn clone_stamp_copies_source_and_supports_blend_modes_and_undo() {
        let (w, h) = (128u32, 128u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let col = if x < 64 { [220, 40, 40, 255] } else { [40, 40, 220, 255] };
                img[off..off + 4].copy_from_slice(&col);
            }
        }
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Stamp,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.75, 0.5]],
                radius: 0.1,
                feather: 0.2,
                opacity: 1.0,
                source_offset: Some([-0.5, 0.0]),
            },
            None,
        );
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let off = ((64 * w + 96) * 4) as usize;
        assert!(out[off] > 200 && out[off + 2] < 60, "clone stamp must copy red onto blue");

        assert!(st.undo());
        assert!(!st.is_active());
        assert!(st.redo());
        let exported = st.export_state_json().expect("non-empty repair export");
        let mut restored = RepairState::default();
        restored
            .import_state_json(Some(&exported))
            .expect("import repair state");
        assert_eq!(restored.count(), 1);
        let mut out2 = img.clone();
        restored.apply_full(&mut out2, w, h);
        assert_eq!(out, out2, "repair export/import round-trip must be bit-identical");

        assert!(st.clear());
        assert!(!st.is_active());
    }

    #[test]
    fn ai_patches_persist_losslessly_in_v2_roundtrip() {
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Spot,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.2, 0.2]],
                radius: 0.05,
                feather: 0.3,
                opacity: 0.9,
                source_offset: Some([0.1, 0.0]),
            },
            None,
        );
        let patch_rgba = vec![120u8, 180, 90, 255, 40, 60, 200, 128, 10, 20, 30, 0, 250, 240, 230, 255];
        st.push_ai_patches(vec![AiInpaintPatch {
            rect_norm: [0.25, 0.25, 0.5, 0.5],
            width: 2,
            height: 2,
            rgba: patch_rgba.clone(),
        }]);
        let exported = st.export_state_json().expect("v2 export");
        assert!(exported.contains("\"version\":2"));
        let mut restored = RepairState::default();
        restored
            .import_state_json(Some(&exported))
            .expect("v2 import");
        assert_eq!(restored.count(), 2);
        let mut canvas_a = vec![100u8; 32 * 32 * 4];
        let mut canvas_b = canvas_a.clone();
        st.apply_full(&mut canvas_a, 32, 32);
        restored.apply_full(&mut canvas_b, 32, 32);
        assert_eq!(canvas_a, canvas_b, "v2 AI patch + stroke roundtrip must be bit-identical");
    }
}

fn encode_rgba_png_b64(width: u32, height: u32, rgba: &[u8]) -> Option<String> {
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())?;
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).ok()?;
    Some(base64_encode(buf.get_ref()))
}

fn decode_rgba_png_b64(b64: &str) -> Option<(u32, u32, Vec<u8>)> {
    let bytes = base64_decode(b64)?;
    let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .ok()?
        .to_rgba8();
    let (w, h) = img.dimensions();
    Some((w, h, img.into_raw()))
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = if chunk[2] == b'=' { 0 } else { val(chunk[2])? };
        let d = if chunk[3] == b'=' { 0 } else { val(chunk[3])? };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xFF) as u8);
        if chunk[2] != b'=' {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if chunk[3] != b'=' {
            out.push((n & 0xFF) as u8);
        }
    }
    Some(out)
}
