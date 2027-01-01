//! Foreground protection for appearance edits on a face. Shape warps use
//! their own motion field, so a hand touching a cheek may move with it.
//!
//! Each guard samples a flat proxy index. The cutoff activates the guard for
//! a face, but leaves its coverage continuous so each consumer can apply its
//! own interpolation, fringe treatment and final threshold.
use super::{bounds::BoundsClass, Context};
use anyhow::Result;
use pm_render_contract::semantics::FineSemantic;

pub(super) const HAND_CUTOFF: u8 = 64;
// The lens support comparison is strict. On byte planes, 26 is the first included value.
pub(super) const GLASSES_SUPPORT: f32 = 0.10;
pub(super) const GLASSES_CUTOFF: u8 = (GLASSES_SUPPORT * 255.0) as u8;

// The body parser emits 512 × 384 cells. Round once after scaling the entire
// margin, including any extra support requested by the consumer.
pub(super) fn proxy_margin(ctx: &Context, cells: usize) -> usize {
    let long_edge = ctx.analysis.proxy_width.max(ctx.analysis.proxy_height) as usize;
    (cells * long_edge).div_ceil(512)
}

/// Project occluders from all owners onto the face's proxy rectangle. Protect
/// the margin in parser cells so preview and export use the same boundary.
fn face_part_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
    parts: &[FineSemantic],
    cutoff: u8,
    margin: usize,
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    let [l, t, r, b] = ctx.owner_bounds[slot].rect(BoundsClass::FaceSkin).edges();
    let pw = ctx.analysis.proxy_width as usize;
    let ph = ctx.analysis.proxy_height as usize;
    if l >= r || t >= b {
        return Ok(None);
    }
    let radius = proxy_margin(ctx, margin);
    let (l, t) = (l.saturating_sub(radius), t.saturating_sub(radius));
    let (r, b) = ((r + radius).min(pw), (b + radius).min(ph));
    let (w, h) = (r - l, b - t);
    let mut plane = vec![0u8; w * h];
    for fine in ctx.analysis.fine_masks.iter().flatten() {
        let [x0, y0, x1, y1] = fine.rect.map(|v| v as usize);
        for y in t.max(y0)..b.min(y1) {
            if y & 63 == 0 {
                checkpoint()?;
            }
            for x in l.max(x0)..r.min(x1) {
                let p = &mut plane[(y - t) * w + x - l];
                for &part in parts {
                    *p = p.saturating_add(fine.sample(x as u32, y as u32, part));
                }
            }
        }
    }
    if !plane.iter().any(|&v| v > cutoff) {
        return Ok(None);
    }
    let expanded = pm_ai::matting::dilate_max(&plane, w, h, radius);
    Ok(Some(move |p: usize| {
        let (x, y) = (p % pw, p / pw);
        if x < l || x >= r || y < t || y >= b {
            return 0.0;
        }
        f32::from(expanded[(y - t) * w + x - l]) / 255.0
    }))
}

pub(super) fn hand_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    hand_guard_with_margin(ctx, slot, checkpoint, 0)
}

pub(super) fn hand_guard_with_margin(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
    extra_cells: usize,
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    // A fingertip can extend two parser cells beyond its high-confidence core.
    face_part_guard(
        ctx,
        slot,
        checkpoint,
        &[FineSemantic::LeftHand, FineSemantic::RightHand],
        HAND_CUTOFF,
        2 + extra_cells,
    )
}

pub(super) fn glasses_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    // Cover the interpolation footprint of thin rims and bridges.
    face_part_guard(
        ctx,
        slot,
        checkpoint,
        &[FineSemantic::EyeGlasses],
        GLASSES_CUTOFF,
        1,
    )
}
