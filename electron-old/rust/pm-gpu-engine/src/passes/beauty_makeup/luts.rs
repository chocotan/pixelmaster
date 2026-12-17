use super::MakeupParams;
use crate::{
    lut_registry::{LutId, LutRegistry},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::Result;
pub struct Bindings<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub offsets: [[u32; 4]; 3],
}
fn slots(p: &MakeupParams) -> [Option<LutId>; 10] {
    let [white, bright] = super::teeth::luts(p);
    let [brow, enhance, sat, luma, lip_enhance, lip_sat, lip_luma] = super::cosmetics::luts(p);
    [
        white,
        bright,
        super::eyes::saturation_lut(p),
        brow,
        enhance,
        sat,
        luma,
        lip_enhance,
        lip_sat,
        lip_luma,
    ]
}
pub fn prepare<'a>(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    registry: &'a mut LutRegistry,
    p: &MakeupParams,
) -> Result<Bindings<'a>> {
    let requested = slots(p);
    let fallback = requested
        .iter()
        .flatten()
        .next()
        .copied()
        .unwrap_or(LutId::TeethWhiten);
    let ids = requested.map(|id| id.unwrap_or(fallback));
    let mut unique = Vec::new();
    let mut offsets = [[0; 4]; 3];
    for (slot, id) in ids.iter().enumerate() {
        let index = if let Some(index) = unique.iter().position(|found| found == id) {
            index
        } else {
            unique.push(*id);
            unique.len() - 1
        };
        offsets[slot / 4][slot % 4] = index as u32 * 512 * 512 * 3;
    }
    // One atomically borrowed bank retains every active atlas byte; no clones,
    // quantization, extra alpha bytes or per-table LRU eviction are possible.
    let buffer = registry.load_rgb_bank(ctx, pool, &unique)?;
    Ok(Bindings { buffer, offsets })
}
