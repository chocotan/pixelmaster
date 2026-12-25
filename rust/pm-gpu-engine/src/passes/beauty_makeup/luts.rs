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
    // Three pre-effects plus one direction per seven controls: at most 7.5 MiB.
    let mut unique = Vec::with_capacity(requested.len());
    let mut offsets = [[0; 4]; 3];
    for (slot, request) in requested.into_iter().enumerate() {
        let Some(id) = request else { continue };
        let index = if let Some(index) = unique.iter().position(|found| *found == id) {
            index
        } else {
            unique.push(id);
            unique.len() - 1
        };
        offsets[slot / 4][slot % 4] = index as u32 * 512 * 512 * 3;
    }
    // Overlay-only dispatch still requires a storage binding.
    if unique.is_empty() {
        unique.push(LutId::LipMaster);
    }
    let buffer = registry.load_rgb_bank(ctx, pool, &unique)?;
    Ok(Bindings { buffer, offsets })
}
