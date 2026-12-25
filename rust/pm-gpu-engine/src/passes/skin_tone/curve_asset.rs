//! Numeric samples are immutable sampling assets, not parameter-uniform data.
use super::curves::TRANSLUCENCY_CURVES;
use crate::{lut_registry::LutRegistry, texture_pool::TexturePool, GpuContext};
use anyhow::Result;

pub const CURVE_ASSET_BYTES: u64 = (514 + 19 * 256) * 4;

pub fn prepare(
    context: &GpuContext,
    pool: &mut TexturePool,
    registry: &mut LutRegistry,
) -> Result<()> {
    let ei_ek = include_bytes!("../../../assets/native-ei-ek.f32le");
    let values: Vec<f32> = ei_ek
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .chain(TRANSLUCENCY_CURVES.iter().map(|v| f32::from(*v)))
        .collect();
    registry.load_skin_curve_atlas(context, pool, &values)
}
