//! LUT selection/preparation owns no pixel arithmetic and never clones GPU handles.
use super::SkinToneParams;
use crate::lut_registry::{LutId, LutRegistry, DEFAULT_LUT_BUDGET};
use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};

pub struct SkinLutBindings<'a> {
    pub views: [&'a wgpu::TextureView; 6],
    pub sampler: &'a wgpu::Sampler,
}

/// Fixed order is the real reference chain; disabled slots alias a needed table.
pub fn selected_luts(p: &SkinToneParams) -> [Option<LutId>; 6] {
    let enabled = |value: f32, id| (value.abs() / 100.0 > 0.001).then_some(id);
    let preset = match p.preset as u8 {
        1 => Some(LutId::SkinTonePreset1),
        2 => Some(LutId::SkinTonePreset2),
        3 => Some(LutId::SkinTonePreset3),
        4 => Some(LutId::SkinTonePreset4),
        5 => Some(LutId::SkinTonePreset5),
        6 => Some(LutId::SkinTonePreset6),
        7 => Some(LutId::SkinTonePreset7),
        8 => Some(LutId::SkinTonePreset8),
        _ => None,
    }
    .filter(|_| p.preset_strength() > 0.001);
    [
        enabled(p.whiten, LutId::SkinWhiten),
        enabled(p.ruddy, LutId::SkinRuddy),
        enabled(
            p.temperature,
            if p.temperature < 0.0 {
                LutId::SkinCold
            } else {
                LutId::SkinWarm
            },
        ),
        enabled(
            p.tint,
            if p.tint < 0.0 {
                LutId::SkinTintGreen
            } else {
                LutId::SkinTintMagenta
            },
        ),
        enabled(p.face_bright, LutId::SkinLightness),
        preset,
    ]
}

pub fn prepare(
    context: &GpuContext,
    pool: &mut TexturePool,
    registry: &mut LutRegistry,
    params: &SkinToneParams,
) -> Result<()> {
    let slots = selected_luts(params);
    let required: Vec<_> = slots.iter().flatten().copied().collect();
    let bytes: u64 = required
        .iter()
        .map(|id| u64::from(id.metadata().edge).pow(3) * 4)
        .sum();
    ensure!(
        bytes <= DEFAULT_LUT_BUDGET,
        "active S4 LUT set exceeds 8 MiB"
    );
    // Load the ENTIRE set before borrowing any view. A constrained global/local
    // budget can evict earlier loads; reject that set before constructing bindings.
    for id in &required {
        registry.load(context, pool, *id)?;
    }
    ensure!(
        required.iter().all(|id| registry.contains(*id)),
        "texture budget cannot hold the complete active S4 LUT set ({bytes} bytes)"
    );
    Ok(())
}

pub fn borrow<'a>(
    registry: &'a LutRegistry,
    params: &SkinToneParams,
) -> Result<Option<SkinLutBindings<'a>>> {
    let slots = selected_luts(params);
    let Some(first) = slots.iter().flatten().next().copied() else {
        return Ok(None);
    };
    ensure!(
        slots.iter().flatten().all(|id| registry.contains(*id)),
        "active S4 LUT set was evicted during asset preparation"
    );
    let views = slots.map(|slot| {
        registry
            .resident(slot.unwrap_or(first))
            .expect("complete set checked")
            .view()
    });
    let sampler = registry
        .sampler()
        .ok_or_else(|| anyhow::anyhow!("resident LUT sampler missing"))?;
    Ok(Some(SkinLutBindings { views, sampler }))
}
