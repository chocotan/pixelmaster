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
        // face_bright now uses analytic Oklab lightness in s4_skin_tone.wgsl (no 3D LUT needed).
        None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::node::{fingerprint, NodeId, NodeKey, NodeRoi};

    #[test]
    fn signed_skin_luts_have_distinct_cache_keys_at_equal_strength() {
        let key = |p: SkinToneParams| NodeKey {
            node: NodeId::SkinToneLut,
            upstream: 7,
            parameters: fingerprint(&(bytemuck::bytes_of(&p.pack(None).unwrap()), "core-s4-f32")),
            sidecars: 11,
            roi: NodeRoi::default(),
        };
        for degree in [0.1001, 1.0, 50.0, 100.0] {
            for (temperature, negative, positive, slot) in [
                (true, LutId::SkinCold, LutId::SkinWarm, 2),
                (false, LutId::SkinTintGreen, LutId::SkinTintMagenta, 3),
            ] {
                let params = |value| {
                    if temperature {
                        SkinToneParams {
                            temperature: value,
                            ..Default::default()
                        }
                    } else {
                        SkinToneParams {
                            tint: value,
                            ..Default::default()
                        }
                    }
                };
                let (minus, plus) = (params(-degree), params(degree));
                assert_eq!(selected_luts(&minus)[slot], Some(negative));
                assert_eq!(selected_luts(&plus)[slot], Some(positive));
                assert_eq!(
                    minus.pack(None).unwrap().amounts,
                    plus.pack(None).unwrap().amounts
                );
                assert_ne!(
                    key(minus).fingerprint(),
                    key(plus).fingerprint(),
                    "equal strength must not reuse the opposite LUT's frame"
                );
                assert_ne!(
                    fingerprint(&bytemuck::bytes_of(&minus.pack(None).unwrap())),
                    fingerprint(&bytemuck::bytes_of(&plus.pack(None).unwrap())),
                    "standalone node parameters must also retain direction"
                );
                let mut reset = minus;
                reset.temperature = 0.;
                reset.tint = 0.;
                assert!(reset.is_identity());
                assert_eq!(selected_luts(&reset), [None; 6]);
                assert_eq!(
                    key(reset),
                    key(SkinToneParams::default()),
                    "zero restores the original key"
                );
                assert_eq!(key(minus), key(params(-degree)), "repeat must be stable");
            }
        }
        let keys: std::collections::HashSet<_> = [-50., 50.]
            .into_iter()
            .flat_map(|temperature| {
                [-50., 50.].into_iter().map(move |tint| {
                    key(SkinToneParams {
                        temperature,
                        tint,
                        ..Default::default()
                    })
                    .fingerprint()
                })
            })
            .collect();
        assert_eq!(keys.len(), 4, "both direction bits must survive together");
    }

    #[test]
    fn selected_skin_assets_shift_skin_and_neutral_colors_in_opposite_directions() {
        // Exact LUT vertices need no test-side interpolation or copy of shader pixel math.
        for [r, g, b] in [[40, 30, 20], [45, 35, 28], [32, 32, 32]] {
            let at = (((b / 8) * 64 + g) * 512 + (b % 8) * 64 + r) * 3;
            let color =
                |id: LutId| -> [i32; 3] { std::array::from_fn(|c| i32::from(id.source()[at + c])) };
            let cold = color(
                selected_luts(&SkinToneParams {
                    temperature: -100.,
                    ..Default::default()
                })[2]
                    .unwrap(),
            );
            let warm = color(
                selected_luts(&SkinToneParams {
                    temperature: 100.,
                    ..Default::default()
                })[2]
                    .unwrap(),
            );
            let green = color(
                selected_luts(&SkinToneParams {
                    tint: -100.,
                    ..Default::default()
                })[3]
                    .unwrap(),
            );
            let magenta = color(
                selected_luts(&SkinToneParams {
                    tint: 100.,
                    ..Default::default()
                })[3]
                    .unwrap(),
            );
            assert!(cold[0] - cold[2] < warm[0] - warm[2]);
            assert!(green[1] * 2 - green[0] - green[2] > magenta[1] * 2 - magenta[0] - magenta[2]);
        }
    }
}
