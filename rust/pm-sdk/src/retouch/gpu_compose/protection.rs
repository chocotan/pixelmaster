//! One immutable atlas holds the base and up to two independently sampled masks.
//! Snapshot opcodes refer to the same atlas as their corresponding restores.
#[cfg(feature = "wgpu-backend")]
use crate::retouch::makeup_protect::Layer;
use crate::retouch::{registry::COUNT, Cache};
use crate::CancellationToken;
use anyhow::Result;
use std::collections::HashMap;
#[cfg(feature = "wgpu-backend")]
use std::sync::Arc;

#[derive(Clone)]
pub(in crate::retouch) struct ProtectionAssets {
    #[cfg(feature = "wgpu-backend")]
    tag: u64,
    #[cfg(feature = "wgpu-backend")]
    masks: Vec<(Layer, Arc<Vec<f32>>)>,
}

pub(in crate::retouch) type ProtectionCache = HashMap<String, ProtectionAssets>;

#[cfg(feature = "wgpu-backend")]
pub(in crate::retouch) fn prepare_protection(
    cache: &mut Cache,
    masks: &mut ProtectionCache,
    strengths: &[f32; COUNT],
    cancel: &CancellationToken,
) -> Result<Option<ProtectionAssets>> {
    use anyhow::Context as _;
    use rayon::prelude::*;
    let stamp = cancel.operation_stamp();
    cancel.check_stamp(&stamp)?;
    let layers: Vec<_> = Layer::active(cache.features.as_ref(), strengths).collect();
    if layers.is_empty() {
        return Ok(None);
    }
    anyhow::ensure!(
        crate::retouch::ensure_base_rgb_f32(cache),
        "protection entry exceeds the RGB staging budget"
    );
    if let Some(hit) = masks.get(&cache.key).filter(|asset| {
        asset
            .masks
            .iter()
            .map(|(layer, _)| *layer)
            .eq(layers.iter().copied())
    }) {
        return Ok(Some(hit.clone()));
    }
    let ctx = cache
        .features
        .as_ref()
        .context("missing protection context")?;
    let (w, h) = (cache.base.width as usize, cache.base.height as usize);
    let [ox, oy] = ctx.origin.map(f64::from);
    let mut asset = ProtectionAssets {
        tag: crate::retouch::next_gpu_tag(),
        masks: Vec::with_capacity(layers.len()),
    };
    for layer in layers {
        let mut mask = vec![0.0f32; w * h];
        mask.par_chunks_exact_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                cancel.check_stamp(&stamp)?;
                for (x, dst) in row.iter_mut().enumerate() {
                    let coverage = layer.coverage(ctx, ox + x as f64, oy + y as f64);
                    *dst = if coverage > 1e-4 {
                        coverage.clamp(0., 1.)
                    } else {
                        0.
                    };
                }
                Ok(())
            })?;
        asset.masks.push((layer, Arc::new(mask)));
    }
    let key = cache.key.clone();
    let published = asset.clone();
    let evicted =
        cancel.with_current_operation_commit(&stamp, || Ok(masks.insert(key, published)))?;
    drop(evicted);
    Ok(Some(asset))
}

#[cfg(not(feature = "wgpu-backend"))]
pub(in crate::retouch) fn prepare_protection(
    _: &mut Cache,
    _: &mut ProtectionCache,
    _: &[f32; COUNT],
    _: &CancellationToken,
) -> Result<Option<ProtectionAssets>> {
    Ok(None)
}

#[cfg(all(test, feature = "wgpu-backend"))]
pub(in crate::retouch) fn prepare_makeup_protect_assets(
    cache: &mut Cache,
    masks: &mut ProtectionCache,
    strengths: &[f32; COUNT],
) -> Option<ProtectionAssets> {
    prepare_protection(cache, masks, strengths, &CancellationToken::default())
        .expect("prepare protection atlas")
}

#[cfg(feature = "wgpu-backend")]
mod ordered {
    use super::*;
    use crate::retouch::gpu_compose::blend_policy::{
        lerp_endpoint_op, splitmix_atlas_key, PlannedGpuOp,
    };
    use anyhow::Context as _;
    use pm_engine::backend::RetouchBlendMode;

    pub(in crate::retouch::gpu_compose) struct Restores<'a> {
        layers: Vec<(Layer, PlannedGpuOp<'a>, bool)>,
    }

    impl<'a> Restores<'a> {
        pub(in crate::retouch::gpu_compose) fn new(
            cache: &'a Cache,
            assets: Option<&'a ProtectionAssets>,
            strengths: &[f32; COUNT],
        ) -> Result<Self> {
            let mut layers = Vec::new();
            let active = Layer::active(cache.features.as_ref(), strengths);
            let Some(asset) = assets else {
                anyhow::ensure!(active.count() == 0, "missing group protection assets");
                return Ok(Self { layers });
            };
            anyhow::ensure!(
                active.eq(asset.masks.iter().map(|(l, _)| *l)),
                "stale protection atlas"
            );
            let extent = [cache.base.width, cache.base.height];
            let base = cache
                .base_rgb_f32
                .as_deref()
                .context("missing protection entry")?;
            let key = splitmix_atlas_key(asset.tag, 4, extent[0], extent[1], 0);
            let mut restore =
                lerp_endpoint_op(key, extent, 1., base, Some(asset.masks[0].1.as_slice()));
            restore.1.mode = RetouchBlendMode::MakeupRestore;
            restore.2.body_mask_f32 = asset.masks.get(1).map(|(_, mask)| mask.as_slice());
            for (slot, (layer, _)) in asset.masks.iter().enumerate() {
                if slot == 1 {
                    restore.1.select_secondary_protection();
                }
                layers.push((*layer, restore, false));
            }
            Ok(Self { layers })
        }

        /// Insert captures immediately before the first contributing patch.
        /// Disabled boundaries are visited even when there are no new patches.
        pub(in crate::retouch::gpu_compose) fn stage(
            &mut self,
            stage: usize,
            start: usize,
            ops: &mut Vec<PlannedGpuOp<'a>>,
        ) {
            let contributed = ops.len() > start;
            let mut insert_at = start;
            for (layer, restore, pending) in &mut self.layers {
                if contributed && !*pending && layer.protects(stage) {
                    *pending = true;
                    if start != 0 {
                        let mut snapshot = *restore;
                        snapshot.1.mode = RetouchBlendMode::MakeupSnapshot;
                        ops.insert(insert_at, snapshot);
                        insert_at += 1;
                    }
                }
            }
            for (layer, restore, pending) in &mut self.layers {
                if *pending && layer.ends_group(stage) {
                    ops.push(*restore);
                    *pending = false;
                }
            }
        }
    }
}

#[cfg(feature = "wgpu-backend")]
pub(super) use ordered::Restores;
