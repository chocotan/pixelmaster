//! Ordered S3/S4/S6 graph integration; S3 owns one internal byte DAG.
use super::*;
use crate::{
    lut_registry::LutRegistry,
    passes::{
        beauty_makeup::{
            MakeupBoundary, MakeupInputs, MakeupMasks, MakeupPass, MakeupResourcePlan, MakeupResources,
        },
        skin_tone::{SkinMasks, SkinToneInputs, SkinTonePass},
    },
    sidecars::portrait::PortraitFrame,
    texture_pool::PoolTexture,
    uniforms::{makeup::MakeupParams, portrait::PortraitParams, skin::SkinToneParams},
};
#[cfg(test)]
#[path = "portrait/tests.rs"]
mod tests;
#[cfg(test)]
#[path = "portrait/beauty_tests.rs"]
mod beauty_tests;
#[cfg(test)]
#[path = "portrait/product_trace.rs"]
mod product_trace;
#[cfg(test)]
#[path = "portrait/boundary_tests.rs"]
mod boundary_tests;
#[path = "portrait/beauty.rs"]
mod beauty;
const PROTECTED: &[NodeId] = &[
    NodeId::SourcePyramid,
    NodeId::GeomWarp,
    NodeId::DenoiseDehaze,
    NodeId::PortraitBeauty,
    NodeId::PortraitReferences,
    NodeId::ToneFields,
    NodeId::SkinToneLut,
    NodeId::ToneExposureLocal,
    NodeId::BeautyMakeup,
];
#[derive(Default)]
pub(super) struct PortraitStage {
    pub(super) beauty: beauty::BeautyStage,
    skin: Option<SkinTonePass>,
    makeup: Option<MakeupPass>,
    registry: LutRegistry,
    skin_registry: LutRegistry,
    assets: Option<[PoolTexture; 2]>,
}
impl PortraitStage {
    pub(crate) fn prewarm_interactive(&mut self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<bool> {
        let mut built = self.beauty.prewarm(ctx, pool)?;
        if self.skin.is_none() {
            self.skin = Some(SkinTonePass::new(ctx)?);
            built = true;
        }
        if self.makeup.is_none() {
            self.makeup = Some(MakeupPass::new(ctx)?);
            built = true;
        }
        Ok(built)
    }

    pub(crate) fn prewarm_all(&mut self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<usize> {
        let mut count = 0usize;
        if self.beauty.prewarm(ctx, pool)? {
            count += 1;
        }
        if self.skin.is_none() {
            self.skin = Some(SkinTonePass::new(ctx)?);
            count += 1;
        }
        if self.makeup.is_none() {
            self.makeup = Some(MakeupPass::new(ctx)?);
            count += 1;
        }
        let _native_makeup = MakeupPass::new_native_display_srgb_f32(ctx)?;
        count += 1;
        let cache = ctx.pipeline_cache();
        ctx.with_validation_scope("S3 standalone passes", |device, _| {
            let _surface = crate::passes::portrait_beauty::SurfacePass::with_arithmetic_cached(
                device,
                crate::passes::portrait_beauty::NativeArithmetic::HostFma,
                cache,
            )?;
            let _glow = crate::passes::portrait_beauty::glow::GlowPass::new_cached(device, cache)?;
            let _tex = crate::passes::portrait_beauty::texture::TexturePass::new_cached(device, cache)?;
            let _freq = crate::passes::portrait_beauty::FrequencyPass::new_cached(device, cache)?;
            let _clar = crate::passes::portrait_beauty::clarity::ClarityPass::new_cached(device, cache)?;
            Ok(())
        })?;
        count += 5;
        ctx.mark_pipeline_cache_dirty();
        Ok(count)
    }

    pub(crate) fn export_registry(&mut self) -> (&mut LutRegistry, Option<[wgpu::Texture; 2]>) {
        let assets = self.assets.as_ref().map(|a| std::array::from_fn(|i| a[i].texture.clone()));
        (&mut self.registry, assets)
    }
    pub fn clear(&mut self, pool: &mut TexturePool) {
        if let Some(assets) = self.assets.take() {
            for asset in assets {
                pool.recycle(asset);
            }
        }
        self.skin_registry.clear(pool).expect("shrinking skin LUT reservation cannot fail");
        self.registry
            .clear(pool)
            .expect("shrinking LUT reservation cannot fail");
    }
    pub fn validate(&self, params: &PortraitParams, inputs: Option<&PortraitFrame>) -> Result<()> {
        params.validate()?;
        if let Some(inputs) = inputs {
            ensure!(
                inputs.active_face == params.skin.active_face,
                "portrait input selection differs from frame controls"
            );
            ensure!(!crate::passes::portrait_beauty::composition::native_enabled(&params.beauty) || params.beauty.unify[1] <= 0. || inputs.masks().1.is_some(), "active S3 body unification requires the real four-person x17 semantic bank");
            if !params.makeup.is_identity() && (inputs.has_coverage || params.makeup.eyelight.active()) {
                let (_, semantics) = inputs.masks();
                ensure!(
                    !params.makeup.needs_semantics() || semantics.is_some(),
                    "active S6 requires a source semantic bank"
                );
                if params.makeup.stereo_highlight > 0.1
                    || params.makeup.stereo_shadow > 0.1
                    || params.makeup.eye_stereo > 0.1
                {
                    ensure!(
                        inputs.poses.is_some_and(|p| p.iter().any(|p| p.valid)),
                        "S6 anatomical contour/stereo requires valid source-to-template pose"
                    );
                }
            }
        }
        Ok(())
    }
    pub fn skin_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut Option<wgpu::CommandEncoder>,
        pending: &mut Vec<Pending>,
        stats: &mut GraphStats,
        params: &SkinToneParams,
        portrait: Option<&PortraitFrame>,
        coordinates: &wgpu::Texture,
        geometry_key: NodeKey,
        input: &wgpu::Texture,
        upstream: NodeKey,
        roi: NodeRoi,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(portrait) = portrait.filter(|p| p.has_skin && !params.is_identity()) else {
            stats.bypasses += 1;
            return Ok((input.clone(), upstream));
        };
        let key = NodeKey {
            node: NodeId::SkinToneLut,
            upstream: upstream.fingerprint(),
            parameters: fingerprint(&(
                bytemuck::bytes_of(&params.pack(portrait.statistics)?),
                "core-s4-f32",
            )),
            sidecars: fingerprint(&(
                portrait.version,
                geometry_key.fingerprint(),
                portrait.statistics.map(|s| (s.mean_luma().to_bits(), s.is_grey())),
            )),
            roi,
        };
        // Test the graph before prepare: a cache hit neither loads assets nor mutates the shared registry.
        if let Some(cached) = graph.cache.get(key) {
            stats.hits += 1;
            return Ok((cached, key));
        }
        let output = batch.acquire(
            ctx,
            pool,
            graph,
            [roi.width, roi.height],
            wgpu::TextureFormat::Rgba32Float,
            PROTECTED,
        )?;
        if self.skin.is_none() {
            self.skin = Some(SkinTonePass::new(ctx)?);
        }
        let (face, semantics) = portrait.masks();
        let node = self.skin.as_ref().unwrap().prepare_for_format(
            ctx,
            pool,
            &mut self.skin_registry,
            params,
            SkinToneInputs {
                masks: Some(SkinMasks {
                    face,
                    semantics,
                    active_face: portrait.active_face,
                    has_skin: portrait.has_skin,
                }),
                geometry: Some(coordinates),
                statistics: portrait.statistics,
                revision_hash: key.sidecars,
            },
            wgpu::TextureFormat::Rgba32Float,
        )?;
        batch.reserve_buffers(pool, std::mem::size_of::<crate::uniforms::skin::SkinToneUniform>() as u64)?;
        node.encode(&ctx.device, encoder.as_mut().unwrap(), input, &output)?;
        // S4/S6 own separate charged registries; these bindings survive the final frame submit.
        drop(node);
        ctx.check()?;
        pending.push(Pending {
            key,
            main: output.clone(),
            auxiliary: vec![],
        });
        stats.dispatches += 1;
        stats.dirty.insert(key.node);
        Ok((output, key))
    }
    fn assets(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        plan: &MakeupResourcePlan,
        scratch: &[wgpu::Texture; 2],
    ) -> Result<()> {
        if self.assets.is_some() {
            return Ok(());
        }
        let mut acquired = Vec::new();
        for i in 0..2 {
            let k = plan.keys[i];
            acquired.push(batch.acquire_array(
                ctx,
                pool,
                graph,
                [k.width, k.height],
                k.format,
                plan.layers[i],
                PROTECTED,
            )?);
        }
        let resources = MakeupResources {
            curves: &acquired[0],
            contour: &acquired[1],
            catchlight_raw: &scratch[0],
            catchlight_horizontal: &scratch[1],
        };
        resources.upload_assets(&ctx.queue)?;
        // Assets stay owned here; Core flushes deferred uploads before releasing any failed batch.
        ctx.check()?;
        self.assets = Some([batch.take(&acquired[0]), batch.take(&acquired[1])]);
        Ok(())
    }
    pub fn makeup_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut Option<wgpu::CommandEncoder>,
        pending: &mut Vec<Pending>,
        stats: &mut GraphStats,
        params: &MakeupParams,
        portrait: Option<&PortraitFrame>,
        coordinates: &wgpu::Texture,
        geometry_key: NodeKey,
        input: &wgpu::Texture,
        upstream: NodeKey,
        roi: NodeRoi,
        boundary: MakeupBoundary,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(portrait) = portrait.filter(|p| (p.has_coverage || params.eyelight.active()) && !params.is_identity()) else {
            stats.bypasses += 1;
            return Ok((input.clone(), upstream));
        };
        ensure!(boundary != MakeupBoundary::NativeDisplaySrgbF32 ||
            (roi.origin_x == 0 && roi.origin_y == 0 && [roi.width, roi.height] == [roi.canvas_width, roi.canvas_height]),
            "unqualified tiled native S6 is not supported; use the full-canvas F32 factory");
        let key = NodeKey {
            node: NodeId::BeautyMakeup,
            upstream: upstream.fingerprint(),
            parameters: fingerprint(&(params.control_bytes(), boundary)),
            sidecars: fingerprint(&(
                portrait.version,
                geometry_key.fingerprint(),
                portrait.eye_highlight.as_ref().map(|bank| bank.revision()),
                portrait.eyelight.as_ref().map(|bank| bank.revision()),
            )),
            roi,
        };
        if let Some(cached) = graph.cache.get(key) {
            stats.hits += 1;
            return Ok((cached, key));
        }
        let plan = MakeupResourcePlan::for_boundary(roi.width, roi.height, params, portrait.has_coverage, boundary)?;
        let mut scratch = Vec::new();
        for i in 2..4 {
            let k = plan.keys[i];
            scratch.push(batch.acquire(
                ctx,
                pool,
                graph,
                [k.width, k.height],
                k.format,
                PROTECTED,
            )?);
        }
        let scratch: [wgpu::Texture; 2] = scratch.try_into().unwrap();
        let output = batch.acquire(
            ctx,
            pool,
            graph,
            [roi.width, roi.height],
            boundary.output_format(),
            PROTECTED,
        )?;
        self.assets(ctx, pool, graph, batch, &plan, &scratch)?;
        let native_pass = if boundary == MakeupBoundary::NativeDisplaySrgbF32 {
            Some(MakeupPass::new_native_display_srgb_f32(ctx)?)
        } else { None };
        if native_pass.is_none() && self.makeup.is_none() {
            self.makeup = Some(MakeupPass::new(ctx)?);
        }
        let pass = native_pass.as_deref().or(self.makeup.as_ref()).unwrap();
        let assets = self.assets.as_ref().unwrap();
        let resources = MakeupResources {
            curves: &assets[0].texture,
            contour: &assets[1].texture,
            catchlight_raw: &scratch[0],
            catchlight_horizontal: &scratch[1],
        };
        let (face, semantics) = portrait.masks();
        let node = pass.prepare_with_slot_mask(
            ctx,
            pool,
            &mut self.registry,
            params,
            MakeupInputs {
                masks: Some(MakeupMasks {
                    face,
                    semantics,
                    active_face: portrait.active_face,
                    has_coverage: portrait.has_coverage,
                }),
                geometry: Some(coordinates),
                poses: portrait.poses,
                eye_highlight: portrait.eye_highlight.as_deref(),
                statistics: Default::default(),
                revision_hash: key.sidecars,
            },
            Some(resources),
            portrait.selected_slot_mask,
            portrait.eyelight.as_deref(),
        )?;
        batch.reserve_buffers(pool, node.buffer_bytes())?;
        node.encode(&ctx.device, encoder.as_mut().unwrap(), input, &output)?;
        // The next frame starts after final readback, so this registry cannot change mid-submit.
        drop(node);
        ctx.check()?;
        pending.push(Pending {
            key,
            main: output.clone(),
            auxiliary: vec![],
        });
        stats.dispatches += plan.dispatches;
        stats.dirty.insert(key.node);
        Ok((output, key))
    }
}
