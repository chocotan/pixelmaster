//! One cached full-canvas boundary around the approved native byte DAG.
use super::*;
use crate::passes::portrait_beauty::{
    composition::{sidecar_hash_with_canvas, sidecar_hash_with_hlf, CallerReservation, CompositionInputs, CompositionNode, CompositionPass, CompositionPlan},
    correction::{CorrectionKey, InpaintProtection}, hlf_math::{project_face_hlf_regions, FaceHlfPlan}, moisture::SourcePrecision,
    resource_plan::MaskCoverage, unification::SemanticPackedMask, BeautyInputs, NativeArithmetic,
};
use crate::sidecars::portrait::BeautyFrame;
use crate::uniforms::beauty::BeautyParams;
#[derive(Default)]
pub(in crate::core_pipeline) struct BeautyStage { pass: Option<CompositionPass> }
impl BeautyStage {
    pub(crate) fn prewarm(&mut self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<bool> {
        if self.pass.is_some() {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        let delta = CompositionPass::immutable_asset_bytes();
        pool.reserve_pipeline_asset_delta(delta)?;
        let pass = ctx.with_validation_scope("S3 composition", |device, _| {
            CompositionPass::with_output_format_and_arithmetic_cached(
                device,
                wgpu::TextureFormat::Rgba32Float,
                NativeArithmetic::CanonicalSse41,
                ctx.pipeline_cache(),
            )
        });
        match pass {
            Ok(pass) => {
                ctx.mark_pipeline_cache_dirty();
                self.pass = Some(pass);
                eprintln!("[portrait_prepare] phase=beauty_pipeline built=true wall_ms={:.6} immutable_bytes={delta}",
                    started.elapsed().as_secs_f64() * 1000.0);
                Ok(true)
            }
            Err(error) => {
                pool.rollback_pipeline_asset_delta(delta);
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        batch: &mut Batch, encoder: &mut Option<wgpu::CommandEncoder>,
        pending: &mut Vec<Pending>, stats: &mut GraphStats, params: &BeautyParams,
        overrides: &pm_render_contract::SkinTextureOverrides,
        portrait: Option<&PortraitFrame>, sidecars: Option<&BeautyFrame>,
        coordinates: &wgpu::Texture, geometry_key: NodeKey, input: &wgpu::Texture,
        upstream: NodeKey, roi: NodeRoi, full_size: [u32; 2], crop_affine: Option<[f32; 6]>,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(portrait) = portrait.filter(|p| p.has_beauty_coverage() && (!params.is_identity() || overrides.iter().any(Option::is_some))) else {
            stats.bypasses += 1;
            return Ok((input.clone(), upstream));
        };
        let face_hlf = match sidecars.and_then(|s| s.hlf_regions.as_deref().map(|r| (r, s.hlf_revision, s.hlf_mask.is_some(), s.hlf_body_planned))) {
            Some((regions, revision, has_mask, body_planned)) if regions.is_empty() || has_mask => project_face_hlf_regions(
                regions,
                full_size,
                [roi.canvas_width, roi.canvas_height],
                [roi.origin_x, roi.origin_y],
                [roi.width, roi.height],
                crop_affine,
                revision,
                body_planned,
            ),
            _ => FaceHlfPlan::LegacyFullFrame,
        };
        let plan = CompositionPlan::with_skin_texture(
            roi.width,
            roi.height,
            roi.canvas_width,
            roi.canvas_height,
            params,
            MaskCoverage::Present,
            true,
            face_hlf.clone(),
            [roi.origin_x, roi.origin_y],
            portrait.skin_texture.as_deref(),
            overrides,
            crop_affine,
        )?;
        if plan.is_identity() { stats.bypasses += 1; return Ok((input.clone(), upstream)); }
        ensure!(
            roi.origin_x.checked_add(roi.width).is_some_and(|x1| x1 <= roi.canvas_width)
                && roi.origin_y.checked_add(roi.height).is_some_and(|y1| y1 <= roi.canvas_height)
                && pm_render_contract::RenderExtent::preview(roi.width, roi.height).is_ok(),
            "S3 requires a full-canvas checkpoint; 100MP tiled S3 is not supported"
        );
        let sidecars = sidecars.ok_or_else(|| anyhow::anyhow!("S3 source mask/repair occupancy missing"))?;
        let precision = match input.format() {
            wgpu::TextureFormat::Rgba32Float => SourcePrecision::LinearRgba32,
            wgpu::TextureFormat::Rgba16Float => SourcePrecision::LinearRgba16,
            _ => anyhow::bail!("S3 requires scene-linear F16/F32 input"),
        };
        let sk = portrait.statistics_key;
        let correction = CorrectionKey {
            source_id: sk.source_id, source_revision: sk.source_revision,
            mask_revision: portrait.mask_revision, geometry_revision: geometry_key.fingerprint(),
            repair_revision: sidecars.repair_revision, canvas: [roi.width, roi.height],
        };
        let inputs = CompositionInputs {
            beauty: BeautyInputs {
                face_mask: Some(&sidecars.mask), source_fields: Some(coordinates), coverage: MaskCoverage::Present,
                mask_revision: correction.mask_revision, geometry_revision: correction.geometry_revision,
                canvas: correction.canvas, tile_origin: [0, 0],
            },
            source_precision: precision, key: correction,
            inpaint: Some(InpaintProtection { occupancy: &sidecars.occupancy, key: correction }),
            statistics: portrait.beauty_statistics.as_deref(), statistics_key: sk,
            semantics: portrait.masks().1.map(|s| SemanticPackedMask {
                buffer: s.buffer, extent: [s.metadata.width, s.metadata.height], key: sk,
            }),
            hlf_mask: plan.uses_hlf_mask().then(|| sidecars.hlf_mask.as_ref()).flatten(),
        };
        let key = NodeKey {
            node: NodeId::PortraitBeauty, upstream: upstream.fingerprint(),
            parameters: fingerprint(&bytemuck::bytes_of(params)),
            sidecars: sidecar_hash_with_hlf(correction, sk, precision, NativeArithmetic::CanonicalSse41, [roi.canvas_width, roi.canvas_height], &face_hlf) ^ plan.skin_revision, roi,
        };
        if let Some(cached) = graph.cache.get(key) { stats.hits += 1; return Ok((cached, key)); }
        let output = batch.acquire(ctx, pool, graph, [roi.width, roi.height], wgpu::TextureFormat::Rgba32Float, PROTECTED)?;
        self.prewarm(ctx, pool)?;
        // Input/output/fields are live PoolTextures; mask/lookup/semantic buffers are
        // charged by SidecarStore. Staging is already reserved by Core before this call.
        let caller = CallerReservation::for_inputs(input, &output, &inputs, 0)?;
        let reference_key = NodeKey { node: NodeId::PortraitReferences, upstream: upstream.fingerprint(), parameters: 0,
            sidecars: sidecar_hash_with_canvas(correction, sk, precision, NativeArithmetic::CanonicalSse41, [roi.canvas_width, roi.canvas_height]), roi };
        let cached_references = graph.cache.get(reference_key).and_then(|source| {
            let rest: Option<Vec<_>> = (0..7).map(|i| graph.cache.auxiliary(reference_key,i)).collect();
            rest.map(|mut textures| {textures.insert(0,source);textures.try_into().unwrap()})
        });
        let references_ready = cached_references.is_some();
        let references: [wgpu::Texture;8] = if let Some(textures)=cached_references {stats.hits+=1;textures} else {
            let mut textures=Vec::new();
            for _ in 0..8 {textures.push(batch.acquire(ctx,pool,graph,[roi.width,roi.height],wgpu::TextureFormat::Rgba8Uint,PROTECTED)?);}
            textures.try_into().unwrap()
        };
        let allocation = loop {
            match plan.allocate_borrowing(&ctx.device, pool, correction, caller, caller) {
                Ok(allocation) => break allocation,
                Err(error) => if !graph.cache.evict_oldest(PROTECTED, pool) { return Err(error); },
            }
        };
        let encoded = (|| {
            let node = CompositionNode::new(self.pass.as_ref().unwrap(), &plan, inputs, Some(&allocation))?;
            debug_assert_eq!(node_key(&node, upstream, roi), key);
            node.encode_cached(&ctx.device, encoder.as_mut().unwrap(), input, &output, &references, references_ready)
        })();
        batch.retain_composition(allocation);
        let dispatch = encoded?;
        if !references_ready {
            pending.push(Pending {key:reference_key,main:references[0].clone(),auxiliary:references[1..].to_vec()});
            stats.dirty.insert(NodeId::PortraitReferences);
        }
        pending.push(Pending { key, main: output.clone(), auxiliary: vec![] });
        if let crate::passes::portrait_beauty::BeautyDispatch::Encoded {dispatches}=dispatch {stats.dispatches+=u32::from(dispatches);}
        stats.dirty.insert(key.node);
        Ok((output, key))
    }
}
