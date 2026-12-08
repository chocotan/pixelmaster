//! One cached full-canvas boundary around the approved native byte DAG.
use super::*;
use crate::passes::portrait_beauty::{
    composition::{sidecar_hash, CallerReservation, CompositionInputs, CompositionNode, CompositionPass, CompositionPlan},
    correction::{CorrectionKey, InpaintProtection}, moisture::SourcePrecision,
    resource_plan::MaskCoverage, unification::SemanticPackedMask, BeautyInputs, NativeArithmetic,
};
use crate::sidecars::portrait::BeautyFrame;
use crate::uniforms::beauty::BeautyParams;
#[derive(Default)]
pub(in crate::core_pipeline) struct BeautyStage { pass: Option<CompositionPass> }
impl BeautyStage {
    pub fn frame(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        batch: &mut Batch, encoder: &mut Option<wgpu::CommandEncoder>,
        pending: &mut Vec<Pending>, stats: &mut GraphStats, params: &BeautyParams,
        portrait: Option<&PortraitFrame>, sidecars: Option<&BeautyFrame>,
        coordinates: &wgpu::Texture, geometry_key: NodeKey, input: &wgpu::Texture,
        upstream: NodeKey, roi: NodeRoi,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(portrait) = portrait.filter(|p| p.has_coverage && !params.is_identity()) else {
            stats.bypasses += 1;
            return Ok((input.clone(), upstream));
        };
        let plan = CompositionPlan::new(roi.width, roi.height, params, MaskCoverage::Present)?;
        if plan.is_identity() { stats.bypasses += 1; return Ok((input.clone(), upstream)); }
        ensure!(roi.origin_x == 0 && roi.origin_y == 0 && [roi.width, roi.height] == [roi.canvas_width, roi.canvas_height], "S3 requires a full-canvas checkpoint; 100MP tiled S3 is not supported");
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
        };
        let key = NodeKey {
            node: NodeId::PortraitBeauty, upstream: upstream.fingerprint(),
            parameters: fingerprint(&bytemuck::bytes_of(params)),
            sidecars: sidecar_hash(correction, sk, precision, NativeArithmetic::CanonicalSse41), roi,
        };
        if let Some(cached) = graph.cache.get(key) { stats.hits += 1; return Ok((cached, key)); }
        let output = batch.acquire(ctx, pool, graph, [roi.width, roi.height], wgpu::TextureFormat::Rgba32Float, PROTECTED)?;
        if self.pass.is_none() { self.pass = Some(CompositionPass::with_output_format_and_arithmetic(&ctx.device, wgpu::TextureFormat::Rgba32Float, NativeArithmetic::CanonicalSse41)?); ctx.check()?; }
        // Input/output/fields are live PoolTextures; mask/lookup/semantic buffers are
        // charged by SidecarStore. Staging is already reserved by Core before this call.
        let caller = CallerReservation::for_inputs(input, &output, &inputs, 0)?;
        pool.trim(true);
        let allocation = loop {
            match plan.allocate_borrowing(&ctx.device, pool, correction, caller, caller) {
                Ok(allocation) => break allocation,
                Err(error) => if !graph.cache.evict_oldest(PROTECTED, pool) { return Err(error); },
            }
        };
        let encoded = (|| {
            let node = CompositionNode::new(self.pass.as_ref().unwrap(), &plan, inputs, Some(&allocation))?;
            debug_assert_eq!(node_key(&node, upstream, roi), key);
            node.encode(&ctx.device, encoder.as_mut().unwrap(), input, &output)
        })();
        if encoded.is_ok() { ctx.queue.submit([encoder.take().unwrap().finish()]); }
        else { drop(encoder.take()); ctx.queue.submit([]); }
        ctx.device.poll(wgpu::Maintain::Wait);
        let checked = ctx.check();
        allocation.release(pool)?;
        *encoder = Some(ctx.device.create_command_encoder(&Default::default()));
        encoded?; checked?;
        pending.push(Pending { key, main: output.clone(), auxiliary: vec![] });
        stats.dispatches += u32::try_from(plan.dispatch_count())?;
        stats.dirty.insert(key.node);
        Ok((output, key))
    }
}
