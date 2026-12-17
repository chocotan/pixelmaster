use crate::core_pipeline::CorePipeline;
use crate::core_resources::Batch;
use crate::graph::node::{fingerprint, NodeId, NodeKey, NodeRoi};
use crate::graph::{GraphStats, RenderGraph};
use crate::passes::retouch_composite::{
    RetouchCompositeOp, RetouchCompositePass, RetouchKeepTextureInputs, RetouchKeepTexturePass,
    RetouchKeepTextureStage, RetouchPipelineStage, TransferL3Inputs, TransferL3Pass,
};
use crate::texture_pool::TexturePool;
use crate::GpuContext;
use anyhow::{ensure, Result};

fn ensure_transfer_l3_pass(
    slot: &mut Option<TransferL3Pass>, scope: &str, fmt: wgpu::TextureFormat, ctx: &GpuContext,
) -> Result<()> {
    if slot.is_none() {
        *slot = Some(ctx.with_validation_scope(scope, |d, _| {
            TransferL3Pass::with_format_cached(d, fmt, ctx.pipeline_cache())
        })?);
        ctx.mark_pipeline_cache_dirty();
    }
    Ok(())
}

fn ensure_retouch_composite_pass(
    slot: &mut Option<RetouchCompositePass>, scope: &str, fmt: wgpu::TextureFormat,
    ctx: &GpuContext, pool: &mut TexturePool,
) -> Result<()> {
    if slot.is_none() {
        let delta = RetouchCompositePass::IMMUTABLE_ASSET_BYTES;
        pool.reserve_pipeline_asset_delta(delta)?;
        let built = ctx.with_validation_scope(scope, |d, _| {
            RetouchCompositePass::with_format_cached(d, fmt, ctx.pipeline_cache())
        });
        match built {
            Ok(p) => {
                *slot = Some(p);
                ctx.mark_pipeline_cache_dirty();
            }
            Err(e) => {
                pool.rollback_pipeline_asset_delta(delta);
                return Err(e);
            }
        }
    }
    Ok(())
}

fn ensure_retouch_keep_texture_pass(
    slot: &mut Option<RetouchKeepTexturePass>, fmt: wgpu::TextureFormat,
    ctx: &GpuContext, pool: &mut TexturePool,
) -> Result<()> {
    if slot.is_none() {
        let delta = RetouchKeepTexturePass::IMMUTABLE_ASSET_BYTES;
        pool.reserve_pipeline_asset_delta(delta)?;
        let built = ctx.with_validation_scope("RetouchKeepTexture", |d, _| {
            RetouchKeepTexturePass::with_format_cached(d, fmt, ctx.pipeline_cache())
        });
        match built {
            Ok(p) => {
                *slot = Some(p);
                ctx.mark_pipeline_cache_dirty();
            }
            Err(e) => {
                pool.rollback_pipeline_asset_delta(delta);
                return Err(e);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_retouch_ops_before_s3(
    ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph, batch: &mut Batch,
    encoder: &mut wgpu::CommandEncoder, stats: &mut GraphStats, pass: &RetouchCompositePass,
    keep_pass: Option<&RetouchKeepTexturePass>, current: wgpu::Texture, roi: NodeRoi,
    fmt: wgpu::TextureFormat, protected: &[NodeId], retouch: &RetouchPipelineStage<'_>,
    active_kt: Option<&RetouchKeepTextureStage<'_>>,
) -> Result<wgpu::Texture> {
    let size = [roi.width, roi.height];
    let (ox, oy) = (roi.origin_x as i32, roi.origin_y as i32);
    let mut local_descs = Vec::with_capacity(retouch.ops.len());
    for op in retouch.ops {
        let mut desc = op.desc;
        desc.roi_rect[0] -= ox;
        desc.roi_rect[1] -= oy;
        desc.roi_rect[2] -= ox;
        desc.roi_rect[3] -= oy;
        local_descs.push(desc);
    }
    let local_ops: Vec<RetouchCompositeOp<'_>> = local_descs
        .iter()
        .zip(retouch.ops)
        .map(|(&desc, op)| RetouchCompositeOp { desc, atlas: op.atlas })
        .collect();

    let ping = batch.acquire(ctx, pool, graph, size, fmt, protected)?;
    let pong = if local_ops.len() > 1 || active_kt.is_some() {
        Some(batch.acquire(ctx, pool, graph, size, fmt, protected)?)
    } else {
        None
    };
    pass.encode_patch(
        &ctx.device, encoder, &current, &ping, &local_ops[0].desc, local_ops[0].atlas,
        retouch.color_space,
    )?;
    stats.dispatches += 1;

    if let Some(kt) = active_kt.filter(|k| k.after_op_index == 0) {
        let pong_tex = pong.as_ref().unwrap();
        let face_mask = kt.face_mask.or(local_ops[0].atlas.mask.as_ref());
        let mask_roi_rect = kt.face_mask.is_none().then_some(local_ops[0].desc.roi_rect);
        keep_pass.unwrap().encode(
            &ctx.device,
            encoder,
            &RetouchKeepTextureInputs {
                post_ng: &ping,
                pre_ng: (!kt.is_soften()).then_some(&current),
                face_mask,
                mask_roi_rect,
                ng_degree: kt.ng_degree,
                keep_texture: kt.keep_texture,
                color_space: retouch.color_space,
            },
            pong_tex,
        )?;
        stats.dispatches += 1;
        if local_ops.len() == 1 {
            Ok(pong_tex.clone())
        } else {
            let in_pong = pass.encode_sequence(
                &ctx.device, encoder, pong_tex, &ping, &local_ops[1..], retouch.color_space,
            )?;
            stats.dispatches += (local_ops.len() - 1) as u32;
            Ok(if in_pong { pong_tex.clone() } else { ping })
        }
    } else if local_ops.len() == 1 {
        Ok(ping)
    } else {
        let pong_tex = pong.as_ref().unwrap();
        let pre_snap = if active_kt.is_some_and(|k| !k.is_soften()) {
            Some(batch.acquire(ctx, pool, graph, size, fmt, protected)?)
        } else {
            None
        };
        let tail_kt = active_kt.map(|k| RetouchKeepTextureStage {
            after_op_index: k.after_op_index - 1,
            ng_degree: k.ng_degree,
            keep_texture: k.keep_texture,
            face_mask: k.face_mask,
        });
        let in_ping = if let Some(kp) = keep_pass {
            pass.encode_sequence_with_keep_texture(
                &ctx.device, encoder, kp, &ping, pong_tex, pre_snap.as_ref(), &local_ops[1..],
                retouch.color_space, tail_kt.as_ref(),
            )?
        } else {
            pass.encode_sequence(
                &ctx.device, encoder, &ping, pong_tex, &local_ops[1..], retouch.color_space,
            )?
        };
        stats.dispatches += (local_ops.len() - 1 + usize::from(active_kt.is_some())) as u32;
        Ok(if in_ping { ping } else { pong_tex.clone() })
    }
}

impl CorePipeline {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_retouch_before_s3(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        batch: &mut Batch, encoder: &mut wgpu::CommandEncoder, stats: &mut GraphStats,
        working: &wgpu::Texture, mut working_key: NodeKey, roi: NodeRoi,
        retouch: Option<&RetouchPipelineStage<'_>>,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(retouch) = retouch.filter(|r| !r.ops.is_empty() || r.l3_transfer.is_some()) else {
            ensure!(
                keep_texture.is_none_or(|kt| !kt.is_active()),
                "RetouchKeepTextureStage requires active retouch ops"
            );
            return Ok((working.clone(), working_key));
        };
        let fmt = working.format();
        let size = [roi.width, roi.height];
        let protected = [NodeId::SourcePyramid, NodeId::GeomWarp, NodeId::DenoiseDehaze];
        let mut current = working.clone();
        if let Some(l3) = retouch.l3_transfer {
            let pass = match fmt {
                wgpu::TextureFormat::Rgba16Float => {
                    ensure_transfer_l3_pass(&mut self.transfer_l3, "TransferL3", fmt, ctx)?;
                    self.transfer_l3.as_ref().unwrap()
                }
                wgpu::TextureFormat::Rgba32Float => {
                    ensure_transfer_l3_pass(&mut self.transfer_l3_f32, "TransferL3F32", fmt, ctx)?;
                    self.transfer_l3_f32.as_ref().unwrap()
                }
                _ => anyhow::bail!("TransferL3Pass unsupported Core working format"),
            };
            let dst = batch.acquire(ctx, pool, graph, size, fmt, &protected)?;
            pass.encode(
                &ctx.device,
                encoder,
                &TransferL3Inputs {
                    l1_base: l3.l1_base,
                    l2_retouched: l3.l2_retouched,
                    l3_live: &current,
                    l2_offset: l3.l2_offset,
                    clean_neighborhood: l3.clean_neighborhood,
                    color_space: retouch.color_space,
                },
                &dst,
            )?;
            stats.dispatches += 1;
            working_key.sidecars = fingerprint(&(working_key.sidecars, l3.revision_fingerprint));
            current = dst;
        }
        let active_kt = keep_texture.filter(|kt| kt.is_active());
        if let Some(kt) = active_kt {
            ensure!(
                kt.after_op_index < retouch.ops.len(),
                "RetouchKeepTextureStage after_op_index {} out of bounds (ops.len() = {})",
                kt.after_op_index,
                retouch.ops.len()
            );
        }
        if !retouch.ops.is_empty() {
            match fmt {
                wgpu::TextureFormat::Rgba16Float => {
                    ensure_retouch_composite_pass(
                        &mut self.retouch_composite, "RetouchComposite", fmt, ctx, pool,
                    )?;
                    if active_kt.is_some() {
                        ensure_retouch_keep_texture_pass(
                            &mut self.retouch_keep_texture, fmt, ctx, pool,
                        )?;
                    }
                }
                wgpu::TextureFormat::Rgba32Float => {
                    ensure_retouch_composite_pass(
                        &mut self.retouch_composite_f32, "RetouchCompositeF32", fmt, ctx, pool,
                    )?;
                    if active_kt.is_some() {
                        ensure_retouch_keep_texture_pass(
                            &mut self.retouch_keep_texture_f32, fmt, ctx, pool,
                        )?;
                    }
                }
                _ => anyhow::bail!("RetouchCompositePass unsupported Core working format"),
            }
            let (pass, keep_pass) = match fmt {
                wgpu::TextureFormat::Rgba16Float => (
                    self.retouch_composite.as_ref().unwrap(),
                    active_kt.and_then(|_| self.retouch_keep_texture.as_ref()),
                ),
                wgpu::TextureFormat::Rgba32Float => (
                    self.retouch_composite_f32.as_ref().unwrap(),
                    active_kt.and_then(|_| self.retouch_keep_texture_f32.as_ref()),
                ),
                _ => unreachable!(),
            };
            current = encode_retouch_ops_before_s3(
                ctx, pool, graph, batch, encoder, stats, pass, keep_pass, current, roi, fmt,
                &protected, retouch, active_kt,
            )?;
        }
        working_key.sidecars = fingerprint(&(
            working_key.sidecars,
            retouch.revision_fingerprint,
            active_kt.map(|k| (k.after_op_index, k.ng_degree.to_bits(), k.keep_texture.to_bits())),
        ));
        Ok((current, working_key))
    }
}
