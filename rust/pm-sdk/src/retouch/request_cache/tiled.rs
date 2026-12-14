use super::{
    codec::tiled_payload_bytes,
    identity::{
        compute_preview_endpoint_manifest_identity, compute_tiled_block_manifest_identity,
        PayloadKind,
    },
    recover_cache_error,
    store::get_tiled,
    writer::WritePayload,
    CacheWorkTimer, PersistentStageCtx, RequestCachePhase,
};
use crate::retouch::{
    registry::{ExecKind, StageId},
    Pixels, TiledBlockKey, View, CORE, HALO,
};
use crate::Session;
use anyhow::Result;
use std::sync::Arc;

impl Session {
    pub(in crate::retouch) fn try_load_persistent_tiled_stage(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        exec_pos: usize,
        x: u32,
        y: u32,
        geom_key: &str,
        expected_up: &[f32],
    ) -> Result<Option<Pixels>> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() {
            return Ok(None);
        }
        let Some(store) = self.cache_hub.store().cloned() else {
            return Ok(None);
        };
        let Some(stage_id) = StageId::from_index(stage) else {
            return Ok(None);
        };
        let mask_slot = match stage_id.spec().exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            ExecKind::RoiPatch { .. } => return Ok(None),
        };
        let (need_rect, cw, ch, origin) = {
            let Some(cache) = self.retouch.cache_mut(ctx.view) else {
                return Ok(None);
            };
            let (need_rect, _) = crate::retouch::render::compute_tiled_need_rect(
                ctx.view,
                exec_pos,
                stage,
                x,
                y,
                ctx.strengths,
                cache,
                ctx.any_features,
            );
            (need_rect, cache.base.width, cache.base.height, cache.origin)
        };

        match ctx.view {
            View::Preview | View::Comparison => {
                let roi_manifest_identity = compute_preview_endpoint_manifest_identity(
                    ctx.canvas,
                    need_rect,
                    mask_slot,
                    "preview_tiled_f32rgb",
                );
                let key = self.build_persistent_key(
                    ctx,
                    stage,
                    expected_up,
                    "preview_tiled_f32rgb",
                    PayloadKind::EndpointRgb,
                    roi_manifest_identity,
                );
                self.cancel.check()?;
                let Some(key) = key else {
                    return Ok(None);
                };
                let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
                let rgb = recover_cache_error(
                    get_tiled(
                        PayloadKind::EndpointRgb,
                        &self.material_cache(),
                        &store,
                        &key,
                        cw,
                        ch,
                        &|| self.cancel.check(),
                        Some(crate::execution::request_observation(self)),
                    ),
                    &self.cancel,
                )?
                .flatten();
                Ok(rgb.map(|rgb| Pixels::Memory(Arc::new(rgb))))
            }
            View::Region { .. } => {
                // Hydrate cached CORE blocks from RequestCache into in-memory `tiled_block_cache`
                // so region tiles avoid ONNX re-inference across restarts cleanly.
                let Some([nl, nt, nr, nb]) = need_rect else {
                    return Ok(None);
                };
                if nr <= nl || nb <= nt {
                    return Ok(None);
                }
                let up_bits = crate::retouch::dependency_bits(expected_up);
                let [cx, cy] = origin;
                let (g_nl, g_nt, g_nr, g_nb) = (cx + nl, cy + nt, cx + nr, cy + nb);
                let mut missing_any = false;
                let mut gy = (g_nt / CORE) * CORE;
                while gy < g_nb {
                    let gy_cell_end = (gy + CORE).min(ctx.full.1);
                    let mut gx = (g_nl / CORE) * CORE;
                    while gx < g_nr {
                        self.cancel.check()?;
                        let gx_cell_end = (gx + CORE).min(ctx.full.0);
                        let bkey = TiledBlockKey {
                            geom_key: geom_key.to_string(),
                            stage,
                            upstream: up_bits.clone(),
                            gx,
                            gy,
                        };
                        if !self.retouch.tiled_block_cache.contains_key(&bkey) {
                            let blk_w = gx_cell_end - gx;
                            let blk_h = gy_cell_end - gy;
                            let roi_id = compute_tiled_block_manifest_identity(
                                ctx.full.0, ctx.full.1, gx, gy, blk_w, blk_h, CORE, HALO,
                            );
                            if let Some(key) = self.build_persistent_key(
                                ctx,
                                stage,
                                expected_up,
                                "region_block_f32rgb",
                                PayloadKind::TiledBlockRgb,
                                roi_id,
                            ) {
                                self.cancel.check()?;
                                let _timing = CacheWorkTimer::new(
                                    &self.cache_hub,
                                    RequestCachePhase::Restore,
                                );
                                if let Some(blk) = recover_cache_error(
                                    get_tiled(
                                        PayloadKind::TiledBlockRgb,
                                        &self.material_cache(),
                                        &store,
                                        &key,
                                        blk_w,
                                        blk_h,
                                        &|| self.cancel.check(),
                                        Some(crate::execution::request_observation(self)),
                                    ),
                                    &self.cancel,
                                )?
                                .flatten()
                                {
                                    self.retouch.insert_tiled_block(bkey, Arc::new(blk));
                                } else {
                                    missing_any = true;
                                }
                            } else {
                                missing_any = true;
                            }
                        }
                        gx += CORE;
                    }
                    gy += CORE;
                }
                self.cancel.check()?;
                if missing_any {
                    return Ok(None);
                }
                let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
                // All blocks covering `need_rect` are hydrated in `tiled_block_cache`; assemble StageData::Full
                // directly without touching `model_mut` or loading ANY ONNX model!
                let Some(n) = (cw as usize)
                    .checked_mul(ch as usize)
                    .and_then(|n| n.checked_mul(3))
                else {
                    return Ok(None);
                };
                let mut pixels = vec![0.0f32; n];
                let mut gy = (g_nt / CORE) * CORE;
                while gy < g_nb {
                    let gy_cell_end = (gy + CORE).min(ctx.full.1);
                    let iy0 = gy.max(g_nt) - cy;
                    let iy1 = gy_cell_end.min(g_nb) - cy;
                    let mut gx = (g_nl / CORE) * CORE;
                    while gx < g_nr {
                        let gx_cell_end = (gx + CORE).min(ctx.full.0);
                        let ix0 = gx.max(g_nl) - cx;
                        let ix1 = gx_cell_end.min(g_nr) - cx;
                        if ix1 > ix0 && iy1 > iy0 {
                            let bkey = TiledBlockKey {
                                geom_key: geom_key.to_string(),
                                stage,
                                upstream: up_bits.clone(),
                                gx,
                                gy,
                            };
                            let Some(cached) = self.retouch.tiled_block_cache.get(&bkey) else {
                                return Ok(None);
                            };
                            let blk_w = (gx_cell_end - gx) as usize;
                            let copy_w = (ix1 - ix0) as usize;
                            let sx0 = (cx + ix0 - gx) as usize;
                            let sy0 = (cy + iy0 - gy) as usize;
                            for py in iy0..iy1 {
                                self.cancel.check()?;
                                let from = ((sy0 + (py - iy0) as usize) * blk_w + sx0) * 3;
                                let to = (py as usize * cw as usize + ix0 as usize) * 3;
                                pixels[to..to + copy_w * 3]
                                    .copy_from_slice(&cached[from..from + copy_w * 3]);
                            }
                        }
                        gx += CORE;
                    }
                    gy += CORE;
                }
                self.cancel.check()?;
                Ok(Some(Pixels::Memory(Arc::new(pixels))))
            }
            View::Full => Ok(None),
        }
    }

    // Only immutable in-memory allocations are queued; disk-backed endpoints keep their existing fallback.
    pub(in crate::retouch) fn persist_tiled_stage_if_settled(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        need_rect: Option<[u32; 4]>,
        expected_up: &[f32],
        full_pixels: &Pixels,
        new_blocks: &[(TiledBlockKey, Arc<Vec<f32>>)],
    ) -> Result<()> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() {
            return Ok(());
        }
        let Some(writer) = self.cache_hub.sparse_persistence() else {
            return Ok(());
        };
        let Some(stage_id) = StageId::from_index(stage) else {
            return Ok(());
        };
        let mask_slot = match stage_id.spec().exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            ExecKind::RoiPatch { .. } => return Ok(()),
        };
        match ctx.view {
            View::Preview | View::Comparison => {
                if let Pixels::Memory(rgb) = full_pixels {
                    if recover_cache_error(
                        tiled_payload_bytes(ctx.canvas.0, ctx.canvas.1, rgb.len())
                            .and_then(|bytes| writer.preflight(bytes)),
                        &self.cancel,
                    )?
                    .is_none()
                    {
                        return Ok(());
                    }
                    let roi_manifest_identity = compute_preview_endpoint_manifest_identity(
                        ctx.canvas,
                        need_rect,
                        mask_slot,
                        "preview_tiled_f32rgb",
                    );
                    if let Some(key) = self.build_persistent_key(
                        ctx,
                        stage,
                        expected_up,
                        "preview_tiled_f32rgb",
                        PayloadKind::EndpointRgb,
                        roi_manifest_identity,
                    ) {
                        self.cancel.check()?;
                        let _timing =
                            CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
                        recover_cache_error(
                            writer.enqueue_payload(
                                key,
                                WritePayload::TiledFull {
                                    width: ctx.canvas.0,
                                    height: ctx.canvas.1,
                                    rgb: Arc::clone(rgb),
                                },
                                &self.cancel,
                            ),
                            &self.cancel,
                        )?;
                    }
                }
            }
            View::Region { .. } => {
                for (bkey, blk) in new_blocks {
                    self.cancel.check()?;
                    let blk_w = (bkey.gx + CORE).min(ctx.full.0).saturating_sub(bkey.gx);
                    let blk_h = (bkey.gy + CORE).min(ctx.full.1).saturating_sub(bkey.gy);
                    if blk_w == 0 || blk_h == 0 {
                        continue;
                    }
                    if recover_cache_error(
                        tiled_payload_bytes(blk_w, blk_h, blk.len())
                            .and_then(|bytes| writer.preflight(bytes)),
                        &self.cancel,
                    )?
                    .is_none()
                    {
                        return Ok(());
                    }
                    let roi_id = compute_tiled_block_manifest_identity(
                        ctx.full.0, ctx.full.1, bkey.gx, bkey.gy, blk_w, blk_h, CORE, HALO,
                    );
                    if let Some(key) = self.build_persistent_key(
                        ctx,
                        stage,
                        expected_up,
                        "region_block_f32rgb",
                        PayloadKind::TiledBlockRgb,
                        roi_id,
                    ) {
                        self.cancel.check()?;
                        let _timing =
                            CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
                        recover_cache_error(
                            writer.enqueue_payload(
                                key,
                                WritePayload::TiledBlock {
                                    width: blk_w,
                                    height: blk_h,
                                    rgb: Arc::clone(blk),
                                },
                                &self.cancel,
                            ),
                            &self.cancel,
                        )?;
                    }
                }
            }
            View::Full => {}
        }
        self.cancel.check()
    }
}
