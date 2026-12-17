use super::*;
impl CorePipeline {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        store: Option<&mut SidecarStore>,
        records: &[LocalControlRecord],
        local_color_sidecars: Option<&crate::uniforms::local_color::LocalColorSidecars>,
        portrait_params: &crate::uniforms::portrait::PortraitParams,
        roi: NodeRoi,
        native: Option<(OutputContract, &NativeHdrParams)>,
    ) -> Result<CoreOutput> {
        self.run_with_retouch_and_keep_texture(
            ctx, pool, graph, staging, source, params, curves, store, records,
            local_color_sidecars, portrait_params, roi, native, None, None, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_retouch_and_keep_texture(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        mut store: Option<&mut SidecarStore>,
        records: &[LocalControlRecord],
        local_color_sidecars: Option<&crate::uniforms::local_color::LocalColorSidecars>,
        portrait_params: &crate::uniforms::portrait::PortraitParams,
        mut roi: NodeRoi,
        native: Option<(OutputContract, &NativeHdrParams)>,
        retouch: Option<&crate::passes::retouch_composite::RetouchPipelineStage<'_>>,
        keep_texture: Option<&crate::passes::retouch_composite::RetouchKeepTextureStage<'_>>,
        target: Option<&wgpu::Texture>,
    ) -> Result<CoreOutput> {
        let direct = target.is_some();
        let started = Instant::now();
        ctx.check_cancellation()?;
        let output_format = if native.is_some() { ExportFormat::HdrRgba32Float } else { ExportFormat::SdrRgba8 };
        let texture_format = if native.is_some() { wgpu::TextureFormat::Rgba32Float } else { wgpu::TextureFormat::Rgba8Unorm };
        graph.last_stats = GraphStats::default();
        ctx.check()?;
        pm_render_contract::RenderExtent::preview(roi.width, roi.height)?;
        ensure!(
            [roi.canvas_width, roi.canvas_height] == params.geometry.canvas_size
                && [roi.origin_x, roi.origin_y] == params.geometry.tile_origin,
            "core ROI must match geometry canvas/origin"
        );
        ensure!(
            params.geometry.full_size == [source.width, source.height],
            "geometry full size must match loaded source"
        );
        params.geometry.validate([roi.width, roi.height])?;
        portrait_params.validate()?;
        let s3_active=crate::passes::portrait_beauty::composition::native_enabled(&portrait_params.beauty);
        if let Some(target) = target {
            output::validate_target(target, roi)?;
            ensure!(native.is_none() && retouch.is_none() && keep_texture.is_none(),
                "display texture supports SDR grading only, not HDR or retouch");
            ensure!(portrait_params.is_identity() && !s3_active && params.geometry.portrait_blur == 0.
                && params.geometry.long_legs == 0., "display texture does not support portrait stages");
            if let Some(store) = store.as_deref() {
                // A resident geometry field uses the same S1 path as RGBA output.
                // Never rebuild a missing field or a repair on the display thread.
                ensure!((!store.has_warp() || store.warp_texture().is_some())
                    && store.repair_host().is_none_or(|b| b.header.patches.is_empty()),
                    "display texture needs resident geometry and no repair tools");
            }
        }
        let requested_roi = roi;
        let full_params = if s3_active {
            if pm_render_contract::RenderExtent::preview(roi.canvas_width, roi.canvas_height).is_ok() {
                let mut full = params.clone();
                full.geometry.tile_origin = [0, 0];
                roi = NodeRoi { origin_x: 0, origin_y: 0, width: roi.canvas_width, height: roi.canvas_height, ..roi };
                Some(full)
            } else if [requested_roi.width, requested_roi.height] != [roi.canvas_width, roi.canvas_height]
                && pm_render_contract::RenderExtent::preview(requested_roi.width, requested_roi.height).is_ok()
                && pm_render_contract::RenderExtent::source(roi.canvas_width, roi.canvas_height).is_ok()
            {
                // Bounded local S3 window for zoomed tiles on >25MP photos: pad ROI by up to 192px
                // while staying strictly inside `RenderExtent::preview` and `384 MiB` texture budget.
                const S3_ROI_HALO: u32 = 192;
                let hlf_halo = crate::passes::portrait_beauty::blur::hlf_halo(
                    roi.canvas_width,
                    roi.canvas_height,
                    &portrait_params.beauty,
                );
                let max_area = pm_render_contract::MAX_PREVIEW_PIXELS;
                let max_w = pm_render_contract::MAX_PREVIEW_WIDTH.min(roi.canvas_width);
                let max_h = pm_render_contract::MAX_PREVIEW_HEIGHT.min(roi.canvas_height);
                let mut halo = S3_ROI_HALO.max(hlf_halo);
                let (lx, ly, lw, lh) = loop {
                    let x0 = requested_roi.origin_x.saturating_sub(halo);
                    let y0 = requested_roi.origin_y.saturating_sub(halo);
                    let x1 = (requested_roi.origin_x + requested_roi.width + halo).min(roi.canvas_width);
                    let y1 = (requested_roi.origin_y + requested_roi.height + halo).min(roi.canvas_height);
                    let w = x1 - x0;
                    let h = y1 - y0;
                    if (w <= max_w && h <= max_h && u64::from(w) * u64::from(h) <= max_area) || halo == 0 {
                        break (x0, y0, w.min(max_w), h.min(max_h));
                    }
                    halo /= 2;
                };
                pm_render_contract::RenderExtent::preview(lw, lh)?;
                let mut local = params.clone();
                local.geometry.tile_origin = [lx, ly];
                roi = NodeRoi { origin_x: lx, origin_y: ly, width: lw, height: lh, ..roi };
                Some(local)
            } else {
                anyhow::bail!("S3 full-canvas checkpoint exceeds the supported product envelope; 100MP tiled S3 is not supported");
            }
        } else { None };
        let params = full_params.as_ref().unwrap_or(params);
        curves.validate()?;
        let need_portrait = s3_active || !portrait_params.skin.is_identity() || !portrait_params.makeup.is_identity();
        let mut portrait = if need_portrait {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.portraitStore", "backend.wgpu");
            store
                .as_deref_mut()
                .map(|s| s.portrait(ctx, pool, source, portrait_params.skin.active_face))
                .transpose()?
                .flatten()
        } else {
            None
        };
        ensure!(native.is_none() || portrait_params.is_identity() || portrait.is_some(),
            "active HDR portrait stages require source masks or explicit verified empty coverage");
        self.portrait.validate(portrait_params, portrait.as_ref())?;
        crate::uniforms::local::validate_records(records)?;
        let local_color =
            if let (Some(store), Some(sidecars)) = (store.as_deref_mut(), local_color_sidecars) {
                let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.localColor", "backend.wgpu");
                if direct {
                    local::validate_display_color(store, records, sidecars)?;
                }
                store.local_color(ctx, pool, source.identity, records, sidecars)?
            } else {
                None
            };
        let warp = if let Some(store) = store.as_deref_mut() {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.warpSidecar", "backend.wgpu");
            store.ensure_warp(ctx, pool, source.identity, [source.width, source.height])?;
            store
                .warp_texture()
                .map(|resource| (resource.texture.clone(), resource.revision))
        } else {
            None
        };
        let person = if params.geometry.portrait_blur > 0.1 {
            if let Some(store) = store.as_deref_mut() {
                store
                    .person_mask(ctx, pool, source.identity)?
                    .map(|view| (view.texture.clone(), view.revision))
            } else {
                None
            }
        } else {
            None
        };
        let beauty_sidecars = if s3_active && portrait.as_ref().is_some_and(|p| p.has_coverage) {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.beautySidecars", "backend.wgpu");
            store.as_deref_mut().map(|s| s.beauty_frame(ctx, pool, source)).transpose()?
        } else { None };
        let repair_revision=store.as_deref().map(|s|s.repair_epoch().map(|e|e.inpaint_revision)).transpose()?.unwrap_or(0);
        let repair=store.as_deref_mut().map(|s|s.repair_frame(ctx,pool)).transpose()?.flatten();
        let local = if let Some(store) = store.as_deref_mut() {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.localPrepare", "backend.wgpu");
            self.local.prepare(
                ctx,
                pool,
                graph,
                source,
                store,
                records,
                (roi.canvas_width, roi.canvas_height),
                native.is_some(),
                direct,
            )?
        } else {
            None
        };
        let mut tone = params.tone;
        let statistics = pm_render_contract::span_timing::measure(
            "wgpu.statistics",
            "backend.wgpu",
            || self.resources.statistics(source, pool),
        )?;
        tone.statistics = [statistics[0], statistics[1], statistics[2], 1.];
        tone.resources = [0; 4];
        tone.source[3]=f32::from(repair.is_some());
        tone.validate()?;
        let mut denoise = params.denoise;
        denoise.tone_high_ev = statistics[2];
        denoise.input_origin = [4, 4];
        denoise.padding = [0; 2];
        denoise.validate()?;
        let s2_active = denoise.luminance_amount != 0.
            || denoise.chroma_amount != 0.
            || denoise.dehaze != 0.
            || local.as_ref().is_some_and(|l| l.dehaze_active);
        // Conservative local guide dependency also covers local highlights/clarity at global zero.
        let need_tone = tone.needs_guide() || local.is_some() || repair.is_some();
        let halo = if s2_active || need_tone { 4 } else { 0 };
        let mut color = params.color;
        color.canvas = [
            roi.canvas_width as f32,
            roi.canvas_height as f32,
            roi.origin_x as f32,
            roi.origin_y as f32,
        ];
        color.guide_options[1] = 1.;
        color.validate()?;
        let need_coordinates = color.controls[3] != 0. || local_color.is_some();
        let read_size = [requested_roi.width, requested_roi.height];
        let prepared: Result<_> = pm_render_contract::span_timing::measure("wgpu.sourceUpload", "backend.wgpu", || {
            let wide = native.is_some() || source.is_f32() || portrait.as_ref().is_some_and(|p| p.has_coverage) || repair.is_some() || self.resources.alpha_wide();
            let (input, key, hit) = self.resources.source_for_output(ctx, pool, graph, source, roi, wide, direct)?;
            // S0 upload and offscreen readback are sequential. Keep existing ring
            // capacity charged, but reserve its growth only after the upload retires.
            if !direct {
                let projected = staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?;
                if pool.reserve_staging(projected).is_err() {
                    staging.trim();
                    pool.reserve_staging(0)?;
                    pool.reserve_staging(staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?)?;
                }
            }
            let guide = if s2_active || need_tone || color.controls[3] != 0. {
                Some(
                    self.resources
                        .guide(ctx, pool, graph, source, &self.denoise, direct)?,
                )
            } else {
                None
            };
            Ok((input, key, hit, guide))
        });
        let (input, source_key, source_hit, guide) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                if !direct { pool.reserve_staging(staging.allocated_bytes())?; }
                return Err(error);
            }
        };
        roi.mip = source_key.roi.mip;
        let mut prepared_state = Some((input, source_key, source_hit, guide));
        let portrait_has_coverage = portrait.as_ref().is_some_and(|p| p.has_coverage);
        let wide = native.is_some()
            || source.is_f32()
            || portrait_has_coverage
            || repair.is_some()
            || self.resources.alpha_wide();
        let s1_wide = native.is_some()
            || source.is_f32()
            || (portrait_has_coverage && (!s2_active || s3_active))
            || repair.is_some()
            || self.resources.alpha_wide();
        let need_guide = s2_active || need_tone || color.controls[3] != 0.;
        let mut batch = Batch::with_buffer_budget(native.is_some() || direct);
        let mut pending = Vec::new();
        let mut stats = GraphStats::default();
        if source_hit {
            stats.hits += 1;
        } else {
            stats.dirty.insert(NodeId::SourcePyramid);
        }
        let mut encoder = Some(ctx.device.create_command_encoder(&Default::default()));
        let size = [roi.width, roi.height];
        let result = (|| {
            let warp_tex = warp.as_ref().map(|(texture, revision)| {
                crate::passes::s1_geometry::GeometryTexture {
                    texture,
                    revision: *revision,
                }
            });
            let person_tex = person.as_ref().map(|(texture, revision)| {
                crate::passes::s1_geometry::GeometryTexture {
                    texture,
                    revision: *revision,
                }
            });
            let frame = {
                let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.geometryFrame", "backend.wgpu");
                let first_input = &prepared_state.as_ref().unwrap().0;
                let first_source_key = prepared_state.as_ref().unwrap().1;
                match self.geometry_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                encoder.as_mut().unwrap(),
                &mut pending,
                &mut stats,
                params,
                first_input,
                first_source_key,
                source,
                roi,
                halo,
                s1_wide,
                warp_tex,
                person_tex,
                repair.as_ref(),
                repair_revision,
                direct,
            ) {
                Ok(frame) => frame,
                Err(error) if direct => return Err(error),
                Err(first_err) => {
                    ctx.check_cancellation()?;
                    let err_msg = first_err.to_string();
                    if !(err_msg.contains("384 MiB")
                        || err_msg.contains("budget")
                        || err_msg.to_ascii_lowercase().contains("memory"))
                    {
                        return Err(first_err);
                    }
                    let Some(store_ref) = store.as_deref_mut() else {
                        return Err(first_err);
                    };
                    // Release heavy non-S1 caches (cached source proxies + 68-ch mask bank) and retry S1 once.
                    portrait = None;
                    prepared_state = None;
                    encoder = None;
                    std::mem::replace(&mut batch, Batch::with_buffer_budget(native.is_some()))
                        .finish(pool, false)?;
                    pending.clear();
                    stats = GraphStats::default();
                    self.resources.clear(pool);
                    graph.clear(pool);
                    staging.trim();
                    pool.reserve_staging(0)?;
                    store_ref.release_mask_banks(pool)?;
                    pool.trim(true);
                    let (retry_input, retry_key, retry_hit) =
                        self.resources.source(ctx, pool, graph, source, roi, wide)?;
                    let projected_retry =
                        staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?;
                    pool.reserve_staging(projected_retry)?;
                    roi.mip = retry_key.roi.mip;
                    if retry_hit {
                        stats.hits += 1;
                    } else {
                        stats.dirty.insert(NodeId::SourcePyramid);
                    }
                    encoder = Some(ctx.device.create_command_encoder(&Default::default()));
                    let retry_frame = self.geometry_frame(
                        ctx,
                        pool,
                        graph,
                        &mut batch,
                        encoder.as_mut().unwrap(),
                        &mut pending,
                        &mut stats,
                        params,
                        &retry_input,
                        retry_key,
                        source,
                        roi,
                        halo,
                        s1_wide,
                        warp_tex,
                        person_tex,
                        repair.as_ref(),
                        repair_revision,
                        false,
                    )?;
                    let retry_guide = if need_guide {
                        Some(self.resources.guide(ctx, pool, graph, source, &self.denoise, false)?)
                    } else {
                        None
                    };
                    if need_portrait {
                        portrait = store_ref.portrait(ctx, pool, source, portrait_params.skin.active_face)?;
                    }
                    prepared_state = Some((retry_input, retry_key, retry_hit, retry_guide));
                    retry_frame
                }
            }
            };
            let (ref input, _source_key, _source_hit, ref guide) = *prepared_state.as_ref().unwrap();
            let (working, working_key) = pm_render_contract::span_timing::measure("wgpu.denoiseFrame", "backend.wgpu", || self.denoise_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                encoder.as_mut().unwrap(),
                &mut pending,
                &mut stats,
                &frame,
                guide.as_ref(),
                &denoise,
                source,
                roi,
                s2_active,
                native.is_some() || s3_active,
                local.as_ref(),
            ))?;
            ctx.check_cancellation()?;
            let (working, working_key) = pm_render_contract::span_timing::measure("wgpu.retouchComposite", "backend.wgpu", || self.apply_retouch_before_s3(
                ctx,
                pool,
                graph,
                &mut batch,
                encoder.as_mut().unwrap(),
                &mut stats,
                &working,
                working_key,
                roi,
                retouch,
                keep_texture,
            ))?;
            let (working, working_key) = pm_render_contract::span_timing::measure("wgpu.beautyFrame", "backend.wgpu", || self.portrait.beauty.frame(
                ctx, pool, graph, &mut batch, &mut encoder, &mut pending, &mut stats,
                &portrait_params.beauty, portrait.as_ref(), beauty_sidecars.as_ref(),
                &frame.fields, frame.key, &working, working_key, roi,
            ))?;
            let (working, working_key) = pm_render_contract::span_timing::measure("wgpu.skinFrame", "backend.wgpu", || self.portrait.skin_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                &mut encoder,
                &mut pending,
                &mut stats,
                &portrait_params.skin,
                portrait.as_ref(),
                &frame.fields,
                frame.key,
                &working,
                working_key,
                roi,
            ))?;
            let (toned, tone_key, headroom) = pm_render_contract::span_timing::measure("wgpu.toneFrame", "backend.wgpu", || self.tone_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                encoder.as_mut().unwrap(),
                &mut pending,
                &mut stats,
                &frame,
                guide.as_ref(),
                &tone,
                roi,
                halo,
                &working,
                working_key,
                need_tone,
                local.as_ref(),
                native.map(|(_, hdr)| hdr),
            ))?;
            let headroom_key = tone_key;
            let (toned, tone_key) = pm_render_contract::span_timing::measure("wgpu.makeupFrame", "backend.wgpu", || self.portrait.makeup_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                &mut encoder,
                &mut pending,
                &mut stats,
                &portrait_params.makeup,
                portrait.as_ref(),
                &frame.fields,
                frame.key,
                &toned,
                tone_key,
                roi,
                if native.is_some() { crate::passes::beauty_makeup::MakeupBoundary::NativeDisplaySrgbF32 }
                    else { crate::passes::beauty_makeup::MakeupBoundary::LegacyLinearF16 },
            ))?;
            if native.is_some() && self.color_native.is_none() {
                self.color_native = Some(ctx.with_validation_scope("S7 native HDR", |device, _| {
                    ColorPass::new_native_hdr_cached(device, ctx.pipeline_cache())
                })?);
                ctx.mark_pipeline_cache_dirty();
            }
            let color_node = ColorNode {
                pass: if native.is_some() { self.color_native.as_ref().unwrap() } else { &self.color },
                params: &color,
                sidecars: curves,
                guide: guide.as_ref().unwrap_or(&input),
                coordinates: need_coordinates.then_some(&frame.fields),
                s1_alpha: (native.is_some() || self.resources.alpha_wide()).then_some((&frame.core, frame.key)),
                local: local_color.as_ref(),
                native: native.map(|(_, hdr)| (hdr, headroom.as_ref().unwrap(), headroom_key)),
            };
            let mut encode_color = |batch: &mut Batch, pool: &mut TexturePool, output: &wgpu::Texture| -> Result<()> {
                batch.reserve_buffers(pool, std::mem::size_of_val(&color) as u64
                    + (1538 + curves.curves.len() as u64 * 4) * 4 + 48
                    + if native.is_some() { std::mem::size_of::<NativeHdrParams>() as u64 } else { 0 })?;
                pm_render_contract::span_timing::measure("wgpu.colorEncode", "backend.wgpu", || {
                    color_node.encode(&ctx.device, encoder.as_mut().unwrap(), &toned, output)
                })?;
                stats.dispatches += 1;
                stats.dirty.insert(color_node.id());
                Ok(())
            };
            if let Some(target) = target {
                ensure!(read_size == size && requested_roi.origin_x == roi.origin_x
                    && requested_roi.origin_y == roi.origin_y, "display target cannot crop an expanded ROI");
                // The caller owns S7. Only the upstream nodes are eligible for publication.
                ctx.with_validation_scope("display texture", |_, _| encode_color(&mut batch, pool, target))?;
                ctx.check_cancellation()?;
                ctx.queue.submit([encoder.take().unwrap().finish()]);
                batch.retain_buffers(&ctx.queue);
                ctx.check()?;
                return Ok(None);
            }
            let color_key = node_key(&color_node, tone_key, roi);
            let output = if let Some(cached) = graph.cache.get(color_key) {
                stats.hits += 1;
                cached
            } else {
                let protected = [
                    NodeId::SourcePyramid,
                    NodeId::GeomWarp,
                    NodeId::DenoiseDehaze,
                    NodeId::PortraitReferences,
                    NodeId::ToneFields,
                    NodeId::PortraitBeauty,
                    NodeId::SkinToneLut,
                    NodeId::ToneExposureLocal,
                    NodeId::BeautyMakeup,
                ];
                let output = pm_render_contract::span_timing::measure("wgpu.outputAcquire", "backend.wgpu", || {
                    batch.acquire(
                        ctx,
                        pool,
                        graph,
                        size,
                        texture_format,
                        &protected,
                    )
                })?;
                encode_color(&mut batch, pool, &output)?;
                pending.push(Pending {
                    key: color_key,
                    main: output.clone(),
                    auxiliary: vec![],
                });
                output
            };
            let output = if read_size != size || requested_roi.origin_x != roi.origin_x || requested_roi.origin_y != roi.origin_y {
                let crop = batch.acquire(ctx, pool, graph, read_size, output.format(), &[
                    NodeId::SourcePyramid, NodeId::GeomWarp, NodeId::DenoiseDehaze,
                    NodeId::PortraitReferences, NodeId::ToneFields,
                    NodeId::PortraitBeauty, NodeId::SkinToneLut, NodeId::ToneExposureLocal,
                    NodeId::BeautyMakeup, NodeId::ColorGradeFinish,
                ])?;
                encoder.as_mut().unwrap().copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: &output, mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: requested_roi.origin_x - roi.origin_x,
                            y: requested_roi.origin_y - roi.origin_y,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All },
                    crop.as_image_copy(),
                    wgpu::Extent3d { width: read_size[0], height: read_size[1], depth_or_array_layers: 1 },
                );
                crop
            } else { output };
            ctx.check_cancellation()?;
            let rgba = pm_render_contract::span_timing::measure("wgpu.readbackWait", "backend.readback", || {
                staging.read_texture(
                    &ctx.device,
                    &ctx.queue,
                    encoder.take().unwrap(),
                    &output,
                    read_size[0],
                    read_size[1],
                )
            })?;
            ctx.check()?;
            ensure!(
                rgba.len() as u64 == u64::from(read_size[0]) * u64::from(read_size[1]) * output_format.bytes_per_pixel(),
                "incomplete core readback"
            );
            if let Some((output, _)) = native {
                let pixels = crate::export::TilePixels::Rgba32Float(rgba.chunks_exact(4)
                    .map(|v| f32::from_ne_bytes(v.try_into().unwrap())).collect());
                output.validate_pixels(&pixels, u64::from(read_size[0]) * u64::from(read_size[1]))?;
                Ok(Some(pixels))
            } else {
                Ok(Some(crate::export::TilePixels::Rgba8(rgba)))
            }
        })();
        pm_render_contract::span_timing::measure("wgpu.cacheCommit", "backend.wgpu", || -> Result<()> {
            drop(encoder);
            if result.is_ok() {
                for entry in pending {
                    let main = batch.take(&entry.main);
                    let auxiliary = entry.auxiliary.iter().map(|t| batch.take(t)).collect();
                    graph.cache.insert_bundle(entry.key, main, auxiliary, pool);
                }
                graph.last_stats = stats;
            } else {
                if !direct {
                    ctx.queue.submit([]);
                    ctx.device.poll(wgpu::Maintain::Wait);
                }
                graph.last_stats = GraphStats::default();
            }
            batch.finish(pool, result.is_ok())?;
            if !direct { pool.reserve_staging(staging.allocated_bytes())?; }
            Ok(())
        })?;
        let Some(pixels) = result? else { return Ok(CoreOutput::Submitted) };
        Ok(CoreOutput::Readback {
            pixels,
            width: read_size[0],
            height: read_size[1],
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.,
            mip: roi.mip,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_retouch_before_s3(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut wgpu::CommandEncoder,
        stats: &mut GraphStats,
        working: &wgpu::Texture,
        mut working_key: NodeKey,
        roi: NodeRoi,
        retouch: Option<&crate::passes::retouch_composite::RetouchPipelineStage<'_>>,
        keep_texture: Option<&crate::passes::retouch_composite::RetouchKeepTextureStage<'_>>,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        let Some(retouch) = retouch.filter(|r| !r.ops.is_empty() || r.l3_transfer.is_some()) else {
            ensure!(
                keep_texture.is_none_or(|kt| !kt.is_active()),
                "RetouchKeepTextureStage requires active retouch ops"
            );
            return Ok((working.clone(), working_key));
        };
        use crate::passes::retouch_composite::{
            RetouchCompositeOp, RetouchCompositePass, RetouchKeepTextureInputs,
            RetouchKeepTexturePass, RetouchKeepTextureStage, TransferL3Inputs, TransferL3Pass,
        };
        let fmt = working.format();
        let size = [roi.width, roi.height];
        let protected = [
            NodeId::SourcePyramid,
            NodeId::GeomWarp,
            NodeId::DenoiseDehaze,
        ];
        let mut current = working.clone();
        if let Some(l3) = retouch.l3_transfer {
            let pass = match fmt {
                wgpu::TextureFormat::Rgba16Float => {
                    if self.transfer_l3.is_none() {
                        self.transfer_l3 = Some(ctx.with_validation_scope("TransferL3", |d, _| {
                            TransferL3Pass::with_format_cached(d, fmt, ctx.pipeline_cache())
                        })?);
                        ctx.mark_pipeline_cache_dirty();
                    }
                    self.transfer_l3.as_ref().unwrap()
                }
                wgpu::TextureFormat::Rgba32Float => {
                    if self.transfer_l3_f32.is_none() {
                        self.transfer_l3_f32 =
                            Some(ctx.with_validation_scope("TransferL3F32", |d, _| {
                                TransferL3Pass::with_format_cached(d, fmt, ctx.pipeline_cache())
                            })?);
                        ctx.mark_pipeline_cache_dirty();
                    }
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
            working_key.sidecars =
                fingerprint(&(working_key.sidecars, l3.revision_fingerprint));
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
            let pass = match fmt {
                wgpu::TextureFormat::Rgba16Float => {
                    if self.retouch_composite.is_none() {
                        let delta = RetouchCompositePass::IMMUTABLE_ASSET_BYTES;
                        pool.reserve_pipeline_asset_delta(delta)?;
                        let built = ctx.with_validation_scope("RetouchComposite", |d, _| {
                            RetouchCompositePass::with_format_cached(d, fmt, ctx.pipeline_cache())
                        });
                        match built {
                            Ok(p) => {
                                self.retouch_composite = Some(p);
                                ctx.mark_pipeline_cache_dirty();
                            }
                            Err(e) => {
                                pool.rollback_pipeline_asset_delta(delta);
                                return Err(e);
                            }
                        }
                    }
                    self.retouch_composite.as_ref().unwrap()
                }
                wgpu::TextureFormat::Rgba32Float => {
                    if self.retouch_composite_f32.is_none() {
                        let delta = RetouchCompositePass::IMMUTABLE_ASSET_BYTES;
                        pool.reserve_pipeline_asset_delta(delta)?;
                        let built = ctx.with_validation_scope("RetouchCompositeF32", |d, _| {
                            RetouchCompositePass::with_format_cached(d, fmt, ctx.pipeline_cache())
                        });
                        match built {
                            Ok(p) => {
                                self.retouch_composite_f32 = Some(p);
                                ctx.mark_pipeline_cache_dirty();
                            }
                            Err(e) => {
                                pool.rollback_pipeline_asset_delta(delta);
                                return Err(e);
                            }
                        }
                    }
                    self.retouch_composite_f32.as_ref().unwrap()
                }
                _ => anyhow::bail!("RetouchCompositePass unsupported Core working format"),
            };
            let keep_pass = if active_kt.is_some() {
                let slot = match fmt {
                    wgpu::TextureFormat::Rgba16Float => &mut self.retouch_keep_texture,
                    wgpu::TextureFormat::Rgba32Float => &mut self.retouch_keep_texture_f32,
                    _ => unreachable!(),
                };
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
                slot.as_ref()
            } else {
                None
            };
            let ox = roi.origin_x as i32;
            let oy = roi.origin_y as i32;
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
                .map(|(&desc, op)| RetouchCompositeOp {
                    desc,
                    atlas: op.atlas,
                })
                .collect();

            let ping = batch.acquire(ctx, pool, graph, size, fmt, &protected)?;
            let pong = if local_ops.len() > 1 || active_kt.is_some() {
                Some(batch.acquire(ctx, pool, graph, size, fmt, &protected)?)
            } else {
                None
            };
            pass.encode_patch(
                &ctx.device,
                encoder,
                &current,
                &ping,
                &local_ops[0].desc,
                local_ops[0].atlas,
                retouch.color_space,
            )?;
            stats.dispatches += 1;

            if let Some(kt) = active_kt.filter(|k| k.after_op_index == 0) {
                let pong_tex = pong.as_ref().unwrap();
                let face_mask = kt.face_mask.or(local_ops[0].atlas.mask.as_ref());
                let mask_roi_rect = if kt.face_mask.is_some() {
                    None
                } else {
                    Some(local_ops[0].desc.roi_rect)
                };
                keep_pass.unwrap().encode(
                    &ctx.device,
                    encoder,
                    &RetouchKeepTextureInputs {
                        post_ng: &ping,
                        pre_ng: if kt.is_soften() { None } else { Some(&current) },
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
                    current = pong_tex.clone();
                } else {
                    let in_pong = pass.encode_sequence(
                        &ctx.device,
                        encoder,
                        pong_tex,
                        &ping,
                        &local_ops[1..],
                        retouch.color_space,
                    )?;
                    stats.dispatches += (local_ops.len() - 1) as u32;
                    current = if in_pong { pong_tex.clone() } else { ping };
                }
            } else if local_ops.len() == 1 {
                current = ping;
            } else {
                let pong_tex = pong.as_ref().unwrap();
                let pre_snap = if active_kt.is_some_and(|k| !k.is_soften()) {
                    Some(batch.acquire(ctx, pool, graph, size, fmt, &protected)?)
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
                        &ctx.device,
                        encoder,
                        kp,
                        &ping,
                        pong_tex,
                        pre_snap.as_ref(),
                        &local_ops[1..],
                        retouch.color_space,
                        tail_kt.as_ref(),
                    )?
                } else {
                    pass.encode_sequence(
                        &ctx.device,
                        encoder,
                        &ping,
                        pong_tex,
                        &local_ops[1..],
                        retouch.color_space,
                    )?
                };
                stats.dispatches +=
                    (local_ops.len() - 1 + usize::from(active_kt.is_some())) as u32;
                current = if in_ping { ping } else { pong_tex.clone() };
            }
        }
        working_key.sidecars = fingerprint(&(
            working_key.sidecars,
            retouch.revision_fingerprint,
            active_kt.map(|k| (k.after_op_index, k.ng_degree.to_bits(), k.keep_texture.to_bits())),
        ));
        Ok((current, working_key))
    }
}
