use super::*;
impl CorePipeline {
    pub(super) fn run(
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
    ) -> Result<CoreReadback> {
        let started = Instant::now();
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
        let requested_roi = roi;
        let full_params = if s3_active {
            ensure!(pm_render_contract::RenderExtent::preview(roi.canvas_width, roi.canvas_height).is_ok(), "S3 full-canvas checkpoint exceeds the supported product envelope; 100MP tiled S3 is not supported");
            let mut full = params.clone();
            full.geometry.tile_origin = [0, 0];
            roi = NodeRoi { origin_x: 0, origin_y: 0, width: roi.canvas_width, height: roi.canvas_height, ..roi };
            Some(full)
        } else { None };
        let params = full_params.as_ref().unwrap_or(params);
        curves.validate()?;
        let portrait = if s3_active || !portrait_params.skin.is_identity() || !portrait_params.makeup.is_identity() {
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
                store.local_color(ctx, pool, source.identity, records, sidecars)?
            } else {
                None
            };
        let warp = if let Some(store) = store.as_deref_mut() {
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
            store.as_deref_mut().map(|s| s.beauty_frame(ctx, pool, source)).transpose()?
        } else { None };
        let repair_revision=store.as_deref().map(|s|s.repair_epoch().map(|e|e.inpaint_revision)).transpose()?.unwrap_or(0);
        let repair=store.as_deref_mut().map(|s|s.repair_frame(ctx,pool)).transpose()?.flatten();
        let local = if let Some(store) = store {
            self.local.prepare(
                ctx,
                pool,
                graph,
                source,
                store,
                records,
                (roi.canvas_width, roi.canvas_height),
                native.is_some(),
            )?
        } else {
            None
        };
        let mut tone = params.tone;
        let statistics = self.resources.statistics(source, pool)?;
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
        let projected = staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?;
        if pool.reserve_staging(projected).is_err() {
            staging.trim();
            pool.reserve_staging(0)?;
            pool.reserve_staging(staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?)?;
        }
        let prepared: Result<_> = (|| {
            let wide = native.is_some() || source.is_f32() || portrait.as_ref().is_some_and(|p| p.has_coverage) || repair.is_some() || self.resources.alpha_wide();
            let (input, key, hit) = self.resources.source(ctx, pool, graph, source, roi, wide)?;
            let guide = if s2_active || need_tone || color.controls[3] != 0. {
                Some(
                    self.resources
                        .guide(ctx, pool, graph, source, &self.denoise)?,
                )
            } else {
                None
            };
            Ok((input, key, hit, guide))
        })();
        let (input, source_key, source_hit, guide) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                pool.reserve_staging(staging.allocated_bytes())?;
                return Err(error);
            }
        };
        roi.mip = source_key.roi.mip;
        let mut batch = Batch::with_buffer_budget(native.is_some());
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
            let frame = self.geometry_frame(
                ctx,
                pool,
                graph,
                &mut batch,
                encoder.as_mut().unwrap(),
                &mut pending,
                &mut stats,
                params,
                &input,
                source_key,
                source,
                roi,
                halo,
                native.is_some() || source.is_f32() || (portrait.as_ref().is_some_and(|p| p.has_coverage) && (!s2_active || s3_active)) || repair.is_some() || self.resources.alpha_wide(),
                warp.as_ref().map(|(texture, revision)| {
                    crate::passes::s1_geometry::GeometryTexture {
                        texture,
                        revision: *revision,
                    }
                }),
                person.as_ref().map(|(texture, revision)| {
                    crate::passes::s1_geometry::GeometryTexture {
                        texture,
                        revision: *revision,
                    }
                }),
                repair.as_ref(),
                repair_revision,
            )?;
            let (working, working_key) = self.denoise_frame(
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
            )?;
            let (working, working_key) = self.portrait.beauty.frame(
                ctx, pool, graph, &mut batch, &mut encoder, &mut pending, &mut stats,
                &portrait_params.beauty, portrait.as_ref(), beauty_sidecars.as_ref(),
                &frame.fields, frame.key, &working, working_key, roi,
            )?;
            let (working, working_key) = self.portrait.skin_frame(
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
            )?;
            let (toned, tone_key, headroom) = self.tone_frame(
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
            )?;
            let headroom_key = tone_key;
            let (toned, tone_key) = self.portrait.makeup_frame(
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
            )?;
            if native.is_some() && self.color_native.is_none() {
                self.color_native = Some(ColorPass::new_native_hdr(&ctx.device)?);
                ctx.check()?;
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
            let color_key = node_key(&color_node, tone_key, roi);
            let output = if let Some(cached) = graph.cache.get(color_key) {
                stats.hits += 1;
                cached
            } else {
                let protected = [
                    NodeId::SourcePyramid,
                    NodeId::GeomWarp,
                    NodeId::DenoiseDehaze,
                    NodeId::PortraitBeauty,
                    NodeId::SkinToneLut,
                    NodeId::ToneExposureLocal,
                    NodeId::BeautyMakeup,
                ];
                let output = batch.acquire(
                    ctx,
                    pool,
                    graph,
                    size,
                    texture_format,
                    &protected,
                )?;
                batch.reserve_buffers(pool, std::mem::size_of_val(&color) as u64
                    + (1538 + curves.curves.len() as u64 * 4) * 4 + 48
                    + if native.is_some() { std::mem::size_of::<NativeHdrParams>() as u64 } else { 0 })?;
                color_node.encode(&ctx.device, encoder.as_mut().unwrap(), &toned, &output)?;
                pending.push(Pending {
                    key: color_key,
                    main: output.clone(),
                    auxiliary: vec![],
                });
                stats.dispatches += 1;
                stats.dirty.insert(color_key.node);
                output
            };
            let output = if read_size != size || requested_roi.origin_x != roi.origin_x || requested_roi.origin_y != roi.origin_y {
                let crop = batch.acquire(ctx, pool, graph, read_size, output.format(), &[
                    NodeId::SourcePyramid, NodeId::GeomWarp, NodeId::DenoiseDehaze,
                    NodeId::PortraitBeauty, NodeId::SkinToneLut, NodeId::ToneExposureLocal,
                    NodeId::BeautyMakeup, NodeId::ColorGradeFinish,
                ])?;
                encoder.as_mut().unwrap().copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: &output, mip_level: 0,
                        origin: wgpu::Origin3d { x: requested_roi.origin_x, y: requested_roi.origin_y, z: 0 },
                        aspect: wgpu::TextureAspect::All },
                    crop.as_image_copy(),
                    wgpu::Extent3d { width: read_size[0], height: read_size[1], depth_or_array_layers: 1 },
                );
                crop
            } else { output };
            let rgba = staging.read_texture(
                &ctx.device,
                &ctx.queue,
                encoder.take().unwrap(),
                &output,
                read_size[0],
                read_size[1],
            )?;
            ctx.check()?;
            ensure!(
                rgba.len() as u64 == u64::from(read_size[0]) * u64::from(read_size[1]) * output_format.bytes_per_pixel(),
                "incomplete core readback"
            );
            if let Some((output, _)) = native {
                let pixels = crate::export::TilePixels::Rgba32Float(rgba.chunks_exact(4)
                    .map(|v| f32::from_ne_bytes(v.try_into().unwrap())).collect());
                output.validate_pixels(&pixels, u64::from(read_size[0]) * u64::from(read_size[1]))?;
                Ok(pixels)
            } else {
                Ok(crate::export::TilePixels::Rgba8(rgba))
            }
        })();
        drop(encoder);
        if result.is_ok() {
            for entry in pending {
                let main = batch.take(&entry.main);
                let auxiliary = entry.auxiliary.iter().map(|t| batch.take(t)).collect();
                graph.cache.insert_bundle(entry.key, main, auxiliary, pool);
            }
            graph.last_stats = stats;
        } else {
            ctx.queue.submit([]);
            ctx.device.poll(wgpu::Maintain::Wait);
            graph.last_stats = GraphStats::default();
        }
        batch.finish(pool, result.is_ok());
        pool.reserve_staging(staging.allocated_bytes())?;
        Ok(CoreReadback {
            pixels: result?,
            width: read_size[0],
            height: read_size[1],
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.,
            mip: roi.mip,
        })
    }
}
