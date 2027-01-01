//! Feature-specific inference. Model ownership is explicit at the call site.
use super::*;

pub(super) enum NativeModels<'a> {
    Dedicated,
    Standalone(&'a mut StandaloneTarget),
    Endpoint(&'a mut RetouchEndpointModel),
    EyePair {
        model: &'a mut RetouchEndpointModel,
        wocan: &'a mut RetouchEndpointModel,
    },
}

pub(super) fn dedicated_provider(route: StageRoute) -> Result<&'static str> {
    Ok(match route {
        StageRoute::Hair => pm_ai::hair_smooth::provider_label(),
        StageRoute::Jawline => pm_ai::jawline::provider_label(),
        StageRoute::SkinFlat => pm_ai::skin_db::provider_label(pm_ai::skin_db::Role::Flat768),
        StageRoute::SkinStereo => pm_ai::skin_db::provider_label(pm_ai::skin_db::Role::Stereo768),
        StageRoute::ChinFold => pm_ai::sxb_v2::provider_label(pm_ai::sxb_v2::Role::Fold),
        StageRoute::ChinShadow => pm_ai::sxb_v2::provider_label(pm_ai::sxb_v2::Role::Shadow),
        StageRoute::Neck => pm_ai::jw_v6::provider_label(),
        StageRoute::Lip => pm_ai::cw_v6::provider_label(),
        StageRoute::Wrinkles(_) => pm_ai::wrinkles_323::provider_label(),
        _ => bail!("not a dedicated retouch route: {route:?}"),
    })
}

pub(super) fn process_native(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: Option<&[f32]>,
    models: NativeModels<'_>,
) -> Result<StageData> {
    use NativeModels as M;
    use StageRoute as R;
    let request = &frame.request;
    let stage_id = stage.spec.id;
    let route = stage.route;
    let cache = session
        .retouch
        .cache(request.view)
        .context("missing native stage cache")?;
    let ctx = cache
        .features
        .as_ref()
        .context("native stage requires semantic analysis")?;
    let dir = || {
        request
            .dir
            .with_context(|| format!("missing model root for {}", stage_id.component_id()))
    };
    let cancel = &session.cancel;
    let full = request.full;
    if route == R::Clothes {
        let M::Standalone(target) = models else {
            bail!("missing garment inference target")
        };
        anyhow::ensure!(
            cache.origin == [0, 0] && request.canvas == (cache.base.width, cache.base.height),
            "garment pyramid requires the entire canvas"
        );
        return features::ClothesWrinkleStage::detect(
            dir()?,
            ctx,
            &cache.base.rgba,
            cancel,
            target,
        )
        .map(StageData::ClothesWrinkle);
    }
    let hp = backend_params(session, &l1_params(request.params));
    let engine = session
        .engine
        .as_deref()
        .context("native source unavailable")?;
    let replay = matches!(request.view, View::Full)
        && running.is_none()
        && registry::needs_ordered_input(stage.index(), request.strengths)
        && cache.base_rgb_f32_len().is_none()
        && !(stage_id == StageId::TeethEdge && features::Teeth::prior(cache, request.strengths).is_some());
    let fetch = |rect @ [x, y, r, b]: [u32; 4]| {
        use rayon::prelude::*;
        let (w, h) = (r - x, b - y);
        let (wu, hu) = (w as usize, h as usize);
        let mut rgb = vec![0u8; wu * hu * 3];
        if replay {
            // A Full ROI already uses source pixel centres. No HD interpolation
            // or second full-frame RGB allocation is needed for this prefix.
            let mut row = vec![0.; wu * 3];
            for (dy, dst) in rgb.chunks_exact_mut(wu * 3).enumerate() {
                stage_input_ordered(
                    cache, request.strengths, frame.sub, stage.input_end(),
                    [x, y + dy as u32], &mut row, cancel,
                )?;
                for (value, &v) in dst.iter_mut().zip(&row) {
                    *value = (v * 255.).round_ties_even() as u8;
                }
            }
            return Ok(rgb);
        }
        let use_preview_base = matches!(request.view, View::Preview | View::Comparison)
            && (request.full == request.canvas || !route.needs_native_pixels())
            && cache.origin == [0, 0]
            && (cache.base.width, cache.base.height) == request.canvas;
        if use_preview_base && request.full != request.canvas {
            let bw = cache.base.width as usize;
            let bh = cache.base.height as usize;
            let rgba = &cache.base.rgba;
            let sx_scale = bw as f64 / request.full.0 as f64;
            let sy_scale = bh as f64 / request.full.1 as f64;
            rgb.par_chunks_exact_mut(wu * 3)
                .enumerate()
                .for_each(|(dy, row)| {
                    let fy =
                        ((y as f64 + dy as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (bh - 1) as f64);
                    let y0 = fy.floor() as usize;
                    let y1 = (y0 + 1).min(bh - 1);
                    let ty = (fy - y0 as f64) as f32;
                    let ity = 1.0 - ty;
                    for dx in 0..wu {
                        let fx = ((x as f64 + dx as f64 + 0.5) * sx_scale - 0.5)
                            .clamp(0.0, (bw - 1) as f64);
                        let x0 = fx.floor() as usize;
                        let x1 = (x0 + 1).min(bw - 1);
                        let tx = (fx - x0 as f64) as f32;
                        let itx = 1.0 - tx;
                        let i00 = (y0 * bw + x0) * 4;
                        let i10 = (y0 * bw + x1) * 4;
                        let i01 = (y1 * bw + x0) * 4;
                        let i11 = (y1 * bw + x1) * 4;
                        let w00 = itx * ity;
                        let w10 = tx * ity;
                        let w01 = itx * ty;
                        let w11 = tx * ty;
                        let d = dx * 3;
                        for c in 0..3 {
                            let v = rgba[i00 + c] as f32 * w00
                                + rgba[i10 + c] as f32 * w10
                                + rgba[i01 + c] as f32 * w01
                                + rgba[i11 + c] as f32 * w11;
                            row[d + c] = v.round_ties_even().clamp(0.0, 255.0) as u8;
                        }
                    }
                });
        } else {
            let patch;
            let (base, ox, oy) = if matches!(request.view, View::Full) || use_preview_base {
                (&cache.base, x, y)
            } else {
                patch = render_base_region(engine, x, y, w, h, &hp)?;
                anyhow::ensure!((patch.width, patch.height) == (w, h), "native ROI mismatch");
                (&patch, 0, 0)
            };
            let stride = base.width as usize;
            let rgba = &base.rgba;
            rgb.par_chunks_exact_mut(wu * 3)
                .enumerate()
                .for_each(|(dy, row)| {
                    let start = ((oy as usize + dy) * stride + ox as usize) * 4;
                    let src_row = &rgba[start..start + wu * 4];
                    for (dst, px) in row.chunks_exact_mut(3).zip(src_row.chunks_exact(4)) {
                        dst.copy_from_slice(&px[..3]);
                    }
                });
        }
        if let Some(running) = running {
            let base = cache
                .base_rgb_f32
                .as_deref()
                .context("missing native upstream base")?;
            let (cw, ch) = request.canvas;
            let (bw, bh) = (cache.base.width as usize, cache.base.height as usize);
            let [ox, oy] = cache.origin;
            let sx_scale = cw as f64 / request.full.0 as f64;
            let sy_scale = ch as f64 / request.full.1 as f64;
            rgb.par_chunks_exact_mut(wu * 3)
                .enumerate()
                .for_each(|(dy, row)| {
                    let v = (dy as u32 + rect[1]) as f64 + 0.5;
                    let py = v * sy_scale - 0.5 - oy as f64;
                    if py < -0.5 || py >= bh as f64 - 0.5 {
                        return;
                    }
                    for (dx, pixel) in row.chunks_exact_mut(3).enumerate() {
                        let u = (dx as u32 + rect[0]) as f64 + 0.5;
                        let px = u * sx_scale - 0.5 - ox as f64;
                        if px < -0.5 || px >= bw as f64 - 0.5 {
                            continue;
                        }
                        for (c, value) in pixel.iter_mut().enumerate() {
                            let change = crate::retouch::dsp::bilinear(px, py, bw, bh, |bx, by| {
                                let k = (by * bw + bx) * 3 + c;
                                running[k] - base[k]
                            });
                            *value = (*value as f32 + change * 255.).round_ties_even() as u8;
                        }
                    }
                });
        }
        Ok(rgb)
    };
    match (route, models) {
        (R::StripCandidate, M::Endpoint(model)) if stage_id == StageId::GlassesGlare => {
            features::Glasses::detect(model, ctx, full, fetch, cancel).map(StageData::Glasses)
        }
        (R::StripCandidate, M::Endpoint(model)) => {
            let prior = if stage_id == StageId::TeethEdge {
                features::Teeth::prior(cache, request.strengths)
            } else {
                None
            };
            features::Teeth::detect(model, ctx, full, stage_id, prior, fetch, cancel)
                .map(StageData::Teeth)
        }
        (R::Texture, M::Endpoint(model)) => {
            let root = session
                .config
                .models_dir
                .as_deref()
                .context("missing Textured parser root")?;
            features::Textured::detect(model, ctx, root, full, fetch, cancel)
                .map(StageData::Textured)
        }
        (R::DarkCircles, M::Endpoint(model)) => {
            features::Hyq::detect(model, ctx, full, fetch, cancel).map(StageData::Hyq)
        }
        (R::EyeBag, M::EyePair { model, wocan }) => {
            features::Qyd::detect(model, wocan, ctx, full, fetch, cancel).map(StageData::Qyd)
        }
        (R::Deoil, M::Standalone(target)) => {
            features::QygV21::detect(dir()?, ctx, full, fetch, cancel, target)
                .map(StageData::QygV21)
        }
        (R::Eyelid, M::Standalone(target)) => features::EyelidV2::detect(
            dir()?,
            ctx,
            full,
            request.params.crop,
            request.strengths[stage.index()],
            frame.sub,
            fetch,
            cancel,
            target,
        )
        .map(StageData::EyelidV2),
        (R::Hair, M::Dedicated) => features::HairSmooth::detect(dir()?, ctx, full, fetch, cancel)
            .map(StageData::HairSmooth),
        (R::Jawline, M::Dedicated) => {
            features::Jawline::detect(dir()?, ctx, full, fetch, cancel).map(StageData::Jawline)
        }
        (R::SkinFlat, M::Dedicated) => features::SkinDbStage::detect(
            pm_ai::skin_db::Role::Flat768,
            dir()?,
            ctx,
            full,
            fetch,
            cancel,
        )
        .map(StageData::SkinDbFlat),
        (R::SkinStereo, M::Dedicated) => features::SkinDbStage::detect(
            pm_ai::skin_db::Role::Stereo768,
            dir()?,
            ctx,
            full,
            fetch,
            cancel,
        )
        .map(StageData::SkinDbStereo),
        (R::ChinFold, M::Dedicated) => features::SxbV2::detect(
            pm_ai::sxb_v2::Role::Fold,
            0.0,
            dir()?,
            ctx,
            full,
            fetch,
            cancel,
        )
        .map(StageData::SxbV2Fold),
        (R::ChinShadow, M::Dedicated) => features::SxbV2::detect(
            pm_ai::sxb_v2::Role::Shadow,
            request.strengths[stage.spec.strength_input()
                .context("missing jawline dependency for chin shadow")?.index()],
            dir()?,
            ctx,
            full,
            fetch,
            cancel,
        )
        .map(StageData::SxbV2Shadow),
        (R::Neck, M::Dedicated) => {
            features::JwV6::detect(dir()?, ctx, full, fetch, cancel).map(StageData::JwV6)
        }
        (R::Lip, M::Dedicated) => {
            features::CwV6::detect(dir()?, ctx, full, fetch, cancel).map(StageData::CwV6)
        }
        (R::Wrinkles(zone), M::Dedicated) => {
            use std::hash::{Hash, Hasher};

            // Use the same exact inputs as the endpoint. A drag can change
            // upstream pixels without crossing a coarse slider bucket.
            let mut h = std::collections::hash_map::DefaultHasher::new();
            cache.geom_key.hash(&mut h);
            cache.mask_key.hash(&mut h);
            cache.non_face_l1_key.hash(&mut h);
            let ordered = running.is_some() || replay;
            ordered.hash(&mut h);
            for v in &stage.upstream {
                v.to_bits().hash(&mut h);
            }
            if ordered {
                // Identical strengths can still refer to different material
                // generations after settling, changing models or restoring a crop.
                for &i in &EXEC_ORDER[..stage.input_end()] {
                    if frame.contributes(i) {
                        i.hash(&mut h);
                        request.strengths[i].to_bits().hash(&mut h);
                        cache.stages[i].as_ref().map(|s| s.gpu_tag).hash(&mut h);
                    }
                }
            }
            features::WrinkleMaterial::detect(
                zone,
                dir()?,
                cache,
                request,
                h.finish(),
                fetch,
                cancel,
            )
            .map(StageData::Wrinkles323)
        }
        _ => bail!("incompatible model source for {}", stage_id.component_id()),
    }
}
