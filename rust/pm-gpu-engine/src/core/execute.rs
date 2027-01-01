#[path = "execute/finish.rs"]
mod finish;
#[path = "execute/retouch_bridge.rs"]
mod retouch_bridge;

use crate::core_pipeline::geometry::{
    GeometryMaterials, GeometryOutput, GeometryRecording, GeometrySource, GeometryTarget,
};
use crate::core_pipeline::{local, output, CoreOutput, CorePipeline};
use crate::core_resources::Batch;
use crate::export::{ExportFormat, OutputContract};
use crate::graph::node::{NodeId, NodeRoi};
use crate::graph::{GraphStats, RenderGraph};
use crate::passes::retouch_composite::{RetouchKeepTextureStage, RetouchPipelineStage};
use crate::passes::s0_source_pyramid::SourcePyramid;
use crate::passes::s1_geometry::GeometryTexture;
use crate::passes::s5_tone_local::hdr::NativeHdrParams;
use crate::sidecars::SidecarStore;
use crate::staging_ring::StagingRing;
use crate::texture_pool::TexturePool;
use crate::uniforms::color::ColorSidecars;
use crate::uniforms::local::LocalControlRecord;
use crate::uniforms::local_color::LocalColorSidecars;
use crate::uniforms::portrait::PortraitParams;
use crate::uniforms::RenderParams;
use crate::GpuContext;
use anyhow::{ensure, Result};
use finish::{commit_core_batch, ColorFinishInputs, PostS3StageInputs};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
fn validate_direct_target(
    target: &wgpu::Texture, roi: NodeRoi, native: Option<(OutputContract, &NativeHdrParams)>,
    retouch: Option<&RetouchPipelineStage<'_>>, keep_texture: Option<&RetouchKeepTextureStage<'_>>,
    portrait_params: &PortraitParams, s3_active: bool, params: &RenderParams,
    store: Option<&SidecarStore>, source_identity: (u64, u64), allow_portrait: bool,
) -> Result<()> {
    output::validate_target(target, roi)?;
    ensure!(
        native.is_none() && retouch.is_none() && keep_texture.is_none(),
        "display texture supports SDR grading only, not HDR or retouch"
    );
    if allow_portrait {
        ensure!(
            params.geometry.portrait_blur == 0. && params.geometry.long_legs == 0.,
            "display texture does not support blur/long-legs portrait stages"
        );
        let canvas = [roi.canvas_width, roi.canvas_height];
        let needs_neighbors = portrait_params.makeup.eye_sampling(canvas).required != [0, 0];
        if (s3_active || needs_neighbors) && [roi.width, roi.height] != canvas {
            return Err(crate::DisplayRoiNotResident(
                "display texture cannot crop an expanded portrait ROI",
            )
            .into());
        }
    } else {
        ensure!(
            portrait_params.is_identity() && !s3_active
                && params.geometry.portrait_blur == 0. && params.geometry.long_legs == 0.,
            "display texture does not support portrait stages"
        );
    }
    if params.relight.is_active() {
        if let Some(store) = store {
            store.validate_display_relight_sidecar(source_identity)?;
        } else {
            return Err(crate::DisplayRoiNotResident(
                "display texture requires resident relight sidecar",
            )
            .into());
        }
    }
    if let Some(store) = store {
        // A resident geometry field uses the same S1 path as RGBA output.
        // Never rebuild a missing field or a repair on the display thread.
        ensure!(
            (!store.has_warp() || store.warp_texture().is_some())
                && store.repair_host().is_none_or(|b| b.header.patches.is_empty()),
            "display texture needs resident geometry and no repair tools"
        );
    }
    Ok(())
}

// Every face reads the previous result. Accumulate support across potentially overlapping
// faces, in logical pixels, including both bilinear resampling footprints. The 1000²
// percentile masks are immutable source sidecars and never use this viewport halo.
fn skin_texture_halo(roi: NodeRoi, params: &PortraitParams, bank: Option<&pm_render_contract::SkinTextureBank>) -> u32 {
    let Some(bank) = bank else { return 0 };
    let global = pm_render_contract::SkinTextureValues {
        gloss: params.beauty.smooth[3], texture: params.beauty.repair[3], clarity: params.beauty.unify[2],
    };
    let long = roi.canvas_width.max(roi.canvas_height);
    let area_scale = ((roi.canvas_width as f64 * roi.canvas_height as f64).sqrt() / 2000.).max(1.);
    let mut support = 0;
    for face in &bank.faces {
        let values = params.skin_texture_overrides.iter().flatten().find(|e| e.face_id == face.face_id)
            .map_or(global, |edit| edit.resolve(global));
        let degrees = values.degrees().0;
        if degrees[0] > 0. { support += (3. * area_scale).ceil() as u32 + 2; }
        if degrees[5] > 0.01 {
            // 20 surface + 6 Gaussian + bilinear gather/reprojection in face texels.
            support += (28 * long).div_ceil(1000) + 2;
        }
        if degrees[1..5].iter().any(|&d| d > 0.) { support = support.max(1); }
    }
    support
}

fn resolve_s3_roi_window(
    params: &RenderParams, portrait_params: &PortraitParams, roi: NodeRoi, s3_active: bool,
    skin_halo: u32,
    face_hlf_regions: Option<&[pm_render_contract::semantics::FaceHlfRegion]>,
) -> Result<(Option<RenderParams>, NodeRoi)> {
    if !s3_active {
        // Use the same asymmetric S6 read footprint as bounded product tiles.
        let canvas = [roi.canvas_width, roi.canvas_height];
        let [negative, positive] = portrait_params.makeup.eye_sampling(canvas).required;
        if (negative == 0 && positive == 0) || [roi.width, roi.height] == canvas {
            return Ok((None, roi));
        }
        let x = roi.origin_x.saturating_sub(negative);
        let y = roi.origin_y.saturating_sub(negative);
        let width = (roi.origin_x + roi.width).saturating_add(positive).min(canvas[0]) - x;
        let height = (roi.origin_y + roi.height).saturating_add(positive).min(canvas[1]) - y;
        pm_render_contract::RenderExtent::preview(width, height)?;
        let mut local = params.clone();
        local.geometry.tile_origin = [x, y];
        return Ok((Some(local), NodeRoi { origin_x: x, origin_y: y, width, height, ..roi }));
    }
    if pm_render_contract::RenderExtent::preview(roi.canvas_width, roi.canvas_height).is_ok() {
        let mut full = params.clone();
        full.geometry.tile_origin = [0, 0];
        return Ok((Some(full), NodeRoi {
            origin_x: 0, origin_y: 0, width: roi.canvas_width, height: roi.canvas_height, ..roi
        }));
    }
    if [roi.width, roi.height] != [roi.canvas_width, roi.canvas_height]
        && pm_render_contract::RenderExtent::preview(roi.width, roi.height).is_ok()
        && pm_render_contract::RenderExtent::source(roi.canvas_width, roi.canvas_height).is_ok()
    {
        // Bounded local S3 window for zoomed tiles on >25MP photos: pad ROI by up to 192px
        // while staying strictly inside `RenderExtent::preview` and `384 MiB` texture budget.
        // When per-person HLF regions are available (and Body HLF has body planes), avoid full-canvas halo
        // and expand only to encompass any face ROI intersecting the requested tile so per-face
        // mean restoration and surface radii remain tile-seam-free.
        const S3_ROI_HALO: u32 = 192;
        const SNAP_TILE: u32 = crate::export::DEFAULT_CORE_EDGE;
        const SNAP_CACHE_MAX_PIXELS: u64 = 12_000_000;
        let max_area = pm_render_contract::MAX_PREVIEW_PIXELS;
        let s1_max_pixels = u64::from(u32::MAX) / 256;
        let (max_w, max_h) = (
            pm_render_contract::MAX_PREVIEW_WIDTH.min(roi.canvas_width),
            pm_render_contract::MAX_PREVIEW_HEIGHT.min(roi.canvas_height),
        );
        let fits = |w: u32, h: u32| {
            w <= max_w
                && h <= max_h
                && u64::from(w) * u64::from(h) <= max_area
                && u64::from(w.saturating_add(8)) * u64::from(h.saturating_add(8)) <= s1_max_pixels
        };
        let region_active = |kind: pm_render_contract::semantics::HlfRegionKind| match kind {
            pm_render_contract::semantics::HlfRegionKind::Face => portrait_params.beauty.face_hl[0] > 0.,
            pm_render_contract::semantics::HlfRegionKind::Body => portrait_params.beauty.body_hl[0] > 0.,
        };
        let hlf_only =
            skin_halo == 0 && crate::passes::portrait_beauty::composition::is_hlf_only_params(&portrait_params.beauty)
                && face_hlf_regions.is_some();
        if hlf_only {
            let regions = face_hlf_regions.unwrap();
            let req_x1 = roi.origin_x.saturating_add(roi.width);
            let req_y1 = roi.origin_y.saturating_add(roi.height);
            let mut union: Option<[u32; 4]> = None;
            for region in regions.iter().filter(|r| region_active(r.kind)) {
                let Some([fx0, fy0, fx1, fy1]) =
                    crate::passes::portrait_beauty::hlf_math::face_hlf_canvas_rect(
                        region,
                        params.geometry.full_size,
                        [roi.canvas_width, roi.canvas_height],
                        params.geometry.crop_affine,
                    )
                else {
                    continue;
                };
                if fx1 > roi.origin_x && fx0 < req_x1 && fy1 > roi.origin_y && fy0 < req_y1 {
                    union = Some(match union {
                        Some([ux0, uy0, ux1, uy1]) => [ux0.min(fx0), uy0.min(fy0), ux1.max(fx1), uy1.max(fy1)],
                        None => [fx0, fy0, fx1, fy1],
                    });
                }
            }
            let Some([ux0, uy0, ux1, uy1]) = union else {
                // Tile does not overlap any active HLF ROI: bypass S3 completely without halo overhead.
                return Ok((None, roi));
            };
            // Snap intersecting HLF ROI union to export-tile boundaries so tiles touching a compact
            // ROI compute one canonical `NodeRoi` and hit `graph.cache` 100%.
            let sx0 = ((ux0 / SNAP_TILE) * SNAP_TILE).min(roi.origin_x);
            let sy0 = ((uy0 / SNAP_TILE) * SNAP_TILE).min(roi.origin_y);
            let sx1 = (ux1.div_ceil(SNAP_TILE) * SNAP_TILE).min(roi.canvas_width).max(req_x1);
            let sy1 = (uy1.div_ceil(SNAP_TILE) * SNAP_TILE).min(roi.canvas_height).max(req_y1);
            let (sw, sh) = (sx1 - sx0, sy1 - sy0);
            let (lx, ly, lw, lh) = if fits(sw, sh) && u64::from(sw) * u64::from(sh) <= SNAP_CACHE_MAX_PIXELS {
                (sx0, sy0, sw, sh)
            } else {
                // Large body ROIs (>12MP) would exceed S1's bounds tap budget (`u32::MAX / 256`) or
                // miss `graph.cache` per tile. Pad the tile by `S3_ROI_HALO` (clamped to the active
                // ROI union) so full-resolution HLF filters stay seam-free within S1/pool limits.
                let bx0 = ux0.min(roi.origin_x);
                let by0 = uy0.min(roi.origin_y);
                let bx1 = ux1.max(req_x1);
                let by1 = uy1.max(req_y1);
                let mut halo = S3_ROI_HALO;
                loop {
                    let tx0 = roi.origin_x.saturating_sub(halo).max(bx0);
                    let ty0 = roi.origin_y.saturating_sub(halo).max(by0);
                    let tx1 = req_x1.saturating_add(halo).min(bx1);
                    let ty1 = req_y1.saturating_add(halo).min(by1);
                    let (tw, th) = (tx1 - tx0, ty1 - ty0);
                    if fits(tw, th) || halo == 0 {
                        break (tx0, ty0, tw.min(max_w), th.min(max_h));
                    }
                    halo /= 2;
                }
            };
            pm_render_contract::RenderExtent::preview(lw, lh)?;
            let mut local = params.clone();
            local.geometry.tile_origin = [lx, ly];
            return Ok((Some(local), NodeRoi { origin_x: lx, origin_y: ly, width: lw, height: lh, ..roi }));
        }
        let per_face_hlf_only = (portrait_params.beauty.face_hl[0] > 0. || portrait_params.beauty.body_hl[0] > 0.)
            && face_hlf_regions.is_some();
        let hlf_halo = if per_face_hlf_only {
            0
        } else {
            crate::passes::portrait_beauty::blur::hlf_halo(
                roi.canvas_width, roi.canvas_height, &portrait_params.beauty,
            )
        };
        // Align local window origin down to a 64-pixel boundary (matching the 6-level pyramid
        // stride 2^6 = 64) so arbitrary pan/zoom viewport crops stay phase-locked to full export.
        const PYRAMID_PHASE_ALIGN: u32 = 64;
        let align_down = |v: u32| v & !(PYRAMID_PHASE_ALIGN - 1);
        let req_x1 = roi.origin_x.saturating_add(roi.width).min(roi.canvas_width);
        let req_y1 = roi.origin_y.saturating_add(roi.height).min(roi.canvas_height);
        let mut halo = S3_ROI_HALO.max(hlf_halo) + skin_halo;
        let (mut lx, mut ly, mut x1, mut y1) = loop {
            let x0 = align_down(roi.origin_x.saturating_sub(halo));
            let y0 = align_down(roi.origin_y.saturating_sub(halo));
            let x1 = req_x1.saturating_add(halo).min(roi.canvas_width);
            let y1 = req_y1.saturating_add(halo).min(roi.canvas_height);
            let (w, h) = (x1 - x0, y1 - y0);
            if fits(w, h) {
                break (x0, y0, x1, y1);
            }
            ensure!(halo >= skin_halo, "S3 viewport exceeds the skin texture filter support budget");
            if halo == 0 {
                break (roi.origin_x, roi.origin_y, req_x1, req_y1);
            }
            ensure!(halo > skin_halo, "S3 viewport cannot retain full skin texture filter support");
            halo = (halo / 2).max(skin_halo);
        };
        if per_face_hlf_only {
            if let Some(regions) = face_hlf_regions {
                for region in regions.iter().filter(|r| region_active(r.kind)) {
                    let Some([fx0, fy0, fx1, fy1]) =
                        crate::passes::portrait_beauty::hlf_math::face_hlf_canvas_rect(
                            region,
                            params.geometry.full_size,
                            [roi.canvas_width, roi.canvas_height],
                            params.geometry.crop_affine,
                        )
                    else {
                        continue;
                    };
                    if fx1 > roi.origin_x && fx0 < req_x1 && fy1 > roi.origin_y && fy0 < req_y1 {
                        let nx0 = align_down(lx.min(fx0));
                        let ny0 = align_down(ly.min(fy0));
                        let nx1 = x1.max(fx1);
                        let ny1 = y1.max(fy1);
                        if fits(nx1 - nx0, ny1 - ny0) {
                            lx = nx0;
                            ly = ny0;
                            x1 = nx1;
                            y1 = ny1;
                        } else {
                            let ux0 = lx.min(fx0);
                            let uy0 = ly.min(fy0);
                            if fits(nx1 - ux0, ny1 - uy0) {
                                lx = ux0;
                                ly = uy0;
                                x1 = nx1;
                                y1 = ny1;
                            }
                        }
                    }
                }
            }
        }
        let (lw, lh) = (x1 - lx, y1 - ly);
        pm_render_contract::RenderExtent::preview(lw, lh)?;
        let mut local = params.clone();
        local.geometry.tile_origin = [lx, ly];
        return Ok((Some(local), NodeRoi { origin_x: lx, origin_y: ly, width: lw, height: lh, ..roi }));
    }
    anyhow::bail!("S3 full-canvas checkpoint exceeds the supported product envelope; 100MP tiled S3 is not supported");
}

impl CorePipeline {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, source: &SourcePyramid, params: &RenderParams,
        curves: &ColorSidecars, store: Option<&mut SidecarStore>, records: &[LocalControlRecord],
        local_color_sidecars: Option<&LocalColorSidecars>, portrait_params: &PortraitParams,
        roi: NodeRoi, native: Option<(OutputContract, &NativeHdrParams)>,
    ) -> Result<CoreOutput> {
        self.run_with_retouch_and_keep_texture(
            ctx, pool, graph, staging, source, params, curves, store, records,
            local_color_sidecars, portrait_params, roi, native, None, None, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_retouch_and_keep_texture(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, source: &SourcePyramid, params: &RenderParams,
        curves: &ColorSidecars, store: Option<&mut SidecarStore>,
        records: &[LocalControlRecord], local_color_sidecars: Option<&LocalColorSidecars>,
        portrait_params: &PortraitParams, roi: NodeRoi,
        native: Option<(OutputContract, &NativeHdrParams)>,
        retouch: Option<&RetouchPipelineStage<'_>>,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
        target: Option<&wgpu::Texture>,
    ) -> Result<CoreOutput> {
        self.run_with_target_mode(
            ctx, pool, graph, staging, source, params, curves, store, records,
            local_color_sidecars, portrait_params, roi, native, retouch, keep_texture,
            target.map(|t| (t, false)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_target_mode(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, source: &SourcePyramid, params: &RenderParams,
        curves: &ColorSidecars, mut store: Option<&mut SidecarStore>,
        records: &[LocalControlRecord], local_color_sidecars: Option<&LocalColorSidecars>,
        portrait_params: &PortraitParams, roi: NodeRoi,
        native: Option<(OutputContract, &NativeHdrParams)>,
        retouch: Option<&RetouchPipelineStage<'_>>,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
        target_mode: Option<(&wgpu::Texture, bool)>,
    ) -> Result<CoreOutput> {
        let mut resolved;
        let params = if store.as_deref().is_some_and(SidecarStore::has_subject_warp) {
            resolved = params.clone();
            resolved.geometry.protect_body_background = true;
            &resolved
        } else {
            params
        };
        let target = target_mode.map(|(t, _)| t);
        let allow_portrait = target_mode.is_some_and(|(_, allow)| allow);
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
        let skin_bank = store.as_deref().and_then(SidecarStore::export_skin_texture);
        let skin_halo = skin_texture_halo(roi, portrait_params, skin_bank.as_deref());
        let s3_active = crate::passes::portrait_beauty::composition::native_enabled(&portrait_params.beauty)
            || skin_halo != 0;
        if let Some(target) = target {
            validate_direct_target(
                target, roi, native, retouch, keep_texture, portrait_params, s3_active, params, store.as_deref(), source.identity, allow_portrait,
            )?;
        }
        let requested_roi = roi;
        // Per-person ROI windows apply to Face HLF, and to Body HLF only when the sidecar carries body planes.
        let face_hlf_regions = store.as_deref().and_then(|s| {
            s.face_hlf_regions()
                .filter(|_| portrait_params.beauty.body_hl[0] <= 0. || s.hlf_body_planned())
        });
        let (full_params, mut roi) =
            resolve_s3_roi_window(params, portrait_params, roi, s3_active, skin_halo, face_hlf_regions)?;
        let params = full_params.as_ref().unwrap_or(params);
        curves.validate()?;
        let s3_wide = crate::passes::portrait_beauty::composition::needs_wide_input(&portrait_params.beauty);
        // S6 edits are local. Changing S1 precision for them would round untouched pixels differently.
        let wide_portrait = s3_wide || !portrait_params.skin.is_identity();
        let need_portrait = s3_active || wide_portrait || !portrait_params.makeup.is_identity();
        let mut portrait = if need_portrait {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.portraitStore", "backend.wgpu");
            store.as_deref_mut().map(|s| s.portrait(ctx, pool, source, portrait_params.skin.active_face)).transpose()?.flatten()
        } else { None };
        ensure!(
            native.is_none() || portrait_params.is_identity() || portrait.is_some(),
            "active HDR portrait stages require source masks or explicit verified empty coverage"
        );
        self.portrait.validate(portrait_params, portrait.as_ref())?;
        crate::uniforms::local::validate_records(records)?;
        let mut local_color = if let (Some(store), Some(sidecars)) = (store.as_deref_mut(), local_color_sidecars) {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.localColor", "backend.wgpu");
            if direct { local::validate_display_color(store, records, sidecars)?; }
            store.local_color(ctx, pool, source.identity, records, sidecars)?
        } else { None };
        // Bind resident AI semantic masks for Color Match skin-tone protection when no local color records exist.
        if local_color.is_none()
            && params.color.vignette_extra[3] > 1e-4
            && params.color.calibration_sat[3] > 1e-4
        {
            if let Some(store) = store.as_deref_mut() {
                local_color = if direct {
                    store.resident_ai_skin_mask_bindings(source.identity)?
                } else {
                    store.ai_skin_mask_bindings(ctx, pool, source.identity)?
                };
            }
        }
        let local_pro_grading = if let Some(store) = store.as_deref_mut() {
            store.local_pro_grading_bindings(ctx, pool, source.identity, direct)?
        } else {
            None
        };
        let warp = if let Some(store) = store.as_deref_mut() {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.warpSidecar", "backend.wgpu");
            store.ensure_warp(ctx, pool, source.identity, [source.width, source.height])?;
            store.warp_texture().map(|r| (r.texture.clone(), r.revision))
        } else { None };
        let person = if params.geometry.needs_person_mask() {
            store.as_deref_mut().map(|s| s.person_mask(ctx, pool, source.identity)).transpose()?.flatten()
                .map(|view| (view.texture.clone(), view.revision))
        } else { None };
        let beauty_sidecars = if s3_active && portrait.as_ref().is_some_and(|p| p.has_beauty_coverage()) {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.beautySidecars", "backend.wgpu");
            let need_hlf = portrait_params.beauty.face_hl[0] > 0. || portrait_params.beauty.body_hl[0] > 0.
                || portrait_params.beauty.moisturize[..2].iter().any(|&v| v > 0.01)
                || portrait_params.beauty.unify[0] > 0.;
            store.as_deref_mut().map(|s| s.beauty_frame_with_hlf(ctx, pool, source, need_hlf)).transpose()?
        } else { None };
        let repair_revision = store.as_deref().map(|s| s.repair_epoch().map(|e| e.inpaint_revision)).transpose()?.unwrap_or(0);
        let repair = store.as_deref_mut().map(|s| s.repair_frame(ctx, pool)).transpose()?.flatten();
        // S0 selects a whole-image mip. Both an initial upload and a retry need
        // the uncropped sampling density, while later stages keep the real ROI.
        let [canvas_width, canvas_height] = params.geometry.source_sampling_size();
        let source_roi = NodeRoi { canvas_width, canvas_height, ..roi };
        let local = if let Some(store) = store.as_deref_mut() {
            let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.localPrepare", "backend.wgpu");
            // Local controls live in unrotated source space; preserve source aspect ratio under crops/rotations.
            let source_long = source.width.max(source.height).max(1);
            let target_long = canvas_width.max(canvas_height).max(1).min(source_long);
            let local_target = if target_long == source_long {
                (source.width, source.height)
            } else {
                let scale = target_long as f32 / source_long as f32;
                (
                    ((source.width as f32 * scale).round() as u32).max(1),
                    ((source.height as f32 * scale).round() as u32).max(1),
                )
            };
            self.local.prepare(ctx, pool, graph, source, store, records, local_target, native.is_some(), direct)?
        } else { None };
        let mut tone = params.tone;
        let statistics = pm_render_contract::span_timing::measure(
            "wgpu.statistics", "backend.wgpu", || self.resources.statistics(source, pool),
        )?;
        tone.statistics = [statistics[0], statistics[1], statistics[2], 1.];
        tone.resources = [0; 4];
        tone.source[3] = f32::from(repair.is_some());
        tone.validate()?;
        let mut denoise = params.denoise;
        denoise.tone_high_ev = statistics[2];
        denoise.input_origin = [4, 4];
        denoise.validate()?;
        let s2_active = denoise.global_active() || local.as_ref().is_some_and(|l| l.dehaze_active);
        // Conservative local guide dependency also covers local highlights/clarity at global zero.
        let need_tone = tone.needs_guide() || local.is_some() || repair.is_some();
        let halo = if s2_active || need_tone { 4 } else { 0 };
        let mut color = params.color;
        color.canvas = [roi.canvas_width as f32, roi.canvas_height as f32, roi.origin_x as f32, roi.origin_y as f32];
        color.guide_options[1] = 1.;
        color.validate()?;
        let need_coordinates = color.controls[3] != 0.
            || color.vignette_extra[3] > 1e-4
            || local_color.is_some()
            || local_pro_grading.is_some();
        let read_size = [requested_roi.width, requested_roi.height];
        let prepared: Result<_> = pm_render_contract::span_timing::measure(
            "wgpu.sourceUpload", "backend.wgpu", || {
                let wide = native.is_some() || source.is_f32()
                    || (wide_portrait && portrait.as_ref().is_some_and(|p| p.has_beauty_coverage()))
                    || repair.is_some() || self.resources.alpha_wide();
                let (input, key, hit) =
                    self.resources.source_for_output(ctx, pool, graph, source, source_roi, wide, direct)?;
                // S0 upload and offscreen readback are sequential. Keep existing ring
                // capacity charged, but reserve its growth only after the upload retires.
                if !direct {
                    let projected = staging.projected_bytes_for_format(read_size[0], read_size[1], texture_format)?;
                    if pool.reserve_staging(projected).is_err() {
                        staging.trim();
                        pool.reserve_staging(0)?;
                        pool.reserve_staging(staging.projected_bytes_for_format(
                            read_size[0], read_size[1], texture_format,
                        )?)?;
                    }
                }
                let guide = if s2_active || need_tone || color.controls[3] != 0. {
                    Some(self.resources.guide(ctx, pool, graph, source, &self.denoise, direct)?)
                } else { None };
                Ok((input, key, hit, guide))
            },
        );
        let (input, source_key, source_hit, guide) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                if !direct { pool.reserve_staging(staging.allocated_bytes())?; }
                return Err(error);
            }
        };
        roi.mip = source_key.roi.mip;
        let mut prepared_state = Some((input, source_key, source_hit, guide));
        let portrait_has_coverage = wide_portrait && portrait.as_ref().is_some_and(|p| p.has_beauty_coverage() || portrait_params.makeup.eyelight.active());
        let wide = native.is_some() || source.is_f32() || portrait_has_coverage
            || repair.is_some() || self.resources.alpha_wide();
        let s1_wide = native.is_some() || source.is_f32()
            || (portrait_has_coverage && (!s2_active || s3_wide))
            || repair.is_some() || self.resources.alpha_wide();
        let need_guide = s2_active || need_tone || color.controls[3] != 0.;
        let mut batch = Batch::with_buffer_budget(native.is_some() || direct);
        let mut pending = Vec::new();
        let mut stats = GraphStats::default();
        if source_hit { stats.hits += 1; } else { stats.dirty.insert(NodeId::SourcePyramid); }
        let mut encoder = Some(ctx.device.create_command_encoder(&Default::default()));
        let size = [roi.width, roi.height];
        let result = (|| {
            let warp_tex = warp.as_ref().map(|(texture, revision)| GeometryTexture { texture, revision: *revision });
            let person_tex = person.as_ref().map(|(texture, revision)| GeometryTexture { texture, revision: *revision });
            let frame = {
                let _span = pm_render_contract::span_timing::SpanTimer::start("wgpu.geometryFrame", "backend.wgpu");
                let first_input = &prepared_state.as_ref().unwrap().0;
                let first_source_key = prepared_state.as_ref().unwrap().1;
                let materials = GeometryMaterials {
                    geometry: &params.geometry,
                    warp: warp_tex,
                    person: person_tex,
                    repair: repair.as_ref(),
                    repair_revision,
                };
                let output = GeometryOutput {
                    roi,
                    halo,
                    wide: s1_wide,
                    target: if direct { GeometryTarget::DirectDisplay } else { GeometryTarget::Worker },
                };
                match self.geometry_frame(
                    GeometryRecording {
                        ctx, pool, graph, batch: &mut batch, encoder: encoder.as_mut().unwrap(),
                        pending: &mut pending, stats: &mut stats,
                    },
                    GeometrySource { input: first_input, key: first_source_key, pyramid: source },
                    &materials,
                    output,
                ) {
                    Ok(frame) => frame,
                    Err(error) if direct => return Err(error),
                    Err(first_err) => {
                        ctx.check_cancellation()?;
                        let err_msg = first_err.to_string();
                        if !(err_msg.contains("384 MiB") || err_msg.contains("budget")
                            || err_msg.to_ascii_lowercase().contains("memory"))
                        {
                            return Err(first_err);
                        }
                        let Some(store_ref) = store.as_deref_mut() else { return Err(first_err); };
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
                            self.resources.source(ctx, pool, graph, source, source_roi, wide)?;
                        let projected_retry = staging.projected_bytes_for_format(
                            read_size[0], read_size[1], texture_format,
                        )?;
                        pool.reserve_staging(projected_retry)?;
                        roi.mip = retry_key.roi.mip;
                        if retry_hit { stats.hits += 1; } else { stats.dirty.insert(NodeId::SourcePyramid); }
                        encoder = Some(ctx.device.create_command_encoder(&Default::default()));
                        let retry_frame = self.geometry_frame(
                            GeometryRecording {
                                ctx, pool, graph, batch: &mut batch, encoder: encoder.as_mut().unwrap(),
                                pending: &mut pending, stats: &mut stats,
                            },
                            GeometrySource { input: &retry_input, key: retry_key, pyramid: source },
                            &materials,
                            GeometryOutput { roi, target: GeometryTarget::Worker, ..output },
                        )?;
                        let retry_guide = if need_guide {
                            Some(self.resources.guide(ctx, pool, graph, source, &self.denoise, false)?)
                        } else { None };
                        if need_portrait {
                            portrait = store_ref.portrait(ctx, pool, source, portrait_params.skin.active_face)?;
                        }
                        prepared_state = Some((retry_input, retry_key, retry_hit, retry_guide));
                        retry_frame
                    }
                }
            };
            let (ref input, _source_key, _source_hit, ref guide) = *prepared_state.as_ref().unwrap();
            let (working, working_key) = pm_render_contract::span_timing::measure(
                "wgpu.denoiseFrame", "backend.wgpu", || self.denoise_frame(
                    ctx, pool, graph, &mut batch, encoder.as_mut().unwrap(), &mut pending,
                    &mut stats, &frame, guide.as_ref(), &denoise, source, roi, s2_active,
                    native.is_some() || s3_wide, local.as_ref(),
                ),
            )?;
            ctx.check_cancellation()?;
            let (working, working_key) = pm_render_contract::span_timing::measure(
                "wgpu.retouchComposite", "backend.wgpu", || self.apply_retouch_before_s3(
                    ctx, pool, graph, &mut batch, encoder.as_mut().unwrap(), &mut stats,
                    &working, working_key, roi, retouch, keep_texture,
                ),
            )?;
            // S3's F32 output is an internal surface. A local skin-material edit
            // alone must not change the precision used for the whole S5 image.
            let skin_input_format = (s3_active && !s3_wide).then(|| working.format());
            let (working, working_key) = pm_render_contract::span_timing::measure(
                "wgpu.beautyFrame", "backend.wgpu", || self.portrait.beauty.frame(
                    ctx, pool, graph, &mut batch, &mut encoder, &mut pending, &mut stats,
                    &portrait_params.beauty, &portrait_params.skin_texture_overrides,
                    portrait.as_ref(), beauty_sidecars.as_ref(),
                    &frame.fields, frame.key, &working, working_key, roi,
                    params.geometry.full_size, params.geometry.crop_affine,
                ),
            )?;
            let (toned, tone_key, headroom, headroom_key) = self.encode_s4_to_s6_stages(
                ctx, pool, graph, &mut batch, &mut encoder, &mut pending, &mut stats,
                &working, working_key,
                PostS3StageInputs {
                    frame: &frame, guide: guide.as_ref(), tone: &tone, portrait_params, skin_input_format,
                    portrait: portrait.as_ref(), relight: &params.relight, local: local.as_ref(),
                    roi, halo, need_tone, native: native.map(|(_, hdr)| hdr),
                },
            )?;
            let (toned, tone_key) = if let Some(pro) = local_pro_grading.as_ref() {
                let fmt = toned.format();
                let pro_key = crate::graph::node::NodeKey {
                    node: NodeId::ToneExposureLocal,
                    upstream: tone_key.fingerprint(),
                    parameters: crate::graph::node::fingerprint(&(
                        pro.version,
                        native.is_some(),
                        fmt,
                    )),
                    sidecars: frame.key.fingerprint(),
                    roi,
                };
                if let Some(cached) = graph.cache.get(pro_key) {
                    stats.hits += 1;
                    (cached, pro_key)
                } else {
                    let pass = if fmt == wgpu::TextureFormat::Rgba32Float {
                        self.pro_grading_f32.get_or_insert_with(|| {
                            crate::passes::local_pro_grading::LocalProGradingPass::new_for_format_cached(
                                &ctx.device,
                                wgpu::TextureFormat::Rgba32Float,
                                ctx.pipeline_cache(),
                            )
                        })
                    } else {
                        self.pro_grading.get_or_insert_with(|| {
                            crate::passes::local_pro_grading::LocalProGradingPass::new_for_format_cached(
                                &ctx.device,
                                wgpu::TextureFormat::Rgba16Float,
                                ctx.pipeline_cache(),
                            )
                        })
                    };
                    const PROTECTED_PRO: &[NodeId] = &[
                        NodeId::SourcePyramid,
                        NodeId::GeomWarp,
                        NodeId::DenoiseDehaze,
                        NodeId::PortraitReferences,
                        NodeId::ToneFields,
                        NodeId::PortraitBeauty,
                        NodeId::SkinToneLut,
                        NodeId::PortraitRelight,
                        NodeId::ToneExposureLocal,
                        NodeId::BeautyMakeup,
                    ];
                    let pro_out = batch.acquire(ctx, pool, graph, size, fmt, PROTECTED_PRO)?;
                    let buf_bytes =
                        std::mem::size_of::<crate::passes::local_pro_grading::ProGradingUniform>()
                            as u64
                            + (pro.records.len().max(1)
                                * std::mem::size_of::<
                                    crate::passes::local_pro_grading::ProGradingRecordGpu,
                                >()) as u64
                            + (pro.lut_data.len().max(1) * std::mem::size_of::<[f32; 4]>()) as u64;
                    batch.reserve_buffers(pool, buf_bytes)?;
                    pm_render_contract::span_timing::measure(
                        "wgpu.localProGrading",
                        "backend.wgpu",
                        || {
                            pass.encode(
                                &ctx.device,
                                encoder.as_mut().unwrap(),
                                &toned,
                                &pro_out,
                                Some(&frame.fields),
                                &crate::passes::local_pro_grading::LocalProGradingInputs {
                                    records: &pro.records,
                                    lut_data: &pro.lut_data,
                                    ai_masks: &pro.ai_masks,
                                    custom_masks: &pro.custom_masks,
                                    ai_metadata: pro.ai_metadata,
                                    custom_metadata: pro.custom_metadata,
                                    linear_io: native.is_none(),
                                },
                            )
                        },
                    )?;
                    pending.push(super::Pending {
                        key: pro_key,
                        main: pro_out.clone(),
                        auxiliary: vec![],
                    });
                    stats.dispatches += 1;
                    stats.dirty.insert(NodeId::ToneExposureLocal);
                    (pro_out, pro_key)
                }
            } else {
                (toned, tone_key)
            };
            self.finish_color_and_readback(
                ctx, pool, graph, staging, &mut batch, &mut encoder, &mut pending, &mut stats,
                ColorFinishInputs {
                    frame: &frame, input, guide: guide.as_ref(), toned: &toned, tone_key,
                    headroom: headroom.as_ref(), headroom_key, color: &color, curves,
                    local_color: local_color.as_ref(), need_coordinates, roi, requested_roi,
                    size, read_size, output_format, texture_format, native, target,
                },
            )
        })();
        commit_core_batch(
            ctx, pool, graph, staging, batch, encoder, pending, stats, result.is_ok(), direct,
        )?;
        let Some(pixels) = result? else { return Ok(CoreOutput::Submitted); };
        Ok(CoreOutput::Readback {
            pixels, width: read_size[0], height: read_size[1],
            elapsed_ms: started.elapsed().as_secs_f64() * 1000., mip: roi.mip,
        })
    }
}
