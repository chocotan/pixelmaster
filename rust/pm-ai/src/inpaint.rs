//! LaMa 512x512 ROI inpainting + Fast Harmonic Inpainting. Pixel inputs and outputs stay in Rust.

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage, RgbaImage};
use ndarray::Array4;
use ort::session::Session;

const SIZE: u32 = 512;

/// Keep the same protected pixels in either mode. Refinement additionally
/// reconstructs foreground color and alpha along a touching removal boundary.
pub enum InpaintEdges<'a> {
    Preserve,
    Refine(Option<&'a mut crate::matting_refine::MattingRefiner>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintEngine {
    /// Full LaMa-512 Fourier Convolution deep inpainting (best for complex backgrounds & large objects).
    Deep,
    /// Ultra-fast multi-scale harmonic diffusion + local grain synthesis (best for quick brush strokes & small clutter).
    Fast,
}

#[derive(Debug, Clone, Copy)]
pub struct InpaintOptions {
    /// Raw dilation radius in 1024px-normalized pixels.
    pub dilate_px: u32,
    /// Optional outward feather width in pixels (auto-scaled if `None`).
    pub feather_px: Option<u32>,
    /// True when the mask originates from SAM 2 (enforces minimum dilation to cover coarse 256x256 cells).
    pub from_sam2: bool,
    /// Engine selection (Deep AI vs Fast).
    pub engine: InpaintEngine,
}

impl Default for InpaintOptions {
    fn default() -> Self {
        Self {
            dilate_px: 14,
            feather_px: None,
            from_sam2: false,
            engine: InpaintEngine::Deep,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelTransform {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

pub struct LamaInpaint {
    session: Session,
}

impl LamaInpaint {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self { session })
    }

    /// Inpaint an arbitrary ROI with anti-bleed model-space dilation and outward-only feathering.
    pub fn infer(&mut self, image: &RgbImage, mask: &GrayImage) -> Result<RgbaImage> {
        self.infer_with_options(image, mask, None, None)
    }

    /// Inpaint an arbitrary ROI with optional subject protection and explicit outward feather radius.
    /// Run raw LaMa 512x512 inference and restore prediction + adaptive grain without compositing.
    pub(crate) fn predict_roi_rgb(
        &mut self,
        image: &RgbImage,
        mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
    ) -> Result<RgbImage> {
        anyhow::ensure!(
            image.dimensions() == mask.dimensions(),
            "LaMa image/mask dimensions differ"
        );
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty LaMa ROI");
        anyhow::ensure!(mask.pixels().any(|pixel| pixel[0] > 0), "empty LaMa mask");

        let (model_image, model_mask, transform) = prepare_model_inputs(image, mask);
        let context_clean = pre_denoise_high_iso_context(&model_image, &model_mask);
        let (image_input, mask_input) = build_inputs(context_clean.as_ref(), &model_mask);
        let image_value = ort::value::Value::from_array(image_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let mask_value = ort::value::Value::from_array(mask_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let (dimensions, data) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["image" => image_value, "mask" => mask_value],
            |error| anyhow::anyhow!("LaMa run: {error:?}"),
            |outputs| {
                let (_, output) = outputs.iter().next().context("LaMa model has no output")?;
                let (shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
                anyhow::ensure!(
                    dimensions == [1, 3, SIZE as usize, SIZE as usize],
                    "unexpected LaMa output {dimensions:?}"
                );
                Ok((dimensions, data.to_vec()))
            },
        )?;
        let _ = dimensions;
        let prediction_512 = output_to_rgb(&data);
        let mut prediction =
            restore_prediction(&prediction_512, image.width(), image.height(), transform);
        apply_adaptive_luma_grain(image, &mut prediction, mask, protect_mask);
        Ok(prediction)
    }

    pub fn infer_with_options(
        &mut self,
        image: &RgbImage,
        mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        feather_px: Option<u32>,
    ) -> Result<RgbaImage> {
        let prediction = self.predict_roi_rgb(image, mask, protect_mask)?;
        Ok(compose_patch_outward(
            image,
            &prediction,
            mask,
            protect_mask,
            feather_px,
        ))
    }

    /// Adaptive connected-component full-image inpainting (backward-compatible entry point).
    pub fn inpaint_adaptive(
        &mut self,
        full_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        dilate_px: u32,
    ) -> Result<Vec<AdaptivePatch>> {
        self.inpaint_adaptive_with_options(
            full_image,
            full_mask,
            protect_mask,
            InpaintOptions {
                dilate_px,
                feather_px: None,
                from_sam2: true,
                engine: InpaintEngine::Deep,
            },
        )
    }

    /// Adaptive connected-component full-image inpainting with full anti-regeneration options.
    pub fn inpaint_adaptive_with_options(
        &mut self,
        full_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
    ) -> Result<Vec<AdaptivePatch>> {
        self.inpaint_adaptive_with_options_and_cancel(
            full_image,
            full_mask,
            protect_mask,
            opts,
            || Ok(()),
        )
    }

    /// Adaptive connected-component inpainting with cancellation checks between components.
    pub fn inpaint_adaptive_with_options_and_cancel<C>(
        &mut self,
        full_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
        check_cancel: C,
    ) -> Result<Vec<AdaptivePatch>>
    where
        C: Fn() -> Result<()>,
    {
        self.inpaint_adaptive_with_refiner(
            full_image,
            full_mask,
            protect_mask,
            opts,
            None,
            check_cancel,
        )
    }

    /// Adaptive connected-component inpainting with optional neural boundary matting refiner.
    pub fn inpaint_adaptive_with_refiner<C>(
        &mut self,
        full_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
        matting_refiner: Option<&mut crate::matting_refine::MattingRefiner>,
        check_cancel: C,
    ) -> Result<Vec<AdaptivePatch>>
    where
        C: Fn() -> Result<()>,
    {
        if opts.engine == InpaintEngine::Fast {
            return fast_inpaint_adaptive_with_refiner(
                full_image,
                full_mask,
                protect_mask,
                opts,
                matting_refiner,
                check_cancel,
            );
        }
        inpaint_adaptive_driver(
            full_image,
            full_mask,
            protect_mask,
            opts,
            InpaintEdges::Refine(matting_refiner),
            check_cancel,
            |roi_img, roi_mask, roi_prot| self.predict_roi_rgb(roi_img, roi_mask, roi_prot),
        )
    }

    /// High-resolution local-ROI adaptive inpainting: extracts each mask component's square context
    /// directly from a caller-provided high-resolution source renderer (capped at `MAX_HD_ROI_EDGE`
    /// per ROI so small clutter gets full 1:1 sharpness into LaMa 512 without inflating huge masks).
    pub fn inpaint_adaptive_hd_with_cancel<R, C>(
        &mut self,
        base_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
        render_hd_roi: R,
        check_cancel: C,
    ) -> Result<Vec<AdaptivePatch>>
    where
        R: FnMut([f32; 4], u32, u32) -> Result<Option<RgbImage>>,
        C: Fn() -> Result<()>,
    {
        self.inpaint_adaptive_hd_with_refiner(
            base_image,
            full_mask,
            protect_mask,
            opts,
            None,
            render_hd_roi,
            check_cancel,
        )
    }

    /// High-resolution local-ROI adaptive inpainting with optional neural boundary matting refiner.
    pub fn inpaint_adaptive_hd_with_refiner<R, C>(
        &mut self,
        base_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
        matting_refiner: Option<&mut crate::matting_refine::MattingRefiner>,
        render_hd_roi: R,
        check_cancel: C,
    ) -> Result<Vec<AdaptivePatch>>
    where
        R: FnMut([f32; 4], u32, u32) -> Result<Option<RgbImage>>,
        C: Fn() -> Result<()>,
    {
        self.inpaint_adaptive_hd_with_edges(
            base_image, full_mask, protect_mask, opts, InpaintEdges::Refine(matting_refiner),
            render_hd_roi, check_cancel,
        )
    }

    pub fn inpaint_adaptive_hd_with_edges<R, C>(
        &mut self,
        base_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        opts: InpaintOptions,
        edges: InpaintEdges<'_>,
        mut render_hd_roi: R,
        check_cancel: C,
    ) -> Result<Vec<AdaptivePatch>>
    where
        R: FnMut([f32; 4], u32, u32) -> Result<Option<RgbImage>>,
        C: Fn() -> Result<()>,
    {
        if opts.engine == InpaintEngine::Fast {
            return fast_inpaint_adaptive_with_edges(
                base_image,
                full_mask,
                protect_mask,
                opts,
                edges,
                check_cancel,
            );
        }
        inpaint_adaptive_driver_ex(
            base_image,
            full_mask,
            protect_mask,
            opts,
            edges,
            &mut render_hd_roi,
            check_cancel,
            |roi_img, roi_mask, roi_prot| self.predict_roi_rgb(roi_img, roi_mask, roi_prot),
        )
    }
}

/// Fast CPU multi-scale harmonic inpainting (zero ONNX latency, ideal for quick brush mode).
pub fn fast_inpaint_adaptive(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
) -> Result<Vec<AdaptivePatch>> {
    fast_inpaint_adaptive_with_cancel(full_image, full_mask, protect_mask, opts, || Ok(()))
}

/// Fast CPU multi-scale harmonic inpainting with cancellation checks between components.
pub fn fast_inpaint_adaptive_with_cancel<C>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    check_cancel: C,
) -> Result<Vec<AdaptivePatch>>
where
    C: Fn() -> Result<()>,
{
    fast_inpaint_adaptive_with_refiner(full_image, full_mask, protect_mask, opts, None, check_cancel)
}

/// Fast CPU multi-scale harmonic inpainting with optional neural boundary matting refiner.
pub fn fast_inpaint_adaptive_with_refiner<C>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    matting_refiner: Option<&mut crate::matting_refine::MattingRefiner>,
    check_cancel: C,
) -> Result<Vec<AdaptivePatch>>
where
    C: Fn() -> Result<()>,
{
    fast_inpaint_adaptive_with_edges(
        full_image, full_mask, protect_mask, opts, InpaintEdges::Refine(matting_refiner),
        check_cancel,
    )
}

pub fn fast_inpaint_adaptive_with_edges<C>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    edges: InpaintEdges<'_>,
    check_cancel: C,
) -> Result<Vec<AdaptivePatch>>
where
    C: Fn() -> Result<()>,
{
    inpaint_adaptive_driver(
        full_image,
        full_mask,
        protect_mask,
        opts,
        edges,
        check_cancel,
        |roi_img, roi_mask, _roi_prot| Ok(fast_inpaint_roi(roi_img, roi_mask)),
    )
}

const MAX_HD_ROI_EDGE: u32 = 1024;

fn inpaint_adaptive_driver<F, C>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    edges: InpaintEdges<'_>,
    check_cancel: C,
    predict_roi: F,
) -> Result<Vec<AdaptivePatch>>
where
    F: FnMut(&RgbImage, &GrayImage, Option<&GrayImage>) -> Result<RgbImage>,
    C: Fn() -> Result<()>,
{
    inpaint_adaptive_driver_ex(
        full_image,
        full_mask,
        protect_mask,
        opts,
        edges,
        &mut |_, _, _| Ok(None),
        check_cancel,
        predict_roi,
    )
}

fn inpaint_mask(
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    dilate_px: u32,
    from_sam2: bool,
) -> (GrayImage, Option<(f64, f64)>) {
    let (fw, fh) = full_mask.dimensions();
    let eff_dilate = normalize_dilate_px(dilate_px, fw, fh, from_sam2);
    let mut work_mask = if eff_dilate > 0 {
        dilate_disk_mask(full_mask, eff_dilate)
    } else {
        full_mask.clone()
    };

    // Keep exact non-dilated hero prior (no blind +2px outward dilation locking touching clutter).
    // Compute hero centroid once for background-biased 1:1 ROI framing.
    let mut hero_cx = 0.0_f64;
    let mut hero_cy = 0.0_f64;
    let mut hero_cnt = 0.0_f64;
    if let Some(pm) = protect_mask {
        for y in 0..fh {
            for x in 0..fw {
                if pm.get_pixel(x, y)[0] > 127 {
                    work_mask.put_pixel(x, y, image::Luma([0]));
                    hero_cx += f64::from(x);
                    hero_cy += f64::from(y);
                    hero_cnt += 1.0;
                }
            }
        }
    }
    let hero_centroid = (hero_cnt > 0.0).then(|| (hero_cx / hero_cnt, hero_cy / hero_cnt));

    (work_mask, hero_centroid)
}

fn context_rect(
    fw: u32,
    fh: u32,
    [bx0, by0, bx1, by1]: [u32; 4],
    hero_centroid: Option<(f64, f64)>,
) -> [u32; 4] {
    let bw = (bx1 - bx0).max(1);
    let bh = (by1 - by0).max(1);
    // 1:1 square context window eliminates letterbox barcode streaks & maximizes 2D FFC context.
    let ctx_side = ((bw.max(bh) as f32 * 2.2)
        .max(bw.min(bh) as f32 * 3.0)
        .round()
        .max(360.0)) as u32;
    let ctx_w = ctx_side.min(fw);
    let ctx_h = ctx_side.min(fh);

    let mut cx = ((bx0 + bx1) as f64) * 0.5;
    let mut cy = ((by0 + by1) as f64) * 0.5;
    // Shift ROI center away from hero centroid toward pure background while keeping >=32px margin.
    if let Some((hcx, hcy)) = hero_centroid {
        let dx = cx - hcx;
        let dy = cy - hcy;
        let len = dx.hypot(dy);
        if len > 1e-3 {
            let ux = dx / len;
            let uy = dy / len;
            cx += 0.26 * ctx_w as f64 * ux;
            cy += 0.16 * ctx_h as f64 * uy;
        }
    }
    let mut rx0 = (cx - ctx_w as f64 * 0.5).round().max(0.0) as u32;
    let mut ry0 = (cy - ctx_h as f64 * 0.5).round().max(0.0) as u32;
    // Guarantee >= 32 px margin around component bbox whenever ROI fits.
    let margin = 32u32;
    let max_rx0 = bx0.saturating_sub(margin);
    let min_rx0 = bx1.saturating_add(margin).saturating_sub(ctx_w);
    if min_rx0 <= max_rx0 {
        rx0 = rx0.clamp(min_rx0, max_rx0);
    }
    let max_ry0 = by0.saturating_sub(margin);
    let min_ry0 = by1.saturating_add(margin).saturating_sub(ctx_h);
    if min_ry0 <= max_ry0 {
        ry0 = ry0.clamp(min_ry0, max_ry0);
    }
    if rx0 + ctx_w > fw {
        rx0 = fw.saturating_sub(ctx_w);
    }
    if ry0 + ctx_h > fh {
        ry0 = fh.saturating_sub(ctx_h);
    }
    let rw = ctx_w.min(fw - rx0);
    let rh = ctx_h.min(fh - ry0);

    [rx0, ry0, rw, rh]
}

/// Use exactly the component grouping and context geometry of the inpainting pass.
/// A small margin accommodates changes to the boundary during matting in the worker.
pub fn plan_hd_inpaint_rois(
    mask: &GrayImage,
    protect: Option<&GrayImage>,
    dilate_px: u32,
    from_sam2: bool,
    limit: usize,
) -> Vec<[f32; 4]> {
    let (w, h) = mask.dimensions();
    let (work, centroid) = inpaint_mask(mask, protect, dilate_px, from_sam2);
    let (components, _) = extract_mask_components_with_labels(&work, 8);
    let margin = 24;
    components.into_iter().filter_map(|component| {
        let [x, y, rw, rh] = context_rect(w, h, component, centroid);
        if rw.max(rh) >= 960 {
            return None;
        }
        Some([
            x.saturating_sub(margin) as f32 / w as f32,
            y.saturating_sub(margin) as f32 / h as f32,
            (x + rw + margin).min(w) as f32 / w as f32,
            (y + rh + margin).min(h) as f32 / h as f32,
        ])
    }).take(limit).collect()
}

#[allow(clippy::too_many_arguments)]
fn inpaint_adaptive_driver_ex<R, F, C>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    mut edges: InpaintEdges<'_>,
    render_hd_roi: &mut R,
    check_cancel: C,
    mut predict_roi: F,
) -> Result<Vec<AdaptivePatch>>
where
    R: FnMut([f32; 4], u32, u32) -> Result<Option<RgbImage>>,
    F: FnMut(&RgbImage, &GrayImage, Option<&GrayImage>) -> Result<RgbImage>,
    C: Fn() -> Result<()>,
{
    check_cancel()?;
    let (fw, fh) = full_image.dimensions();
    anyhow::ensure!(full_mask.dimensions() == (fw, fh), "mask size mismatch");
    if let Some(pm) = protect_mask {
        anyhow::ensure!(pm.dimensions() == (fw, fh), "protect_mask size mismatch");
    }

    let (work_mask, hero_centroid) =
        inpaint_mask(full_mask, protect_mask, opts.dilate_px, opts.from_sam2);
    let (components, comp_grid) = extract_mask_components_with_labels(&work_mask, 8);
    if components.is_empty() {
        return Ok(Vec::new());
    }

    let mut working_rgb = full_image.clone();
    let mut patches = Vec::with_capacity(components.len());
    for (comp_idx, comp_box) in components.into_iter().enumerate() {
        check_cancel()?;
        let comp_id = (comp_idx + 1) as u32;
        let [bx0, by0, bx1, by1] = comp_box;
        let [rx0, ry0, rw, rh] = context_rect(fw, fh, comp_box, hero_centroid);
        let roi_rect_norm = [
            rx0 as f32 / fw as f32,
            ry0 as f32 / fh as f32,
            (rx0 + rw) as f32 / fw as f32,
            (ry0 + rh) as f32 / fh as f32,
        ];
        let base_roi_img = image::imageops::crop_imm(&working_rgb, rx0, ry0, rw, rh).to_image();
        let hd_candidate = render_hd_roi(roi_rect_norm, rw, rh)?;
        // Cap HD ROI working edge at MAX_HD_ROI_EDGE so small clutter gets sharp 1:1 context
        // while large objects never bloat EDT or patch memory without improving 512px LaMa detail.
        let (work_roi_img, work_rw, work_rh, hd_active) = match hd_candidate {
            Some(hd) if hd.width() > rw || hd.height() > rh => {
                let scale = (MAX_HD_ROI_EDGE as f32 / hd.width().max(hd.height()).max(1) as f32)
                    .min(1.0);
                let tw = ((hd.width() as f32 * scale).round() as u32).max(rw);
                let th = ((hd.height() as f32 * scale).round() as u32).max(rh);
                let resized = if tw != hd.width() || th != hd.height() {
                    image::imageops::resize(&hd, tw, th, image::imageops::FilterType::Triangle)
                } else {
                    hd
                };
                (resized, tw, th, true)
            }
            _ => (base_roi_img, rw, rh, false),
        };

        // Mask ALL `work_mask` pixels inside the ROI window (not just `comp_box`) so adjacent
        // fragments inside the context crop can never be copied back by LaMa FFC!
        let mut roi_mask_base = GrayImage::new(rw, rh);
        let mut comp_only_base = GrayImage::new(rw, rh);
        let mut has_fg = false;
        for y in 0..rh {
            for x in 0..rw {
                if work_mask.get_pixel(rx0 + x, ry0 + y)[0] > 127 {
                    roi_mask_base.put_pixel(x, y, image::Luma([255]));
                    has_fg = true;
                    if comp_grid.label_at(rx0 + x, ry0 + y) == comp_id {
                        comp_only_base.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
        }
        if !has_fg {
            continue;
        }
        let roi_prot_base = protect_mask
            .map(|pm| image::imageops::crop_imm(pm, rx0, ry0, rw, rh).to_image());

        let (roi_mask, comp_only_mask, roi_prot) = if hd_active {
            let m = image::imageops::resize(
                &roi_mask_base,
                work_rw,
                work_rh,
                image::imageops::FilterType::Nearest,
            );
            let c = image::imageops::resize(
                &comp_only_base,
                work_rw,
                work_rh,
                image::imageops::FilterType::Nearest,
            );
            let p = roi_prot_base.as_ref().map(|pm| {
                image::imageops::resize(pm, work_rw, work_rh, image::imageops::FilterType::Triangle)
            });
            (m, c, p)
        } else {
            (roi_mask_base, comp_only_base, roi_prot_base)
        };

        let feather_r = resolve_feather_px(work_rw, work_rh, fw, fh, opts.feather_px);
        let seam_plan = match (&mut edges, roi_prot.as_ref()) {
            (InpaintEdges::Refine(refiner), Some(pm)) => crate::inpaint_seam_shield::plan_seam_shield(
                &work_roi_img,
                &roi_mask,
                pm,
                refiner.as_deref_mut(),
            ),
            _ => None,
        };
        let mut patch_rgba = if let Some(plan) = seam_plan.as_ref() {
            let clean_bg = predict_roi(&work_roi_img, &plan.lama_mask, roi_prot.as_ref())?;
            crate::inpaint_seam_shield::compose_patch_seam_shield(
                &work_roi_img,
                &clean_bg,
                plan,
                feather_r,
            )
        } else {
            let prediction = predict_roi(&work_roi_img, &roi_mask, roi_prot.as_ref())?;
            compose_patch_outward(
                &work_roi_img,
                &prediction,
                &roi_mask,
                roi_prot.as_ref(),
                Some(feather_r),
            )
        };
        check_cancel()?;

        // Isolate this component's outward footprint so overlapping component bounding boxes
        // never duplicate or bleed another component's alpha into this patch.
        let own_footprint = dilate_disk_mask(&comp_only_mask, feather_r + 2);
        for y in 0..work_rh {
            for x in 0..work_rw {
                if own_footprint.get_pixel(x, y)[0] <= 127 {
                    patch_rgba.get_pixel_mut(x, y).0[3] = 0;
                }
            }
        }

        // Compute tight footprint in working ROI space and base image space
        let sx = work_rw as f32 / rw as f32;
        let sy = work_rh as f32 / rh as f32;
        let pad_base = ((feather_r as f32 / sx.min(sy)).ceil() as u32) + 2;
        let b_px0 = bx0.saturating_sub(pad_base).max(rx0) - rx0;
        let b_py0 = by0.saturating_sub(pad_base).max(ry0) - ry0;
        let b_px1 = (bx1.saturating_add(pad_base)).min(rx0 + rw) - rx0;
        let b_py1 = (by1.saturating_add(pad_base)).min(ry0 + rh) - ry0;
        let b_tw = (b_px1 - b_px0).max(1);
        let b_th = (b_py1 - b_py0).max(1);

        let w_px0 = ((b_px0 as f32 * sx).floor() as u32).min(work_rw.saturating_sub(1));
        let w_py0 = ((b_py0 as f32 * sy).floor() as u32).min(work_rh.saturating_sub(1));
        let w_px1 = ((b_px1 as f32 * sx).ceil() as u32).clamp(w_px0 + 1, work_rw);
        let w_py1 = ((b_py1 as f32 * sy).ceil() as u32).clamp(w_py0 + 1, work_rh);
        let w_tw = (w_px1 - w_px0).max(1);
        let w_th = (w_py1 - w_py0).max(1);

        // Blend into `working_rgb` so subsequent overlapping ROIs see already-erased background
        let base_blend_rgba: std::borrow::Cow<'_, RgbaImage> = if hd_active {
            std::borrow::Cow::Owned(image::imageops::resize(
                &patch_rgba,
                rw,
                rh,
                image::imageops::FilterType::Triangle,
            ))
        } else {
            std::borrow::Cow::Borrowed(&patch_rgba)
        };
        for y in b_py0..(b_py0 + b_th) {
            for x in b_px0..(b_px0 + b_tw) {
                let p = base_blend_rgba.get_pixel(x, y).0;
                if p[3] == 0 {
                    continue;
                }
                let a = p[3] as f32 / 255.0;
                let dst = working_rgb.get_pixel(rx0 + x, ry0 + y).0;
                let blended = [
                    (dst[0] as f32 * (1.0 - a) + p[0] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    (dst[1] as f32 * (1.0 - a) + p[1] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    (dst[2] as f32 * (1.0 - a) + p[2] as f32 * a).round().clamp(0.0, 255.0) as u8,
                ];
                *working_rgb.get_pixel_mut(rx0 + x, ry0 + y) = image::Rgb(blended);
            }
        }

        let tight = image::imageops::crop_imm(&patch_rgba, w_px0, w_py0, w_tw, w_th).to_image();
        let norm_x0 = (rx0 as f32 + w_px0 as f32 / sx) / fw as f32;
        let norm_y0 = (ry0 as f32 + w_py0 as f32 / sy) / fh as f32;
        let norm_x1 = (rx0 as f32 + (w_px0 + w_tw) as f32 / sx) / fw as f32;
        let norm_y1 = (ry0 as f32 + (w_py0 + w_th) as f32 / sy) / fh as f32;
        patches.push(AdaptivePatch {
            rect_norm: [
                norm_x0.clamp(0.0, 1.0),
                norm_y0.clamp(0.0, 1.0),
                norm_x1.clamp(0.0, 1.0),
                norm_y1.clamp(0.0, 1.0),
            ],
            rgba: tight,
        });
    }
    Ok(patches)
}

/// One tight feathered RGBA patch produced by `LamaInpaint::inpaint_adaptive`.
#[derive(Debug, Clone)]
pub struct AdaptivePatch {
    pub rect_norm: [f32; 4],
    pub rgba: RgbaImage,
}

/// Resolution-normalized dilation radius with SAM 2 coarse-grid floor.
pub fn normalize_dilate_px(dilate_px: u32, img_w: u32, img_h: u32, from_sam2: bool) -> u32 {
    if dilate_px == 0 {
        return 0;
    }
    let min_dim = img_w.min(img_h).max(1) as f32;
    let scaled = ((dilate_px as f32) * (min_dim / 1024.0)).round() as u32;
    let floor = if from_sam2 {
        (img_w.max(img_h) + 255) / 256 + 4
    } else {
        1
    };
    scaled.max(floor)
}

fn resolve_feather_px(roi_w: u32, roi_h: u32, img_w: u32, img_h: u32, explicit: Option<u32>) -> u32 {
    if let Some(f) = explicit {
        // Scale explicit feather from 1024px-normalized UI units consistently with `normalize_dilate_px`.
        let scale = img_w.min(img_h).max(1) as f32 / 1024.0;
        let scaled = ((f as f32) * scale).round() as u32;
        return scaled.clamp(1, 48);
    }
    let shortest = roi_w.min(roi_h).max(1) as f32;
    (shortest * 0.015).round().clamp(4.0, 16.0) as u32
}

fn resolve_feather_px_local(w: u32, h: u32, explicit: Option<u32>) -> u32 {
    if let Some(f) = explicit {
        return f.clamp(1, 48);
    }
    let shortest = w.min(h).max(1) as f32;
    (shortest * 0.015).round().clamp(4.0, 16.0) as u32
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(n)).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

/// Exact 2D squared Euclidean distance to the nearest foreground pixel (`mask > 127`) in O(W*H).
pub(crate) fn edt_sq_2d(mask: &GrayImage) -> Vec<f32> {
    let (w, h) = mask.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    const INF: f32 = 1.0e18;
    let mut tmp = vec![INF; wu * hu];
    let mut col_in = vec![INF; hu];
    let mut col_out = vec![INF; hu];
    let mut v = vec![0usize; wu.max(hu) + 1];
    let mut z = vec![0.0f32; wu.max(hu) + 2];

    for x in 0..wu {
        for y in 0..hu {
            col_in[y] = if mask.get_pixel(x as u32, y as u32)[0] > 127 {
                0.0
            } else {
                INF
            };
        }
        edt_1d(&col_in, &mut col_out, &mut v, &mut z);
        for y in 0..hu {
            tmp[y * wu + x] = col_out[y];
        }
    }

    let mut dist_sq = vec![INF; wu * hu];
    let mut row_out = vec![INF; wu];
    for y in 0..hu {
        let row_in = &tmp[y * wu..(y + 1) * wu];
        edt_1d(row_in, &mut row_out, &mut v, &mut z);
        dist_sq[y * wu..(y + 1) * wu].copy_from_slice(&row_out);
    }
    dist_sq
}

/// True circular Euclidean disk dilation on a binary mask (zero box-corner artifacts).
pub fn dilate_disk_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    if radius == 0 {
        return mask.clone();
    }
    let (w, h) = mask.dimensions();
    let dist_sq = edt_sq_2d(mask);
    let r2 = (radius as f32) * (radius as f32) + 1e-3;
    let mut out = GrayImage::new(w, h);
    let wu = w as usize;
    for y in 0..h as usize {
        for x in 0..wu {
            if dist_sq[y * wu + x] <= r2 {
                out.put_pixel(x as u32, y as u32, image::Luma([255]));
            }
        }
    }
    out
}

/// Backward-compatible alias backed by true Euclidean disk dilation.
pub fn dilate_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    dilate_disk_mask(mask, radius)
}

struct ComponentLabelGrid {
    stride: u32,
    gw: u32,
    gh: u32,
    labels: Vec<u32>,
}

impl ComponentLabelGrid {
    fn label_at(&self, x: u32, y: u32) -> u32 {
        let gx = (x / self.stride).min(self.gw.saturating_sub(1));
        let gy = (y / self.stride).min(self.gh.saturating_sub(1));
        self.labels[(gy * self.gw + gx) as usize]
    }
}

/// Extract connected-component bounding boxes `[x0, y0, x1, y1]` (on a downscaled grid for speed),
/// merge nearby boxes (`merge_gap` px), and return the merged component label grid so overlapping
/// component bounding boxes stay cleanly isolated.
fn extract_mask_components_with_labels(
    mask: &GrayImage,
    min_pixels: u32,
) -> (Vec<[u32; 4]>, ComponentLabelGrid) {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return (
            Vec::new(),
            ComponentLabelGrid {
                stride: 1,
                gw: 0,
                gh: 0,
                labels: Vec::new(),
            },
        );
    }
    let stride = (w.max(h) / 256).clamp(1, 8);
    let gw = (w + stride - 1) / stride;
    let gh = (h + stride - 1) / stride;
    let mut grid = vec![0u8; (gw * gh) as usize];
    for y in 0..h {
        let gy = y / stride;
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 127 {
                grid[(gy * gw + x / stride) as usize] = 1;
            }
        }
    }
    let mut labels = vec![0u32; (gw * gh) as usize];
    let mut raw_boxes: Vec<([u32; 4], u32)> = Vec::new();
    let mut next_label = 1u32;
    let mut queue = std::collections::VecDeque::new();
    let mut cells = Vec::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let si = (sy * gw + sx) as usize;
            if grid[si] == 0 || labels[si] != 0 {
                continue;
            }
            let lbl = next_label;
            next_label += 1;
            labels[si] = lbl;
            queue.push_back((sx, sy));
            cells.clear();
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            while let Some((cx, cy)) = queue.pop_front() {
                cells.push((cy * gw + cx) as usize);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as u32) < gw && (ny as u32) < gh {
                        let ni = (ny as u32 * gw + nx as u32) as usize;
                        if grid[ni] != 0 && labels[ni] == 0 {
                            labels[ni] = lbl;
                            queue.push_back((nx as u32, ny as u32));
                        }
                    }
                }
            }
            if (cells.len() as u32) * stride * stride >= min_pixels {
                raw_boxes.push((
                    [
                        x0 * stride,
                        y0 * stride,
                        ((x1 + 1) * stride).min(w),
                        ((y1 + 1) * stride).min(h),
                    ],
                    lbl,
                ));
            } else {
                for &idx in &cells {
                    labels[idx] = 0;
                }
            }
        }
    }
    // Track label remapping when merging nearby boxes within 24px gap
    let mut remap: Vec<u32> = (0..next_label).collect();
    let mut boxes: Vec<([u32; 4], Vec<u32>)> =
        raw_boxes.into_iter().map(|(b, l)| (b, vec![l])).collect();
    let gap = 24u32;
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = boxes[i].0;
                let b = boxes[j].0;
                let overlap_x = a[0] <= b[2].saturating_add(gap) && b[0] <= a[2].saturating_add(gap);
                let overlap_y = a[1] <= b[3].saturating_add(gap) && b[1] <= a[3].saturating_add(gap);
                if overlap_x && overlap_y {
                    boxes[i].0 = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    let moved = boxes.remove(j).1;
                    boxes[i].1.extend(moved);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    let mut final_boxes = Vec::with_capacity(boxes.len());
    for (idx, (b, members)) in boxes.into_iter().enumerate() {
        let final_id = (idx + 1) as u32;
        for m in members {
            remap[m as usize] = final_id;
        }
        final_boxes.push(b);
    }
    for l in &mut labels {
        *l = remap[*l as usize];
    }
    (
        final_boxes,
        ComponentLabelGrid {
            stride,
            gw,
            gh,
            labels,
        },
    )
}

mod executor;

fn model_transform(width: u32, height: u32) -> ModelTransform {
    let scale = SIZE as f32 / width.max(height) as f32;
    let scaled_width = ((width as f32 * scale).round() as u32).clamp(1, SIZE);
    let scaled_height = ((height as f32 * scale).round() as u32).clamp(1, SIZE);
    ModelTransform {
        x: (SIZE - scaled_width) / 2,
        y: (SIZE - scaled_height) / 2,
        width: scaled_width,
        height: scaled_height,
    }
}

/// Conservative max-pool mask resampling: any source mask pixel `> 0` lights up its entire
/// corresponding target footprint so `Triangle`-filtered RGB bleed NEVER leaks outside the mask.
fn downsample_mask_conservative(mask: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let (src_w, src_h) = mask.dimensions();
    let mut out = GrayImage::from_pixel(dst_w, dst_h, image::Luma([0]));
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let sx_scale = dst_w as f32 / src_w as f32;
    let sy_scale = dst_h as f32 / src_h as f32;
    for y in 0..src_h {
        for x in 0..src_w {
            if mask.get_pixel(x, y)[0] == 0 {
                continue;
            }
            let x0 = ((x as f32) * sx_scale).floor().max(0.0) as u32;
            let x1 = (((x + 1) as f32) * sx_scale).ceil().min(dst_w as f32) as u32;
            let y0 = ((y as f32) * sy_scale).floor().max(0.0) as u32;
            let y1 = (((y + 1) as f32) * sy_scale).ceil().min(dst_h as f32) as u32;
            let x_end = x1.max(x0 + 1).min(dst_w);
            let y_end = y1.max(y0 + 1).min(dst_h);
            for dy in y0..y_end {
                for dx in x0..x_end {
                    out.put_pixel(dx, dy, image::Luma([255]));
                }
            }
        }
    }
    out
}

/// Preserve ROI geometry inside the square model input.
/// Uses conservative max-pool mask downsampling + 3px model-space disk dilation so
/// `FilterType::Triangle` RGB downsampling never bleeds object borders outside `mask == 1`.
fn prepare_model_inputs(
    image: &RgbImage,
    mask: &GrayImage,
) -> (RgbImage, GrayImage, ModelTransform) {
    let transform = model_transform(image.width(), image.height());
    let resized_image = image::imageops::resize(
        image,
        transform.width,
        transform.height,
        image::imageops::FilterType::Triangle,
    );
    let mut resized_mask = downsample_mask_conservative(mask, transform.width, transform.height);

    // Dilate by +3px in 512px model space to strictly cover Triangle filter support & edge halos,
    // unless the mask already covers almost the entire ROI.
    let fg_pixels = resized_mask.pixels().filter(|p| p[0] > 127).count();
    let total_pixels = (transform.width * transform.height).max(1) as usize;
    if fg_pixels > 0 && fg_pixels * 100 < total_pixels * 92 {
        resized_mask = dilate_disk_mask(&resized_mask, 3);
    }

    let mut model_image = RgbImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let source_y = y
            .saturating_sub(transform.y)
            .min(transform.height.saturating_sub(1));
        for x in 0..SIZE {
            let source_x = x
                .saturating_sub(transform.x)
                .min(transform.width.saturating_sub(1));
            model_image.put_pixel(x, y, *resized_image.get_pixel(source_x, source_y));
        }
    }
    // Replicate edge mask values into letterbox bars matching `model_image` so holes touching
    // the ROI edge never leak 1D barcode streaks as valid background context into LaMa 2D FFC.
    let mut model_mask = GrayImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let source_y = y
            .saturating_sub(transform.y)
            .min(transform.height.saturating_sub(1));
        for x in 0..SIZE {
            let source_x = x
                .saturating_sub(transform.x)
                .min(transform.width.saturating_sub(1));
            model_mask.put_pixel(x, y, *resized_mask.get_pixel(source_x, source_y));
        }
    }
    (model_image, model_mask, transform)
}

fn restore_prediction(
    prediction: &RgbImage,
    width: u32,
    height: u32,
    transform: ModelTransform,
) -> RgbImage {
    let content = image::imageops::crop_imm(
        prediction,
        transform.x,
        transform.y,
        transform.width,
        transform.height,
    )
    .to_image();
    image::imageops::resize(
        &content,
        width,
        height,
        image::imageops::FilterType::Triangle,
    )
}

/// Edge-preserving context pre-denoise applied strictly to the model's unmasked 512×512
/// tensor copy under high-ISO noise (MAD >= 2.8) so FFC layers do not hallucinate periodic
/// Fourier grids. The untouched original `image` is retained for compositing and grain matching.
fn pre_denoise_high_iso_context<'a>(
    image: &'a RgbImage,
    mask: &GrayImage,
) -> std::borrow::Cow<'a, RgbImage> {
    let (w, h) = image.dimensions();
    if w < 16 || h < 16 {
        return std::borrow::Cow::Borrowed(image);
    }
    let mut diffs = Vec::with_capacity(((w * h) / 4) as usize);
    for y in (2..(h - 2)).step_by(2) {
        for x in (2..(w - 2)).step_by(2) {
            if mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            let lum = |px: u32, py: u32| -> f32 {
                let p = image.get_pixel(px, py).0;
                0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
            };
            let c = lum(x, y);
            let lap = (c - 0.25 * (lum(x - 1, y) + lum(x + 1, y) + lum(x, y - 1) + lum(x, y + 1))).abs();
            if lap < 28.0 {
                diffs.push(lap);
            }
        }
    }
    if diffs.len() < 64 {
        return std::borrow::Cow::Borrowed(image);
    }
    let mid = diffs.len() / 2;
    let (_, &mut median, _) = diffs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let noise_sigma = median * 1.4826 * 1.4;
    if noise_sigma < 2.8 {
        return std::borrow::Cow::Borrowed(image);
    }
    let range_sigma = (noise_sigma * 2.2).clamp(6.0, 24.0);
    let inv_two_r2 = -0.5 / (range_sigma * range_sigma);
    let mut filtered = image.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            let c = image.get_pixel(x, y).0;
            let cl = 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = (x as i32 + dx) as u32;
                    let ny = (y as i32 + dy) as u32;
                    if mask.get_pixel(nx, ny)[0] > 127 {
                        continue;
                    }
                    let n = image.get_pixel(nx, ny).0;
                    let nl = 0.299 * n[0] as f32 + 0.587 * n[1] as f32 + 0.114 * n[2] as f32;
                    let dl = nl - cl;
                    let spatial = if dx == 0 && dy == 0 {
                        1.0
                    } else if dx == 0 || dy == 0 {
                        0.75
                    } else {
                        0.5
                    };
                    let weight = spatial * (dl * dl * inv_two_r2).exp();
                    for ch in 0..3 {
                        acc[ch] += n[ch] as f32 * weight;
                    }
                    wsum += weight;
                }
            }
            if wsum > 1e-4 {
                filtered.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        (acc[0] / wsum).round().clamp(0.0, 255.0) as u8,
                        (acc[1] / wsum).round().clamp(0.0, 255.0) as u8,
                        (acc[2] / wsum).round().clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }
    std::borrow::Cow::Owned(filtered)
}

/// Strictly zero RGB input wherever `mask == 1` (`image * (1 - mask)`), matching LaMa's
/// training contract so no leaked foreground pixel can trigger FFC object regeneration.
fn build_inputs(image: &RgbImage, mask: &GrayImage) -> (Array4<f32>, Array4<f32>) {
    let mut image_input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
    let mut mask_input = Array4::<f32>::zeros((1, 1, SIZE as usize, SIZE as usize));
    for y in 0..SIZE {
        for x in 0..SIZE {
            let is_masked = mask.get_pixel(x, y)[0] > 127;
            if is_masked {
                mask_input[[0, 0, y as usize, x as usize]] = 1.0;
            } else {
                let pixel = image.get_pixel(x, y).0;
                for channel in 0..3 {
                    image_input[[0, channel, y as usize, x as usize]] =
                        pixel[channel] as f32 / 255.0;
                }
            }
        }
    }
    (image_input, mask_input)
}

fn output_to_rgb(data: &[f32]) -> RgbImage {
    let plane = (SIZE * SIZE) as usize;
    let mut image = RgbImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let index = (y * SIZE + x) as usize;
            image.put_pixel(
                x,
                y,
                image::Rgb([
                    data[index].round().clamp(0.0, 255.0) as u8,
                    data[plane + index].round().clamp(0.0, 255.0) as u8,
                    data[plane * 2 + index].round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    image
}

/// Outward-only cosine-feathered patch compositing:
/// - Inside `core_mask` (`dist == 0`): `alpha = 255` (100% predicted background — zero object edge bleed).
/// - Outward feather ring (`0 < dist <= feather_r`, excluding `protect_mask`): smooth cosine `255 -> 0`.
/// - 2px alpha=0 halo outside the feather ring stores predicted RGB so bilinear zoom/export never
///   pulls raw object colors from zero-alpha neighbors.
/// Match surrounding ISO luma micro-grain on Deep LaMa predictions using real 16×16
/// structure-tensor filtered patches harvested from the unmasked 96px ring (avoiding hair/edges)
/// with linearized-sRGB shot-noise scaling clamped to `[0.5, 1.6]`. Falls back to calibrated
/// pseudo-grain when no flat 16×16 patch exists. Skips smooth bokeh/flat zones.
fn apply_adaptive_luma_grain(
    original: &RgbImage,
    prediction: &mut RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
) {
    let (w, h) = original.dimensions();
    if w < 8 || h < 8 {
        return;
    }
    let dist_sq = edt_sq_2d(core_mask);
    let wu = w as usize;
    let ring_lo = 4.0f32; // 2px outside mask
    let ring_hi = 196.0f32; // 14px outside mask
    let luma = |img: &RgbImage, x: u32, y: u32| -> f32 {
        let p = img.get_pixel(x, y).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    let mut src_var = 0.0f64;
    let mut pred_var = 0.0f64;
    let mut cnt = 0u64;
    for y in 1..(h - 1) {
        let row = y as usize * wu;
        for x in 1..(w - 1) {
            let d2 = dist_sq[row + x as usize];
            if !(ring_lo..=ring_hi).contains(&d2) {
                continue;
            }
            if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                continue;
            }
            let c = luma(original, x, y);
            let avg = 0.25
                * (luma(original, x - 1, y)
                    + luma(original, x + 1, y)
                    + luma(original, x, y - 1)
                    + luma(original, x, y + 1));
            let d = c - avg;
            // Ignore strong structural edges (> 14 luma units) so only sensor noise is measured
            if d.abs() > 14.0 {
                continue;
            }
            src_var += (d * d) as f64;
            let pc = luma(prediction, x, y);
            let pavg = 0.25
                * (luma(prediction, x - 1, y)
                    + luma(prediction, x + 1, y)
                    + luma(prediction, x, y - 1)
                    + luma(prediction, x, y + 1));
            let pd = pc - pavg;
            pred_var += (pd * pd) as f64;
            cnt += 1;
        }
    }
    if cnt < 24 {
        return;
    }
    let src_std = (src_var / cnt as f64).sqrt() as f32;
    let pred_std = (pred_var / cnt as f64).sqrt() as f32;
    let deficit = (src_std - pred_std).max(0.0);
    // Do not inject grain into clean/smooth studio or bokeh backgrounds.
    if deficit < 0.45 {
        return;
    }

    let bank = extract_grain_bank_16x16(original, core_mask, protect_mask, &dist_sq, src_std);
    let to_linear_luma = |u8_luma: f32| -> f32 {
        let s = (u8_luma / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };

    if !bank.is_empty() {
        let tile_n = bank.len();
        let gain_scale = (deficit / src_std.max(0.5)).clamp(0.35, 1.0);
        for y in 0..h {
            let row = y as usize * wu;
            for x in 0..w {
                if dist_sq[row + x as usize] > 0.0 {
                    continue;
                }
                if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                    continue;
                }
                let bx = (x / 16) as usize;
                let by = (y / 16) as usize;
                let tile_idx = (bx.wrapping_mul(31) ^ by.wrapping_mul(97)) % tile_n;
                let (patch_mean_luma, patch) = &bank[tile_idx];
                let lx = (x % 16) as usize;
                let ly = (y % 16) as usize;
                let grain_val = patch[ly * 16 + lx];
                let p = prediction.get_pixel_mut(x, y);
                let pred_luma = 0.299 * p.0[0] as f32 + 0.587 * p.0[1] as f32 + 0.114 * p.0[2] as f32;
                let shot_ratio = (to_linear_luma(pred_luma) / to_linear_luma(*patch_mean_luma).max(0.02))
                    .sqrt()
                    .clamp(0.5, 1.6);
                let delta = grain_val * shot_ratio * gain_scale;
                for c in 0..3 {
                    p.0[c] = (p.0[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        return;
    }

    let amp = (deficit * 0.85).min(4.2);
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if dist_sq[row + x as usize] > 0.0 {
                continue;
            }
            if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                continue;
            }
            let h1 = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let h2 = (x.wrapping_mul(2_246_822_519) ^ y.wrapping_mul(3_266_489_917))
                .wrapping_mul(668_265_263);
            let u1 = ((h1 ^ (h1 >> 16)) & 0xFFFF) as f32 / 65535.0;
            let u2 = ((h2 ^ (h2 >> 16)) & 0xFFFF) as f32 / 65535.0;
            let delta = (u1 - u2) * 1.6 * amp;
            let p = prediction.get_pixel_mut(x, y);
            p.0[0] = (p.0[0] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            p.0[1] = (p.0[1] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            p.0[2] = (p.0[2] as f32 + delta).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Harvest clean 16×16 zero-mean sensor grain patches from the 96px ring outside `core_mask`.
/// Rejects blocks with clipped tones, structure-tensor coherence > 0.05 (hair/edges), or MAD outliers.
fn extract_grain_bank_16x16(
    original: &RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    dist_sq: &[f32],
    ref_std: f32,
) -> Vec<(f32, [f32; 256])> {
    let (w, h) = original.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    if w < 20 || h < 20 {
        return Vec::new();
    }
    let luma_at = |x: usize, y: usize| -> f32 {
        let p = original.get_pixel(x as u32, y as u32).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    const MAX_RING_D2: f32 = 96.0 * 96.0;
    let mut candidates: Vec<(f32, f32, [f32; 256])> = Vec::new();
    for y0 in (2..=(hu - 18)).step_by(8) {
        for x0 in (2..=(wu - 18)).step_by(8) {
            let mut valid = true;
            let mut sum_luma = 0.0_f32;
            let mut block = [0.0_f32; 256];
            for dy in 0..16 {
                let py = y0 + dy;
                let row = py * wu;
                for dx in 0..16 {
                    let px = x0 + dx;
                    let d2 = dist_sq[row + px];
                    if d2 < 4.0 || d2 > MAX_RING_D2 {
                        valid = false;
                        break;
                    }
                    if core_mask.get_pixel(px as u32, py as u32)[0] > 0
                        || protect_mask.is_some_and(|pm| pm.get_pixel(px as u32, py as u32)[0] > 0)
                    {
                        valid = false;
                        break;
                    }
                    let l = luma_at(px, py);
                    if l < 8.0 || l > 235.0 {
                        valid = false;
                        break;
                    }
                    block[dy * 16 + dx] = l;
                    sum_luma += l;
                }
                if !valid {
                    break;
                }
            }
            if !valid {
                continue;
            }
            let mean_luma = sum_luma / 256.0;
            // Structure-tensor coherence test on interior 14x14 gradients to reject hair/edges.
            let mut jxx = 0.0_f64;
            let mut jyy = 0.0_f64;
            let mut jxy = 0.0_f64;
            for dy in 1..15 {
                for dx in 1..15 {
                    let gx = (block[dy * 16 + dx + 1] - block[dy * 16 + dx - 1]) as f64 * 0.5;
                    let gy = (block[(dy + 1) * 16 + dx] - block[(dy - 1) * 16 + dx]) as f64 * 0.5;
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            }
            let trace = jxx + jyy;
            if trace > 1e-4 {
                let diff = jxx - jyy;
                let coherence = (diff * diff + 4.0 * jxy * jxy) / (trace * trace);
                if coherence > 0.05 {
                    continue;
                }
            }
            // Local 5x5 zero-mean residual isolates sensor grain without low-freq shading gradients.
            let mut residual = [0.0_f32; 256];
            let mut var = 0.0_f32;
            for dy in 0..16 {
                for dx in 0..16 {
                    let mut smooth = 0.0_f32;
                    let mut n = 0.0_f32;
                    for oy in -2_i32..=2 {
                        let sy = (dy as i32 + oy).clamp(0, 15) as usize;
                        for ox in -2_i32..=2 {
                            let sx = (dx as i32 + ox).clamp(0, 15) as usize;
                            smooth += block[sy * 16 + sx];
                            n += 1.0;
                        }
                    }
                    let r = block[dy * 16 + dx] - smooth / n;
                    residual[dy * 16 + dx] = r;
                    var += r * r;
                }
            }
            let block_std = (var / 256.0).sqrt();
            if block_std > 0.25 && block_std <= ref_std.max(1.5) * 2.5 {
                candidates.push((block_std, mean_luma, residual));
            }
            if candidates.len() >= 16 {
                break;
            }
        }
        if candidates.len() >= 16 {
            break;
        }
    }
    candidates
        .into_iter()
        .map(|(_, mean, res)| (mean, res))
        .collect()
}

pub fn compose_patch_outward(
    original: &RgbImage,
    prediction: &RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    feather_px: Option<u32>,
) -> RgbaImage {
    assert_eq!(original.dimensions(), prediction.dimensions());
    assert_eq!(original.dimensions(), core_mask.dimensions());
    let (w, h) = original.dimensions();
    let feather_r = resolve_feather_px_local(w, h, feather_px) as f32;
    let dist_sq = edt_sq_2d(core_mask);
    let max_d = feather_r + 2.0;
    let max_d2 = max_d * max_d;
    let wu = w as usize;

    let mut output = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let source = original.get_pixel(x, y).0;
            if let Some(pm) = protect_mask {
                if pm.get_pixel(x, y)[0] > 127 {
                    output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
                    continue;
                }
            }
            let d2 = dist_sq[y as usize * wu + x as usize];
            if d2 == 0.0 {
                let pred = prediction.get_pixel(x, y).0;
                output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], 255]));
            } else if d2 <= max_d2 {
                let d = d2.sqrt();
                let pred = prediction.get_pixel(x, y).0;
                if d <= feather_r {
                    let t = (d / feather_r).clamp(0.0, 1.0);
                    let w_cos = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                    let alpha = (w_cos * 255.0).round().clamp(0.0, 255.0) as u8;
                    output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], alpha]));
                } else {
                    // 2px zero-alpha halo with predicted RGB to prevent straight-alpha color bleed
                    output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], 0]));
                }
            } else {
                output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
            }
        }
    }
    output
}

/// Legacy inward-only feather helper retained for backward-compatible callers/tests.
pub fn compose_patch(original: &RgbImage, prediction: &RgbImage, mask: &GrayImage) -> RgbaImage {
    assert_eq!(original.dimensions(), prediction.dimensions());
    assert_eq!(original.dimensions(), mask.dimensions());
    let shortest = original.width().min(original.height()).max(1);
    let feather = ((shortest as f32 / 128.0) * 4.0).round().clamp(3.0, 8.0);
    let blurred = image::imageops::blur(mask, feather / 2.2);
    let mut output = RgbaImage::new(original.width(), original.height());
    for y in 0..original.height() {
        for x in 0..original.width() {
            let source = original.get_pixel(x, y).0;
            if mask.get_pixel(x, y)[0] == 0 {
                output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
                continue;
            }
            let alpha = blurred.get_pixel(x, y)[0].max(1);
            let predicted = prediction.get_pixel(x, y).0;
            output.put_pixel(
                x,
                y,
                image::Rgba([predicted[0], predicted[1], predicted[2], alpha]),
            );
        }
    }
    output
}

/// Fast multi-scale harmonic membrane interpolation + subtle texture matching (CPU, <15ms).
/// Used by `InpaintEngine::Fast` ("快速消除 · 极速") for instant small-object / brush cleanup.
pub fn fast_inpaint_roi(image: &RgbImage, mask: &GrayImage) -> RgbImage {
    let (w, h) = image.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let n = wu * hu;
    if n == 0 {
        return image.clone();
    }

    // Build floating-point RGB + binary hole array
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let mut hole = vec![false; n];
    for y in 0..hu {
        for x in 0..wu {
            let i = y * wu + x;
            let p = image.get_pixel(x as u32, y as u32).0;
            r[i] = p[0] as f32;
            g[i] = p[1] as f32;
            b[i] = p[2] as f32;
            hole[i] = mask.get_pixel(x as u32, y as u32)[0] > 127;
        }
    }

    // Coarse-to-fine pyramid pull-push initialization so large holes converge in few iterations
    solve_harmonic_pyramid(&mut r, &mut g, &mut b, &hole, wu, hu, 0);

    // Estimate local background high-frequency noise std around boundary ring so result isn't waxy
    let mut var_sum = 0.0f32;
    let mut var_cnt = 0u32;
    for y in 1..hu.saturating_sub(1) {
        for x in 1..wu.saturating_sub(1) {
            let i = y * wu + x;
            if hole[i] {
                continue;
            }
            if hole[i - 1] || hole[i + 1] || hole[i - wu] || hole[i + wu] {
                let lum = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
                let avg = 0.25
                    * ((0.299 * r[i - 1] + 0.587 * g[i - 1] + 0.114 * b[i - 1])
                        + (0.299 * r[i + 1] + 0.587 * g[i + 1] + 0.114 * b[i + 1])
                        + (0.299 * r[i - wu] + 0.587 * g[i - wu] + 0.114 * b[i - wu])
                        + (0.299 * r[i + wu] + 0.587 * g[i + wu] + 0.114 * b[i + wu]));
                let d = lum - avg;
                var_sum += d * d;
                var_cnt += 1;
            }
        }
    }
    let grain_std = if var_cnt > 8 {
        (var_sum / var_cnt as f32).sqrt().clamp(0.0, 5.5) * 0.55
    } else {
        0.0
    };

    let mut out = image.clone();
    for y in 0..hu {
        for x in 0..wu {
            let i = y * wu + x;
            if !hole[i] {
                continue;
            }
            // Deterministic lightweight pseudo-grain matching surrounding background
            let hash = ((x as u32).wrapping_mul(374_761_393)
                ^ (y as u32).wrapping_mul(668_265_263))
            .wrapping_mul(1_274_126_177);
            let u = ((hash ^ (hash >> 16)) & 0xFFFF) as f32 / 65535.0 - 0.5;
            let n_val = u * 2.0 * grain_std;
            out.put_pixel(
                x as u32,
                y as u32,
                image::Rgb([
                    (r[i] + n_val).round().clamp(0.0, 255.0) as u8,
                    (g[i] + n_val).round().clamp(0.0, 255.0) as u8,
                    (b[i] + n_val).round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    out
}

fn solve_harmonic_pyramid(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    hole: &[bool],
    w: usize,
    h: usize,
    depth: usize,
) {
    let any_hole = hole.iter().any(|&v| v);
    if !any_hole {
        return;
    }

    if w > 8 && h > 8 && depth < 6 {
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let cn = cw * ch;
        let mut cr = vec![0.0f32; cn];
        let mut cg = vec![0.0f32; cn];
        let mut cb = vec![0.0f32; cn];
        let mut chole = vec![true; cn];

        for cy in 0..ch {
            for cx in 0..cw {
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut valid = 0u32;
                for dy in 0..2 {
                    let sy = (cy * 2 + dy).min(h - 1);
                    for dx in 0..2 {
                        let sx = (cx * 2 + dx).min(w - 1);
                        let si = sy * w + sx;
                        if !hole[si] {
                            sr += r[si];
                            sg += g[si];
                            sb += b[si];
                            valid += 1;
                        }
                    }
                }
                let ci = cy * cw + cx;
                if valid > 0 {
                    cr[ci] = sr / valid as f32;
                    cg[ci] = sg / valid as f32;
                    cb[ci] = sb / valid as f32;
                    chole[ci] = false;
                }
            }
        }

        solve_harmonic_pyramid(&mut cr, &mut cg, &mut cb, &chole, cw, ch, depth + 1);

        // Bilinear upsample coarse solution into hole pixels
        for y in 0..h {
            let fy = (y as f32) * 0.5;
            let y0 = (fy.floor() as usize).min(ch - 1);
            let y1 = (y0 + 1).min(ch - 1);
            let ty = fy - y0 as f32;
            for x in 0..w {
                let i = y * w + x;
                if !hole[i] {
                    continue;
                }
                let fx = (x as f32) * 0.5;
                let x0 = (fx.floor() as usize).min(cw - 1);
                let x1 = (x0 + 1).min(cw - 1);
                let tx = fx - x0 as f32;
                let i00 = y0 * cw + x0;
                let i10 = y0 * cw + x1;
                let i01 = y1 * cw + x0;
                let i11 = y1 * cw + x1;
                let bilerp = |arr: &[f32]| -> f32 {
                    let top = arr[i00] * (1.0 - tx) + arr[i10] * tx;
                    let bot = arr[i01] * (1.0 - tx) + arr[i11] * tx;
                    top * (1.0 - ty) + bot * ty
                };
                r[i] = bilerp(&cr);
                g[i] = bilerp(&cg);
                b[i] = bilerp(&cb);
            }
        }
    } else {
        // Base case: initialize holes to mean valid color
        let (mut sr, mut sg, mut sb, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
        for i in 0..(w * h) {
            if !hole[i] {
                sr += r[i];
                sg += g[i];
                sb += b[i];
                cnt += 1;
            }
        }
        if cnt > 0 {
            let (mr, mg, mb) = (sr / cnt as f32, sg / cnt as f32, sb / cnt as f32);
            for i in 0..(w * h) {
                if hole[i] {
                    r[i] = mr;
                    g[i] = mg;
                    b[i] = mb;
                }
            }
        }
    }

    // Successive over-relaxation (SOR) Gauss-Seidel harmonic smoothing
    let iters = if depth == 0 { 16 } else { 24 };
    let omega = 1.55f32;
    for _ in 0..iters {
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                if !hole[i] {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let i_l = y * w + xm;
                let i_r = y * w + xp;
                let i_u = ym * w + x;
                let i_d = yp * w + x;
                let nr = 0.25 * (r[i_l] + r[i_r] + r[i_u] + r[i_d]);
                let ng = 0.25 * (g[i_l] + g[i_r] + g[i_u] + g[i_d]);
                let nb = 0.25 * (b[i_l] + b[i_r] + b[i_u] + b[i_d]);
                r[i] = (r[i] + omega * (nr - r[i])).clamp(0.0, 255.0);
                g[i] = (g[i] + omega * (ng - g[i])).clamp(0.0, 255.0);
                b[i] = (b[i] + omega * (nb - b[i])).clamp(0.0, 255.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocessing_uses_rgb_zero_to_one_and_zeros_masked_pixels() {
        let image = RgbImage::from_pixel(SIZE, SIZE, image::Rgb([255, 128, 0]));
        let mut mask = GrayImage::from_pixel(SIZE, SIZE, image::Luma([0]));
        mask.put_pixel(10, 10, image::Luma([255]));
        let (image_input, mask_input) = build_inputs(&image, &mask);
        assert_eq!(image_input[[0, 0, 0, 0]], 1.0);
        assert!((image_input[[0, 1, 0, 0]] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(image_input[[0, 2, 0, 0]], 0.0);
        assert_eq!(mask_input[[0, 0, 0, 0]], 0.0);
        assert_eq!(mask_input[[0, 0, 10, 10]], 1.0);
        // Masked pixels MUST be zeroed in RGB input so LaMa never sees foreground color
        assert_eq!(image_input[[0, 0, 10, 10]], 0.0);
        assert_eq!(image_input[[0, 1, 10, 10]], 0.0);
        assert_eq!(image_input[[0, 2, 10, 10]], 0.0);
    }

    #[test]
    fn output_is_clamped_from_planar_zero_to_255() {
        let plane = (SIZE * SIZE) as usize;
        let mut data = vec![0.0f32; plane * 3];
        data[0] = -20.0;
        data[plane] = 128.4;
        data[plane * 2] = 300.0;
        assert_eq!(output_to_rgb(&data).get_pixel(0, 0).0, [0, 128, 255]);
    }

    #[test]
    fn non_square_inputs_are_letterboxed_without_mask_padding() {
        let image = RgbImage::from_fn(320, 80, |x, y| {
            image::Rgb([(x % 255) as u8, (y % 255) as u8, 90])
        });
        let mut mask = GrayImage::from_pixel(320, 80, image::Luma([0]));
        mask.put_pixel(160, 40, image::Luma([255]));
        let (model_image, model_mask, transform) = prepare_model_inputs(&image, &mask);
        assert_eq!(
            transform,
            ModelTransform {
                x: 0,
                y: 192,
                width: 512,
                height: 128
            }
        );
        assert_eq!(model_mask.get_pixel(256, 64)[0], 0);
        assert_eq!(model_mask.get_pixel(256, 256)[0], 255);
        // Model-space +3px disk dilation protects against Triangle RGB bleed
        assert_eq!(model_mask.get_pixel(259, 256)[0], 255);
        assert_eq!(
            model_image.get_pixel(256, 0),
            model_image.get_pixel(256, 192)
        );
        assert_eq!(
            model_image.get_pixel(256, 511),
            model_image.get_pixel(256, 319)
        );

        let restored = restore_prediction(&model_image, image.width(), image.height(), transform);
        assert_eq!(restored.dimensions(), image.dimensions());
    }

    #[test]
    fn very_thin_mask_survives_conservative_downscaling() {
        let image = RgbImage::from_pixel(1024, 32, image::Rgb([80, 90, 100]));
        let mut mask = GrayImage::from_pixel(1024, 32, image::Luma([0]));
        mask.put_pixel(1023, 31, image::Luma([255]));
        let (_, model_mask, transform) = prepare_model_inputs(&image, &mask);
        assert_eq!(transform.width, 512);
        assert_eq!(transform.height, 16);
        assert!(model_mask.pixels().any(|pixel| pixel[0] == 255));
    }

    #[test]
    fn euclidean_disk_dilation_has_circular_corners() {
        let mut mask = GrayImage::from_pixel(41, 41, image::Luma([0]));
        mask.put_pixel(20, 20, image::Luma([255]));
        let d = dilate_disk_mask(&mask, 10);
        assert_eq!(d.get_pixel(30, 20)[0], 255);
        assert_eq!(d.get_pixel(20, 30)[0], 255);
        // Diagonal (10, 10) has distance sqrt(200) ~ 14.14 > 10 => MUST be 0 (not box-dilated!)
        assert_eq!(d.get_pixel(30, 30)[0], 0);
    }

    #[test]
    fn outward_feather_keeps_core_100pct_opaque_and_respects_protection() {
        let original = RgbImage::from_pixel(64, 64, image::Rgb([20, 40, 60]));
        let prediction = RgbImage::from_pixel(64, 64, image::Rgb([200, 180, 160]));
        let mut mask = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 20..44 {
            for x in 20..44 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let mut protect = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 20..44 {
            for x in 44..50 {
                protect.put_pixel(x, y, image::Luma([255]));
            }
        }
        let patch = compose_patch_outward(&original, &prediction, &mask, Some(&protect), Some(6));
        // Every pixel inside core mask (including its border x=20!) MUST have alpha == 255 (zero object bleed)
        assert_eq!(patch.get_pixel(20, 32)[3], 255);
        assert_eq!(patch.get_pixel(32, 32)[3], 255);
        // Outward ring (left side x=17, dist=3 <= 6) smoothly feathers between 0 and 255
        let mid_alpha = patch.get_pixel(17, 32)[3];
        assert!(mid_alpha > 40 && mid_alpha < 215, "mid_alpha={mid_alpha}");
        // Protected region on right side (x=45) MUST stay alpha == 0
        assert_eq!(patch.get_pixel(45, 32)[3], 0);
        // 2px halo outside feather ring (x=13, dist=7) has alpha == 0 with predicted RGB
        assert_eq!(patch.get_pixel(13, 32).0, [200, 180, 160, 0]);
    }

    #[test]
    fn fast_harmonic_inpaint_fills_constant_background_accurately() {
        let mut img = RgbImage::from_pixel(64, 64, image::Rgb([110, 150, 190]));
        let mut mask = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 24..40 {
            for x in 24..40 {
                img.put_pixel(x, y, image::Rgb([255, 0, 0]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let out = fast_inpaint_roi(&img, &mask);
        let center = out.get_pixel(32, 32).0;
        assert!((center[0] as i32 - 110).abs() <= 4, "center={center:?}");
        assert!((center[1] as i32 - 150).abs() <= 4, "center={center:?}");
        assert!((center[2] as i32 - 190).abs() <= 4, "center={center:?}");
    }

    #[test]
    fn grain_bank_preserves_clean_images_rejects_edges_and_transfers_sensor_noise() {
        // 1. Clean flat image adds zero synthetic grain.
        let clean = RgbImage::from_pixel(64, 64, image::Rgb([128, 128, 128]));
        let mut pred_clean = clean.clone();
        let mut mask = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 24..40 {
            for x in 24..40 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        apply_adaptive_luma_grain(&clean, &mut pred_clean, &mask, None);
        assert_eq!(pred_clean, clean);

        // 2. Strongly oriented vertical stripe patch in ring must be rejected by coherence > 0.05.
        let mut striped = RgbImage::from_pixel(64, 64, image::Rgb([120, 120, 120]));
        for y in 0..64 {
            for x in 0..64 {
                let v = if x % 4 < 2 { 150u8 } else { 90u8 };
                striped.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let dist_sq = edt_sq_2d(&mask);
        let rejected = extract_grain_bank_16x16(&striped, &mask, None, &dist_sq, 5.0);
        assert!(rejected.is_empty(), "oriented stripes should be filtered out");

        // 3. Isotropic high-ISO ring noise must harvest 16x16 patches and inject variance into hole.
        let mut noisy = RgbImage::from_pixel(96, 96, image::Rgb([128, 128, 128]));
        let mut mask_big = GrayImage::from_pixel(96, 96, image::Luma([0]));
        for y in 36..60 {
            for x in 36..60 {
                mask_big.put_pixel(x, y, image::Luma([255]));
            }
        }
        for y in 0..96 {
            for x in 0..96 {
                let h = ((x as u32).wrapping_mul(747_796_405) ^ (y as u32).wrapping_mul(2_891_336_453))
                    .wrapping_mul(277_803_737);
                let delta = (((h >> 24) & 0xF) as i32) - 7;
                let v = (128 + delta).clamp(0, 255) as u8;
                noisy.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let mut pred_noisy = RgbImage::from_pixel(96, 96, image::Rgb([128, 128, 128]));
        apply_adaptive_luma_grain(&noisy, &mut pred_noisy, &mask_big, None);
        let diff_count = (36..60)
            .flat_map(|y| (36..60).map(move |x| (x, y)))
            .filter(|&(x, y)| pred_noisy.get_pixel(x, y)[0] != 128)
            .count();
        assert!(diff_count > 100, "noisy ring should transfer sensor grain, diff={diff_count}");
    }

    #[test]
    fn feather_never_changes_pixels_outside_original_mask() {
        let original = RgbImage::from_pixel(64, 64, image::Rgb([20, 40, 60]));
        let prediction = RgbImage::from_pixel(64, 64, image::Rgb([200, 180, 160]));
        let mut mask = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 16..48 {
            for x in 16..48 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let patch = compose_patch(&original, &prediction, &mask);
        assert_eq!(patch.get_pixel(8, 8).0, [20, 40, 60, 0]);
        assert_eq!(&patch.get_pixel(32, 32).0[..3], &[200, 180, 160]);
        assert_eq!(patch.get_pixel(32, 32)[3], 255);
        assert!(patch.get_pixel(16, 32)[3] > 0 && patch.get_pixel(16, 32)[3] < 255);
        for y in 0..64 {
            for x in 0..64 {
                if mask.get_pixel(x, y)[0] == 0 {
                    assert_eq!(patch.get_pixel(x, y).0, [20, 40, 60, 0]);
                }
            }
        }
    }
}
