//! Local removal with a shared adaptive ROI pipeline for LaMa and the fast harmonic solver.
mod adaptive;
mod components;
mod composite;
mod executor;
mod grain;
mod harmonic;
mod lama;
mod regions;

pub use components::{dilate_disk_mask, dilate_mask, normalize_dilate_px};
pub use composite::{compose_patch, compose_patch_outward};
pub use harmonic::fast_inpaint_roi;
pub use regions::plan_hd_inpaint_rois;

use adaptive::Request;
use anyhow::Result;
use image::{GrayImage, RgbImage, RgbaImage};
use ort::session::Session;

#[cfg(test)]
use crate::geometry::edt_sq_2d;
#[cfg(test)]
use grain::{apply_adaptive_luma_grain, extract_grain_bank_16x16};
#[cfg(test)]
use lama::{
    build_inputs, output_to_rgb, prepare_model_inputs, restore_prediction, ModelTransform, SIZE,
};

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

/// One tight feathered RGBA patch produced by `LamaInpaint::inpaint_adaptive`.
#[derive(Debug, Clone)]
pub struct AdaptivePatch {
    pub rect_norm: [f32; 4],
    pub rgba: RgbaImage,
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

        Request::new(full_image, full_mask, protect_mask, opts).run(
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
            base_image,
            full_mask,
            protect_mask,
            opts,
            InpaintEdges::Refine(matting_refiner),
            render_hd_roi,
            check_cancel,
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

        Request::new(base_image, full_mask, protect_mask, opts).run_with_hd(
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
    fast_inpaint_adaptive_with_refiner(
        full_image,
        full_mask,
        protect_mask,
        opts,
        None,
        check_cancel,
    )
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
        full_image,
        full_mask,
        protect_mask,
        opts,
        InpaintEdges::Refine(matting_refiner),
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
    Request::new(full_image, full_mask, protect_mask, opts).run(
        edges,
        check_cancel,
        |roi_img, roi_mask, _roi_prot| Ok(fast_inpaint_roi(roi_img, roi_mask)),
    )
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
