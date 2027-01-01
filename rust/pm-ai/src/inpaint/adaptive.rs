//! Execute one component at a time. Both engines share the same cancellation,
//! protection, seam refinement and ordered patch publication.
use super::{
    components::{extract_mask_components_with_labels, inpaint_mask},
    composite::{commit_component, compose_patch_outward, resolve_feather_px},
    regions::{Region, RegionMasks},
    AdaptivePatch, InpaintEdges, InpaintOptions,
};
use anyhow::Result;
use image::{GrayImage, RgbImage};

pub(super) struct Request<'a> {
    image: &'a RgbImage,
    mask: &'a GrayImage,
    protect: Option<&'a GrayImage>,
    options: InpaintOptions,
}

impl<'a> Request<'a> {
    pub(super) fn new(
        image: &'a RgbImage,
        mask: &'a GrayImage,
        protect: Option<&'a GrayImage>,
        options: InpaintOptions,
    ) -> Self {
        Self {
            image,
            mask,
            protect,
            options,
        }
    }

    pub(super) fn run<F, C>(
        self,
        edges: InpaintEdges<'_>,
        check_cancel: C,
        predict_roi: F,
    ) -> Result<Vec<AdaptivePatch>>
    where
        F: FnMut(&RgbImage, &GrayImage, Option<&GrayImage>) -> Result<RgbImage>,
        C: Fn() -> Result<()>,
    {
        self.run_with_hd(edges, &mut |_, _, _| Ok(None), check_cancel, predict_roi)
    }

    pub(super) fn run_with_hd<R, F, C>(
        self,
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
        let Self {
            image: full_image,
            mask: full_mask,
            protect: protect_mask,
            options: opts,
        } = self;
        check_cancel()?;
        let (fw, fh) = full_image.dimensions();
        anyhow::ensure!(full_mask.dimensions() == (fw, fh), "mask size mismatch");
        if let Some(pm) = protect_mask {
            anyhow::ensure!(pm.dimensions() == (fw, fh), "protect_mask size mismatch");
        }

        let (work_mask, hero_centroid) =
            inpaint_mask(full_mask, protect_mask, opts.dilate_px, opts.from_sam2);
        let (components, comp_grid) = extract_mask_components_with_labels(&work_mask);
        if components.is_empty() {
            return Ok(Vec::new());
        }

        let mut working_rgb = full_image.clone();
        let mut patches = Vec::with_capacity(components.len());
        for (comp_idx, comp_box) in components.into_iter().enumerate() {
            check_cancel()?;
            let comp_id = (comp_idx + 1) as u32;

            let region = Region::for_component(fw, fh, comp_box, hero_centroid);
            let (work_roi_img, hd_active) = region.source(&working_rgb, render_hd_roi)?;
            let (work_rw, work_rh) = work_roi_img.dimensions();
            let Some(RegionMasks {
                erase: roi_mask,
                own: comp_only_mask,
                protect: roi_prot,
            }) = region.masks(
                &work_mask,
                &comp_grid,
                comp_id,
                protect_mask,
                hd_active.then_some((work_rw, work_rh)),
            )
            else {
                continue;
            };

            let feather_r = resolve_feather_px(work_rw, work_rh, fw, fh, opts.feather_px);
            let seam_plan = match (&mut edges, roi_prot.as_ref()) {
                (InpaintEdges::Refine(refiner), Some(pm)) => {
                    crate::inpaint_seam_shield::plan_seam_shield(
                        &work_roi_img,
                        &roi_mask,
                        pm,
                        refiner.as_deref_mut(),
                    )
                }
                _ => None,
            };
            let patch_rgba = if let Some(plan) = seam_plan.as_ref() {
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

            patches.push(commit_component(
                &mut working_rgb,
                region,
                patch_rgba,
                &comp_only_mask,
                feather_r,
                hd_active,
            ));
        }
        Ok(patches)
    }
}
