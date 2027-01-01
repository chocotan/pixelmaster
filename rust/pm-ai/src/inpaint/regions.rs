//! Shared context framing and registered image/mask sampling for each component.
use super::components::{extract_mask_components_with_labels, inpaint_mask, ComponentLabelGrid};
use anyhow::Result;
use image::{GrayImage, RgbImage};

const MAX_HD_ROI_EDGE: u32 = 1024;

/// All coordinates are in base pixels. The component uses half-open corners,
/// while the larger context window uses its top-left corner and dimensions.
#[derive(Clone, Copy)]
pub(super) struct Region {
    pub(super) component: [u32; 4],
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Erase all fragments visible in the crop. Only this component contributes
/// alpha to its patch. The protection prior retains its original soft edges.
pub(super) struct RegionMasks {
    pub(super) erase: GrayImage,
    pub(super) own: GrayImage,
    pub(super) protect: Option<GrayImage>,
}

impl Region {
    pub(super) fn for_component(
        fw: u32,
        fh: u32,
        component: [u32; 4],
        hero_centroid: Option<(f64, f64)>,
    ) -> Self {
        let [bx0, by0, bx1, by1] = component;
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

        Self {
            component,
            x: rx0,
            y: ry0,
            width: rw,
            height: rh,
        }
    }

    /// Read the already edited base before requesting any higher resolution
    /// context. Preserve the HD branch even when resizing returns base dimensions.
    pub(super) fn source<R>(
        self,
        working_rgb: &RgbImage,
        render_hd_roi: &mut R,
    ) -> Result<(RgbImage, bool)>
    where
        R: FnMut([f32; 4], u32, u32) -> Result<Option<RgbImage>>,
    {
        let Self {
            x: rx0,
            y: ry0,
            width: rw,
            height: rh,
            ..
        } = self;
        let (fw, fh) = working_rgb.dimensions();
        let roi_rect_norm = [
            rx0 as f32 / fw as f32,
            ry0 as f32 / fh as f32,
            (rx0 + rw) as f32 / fw as f32,
            (ry0 + rh) as f32 / fh as f32,
        ];
        let base_roi_img = image::imageops::crop_imm(working_rgb, rx0, ry0, rw, rh).to_image();
        let hd_candidate = render_hd_roi(roi_rect_norm, rw, rh)?;
        // Cap HD ROI working edge at MAX_HD_ROI_EDGE so small clutter gets sharp 1:1 context
        // while large objects never bloat EDT or patch memory without improving 512px LaMa detail.
        Ok(match hd_candidate {
            Some(hd) if hd.width() > rw || hd.height() > rh => {
                let scale =
                    (MAX_HD_ROI_EDGE as f32 / hd.width().max(hd.height()).max(1) as f32).min(1.0);
                let tw = ((hd.width() as f32 * scale).round() as u32).max(rw);
                let th = ((hd.height() as f32 * scale).round() as u32).max(rh);
                let resized = if tw != hd.width() || th != hd.height() {
                    image::imageops::resize(&hd, tw, th, image::imageops::FilterType::Triangle)
                } else {
                    hd
                };

                (resized, true)
            }
            _ => (base_roi_img, false),
        })
    }

    pub(super) fn masks(
        self,
        work_mask: &GrayImage,
        comp_grid: &ComponentLabelGrid,
        comp_id: u32,
        protect_mask: Option<&GrayImage>,
        hd_size: Option<(u32, u32)>,
    ) -> Option<RegionMasks> {
        let Self {
            x: rx0,
            y: ry0,
            width: rw,
            height: rh,
            ..
        } = self;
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
            return None;
        }
        let roi_prot_base =
            protect_mask.map(|pm| image::imageops::crop_imm(pm, rx0, ry0, rw, rh).to_image());

        let (erase, own, protect) = if let Some((work_rw, work_rh)) = hd_size {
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

        Some(RegionMasks {
            erase,
            own,
            protect,
        })
    }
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
    let (components, _) = extract_mask_components_with_labels(&work);
    let margin = 24;
    components
        .into_iter()
        .filter_map(|component| {
            let Region {
                x,
                y,
                width: rw,
                height: rh,
                ..
            } = Region::for_component(w, h, component, centroid);
            if rw.max(rh) >= 960 {
                return None;
            }
            Some([
                x.saturating_sub(margin) as f32 / w as f32,
                y.saturating_sub(margin) as f32 / h as f32,
                (x + rw + margin).min(w) as f32 / w as f32,
                (y + rh + margin).min(h) as f32 / h as f32,
            ])
        })
        .take(limit)
        .collect()
}
