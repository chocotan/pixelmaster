//! LaMa 512x512 ROI inpainting + Fast Harmonic Inpainting. Pixel inputs and outputs stay in Rust.

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage, RgbaImage};
use ndarray::Array4;
use ort::session::Session;

const SIZE: u32 = 512;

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
    pub fn infer_with_options(
        &mut self,
        image: &RgbImage,
        mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        feather_px: Option<u32>,
    ) -> Result<RgbaImage> {
        anyhow::ensure!(
            image.dimensions() == mask.dimensions(),
            "LaMa image/mask dimensions differ"
        );
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty LaMa ROI");
        anyhow::ensure!(mask.pixels().any(|pixel| pixel[0] > 0), "empty LaMa mask");

        let (model_image, model_mask, transform) = prepare_model_inputs(image, mask);
        let (image_input, mask_input) = build_inputs(&model_image, &model_mask);
        let image_value = ort::value::Value::from_array(image_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let mask_value = ort::value::Value::from_array(mask_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => image_value, "mask" => mask_value])
            .map_err(|error| anyhow::anyhow!("LaMa run: {error:?}"))?;
        let (_, output) = outputs.iter().next().context("LaMa model has no output")?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
        anyhow::ensure!(
            dimensions == [1, 3, SIZE as usize, SIZE as usize],
            "unexpected LaMa output {dimensions:?}"
        );
        let prediction_512 = output_to_rgb(data);
        let prediction =
            restore_prediction(&prediction_512, image.width(), image.height(), transform);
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
        if opts.engine == InpaintEngine::Fast {
            return fast_inpaint_adaptive(full_image, full_mask, protect_mask, opts);
        }
        inpaint_adaptive_driver(full_image, full_mask, protect_mask, opts, |roi_img, roi_mask, roi_prot, feather| {
            self.infer_with_options(roi_img, roi_mask, roi_prot, feather)
        })
    }
}

/// Fast CPU multi-scale harmonic inpainting (zero ONNX latency, ideal for quick brush mode).
pub fn fast_inpaint_adaptive(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
) -> Result<Vec<AdaptivePatch>> {
    inpaint_adaptive_driver(
        full_image,
        full_mask,
        protect_mask,
        opts,
        |roi_img, roi_mask, roi_prot, feather| {
            let prediction = fast_inpaint_roi(roi_img, roi_mask);
            Ok(compose_patch_outward(
                roi_img,
                &prediction,
                roi_mask,
                roi_prot,
                feather,
            ))
        },
    )
}

fn inpaint_adaptive_driver<F>(
    full_image: &RgbImage,
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    opts: InpaintOptions,
    mut solve_roi: F,
) -> Result<Vec<AdaptivePatch>>
where
    F: FnMut(&RgbImage, &GrayImage, Option<&GrayImage>, Option<u32>) -> Result<RgbaImage>,
{
    let (fw, fh) = full_image.dimensions();
    anyhow::ensure!(full_mask.dimensions() == (fw, fh), "mask size mismatch");
    if let Some(pm) = protect_mask {
        anyhow::ensure!(pm.dimensions() == (fw, fh), "protect_mask size mismatch");
    }

    let eff_dilate = normalize_dilate_px(opts.dilate_px, fw, fh, opts.from_sam2);
    let mut work_mask = if eff_dilate > 0 {
        dilate_disk_mask(full_mask, eff_dilate)
    } else {
        full_mask.clone()
    };

    // Subtract protected subjects with a clean 2px Euclidean safety margin AFTER dilation
    let safe_protect = protect_mask.map(|pm| dilate_disk_mask(pm, 2));
    if let Some(pm) = safe_protect.as_ref() {
        for y in 0..fh {
            for x in 0..fw {
                if pm.get_pixel(x, y)[0] > 127 {
                    work_mask.put_pixel(x, y, image::Luma([0]));
                }
            }
        }
    }

    let components = extract_mask_components(&work_mask, 8);
    if components.is_empty() {
        return Ok(Vec::new());
    }

    let mut working_rgb = full_image.clone();
    let mut patches = Vec::with_capacity(components.len());
    for comp_box in components {
        let [bx0, by0, bx1, by1] = comp_box;
        let bw = (bx1 - bx0).max(1);
        let bh = (by1 - by0).max(1);
        // 2.5x context window (min 320px) so background structures & textures have ample support
        let ctx_w = ((bw as f32 * 2.5).round() as u32).max(320).min(fw);
        let ctx_h = ((bh as f32 * 2.5).round() as u32).max(320).min(fh);
        // Keep context aspect ratio sane (at most 2.2:1) so LaMa 512 letterbox stays sharp
        let ctx_w = ctx_w.max((ctx_h as f32 / 2.2) as u32).min(fw);
        let ctx_h = ctx_h.max((ctx_w as f32 / 2.2) as u32).min(fh);

        let cx = (bx0 + bx1) / 2;
        let cy = (by0 + by1) / 2;
        let mut rx0 = cx.saturating_sub(ctx_w / 2);
        let mut ry0 = cy.saturating_sub(ctx_h / 2);
        if rx0 + ctx_w > fw {
            rx0 = fw.saturating_sub(ctx_w);
        }
        if ry0 + ctx_h > fh {
            ry0 = fh.saturating_sub(ctx_h);
        }
        let rw = ctx_w.min(fw - rx0);
        let rh = ctx_h.min(fh - ry0);

        let roi_img = image::imageops::crop_imm(&working_rgb, rx0, ry0, rw, rh).to_image();
        // Mask ALL `work_mask` pixels inside the ROI window (not just `comp_box`) so adjacent
        // fragments inside the context crop can never be copied back by LaMa FFC!
        let mut roi_mask = GrayImage::new(rw, rh);
        let mut has_fg = false;
        for y in 0..rh {
            for x in 0..rw {
                if work_mask.get_pixel(rx0 + x, ry0 + y)[0] > 127 {
                    roi_mask.put_pixel(x, y, image::Luma([255]));
                    has_fg = true;
                }
            }
        }
        if !has_fg {
            continue;
        }
        let roi_prot = safe_protect
            .as_ref()
            .map(|pm| image::imageops::crop_imm(pm, rx0, ry0, rw, rh).to_image());

        let feather_r = resolve_feather_px(rw, rh, opts.feather_px);
        let patch_rgba = solve_roi(&roi_img, &roi_mask, roi_prot.as_ref(), Some(feather_r))?;

        // Restrict compositing to this component's outward-feathered footprint so distant
        // un-processed components keep their own dedicated ROI passes
        let pad = feather_r + 2;
        let px0 = bx0.saturating_sub(pad).max(rx0) - rx0;
        let py0 = by0.saturating_sub(pad).max(ry0) - ry0;
        let px1 = (bx1.saturating_add(pad)).min(rx0 + rw) - rx0;
        let py1 = (by1.saturating_add(pad)).min(ry0 + rh) - ry0;
        let tw = (px1 - px0).max(1);
        let th = (py1 - py0).max(1);

        // Blend into `working_rgb` so subsequent overlapping ROIs see already-erased background
        for y in py0..(py0 + th) {
            for x in px0..(px0 + tw) {
                let p = patch_rgba.get_pixel(x, y).0;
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

        let tight = image::imageops::crop_imm(&patch_rgba, px0, py0, tw, th).to_image();
        patches.push(AdaptivePatch {
            rect_norm: [
                (rx0 + px0) as f32 / fw as f32,
                (ry0 + py0) as f32 / fh as f32,
                (rx0 + px0 + tw) as f32 / fw as f32,
                (ry0 + py0 + th) as f32 / fh as f32,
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

fn resolve_feather_px(w: u32, h: u32, explicit: Option<u32>) -> u32 {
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
fn edt_sq_2d(mask: &GrayImage) -> Vec<f32> {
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

/// Extract connected-component bounding boxes `[x0, y0, x1, y1]` (on a downscaled grid for speed)
/// and merge boxes that are very close together (`merge_gap` px).
fn extract_mask_components(mask: &GrayImage, min_pixels: u32) -> Vec<[u32; 4]> {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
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
    let mut visited = vec![false; (gw * gh) as usize];
    let mut boxes: Vec<[u32; 4]> = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let si = (sy * gw + sx) as usize;
            if grid[si] == 0 || visited[si] {
                continue;
            }
            visited[si] = true;
            queue.push_back((sx, sy));
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            let mut cnt = 0u32;
            while let Some((cx, cy)) = queue.pop_front() {
                cnt += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as u32) < gw && (ny as u32) < gh {
                        let ni = (ny as u32 * gw + nx as u32) as usize;
                        if grid[ni] != 0 && !visited[ni] {
                            visited[ni] = true;
                            queue.push_back((nx as u32, ny as u32));
                        }
                    }
                }
            }
            if cnt * stride * stride >= min_pixels {
                boxes.push([
                    x0 * stride,
                    y0 * stride,
                    ((x1 + 1) * stride).min(w),
                    ((y1 + 1) * stride).min(h),
                ]);
            }
        }
    }
    // Merge nearby boxes within 24px gap so fragmented mask pieces stay coherent
    let gap = 24u32;
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = boxes[i];
                let b = boxes[j];
                let overlap_x = a[0] <= b[2].saturating_add(gap) && b[0] <= a[2].saturating_add(gap);
                let overlap_y = a[1] <= b[3].saturating_add(gap) && b[1] <= a[3].saturating_add(gap);
                if overlap_x && overlap_y {
                    boxes[i] = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    boxes.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    boxes
}

impl crate::tensor_boundary::PreparedModelExecutor for LamaInpaint {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::Lama
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_lama_session(&mut self.session, prepared)
    }
}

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
    let mut model_mask = GrayImage::from_pixel(SIZE, SIZE, image::Luma([0]));
    image::imageops::replace(
        &mut model_mask,
        &resized_mask,
        transform.x as i64,
        transform.y as i64,
    );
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
    let feather_r = resolve_feather_px(w, h, feather_px) as f32;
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
