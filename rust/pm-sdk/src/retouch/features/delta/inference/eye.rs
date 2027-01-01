//! Alignment specific to the square eyelid endpoint. The eye axis may have
//! an arbitrary angle, unlike the discrete orientation of the display canvas.
use super::model::ordinary_batch_deltas;
use super::*;

pub(super) struct EyeAlignment {
    flip: bool,
    rotation: Option<[f32; 2]>,
}

impl EyeAlignment {
    pub(super) fn for_roi(cache: &Cache, roi: Roi) -> Option<Self> {
        let ctx = cache.features.as_ref()?;
        let flip = ctx.is_viewer_right_eye(roi);
        let axis = ctx.eye_axis_in_output(roi.slot);
        let rotation = (axis[1].abs() > 0.087 || axis[0] < 0.0).then_some(axis);
        (flip || rotation.is_some()).then_some(Self { flip, rotation })
    }

    pub(super) fn predict(
        self,
        model: Option<&mut RetouchEndpointModel>,
        item: &PreparedRoi,
        edge: usize,
    ) -> Result<Prediction> {
        let model = model.context("retouch model missing for eyelid_gen aligned eye")?;
        let input = item.input.as_ref();
        let mask = &item.mask_ref.mask_512;
        let mut rgb = self.align::<3>(input.pixels(), input.width(), input.height(), Border::Clamp);
        let mut skin = self.align::<1>(mask.pixels(), mask.width(), mask.height(), Border::Zero);
        if self.flip {
            flip_rows::<3>(&mut rgb, input.width());
            flip_rows::<1>(&mut skin, mask.width());
        }
        let rgb = SourceRgb::new(input.width(), input.height(), rgb)?;
        let skin = SourceMask::new(mask.width(), mask.height(), skin)?;
        let mut delta = ordinary_batch_deltas(model, &[(&rgb, &skin, None)])?
            .into_iter()
            .next()
            .context("missing eyelid_gen delta")?;
        if self.flip {
            flip_rows::<3>(&mut delta, edge);
        }
        if let Some([cos, sin]) = self.rotation {
            delta = rotate::<3>(&delta, edge, edge, cos, -sin, Border::Zero);
        }
        Ok(Prediction::Rgb(delta))
    }

    fn align<const CHANNELS: usize>(
        &self,
        src: &[f32],
        w: usize,
        h: usize,
        border: Border,
    ) -> Vec<f32> {
        match self.rotation {
            Some([cos, sin]) => rotate::<CHANNELS>(src, w, h, cos, sin, border),
            None => src.to_vec(),
        }
    }
}

fn flip_rows<const CHANNELS: usize>(pixels: &mut [f32], width: usize) {
    for row in pixels.chunks_exact_mut(width * CHANNELS) {
        for x in 0..width / 2 {
            let a = x * CHANNELS;
            let b = (width - 1 - x) * CHANNELS;
            for c in 0..CHANNELS {
                row.swap(a + c, b + c);
            }
        }
    }
}

/// Replicate RGB edges for inference, but never extend mask support or a
/// predicted change beyond the crop.
#[derive(Clone, Copy)]
enum Border {
    Clamp,
    Zero,
}

fn rotate<const CHANNELS: usize>(
    src: &[f32],
    w: usize,
    h: usize,
    cos_a: f32,
    sin_a: f32,
    border: Border,
) -> Vec<f32> {
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let mut out = vec![0.0f32; src.len()];
    for y in 0..h {
        let dy = y as f32 - cy;
        let row = y * w * CHANNELS;
        for x in 0..w {
            let dx = x as f32 - cx;
            let sx = cx + dx * cos_a - dy * sin_a;
            let sy = cy + dx * sin_a + dy * cos_a;
            let (sx, sy) = match border {
                Border::Clamp => (sx.clamp(0.0, max_x), sy.clamp(0.0, max_y)),
                Border::Zero if sx < 0.0 || sy < 0.0 || sx > max_x || sy > max_y => continue,
                Border::Zero => (sx, sy),
            };
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            let i00 = (y0 * w + x0) * CHANNELS;
            let i10 = (y0 * w + x1) * CHANNELS;
            let i01 = (y1 * w + x0) * CHANNELS;
            let i11 = (y1 * w + x1) * CHANNELS;
            let d = row + x * CHANNELS;
            for c in 0..CHANNELS {
                let top = src[i00 + c] * (1.0 - tx) + src[i10 + c] * tx;
                let bot = src[i01 + c] * (1.0 - tx) + src[i11 + c] * tx;
                out[d + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}
