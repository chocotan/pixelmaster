//! Full-source Crop scenes, derived from a legal selection without relaxing export validation.
use crate::*;
use pm_engine::crop::{CropAspect, CropFrame, CropRect, SourceSize};

struct CropPreviewMap {
    selected: CropFrame,
    source: CropFrame,
    origin: [f64; 2],
    extent: [f64; 2],
}
impl CropPreviewMap {
    fn new(crop: CropSettings, size: SourceSize) -> Result<Self> {
        let selected = crop.frame(size).map_err(anyhow::Error::msg)?;
        let source = CropSettings { rect: CropRect::default(), aspect: CropAspect::Free,
            straighten: 0.0, ..crop }.frame(size).map_err(anyhow::Error::msg)?;
        let unstraightened = CropSettings { straighten: 0.0, ..crop }.frame(size).map_err(anyhow::Error::msg)?;
        let origin = source.source_to_output(unstraightened.output_to_source([0.0, 0.0]));
        let end = source.source_to_output(unstraightened.output_to_source([1.0, 1.0]));
        Ok(Self { selected, source, origin, extent: [end[0] - origin[0], end[1] - origin[1]] })
    }
    fn sample_uv(&self, uv: [f64; 2]) -> [f64; 2] {
        let selected_uv = [(uv[0] - self.origin[0]) / self.extent[0],
            (uv[1] - self.origin[1]) / self.extent[1]];
        self.source.source_to_output(self.selected.output_to_source(selected_uv))
    }
}

fn sample_rgba(pixels: &[u8], width: u32, height: u32, uv: [f64; 2]) -> [u8; 4] {
    if uv.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) { return [0; 4]; }
    let x = (uv[0] * f64::from(width) - 0.5).clamp(0.0, f64::from(width - 1));
    let y = (uv[1] * f64::from(height) - 0.5).clamp(0.0, f64::from(height - 1));
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
    let (tx, ty) = (x - f64::from(x0), y - f64::from(y0));
    let at = |px: u32, py: u32, channel: usize| f64::from(pixels[((py * width + px) * 4) as usize + channel]);
    std::array::from_fn(|channel| {
        let top = at(x0, y0, channel) * (1.0 - tx) + at(x1, y0, channel) * tx;
        let bottom = at(x0, y1, channel) * (1.0 - tx) + at(x1, y1, channel) * tx;
        (top * (1.0 - ty) + bottom * ty).round().clamp(0.0, 255.0) as u8
    })
}

impl Session {
    /// All edits/manual tools come from the exact viewport pipeline; the backend owns final framing.
    pub fn render_crop_preview(&mut self, recipe: &Recipe, width: u32, height: u32, neutral: bool) -> Result<ViewportResult> {
        recipe.validate()?;
        let output = pm_render_contract::RenderExtent::preview(width, height)?;
        let (source_width, source_height) = self.doc.source_dimensions()?;
        let map = CropPreviewMap::new(recipe.params.crop, SourceSize { width: source_width, height: source_height })?;
        let (full_width, full_height) = map.source.native_size();
        let canvas = pm_render_contract::RenderExtent::unchecked(full_width, full_height);
        let mut base = recipe.clone();
        base.params.crop = CropSettings { rect: CropRect::default(), aspect: CropAspect::Free,
            straighten: 0.0, ..recipe.params.crop };
        if recipe.params.crop.straighten == 0.0 {
            return self.render_viewport(&base,
                ViewportJob::for_full_canvas(canvas, output, RenderFidelity::ExactSettled).with_neutral(neutral));
        }
        // shortcut: straighten retains one native-size frame; tile resampling if Crop memory becomes a bottleneck.
        // Sample native pixels once: rotating an already downsampled preview loses photo detail.
        let mut frame = self.render_viewport(&base,
            ViewportJob::for_full_canvas(canvas, canvas, RenderFidelity::ExactSettled).with_neutral(neutral))?;
        let started = Instant::now();
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        for y in 0..height {
            self.cancel.check()?;
            for x in 0..width {
                let uv = map.sample_uv([(f64::from(x) + 0.5) / f64::from(width),
                    (f64::from(y) + 0.5) / f64::from(height)]);
                let rgba = sample_rgba(&frame.pixels, full_width, full_height, uv);
                let index = (y as usize * width as usize + x as usize) * 4;
                pixels[index..index + 4].copy_from_slice(&rgba);
            }
        }
        let resample_ms = started.elapsed().as_secs_f64() * 1000.0;
        frame.width = width; frame.height = height; frame.output_extent = output; frame.pixels = pixels;
        frame.timings.cpu_resample_ms += resample_ms;
        frame.timings.total_native_ms += resample_ms;
        self.detailed_timings.cpu_resample_ms += resample_ms;
        self.detailed_timings.total_native_ms += resample_ms;
        self.render_timings.total_native_ms += resample_ms;
        self.render_timings.output_width = Some(width);
        self.render_timings.output_height = Some(height);
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_preview_matches_legal_crop_mapping_for_turns_flips_aspects_and_pixel_centers() -> Result<()> {
        let size = SourceSize { width: 83, height: 127 };
        for quarter_turns in 0..4 {
            for flip_h in [false, true] {
                for flip_v in [false, true] {
                    for straighten in [-23.0, 0.0, 17.0] {
                        let crop = CropSettings { rect: CropRect { x: 0.2, y: 0.2, width: 0.6, height: 0.6 },
                            aspect: CropAspect::Custom { width: 25.0, height: 35.0 },
                            quarter_turns, flip_h, flip_v, straighten }.constrained(size).map_err(anyhow::Error::msg)?;
                        let map = CropPreviewMap::new(crop, size)?;
                        for point in [[0.0, 0.0], [1.0, 1.0], [0.5 / 31.0, 0.5 / 43.0], [0.3, 0.7]] {
                            let full_uv = [map.origin[0] + point[0] * map.extent[0], map.origin[1] + point[1] * map.extent[1]];
                            let actual = map.source.output_to_source(map.sample_uv(full_uv));
                            let expected = crop.frame(size).map_err(anyhow::Error::msg)?.output_to_source(point);
                            assert!((actual[0] - expected[0]).abs() < 1e-9);
                            assert!((actual[1] - expected[1]).abs() < 1e-9);
                        }
                        let full_crop = CropSettings { rect: CropRect::default(), aspect: CropAspect::Free, ..crop };
                        if straighten != 0.0 { assert!(full_crop.frame(size).is_err()); }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn crop_preview_sampling_preserves_exact_native_centers_and_transparent_outside() {
        let pixels = [10, 20, 30, 255, 50, 60, 70, 255, 90, 100, 110, 255, 130, 140, 150, 255];
        assert_eq!(sample_rgba(&pixels, 2, 2, [0.25, 0.25]), [10, 20, 30, 255]);
        assert_eq!(sample_rgba(&pixels, 2, 2, [0.75, 0.75]), [130, 140, 150, 255]);
        assert_eq!(sample_rgba(&pixels, 2, 2, [0.5, 0.5]), [70, 80, 90, 255]);
        assert_eq!(sample_rgba(&pixels, 2, 2, [-0.01, 0.5]), [0; 4]);
        assert_eq!(sample_rgba(&pixels, 2, 2, [0.5, f64::NAN]), [0; 4]);
    }
}
