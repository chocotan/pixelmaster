//! Linear sRGB/D65 HDR transport and OpenEXR encoding for the selected renderer.
use anyhow::{ensure, Result};
use exr::{meta::attribute::Chromaticities, prelude::*};
use std::path::Path;
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct HdrColorMetadata {
    pub primaries: [[f32; 2]; 3],
    pub white_xy: [f32; 2],
    pub reference_white_nits: f32,
    pub peak_linear: f32,
    pub transfer: &'static str,
}
#[derive(Clone, Debug)]
pub struct HdrFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<f32>,
    pub color: HdrColorMetadata,
}
impl HdrFrame {
    pub(crate) fn from_render_bytes(
        width: u32,
        height: u32,
        bytes: &[u8],
        max_ev: f32,
    ) -> Result<Self> {
        ensure!((0.0..=5.0).contains(&max_ev), "invalid HDR headroom");
        ensure!(
            width > 0
                && height > 0
                && u64::from(width) * u64::from(height) * 16 == bytes.len() as u64,
            "HDR frame length mismatch"
        );
        let frame = Self {
            width,
            height,
            rgba: bytes
                .chunks_exact(4)
                .map(|p| f32::from_ne_bytes(p.try_into().expect("four-byte chunk")))
                .collect(),
            color: HdrColorMetadata {
                primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
                white_xy: [0.3127, 0.3290],
                reference_white_nits: 100.0,
                peak_linear: 2.0f32.powf(max_ev),
                transfer: "linear",
            },
        };
        frame.validate()?;
        Ok(frame)
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0
                && self.height > 0
                && u64::from(self.width) * u64::from(self.height) * 4 == self.rgba.len() as u64,
            "HDR frame length mismatch"
        );
        ensure!(
            self.color.transfer == "linear" && (1.0..=32.0).contains(&self.color.peak_linear),
            "invalid HDR metadata"
        );
        for pixel in self.rgba.chunks_exact(4) {
            ensure!(
                pixel[..3]
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=self.color.peak_linear).contains(v))
                    && (0.0..=1.0).contains(&pixel[3]),
                "invalid HDR pixel"
            );
        }
        Ok(())
    }
    /// Lossless float RGBA, Rec.709 primaries, linear transfer, D65 reference white.
    pub fn write_exr(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        self.write_image(std::fs::File::create(path)?)
    }
    pub fn write_exr_to(&self, writer: impl std::io::Write + std::io::Seek) -> Result<()> {
        self.validate()?;
        self.write_image(writer)
    }
    fn write_image(&self, writer: impl std::io::Write + std::io::Seek) -> Result<()> {
        let channels = SpecificChannels::rgba(|Vec2(x, y)| {
            let i = (y * self.width as usize + x) * 4;
            (
                self.rgba[i],
                self.rgba[i + 1],
                self.rgba[i + 2],
                self.rgba[i + 3],
            )
        });
        let mut image = Image::from_channels((self.width as usize, self.height as usize), channels);
        image.attributes.chromaticities = Some(Chromaticities {
            red: Vec2(self.color.primaries[0][0], self.color.primaries[0][1]),
            green: Vec2(self.color.primaries[1][0], self.color.primaries[1][1]),
            blue: Vec2(self.color.primaries[2][0], self.color.primaries[2][1]),
            white: Vec2(self.color.white_xy[0], self.color.white_xy[1]),
        });
        image.layer_data.attributes.white_luminance = Some(self.color.reference_white_nits);
        image.layer_data.attributes.other.insert(
            Text::from("pixelmasterPeakLinear"),
            AttributeValue::F32(self.color.peak_linear),
        );
        image.layer_data.attributes.other.insert(
            Text::from("pixelmasterTransfer"),
            AttributeValue::Text(Text::from("linear")),
        );
        image.write().to_unbuffered(writer)?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exr_preserves_float_pixels_and_metadata() {
        let pixels = [0.0f32, 0.18, 2.5, 1.0, 8.0, 1.25, 0.4, 0.5];
        let bytes = pixels
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>();
        let frame = HdrFrame::from_render_bytes(2, 1, &bytes, 3.0).unwrap();
        let path = std::env::temp_dir().join(format!("pm-hdr-{}.exr", std::process::id()));
        frame.write_exr(&path).unwrap();
        let image = read_first_rgba_layer_from_file(
            &path,
            |resolution, _| vec![[0.0f32; 4]; resolution.area()],
            |pixels, position, (r, g, b, a): (f32, f32, f32, f32)| {
                pixels[position.x()] = [r, g, b, a]
            },
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            image
                .layer_data
                .channel_data
                .pixels
                .into_iter()
                .flatten()
                .collect::<Vec<_>>(),
            pixels
        );
        assert_eq!(
            image.attributes.chromaticities.unwrap().white,
            Vec2(0.3127, 0.3290)
        );
        assert_eq!(image.layer_data.attributes.white_luminance, Some(100.0));
        assert_eq!(
            image
                .layer_data
                .attributes
                .other
                .get(&Text::from("pixelmasterPeakLinear")),
            Some(&AttributeValue::F32(8.0))
        );
    }
    #[test]
    fn writer_preserves_float_and_metadata_and_rejects_invalid_before_write() {
        let pixels = [0.18f32, 2.5, 8.0, 0.33123457];
        let frame = HdrFrame::from_render_bytes(
            1,
            1,
            &pixels
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
            3.,
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!("pm-hdr-writer-{}.exr", std::process::id()));
        let mut file = std::fs::File::create(&path).unwrap();
        frame.write_exr_to(&mut file).unwrap();
        drop(file);
        let image = read_first_rgba_layer_from_file(
            &path,
            |resolution, _| vec![[0.0f32; 4]; resolution.area()],
            |values, _, (r, g, b, a): (f32, f32, f32, f32)| values[0] = [r, g, b, a],
        )
        .unwrap();
        assert_eq!(
            image.layer_data.channel_data.pixels[0].map(f32::to_bits),
            pixels.map(f32::to_bits)
        );
        assert_eq!(image.layer_data.attributes.white_luminance, Some(100.));
        std::fs::remove_file(path).unwrap();
        let mut invalid = frame;
        invalid.rgba[0] = f32::NAN;
        let mut destination = std::io::Cursor::new(b"preserve destination".to_vec());
        assert!(invalid.write_exr_to(&mut destination).is_err());
        assert_eq!(destination.into_inner(), b"preserve destination");
    }
    #[test]
    fn rejects_invalid_pixels() {
        for pixel in [
            [f32::NAN, 0.0, 0.0, 1.0],
            [8.1, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.1],
        ] {
            assert!(HdrFrame::from_render_bytes(
                1,
                1,
                &pixel
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect::<Vec<_>>(),
                3.0
            )
            .is_err());
        }
        assert!(HdrFrame::from_render_bytes(1, 1, &[0; 15], 3.0).is_err());
    }
}
