use crate::Frame;
use anyhow::Result;

/// Pure-Rust JPEG encode (default). Adequate for M0; the SIMD turbo path
/// stays available behind the `turbo` cargo feature if ever needed.
pub fn encode_jpeg(frame: &Frame, quality: u8) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let mut buf = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut buf, quality);
    encoder.encode(
        &frame.rgba,
        frame.width as u16,
        frame.height as u16,
        jpeg_encoder::ColorType::Rgba,
    )?;
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Optional SIMD encoder (feature `turbo`).
#[cfg(feature = "turbo")]
pub fn encode_jpeg_turbo(frame: &Frame, quality: i32) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let image = turbojpeg::Image {
        pixels: frame.rgba.as_slice(),
        width: frame.width as usize,
        pitch: frame.width as usize * 4,
        height: frame.height as usize,
        format: turbojpeg::PixelFormat::RGBA,
    };
    let buf = turbojpeg::compress(image, quality, turbojpeg::Subsamp::Sub2x2)?;
    Ok((buf.to_vec(), t0.elapsed().as_secs_f64() * 1000.0))
}
