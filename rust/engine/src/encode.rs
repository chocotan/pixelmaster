use crate::Frame;
use anyhow::Result;

/// Pure-Rust JPEG encode (default). Adequate for M0; the SIMD turbo path
/// stays available behind the `turbo` cargo feature if ever needed.
pub fn encode_jpeg(frame: &Frame, quality: u8) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let mut buf = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut buf, quality);
    encoder.set_optimized_huffman_tables(true);
    let _ = encoder.add_icc_profile(srgb_icc_profile());
    encoder.encode(
        &frame.rgba,
        frame.width as u16,
        frame.height as u16,
        jpeg_encoder::ColorType::Rgba,
    )?;
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Compact, standards-compliant ICC v2.1 sRGB IEC 61966-2.1 profile (D65->D50 Bradford matrix,
/// parametric sRGB gamma, valid ICC header + 9 standard tags) embedded in JPEG/TIFF exports.
pub(crate) fn srgb_icc_profile() -> &'static [u8] {
    static ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    ICC.get_or_init(build_srgb_icc_v2).as_slice()
}

fn build_srgb_icc_v2() -> Vec<u8> {
    fn fixed_s15_16(v: f64) -> [u8; 4] {
        ((v * 65536.0).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32).to_be_bytes()
    }
    fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
        let mut b = Vec::with_capacity(20);
        b.extend_from_slice(b"XYZ \0\0\0\0");
        b.extend_from_slice(&fixed_s15_16(x));
        b.extend_from_slice(&fixed_s15_16(y));
        b.extend_from_slice(&fixed_s15_16(z));
        b
    }
    fn desc_tag(ascii: &str) -> Vec<u8> {
        let mut b = Vec::with_capacity(90 + ascii.len());
        b.extend_from_slice(b"desc\0\0\0\0");
        b.extend_from_slice(&((ascii.len() + 1) as u32).to_be_bytes());
        b.extend_from_slice(ascii.as_bytes());
        b.push(0);
        // Unicode language code (4) + count (4) + ScriptCode (2) + count (1) + 67-byte Mac string.
        b.extend_from_slice(&[0u8; 78]);
        b
    }
    fn text_tag(ascii: &str) -> Vec<u8> {
        let mut b = Vec::with_capacity(9 + ascii.len());
        b.extend_from_slice(b"text\0\0\0\0");
        b.extend_from_slice(ascii.as_bytes());
        b.push(0);
        b
    }
    // sRGB IEC 61966-2.1 256-entry 16-bit TRC curve (universal ICC v2 compatibility).
    let mut trc = Vec::with_capacity(12 + 256 * 2);
    trc.extend_from_slice(b"curv\0\0\0\0");
    trc.extend_from_slice(&256u32.to_be_bytes());
    for i in 0..256u32 {
        let u = i as f64 / 255.0;
        let lin = if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        };
        let q = (lin * 65535.0).round().clamp(0.0, 65535.0) as u16;
        trc.extend_from_slice(&q.to_be_bytes());
    }

    let desc = desc_tag("sRGB IEC61966-2.1");
    let cprt = text_tag("Public Domain sRGB");
    let wtpt = xyz_tag(0.9504559270516716, 1.0, 1.0890577507598784);
    let r_xyz = xyz_tag(0.436065673828125, 0.2224884033203125, 0.013916015625);
    let g_xyz = xyz_tag(0.3851470947265625, 0.7168731689453125, 0.097076416015625);
    let b_xyz = xyz_tag(0.14306640625, 0.06060791015625, 0.7140960693359375);

    // 9 tags (rTRC/gTRC/bTRC share the identical sRGB curve payload to stay compact).
    let unique: [(&[u8; 4], &[u8]); 7] = [
        (b"desc", &desc),
        (b"cprt", &cprt),
        (b"wtpt", &wtpt),
        (b"rXYZ", &r_xyz),
        (b"gXYZ", &g_xyz),
        (b"bXYZ", &b_xyz),
        (b"rTRC", &trc),
    ];
    let tag_count = 9u32;
    let mut data_offset = 128u32 + 4 + tag_count * 12;
    let mut offsets = [0u32; 7];
    let mut sizes = [0u32; 7];
    let mut body = Vec::new();
    for (idx, (_, payload)) in unique.iter().enumerate() {
        offsets[idx] = data_offset;
        sizes[idx] = payload.len() as u32;
        body.extend_from_slice(payload);
        let pad = (4 - (payload.len() % 4)) % 4;
        body.extend(std::iter::repeat_n(0u8, pad));
        data_offset += (payload.len() + pad) as u32;
    }

    let total_size = data_offset;
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&total_size.to_be_bytes());
    out[8..12].copy_from_slice(&[0x02, 0x10, 0x00, 0x00]); // ICC v2.1.0
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(b"RGB ");
    out[20..24].copy_from_slice(b"XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    // D50 PCS illuminant [0.9642, 1.0, 0.8249]
    out[68..72].copy_from_slice(&fixed_s15_16(0.964202880859375));
    out[72..76].copy_from_slice(&fixed_s15_16(1.0));
    out[76..80].copy_from_slice(&fixed_s15_16(0.8249053955078125));

    out.extend_from_slice(&tag_count.to_be_bytes());
    let table: [(&[u8; 4], usize); 9] = [
        (b"desc", 0),
        (b"cprt", 1),
        (b"wtpt", 2),
        (b"rXYZ", 3),
        (b"gXYZ", 4),
        (b"bXYZ", 5),
        (b"rTRC", 6),
        (b"gTRC", 6),
        (b"bTRC", 6),
    ];
    for (sig, idx) in table {
        out.extend_from_slice(sig);
        out.extend_from_slice(&offsets[idx].to_be_bytes());
        out.extend_from_slice(&sizes[idx].to_be_bytes());
    }
    out.extend_from_slice(&body);
    out
}

/// Build the standard PNG `iCCP` chunk payload (`"sRGB\0\0"` + zlib-compressed ICC v2.1 sRGB profile).
pub(crate) fn png_iccp_srgb_chunk() -> &'static [u8] {
    static CHUNK: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CHUNK.get_or_init(|| {
        use std::io::Write;
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(b"sRGB\0\0");
        let mut enc = flate2::write::ZlibEncoder::new(out, flate2::Compression::default());
        let _ = enc.write_all(srgb_icc_profile());
        enc.finish().unwrap_or_default()
    })
}

/// Extract raw TIFF-header EXIF bytes from `source_path` (JPEG/RAW/TIFF/PNG/HEIF), resetting
/// the Primary IFD `Orientation` tag (`0x0112`) to `1` (Normal) so upright exported pixels are
/// never double-rotated by viewers. Returns `None` if absent or > 65,520 bytes.
pub fn read_source_exif_tiff_bytes(source_path: &std::path::Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(source_path).ok()?;
    let mut reader = std::io::BufReader::new(file);
    let parsed = exif::Reader::new().read_from_container(&mut reader).ok()?;
    let raw = parsed.buf();
    if raw.len() < 16 || raw.len() > 65_520 {
        return None;
    }
    let mut buf = raw.to_vec();
    reset_exif_orientation_to_normal(&mut buf);
    Some(buf)
}

/// Reset Primary IFD Orientation tag (`0x0112`, SHORT, count=1) in-place to `1` (Normal).
fn reset_exif_orientation_to_normal(buf: &mut [u8]) {
    let le = match buf.get(0..4) {
        Some(b"II\x2a\x00") => true,
        Some(b"MM\x00\x2a") => false,
        _ => return,
    };
    let read_u16 = |b: &[u8], o: usize| -> Option<u16> {
        let s: [u8; 2] = b.get(o..o + 2)?.try_into().ok()?;
        Some(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
    };
    let read_u32 = |b: &[u8], o: usize| -> Option<u32> {
        let s: [u8; 4] = b.get(o..o + 4)?.try_into().ok()?;
        Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    };
    let Some(ifd0) = read_u32(buf, 4).map(|v| v as usize) else { return };
    let Some(count) = read_u16(buf, ifd0).map(|v| v as usize) else { return };
    for i in 0..count {
        let entry = ifd0 + 2 + i * 12;
        if entry + 12 > buf.len() {
            break;
        }
        if read_u16(buf, entry) == Some(0x0112)
            && read_u16(buf, entry + 2) == Some(3)
            && read_u32(buf, entry + 4) == Some(1)
        {
            let one = if le { 1u16.to_le_bytes() } else { 1u16.to_be_bytes() };
            buf[entry + 8] = one[0];
            buf[entry + 9] = one[1];
            break;
        }
    }
}

/// Extract clean ASCII metadata tags `(Make, Model, DateTime)` from a raw TIFF-header EXIF block
/// for standalone TIFF export IFD tags (271, 272, 306).
pub(crate) fn extract_tiff_ascii_exif(exif_tiff: &[u8]) -> (Option<String>, Option<String>, Option<String>) {
    let Ok(parsed) = exif::Reader::new().read_raw(exif_tiff.to_vec()) else {
        return (None, None, None);
    };
    let read_ascii = |tag: exif::Tag| -> Option<String> {
        let field = parsed.get_field(tag, exif::In::PRIMARY)?;
        if let exif::Value::Ascii(vecs) = &field.value {
            let s = vecs
                .first()
                .map(|v| String::from_utf8_lossy(v).trim_matches('\0').trim().to_string())
                .unwrap_or_default();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    };
    (
        read_ascii(exif::Tag::Make),
        read_ascii(exif::Tag::Model),
        read_ascii(exif::Tag::DateTimeOriginal).or_else(|| read_ascii(exif::Tag::DateTime)),
    )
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
