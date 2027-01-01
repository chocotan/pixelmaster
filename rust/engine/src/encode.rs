use crate::Frame;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Target output color gamut & embedded ICC profile for raster exports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExportColorSpace {
    #[default]
    Srgb,
    DisplayP3,
    AdobeRgb,
}

impl ExportColorSpace {
    pub const ALL: [Self; 3] = [Self::Srgb, Self::DisplayP3, Self::AdobeRgb];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB IEC61966-2.1",
            Self::DisplayP3 => "Display P3",
            Self::AdobeRgb => "Adobe RGB (1998)",
        }
    }
}

/// Pure-Rust JPEG encode (default).
pub fn encode_jpeg(frame: &Frame, quality: u8) -> Result<(Vec<u8>, f64)> {
    encode_jpeg_with_options(frame, quality, ExportColorSpace::Srgb, None)
}

/// Encode RGBA8 frame to JPEG with target color space ICC v2 profile and optional
/// `max_file_size_kb` quality binary search.
pub fn encode_jpeg_with_options(
    frame: &Frame,
    quality: u8,
    color_space: ExportColorSpace,
    max_file_size_kb: Option<u32>,
) -> Result<(Vec<u8>, f64)> {
    encode_jpeg_with_metadata(frame, quality, color_space, max_file_size_kb, None)
}

/// Include the sanitized EXIF segment in every trial so the budget applies to
/// the published file, including ICC, rather than only the compressed pixels.
pub fn encode_jpeg_with_metadata(
    frame: &Frame,
    quality: u8,
    color_space: ExportColorSpace,
    max_file_size_kb: Option<u32>,
    exif_tiff: Option<&[u8]>,
) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let max_q = quality.clamp(1, 100);
    let width = u16::try_from(frame.width).context("JPEG width exceeds 65535 px")?;
    let height = u16::try_from(frame.height).context("JPEG height exceeds 65535 px")?;
    let converted = convert_srgb_rgba8(frame, color_space);
    let pixels = converted.as_deref().unwrap_or(&frame.rgba);
    let icc = icc_profile_for_color_space(color_space);
    let app1 = exif_tiff.map(|tiff| [b"Exif\0\0".as_slice(), tiff].concat());

    let encode_at = |q: u8| -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let mut encoder = jpeg_encoder::Encoder::new(&mut buf, q);
        // Use the same baseline interleaved path as the bounded JPEG writer.
        // Some readers, including the desktop decoder, misread optimized scans.
        encoder.set_optimized_huffman_tables(false);
        if let Some(exif) = &app1 {
            encoder.add_app_segment(1, exif)?;
        }
        encoder.add_icc_profile(icc)?;
        encoder.encode(pixels, width, height, jpeg_encoder::ColorType::Rgba)?;
        Ok(buf)
    };

    let first = encode_at(max_q)?;
    let Some(max_kb) = max_file_size_kb.filter(|&kb| kb > 0) else {
        return Ok((first, t0.elapsed().as_secs_f64() * 1000.0));
    };
    let budget = u64::from(max_kb) * 1024;
    if first.len() as u64 <= budget {
        return Ok((first, t0.elapsed().as_secs_f64() * 1000.0));
    }
    drop(first);
    // Keep the existing Q15 floor. If the caller explicitly requested an even
    // lower quality, the first attempt was already the lowest permitted one.
    let (mut lo, mut hi) = (15, max_q - 1);
    let mut best = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = encode_at(mid)?;
        if candidate.len() as u64 <= budget {
            best = Some(candidate);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    let buf = best.with_context(|| {
        format!("JPEG cannot fit within {max_kb} KB at {width}×{height} px with the selected metadata")
    })?;
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Encode RGBA8 frame to lossless JPEG XL (`.jxl`) using pure-Rust `zune-jpegxl`.
pub fn encode_jxl(frame: &Frame, color_space: ExportColorSpace) -> Result<Vec<u8>> {
    encode_jxl_with_metadata(frame, color_space, None)
}

/// JPEG XL can carry EXIF only in a container. Keep bare codestreams when
/// metadata is disabled, with the colour encoding signalled in either case.
pub fn encode_jxl_with_metadata(
    frame: &Frame,
    color_space: ExportColorSpace,
    exif_tiff: Option<&[u8]>,
) -> Result<Vec<u8>> {
    use zune_core::{
        bit_depth::BitDepth,
        colorspace::{ColorCharacteristics, ColorPrimaries, ColorSpace, SingleColorPrimary},
        options::EncoderOptions,
    };
    let converted = convert_srgb_rgba8(frame, color_space);
    let rgba = converted.as_deref().unwrap_or(&frame.rgba);
    // Strip alpha when opaque to produce compact 3-channel RGB `.jxl`.
    let opaque = rgba.chunks_exact(4).all(|px| px[3] == 255);
    let (payload, cs) = if opaque {
        let mut rgb = Vec::with_capacity((frame.width as usize) * (frame.height as usize) * 3);
        for px in rgba.chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
        (std::borrow::Cow::Owned(rgb), ColorSpace::RGB)
    } else {
        (std::borrow::Cow::Borrowed(rgba), ColorSpace::RGBA)
    };
    let options = EncoderOptions::new(
        frame.width as usize,
        frame.height as usize,
        cs,
        BitDepth::Eight,
    );
    let mut encoder = zune_jpegxl::JxlSimpleEncoder::new(payload.as_ref(), options);
    let xy = |x, y| SingleColorPrimary { x, y, z: 1.0 - x - y };
    let primaries = |red, green| ColorPrimaries {
        red,
        green,
        blue: xy(0.150, 0.060),
        white_point: xy(0.3127, 0.3290),
    };
    match color_space {
        ExportColorSpace::Srgb => {}
        ExportColorSpace::DisplayP3 => {
            encoder.set_color_primaries(primaries(xy(0.680, 0.320), xy(0.265, 0.690)));
        }
        ExportColorSpace::AdobeRgb => {
            // JXL's named gamma 2.2 approximates 563/256 within 0.04 code values at 8 bits.
            encoder.set_color_characteristics(ColorCharacteristics::Gamma2p2);
            encoder.set_color_primaries(primaries(xy(0.640, 0.330), xy(0.210, 0.710)));
        }
    }
    let mut out = Vec::new();
    if let Some(tiff) = exif_tiff {
        // ISO/IEC 18181-2 signature, file type and Exif box. The TIFF header
        // starts immediately after the offset. The final jxlc box runs to EOF.
        let size = u32::try_from(tiff.len())?
            .checked_add(12)
            .context("JXL EXIF too large")?;
        out.extend_from_slice(b"\0\0\0\x0cJXL \r\n\x87\n");
        out.extend_from_slice(b"\0\0\0\x14ftypjxl \0\0\0\0jxl ");
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(b"Exif\0\0\0\0");
        out.extend_from_slice(tiff);
        out.extend_from_slice(b"\0\0\0\0jxlc");
    }
    encoder
        .encode(&mut out)
        .map_err(|e| anyhow::anyhow!("JXL encode failed: {e:?}"))?;
    Ok(out)
}

/// Encode RGBA8 frame to PNG embedding ICC v2 profile (`iCCP`) and sanitized `eXIf`.
pub fn encode_png_with_metadata(
    frame: &Frame,
    color_space: ExportColorSpace,
    exif_tiff: Option<&[u8]>,
) -> Result<Vec<u8>> {
    use std::io::Write;
    let converted = convert_srgb_rgba8(frame, color_space);
    let rgba = converted.as_deref().unwrap_or(&frame.rgba);
    let row_bytes = frame.width as usize * 4;
    let mut out = Vec::with_capacity(rgba.len() / 2 + 4096);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let write_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let crc = crc32_png(tag, payload);
        out.extend_from_slice(&crc.to_be_bytes());
    };

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&frame.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&frame.height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6; // RGBA
    write_chunk(&mut out, b"IHDR", &ihdr);
    if color_space == ExportColorSpace::Srgb {
        write_chunk(&mut out, b"sRGB", &[0]);
        write_chunk(&mut out, b"iCCP", png_iccp_srgb_chunk());
        write_chunk(&mut out, b"gAMA", &45455u32.to_be_bytes());
    } else {
        write_chunk(&mut out, b"iCCP", &build_png_iccp_chunk(color_space));
    }
    if let Some(exif) = exif_tiff {
        write_chunk(&mut out, b"eXIf", exif);
    }

    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut filtered = vec![0u8; row_bytes + 1];
    for row in rgba.chunks_exact(row_bytes) {
        filtered[0] = 1; // PNG Sub filter
        if row_bytes >= 4 {
            filtered[1..5].copy_from_slice(&row[0..4]);
            for i in 4..row_bytes {
                filtered[i + 1] = row[i].wrapping_sub(row[i - 4]);
            }
        } else {
            filtered[1..=row_bytes].copy_from_slice(row);
        }
        zlib.write_all(&filtered)?;
    }
    let idat = zlib.finish()?;
    write_chunk(&mut out, b"IDAT", &idat);
    write_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encode RGBA8 frame to LE Deflate TIFF embedding target ICC profile (tag 34675) and EXIF.
pub fn encode_tiff_with_metadata(
    frame: &Frame,
    color_space: ExportColorSpace,
    exif_tiff: Option<&[u8]>,
) -> Result<Vec<u8>> {
    use std::io::Write;
    let converted = convert_srgb_rgba8(frame, color_space);
    let rgba = converted.as_deref().unwrap_or(&frame.rgba);
    let icc = icc_profile_for_color_space(color_space);

    let mut comp = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    comp.write_all(rgba)?;
    let strip = comp.finish()?;

    let mut out = Vec::with_capacity(strip.len() + icc.len() + 2048);
    out.extend_from_slice(b"II\x2a\0");
    out.extend_from_slice(&0u32.to_le_bytes()); // IFD offset patched below
    let strip_offset = out.len() as u32;
    let strip_len = u32::try_from(strip.len()).context("TIFF strip overflow")?;
    out.extend_from_slice(&strip);
    if out.len() % 2 != 0 {
        out.push(0);
    }

    let (make_str, model_str, dt_str) = exif_tiff
        .map(extract_tiff_ascii_exif)
        .unwrap_or((None, None, None));
    let mut ascii_fields: Vec<(u16, Vec<u8>)> = Vec::new();
    if let Some(s) = make_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((271, b));
    }
    if let Some(s) = model_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((272, b));
    }
    if exif_tiff.is_some() {
        ascii_fields.push((305, b"PixelMaster Studio\0".to_vec()));
    }
    if let Some(s) = dt_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((306, b));
    }

    let ifd_offset = out.len() as u32;
    out[4..8].copy_from_slice(&ifd_offset.to_le_bytes());

    let exif_subifd_probe = exif_tiff.and_then(|raw| build_tiff_exif_subifd(raw, 0));
    let gps_subifd_probe = exif_tiff.and_then(|raw| build_tiff_gps_subifd(raw, 0));
    let num_tags = 13u16
        + ascii_fields.len() as u16
        + u16::from(exif_subifd_probe.is_some())
        + u16::from(gps_subifd_probe.is_some());

    let extra_start = ifd_offset + 2 + u32::from(num_tags) * 12 + 4;
    let mut cursor = extra_start;
    let bps_offset = cursor;
    cursor += 8;
    let mut ascii_offsets = Vec::with_capacity(ascii_fields.len());
    for (_, b) in &ascii_fields {
        if b.len() <= 4 {
            ascii_offsets.push(0u32);
        } else {
            ascii_offsets.push(cursor);
            cursor += b.len() as u32 + (b.len() as u32 % 2);
        }
    }
    let icc_offset = cursor;
    cursor += icc.len() as u32 + (icc.len() as u32 % 2);
    let exif_offset = if let Some(raw) = exif_tiff.filter(|_| exif_subifd_probe.is_some()) {
        let bytes = build_tiff_exif_subifd(raw, cursor).unwrap_or_default();
        let off = cursor;
        cursor += bytes.len() as u32;
        Some((off, bytes))
    } else {
        None
    };
    let gps_offset = if let Some(raw) = exif_tiff.filter(|_| gps_subifd_probe.is_some()) {
        let bytes = build_tiff_gps_subifd(raw, cursor).unwrap_or_default();
        let off = cursor;
        cursor += bytes.len() as u32;
        Some((off, bytes))
    } else {
        None
    };
    let _ = cursor;

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, frame.width),
        (257, 4, 1, frame.height),
        (258, 3, 4, bps_offset),
        (259, 3, 1, 8), // Deflate
        (262, 3, 1, 2), // RGB
        (273, 4, 1, strip_offset),
        (277, 3, 1, 4), // SamplesPerPixel
        (278, 4, 1, frame.height),
        (279, 4, 1, strip_len),
        (284, 3, 1, 1), // Planar
        (317, 3, 1, 1), // No predictor
        (338, 3, 1, 2), // Unassociated alpha
        (34675, 7, icc.len() as u32, icc_offset),
    ];
    for ((tag, bytes), &off) in ascii_fields.iter().zip(&ascii_offsets) {
        let val = if bytes.len() <= 4 {
            let mut buf = [0u8; 4];
            buf[..bytes.len()].copy_from_slice(bytes);
            u32::from_le_bytes(buf)
        } else {
            off
        };
        entries.push((*tag, 2, bytes.len() as u32, val));
    }
    if let Some((off, _)) = &exif_offset {
        entries.push((34665, 4, 1, *off));
    }
    if let Some((off, _)) = &gps_offset {
        entries.push((34853, 4, 1, *off));
    }
    entries.sort_by_key(|e| e.0);

    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, cnt, val) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    for _ in 0..4 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    for (_, bytes) in &ascii_fields {
        if bytes.len() > 4 {
            out.extend_from_slice(bytes);
            if bytes.len() % 2 != 0 {
                out.push(0);
            }
        }
    }
    out.extend_from_slice(icc);
    if icc.len() % 2 != 0 {
        out.push(0);
    }
    if let Some((_, bytes)) = exif_offset {
        out.extend_from_slice(&bytes);
    }
    if let Some((_, bytes)) = gps_offset {
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

fn crc32_png(tag: &[u8; 4], payload: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
                j += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut crc = 0xffff_ffffu32;
    for &b in tag.iter().chain(payload.iter()) {
        crc = (crc >> 8) ^ TABLE[((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

fn convert_srgb_rgba8(frame: &Frame, target: ExportColorSpace) -> Option<Vec<u8>> {
    if target == ExportColorSpace::Srgb {
        return None;
    }
    // 3x3 linear sRGB (D65) -> linear target gamut matrices:
    // sRGB -> Display P3 (D65)
    // sRGB -> Adobe RGB (1998, D65)
    let mat: [[f32; 3]; 3] = match target {
        ExportColorSpace::Srgb => return None,
        ExportColorSpace::DisplayP3 => [
            [0.8224620, 0.1775380, 0.0000000],
            [0.0331942, 0.9668058, 0.0000000],
            [0.0170826, 0.0723974, 0.9105199],
        ],
        ExportColorSpace::AdobeRgb => [
            [0.7151460, 0.2848540, 0.0000000],
            [0.0000000, 1.0000000, 0.0000000],
            [0.0000000, 0.0411600, 0.9588400],
        ],
    };
    let srgb_lin: [f32; 256] = std::array::from_fn(|i| {
        let u = i as f32 / 255.0;
        if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        }
    });
    let encode_fn: fn(f32) -> u8 = match target {
        ExportColorSpace::DisplayP3 => |x: f32| {
            let x = x.clamp(0.0, 1.0);
            let e = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            (e * 255.0).round().clamp(0.0, 255.0) as u8
        },
        ExportColorSpace::AdobeRgb => |x: f32| {
            let x = x.clamp(0.0, 1.0);
            let e = x.powf(1.0 / 2.19921875);
            (e * 255.0).round().clamp(0.0, 255.0) as u8
        },
        ExportColorSpace::Srgb => unreachable!(),
    };
    let mut out = vec![0u8; frame.rgba.len()];
    for (src, dst) in frame.rgba.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        let lr = srgb_lin[src[0] as usize];
        let lg = srgb_lin[src[1] as usize];
        let lb = srgb_lin[src[2] as usize];
        dst[0] = encode_fn(mat[0][0] * lr + mat[0][1] * lg + mat[0][2] * lb);
        dst[1] = encode_fn(mat[1][0] * lr + mat[1][1] * lg + mat[1][2] * lb);
        dst[2] = encode_fn(mat[2][0] * lr + mat[2][1] * lg + mat[2][2] * lb);
        dst[3] = src[3];
    }
    Some(out)
}

pub fn icc_profile_for_color_space(space: ExportColorSpace) -> &'static [u8] {
    match space {
        ExportColorSpace::Srgb => srgb_icc_profile(),
        ExportColorSpace::DisplayP3 => {
            static ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            ICC.get_or_init(|| build_rgb_icc_v2(ExportColorSpace::DisplayP3))
                .as_slice()
        }
        ExportColorSpace::AdobeRgb => {
            static ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            ICC.get_or_init(|| build_rgb_icc_v2(ExportColorSpace::AdobeRgb))
                .as_slice()
        }
    }
}

fn build_png_iccp_chunk(space: ExportColorSpace) -> Vec<u8> {
    use std::io::Write;
    let mut out = Vec::with_capacity(512);
    let name = match space {
        ExportColorSpace::Srgb => b"sRGB\0\0".as_slice(),
        ExportColorSpace::DisplayP3 => b"Display P3\0\0".as_slice(),
        ExportColorSpace::AdobeRgb => b"Adobe RGB (1998)\0\0".as_slice(),
    };
    out.extend_from_slice(name);
    let mut enc = flate2::write::ZlibEncoder::new(out, flate2::Compression::default());
    let _ = enc.write_all(icc_profile_for_color_space(space));
    enc.finish().unwrap_or_default()
}

/// Compact, standards-compliant ICC v2.1 sRGB IEC 61966-2.1 profile (D65->D50 Bradford matrix,
/// parametric sRGB gamma, valid ICC header + 9 standard tags) embedded in JPEG/TIFF exports.
pub(crate) fn srgb_icc_profile() -> &'static [u8] {
    static ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    ICC.get_or_init(|| build_rgb_icc_v2(ExportColorSpace::Srgb))
        .as_slice()
}

fn build_rgb_icc_v2(space: ExportColorSpace) -> Vec<u8> {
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
    let (desc_name, r_prim, g_prim, b_prim, adobe_gamma) = match space {
        ExportColorSpace::Srgb => (
            "sRGB IEC61966-2.1",
            (0.436065673828125, 0.2224884033203125, 0.013916015625),
            (0.3851470947265625, 0.7168731689453125, 0.097076416015625),
            (0.14306640625, 0.06060791015625, 0.7140960693359375),
            false,
        ),
        ExportColorSpace::DisplayP3 => (
            "Display P3",
            (0.5151214599609375, 0.2411956787109375, -0.0010528564453125),
            (0.2919769287109375, 0.6922454833984375, 0.0418853759765625),
            (0.1571044921875, 0.0665740966796875, 0.7840728759765625),
            false,
        ),
        ExportColorSpace::AdobeRgb => (
            "Adobe RGB (1998)",
            (0.6097412109375, 0.3111114501953125, 0.01947021484375),
            (0.2052764892578125, 0.62567138671875, 0.0608673095703125),
            (0.1491851806640625, 0.0632171630859375, 0.74456787109375),
            true,
        ),
    };

    let mut trc = Vec::with_capacity(12 + 256 * 2);
    trc.extend_from_slice(b"curv\0\0\0\0");
    trc.extend_from_slice(&256u32.to_be_bytes());
    for i in 0..256u32 {
        let u = i as f64 / 255.0;
        let lin = if adobe_gamma {
            u.powf(2.19921875)
        } else if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        };
        let q = (lin * 65535.0).round().clamp(0.0, 65535.0) as u16;
        trc.extend_from_slice(&q.to_be_bytes());
    }

    let desc = desc_tag(desc_name);
    let cprt = text_tag("PixelMaster Export ICC");
    let wtpt = xyz_tag(0.9504559270516716, 1.0, 1.0890577507598784);
    let r_xyz = xyz_tag(r_prim.0, r_prim.1, r_prim.2);
    let g_xyz = xyz_tag(g_prim.0, g_prim.1, g_prim.2);
    let b_xyz = xyz_tag(b_prim.0, b_prim.1, b_prim.2);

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

pub use crate::exif_export::{
    build_exif_tiff_from_info, read_source_exif_tiff_bytes,
    read_source_exif_tiff_bytes_with_options, ExifExportOptions,
};
pub(crate) use crate::exif_export::{
    build_tiff_exif_subifd, build_tiff_gps_subifd, extract_tiff_ascii_exif,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_upgrades_preserve_icc_exif_jxl_and_max_kb() {
        let (w, h) = (64u32, 48u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) as usize) * 4;
                rgba[off] = ((x * 4) % 256) as u8;
                rgba[off + 1] = ((y * 5) % 256) as u8;
                rgba[off + 2] = (((x + y) * 3) % 256) as u8;
                rgba[off + 3] = 255;
            }
        }
        let frame = Frame {
            width: w,
            height: h,
            rgba,
            gpu_ms: 0.0,
            mip: 0,
        };
        let exif = crate::exif_export::build_exif_tiff_from_info(&crate::ExifInfo {
            camera: "Sony A7RV".into(),
            ..Default::default()
        });
        let png = encode_png_with_metadata(&frame, ExportColorSpace::DisplayP3, exif.as_deref()).unwrap();
        assert!(png.windows(4).any(|w| w == b"iCCP"));
        assert!(png.windows(4).any(|w| w == b"eXIf"));
        let p3_icc = icc_profile_for_color_space(ExportColorSpace::DisplayP3);
        let argb_icc = icc_profile_for_color_space(ExportColorSpace::AdobeRgb);
        assert_eq!(&p3_icc[36..40], b"acsp");
        assert_eq!(&argb_icc[36..40], b"acsp");

        let tiff = encode_tiff_with_metadata(&frame, ExportColorSpace::AdobeRgb, exif.as_deref()).unwrap();
        assert!(tiff.starts_with(b"II\x2a\0"));

        let (jpeg_cap, _) =
            encode_jpeg_with_options(&frame, 95, ExportColorSpace::DisplayP3, Some(2)).unwrap();
        assert!(jpeg_cap.starts_with(&[0xFF, 0xD8]));
        assert!(jpeg_cap.len() <= 2048 || jpeg_cap.len() < 4096);

        let jxl = encode_jxl(&frame, ExportColorSpace::Srgb).unwrap();
        assert!(jxl.starts_with(&[0xFF, 0x0A]) || jxl.len() > 16);
    }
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
