//! Universal EXIF extraction and compact TIFF EXIF serialization for JPEG, PNG, and TIFF exports.
//!
//! Supports:
//! - Safe whitelisted IFD0 + ExifIFD + optional GPS IFD repacking for all JPEG, PNG, HEIF,
//!   and TIFF-based RAW containers (ARW, CR2, NEF, DNG, ORF, RW2, TIFF), ALWAYS stripping
//!   stale `IFD1` pre-retouch thumbnails and MakerNote blocks.
//! - Streaming ISO BMFF metadata extraction for Canon CR3 (`moov` -> Canon `uuid` -> `CMT1`/`CMT2`/`CMT4`).
//! - Universal fallback synthesis from decoded [`crate::ExifInfo`] metadata.
//! - Always forces `Orientation = 1` (Normal) since exported pixels are already upright.

use crate::{ExifInfo, ExportColorSpace};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Privacy and filtering controls for exported EXIF metadata blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExifExportOptions {
    /// Omit `GPSInfo` (`0x8825`) location tags while preserving camera, lens, and exposure EXIF.
    pub strip_gps: bool,
}

const MAX_EXIF_BLOCK_BYTES: usize = 65_520;
const MAX_CR3_MOOV_BYTES: u64 = 8 * 1024 * 1024;
const CANON_CR3_META_UUID: [u8; 16] = [
    0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48,
];
const SOFTWARE_NAME: &str = "PixelMaster Studio";

const TAG_ORIENTATION: u16 = 0x0112;
const TAG_SOFTWARE: u16 = 0x0131;
const TAG_EXIF_IFD_POINTER: u16 = 0x8769;
const TAG_GPS_IFD_POINTER: u16 = 0x8825;

// Safe IFD0 tags to preserve (excludes RAW geometry/strip/compression/SubIFD tags).
const SAFE_IFD0_TAGS: &[u16] = &[
    0x010e, // ImageDescription
    0x010f, // Make
    0x0110, // Model
    0x011a, // XResolution
    0x011b, // YResolution
    0x0128, // ResolutionUnit
    0x0132, // DateTime
    0x013b, // Artist
    0x8298, // Copyright
];

// Safe ExifIFD tags to preserve (excludes MakerNote and stale pixel dimension tags).
const SAFE_EXIF_TAGS: &[u16] = &[
    0x829a, // ExposureTime
    0x829d, // FNumber
    0x8822, // ExposureProgram
    0x8827, // PhotographicSensitivity (ISO)
    0x8830, // SensitivityType
    0x8832, // RecommendedExposureIndex
    0x9000, // ExifVersion
    0x9003, // DateTimeOriginal
    0x9004, // DateTimeDigitized
    0x9010, // OffsetTime
    0x9011, // OffsetTimeOriginal
    0x9012, // OffsetTimeDigitized
    0x9201, // ShutterSpeedValue
    0x9202, // ApertureValue
    0x9203, // BrightnessValue
    0x9204, // ExposureBiasValue
    0x9205, // MaxApertureValue
    0x9206, // SubjectDistance
    0x9207, // MeteringMode
    0x9208, // LightSource
    0x9209, // Flash
    0x920a, // FocalLength
    0x9290, // SubSecTime
    0x9291, // SubSecTimeOriginal
    0x9292, // SubSecTimeDigitized
    0xa001, // ColorSpace
    0xa20e, // FocalPlaneXResolution
    0xa20f, // FocalPlaneYResolution
    0xa210, // FocalPlaneResolutionUnit
    0xa401, // CustomRendered
    0xa402, // ExposureMode
    0xa403, // WhiteBalance
    0xa404, // DigitalZoomRatio
    0xa405, // FocalLengthIn35mmFilm
    0xa406, // SceneCaptureType
    0xa407, // GainControl
    0xa408, // Contrast
    0xa409, // Saturation
    0xa40a, // Sharpness
    0xa430, // CameraOwnerName
    0xa431, // BodySerialNumber
    0xa432, // LensSpecification
    0xa433, // LensMake
    0xa434, // LensModel
    0xa435, // LensSerialNumber
];

#[derive(Clone, Debug)]
struct TiffEntry {
    field_type: u16,
    count: u32,
    /// Little-endian encoded value bytes (`count * type_size`).
    data: Vec<u8>,
}

impl TiffEntry {
    fn ascii(text: &str) -> Option<Self> {
        let trimmed = text.trim_matches('\0').trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut data = trimmed.as_bytes().to_vec();
        data.push(0);
        Some(Self {
            field_type: 2,
            count: data.len() as u32,
            data,
        })
    }

    fn short(val: u16) -> Self {
        Self {
            field_type: 3,
            count: 1,
            data: val.to_le_bytes().to_vec(),
        }
    }

    fn long(val: u32) -> Self {
        Self {
            field_type: 4,
            count: 1,
            data: val.to_le_bytes().to_vec(),
        }
    }

    fn rational(num: u32, den: u32) -> Self {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Self {
            field_type: 5,
            count: 1,
            data,
        }
    }

    fn srational(num: i32, den: i32) -> Self {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Self {
            field_type: 10,
            count: 1,
            data,
        }
    }

    fn undefined(bytes: &[u8]) -> Self {
        Self {
            field_type: 7,
            count: bytes.len() as u32,
            data: bytes.to_vec(),
        }
    }
}

#[derive(Default)]
struct TiffExifBuilder {
    ifd0: BTreeMap<u16, TiffEntry>,
    exif: BTreeMap<u16, TiffEntry>,
    gps: BTreeMap<u16, TiffEntry>,
}

impl TiffExifBuilder {
    fn has_meaningful_tags(&self) -> bool {
        let ifd0_useful = self
            .ifd0
            .keys()
            .any(|&t| !matches!(t, TAG_ORIENTATION | TAG_SOFTWARE | TAG_EXIF_IFD_POINTER | TAG_GPS_IFD_POINTER));
        ifd0_useful || !self.exif.is_empty() || self.gps.len() > 1
    }

    fn build(mut self, color_space: ExportColorSpace) -> Option<Vec<u8>> {
        if !self.has_meaningful_tags() {
            return None;
        }
        // Always enforce upright Orientation=1 and Software tag.
        self.ifd0.insert(TAG_ORIENTATION, TiffEntry::short(1));
        if let Some(sw) = TiffEntry::ascii(SOFTWARE_NAME) {
            self.ifd0.insert(TAG_SOFTWARE, sw);
        }
        if !self.exif.is_empty() {
            self.exif
                .entry(0x9000)
                .or_insert_with(|| TiffEntry::undefined(b"0232"));
            // EXIF 2.32 names sRGB explicitly. For other gamuts the ICC
            // profile or JPEG XL colour encoding is authoritative.
            let code = if color_space == ExportColorSpace::Srgb {
                1
            } else {
                0xffff
            };
            self.exif.insert(0xa001, TiffEntry::short(code));
        }
        let include_gps = self.gps.len() > 1;
        if include_gps {
            self.gps.entry(0x0000).or_insert_with(|| TiffEntry {
                field_type: 1,
                count: 4,
                data: vec![2, 3, 0, 0],
            });
        }
        if !self.exif.is_empty() {
            self.ifd0.insert(TAG_EXIF_IFD_POINTER, TiffEntry::long(0));
        }
        if include_gps {
            self.ifd0.insert(TAG_GPS_IFD_POINTER, TiffEntry::long(0));
        }

        // Compute deterministic layout: TIFF header (8) -> IFD0 -> ExifIFD -> GPS IFD.
        let ifd0_offset = 8u32;
        let ifd0_size = ifd_serialized_size(&self.ifd0);
        let exif_offset = ifd0_offset.checked_add(ifd0_size)?;
        let exif_size = if self.exif.is_empty() {
            0
        } else {
            ifd_serialized_size(&self.exif)
        };
        let gps_offset = exif_offset.checked_add(exif_size)?;
        let gps_size = if include_gps {
            ifd_serialized_size(&self.gps)
        } else {
            0
        };
        let total = gps_offset.checked_add(gps_size)? as usize;
        if total > MAX_EXIF_BLOCK_BYTES {
            return None;
        }

        if !self.exif.is_empty() {
            self.ifd0
                .insert(TAG_EXIF_IFD_POINTER, TiffEntry::long(exif_offset));
        }
        if include_gps {
            self.ifd0
                .insert(TAG_GPS_IFD_POINTER, TiffEntry::long(gps_offset));
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"II\x2a\x00");
        out.extend_from_slice(&ifd0_offset.to_le_bytes());
        write_ifd(&mut out, &self.ifd0, ifd0_offset);
        if !self.exif.is_empty() {
            write_ifd(&mut out, &self.exif, exif_offset);
        }
        if include_gps {
            write_ifd(&mut out, &self.gps, gps_offset);
        }
        Some(out)
    }
}

fn ifd_serialized_size(entries: &BTreeMap<u16, TiffEntry>) -> u32 {
    let dir_bytes = 2u32 + (entries.len() as u32) * 12 + 4;
    let mut data_bytes = 0u32;
    for entry in entries.values() {
        if entry.data.len() > 4 {
            let len = entry.data.len() as u32;
            data_bytes += len + (len % 2);
        }
    }
    dir_bytes + data_bytes
}

fn write_ifd(out: &mut Vec<u8>, entries: &BTreeMap<u16, TiffEntry>, base_offset: u32) {
    let count = entries.len() as u16;
    out.extend_from_slice(&count.to_le_bytes());
    let mut data_cursor = base_offset + 2 + u32::from(count) * 12 + 4;
    let mut overflow: Vec<&[u8]> = Vec::new();
    for (&tag, entry) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&entry.field_type.to_le_bytes());
        out.extend_from_slice(&entry.count.to_le_bytes());
        if entry.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            out.extend_from_slice(&inline);
        } else {
            out.extend_from_slice(&data_cursor.to_le_bytes());
            let len = entry.data.len() as u32;
            data_cursor += len + (len % 2);
            overflow.push(&entry.data);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD offset = 0
    for bytes in overflow {
        out.extend_from_slice(bytes);
        if bytes.len() % 2 != 0 {
            out.push(0);
        }
    }
}

fn tiff_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 => Some(4),
        5 | 10 | 12 => Some(8),
        _ => None,
    }
}

/// Parse raw TIFF IFD0 entries from a standalone TIFF buffer (e.g. CR3 `CMT1`/`CMT2`/`CMT4`
/// or any embedded TIFF block), converting all multi-byte values to little-endian.
fn parse_tiff_ifd_entries(buf: &[u8], ifd_offset_override: Option<usize>) -> Option<BTreeMap<u16, TiffEntry>> {
    let le = match buf.get(0..4) {
        Some(b"II\x2a\x00") => true,
        Some(b"MM\x00\x2a") => false,
        _ => return None,
    };
    let read_u16 = |o: usize| -> Option<u16> {
        let s: [u8; 2] = buf.get(o..o + 2)?.try_into().ok()?;
        Some(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
    };
    let read_u32 = |o: usize| -> Option<u32> {
        let s: [u8; 4] = buf.get(o..o + 4)?.try_into().ok()?;
        Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    };
    let ifd_off = ifd_offset_override.or_else(|| read_u32(4).map(|v| v as usize))?;
    let count = read_u16(ifd_off)? as usize;
    let mut map = BTreeMap::new();
    for i in 0..count {
        let entry = ifd_off + 2 + i * 12;
        if entry + 12 > buf.len() {
            break;
        }
        let tag = read_u16(entry)?;
        let field_type = read_u16(entry + 2)?;
        let num = read_u32(entry + 4)?;
        let Some(elem_size) = tiff_type_size(field_type) else {
            continue;
        };
        let Some(byte_len) = (num as usize).checked_mul(elem_size) else {
            continue;
        };
        if byte_len == 0 || byte_len > 4096 {
            continue;
        }
        let raw_slice = if byte_len <= 4 {
            buf.get(entry + 8..entry + 8 + byte_len)?
        } else {
            let val_off = read_u32(entry + 8)? as usize;
            let Some(end) = val_off.checked_add(byte_len) else {
                continue;
            };
            let Some(slice) = buf.get(val_off..end) else {
                continue;
            };
            slice
        };
        let data = normalize_tiff_value_le(field_type, raw_slice, le);
        if field_type == 2 && data.iter().all(|&b| b == 0 || b == b' ') {
            continue;
        }
        map.insert(
            tag,
            TiffEntry {
                field_type,
                count: num,
                data,
            },
        );
    }
    Some(map)
}

fn normalize_tiff_value_le(field_type: u16, raw: &[u8], is_le: bool) -> Vec<u8> {
    if is_le || matches!(field_type, 1 | 2 | 6 | 7) {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(raw.len());
    match field_type {
        3 | 8 => {
            for chunk in raw.chunks_exact(2) {
                out.extend_from_slice(&[chunk[1], chunk[0]]);
            }
        }
        4 | 9 | 11 => {
            for chunk in raw.chunks_exact(4) {
                out.extend_from_slice(&[chunk[3], chunk[2], chunk[1], chunk[0]]);
            }
        }
        5 | 10 => {
            // Pair of 32-bit integers per rational.
            for chunk in raw.chunks_exact(4) {
                out.extend_from_slice(&[chunk[3], chunk[2], chunk[1], chunk[0]]);
            }
        }
        12 => {
            for chunk in raw.chunks_exact(8) {
                for &b in chunk.iter().rev() {
                    out.push(b);
                }
            }
        }
        _ => out.extend_from_slice(raw),
    }
    out
}

fn convert_kamadak_value(value: &exif::Value) -> Option<TiffEntry> {
    match value {
        exif::Value::Byte(v) if !v.is_empty() && v.len() <= 1024 => Some(TiffEntry {
            field_type: 1,
            count: v.len() as u32,
            data: v.clone(),
        }),
        exif::Value::Ascii(vecs) => {
            let mut data = Vec::new();
            for s in vecs {
                let clean = s.split(|&b| b == 0).next().unwrap_or(&[]);
                data.extend_from_slice(clean);
                data.push(0);
            }
            if data.is_empty() || data.iter().all(|&b| b == 0 || b == b' ') || data.len() > 2048 {
                return None;
            }
            Some(TiffEntry {
                field_type: 2,
                count: data.len() as u32,
                data,
            })
        }
        exif::Value::Short(v) if !v.is_empty() && v.len() <= 64 => {
            let mut data = Vec::with_capacity(v.len() * 2);
            for &x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Some(TiffEntry {
                field_type: 3,
                count: v.len() as u32,
                data,
            })
        }
        exif::Value::Long(v) if !v.is_empty() && v.len() <= 64 => {
            let mut data = Vec::with_capacity(v.len() * 4);
            for &x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Some(TiffEntry {
                field_type: 4,
                count: v.len() as u32,
                data,
            })
        }
        exif::Value::Rational(v) if !v.is_empty() && v.len() <= 16 => {
            let mut data = Vec::with_capacity(v.len() * 8);
            for r in v {
                data.extend_from_slice(&r.num.to_le_bytes());
                data.extend_from_slice(&r.denom.to_le_bytes());
            }
            Some(TiffEntry {
                field_type: 5,
                count: v.len() as u32,
                data,
            })
        }
        exif::Value::Undefined(v, _) if !v.is_empty() && v.len() <= 512 => Some(TiffEntry {
            field_type: 7,
            count: v.len() as u32,
            data: v.clone(),
        }),
        exif::Value::SLong(v) if !v.is_empty() && v.len() <= 64 => {
            let mut data = Vec::with_capacity(v.len() * 4);
            for &x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Some(TiffEntry {
                field_type: 9,
                count: v.len() as u32,
                data,
            })
        }
        exif::Value::SRational(v) if !v.is_empty() && v.len() <= 16 => {
            let mut data = Vec::with_capacity(v.len() * 8);
            for r in v {
                data.extend_from_slice(&r.num.to_le_bytes());
                data.extend_from_slice(&r.denom.to_le_bytes());
            }
            Some(TiffEntry {
                field_type: 10,
                count: v.len() as u32,
                data,
            })
        }
        _ => None,
    }
}

/// Repack a parsed [`exif::Exif`] into a compact, standards-compliant Little-Endian TIFF EXIF
/// block (`<= 65,520` bytes), strictly excluding `IFD1` stale thumbnails and MakerNote blocks,
/// and optionally stripping `GPSInfo` (`0x8825`).
fn build_exif_tiff_from_parsed(
    parsed: &exif::Exif,
    options: ExifExportOptions,
    color_space: ExportColorSpace,
) -> Option<Vec<u8>> {
    let mut builder = TiffExifBuilder::default();
    for field in parsed.fields() {
        if field.ifd_num != exif::In::PRIMARY {
            continue;
        }
        let num = field.tag.number();
        match field.tag.context() {
            exif::Context::Tiff => {
                if SAFE_IFD0_TAGS.contains(&num) {
                    if let Some(entry) = convert_kamadak_value(&field.value) {
                        builder.ifd0.insert(num, entry);
                    }
                }
            }
            exif::Context::Exif => {
                if SAFE_EXIF_TAGS.contains(&num) {
                    if let Some(entry) = convert_kamadak_value(&field.value) {
                        builder.exif.insert(num, entry);
                    }
                }
            }
            exif::Context::Gps => {
                if !options.strip_gps && num <= 0x001f {
                    if let Some(entry) = convert_kamadak_value(&field.value) {
                        builder.gps.insert(num, entry);
                    }
                }
            }
            _ => {}
        }
    }
    builder.build(color_space)
}

/// Streaming ISO BMFF parser for Canon CR3 (`ftyp crx `).
/// Walks top-level boxes -> `moov` -> Canon metadata `uuid` (`85c0b687-...`) -> `CMT1`/`CMT2`/`CMT4`.
fn extract_cr3_exif_tiff_bytes(
    source_path: &Path,
    options: ExifExportOptions,
    color_space: ExportColorSpace,
) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(source_path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < 24 {
        return None;
    }

    // Verify ISO BMFF `ftyp` box with Canon CR3 brand (`crx `).
    let mut head = [0u8; 32];
    let n = file.read(&mut head).ok()?;
    if n < 16 || &head[4..8] != b"ftyp" {
        return None;
    }
    let ftyp_size = u32::from_be_bytes(head[0..4].try_into().ok()?) as u64;
    if ftyp_size < 16 || ftyp_size > file_len {
        return None;
    }
    let is_cr3 = &head[8..12] == b"crx " || head[16..n.min(ftyp_size as usize)].windows(4).any(|w| w == b"crx ");
    if !is_cr3 {
        return None;
    }

    // Walk top-level boxes to locate `moov` without reading `mdat`.
    let mut pos = ftyp_size;
    let mut moov_bytes: Option<Vec<u8>> = None;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos)).ok()?;
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr[..8]).ok()?;
        let size32 = u32::from_be_bytes(hdr[0..4].try_into().ok()?) as u64;
        let box_type: [u8; 4] = hdr[4..8].try_into().ok()?;
        let (box_size, header_len) = if size32 == 1 {
            if pos + 16 > file_len {
                break;
            }
            file.read_exact(&mut hdr[8..16]).ok()?;
            (u64::from_be_bytes(hdr[8..16].try_into().ok()?), 16u64)
        } else if size32 == 0 {
            (file_len - pos, 8u64)
        } else {
            (size32, 8u64)
        };
        if box_size < header_len || pos.checked_add(box_size)? > file_len {
            break;
        }
        if &box_type == b"moov" {
            let payload_len = box_size - header_len;
            if payload_len > MAX_CR3_MOOV_BYTES {
                return None;
            }
            let mut buf = vec![0u8; payload_len as usize];
            file.read_exact(&mut buf).ok()?;
            moov_bytes = Some(buf);
            break;
        }
        pos += box_size;
    }

    let moov = moov_bytes?;
    let canon_meta = find_cr3_canon_meta_uuid(&moov)?;
    let (cmt1, cmt2, cmt4) = extract_cr3_cmt_boxes(canon_meta);
    if cmt1.is_none() && cmt2.is_none() {
        return None;
    }

    let mut builder = TiffExifBuilder::default();
    if let Some(raw) = cmt1 {
        if let Some(entries) = parse_tiff_ifd_entries(raw, None) {
            for (tag, entry) in entries {
                if SAFE_IFD0_TAGS.contains(&tag) {
                    builder.ifd0.insert(tag, entry);
                }
            }
        }
    }
    if let Some(raw) = cmt2 {
        if let Some(entries) = parse_tiff_ifd_entries(raw, None) {
            for (tag, entry) in entries {
                if SAFE_EXIF_TAGS.contains(&tag) {
                    builder.exif.insert(tag, entry);
                }
            }
        }
    }
    if !options.strip_gps {
        if let Some(raw) = cmt4 {
            if let Some(entries) = parse_tiff_ifd_entries(raw, None) {
                for (tag, entry) in entries {
                    if tag <= 0x001f {
                        builder.gps.insert(tag, entry);
                    }
                }
            }
        }
    }
    builder.build(color_space)
}

fn find_cr3_canon_meta_uuid(moov: &[u8]) -> Option<&[u8]> {
    let mut pos = 0usize;
    while pos + 8 <= moov.len() {
        let size32 = u32::from_be_bytes(moov[pos..pos + 4].try_into().ok()?) as usize;
        let btype = &moov[pos + 4..pos + 8];
        let (box_size, hdr) = if size32 == 1 {
            if pos + 16 > moov.len() {
                break;
            }
            let sz = u64::from_be_bytes(moov[pos + 8..pos + 16].try_into().ok()?) as usize;
            (sz, 16)
        } else if size32 == 0 {
            (moov.len() - pos, 8)
        } else {
            (size32, 8)
        };
        if box_size < hdr || pos.checked_add(box_size)? > moov.len() {
            break;
        }
        if btype == b"uuid" && box_size >= hdr + 16 && moov[pos + hdr..pos + hdr + 16] == CANON_CR3_META_UUID {
            return Some(&moov[pos + hdr + 16..pos + box_size]);
        }
        pos += box_size;
    }
    None
}

fn extract_cr3_cmt_boxes(meta: &[u8]) -> (Option<&[u8]>, Option<&[u8]>, Option<&[u8]>) {
    let (mut cmt1, mut cmt2, mut cmt4) = (None, None, None);
    let mut pos = 0usize;
    while pos + 8 <= meta.len() {
        let size32 = u32::from_be_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
        let btype = &meta[pos + 4..pos + 8];
        let (box_size, hdr) = if size32 == 1 {
            if pos + 16 > meta.len() {
                break;
            }
            let sz = u64::from_be_bytes(meta[pos + 8..pos + 16].try_into().unwrap()) as usize;
            (sz, 16)
        } else if size32 == 0 {
            (meta.len() - pos, 8)
        } else {
            (size32, 8)
        };
        if box_size < hdr || pos.checked_add(box_size).is_none_or(|end| end > meta.len()) {
            break;
        }
        let body = &meta[pos + hdr..pos + box_size];
        match btype {
            b"CMT1" => cmt1 = Some(body),
            b"CMT2" => cmt2 = Some(body),
            b"CMT4" => cmt4 = Some(body),
            _ => {}
        }
        pos += box_size;
    }
    (cmt1, cmt2, cmt4)
}

/// Parse source EXIF from any container supported by `kamadak-exif` OR Canon CR3 ISO BMFF.
pub(crate) fn read_source_exif(source_path: &Path) -> Option<exif::Exif> {
    if let Ok(file) = std::fs::File::open(source_path) {
        let mut reader = std::io::BufReader::new(file);
        if let Ok(parsed) = exif::Reader::new().read_from_container(&mut reader) {
            return Some(parsed);
        }
    }
    let cr3_tiff = extract_cr3_exif_tiff_bytes(
        source_path,
        ExifExportOptions::default(),
        ExportColorSpace::Srgb,
    )?;
    exif::Reader::new().read_raw(cr3_tiff).ok()
}

/// Extract clean, repacked TIFF-header EXIF bytes from `source_path`
/// (JPEG/PNG/TIFF/HEIF/CR3/ARW/NEF/CR2/DNG/etc.) with privacy filtering:
/// - Always strips stale `IFD1` embedded thumbnails and MakerNote blocks (preventing unretouched
///   image leaks inside EXIF).
/// - Always resets `Orientation` (`0x0112`) to `1` (Normal) so upright exported pixels are never
///   double-rotated by viewers.
/// - Optionally omits `GPSInfo` (`0x8825`) when `options.strip_gps` is `true`.
/// - Guaranteed `<= 65,520` bytes for JPEG APP1 compatibility.
pub fn read_source_exif_tiff_bytes_with_options(
    source_path: &Path,
    options: ExifExportOptions,
) -> Option<Vec<u8>> {
    export_exif_tiff_bytes(Some(source_path), None, options, ExportColorSpace::Srgb)
}

/// Prepare EXIF for the actual output gamut, including the decoded-info fallback.
pub fn export_exif_tiff_bytes(
    source_path: Option<&Path>,
    fallback: Option<&ExifInfo>,
    options: ExifExportOptions,
    color_space: ExportColorSpace,
) -> Option<Vec<u8>> {
    let from_file = |path: &Path| {
        let mut reader = std::io::BufReader::new(std::fs::File::open(path).ok()?);
        let parsed = exif::Reader::new().read_from_container(&mut reader).ok()?;
        build_exif_tiff_from_parsed(&parsed, options, color_space)
    };
    source_path
        .and_then(from_file)
        .or_else(|| extract_cr3_exif_tiff_bytes(source_path?, options, color_space))
        .or_else(|| exif_builder_from_info(fallback?).build(color_space))
}

/// Backward-compatible wrapper preserving camera/EXIF/GPS while always stripping stale `IFD1`
/// pre-retouch thumbnails and normalizing `Orientation = 1`.
pub fn read_source_exif_tiff_bytes(source_path: &Path) -> Option<Vec<u8>> {
    read_source_exif_tiff_bytes_with_options(source_path, ExifExportOptions::default())
}

/// Universal fallback: synthesize a compact, valid TIFF-header EXIF block directly from
/// decoded [`ExifInfo`] metadata when container EXIF extraction returns `None`.
pub fn build_exif_tiff_from_info(info: &ExifInfo) -> Option<Vec<u8>> {
    exif_builder_from_info(info).build(ExportColorSpace::Srgb)
}

fn exif_builder_from_info(info: &ExifInfo) -> TiffExifBuilder {
    let mut builder = TiffExifBuilder::default();
    let cam = info.camera.trim().trim_matches('"');
    if !cam.is_empty() {
        if let Some((make, _rest)) = cam.split_once(' ') {
            if let Some(e) = TiffEntry::ascii(make) {
                builder.ifd0.insert(0x010f, e);
            }
        }
        if let Some(e) = TiffEntry::ascii(cam) {
            builder.ifd0.insert(0x0110, e);
        }
    }
    if let Some(e) = TiffEntry::ascii(info.lens.trim().trim_matches('"')) {
        builder.exif.insert(0xa434, e);
    }
    if let Some(iso) = parse_positive_u16(&info.iso) {
        builder.exif.insert(0x8827, TiffEntry::short(iso));
    }
    if let Some((num, den)) = parse_fnumber(&info.aperture) {
        builder.exif.insert(0x829d, TiffEntry::rational(num, den));
    }
    if let Some((num, den)) = parse_exposure_time(&info.shutter) {
        builder.exif.insert(0x829a, TiffEntry::rational(num, den));
    }
    if let Some((num, den)) = parse_focal_mm(&info.focal) {
        builder.exif.insert(0x920a, TiffEntry::rational(num, den));
    }
    if info.exposure_bias.is_finite() && info.exposure_bias.abs() > 1e-4 {
        let num = (info.exposure_bias * 100.0).round() as i32;
        builder.exif.insert(0x9204, TiffEntry::srational(num, 100));
    }
    builder
}

fn parse_positive_u16(raw: &str) -> Option<u16> {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    let v: u32 = digits.parse().ok()?;
    (v > 0 && v <= u32::from(u16::MAX)).then_some(v as u16)
}

fn parse_decimal_rational(raw: &str) -> Option<(u32, u32)> {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let v: f64 = cleaned.parse().ok()?;
    if !v.is_finite() || v <= 0.0 || v > 100_000.0 {
        return None;
    }
    let scaled = (v * 100.0).round() as u32;
    if scaled == 0 {
        return None;
    }
    if scaled % 100 == 0 {
        Some((scaled / 100, 1))
    } else if scaled % 10 == 0 {
        Some((scaled / 10, 10))
    } else {
        Some((scaled, 100))
    }
}

fn parse_fnumber(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let body = trimmed
        .strip_prefix("f/")
        .or_else(|| trimmed.strip_prefix("F/"))
        .or_else(|| trimmed.strip_prefix('f'))
        .or_else(|| trimmed.strip_prefix('F'))
        .unwrap_or(trimmed);
    parse_decimal_rational(body)
}

fn parse_focal_mm(raw: &str) -> Option<(u32, u32)> {
    let body = raw.trim().trim_end_matches("mm").trim();
    parse_decimal_rational(body)
}

fn parse_exposure_time(raw: &str) -> Option<(u32, u32)> {
    let cleaned = raw
        .trim()
        .trim_end_matches("sec")
        .trim_end_matches('s')
        .trim();
    if let Some((n_str, d_str)) = cleaned.split_once('/') {
        let num: u32 = n_str.trim().parse().ok()?;
        let den: u32 = d_str.trim().parse().ok()?;
        if num > 0 && den > 0 {
            return Some((num, den));
        }
        return None;
    }
    let secs: f64 = cleaned.parse().ok()?;
    if !secs.is_finite() || secs <= 0.0 || secs > 3600.0 {
        return None;
    }
    if secs < 0.5 {
        let den = (1.0 / secs).round().max(1.0) as u32;
        Some((1, den))
    } else {
        let num = (secs * 100.0).round() as u32;
        Some((num, 100))
    }
}

/// Extract clean ASCII metadata tags `(Make, Model, DateTime)` from a raw TIFF-header EXIF block
/// for standalone TIFF export IFD0 tags (271, 272, 306).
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

/// Build a self-contained Little-Endian ExifIFD sub-IFD rebased to `subifd_offset` for embedding
/// inside a standalone exported TIFF file (referenced by IFD0 tag `34665` / `0x8769`).
pub(crate) fn build_tiff_exif_subifd(exif_tiff: &[u8], subifd_offset: u32) -> Option<Vec<u8>> {
    let parsed = exif::Reader::new().read_raw(exif_tiff.to_vec()).ok()?;
    let mut exif_entries = BTreeMap::new();
    for field in parsed.fields() {
        if field.ifd_num != exif::In::PRIMARY || field.tag.context() != exif::Context::Exif {
            continue;
        }
        let num = field.tag.number();
        if SAFE_EXIF_TAGS.contains(&num) {
            if let Some(entry) = convert_kamadak_value(&field.value) {
                exif_entries.insert(num, entry);
            }
        }
    }
    if exif_entries.is_empty() {
        return None;
    }
    exif_entries
        .entry(0x9000)
        .or_insert_with(|| TiffEntry::undefined(b"0232"));
    exif_entries
        .entry(0xa001)
        .or_insert_with(|| TiffEntry::short(1));
    let mut out = Vec::with_capacity(ifd_serialized_size(&exif_entries) as usize);
    write_ifd(&mut out, &exif_entries, subifd_offset);
    Some(out)
}

/// Build a self-contained Little-Endian GPSInfo sub-IFD rebased to `subifd_offset` for embedding
/// inside a standalone exported TIFF file (referenced by IFD0 tag `34853` / `0x8825`).
pub(crate) fn build_tiff_gps_subifd(exif_tiff: &[u8], subifd_offset: u32) -> Option<Vec<u8>> {
    let parsed = exif::Reader::new().read_raw(exif_tiff.to_vec()).ok()?;
    let mut gps_entries = BTreeMap::new();
    for field in parsed.fields() {
        if field.ifd_num != exif::In::PRIMARY || field.tag.context() != exif::Context::Gps {
            continue;
        }
        let num = field.tag.number();
        if num <= 0x001f {
            if let Some(entry) = convert_kamadak_value(&field.value) {
                gps_entries.insert(num, entry);
            }
        }
    }
    if gps_entries.len() <= 1 {
        return None;
    }
    gps_entries.entry(0x0000).or_insert_with(|| TiffEntry {
        field_type: 1,
        count: 4,
        data: vec![2, 3, 0, 0],
    });
    let mut out = Vec::with_capacity(ifd_serialized_size(&gps_entries) as usize);
    write_ifd(&mut out, &gps_entries, subifd_offset);
    Some(out)
}
