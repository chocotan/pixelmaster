//! Manufacturer-embedded RAW optical metadata parsers & evaluators:
//! - Sony ARW TIFF/IFD optical tables (`0x7031..0x7037`) + darktable 5.6.1 math
//! - Adobe DNG OpcodeList1/2/3 (`WarpRectilinear`, `FixVignetteRadial`)

use crate::optical::meta::{
    DngEmbeddedCorrection, DngVignetteRadial, DngWarpRectilinear, SonyEmbeddedCorrection,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const TIFF_MAGIC: u16 = 42;
const TAG_SUB_IFD: u16 = 0x014A;
const TAG_SONY_VIG_MODE: u16 = 0x7031;
const TAG_SONY_VIG_PARAMS: u16 = 0x7032;
const TAG_SONY_CA_MODE: u16 = 0x7034;
const TAG_SONY_CA_PARAMS: u16 = 0x7035;
const TAG_SONY_DIST_MODE: u16 = 0x7036;
const TAG_SONY_DIST_PARAMS: u16 = 0x7037;

const TAG_DNG_OPCODE_LIST1: u16 = 0xC740;
const TAG_DNG_OPCODE_LIST2: u16 = 0xC741;
const TAG_DNG_OPCODE_LIST3: u16 = 0xC74E;

const TIFF_TYPE_BYTE: u16 = 1;
const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
const TIFF_TYPE_UNDEFINED: u16 = 7;
const TIFF_TYPE_SSHORT: u16 = 8;
const TIFF_TYPE_IFD: u16 = 13;

const MAX_IFDS_VISITED: usize = 32;
const MAX_IFD_ENTRIES: usize = 1024;
const MAX_SUB_IFDS_PER_TAG: usize = 16;
const MAX_SONY_KNOT_VALUES: usize = 128;
const MAX_DNG_OPCODE_LIST_BYTES: usize = 4 * 1024 * 1024;
const MAX_DNG_OPCODE_COUNT: usize = 256;

const DNG_OPCODE_WARP_RECTILINEAR: u32 = 1;
const DNG_OPCODE_FIX_VIGNETTE_RADIAL: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    #[inline]
    fn u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    #[inline]
    fn i16(self, bytes: [u8; 2]) -> i16 {
        match self {
            Self::Little => i16::from_le_bytes(bytes),
            Self::Big => i16::from_be_bytes(bytes),
        }
    }

    #[inline]
    fn u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct IfdEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    raw_value: [u8; 4],
}

struct TiffReader<R: Read + Seek> {
    reader: R,
    file_len: u64,
    endian: Endian,
    ifd0_offset: u64,
}

impl<R: Read + Seek> TiffReader<R> {
    fn open(mut reader: R) -> Option<Self> {
        let file_len = reader.seek(SeekFrom::End(0)).ok()?;
        if file_len < 16 {
            return None;
        }
        reader.seek(SeekFrom::Start(0)).ok()?;
        let mut header = [0u8; 8];
        reader.read_exact(&mut header).ok()?;
        let endian = match &header[0..2] {
            b"II" => Endian::Little,
            b"MM" => Endian::Big,
            _ => return None,
        };
        let magic = endian.u16([header[2], header[3]]);
        if magic != TIFF_MAGIC {
            return None;
        }
        let ifd0_offset = endian.u32([header[4], header[5], header[6], header[7]]) as u64;
        if ifd0_offset < 8 || ifd0_offset >= file_len {
            return None;
        }
        Some(Self {
            reader,
            file_len,
            endian,
            ifd0_offset,
        })
    }

    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Option<()> {
        let end = offset.checked_add(buf.len() as u64)?;
        if end > self.file_len {
            return None;
        }
        self.reader.seek(SeekFrom::Start(offset)).ok()?;
        self.reader.read_exact(buf).ok()?;
        Some(())
    }

    fn read_ifd_entries(&mut self, offset: u64) -> Option<Vec<IfdEntry>> {
        let mut count_bytes = [0u8; 2];
        self.read_exact_at(offset, &mut count_bytes)?;
        let count = self.endian.u16(count_bytes) as usize;
        if count == 0 || count > MAX_IFD_ENTRIES {
            return None;
        }
        let table_bytes = count.checked_mul(12)?;
        let table_off = offset.checked_add(2)?;
        let mut raw = vec![0u8; table_bytes];
        self.read_exact_at(table_off, &mut raw)?;

        let mut entries = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(12) {
            entries.push(IfdEntry {
                tag: self.endian.u16([chunk[0], chunk[1]]),
                field_type: self.endian.u16([chunk[2], chunk[3]]),
                count: self.endian.u32([chunk[4], chunk[5], chunk[6], chunk[7]]),
                raw_value: [chunk[8], chunk[9], chunk[10], chunk[11]],
            });
        }
        Some(entries)
    }

    fn read_sub_ifd_offsets(&mut self, entry: &IfdEntry) -> Vec<u64> {
        if entry.field_type != TIFF_TYPE_LONG && entry.field_type != TIFF_TYPE_IFD {
            return Vec::new();
        }
        let count = (entry.count as usize).min(MAX_SUB_IFDS_PER_TAG);
        if count == 0 {
            return Vec::new();
        }
        if count == 1 {
            let off = self.endian.u32(entry.raw_value) as u64;
            return if off >= 8 && off < self.file_len {
                vec![off]
            } else {
                Vec::new()
            };
        }
        let data_off = self.endian.u32(entry.raw_value) as u64;
        let Some(byte_len) = count.checked_mul(4) else {
            return Vec::new();
        };
        let mut raw = vec![0u8; byte_len];
        if self.read_exact_at(data_off, &mut raw).is_none() {
            return Vec::new();
        }
        raw.chunks_exact(4)
            .map(|c| self.endian.u32([c[0], c[1], c[2], c[3]]) as u64)
            .filter(|&off| off >= 8 && off < self.file_len)
            .collect()
    }

    fn read_short(&self, entry: &IfdEntry) -> Option<u16> {
        if entry.count == 0 {
            return None;
        }
        match entry.field_type {
            TIFF_TYPE_SHORT | TIFF_TYPE_SSHORT => {
                Some(self.endian.u16([entry.raw_value[0], entry.raw_value[1]]))
            }
            TIFF_TYPE_LONG => u16::try_from(self.endian.u32(entry.raw_value)).ok(),
            _ => None,
        }
    }

    fn read_sshort_array(&mut self, entry: &IfdEntry, max_len: usize) -> Option<Vec<i16>> {
        if entry.field_type != TIFF_TYPE_SSHORT && entry.field_type != TIFF_TYPE_SHORT {
            return None;
        }
        let count = entry.count as usize;
        if count == 0 || count > max_len {
            return None;
        }
        let byte_len = count.checked_mul(2)?;
        let mut raw = vec![0u8; byte_len];
        if byte_len <= 4 {
            raw.copy_from_slice(&entry.raw_value[..byte_len]);
        } else {
            let data_off = self.endian.u32(entry.raw_value) as u64;
            self.read_exact_at(data_off, &mut raw)?;
        }
        let mut vals = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(2) {
            vals.push(self.endian.i16([chunk[0], chunk[1]]));
        }
        Some(vals)
    }

    fn read_byte_blob(&mut self, entry: &IfdEntry, max_bytes: usize) -> Option<Vec<u8>> {
        if entry.field_type != TIFF_TYPE_UNDEFINED && entry.field_type != TIFF_TYPE_BYTE {
            return None;
        }
        let len = entry.count as usize;
        if len == 0 || len > max_bytes {
            return None;
        }
        let mut raw = vec![0u8; len];
        if len <= 4 {
            raw.copy_from_slice(&entry.raw_value[..len]);
        } else {
            let data_off = self.endian.u32(entry.raw_value) as u64;
            self.read_exact_at(data_off, &mut raw)?;
        }
        Some(raw)
    }
}

fn non_zero_knots(slice: &[i16]) -> Vec<i16> {
    if slice.len() >= 2 && slice.iter().any(|&v| v != 0) {
        slice.to_vec()
    } else {
        Vec::new()
    }
}

fn extract_sony_from_ifd<R: Read + Seek>(
    tiff: &mut TiffReader<R>,
    entries: &[IfdEntry],
) -> Option<SonyEmbeddedCorrection> {
    let mut vig_mode: Option<u16> = None;
    let mut ca_mode: Option<u16> = None;
    let mut dist_mode: Option<u16> = None;
    let mut vig_raw: Option<Vec<i16>> = None;
    let mut ca_raw: Option<Vec<i16>> = None;
    let mut dist_raw: Option<Vec<i16>> = None;

    for entry in entries {
        match entry.tag {
            TAG_SONY_VIG_MODE => vig_mode = tiff.read_short(entry),
            TAG_SONY_CA_MODE => ca_mode = tiff.read_short(entry),
            TAG_SONY_DIST_MODE => dist_mode = tiff.read_short(entry),
            TAG_SONY_VIG_PARAMS => vig_raw = tiff.read_sshort_array(entry, MAX_SONY_KNOT_VALUES),
            TAG_SONY_CA_PARAMS => ca_raw = tiff.read_sshort_array(entry, MAX_SONY_KNOT_VALUES),
            TAG_SONY_DIST_PARAMS => dist_raw = tiff.read_sshort_array(entry, MAX_SONY_KNOT_VALUES),
            _ => {}
        }
    }

    let mut out = SonyEmbeddedCorrection::default();

    if vig_mode != Some(511) {
        if let Some(vals) = vig_raw {
            if let Some(&n_i16) = vals.first() {
                if let Ok(n) = usize::try_from(n_i16) {
                    if n >= 2 && vals.len() >= 1 + n {
                        out.vig_knots = non_zero_knots(&vals[1..1 + n]);
                    }
                }
            }
        }
    }

    if ca_mode != Some(255) {
        if let Some(vals) = ca_raw {
            if let Some(&total_i16) = vals.first() {
                if let Ok(total) = usize::try_from(total_i16) {
                    if total >= 4 && total % 2 == 0 && vals.len() >= 1 + total {
                        let half = total / 2;
                        out.ca_r_knots = non_zero_knots(&vals[1..1 + half]);
                        out.ca_b_knots = non_zero_knots(&vals[1 + half..1 + total]);
                    }
                }
            }
        }
    }

    if dist_mode != Some(255) {
        if let Some(vals) = dist_raw {
            if let Some(&n_i16) = vals.first() {
                if let Ok(n) = usize::try_from(n_i16) {
                    if n >= 2 && vals.len() >= 1 + n {
                        out.dist_knots = non_zero_knots(&vals[1..1 + n]);
                    }
                }
            }
        }
    }

    out.has_any().then_some(out)
}

/// Lightweight read-only TIFF/IFD parser extracting Sony ARW optical correction tables.
///
/// Inspects all `0x014a` (`SubIFD`) children of `IFD0` first (where Sony writes the
/// unencrypted optical tags in ARW files such as `ILCE-7CM2`), then falls back to `IFD0`.
/// Never panics on truncated, malformed, or non-TIFF files.
pub fn parse_sony_embedded_from_file(path: &Path) -> Option<SonyEmbeddedCorrection> {
    let file = File::open(path).ok()?;
    parse_sony_embedded_from_reader(file)
}

pub fn parse_sony_embedded_from_reader<R: Read + Seek>(reader: R) -> Option<SonyEmbeddedCorrection> {
    let mut tiff = TiffReader::open(reader)?;
    let ifd0_entries = tiff.read_ifd_entries(tiff.ifd0_offset)?;

    let mut visited = HashSet::new();
    visited.insert(tiff.ifd0_offset);

    let mut sub_ifds = Vec::new();
    for entry in &ifd0_entries {
        if entry.tag == TAG_SUB_IFD {
            sub_ifds.extend(tiff.read_sub_ifd_offsets(entry));
        }
    }

    // BFS over SubIFDs (usually SubIFD[0] holds tags 0x7031..0x7037).
    let mut idx = 0;
    while idx < sub_ifds.len() && visited.len() < MAX_IFDS_VISITED {
        let off = sub_ifds[idx];
        idx += 1;
        if !visited.insert(off) {
            continue;
        }
        let Some(entries) = tiff.read_ifd_entries(off) else {
            continue;
        };
        if let Some(found) = extract_sony_from_ifd(&mut tiff, &entries) {
            return Some(found);
        }
        for entry in &entries {
            if entry.tag == TAG_SUB_IFD {
                for nested in tiff.read_sub_ifd_offsets(entry) {
                    if sub_ifds.len() < MAX_IFDS_VISITED && !visited.contains(&nested) {
                        sub_ifds.push(nested);
                    }
                }
            }
        }
    }

    // Fallback: check IFD0 directly.
    extract_sony_from_ifd(&mut tiff, &ifd0_entries)
}

/// Fallback TIFF/IFD parser for DNG `OpcodeList1/2/3` tags (`0xC740`/`0xC741`/`0xC74E`).
pub fn parse_dng_embedded_from_file(path: &Path) -> Option<DngEmbeddedCorrection> {
    let file = File::open(path).ok()?;
    let mut tiff = TiffReader::open(file)?;
    let ifd0_entries = tiff.read_ifd_entries(tiff.ifd0_offset)?;

    let mut visited = HashSet::new();
    visited.insert(tiff.ifd0_offset);

    let mut queue = Vec::new();
    for entry in &ifd0_entries {
        if entry.tag == TAG_SUB_IFD {
            queue.extend(tiff.read_sub_ifd_offsets(entry));
        }
    }

    let mut lists: [Option<Vec<u8>>; 3] = [None, None, None];
    let mut collect_from = |tiff: &mut TiffReader<File>, entries: &[IfdEntry]| {
        for entry in entries {
            let slot = match entry.tag {
                TAG_DNG_OPCODE_LIST1 => 0,
                TAG_DNG_OPCODE_LIST2 => 1,
                TAG_DNG_OPCODE_LIST3 => 2,
                _ => continue,
            };
            if lists[slot].is_none() {
                lists[slot] = tiff.read_byte_blob(entry, MAX_DNG_OPCODE_LIST_BYTES);
            }
        }
    };

    let mut idx = 0;
    while idx < queue.len() && visited.len() < MAX_IFDS_VISITED {
        let off = queue[idx];
        idx += 1;
        if !visited.insert(off) {
            continue;
        }
        let Some(entries) = tiff.read_ifd_entries(off) else {
            continue;
        };
        collect_from(&mut tiff, &entries);
        for entry in &entries {
            if entry.tag == TAG_SUB_IFD {
                for nested in tiff.read_sub_ifd_offsets(entry) {
                    if queue.len() < MAX_IFDS_VISITED && !visited.contains(&nested) {
                        queue.push(nested);
                    }
                }
            }
        }
    }
    collect_from(&mut tiff, &ifd0_entries);

    let slices: Vec<&[u8]> = lists.iter().filter_map(|v| v.as_deref()).collect();
    if slices.is_empty() {
        None
    } else {
        parse_dng_opcodes(&slices)
    }
}

#[inline]
fn read_be_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_be_f64(bytes: &[u8], off: usize) -> Option<f64> {
    let slice = bytes.get(off..off.checked_add(8)?)?;
    let val = f64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]);
    val.is_finite().then_some(val)
}

fn parse_dng_warp_rectilinear(payload: &[u8]) -> Option<DngWarpRectilinear> {
    let n_planes = read_be_u32(payload, 0)? as usize;
    if n_planes != 1 && n_planes != 3 {
        return None;
    }
    let needed = 4usize.checked_add(n_planes.checked_mul(6 * 8)?)?.checked_add(16)?;
    if payload.len() < needed {
        return None;
    }
    let mut off = 4usize;
    let mut planes = Vec::with_capacity(n_planes);
    for _ in 0..n_planes {
        let mut coeffs = [0.0_f64; 6];
        for c in &mut coeffs {
            *c = read_be_f64(payload, off)?;
            off += 8;
        }
        planes.push(coeffs);
    }
    let cx = read_be_f64(payload, off)?;
    let cy = read_be_f64(payload, off + 8)?;
    if !(-1.0..=2.0).contains(&cx) || !(-1.0..=2.0).contains(&cy) {
        return None;
    }
    let warp = DngWarpRectilinear {
        planes,
        center: [cx, cy],
    };
    (warp.has_distortion() || warp.has_tca()).then_some(warp)
}

fn parse_dng_vignette_radial(payload: &[u8]) -> Option<DngVignetteRadial> {
    if payload.len() < 7 * 8 {
        return None;
    }
    let mut k = [0.0_f64; 5];
    for (i, item) in k.iter_mut().enumerate() {
        *item = read_be_f64(payload, i * 8)?;
    }
    let cx = read_be_f64(payload, 5 * 8)?;
    let cy = read_be_f64(payload, 6 * 8)?;
    if !(-1.0..=2.0).contains(&cx) || !(-1.0..=2.0).contains(&cy) {
        return None;
    }
    let vig = DngVignetteRadial {
        k,
        center: [cx, cy],
    };
    vig.has_vignette().then_some(vig)
}

/// Parse big-endian DNG `OpcodeList1/2/3` byte buffers into `DngEmbeddedCorrection`.
///
/// Extracts `WarpRectilinear` (`opcode_id == 1`) and `FixVignetteRadial` (`opcode_id == 3`).
/// Silently skips unknown opcodes and safely aborts on truncated buffers.
pub fn parse_dng_opcodes(opcode_lists: &[&[u8]]) -> Option<DngEmbeddedCorrection> {
    let mut out = DngEmbeddedCorrection::default();

    for &list in opcode_lists {
        let Some(count) = read_be_u32(list, 0) else {
            continue;
        };
        let count = (count as usize).min(MAX_DNG_OPCODE_COUNT);
        let mut off = 4usize;

        for _ in 0..count {
            let Some(opcode_id) = read_be_u32(list, off) else {
                break;
            };
            let Some(_dng_version) = read_be_u32(list, off + 4) else {
                break;
            };
            let Some(_flags) = read_be_u32(list, off + 8) else {
                break;
            };
            let Some(size) = read_be_u32(list, off + 12) else {
                break;
            };
            let Some(payload_start) = off.checked_add(16) else {
                break;
            };
            let Some(payload_end) = payload_start.checked_add(size as usize) else {
                break;
            };
            let Some(payload) = list.get(payload_start..payload_end) else {
                break;
            };
            off = payload_end;

            match opcode_id {
                DNG_OPCODE_WARP_RECTILINEAR => {
                    if let Some(warp) = parse_dng_warp_rectilinear(payload) {
                        out.warp = Some(warp);
                    }
                }
                DNG_OPCODE_FIX_VIGNETTE_RADIAL => {
                    if let Some(vig) = parse_dng_vignette_radial(payload) {
                        out.vignette = Some(vig);
                    }
                }
                _ => {}
            }
        }
    }

    out.has_any().then_some(out)
}

// ---------------- Exact darktable 5.6.1 Sony evaluators ----------------

/// Piecewise-linear knot interpolation matching darktable 5.6.1 Sony ARW tables.
///
/// Knot positions sit at `knots[i] = (i + 0.5) / (n - 1)` in half-diagonal-normalized
/// radius `r`, with endpoint clamping outside `[knots[0], knots[n - 1]]`.
#[inline]
pub fn eval_sony_knot(knots: &[i16], r: f64) -> f64 {
    let n = knots.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return knots[0] as f64;
    }
    let nm1 = (n - 1) as f64;
    let pos = r * nm1 - 0.5;
    if pos <= 0.0 {
        return knots[0] as f64;
    }
    if pos >= nm1 {
        return knots[n - 1] as f64;
    }
    let idx = (pos.floor() as usize).min(n - 2);
    let frac = pos - idx as f64;
    let a = knots[idx] as f64;
    let b = knots[idx + 1] as f64;
    a + (b - a) * frac
}

/// Sony ARW radial distortion scale `r_d / r_u`: `1.0 + s_dist * interp(dist, r) / 16384.0`.
#[inline]
pub fn eval_sony_distortion_scale(dist_knots: &[i16], r: f64, s_dist: f64) -> f64 {
    if dist_knots.len() < 2 {
        return 1.0;
    }
    1.0 + s_dist * eval_sony_knot(dist_knots, r) / 16_384.0
}

/// Sony ARW radial TCA channel scale relative to green: `1.0 + s_tca * interp(ca, r) / 2_097_152.0`.
#[inline]
pub fn eval_sony_tca_scale(ca_knots: &[i16], r: f64, s_tca: f64) -> f64 {
    if ca_knots.len() < 2 {
        return 1.0;
    }
    1.0 + s_tca * eval_sony_knot(ca_knots, r) / 2_097_152.0
}

/// Sony ARW linear-light vignetting gain (darktable 5.6.1 `VERSION_2` formula):
///
/// `vig(r) = 2^(0.5 * (1 - 2^(interp(vig, r) * s_vig / 8192)))`
/// `gain(r) = (1 / vig(r).max(1e-4)).clamp(0.25, 4.0)`
#[inline]
pub fn eval_sony_vignette_gain(vig_knots: &[i16], r: f64, s_vig: f64) -> f64 {
    if vig_knots.len() < 2 {
        return 1.0;
    }
    let exponent = (eval_sony_knot(vig_knots, r) * s_vig / 8192.0).clamp(-32.0, 32.0);
    let vig = 2.0_f64.powf(0.5 * (1.0 - 2.0_f64.powf(exponent)));
    if !vig.is_finite() {
        return 1.0;
    }
    (1.0 / vig.max(1e-4)).clamp(0.25, 4.0)
}

// ---------------- Exact Adobe DNG evaluators ----------------

#[inline]
fn eval_dng_radial_poly(coeffs: [f64; 6], r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    coeffs[0] + coeffs[1] * r2 + coeffs[2] * r4 + coeffs[3] * r6
}

/// Evaluate DNG `WarpRectilinear` at normalized radius `r`, returning
/// `(distortion_scale, tca_r_scale, tca_b_scale)` using radial `kr0..3`.
#[inline]
pub fn eval_dng_warp(warp: &DngWarpRectilinear, r: f64) -> (f64, f64, f64) {
    match warp.planes.as_slice() {
        [p] => (eval_dng_radial_poly(*p, r), 1.0, 1.0),
        [pr, pg, pb] => {
            let fg = eval_dng_radial_poly(*pg, r);
            let fr = eval_dng_radial_poly(*pr, r);
            let fb = eval_dng_radial_poly(*pb, r);
            let denom = if fg.is_finite() && fg.abs() > 1e-6 { fg } else { 1.0 };
            (fg, fr / denom, fb / denom)
        }
        _ => (1.0, 1.0, 1.0),
    }
}

/// Evaluate DNG `FixVignetteRadial` linear-light gain `1 + k0*r^2 + ... + k4*r^10`.
#[inline]
pub fn eval_dng_vignette_gain(vig: &DngVignetteRadial, r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let r10 = r8 * r2;
    let gain = 1.0
        + vig.k[0] * r2
        + vig.k[1] * r4
        + vig.k[2] * r6
        + vig.k[3] * r8
        + vig.k[4] * r10;
    if !gain.is_finite() {
        return 1.0;
    }
    gain.clamp(0.25, 4.0)
}
