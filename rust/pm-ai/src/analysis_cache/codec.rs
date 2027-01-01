//! Little-endian PMAIC12 entries: identity, dimensions, typed masks and patches,
//! then one compressed tail with context, previews, quantized flows and F32 body materials.

pub(super) mod body;
mod flow;

use super::{AnalysisCacheKey, CACHE_MAGIC, MAX_BLOB_BYTES};
use crate::analyzer::{PhotoAnalysis, MODEL_REVISION};
use crate::body_parser::{BeardMask, FineMaskSlots, FineMasks, FineSemantic};
use crate::body_shaping_materials::validate_materials;
use crate::retouch::RetouchPatch;
use crate::AIContext;
use body::{read_body_materials, write_body_materials};
use flow::{read_flow_list, write_flow_list};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

const MAX_CONTEXT_BYTES: usize = 16 * 1024 * 1024;
/// 64px JPEG face crops; far below this even with pathological EXIF.
const MAX_PREVIEW_BYTES: usize = 256 * 1024;
use pm_render_contract::semantics::{Bank, PERSON_SLOTS, DENSE_SLOTS};
const ANALYSIS_MAX_EDGE: u32 = 2048;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Identity {
    File,
    Content,
}

pub(super) fn decode_from_reader(key: &AnalysisCacheKey, reader: &mut impl Read, identity: Identity) -> Option<PhotoAnalysis> {
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).ok()?;
    if &magic != CACHE_MAGIC {
        return None;
    }
    let revision_len = read_u32(reader)? as usize;
    if revision_len != MODEL_REVISION.len()
        || read_bytes(reader, revision_len)? != MODEL_REVISION.as_bytes()
    {
        return None;
    }
    let path_len = usize::try_from(read_u64(reader)?).ok()?;
    match identity {
        Identity::File => {
            let expected_path = key.path.to_string_lossy();
            if path_len != expected_path.len() || read_bytes(reader, path_len)? != expected_path.as_bytes() {
                return None;
            }
        }
        Identity::Content => {
            // Earlier PMAIC11 store entries embedded the first writer's path.
            if path_len > 64 * 1024 || std::io::copy(&mut reader.by_ref().take(path_len as u64), &mut std::io::sink()).ok()? != path_len as u64 {
                return None;
            }
        }
    }
    let mtime = read_u64(reader)?;
    if (identity == Identity::File && mtime != key.photo_meta.0)
        || read_u64(reader)? != key.photo_meta.1
        || read_bytes(reader, 32)? != key.photo_sha256
        || read_bytes(reader, 32)? != key.modelset
    {
        return None;
    }
    let source_width = read_u32(reader)?;
    let source_height = read_u32(reader)?;
    let proxy_width = read_u32(reader)?;
    let proxy_height = read_u32(reader)?;
    if source_width == 0
        || source_height == 0
        || proxy_width == 0
        || proxy_height == 0
        || proxy_width > ANALYSIS_MAX_EDGE
        || proxy_height > ANALYSIS_MAX_EDGE
    {
        return None;
    }
    let person_count = read_u32(reader)?;
    if person_count as usize > crate::body_parser::LOCAL_TONE_PERSON_SLOTS {
        return None;
    }
    let mut slot_faces = [-1; PERSON_SLOTS];
    for slot in &mut slot_faces {
        *slot = read_i32(reader)?;
    }

    let expected_face_len = (proxy_width as usize).checked_mul(proxy_height as usize)?.checked_mul(4)?;
    let face_mask_rgba = read_typed_chunk(reader, Some(expected_face_len))?;

    let local_tone_bank = read_typed_chunk(reader, None)?;
    if let Some(bytes) = &local_tone_bank {
        let bank = Bank::new(bytes, proxy_width as usize, proxy_height as usize)?;
        if bank.slots() < person_count as usize || slot_faces[bank.slots()..].iter().any(|&i| i >= 0) { return None; }
    }

    let expected_hat_len = (proxy_width as usize).checked_mul(proxy_height as usize)?;
    let hat_mask = read_typed_chunk(reader, Some(expected_hat_len))?;
    let mut fine_masks = read_fine_masks(reader, (proxy_width, proxy_height))?;
    fine_masks.extra_faces.copy_from_slice(&slot_faces[DENSE_SLOTS..]);

    let retouch_count = read_u32(reader)? as usize;
    if retouch_count > PERSON_SLOTS {
        return None;
    }
    let mut retouch_patches = Vec::with_capacity(retouch_count);
    let mut tiles = 0u64;
    for _ in 0..retouch_count {
        let source_rect = [
            read_u32(reader)?,
            read_u32(reader)?,
            read_u32(reader)?,
            read_u32(reader)?,
        ];
        if source_rect[2] == 0
            || source_rect[3] == 0
            || u64::from(source_rect[0]) + u64::from(source_rect[2]) > u64::from(source_width)
            || u64::from(source_rect[1]) + u64::from(source_rect[3]) > u64::from(source_height)
        {
            return None;
        }
        tiles += u64::from(source_rect[2].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE))
            * u64::from(source_rect[3].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE));
        if tiles > pm_render_contract::MAX_INPAINT_PATCHES as u64 {
            return None;
        }
        let expected = (source_rect[2] as usize)
            .checked_mul(source_rect[3] as usize)?
            .checked_mul(4)?;
        let rgba = read_typed_chunk(reader, Some(expected))??;
        retouch_patches.push(RetouchPatch { source_rect, rgba });
    }

    // Compact metadata tail (`context + previews + flows + body_materials`) inside one Zstd chunk
    let tail_bytes = read_typed_chunk(reader, None)??;
    let mut tail = std::io::Cursor::new(&tail_bytes);

    let context_len = read_u64(&mut tail)? as usize;
    if context_len > MAX_CONTEXT_BYTES {
        return None;
    }
    let context: AIContext = serde_json::from_slice(&read_bytes(&mut tail, context_len)?).ok()?;
    if context.model != MODEL_REVISION
        || context.faces.len() + context.poses.iter().filter(|p| p.face_index.is_none()).count() > PERSON_SLOTS
        || context.poses.len() > PERSON_SLOTS
        || slot_faces.iter().enumerate().any(|(i,&f)| f >= 0 && slot_faces[..i].contains(&f))
        || context.faces.iter().any(|face| !face.valid_visibility_142())
        || slot_faces
            .iter()
            .any(|index| *index < -1 || (*index >= 0 && *index as usize >= context.faces.len()))
    {
        return None;
    }

    let mut person_previews = std::array::from_fn(|_| None);
    for slot in person_previews.iter_mut().chain(&mut fine_masks.extra_previews) {
        let length = read_u64(&mut tail)? as usize;
        if length > MAX_PREVIEW_BYTES {
            return None;
        }
        if length != 0 {
            let preview = read_bytes(&mut tail, length)?;
            if !preview.starts_with(&[0xFF, 0xD8]) || (identity == Identity::Content && !valid_preview(&preview)) {
                return None;
            }
            *slot = Some(preview);
        }
    }

    let face_smooth_flows = read_flow_list(&mut tail, false)?;
    let body_shaping_materials = read_body_materials(
        &mut tail,
        &context.poses,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
    )?;

    let mut tail_trailing = [0; 1];
    if tail.read(&mut tail_trailing).ok()? != 0 {
        return None;
    }
    let mut trailing = [0; 1];
    if reader.read(&mut trailing).ok()? != 0 {
        return None;
    }
    Some(PhotoAnalysis {
        context,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
        person_count,
        face_mask_rgba,
        local_tone_bank,
        hat_mask,
        fine_masks,
        retouch_patches,
        slot_faces: std::array::from_fn(|i| slot_faces[i]),
        person_previews,
        face_smooth_flows,
        body_shaping_materials,
    })
}

pub(super) fn valid_preview(bytes: &[u8]) -> bool {
    if bytes.len() > MAX_PREVIEW_BYTES || !bytes.ends_with(&[0xff, 0xd9]) {
        return false;
    }
    let mut jpeg = image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Jpeg);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(64);
    limits.max_image_height = Some(64);
    jpeg.limits(limits);
    jpeg.decode().is_ok()
}

pub(super) fn write_encoded(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, out: &mut impl Write) -> std::io::Result<()> {
    validate_materials(
        &analysis.body_shaping_materials,
        &analysis.context.poses,
        analysis.source_width,
        analysis.source_height,
        analysis.proxy_width,
        analysis.proxy_height,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e:#}")))?;
    if analysis.context.faces.iter().any(|face| !face.valid_visibility_142()) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid lm194 visibility"));
    }
    let context_json = serde_json::to_vec(&analysis.context)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    out.write_all(CACHE_MAGIC)?;
    out.write_all(&(MODEL_REVISION.len() as u32).to_le_bytes())?;
    out.write_all(MODEL_REVISION.as_bytes())?;
    let path_bytes = key.path.to_string_lossy();
    out.write_all(&(path_bytes.len() as u64).to_le_bytes())?;
    out.write_all(path_bytes.as_bytes())?;
    out.write_all(&key.photo_meta.0.to_le_bytes())?;
    out.write_all(&key.photo_meta.1.to_le_bytes())?;
    out.write_all(&key.photo_sha256)?;
    out.write_all(&key.modelset)?;
    for value in [
        analysis.source_width,
        analysis.source_height,
        analysis.proxy_width,
        analysis.proxy_height,
        analysis.person_count,
    ] {
        out.write_all(&value.to_le_bytes())?;
    }
    for slot in analysis.slot_faces() {
        out.write_all(&slot.to_le_bytes())?;
    }
    write_typed_chunk(out, analysis.face_mask_rgba.as_deref())?;
    write_typed_chunk(out, analysis.local_tone_bank.as_deref())?;
    write_typed_chunk(out, analysis.hat_mask.as_deref())?;
    write_fine_masks(out, &analysis.fine_masks, (analysis.proxy_width, analysis.proxy_height))?;
    out.write_all(&(analysis.retouch_patches.len() as u32).to_le_bytes())?;
    for patch in &analysis.retouch_patches {
        for value in patch.source_rect {
            out.write_all(&value.to_le_bytes())?;
        }
        write_typed_chunk(out, Some(&patch.rgba))?;
    }

    let mut tail = Vec::new();
    tail.write_all(&(context_json.len() as u64).to_le_bytes())?;
    tail.write_all(&context_json)?;
    for preview in analysis.previews() {
        let bytes = preview.as_deref().unwrap_or(&[]);
        tail.write_all(&(bytes.len() as u64).to_le_bytes())?;
        tail.write_all(bytes)?;
    }
    write_flow_list(&mut tail, &analysis.face_smooth_flows, false)?;
    write_body_materials(&mut tail, &analysis.body_shaping_materials)?;
    write_typed_chunk(out, Some(&tail))?;
    out.flush()
}

// Fine planes and independent beard overlays share one decoded ROI budget.
fn fine_len([x0, y0, x1, y1]: [u32; 4], (w, h): (u32, u32), channels: usize) -> Option<usize> {
    if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h || w > ANALYSIS_MAX_EDGE || h > ANALYSIS_MAX_EDGE {
        return None;
    }
    ((x1 - x0) as usize * (y1 - y0) as usize).checked_mul(channels)
}

pub(crate) fn read_fine_masks(reader: &mut impl Read, dims: (u32, u32)) -> Option<FineMaskSlots> {
    let mut slots = FineMaskSlots::default();
    let mut remaining = MAX_BLOB_BYTES;
    let mut read_plane = |channels| {
        let rect = [read_u32(reader)?, read_u32(reader)?, read_u32(reader)?, read_u32(reader)?];
        if rect == [0; 4] {
            return Some(None);
        }
        let len = fine_len(rect, dims, channels)?;
        remaining = remaining.checked_sub(len)?;
        Some(Some((rect, read_typed_chunk(reader, Some(len))??)))
    };
    for slot in &mut slots.masks {
        *slot = read_plane(FineSemantic::COUNT)?.map(|(rect, data)| FineMasks { rect, data }.into());
    }
    for (slot, fine) in slots.beards.iter_mut().zip(&slots.masks) {
        if let Some((rect, data)) = read_plane(1)? {
            let [l, t, r, b] = fine.as_ref()?.rect;
            if rect[0] < l || rect[1] < t || rect[2] > r || rect[3] > b {
                return None;
            }
            *slot = Some(BeardMask { rect, data }.into());
        }
    }
    Some(slots)
}

pub(crate) fn write_fine_masks(out: &mut impl Write, slots: &FineMaskSlots, dims: (u32, u32)) -> std::io::Result<()> {
    let mut remaining = MAX_BLOB_BYTES;
    for (channels, slot) in slots.planes() {
        let Some((rect, data)) = slot else {
            out.write_all(&[0; 16])?;
            continue;
        };
        if fine_len(rect, dims, channels) != Some(data.len()) || data.len() > remaining {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid fine mask ROI"));
        }
        remaining -= data.len();
        for coord in rect {
            out.write_all(&coord.to_le_bytes())?;
        }
        write_typed_chunk(out, Some(data))?;
    }
    Ok(())
}

/// Read an optional typed chunk (`0` = None, `1` = verified-zero buffer, `2` = Zstd level-1 + SHA256).
fn read_typed_chunk(reader: &mut impl Read, expected_exact_len: Option<usize>) -> Option<Option<Vec<u8>>> {
    let mut tag = [0u8; 1];
    reader.read_exact(&mut tag).ok()?;
    match tag[0] {
        0 => Some(None),
        1 => {
            let raw_len = read_u64(reader)? as usize;
            if raw_len > MAX_BLOB_BYTES || expected_exact_len.is_some_and(|exp| raw_len != exp) {
                return None;
            }
            let mut buf = Vec::new();
            buf.try_reserve_exact(raw_len).ok()?;
            buf.resize(raw_len, 0);
            Some(Some(buf))
        }
        2 => {
            let raw_len = read_u64(reader)? as usize;
            let comp_len = read_u64(reader)? as usize;
            if raw_len > MAX_BLOB_BYTES
                || comp_len > MAX_BLOB_BYTES + 4096
                || expected_exact_len.is_some_and(|exp| raw_len != exp)
            {
                return None;
            }
            let expected_sha = read_bytes(reader, 32)?;
            let comp = read_bytes(reader, comp_len)?;
            let decoded = zstd::bulk::decompress(&comp, raw_len).ok()?;
            if decoded.len() != raw_len {
                return None;
            }
            let actual_sha: [u8; 32] = Sha256::digest(&decoded).into();
            if actual_sha.as_slice() != expected_sha.as_slice() {
                return None;
            }
            Some(Some(decoded))
        }
        _ => None,
    }
}

/// Write an optional typed chunk. Never uses `slot_faces < 0` to skip buffers: only marks `AllZero`
/// when every single byte in `bytes` is genuinely zero (`body_parser.rs` background channel stays intact).
fn write_typed_chunk(out: &mut impl Write, data: Option<&[u8]>) -> std::io::Result<()> {
    let Some(bytes) = data else {
        return out.write_all(&[0u8]);
    };
    if bytes.iter().all(|&b| b == 0) {
        out.write_all(&[1u8])?;
        out.write_all(&(bytes.len() as u64).to_le_bytes())?;
        return Ok(());
    }
    let comp = zstd::bulk::compress(bytes, 1).map_err(std::io::Error::other)?;
    let sha: [u8; 32] = Sha256::digest(bytes).into();
    out.write_all(&[2u8])?;
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(&(comp.len() as u64).to_le_bytes())?;
    out.write_all(&sha)?;
    out.write_all(&comp)
}

fn read_u32(reader: &mut impl Read) -> Option<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Option<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_i32(reader: &mut impl Read) -> Option<i32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(i32::from_le_bytes(bytes))
}

fn read_f32(reader: &mut impl Read) -> Option<f32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    let v = f32::from_le_bytes(bytes);
    v.is_finite().then_some(v)
}

pub(super) fn read_bytes(reader: &mut impl Read, len: usize) -> Option<Vec<u8>> {
    if len > MAX_BLOB_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}
