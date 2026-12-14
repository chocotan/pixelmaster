use super::{read_bytes, read_u32, read_u64};
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::body_shaping_materials::{
    validate_materials, BodyShapingPersonMaterial, ScopedBodyFeedback, MAX_FEEDBACK_SCOPES,
    MAX_PERSON_MATERIALS,
};
use crate::body_shaping_scene::SceneKey;
use crate::body_shaping_v1::BodyShapingFlowField;
use std::io::{Read, Write};

// Independent from the legacy i16 flow codec: preserve every F32 bit and both axes.
pub(in crate::analysis_cache) const BODY_FLOW_VALUES: usize = 256 * 256 * 2;
pub(in crate::analysis_cache) const BODY_FIELD_BYTES: usize = 8 + 8 + 40 + 8 + BODY_FLOW_VALUES * 4;
const MAX_BODY_SCOPE_BYTES: usize = 4 + MAX_PERSON_MATERIALS * 5 + 128 + BODY_FIELD_BYTES;
pub(in crate::analysis_cache) const MAX_BODY_SECTION_BYTES: usize = 4 + MAX_PERSON_MATERIALS
    * (43 + 3 * BODY_FIELD_BYTES + MAX_FEEDBACK_SCOPES * MAX_BODY_SCOPE_BYTES + 40 + 512 * 512);

fn body_materials_bytes(materials: &[BodyShapingPersonMaterial]) -> usize {
    4 + materials.iter().map(|material| {
        43 + usize::from(material.base_fields.is_some()) * 3 * BODY_FIELD_BYTES
            + material.feedback_scopes.iter().map(|scope| 4 + scope.key.pose_indices.len() * 5 + 128 + BODY_FIELD_BYTES).sum::<usize>()
            + material.local_mask.as_ref().map_or(0, |mask| 40 + mask.encoded_labels.len())
    }).sum::<usize>()
}

fn write_f32s(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn write_body_field(out: &mut impl Write, field: &BodyShapingFlowField) -> std::io::Result<()> {
    out.write_all(&field.width.to_le_bytes())?;
    out.write_all(&field.height.to_le_bytes())?;
    out.write_all(&field.condition.to_le_bytes())?;
    write_f32s(out, &field.flow_from_source)?;
    write_f32s(out, &field.source_from_flow)?;
    out.write_all(&(field.interleaved_xy.len() as u64).to_le_bytes())?;
    write_f32s(out, &field.interleaved_xy)
}

pub(in crate::analysis_cache) fn write_body_materials(out: &mut impl Write, materials: &[BodyShapingPersonMaterial]) -> std::io::Result<()> {
    let length = body_materials_bytes(materials);
    if length > MAX_BODY_SECTION_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "body material section too large"));
    }
    out.write_all(&(length as u64).to_le_bytes())?;
    out.write_all(&(materials.len() as u32).to_le_bytes())?;
    for material in materials {
        out.write_all(&(material.pose_index as u32).to_le_bytes())?;
        write_f32s(out, &material.source_bbox)?;
        write_f32s(out, &material.proxy_bbox)?;
        let normal_condition = match material.normal_condition {
            None => 0,
            Some(0) => 1,
            Some(1) => 2,
            Some(_) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid ordinary body condition")),
        };
        out.write_all(&[normal_condition])?;
        out.write_all(&[u8::from(material.base_fields.is_some())])?;
        if let Some(fields) = &material.base_fields {
            for field in fields { write_body_field(out, field)?; }
        }
        if material.feedback_scopes.len() > MAX_FEEDBACK_SCOPES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "too many body feedback scopes"));
        }
        out.write_all(&(material.feedback_scopes.len() as u32).to_le_bytes())?;
        for feedback in &material.feedback_scopes {
            feedback.key.validate(materials.len()).map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
            if !crate::body_shaping_scene::is_sha256_hex(&feedback.stage_rgb_sha256) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid body feedback O1 SHA256"));
            }
            out.write_all(&(feedback.key.pose_indices.len() as u32).to_le_bytes())?;
            for &index in &feedback.key.pose_indices { out.write_all(&(index as u32).to_le_bytes())?; }
            out.write_all(&feedback.key.condition_codes)?;
            out.write_all(feedback.key.source_rgb_sha256.as_bytes())?;
            out.write_all(feedback.stage_rgb_sha256.as_bytes())?;
            write_body_field(out, &feedback.field)?;
        }
        out.write_all(&[u8::from(material.local_mask.is_some())])?;
        if let Some(mask) = &material.local_mask {
            for value in [mask.width, mask.height, mask.source_width, mask.source_height] {
                out.write_all(&value.to_le_bytes())?;
            }
            write_f32s(out, &mask.roi_origin)?;
            write_f32s(out, &mask.source_from_mask)?;
            out.write_all(&(mask.encoded_labels.len() as u64).to_le_bytes())?;
            out.write_all(&mask.encoded_labels)?;
        }
    }
    Ok(())
}

fn read_presence(reader: &mut impl Read) -> Option<bool> {
    let mut byte = [0];
    reader.read_exact(&mut byte).ok()?;
    match byte[0] {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

fn read_f32_array<const N: usize>(reader: &mut impl Read) -> Option<[f32; N]> {
    let raw = read_bytes(reader, N * 4)?;
    let mut values = [0.0; N];
    for (slot, chunk) in values.iter_mut().zip(raw.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        *slot = v;
    }
    Some(values)
}

fn read_body_field(reader: &mut impl Read, expected_condition: i64) -> Option<BodyShapingFlowField> {
    let width = read_u32(reader)?;
    let height = read_u32(reader)?;
    let mut condition = [0; 8];
    reader.read_exact(&mut condition).ok()?;
    let condition = i64::from_le_bytes(condition);
    if width != 256 || height != 256 || condition != expected_condition {
        return None;
    }
    let flow_from_source = read_f32_array(reader)?;
    let source_from_flow = read_f32_array(reader)?;
    if read_u64(reader)? != BODY_FLOW_VALUES as u64 {
        return None;
    }
    let raw = read_bytes(reader, BODY_FLOW_VALUES * 4)?;
    let mut interleaved_xy = Vec::new();
    interleaved_xy.try_reserve_exact(BODY_FLOW_VALUES).ok()?;
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        interleaved_xy.push(v);
    }
    let field = BodyShapingFlowField { width, height, condition, flow_from_source, source_from_flow, interleaved_xy };
    field.validate().ok()?;
    Some(field)
}

fn read_body_fields(reader: &mut impl Read) -> Option<Option<[BodyShapingFlowField; 3]>> {
    if !read_presence(reader)? {
        return Some(None);
    }
    Some(Some([read_body_field(reader, 0)?, read_body_field(reader, 1)?, read_body_field(reader, 2)?]))
}

pub(in crate::analysis_cache) fn read_body_materials(
    reader: &mut impl Read,
    poses: &[crate::pose::PoseInstance],
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> Option<Vec<BodyShapingPersonMaterial>> {
    let length = read_u64(reader)?;
    if length < 4 || length > MAX_BODY_SECTION_BYTES as u64 {
        return None;
    }
    let mut section = reader.take(length);
    let count = read_u32(&mut section)? as usize;
    if count > MAX_PERSON_MATERIALS || (count != 0 && count != poses.len()) {
        return None;
    }
    let mut materials = Vec::with_capacity(count);
    for index in 0..count {
        let pose_index = read_u32(&mut section)? as usize;
        if pose_index != index {
            return None;
        }
        let source_bbox = read_f32_array(&mut section)?;
        let proxy_bbox = read_f32_array(&mut section)?;
        let mut normal_condition = [0];
        section.read_exact(&mut normal_condition).ok()?;
        let normal_condition = match normal_condition[0] {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            _ => return None,
        };
        let base_fields = read_body_fields(&mut section)?;
        let scope_count = read_u32(&mut section)? as usize;
        if scope_count > MAX_FEEDBACK_SCOPES { return None; }
        let mut feedback_scopes = Vec::with_capacity(scope_count);
        for _ in 0..scope_count {
            let selected_count = read_u32(&mut section)? as usize;
            if selected_count == 0 || selected_count > poses.len() || selected_count > MAX_PERSON_MATERIALS { return None; }
            let mut pose_indices = Vec::with_capacity(selected_count);
            for _ in 0..selected_count { pose_indices.push(read_u32(&mut section)? as usize); }
            let condition_codes = read_bytes(&mut section, selected_count)?;
            let source_rgb_sha256 = String::from_utf8(read_bytes(&mut section, 64)?).ok()?;
            let key = SceneKey { pose_indices, condition_codes, source_rgb_sha256 };
            key.validate(poses.len()).ok()?;
            let position = key.pose_indices.binary_search(&pose_index).ok()?;
            let stage_rgb_sha256 = String::from_utf8(read_bytes(&mut section, 64)?).ok()?;
            if !crate::body_shaping_scene::is_sha256_hex(&stage_rgb_sha256) { return None; }
            let field = read_body_field(&mut section, i64::from(key.condition_codes[position]))?;
            feedback_scopes.push(ScopedBodyFeedback { key, stage_rgb_sha256, field });
        }
        let local_mask = if read_presence(&mut section)? {
            let width = read_u32(&mut section)?;
            let height = read_u32(&mut section)?;
            if width == 0 || height == 0 || width > 512 || height > 512 {
                return None;
            }
            let mask_source_width = read_u32(&mut section)?;
            let mask_source_height = read_u32(&mut section)?;
            let roi_origin = read_f32_array(&mut section)?;
            let source_from_mask = read_f32_array(&mut section)?;
            if read_u64(&mut section)? != u64::from(width) * u64::from(height) {
                return None;
            }
            Some(LocalBodyShapingMask {
                width, height, source_width: mask_source_width, source_height: mask_source_height,
                roi_origin, source_from_mask,
                encoded_labels: read_bytes(&mut section, width as usize * height as usize)?,
            })
        } else {
            None
        };
        materials.push(BodyShapingPersonMaterial { pose_index, source_bbox, proxy_bbox, normal_condition, base_fields, feedback_scopes, local_mask });
    }
    if section.limit() != 0 {
        return None;
    }
    validate_materials(&materials, poses, source_width, source_height, proxy_width, proxy_height).ok()?;
    Some(materials)
}
