use super::{read_bytes, read_f32, read_u32};
use crate::face_flow::FaceFlowField;
use std::io::{Read, Write};

const FLOW_QUANT_SCALE: f32 = 128.0;

fn write_quantized_flow(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = (v * FLOW_QUANT_SCALE).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    out.write_all(&buf)
}

fn read_quantized_flow(reader: &mut impl Read, count: usize) -> Option<Vec<f32>> {
    let raw = read_bytes(reader, count.checked_mul(2)?)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(2) {
        let q = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(q as f32 / FLOW_QUANT_SCALE);
    }
    Some(out)
}

pub(super) fn write_flow_list(
    out: &mut impl Write,
    flows: &[Option<FaceFlowField>],
    with_subtle: bool,
) -> std::io::Result<()> {
    out.write_all(&(flows.len() as u32).to_le_bytes())?;
    for flow_opt in flows {
        match flow_opt {
            None => out.write_all(&[0u8])?,
            Some(flow) => {
                out.write_all(&[1u8])?;
                out.write_all(&flow.width.to_le_bytes())?;
                out.write_all(&flow.height.to_le_bytes())?;
                for v in flow.flow_from_source {
                    out.write_all(&v.to_le_bytes())?;
                }
                for v in flow.source_from_flow_rot {
                    out.write_all(&v.to_le_bytes())?;
                }
                write_quantized_flow(out, &flow.primary_xy)?;
                if with_subtle {
                    write_quantized_flow(out, &flow.subtle_xy)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn read_flow_list(
    reader: &mut impl Read,
    with_subtle: bool,
) -> Option<Vec<Option<FaceFlowField>>> {
    let flow_count = read_u32(reader)? as usize;
    if flow_count > 64 {
        return None;
    }
    let mut flows = Vec::with_capacity(flow_count);
    for _ in 0..flow_count {
        let mut present = [0u8; 1];
        reader.read_exact(&mut present).ok()?;
        if present[0] == 0 {
            flows.push(None);
            continue;
        }
        let width = read_u32(reader)?;
        let height = read_u32(reader)?;
        if width == 0 || height == 0 || width > 512 || height > 512 {
            return None;
        }
        let mut flow_from_source = [0.0f32; 6];
        for v in &mut flow_from_source {
            *v = read_f32(reader)?;
        }
        let mut source_from_flow_rot = [0.0f32; 4];
        for v in &mut source_from_flow_rot {
            *v = read_f32(reader)?;
        }
        let count = (width as usize).checked_mul(height as usize)?.checked_mul(2)?;
        let primary_xy = read_quantized_flow(reader, count)?;
        let subtle_xy = if with_subtle {
            read_quantized_flow(reader, count)?
        } else {
            Vec::new()
        };
        flows.push(Some(FaceFlowField {
            width,
            height,
            flow_from_source,
            source_from_flow_rot,
            primary_xy,
            subtle_xy,
        }));
    }
    Some(flows)
}
