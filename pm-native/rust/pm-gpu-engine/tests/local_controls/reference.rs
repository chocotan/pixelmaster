use pm_gpu_engine::aux::local_controls::{control_extent, LocalControlRecord, MaskMetadata};
use pm_render_contract::RenderPurpose;

pub struct Mask {
    pub metadata: MaskMetadata,
    pub bytes: Vec<u8>,
}
pub struct Case {
    pub name: &'static str,
    pub ai: Mask,
    pub custom: Option<Mask>,
    pub records: Vec<LocalControlRecord>,
    pub target: (u32, u32),
    pub purpose: RenderPurpose,
}
fn mask(w: u32, h: u32, c: u32) -> Mask {
    Mask {
        metadata: MaskMetadata {
            width: w,
            height: h,
            channels: c,
        },
        bytes: (0..w * h * c).map(|i| ((i * 37 + i / c * 13) % 256) as u8).collect(),
    }
}
fn record(mask: u32, semantic: u32, value: f32) -> LocalControlRecord {
    LocalControlRecord {
        mask,
        semantic,
        values: std::array::from_fn(|c| value * (c as f32 + 1.0) / 12.0),
    }
}
fn records() -> Vec<LocalControlRecord> {
    vec![
        record(1, 4, 70.0),
        record(2, 0, -30.0),
        record(3, 0, 12.0),
        record(6, 16, 95.0),
        record(7, 0, 45.0),
        record(14, 0, -22.0),
        record(2, 4, 100.0),
        record(8, 2, 100.0),
    ]
}
pub fn cases() -> Vec<Case> {
    let mut partial = mask(1, 1, 68);
    partial.bytes.fill(0);
    partial.bytes[0] = 64;
    let mut overlap = mask(1, 1, 68);
    overlap.bytes.fill(255);
    vec![
        Case {
            name: "different-custom",
            ai: mask(5, 3, 68),
            custom: Some(mask(3, 5, 8)),
            records: records(),
            target: (7, 8),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "background-fallback",
            ai: mask(7, 5, 20),
            custom: None,
            records: records(),
            target: (4, 3),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "coverage-below-one",
            ai: partial,
            custom: None,
            records: vec![record(3, 0, 12.0)],
            target: (1, 1),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "coverage-above-one",
            ai: overlap,
            custom: None,
            records: vec![record(3, 0, 10.0), record(4, 0, 30.0)],
            target: (1, 1),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "no-records",
            ai: mask(1, 1, 1),
            custom: Some(mask(2, 3, 1)),
            records: vec![],
            target: (999, 999),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "max-records",
            ai: mask(1, 1, 68),
            custom: None,
            records: (0..110).map(|i| record(1, i % 17, (i as f32 - 55.0) * 1.7)).collect(),
            target: (1, 1),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "preview-half-round",
            ai: mask(1024, 3, 68),
            custom: None,
            records: records(),
            target: (1024, 3),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "export-half-round",
            ai: mask(4096, 3, 1),
            custom: Some(mask(2, 7, 8)),
            records: records(),
            target: (4096, 3),
            purpose: RenderPurpose::ExportTile,
        },
        Case {
            name: "eight-thread-header",
            ai: mask(17, 67, 68),
            custom: Some(mask(11, 65, 3)),
            records: records(),
            target: (17, 67),
            purpose: RenderPurpose::Preview,
        },
        Case {
            name: "odd-stride-missing-custom",
            ai: mask(9, 7, 13),
            custom: Some(mask(3, 2, 3)),
            records: records(),
            target: (6, 5),
            purpose: RenderPurpose::Preview,
        },
    ]
}
fn sample(mask: &Mask, x: u32, y: u32, w: u32, h: u32, channel: u32) -> f32 {
    let m = mask.metadata;
    if channel >= m.channels {
        return 0.0;
    }
    let sx = ((x as f32 + 0.5) * m.width as f32 / w as f32 - 0.5).clamp(0.0, (m.width - 1) as f32);
    let sy = ((y as f32 + 0.5) * m.height as f32 / h as f32 - 0.5).clamp(0.0, (m.height - 1) as f32);
    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(m.width - 1), (y0 + 1).min(m.height - 1));
    let value = |x: u32, y: u32| mask.bytes[((y * m.width + x) * m.channels + channel) as usize] as f32 / 255.0;
    let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
    let top = value(x0, y0) * (1.0 - tx) + value(x1, y0) * tx;
    let bottom = value(x0, y1) * (1.0 - tx) + value(x1, y1) * tx;
    top * (1.0 - ty) + bottom * ty
}
pub fn reference(case: &Case) -> ((u32, u32), Vec<[f32; 13]>) {
    let extent = if case.records.is_empty() {
        (1, 1)
    } else {
        control_extent(
            case.target,
            case.ai.metadata,
            case.custom.as_ref().map(|m| m.metadata),
            case.purpose,
        )
        .unwrap()
    };
    let (w, h) = extent;
    let stride = (case.ai.metadata.channels / 4).max(1);
    let mut output = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let ai = |c| sample(&case.ai, x, y, w, h, c);
            let whole = (0..4).map(|p| ai(p * stride)).fold(0.0f32, f32::max);
            let mut values = [0.0; 13];
            let mut weight = 0.0f32;
            for r in &case.records {
                let coverage = match (r.mask, r.semantic) {
                    (1, s) => (0..4).map(|p| ai(p * stride + s)).fold(0.0f32, f32::max),
                    (2, 0) => {
                        if case.ai.metadata.channels >= 68 {
                            ai(11)
                        } else {
                            1.0 - whole
                        }
                    }
                    (3..=6, s) => ai((r.mask - 3) * stride + s),
                    (7..=14, 0) => case
                        .custom
                        .as_ref()
                        .map(|m| sample(m, x, y, w, h, r.mask - 7))
                        .unwrap_or(0.0),
                    _ => 0.0,
                }
                .clamp(0.0, 1.0);
                weight += coverage;
                for c in 0..12 {
                    values[c] += r.values[c] * coverage;
                }
            }
            for c in 0..12 {
                values[c] /= weight.max(1.0);
            }
            values[12] = weight.min(1.0);
            output.push(values);
        }
    }
    (extent, output)
}
pub fn native(case: &Case, dir: &std::path::Path, probe: &str) -> Vec<[f32; 13]> {
    let ai = case.ai.metadata;
    let custom = case.custom.as_ref().map(|m| m.metadata).unwrap_or(MaskMetadata {
        width: 1,
        height: 1,
        channels: 0,
    });
    let header = [
        0x31434c50,
        case.target.0,
        case.target.1,
        u32::from(case.purpose == RenderPurpose::ExportTile),
        ai.width,
        ai.height,
        ai.channels,
        custom.width,
        custom.height,
        custom.channels,
        case.records.len() as u32,
    ];
    let mut bytes: Vec<u8> = header.into_iter().flat_map(u32::to_le_bytes).collect();
    bytes.extend(&case.ai.bytes);
    if let Some(custom) = &case.custom {
        bytes.extend(&custom.bytes);
    }
    bytes.extend(bytemuck::cast_slice(&case.records));
    let input = dir.join(format!("{}.fixture", case.name));
    let output = dir.join(format!("{}-native.f32", case.name));
    std::fs::write(&input, bytes).unwrap();
    assert!(std::process::Command::new(probe)
        .arg(input)
        .arg(&output)
        .status()
        .unwrap()
        .success());
    let bytes = std::fs::read(output).unwrap();
    assert!(bytes.len() >= 8);
    let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    let h = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!((w, h), reference(case).0);
    assert_eq!(bytes.len(), 8 + w as usize * h as usize * 13 * 4);
    bytes[8..]
        .chunks_exact(52)
        .map(|p| std::array::from_fn(|c| f32::from_le_bytes(p[c * 4..c * 4 + 4].try_into().unwrap())))
        .collect()
}
