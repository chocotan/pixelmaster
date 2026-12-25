use pm_gpu_engine::aux::{
    ai_region::{AiTicket, HostTensorBridge, SourceEpoch},
    raw_denoise::PreparedRaw,
};
use pm_render_contract::{
    AiTransaction, AiTransform, BayerMetadata, ElementType, MappingDescriptor, MappingRole,
    TensorModel,
};

#[derive(Clone)]
pub struct Fixture {
    pub descriptor: MappingDescriptor,
    pub metadata: BayerMetadata,
    pub roi: [u32; 4],
    pub raw: Vec<u16>,
    pub original: Vec<f32>,
    pub amount: f32,
}
pub fn fixture(cfa: usize, large: bool, amount: f32) -> Fixture {
    let (w, h) = if large { (1102, 1030) } else { (34, 26) };
    let (rx, ry) = (cfa % 2, cfa / 2);
    let metadata = BayerMetadata {
        cfa_channels: std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                if x == rx && y == ry {
                    0
                } else if x != rx && y != ry {
                    2
                } else if x != rx {
                    1
                } else {
                    3
                }
            })
        }),
        red_offset: [rx as u8, ry as u8],
        black: 64,
        channel_black: [3, 5, 7, 9],
        black_pattern_width: 3,
        black_pattern_height: 2,
        black_pattern: vec![0, 2, 4, 1, 3, 5],
        white_level: 4095,
        daylight_wb: [2.1, 1.0, 1.6, 1.02],
        rgb_cam: [
            [0.8, 0.1, 0.03, 0.07],
            [0.03, 0.85, 0.03, 0.09],
            [0.02, 0.1, 0.81, 0.07],
        ],
        orientation: cfa as u8,
        crop: [1, 2, w - 2, h - 4],
    };
    let roi = if large {
        [519, 496, 43, 35]
    } else {
        [1, 1, 29, 20]
    };
    let raw = (0..w * h)
        .map(|j| (100 + j.wrapping_mul(1664525).wrapping_add(1013904223) % 4000) as u16)
        .collect();
    let original = (0..roi[2] * roi[3] * 4)
        .map(|j| {
            if j % 4 == 3 {
                (j % 13) as f32 / 13.0
            } else {
                ((j * 29 + 17) % 997) as f32 / 997.0 * 8.0
            }
        })
        .collect();
    Fixture {
        descriptor: MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U16,
            w,
            h,
            1,
            71,
            9,
        )
        .unwrap(),
        metadata,
        roi,
        raw,
        original,
        amount,
    }
}
pub fn prepared(c: &Fixture) -> PreparedRaw {
    PreparedRaw::new(c.descriptor, &c.metadata, c.roi).unwrap()
}
pub fn transaction(p: &PreparedRaw, index: usize) -> AiTransaction {
    let [x, y] = p.tile_origin(index).unwrap();
    AiTransaction {
        model: TensorModel::RawNindBayer,
        request_id: index as u64 + 100,
        source_id: p.descriptor().source_id,
        source_revision: p.descriptor().revision,
        source_analysis_revision: 5,
        tensor_revision: 7,
        ai_revision: 11,
        auxiliary_revision: 13,
        transform: AiTransform {
            identity: index as u64 + 1,
            output_width: p.descriptor().width,
            output_height: p.descriptor().height,
            source_from_output: [1.0, 0.0, (x * 2) as f32, 0.0, 1.0, (y * 2) as f32],
        },
    }
}
pub fn bridge() -> HostTensorBridge {
    HostTensorBridge::new(SourceEpoch {
        source_id: 71,
        source_revision: 9,
        source_analysis_revision: 5,
    })
    .unwrap()
}
pub fn tickets(bridge: &HostTensorBridge, p: &PreparedRaw) -> Vec<AiTicket> {
    p.tile_indices()
        .iter()
        .map(|i| bridge.begin(transaction(p, *i)).unwrap())
        .collect()
}
pub fn original_descriptor(c: &Fixture) -> MappingDescriptor {
    MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::F32,
        c.roi[2],
        c.roi[3],
        4,
        71,
        9,
    )
    .unwrap()
}
/// Algorithm fixture only, deliberately NOT a trained model or accuracy oracle.
pub fn prediction(input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; 3 * 1024 * 1024];
    for c in 0..3 {
        for y in 0..1024 {
            for x in 0..1024 {
                let q = y / 2 * 512 + x / 2;
                let v = match c {
                    0 => input[q],
                    1 => (input[262144 + q] + input[524288 + q]) * 0.5,
                    _ => input[786432 + q],
                };
                out[c * 1048576 + y * 1024 + x] = v * 1_000_000.0;
            }
        }
    }
    out
}
