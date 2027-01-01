use pm_gpu_engine::aux::{
    ai_region::{HostTensorBridge, SourceEpoch},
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
}
pub fn fixture(cfa: usize, large: bool) -> Fixture {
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
