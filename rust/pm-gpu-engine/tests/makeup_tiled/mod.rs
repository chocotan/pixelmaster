use pm_gpu_engine::passes::beauty_makeup::*;
pub mod gpu;
pub const FULL: [u32; 2] = [193, 131];
pub const FACE: [u32; 2] = [17, 13];
pub const SEM: [u32; 2] = [31, 19];
pub fn directory() -> std::path::PathBuf {
    std::env::var_os("PM_S6_TILED_QA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../ml/qa/wgpu-phase3/s6-tiled")
        })
}
pub fn producer() -> MakeupTileProducerKey {
    MakeupTileProducerKey {
        source_id: 17,
        source_epoch: 23,
        source_fields: 31,
        semantics: 37,
        selected_face: 41,
        makeup_pose: 43,
        input_domain: 47,
    }
}
pub fn params() -> MakeupParams {
    MakeupParams {
        eyelight: Default::default(),
        teeth_white: 87.,
        teeth_desaturation: 82.,
        teeth_brightness: 76.,
        eye_bright: 100.,
        eye_white: 93.,
        eye_highlight: 100.,
        eye_pupil: 87.,
        eye_red: 100.,
        silkworm: 100.,
        stereo_highlight: 91.,
        stereo_shadow: 73.,
        brow_enhance: 67.,
        eye_enhance: 93.,
        eye_saturation: 71.,
        eye_luma: 64.,
        eye_stereo: 88.,
        lip_enhance: 83.,
        lip_saturation: 78.,
        lip_luma: 89.,
        lip_stereo: 94.,
        active_face: ActiveFace::All,
    }
}
pub fn plan(
    canvas: [u32; 2],
    origin: [u32; 2],
    extent: [u32; 2],
    boundary: MakeupBoundary,
    params: &MakeupParams,
) -> MakeupTilePlan {
    MakeupTilePlan::new(
        MakeupTileDomain {
            full_source: FULL,
            full_canvas: canvas,
            mip_extent: FULL,
            mip_level: 0,
            output_origin: origin,
            output_extent: extent,
            render_origin: [-101, -103],
            render_extent: [canvas[0] + 202, canvas[1] + 206],
            tile_id: u64::from(origin[1]) * u64::from(canvas[0]) + u64::from(origin[0]),
        },
        boundary,
        params,
        true,
        producer(),
    )
    .unwrap()
}
pub fn poses() -> [FacePose; 4] {
    std::array::from_fn(|i| FacePose {
        source_to_template: [
            [890., 45., 100. + i as f32 * 9.],
            [-35., 1020., 100. - i as f32 * 7.],
        ],
        valid: true,
    })
}
pub fn pixel(x: u32, y: u32) -> [f32; 4] {
    let v = ((x * 29 + y * 43) % 997) as f32 / 996.;
    let rgb = if (x + 2 * y) % 17 == 0 {
        [0.9993, 0.9817, 0.9951]
    } else if y % 7 == 0 {
        [0.81 + v * 0.18, 0.33 + v * 0.15, 0.38 + v * 0.17]
    } else {
        [
            0.07 + v * 0.90,
            0.11 + ((x * 7 + y * 19) % 839) as f32 / 1000.,
            0.13 + v * 0.83,
        ]
    };
    [
        rgb[0],
        rgb[1],
        rgb[2],
        match (x + y) % 7 {
            0 => 0.,
            1 => -0.,
            2 => f32::from_bits(0x0080_0000),
            3 => 0.31234568,
            4 => 1.,
            _ => 0.78123456,
        },
    ]
}
pub fn pixels(window: MakeupTileWindow, boundary: MakeupBoundary) -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in window.origin[1]..window.origin[1] + window.extent[1] {
        for x in window.origin[0]..window.origin[0] + window.extent[0] {
            for v in pixel(x, y) {
                if boundary == MakeupBoundary::LegacyLinearF16 {
                    bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    bytes
}
pub fn face() -> Vec<u8> {
    (0..FACE[0] * FACE[1])
        .flat_map(|i| [255, if i % 5 == 0 { 255 } else { 231 }, 0, 192])
        .collect()
}
pub fn semantics() -> Vec<u8> {
    (0..SEM[0] * SEM[1])
        .flat_map(|i| {
            (0..68).map(move |c| match c % 17 {
                3 | 12 => 179,
                7 | 15 => {
                    if i % 7 == 0 {
                        255
                    } else {
                        117
                    }
                }
                16 => {
                    if i % 3 == 0 {
                        255
                    } else {
                        183
                    }
                }
                6 | 8 | 9 | 14 => ((i * 29 + c * 17) % 129 + 80) as u8,
                _ => 0,
            })
        })
        .collect()
}
