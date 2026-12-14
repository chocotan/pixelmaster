use pm_render_contract::{BayerMetadata, ElementType, MappingDescriptor, MappingRole};

fn metadata() -> BayerMetadata {
    BayerMetadata {
        cfa_channels: [[0, 1], [3, 2]],
        red_offset: [0, 0],
        black: 64,
        channel_black: [2, 3, 4, 5],
        black_pattern_width: 2,
        black_pattern_height: 2,
        black_pattern: vec![1, 2, 3, 4],
        white_level: 4095,
        daylight_wb: [2.0, 1.0, 1.5, 0.0],
        rgb_cam: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        orientation: 0,
        crop: [0, 0, 64, 48],
    }
}

#[test]
fn bayer_boundary_rejects_unsupported_layout_and_calibration() {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 64, 48, 1, 1, 1).unwrap();
    metadata().validate(descriptor).unwrap();
    for mutate in [
        (|m: &mut BayerMetadata| m.cfa_channels = [[0, 2], [1, 3]]) as fn(&mut BayerMetadata),
        |m| m.red_offset = [2, 0],
        |m| m.black_pattern_height = 0,
        |m| m.black_pattern.push(0),
        |m| m.white_level = 65536,
        |m| m.channel_black[0] = 4095,
        |m| m.daylight_wb[0] = f32::NAN,
        |m| m.daylight_wb[1] = 0.0,
        |m| m.daylight_wb[3] = -1.0,
        |m| m.rgb_cam[0][0] = f32::INFINITY,
        |m| m.rgb_cam[2] = [0.0; 4],
        |m| m.orientation = 8,
        |m| m.crop = [1, 0, 64, 48],
    ] {
        let mut m = metadata();
        mutate(&mut m);
        assert!(m.validate(descriptor).is_err());
    }
    let rgb =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 64, 48, 3, 1, 1).unwrap();
    assert!(metadata().validate(rgb).is_err());
    let float =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 64, 48, 1, 1, 1).unwrap();
    assert!(metadata().validate(float).is_err());
}

#[test]
fn bayer_parity_grid_and_oriented_crop_keep_sensor_coordinates() {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 64, 48, 1, 1, 1).unwrap();
    for (cfa_channels, red_offset) in [
        ([[0, 1], [3, 2]], [0, 0]),
        ([[1, 0], [2, 3]], [1, 0]),
        ([[3, 2], [0, 1]], [0, 1]),
        ([[2, 3], [1, 0]], [1, 1]),
    ] {
        let mut m = metadata();
        m.cfa_channels = cfa_channels;
        m.red_offset = red_offset;
        m.validate(descriptor).unwrap();
        assert_eq!(m.tiles(64, 48), [[0, 0]]);
        m.orientation = 6;
        m.crop = [8, 12, 32, 40];
        m.validate(descriptor).unwrap();
        m.crop = [16, 12, 33, 40];
        assert!(m.validate(descriptor).is_err());
    }
    assert_eq!(metadata().tiles(1088, 64), [[0, 0], [32, 0]]);
    let grid = metadata().tiles(6000, 4000);
    assert_eq!(grid.first(), Some(&[0, 0]));
    assert_eq!(grid.last(), Some(&[2488, 1488]));
    assert!(grid
        .windows(2)
        .all(|p| p[0][1] < p[1][1] || (p[0][1] == p[1][1] && p[0][0] < p[1][0])));
}
