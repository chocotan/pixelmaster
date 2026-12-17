#[path = "../src/crop.rs"]
mod crop;
use crop::*;
fn source() -> SourceSize {
    SourceSize {
        width: 600,
        height: 400,
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}
#[test]
fn invalid_input_and_serde_are_rejected() {
    for value in [f64::NAN, f64::INFINITY, -46.0, 46.0] {
        assert!(CropSettings {
            straighten: value,
            ..Default::default()
        }
        .validate(source())
        .is_err());
    }
    assert!(CropAspect::Custom {
        width: 0.0,
        height: 1.0
    }
    .ratio(source(), 0)
    .is_err());
    assert!(serde_json::from_str::<CropSettings>(r#"{"unexpected":3}"#).is_err());
    assert_eq!(
        serde_json::from_str::<CropSettings>("{}").unwrap(),
        CropSettings::default()
    );
    assert!(CropSettings {
        rect: CropRect {
            width: 0.0,
            ..Default::default()
        },
        ..Default::default()
    }
    .frame(source())
    .is_err());
}
#[test]
fn exif_is_applied_once_and_quarter_turn_preserves_crop() {
    for exif in 1..=8 {
        let s = SourceSize::from_encoded(600, 400, exif).unwrap();
        assert_eq!(
            (s.width, s.height),
            if exif >= 5 { (400, 600) } else { (600, 400) }
        );
    }
    let c = CropSettings {
        rect: CropRect {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        },
        ..Default::default()
    };
    let rotated = c.rotate_quarter(true, source()).unwrap();
    assert_eq!(rotated.rect, c.rect);
    assert_eq!(rotated.frame(source()).unwrap().native_size(), (200, 300));
    assert_eq!(
        rotated
            .frame(source())
            .unwrap()
            .output_to_source([0.0, 0.0]),
        [150.0, 300.0]
    );
    let back = (0..4).fold(c, |c, _| c.rotate_quarter(true, source()).unwrap());
    assert_eq!(back, c);
}
#[test]
fn flips_rotation_inverse_and_preview_export_match() {
    for q in 0..4 {
        for flip_h in [false, true] {
            for flip_v in [false, true] {
                for angle in [-45.0, -12.0, 0.0, 31.0, 45.0] {
                    let c = CropSettings {
                        quarter_turns: q,
                        flip_h,
                        flip_v,
                        straighten: angle,
                        ..Default::default()
                    }
                    .constrained(source())
                    .unwrap();
                    let f = c.frame(source()).unwrap();
                    for uv in [[0.0, 0.0], [1.0, 1.0], [0.1, 0.7], [0.5, 0.5]] {
                        let p = f.output_to_source(uv);
                        let back = f.source_to_output(p);
                        close(back[0], uv[0]);
                        close(back[1], uv[1]);
                    }
                    let preview = f.pixel_to_source(49.5, 29.5, 100, 60).unwrap();
                    let export = f.pixel_to_source(499.5, 299.5, 1000, 600).unwrap();
                    close(preview[0], export[0]);
                    close(preview[1], export[1]);
                    let mut block = pm_render_contract::RenderParameterBlock::default();
                    block.set(CROP_ACTIVE, 1.0);
                    for (i, v) in f.halide_affine().into_iter().enumerate() {
                        block.set(CROP_AFFINE + i, v);
                    }
                    assert_eq!(block.get(CROP_ACTIVE), 1.0);
                    for i in 0..6 {
                        assert!((block.get(CROP_AFFINE + i) as f64 - f.affine[i]).abs() < 0.0001);
                    }
                }
            }
        }
    }
}
#[test]
fn ratios_sizes_and_rotated_boundaries() {
    for aspect in [
        CropAspect::Original,
        CropAspect::Square,
        CropAspect::FourThree,
        CropAspect::ThreeTwo,
        CropAspect::SixteenNine,
        CropAspect::Custom {
            width: 9.0,
            height: 16.0,
        },
    ] {
        for q in 0..4 {
            for angle in [-45.0, 0.0, 45.0] {
                let c = CropSettings {
                    aspect,
                    quarter_turns: q,
                    straighten: angle,
                    ..Default::default()
                }
                .constrained(source())
                .unwrap();
                let f = c.frame(source()).unwrap();
                close(
                    f.native_width / f.native_height,
                    aspect.ratio(source(), q).unwrap().unwrap(),
                );
                assert!(c.within_image(source()));
                let size = f.fit(1000, 1000).unwrap();
                assert!(size.0 <= 1000 && size.1 <= 1000);
            }
        }
    }
}
#[test]
fn locked_drag_keeps_anchor_and_stops_at_boundary() {
    let c = CropSettings {
        aspect: CropAspect::Square,
        ..Default::default()
    }
    .constrained(source())
    .unwrap();
    let end = drag_crop(c, CropHandle::SouthEast, [-0.1, -0.1], source()).unwrap();
    close(end.rect.x, c.rect.x);
    close(end.rect.y, c.rect.y);
    close(end.rect.width * 600.0, end.rect.height * 400.0);
    for h in [
        CropHandle::Move,
        CropHandle::NorthWest,
        CropHandle::North,
        CropHandle::NorthEast,
        CropHandle::East,
        CropHandle::SouthEast,
        CropHandle::South,
        CropHandle::SouthWest,
        CropHandle::West,
    ] {
        for d in [[-10.0, -10.0], [10.0, 10.0], [0.1, -0.2]] {
            assert!(drag_crop(end, h, d, source())
                .unwrap()
                .frame(source())
                .is_ok());
        }
    }
    let d = source_delta_to_crop([0.1, 0.2], source(), 0.0);
    close(d[0], 0.1);
    close(d[1], 0.2);
}
#[test]
fn straighten_line_uses_pixel_aspect_and_degenerate_is_error() {
    let c = CropSettings::default()
        .straighten_line([0.0, 0.0], [0.5, 0.1], source())
        .unwrap();
    close(c.straighten, -(40.0f64 / 300.0).atan().to_degrees());
    assert!(c.within_image(source()));
    assert!(c.straighten_line([0.1, 0.1], [0.1, 0.1], source()).is_err());
}
