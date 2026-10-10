// Compile the independent components before the host wires shared modules.
#[path = "../src/panels/crop.rs"]
mod crop;
#[path = "../src/panels/crop_overlay.rs"]
mod crop_overlay;
#[path = "../src/panels/crop_guides.rs"]
mod crop_guides;
#[path = "../src/theme.rs"]
mod theme;

#[test]
fn overlay_hit_testing_matches_rotated_crop() {
    use crop::model::*;
    let source = SourceSize {
        width: 600,
        height: 400,
    };
    let c = CropSettings {
        straighten: 20.0,
        quarter_turns: 1,
        flip_h: true,
        ..Default::default()
    }
    .constrained(source)
    .unwrap();
    for (handle, p) in crop_overlay::handles(c, source).unwrap() {
        assert_eq!(
            crop_overlay::hit_test(c, source, p, [600.0, 400.0], 8.0),
            Some(handle)
        );
    }
    assert_eq!(
        crop_overlay::hit_test(c, source, [0.5, 0.5], [600.0, 400.0], 8.0),
        Some(CropHandle::Move)
    );
    assert_eq!(
        crop_overlay::hit_test(c, source, [-1.0, -1.0], [600.0, 400.0], 8.0),
        None
    );
}
