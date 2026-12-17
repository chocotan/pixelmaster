use super::*;

#[test]
fn native_padded_plane_does_not_weaken_the_source_contract() {
    let plane = RenderExtent {
        width: 10_048,
        height: 10_048,
    };
    let edge = SourceWindow {
        origin: [10_047, 10_047],
        extent: RenderExtent {
            width: 1,
            height: 1,
        },
    };
    assert!(edge.validate_bounds(plane).is_ok());
    assert!(edge.validate(plane).is_err());
    assert!(RenderExtent::source(plane.width, plane.height).is_err());
    assert!(RenderExtent::source(10_000, 10_000).is_ok());
    let full = SourceWindow {
        origin: [0, 0],
        extent: plane,
    };
    assert!(full.validate_bounds(plane).is_ok());
    assert!(full.validate(plane).is_err());
}

#[test]
fn packed_plane_windows_reject_empty_outside_and_overflow() {
    let plane = RenderExtent {
        width: 10_048,
        height: 10_048,
    };
    for (origin, width, height) in [
        ([0, 0], 0, 1),
        ([0, 0], 1, 0),
        ([10_048, 0], 1, 1),
        ([0, 10_048], 1, 1),
        ([10_047, 10_047], 2, 1),
        ([10_047, 10_047], 1, 2),
        ([u32::MAX, 0], 2, 1),
        ([0, u32::MAX], 1, 2),
    ] {
        assert!(SourceWindow {
            origin,
            extent: RenderExtent { width, height },
        }
        .validate_bounds(plane)
        .is_err());
    }
    let pixel = SourceWindow {
        origin: [0, 0],
        extent: RenderExtent {
            width: 1,
            height: 1,
        },
    };
    for extent in [
        RenderExtent {
            width: 0,
            height: 1,
        },
        RenderExtent {
            width: 1,
            height: 0,
        },
    ] {
        assert!(pixel.validate_bounds(extent).is_err());
    }
}
