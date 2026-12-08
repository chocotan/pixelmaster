use crate::export::*;
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

#[test]
fn affine_windows_cover_all_sampling_taps_across_rotation_flip_crop_and_edges() {
    let src = SourceDescriptor {
        extent: RenderExtent::source(61, 43).unwrap(),
        identity: (1, 2),
        encoding: SourceEncoding::LinearSrgb,
        element_type: ElementType::F32,
    };
    for affine in [
        [61., 0., 0., 0., 43., 0.],
        [0., -43., 50., 61., 0., -8.],
        [-40., 7., 56., 3., 22., 4.],
        [800., -700., 12., 900., 300., -1300.],
        [1e20, -1e20, 0., 0., 40., 0.],
    ] {
        for sampling in [Sampling::Bilinear, Sampling::CatmullRom] {
            let planner = AffineSource::new(affine, sampling).unwrap();
            assert_eq!(planner.affine(), affine);
            let plan = TilePlan::new(
                RenderExtent::source(37, 29).unwrap(),
                13,
                Halo::new(5).unwrap(),
            )
            .unwrap();
            for tile in plan.tiles() {
                let w = planner.window(&tile, src).unwrap();
                w.validate(src.extent).unwrap();
                for y in 0..tile.render_extent.height {
                    for x in 0..tile.render_extent.width {
                        let uv = [
                            (tile.render_origin[0] as f32 + x as f32 + 0.5) / 37.,
                            (tile.render_origin[1] as f32 + y as f32 + 0.5) / 29.,
                        ];
                        let p = [
                            affine[0] * uv[0] + affine[1] * uv[1] + affine[2] - 0.5,
                            affine[3] * uv[0] + affine[4] * uv[1] + affine[5] - 0.5,
                        ];
                        let range = if sampling == Sampling::Bilinear {
                            0..=1
                        } else {
                            -1..=2
                        };
                        for axis in 0..2 {
                            for tap in range.clone() {
                                let limit = [61, 43][axis];
                                let texel = (f64::from(p[axis]).floor() + f64::from(tap))
                                    .clamp(0., f64::from(limit - 1))
                                    as u32;
                                let size = [w.extent.width, w.extent.height][axis];
                                assert!((w.origin[axis]..w.origin[axis] + size).contains(&texel));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gather_copies_original_fp16_bytes_with_stride_alpha_and_no_conversion() {
    let src = SourceDescriptor {
        extent: RenderExtent::source(3, 2).unwrap(),
        identity: (1, 2),
        encoding: SourceEncoding::GammaSrgb,
        element_type: ElementType::F16,
    };
    let bytes: Vec<u8> = (0..56).collect();
    let mut reader = SliceSource::new(src, &bytes, 32).unwrap();
    let w = SourceWindow {
        origin: [1, 0],
        extent: RenderExtent::source(2, 2).unwrap(),
    };
    let mut out = vec![0; w.byte_len(src).unwrap()];
    reader.read_window(w, &mut out).unwrap();
    assert_eq!(out, [&bytes[8..24], &bytes[40..56]].concat());
    let padded = [bytes.clone(), vec![255; 8]].concat();
    let mut padded_reader = SliceSource::new(src, &padded, 32).unwrap();
    padded_reader.read_window(w, &mut out).unwrap();
    assert_eq!(out, [&bytes[8..24], &bytes[40..56]].concat());
    assert!(SliceSource::new(src, &[0; 65], 32).is_err());
    assert!(reader.read_window(w, &mut [0; 3]).is_err());
    assert!(SliceSource::new(src, &bytes, usize::MAX).is_err());
    assert!(SliceSource::new(src, &bytes, 16).is_err());
    assert!(SliceSource::new(
        SourceDescriptor {
            element_type: ElementType::U8,
            ..src
        },
        &bytes,
        32
    )
    .is_err());
    assert!(SourceWindow {
        origin: [u32::MAX, 0],
        extent: w.extent
    }
    .byte_len(src)
    .is_err());
}

#[test]
fn source_bounds_reject_nonfinite_singular_or_invalid_intervals() {
    assert!(AffineSource::new([0.; 6], Sampling::Bilinear).is_err());
    assert!(AffineSource::new([f32::NAN; 6], Sampling::Bilinear).is_err());
    let e = RenderExtent::source(1, 1).unwrap();
    assert!(
        SourceWindow::from_sample_bounds(e, [f64::NAN, 0.], [1., 1.], Sampling::Bilinear).is_err()
    );
    assert!(SourceWindow::from_sample_bounds(e, [2., 0.], [1., 1.], Sampling::Bilinear).is_err());
    let w =
        SourceWindow::from_sample_bounds(e, [-1e30; 2], [-1e20; 2], Sampling::CatmullRom).unwrap();
    assert_eq!(w.origin, [0, 0]);
    assert_eq!(w.extent, e);
}
