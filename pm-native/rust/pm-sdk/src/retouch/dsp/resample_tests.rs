use super::*;

fn rgb(w: usize, h: usize) -> Vec<f32> {
    (0..w * h * 3)
        .map(|i| ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 8) & 0xffff) as f32 / 65535.0)
        .collect()
}

#[test]
fn roi_all_f32_bits_match_scalar_oracle() -> Result<()> {
    // Frozen pre-change source SHA and training/reference contracts: native-v15/resample-performance/source-evidence.before.json.
    let (w, h) = (1152, 1740);
    let source = rgb(w, h);
    for (rect, edge) in [
        ([0, 0, w as u32, h as u32], 512),
        ([7, 11, 1151, 1739], 513),
        ([1151, 1739, 1152, 1740], 17),
        ([1135, 1707, 1152, 1740], 257),
        ([0, 0, 31, 27], 1),
    ] {
        let actual = resize_roi_from_rgb(&source, w, rect, edge)?;
        let [l, t, r, b] = rect;
        let (rw, rh) = ((r - l) as usize, (b - t) as usize);
        let mut mismatches = 0;
        for y in 0..edge {
            let fy = (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
            for x in 0..edge {
                let fx = (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                for c in 0..3 {
                    let expected = bilinear(fx, fy, rw, rh, |sx, sy| {
                        source[((t as usize + sy) * w + l as usize + sx) * 3 + c]
                    });
                    mismatches += usize::from(actual.pixels()[(y * edge + x) * 3 + c].to_bits() != expected.to_bits());
                }
            }
        }
        assert_eq!(mismatches, 0, "full f32 ROI bitwise oracle rect={rect:?} edge={edge}");
    }
    Ok(())
}

#[test]
fn enlarged_rgba_every_byte_matches_serial_oracle() {
    for ((sw, sh), (dw, dh)) in [
        ((577, 871), (1152, 1740)),
        ((3, 5), (17, 29)),
        ((1, 1), (7, 9)),
        ((1, 17), (3, 33)),
        ((19, 1), (29, 3)),
        ((31, 27), (31, 51)),
    ] {
        let rgba: Vec<_> = (0..sw * sh * 4).map(|i| ((i * 73 + i / 11) % 256) as u8).collect();
        let frame = Frame { width: sw as u32, height: sh as u32, rgba: rgba.clone(), gpu_ms: 7.5, mip: 3 };
        let actual = fit_frame_to(frame, dw as u32, dh as u32);
        let mut mismatches = 0;
        for y in 0..dh {
            let fy = ((y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
            let iy = fy.floor() as usize;
            let wy = ((fy - iy as f64) * 256.0).round() as u32;
            for x in 0..dw {
                let fx = ((x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
                let ix = fx.floor() as usize;
                let wx = ((fx - ix as f64) * 256.0).round() as u32;
                for c in 0..4 {
                    let sample = |sx, sy| rgba[(sy * sw + sx) * 4 + c] as u32;
                    let top = sample(ix, iy) * (256 - wx) + sample((ix + 1).min(sw - 1), iy) * wx;
                    let bottom = sample(ix, (iy + 1).min(sh - 1)) * (256 - wx)
                        + sample((ix + 1).min(sw - 1), (iy + 1).min(sh - 1)) * wx;
                    let expected = ((top * (256 - wy) + bottom * wy + 32768) >> 16) as u8;
                    mismatches += usize::from(actual.rgba[(y * dw + x) * 4 + c] != expected);
                }
            }
        }
        assert_eq!(mismatches, 0, "RGBA byte oracle {sw}x{sh} -> {dw}x{dh}");
        assert_eq!((actual.width, actual.height, actual.gpu_ms, actual.mip), (dw as u32, dh as u32, 7.5, 0));
    }
}
