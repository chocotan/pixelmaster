use super::super::*;

fn encode_srgb(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
fn decode_srgb(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn source_skin_mean_matches_native_host_analysis_for_linear_gamma_and_masks() {
    let pixels: Vec<[f32; 4]> = (0..63)
        .map(|i| {
            [
                i as f32 / 62.0,
                (i % 7) as f32 / 6.0,
                (i % 9) as f32 / 8.0,
                0.37,
            ]
        })
        .collect();
    let half: Vec<u8> = pixels
        .iter()
        .flatten()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    for encoding in 0..3u32 {
        for mode in 0..4 {
            let (mw, mh) = if mode == 3 { (1, 1) } else { (11, 5) };
            let mut mask = Vec::new();
            for i in 0..mw * mh {
                mask.extend(match mode {
                    0 => [255, 0, 0, 0],
                    1 => [0, 0, 255, 0],
                    2 => [
                        (i * 23 % 256) as u8,
                        (i * 17 % 256) as u8,
                        (i * 37 % 256) as u8,
                        0,
                    ],
                    _ => [255, 0, 255, 0],
                });
            }
            let source = || SkinMeanSource {
                extent: [9, 7],
                pixels: match encoding {
                    0 => SkinMeanPixels::LinearF32(&pixels),
                    _ => SkinMeanPixels::EncodedF16 {
                        rgba: &half,
                        encoding: if encoding == 1 {
                            pm_gpu_engine::SourceEncoding::LinearSrgb
                        } else {
                            pm_gpu_engine::SourceEncoding::GammaSrgb
                        },
                    },
                },
            };
            let measured = measure_skin_mean(
                source(),
                Some(SkinMeanMask {
                    extent: [mw, mh],
                    rgba: &mask,
                    active_face: ActiveFace::Index(2),
                }),
            )
            .unwrap()
            .unwrap();
            assert_eq!(measured.active_face, ActiveFace::Index(2));
            assert_eq!(
                measured.used_legacy_fallback,
                measured.eligible_samples < 16
            );
            assert!(!measured.statistics.is_grey());
            if mode == 3 {
                assert_eq!(measured.eligible_samples, 0);
                assert_eq!(measured.statistics.mean_luma(), 160.0);
            } else {
                let mut ref_sum = 0.0f64;
                let mut ref_n = 0u32;
                for y in 0..7u32 {
                    for x in 0..9u32 {
                        let mx = (((x as f32 + 0.5) / 9.0) * mw as f32) as usize;
                        let my = (((y as f32 + 0.5) / 7.0) * mh as f32) as usize;
                        let at = (my.min(mh as usize - 1) * mw as usize + mx.min(mw as usize - 1)) * 4;
                        let f = mask[at] as f32 / 255.0;
                        let p = mask[at + 1] as f32 / 255.0;
                        let b = mask[at + 2] as f32 / 255.0;
                        if (f * (1.0 - p)).max(b * (1.0 - p)) <= 0.5 {
                            continue;
                        }
                        let idx = (y * 9 + x) as usize;
                        let srgb: [f32; 3] = match encoding {
                            0 => [
                                encode_srgb(pixels[idx][0]) * 255.0,
                                encode_srgb(pixels[idx][1]) * 255.0,
                                encode_srgb(pixels[idx][2]) * 255.0,
                            ],
                            _ => std::array::from_fn(|c| {
                                let o = idx * 8 + c * 2;
                                let v = half::f16::from_bits(u16::from_le_bytes(
                                    half[o..o + 2].try_into().unwrap(),
                                ))
                                .to_f32();
                                let lin = if encoding == 2 { decode_srgb(v) } else { v };
                                encode_srgb(lin) * 255.0
                            }),
                        };
                        ref_sum += f64::from(srgb[0].max(srgb[1]).max(srgb[2]));
                        ref_n += 1;
                    }
                }
                let expected = if ref_n < 16 {
                    160.0
                } else {
                    (ref_sum / f64::from(ref_n)) as f32
                };
                assert_eq!(measured.eligible_samples, ref_n);
                assert_eq!(measured.statistics.mean_luma(), expected);
            }
            assert!(measure_skin_mean(source(), None).unwrap().is_none());
        }
    }
    let grey_pixels: Vec<[f32; 4]> = (0..63)
        .map(|i| {
            let v = i as f32 / 62.0;
            [v, v, v, 1.0]
        })
        .collect();
    let grey_mask = vec![255u8, 0, 0, 0].repeat(63);
    let grey = measure_skin_mean(
        SkinMeanSource {
            extent: [9, 7],
            pixels: SkinMeanPixels::LinearF32(&grey_pixels),
        },
        Some(SkinMeanMask {
            extent: [9, 7],
            rgba: &grey_mask,
            active_face: ActiveFace::All,
        }),
    )
    .unwrap()
    .unwrap();
    assert!(grey.statistics.is_grey());
    assert!(measure_skin_mean(
        SkinMeanSource {
            extent: [513, 1],
            pixels: SkinMeanPixels::LinearF32(&pixels)
        },
        None
    )
    .is_err());
}
