use super::*;
use sha2::{Digest, Sha256};

fn source(width: usize, height: usize) -> Vec<u8> {
    (0..width * height).flat_map(|i| [
        (i.wrapping_mul(73).wrapping_add(19) % 256) as u8,
        (i.wrapping_mul(29).wrapping_add(71) % 256) as u8,
        (i.wrapping_mul(11).wrapping_add(151) % 256) as u8,
        (i.wrapping_mul(43) % 256) as u8,
    ]).collect()
}

fn apply(rgba: &mut [u8], width: u32, height: u32, analysis: &PhotoAnalysis, params: &AdjustParams) {
    apply_frame_overlays(rgba, width, height, 0, 0, width, height, width, height, Some(analysis), params).unwrap();
}

#[test]
fn overlay_all_pixel_baseline_bits_degree_person_protection_and_tiles() {
    let mut analysis = super::theme_tests::analysis();
    // Overlapping cheeks/eyes and fractional masks expose layer-order and interpolation changes.
    analysis.context.faces[1].regions = analysis.context.faces[0].regions;
    let bank = analysis.local_tone_bank.as_mut().unwrap();
    for (i, value) in bank.iter_mut().enumerate() {
        if *value != 0 && i % 5 == 0 { *value = (i % 251 + 1) as u8; }
    }
    let original = source(128, 64);
    let mut case = 0;
    for theme in 0..=7 {
        for degree in [0., 0.1, 50., 100.] {
            for independent in [false, true] {
                let mut params = AdjustParams {
                    makeup_theme: theme as f32, makeup_theme_amount: degree,
                    makeup_lip_color: 2., makeup_lip_amount: if independent { 55. } else { 0. },
                    makeup_blush_color: 3., makeup_blush_amount: if independent { 55. } else { 0. },
                    makeup_contact_preset: 4., makeup_contact_amount: if independent { 55. } else { 0. },
                    ..Default::default()
                };
                let mut digest = Sha256::new();
                for geometry in 0..3 {
                    params.crop.quarter_turns = if geometry == 1 { 2 } else { 0 };
                    params.distortion = if geometry == 2 { 23. } else { 0. };
                    params.eyelight_preset = if geometry == 2 { 7. } else { 0. };
                    params.eyelight_amount = 73.;
                    params.eyelight_left = 37.;
                    params.eyelight_right = 91.;
                    for selected in [-1., 0., 1., 9.] {
                        params.active_face = selected;
                        let mut full = original.clone();
                        apply(&mut full, 128, 64, &analysis, &params);
                        assert!(full.chunks_exact(4).zip(original.chunks_exact(4)).all(|(out, input)| out[3] == input[3]));
                        let mut tiled = original.clone();
                        for (y, height) in [(0, 17), (17, 29), (46, 18)] {
                            let start = y * 128 * 4;
                            apply_frame_overlays(&mut tiled[start..start + height * 128 * 4], 128, height as u32,
                                0, y as u32, 128, height as u32, 128, 64, Some(&analysis), &params).unwrap();
                        }
                        assert_eq!(full, tiled, "case={case}, geometry={geometry}, person={selected}");
                        digest.update(&full);
                    }
                }
                let actual = format!("{:x}", digest.finalize());
                assert_eq!(actual, GOLDEN[case], "all pixels, case={case}");
                case += 1;
            }
        }
    }
    assert_eq!(case, 64);
}

#[test]
#[ignore = "CPU-only synthetic timing probe; run explicitly"]
fn overlay_cpu_profile() {
    let mut analysis = super::theme_tests::analysis();
    analysis.source_width = 1024;
    analysis.source_height = 1024;
    for face in &mut analysis.context.faces {
        let r = face.regions.as_mut().unwrap();
        for eye in [&mut r.eye_l, &mut r.eye_r] {
            eye[0] *= 8.; eye[1] *= 16.; eye[2] *= 8.;
        }
        r.mouth[0] *= 8.; r.mouth[1] *= 16.; r.mouth[2] *= 8.; r.mouth[3] *= 16.;
    }
    let analysis = std::sync::Arc::new(analysis);
    crate::snapshot::analysis_payload_key_for_handle(&analysis);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let original = source(770, 770);
    let mut scenarios = Vec::new();
    let theme = AdjustParams { makeup_theme: 3., makeup_theme_amount: 100., ..Default::default() };
    scenarios.push(("theme", theme.clone()));
    let mut combined = theme.clone();
    combined.makeup_lip_color = 2.; combined.makeup_lip_amount = 55.;
    combined.makeup_blush_color = 3.; combined.makeup_blush_amount = 55.;
    combined.makeup_contact_preset = 4.; combined.makeup_contact_amount = 55.;
    scenarios.push(("theme+independent", combined.clone()));
    combined.crop.quarter_turns = 2;
    scenarios.push(("mapped-theme+independent", combined));
    scenarios.push(("eyelight", AdjustParams { eyelight_preset: 7., eyelight_amount: 100.,
        eyelight_left: 100., eyelight_right: 100., ..Default::default() }));
    scenarios.push(("hair", AdjustParams { hair_color_preset: 3., hair_color_amount: 100., ..Default::default() }));
    for (name, params) in scenarios {
        let mut frame = original.clone();
        pool.install(|| apply(&mut frame, 770, 770, &analysis, &params));
        let mut times = Vec::new();
        for _ in 0..17 {
            frame.copy_from_slice(&original);
            let started = std::time::Instant::now();
            pool.install(|| apply(&mut frame, 770, 770, &analysis, std::hint::black_box(&params)));
            times.push(started.elapsed().as_secs_f64() * 1000.);
            std::hint::black_box(&frame);
        }
        times.sort_by(f64::total_cmp);
        eprintln!("OVERLAY_CPU scenario={name} extent=770x770 threads=2 samples=17 median_ms={:.6} min_ms={:.6} max_ms={:.6}", times[8], times[0], times[16]);
    }
}

#[test]
fn layer_coverage_preserves_float_bits_and_bounds_scratch() {
    let mut samples = Some(Vec::new());
    for bits in [0, 0x80000000, 0x00000001, 0x3f000001, 0x7fc01234, 0x7f800000] {
        record_layer_coverage(&mut samples, (7, f32::from_bits(bits), f32::from_bits(bits ^ 0x80000000)));
        let &(_, a, b) = samples.as_ref().unwrap().last().unwrap();
        assert_eq!(a.to_bits(), bits);
        assert_eq!(b.to_bits(), bits ^ 0x80000000);
    }
    for _ in samples.as_ref().unwrap().len()..65_536 { record_layer_coverage(&mut samples, (0, 0.5, 1.)); }
    assert_eq!(samples.as_ref().unwrap().len(), 65_536);
    record_layer_coverage(&mut samples, (0, 0.5, 1.));
    assert!(samples.is_none());
    record_layer_coverage(&mut samples, (0, 0.5, 1.));
    assert!(samples.is_none());
}

#[test]
fn large_coverage_falls_back_to_full_scan_and_keeps_both_layers() {
    let mut analysis = super::theme_tests::analysis();
    analysis.context.faces.clear();
    for pixel in analysis.local_tone_bank.as_mut().unwrap().chunks_exact_mut(BANK_STRIDE) {
        pixel.fill(0);
        pixel[LocalToneSemantic::Lips as usize] = 255;
    }
    let mut params = AdjustParams { makeup_theme: 3., makeup_theme_amount: 100.,
        makeup_lip_color: 7., makeup_lip_amount: 85., ..Default::default() };
    let original = source(512, 256);
    let mut combined = original.clone();
    apply(&mut combined, 512, 256, &analysis, &params);
    let mut separate = original;
    params.makeup_lip_amount = 0.;
    apply(&mut separate, 512, 256, &analysis, &params);
    params.makeup_theme = 0.;
    params.makeup_lip_amount = 85.;
    apply(&mut separate, 512, 256, &analysis, &params);
    assert_eq!(combined, separate);
}

// Captured from the pre-optimization production overlay, over every RGBA byte in each case.
const GOLDEN: [&str; 64] = [
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "2ea17116435d9fcddf1bf2248d390752269b7172b52b37eb576ec05c7fbece5d",
    "2f1f83ecaf49cc995db37cc405cf7470e3d0ae1acebfcb4cf7d9bb6fd3d2a2d7",
    "c20e759ff0321ad9512dc342d2ce1d610ac8c959a1283a879ac292c63d589876",
    "b0d61769dd281d93c834e5a9f390a3f62b4f6035cbbb9c6f8ece71bfeebc279e",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "5cdf7e27c404cb85023f117e6072b69519442609674794daeb665d0c4410e37e",
    "af273554398131965d6b891f80e64f40eecf08131e964b54afb9191f3c238f61",
    "a0fde63849b61baae6f3b2783d88eea023874fa6ddfe22d3e40bd6a807e4ec8e",
    "b4907b3dad99ffae52f0af44d22f44068ed558424eb0f754f4503ae0e8e92ed9",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "5f9432651b1f4715bfe042ad8582060b550c97854320fe4d685f1c4c25b2d2a1",
    "4de2ec17b14c029ddb789ffbab70c0056dbb88f4a8d5654aa0983df4b142b475",
    "d9f043cb82692bdf08921cab97b7a95afd778c657555a7e1cc6bfc70640f629b",
    "47d32e31ddeee920bdbcc3535600d27c4ace88dcff0ca83e25e71f3da2fcc3e8",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "25fcbee99cd4d1df227e8154c45725cbbc8914a9a4946eef41f3960399497638",
    "466662fd255250f4aaed011f52264e960e5738fa88da4d3357ed1555545db2d0",
    "f78376f0e939df23d3362b0890cc23c27a2e116f1dccf614d0baa30cd9a41b54",
    "1173d76c32dcd2dd245410e143c682495e71500ee32f1d90d305437437d2dc27",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "b226dedf2935f45b991d73b205b03ee4ed242843f3a9e764fbf8ed76c6da346b",
    "938242ef0f0292da09ae93393f96e1c54fe4c34a050b9376414beb7859f49f47",
    "6d9db262e49b0c3c4be068d3c97b6939dd31841286b349bc7318758e8c79d2b8",
    "bba67fc6513b7e281bfbe250587f099a7c34155d1aaa1b72571c146523dc7b6a",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "d31adeea633edea8c689c02c4dfc890a28f888007c4d6252abde512e8ae387a7",
    "c322303166c7e29d835477f6b6057af477bb2dada1713db66453e37fe4004510",
    "52365d51d1b5f46795309fe7e2e57834d30a481b3d9843eb3433c7d8ceeb21cc",
    "05167eee9e58cacb4ff34c1dc41d13ddf8363edbe0dab1da4f2f4232aaf7b013",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "aed0e3076d20f461616e0e67b2b0d9cff6bd21eb3a209aa22b210762d6176f63",
    "1e2ae864462331e0ba8b97b838df104b56901ac7f417157806846d3aef3ca9f3",
    "689a10e45d25538ad867eb7074b299a2dc0b07321c515506459d5f99353c2185",
    "7cfb1022b08f9ba2d7240ba447cadbf388a2443c33930d1d8a5f5e953585eb70",
    "a98442a60e21d48d827e2baf59670cbff212880c806082bd3c05bf8a22879384",
    "654d989d08007c9364fef8d629e47cdbfcb4ff53126f747c4c018234cf10ce76",
];
