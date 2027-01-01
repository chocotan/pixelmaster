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
    let cached = std::sync::Arc::new(analysis.clone());
    register_analysis_handle(&cached);
    let mut case = 0;
    for theme in 0..=7 {
        for degree in [0., 0.1, 50., 100.] {
            for independent in [false, true] {
                // An omitted selector inherits. A selected swatch at zero would
                // explicitly suppress the theme and leave this matrix untested.
                let mut params = AdjustParams {
                    makeup_theme: theme as f32, makeup_theme_amount: degree,
                    makeup_lip_color: if independent { 2. } else { 0. }, makeup_lip_amount: if independent { 55. } else { 0. },
                    makeup_blush_color: if independent { 3. } else { 0. }, makeup_blush_amount: if independent { 55. } else { 0. },
                    makeup_contact_preset: if independent { 4. } else { 0. }, makeup_contact_amount: if independent { 55. } else { 0. },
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
                        if selected == 9. {
                            assert_eq!(full, original, "unmapped face must be untouched");
                        }
                        let mut warm = original.clone();
                        apply(&mut warm, 128, 64, &cached, &params);
                        assert_eq!(full, warm, "cold vs cached, case={case}, geometry={geometry}, person={selected}");
                        let mut tiled = original.clone();
                        for (y, height) in [(0, 17), (17, 29), (46, 18)] {
                            let start = y * 128 * 4;
                            apply_frame_overlays(&mut tiled[start..start + height * 128 * 4], 128, height as u32,
                                0, y as u32, 128, height as u32, 128, 64, Some(&cached), &params).unwrap();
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

// Independent scalar replay: three inverse maps, two raw mask slots, and
// four face selections. Each SHA-256 covers 12 complete RGBA8 frames.
// The CPU pass never reapplies the S6 catchlight. Explicit children replace
// all three theme layers, hence the same independent digest in every odd case.
const OFF: &str = "22fd079188676aef8d4ad2c4c005652880e2136a5dfa52dfdda5b28029dd4ab2";
const CUSTOM: &str = "8a788059b3dc8ba428d6ee7c4ba7ab5a0a31ec5c23b2665a8eaf8565e4f928e5";
const GOLDEN: [&str; 64] = [
    OFF, CUSTOM, OFF, CUSTOM, OFF, CUSTOM, OFF, CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "6dd48a62bb06f27259932e101d2e299af9ddcd8dda4928550089e2e60456de29", CUSTOM,
    "3ea7f3829ef346dbd3f3de0047ee6653daeca78a8a526021955a3886c63df3f2", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "de9b9663a780d8c59b6148864c1c73582c8a4ccff7758517538eefd02a84d3a8", CUSTOM,
    "6874fda2774d6d67a8ad78db6e051d348dad1fe358a1b0f0737d0471fc88fbcf", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "b1ebdfdf98d9df9f926624716e96d8afd7331bdefe5368784b39ddf71f236b26", CUSTOM,
    "7fb3a41cb3696acb511857cb802fb4750d888bdf9aa99d00364d6d76ddbb9ffa", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "ab4c92c5cddf2840ec82473c6819472e3dc91027c42cdd9cc59d56b4af341cce", CUSTOM,
    "f893b0c970af5bb73923712393ad1d631f7d3835122a39852baf9022ec7a25cd", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "fe20c6bb3cc3eecc3ac1d98325f02f7dfb7c1ef47371db8db61ea066dedf4dbd", CUSTOM,
    "af2bb04f6581d32eca966924350b4d94524ab489409038f53f3abfba950ff28c", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "094273b217fc0f7e17264decf3d3e00897f1b0aec4400e471160197af724d6f0", CUSTOM,
    "6922c3e3a05d6f89aeb9b2f98b6527554edc62c8a1d7d9a3736e967d754a2d0e", CUSTOM,
    OFF, CUSTOM, OFF, CUSTOM,
    "fb54ea5737d53f42c5378ecf4ba3bcba51c5ef8a9b173cf3062fb8d0327ad0ab", CUSTOM,
    "25bbe409f1dc052677b0d457484487d27bdfa7dac8c188c527580ea7099695b2", CUSTOM,
];
