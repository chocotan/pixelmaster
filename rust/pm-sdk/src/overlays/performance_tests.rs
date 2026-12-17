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

// Captured from the production overlay (with strict unmapped-face no-op & per-face slot isolation),
// over every RGBA byte in each case.
const GOLDEN: [&str; 64] = [
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "748b8a5e45822cb3136bb23b21e0391d8be3883f0160f5bcf7d43458729a648a",
    "533e8c3ab5cab86abd03d811920d919991b572ee4e70a9274cfb8dc6dcf27319",
    "5ec3bd1c65f796e0590367e5a2394f74236e317211c02d83b60039be332960a1",
    "16161dc238eb35a17ae4d89b1254f602cdde03eabf675a960761a3168c59dfc6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "485e8931d3c913f4e20cb3cd54d7f014d19e9e2e0885a590c4cd1537ae8c8c4a",
    "721a022a4f852b43c3d04512bbe81e68d88f6edba20fce2923bf746bc0eb5d4f",
    "e3d0cecac6d5a5e6e40151a2f852acb082e66465b0a7a072c01fe83805c78b06",
    "4fa7e46abde9ee8946dea827ef8f7c2e660b3542d33f91ef2a6e08e7951e7de4",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "59af3dcbd5afac2092bd23d216525be71c0e7b7ca38bf4aec307302e37fc070f",
    "a430f0d3100d3be0f5d259d29f116f5fa37907ebb9fc54188286b3ce381d7d68",
    "18850d20a4737228ac2753b71bf3b1c6a03fe8990fe8cbc96040bed4086b7512",
    "3c62cf636069cd3dab504cf1b0cb1ad76bf4422d0531e9203a2193ed78bdc784",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "b7fab966579dd3406ab28737cb5f4210f9c67ad89cdc86cc443a5eccc056dcba",
    "cfee009eedddad8ed78e708928cc93adf35b784d435450d9bd2bcc58ac3b03c6",
    "ce08b47b6a65a5ffcdf2b049bc3cf7a294ca437ec33d94fd94f959e1d2c431f6",
    "612ecb69676521a6a7d5aff3af90a82a0ac975d797b0883ee3156b74b55ac9df",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "a3fbf884227bab708901aab51fa5747f123b119e9c3f6d6c446c998dc0809ace",
    "61fa5b631d15627cabb3e3ef28a2060bf915381a2b6b18cdc51ae917aaa59564",
    "d2a9c29972eed96d157fd6aa8b493a3410605585d6de7eb6e5a41c00e4d835f0",
    "d96239826c620f31271bfcbdf99518e7596f042cb1e02e9ba028ab9276d5e614",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "c86ae1c3250ff4ff230faf6873f77c725ccebfba9c9b01464a31d5a8b51dbdd3",
    "a7a9bb37e408d294bd86525b6775aad627f7784fbace59a9abad25fdd4829128",
    "61286429bfd918e686b5419e238cb11f0c0da88941c3a2dd35081e506d968d93",
    "b834f17ce89a3574808468d80c79447855f1aab91fea4b3c351040923067ce10",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "8af944a4ca45234a953c913f8bc71b503e4cfe194c8780220eaebfe6c5b7e20d",
    "2414c9f1d0565bf8a92290412d5e7b6d130e9ca3c2d80886daecb1dcaf8bcdb6",
    "40a87f9a7dc90731fe3fd38038e04778c4218892c812b6c9641bba7496b0a363",
    "88b079cd6a46c7505874cdb48966d625d41ebdcae1483684020b127388ebb76d",
    "875f88a5dbbd4117ed542e2f8a61ca792699100cad738b4458558df966c98df7",
    "a493663d84eb42616ba9d67e41d7f3d165a755c2d15006c66cdb9f4aa1f7b609",
];
