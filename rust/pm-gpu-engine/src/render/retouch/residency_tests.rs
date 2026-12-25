use super::*;
use std::time::Instant;

fn pattern(extent: [u32; 2], seed: u32) -> Vec<u8> {
    (0..extent[0] * extent[1] * 4).map(|i| {
        let mut x = i.wrapping_mul(0x9e3779b9).wrapping_add(seed);
        x ^= x >> 16;
        (x.wrapping_mul(0x85ebca6b) >> 24) as u8
    }).collect()
}

fn legacy(engine: &WgpuRenderEngine, enabled: bool) {
    let mut inner = engine.inner.lock().unwrap();
    inner.retouch_atlases.disable_rgba8_reuse = enabled;
    inner.retouch_atlases.rgba8_inputs = [None, None];
    inner.retouch_atlases.rgba8_transfers = [Rgba8InputTransfers::default(); 2];
}

fn compare(got: &[u8], expected: &[u8]) {
    assert_eq!(got.len(), expected.len());
    let max_lsb = got.iter().zip(expected).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert_eq!(max_lsb, 0, "retained RGBA8 inputs must match legacy bytes");
}

#[test]
#[ignore = "requires explicitly selected GPU; legacy upload byte reference, no inference"]
fn gpu_residency_matches_legacy_rgba8_inputs() -> Result<()> {
    let engine = WgpuRenderEngine::new()?;
    eprintln!("gpu_residency device={:?} working=FP32 atlas=FP16/FP32 masks=R8/R32 precision_threshold=maxLSB0", engine.backend_identity());
    let extent = [19, 13];
    let mut base = pattern(extent, 7);
    let l3 = pattern([11, 7], 29);
    let delta: Vec<f32> = (0..19 * 13 * 3).map(|i| (i as f32 % 23.0 - 11.0) / 255.0).collect();
    let mask_u8: Vec<u8> = (0..19 * 13).map(|i| if i % 5 == 0 { 0 } else { (i * 17) as u8 }).collect();
    let mask_f32: Vec<f32> = mask_u8.iter().map(|&v| v as f32 / 255.0).collect();
    let mut cases = 0;
    let mut channels = 0;
    for color_space in [RetouchColorSpace::CanonicalSrgb, RetouchColorSpace::LinearSrgb] {
        for use_f32_delta in [false, true] {
            for mask in 0..3 {
                let ops = [GpuRetouchOp {
                    atlas_key: 0x5245534944454e54,
                    desc: RetouchPatchDesc::standard([-2, 1, 17, 12], extent, 43.0),
                    host_slices: Some(RetouchAtlasHostSlices {
                        extent, delta_f32: &delta,
                        mask_f32: (mask == 1).then_some(mask_f32.as_slice()),
                        mask_u8: (mask == 2).then_some(mask_u8.as_slice()),
                        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None,
                        high_freq_f32: None, use_f32_delta,
                    }),
                }];
                for clean in [false, true] {
                    for live in [None, Some((l3.as_slice(), [11, 7], [3, 2], clean))] {
                        for target in [None, Some([5, 3]), Some([17, 11]), Some([5, 11])] {
                            legacy(&engine, true);
                            let expected = engine.composite_retouch_sequence_rgba8_for_display(
                                extent, &base, &ops, color_space, live, [3, 2, 11, 7], None, target,
                            )?;
                            let cached_ops = [GpuRetouchOp { host_slices: None, ..ops[0] }];
                            legacy(&engine, false);
                            for _ in 0..2 {
                                let got = engine.composite_retouch_sequence_rgba8_for_display(
                                    extent, &base, &cached_ops, color_space, live, [3, 2, 11, 7], None, target,
                                )?;
                                compare(&got, &expected);
                                channels += got.len();
                                cases += 1;
                            }
                            let inner = engine.inner.lock().unwrap();
                            let stats = inner.retouch_atlases.rgba8_transfers;
                            assert_eq!(stats[0].uploads, 1);
                            assert_eq!(stats[0].hits, 1);
                            assert_eq!(stats[1].uploads, u64::from(live.is_some()));
                            assert_eq!(stats[1].hits, u64::from(live.is_some()));
                        }
                    }
                }
            }
        }
    }
    // Pointer reuse cannot hide changed pixels, and equal bytes with a new shape cannot hit.
    legacy(&engine, false);
    for shape in [extent, extent, [13, 19]] {
        let changed_pixel = 40 * 4;
        base[changed_pixel] ^= 255;
        legacy(&engine, true);
        let expected = engine.composite_retouch_sequence_rgba8_for_display(
            shape, &base, &[], RetouchColorSpace::CanonicalSrgb, None,
            [1, 1, 9, 7], None, Some([5, 3]),
        )?;
        base[changed_pixel] ^= 255;
        let expected_changed = engine.composite_retouch_sequence_rgba8_for_display(
            shape, &base, &[], RetouchColorSpace::CanonicalSrgb, None,
            [1, 1, 9, 7], None, Some([5, 3]),
        )?;
        base[changed_pixel] ^= 255;
        legacy(&engine, false);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            shape, &base, &[], RetouchColorSpace::CanonicalSrgb, None,
            [1, 1, 9, 7], None, Some([5, 3]),
        )?;
        compare(&got, &expected);
        base[changed_pixel] ^= 255;
        let changed = engine.composite_retouch_sequence_rgba8_for_display(
            shape, &base, &[], RetouchColorSpace::CanonicalSrgb, None,
            [1, 1, 9, 7], None, Some([5, 3]),
        )?;
        compare(&changed, &expected_changed);
        assert_ne!(expected, expected_changed, "mutation must affect visible pixels");
        assert_eq!(engine.inner.lock().unwrap().retouch_atlases.rgba8_transfers[0].uploads, 2);
    }
    legacy(&engine, false);
    for shape in [extent, [13, 19]] {
        let _ = engine.composite_retouch_sequence_rgba8_for_display(
            shape, &base, &[], RetouchColorSpace::CanonicalSrgb, None,
            [1, 1, 9, 7], None, Some([5, 3]),
        )?;
    }
    assert_eq!(engine.inner.lock().unwrap().retouch_atlases.rgba8_transfers[0].uploads, 2);
    let before = engine.resident_gpu_bytes()?;
    let cached_bytes: u64 = engine.inner.lock().unwrap().retouch_atlases.rgba8_inputs.iter()
        .flatten().map(|c| c.host.len() as u64).sum();
    engine.clear_retouch_atlases();
    assert!(engine.inner.lock().unwrap().retouch_atlases.rgba8_inputs.iter().all(Option::is_none));
    assert!(engine.resident_gpu_bytes()? <= before - cached_bytes);
    let large_extent = [2049, 2048];
    let large = pattern(large_extent, 43);
    let mut large_reference: Option<Vec<u8>> = None;
    for old in [true, false] {
        legacy(&engine, old);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            large_extent, &large, &[], RetouchColorSpace::CanonicalSrgb,
            None, [0, 0, large_extent[0], large_extent[1]], None, Some([3, 3]),
        )?;
        if let Some(expected) = large_reference.as_ref() { compare(&got, expected); }
        else { large_reference = Some(got); }
        assert!(engine.inner.lock().unwrap().retouch_atlases.rgba8_inputs[0].is_none());
    }
    eprintln!("gpu_residency cases={cases} channels={channels} maxLSB=0; mutation/shape/clear accounting and >16MiB fallback passed");
    Ok(())
}

#[test]
#[ignore = "requires explicitly selected GPU; warm composite-only timings and actual input upload counters"]
fn gpu_residency_warm_transfer_probe() -> Result<()> {
    let engine = WgpuRenderEngine::new()?;
    let extent = [1365, 2048];
    let display = [1027, 1540];
    let base = pattern(extent, 7);
    let l3 = pattern(extent, 29);
    let delta = [0.01f32; 4 * 4 * 3];
    let ops = [GpuRetouchOp {
        atlas_key: 0x52455350524f4245,
        desc: RetouchPatchDesc::standard([0, 0, 1365, 2048], [4, 4], 43.0),
        host_slices: Some(RetouchAtlasHostSlices {
            extent: [4, 4], delta_f32: &delta, mask_f32: None, mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None,
            high_freq_f32: None, use_f32_delta: true,
        }),
    }];
    let _ = engine.composite_retouch_sequence_rgba8_for_display(
        extent, &base, &ops, RetouchColorSpace::CanonicalSrgb, None,
        [0, 0, extent[0], extent[1]], None, Some(display),
    )?;
    let cached_ops = [GpuRetouchOp { host_slices: None, ..ops[0] }];
    eprintln!("gpu_residency_probe device={:?} working=FP32 atlas=FP32 RGBA8 extent={extent:?} display={display:?} warmup=5 samples=20 (composite only; native L3 producer/readback excluded; readback wait includes GPU execution)", engine.backend_identity());
    for live in [None, Some((l3.as_slice(), extent, [0, 0], true))] {
        let mut reference: Option<Vec<u8>> = None;
        for old in [true, false] {
            legacy(&engine, old);
            for _ in 0..5 {
                let _ = engine.composite_retouch_sequence_rgba8_for_display(
                    extent, &base, &cached_ops, RetouchColorSpace::CanonicalSrgb, live,
                    [0, 0, extent[0], extent[1]], None, Some(display),
                )?;
            }
            engine.inner.lock().unwrap().retouch_atlases.rgba8_transfers = [Rgba8InputTransfers::default(); 2];
            let readback_before = engine.readback_ms_total()?;
            let mut times = Vec::new();
            for _ in 0..20 {
                let start = Instant::now();
                let got = engine.composite_retouch_sequence_rgba8_for_display(
                    extent, &base, &cached_ops, RetouchColorSpace::CanonicalSrgb, live,
                    [0, 0, extent[0], extent[1]], None, Some(display),
                )?;
                times.push(start.elapsed().as_secs_f64() * 1000.0);
                if let Some(expected) = reference.as_ref() { compare(&got, expected); }
                else { reference = Some(got); }
            }
            times.sort_by(f64::total_cmp);
            let stats = engine.inner.lock().unwrap().retouch_atlases.rgba8_transfers;
            let base_uploads = if old { 20 } else { 0 };
            assert_eq!(stats[0].uploads, base_uploads);
            assert_eq!(stats[1].uploads, if live.is_some() { base_uploads } else { 0 });
            eprintln!("gpu_residency_probe legacy={old} L3={} samples=20 p50_ms={:.6} p95_ms={:.6} mean_ms={:.6} readback_wait_mean_ms={:.6} base={:?} l3={:?} maxLSB=0 final_readbacks=20", live.is_some(), times[10], times[18], times.iter().sum::<f64>() / 20.0, (engine.readback_ms_total()? - readback_before) / 20.0, stats[0], stats[1]);
        }
    }
    Ok(())
}
