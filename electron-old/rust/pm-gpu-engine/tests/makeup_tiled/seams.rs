use super::*;
pub(super) fn compare_window(
    expected: &[u8],
    actual: &[u8],
    canvas: [u32; 2],
    window: MakeupTileWindow,
    bpp: usize,
    label: &str,
) {
    assert_eq!(actual.len(), window.pixels() as usize * bpp);
    for row in 0..window.extent[1] as usize {
        let base = ((window.origin[1] as usize + row) * canvas[0] as usize
            + window.origin[0] as usize)
            * bpp;
        let width = window.extent[0] as usize * bpp;
        assert_eq!(
            &actual[row * width..(row + 1) * width],
            &expected[base..base + width],
            "{label}: row {row}, window {window:?}"
        );
    }
}
pub fn seams() {
    std::fs::create_dir_all(directory()).unwrap();
    let ctx = GpuContext::new().unwrap();
    let mut h = Harness::new(&ctx);
    let mut records = Vec::new();
    let mut native_case = 0;
    for boundary in [
        MakeupBoundary::NativeDisplaySrgbF32,
        MakeupBoundary::LegacyLinearF16,
        MakeupBoundary::LegacyLinearF32,
    ] {
        let factory = MakeupTileFactory::new(&ctx, boundary).unwrap();
        for (canvas, variant, grids) in [
            ([129, 97], 0, [[43, 37], [61, 29]]),
            ([131, 99], 1, [[47, 31], [53, 43]]),
            ([127, 95], 2, [[41, 33], [59, 37]]),
            ([1, 1], 2, [[1, 1], [1, 1]]),
            ([1, 79], 1, [[1, 17], [1, 29]]),
            ([83, 1], 2, [[19, 1], [31, 1]]),
        ] {
            let p = plan(canvas, [0, 0], canvas, boundary, &params());
            let index = (boundary == MakeupBoundary::NativeDisplaySrgbF32).then_some(native_case);
            let whole = h.render(&factory, &p, variant, true, true, index);
            if let Some(index) = index {
                std::fs::write(
                    directory().join(format!("case-{index}-whole.f32")),
                    &whole.main,
                )
                .unwrap();
                std::fs::write(
                    directory().join(format!("case-{index}-whole-detect.u8")),
                    &whole.raw,
                )
                .unwrap();
                std::fs::write(
                    directory().join(format!("case-{index}-whole-feather_h.u8")),
                    &whole.horizontal,
                )
                .unwrap();
                for (stage, bytes) in whole.probes.iter().enumerate() {
                    std::fs::write(
                        directory().join(format!("case-{index}-whole-eye-{stage}.f32")),
                        bytes,
                    )
                    .unwrap();
                }
                native_case += 1;
            }
            let pixel_bytes = if boundary == MakeupBoundary::NativeDisplaySrgbF32 {
                16
            } else {
                8
            };
            let mut count = 0;
            for (grid_id, grid) in grids.into_iter().enumerate() {
                let mut stitched = vec![0; whole.main.len()];
                for y in (0..canvas[1]).step_by(grid[1] as usize) {
                    for x in (0..canvas[0]).step_by(grid[0] as usize) {
                        let p = plan(
                            canvas,
                            [x, y],
                            [grid[0].min(canvas[0] - x), grid[1].min(canvas[1] - y)],
                            boundary,
                            &params(),
                        );
                        let tile = h.render(&factory, &p, variant, false, true, None);
                        if x == 0 && y == 0 {
                            if let Some(index) = index {
                                std::fs::write(
                                    directory()
                                        .join(format!("case-{index}-grid-{grid_id}-detect.u8")),
                                    &tile.raw,
                                )
                                .unwrap();
                                std::fs::write(
                                    directory()
                                        .join(format!("case-{index}-grid-{grid_id}-feather_h.u8")),
                                    &tile.horizontal,
                                )
                                .unwrap();
                                for (stage, bytes) in tile.probes.iter().enumerate() {
                                    std::fs::write(
                                        directory().join(format!(
                                            "case-{index}-grid-{grid_id}-eye-{stage}.f32"
                                        )),
                                        bytes,
                                    )
                                    .unwrap();
                                }
                                std::fs::write(
                                    directory()
                                        .join(format!("case-{index}-grid-{grid_id}-windows.txt")),
                                    format!("{p:#?}"),
                                )
                                .unwrap();
                            }
                        }
                        compare_window(
                            &whole.main,
                            &tile.main,
                            canvas,
                            p.output_window,
                            pixel_bytes,
                            "main raw storage bits",
                        );
                        compare_window(
                            &whole.raw,
                            &tile.raw,
                            canvas,
                            p.detect_window,
                            4,
                            "detect intermediate",
                        );
                        compare_window(
                            &whole.horizontal,
                            &tile.horizontal,
                            canvas,
                            p.horizontal_window,
                            4,
                            "feather_h intermediate",
                        );
                        for (i, probe) in tile.probes.iter().enumerate() {
                            compare_window(
                                &whole.probes[i],
                                probe,
                                canvas,
                                p.output_window,
                                16,
                                "main eye checkpoint",
                            );
                        }
                        for row in 0..p.output_window.extent[1] as usize {
                            let start = ((y as usize + row) * canvas[0] as usize + x as usize)
                                * pixel_bytes;
                            let width = p.output_window.extent[0] as usize * pixel_bytes;
                            stitched[start..start + width]
                                .copy_from_slice(&tile.main[row * width..(row + 1) * width]);
                        }
                        count += 1;
                    }
                }
                if let Some(index) = index {
                    std::fs::write(
                        directory().join(format!("case-{index}-grid-{grid_id}.f32")),
                        &stitched,
                    )
                    .unwrap();
                }
                assert_eq!(stitched, whole.main);
            }
            if canvas[0] > 1 && canvas[1] > 1 {
                assert!(whole.raw.iter().step_by(4).any(|v| *v > 0));
                assert!(whole.horizontal.iter().step_by(4).any(|v| *v > 0));
            }
            records.push(format!("{{\"boundary\":\"{boundary:?}\",\"canvas\":{canvas:?},\"geometry_variant\":{variant},\"tiles\":{count},\"raw_float_and_alpha_bitexact\":true,\"all_five_stage_outputs_bitexact\":true}}"));
        }
    }
    assert!(h.registry.resident_bytes() <= 8 * 1024 * 1024);
    assert!(h.pool.peak_allocated_bytes() <= DEFAULT_TEXTURE_BUDGET);
    std::fs::write(directory().join("seams.json"),format!("{{\"cases\":[{}],\"native_reference_fixture_count\":{native_case},\"peak_pool_bytes\":{},\"gpu\":\"{}\"}}\n",records.join(","),h.pool.peak_allocated_bytes(),ctx.identity.name)).unwrap();
}
pub fn streamed() {
    let ctx = GpuContext::new().unwrap();
    let mut h = Harness::new(&ctx);
    let boundary = MakeupBoundary::NativeDisplaySrgbF32;
    let factory = MakeupTileFactory::new(&ctx, boundary).unwrap();
    let canvas = [2049, 2047];
    let mut counts = vec![];
    for (grid_id, grid) in [[511, 509], [683, 341]].into_iter().enumerate() {
        let path = directory().join(format!("actual-4mp-grid-{grid_id}.f32"));
        let mut file = std::fs::File::create(path).unwrap();
        file.set_len(u64::from(canvas[0]) * u64::from(canvas[1]) * 16)
            .unwrap();
        let mut count = 0;
        for y in (0..canvas[1]).step_by(grid[1] as usize) {
            for x in (0..canvas[0]).step_by(grid[0] as usize) {
                let p = plan(
                    canvas,
                    [x, y],
                    [grid[0].min(canvas[0] - x), grid[1].min(canvas[1] - y)],
                    boundary,
                    &params(),
                );
                let tile = h.render(&factory, &p, 2, false, false, None);
                let width = p.output_window.extent[0] as usize * 16;
                for row in 0..p.output_window.extent[1] as usize {
                    file.seek(SeekFrom::Start(
                        ((u64::from(y) + row as u64) * u64::from(canvas[0]) + u64::from(x)) * 16,
                    ))
                    .unwrap();
                    file.write_all(&tile.main[row * width..(row + 1) * width])
                        .unwrap();
                }
                count += 1;
            }
        }
        file.sync_all().unwrap();
        counts.push(count);
    }
    let mut a = std::fs::File::open(directory().join("actual-4mp-grid-0.f32")).unwrap();
    let mut b = std::fs::File::open(directory().join("actual-4mp-grid-1.f32")).unwrap();
    let mut left = [0u8; 65536];
    let mut right = [0u8; 65536];
    loop {
        let n = a.read(&mut left).unwrap();
        let m = b.read(&mut right).unwrap();
        assert_eq!(n, m);
        assert_eq!(left[..n], right[..m]);
        if n == 0 {
            break;
        }
    }
    assert!(h.pool.peak_allocated_bytes() <= DEFAULT_TEXTURE_BUDGET);
    std::fs::write(directory().join("actual-4mp.json"),format!("{{\"canvas\":{canvas:?},\"pixels\":{},\"tile_counts\":{counts:?},\"peak_pool_bytes\":{},\"raw_float_and_alpha_bitexact\":true,\"source_fields\":\"actual public S1 window factory crop/flip/stretch/warp\",\"whole_gpu_or_host_f32_clone\":false,\"actual_100mp_executed\":false}}\n",u64::from(canvas[0])*u64::from(canvas[1]),h.pool.peak_allocated_bytes())).unwrap();
}
