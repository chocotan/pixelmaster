use super::seams::compare_window;
use super::*;

/// Execute sparse real windows in a 100MP global domain, never a 100MP image.
pub fn sparse() {
    let ctx = GpuContext::new().unwrap();
    let mut h = Harness::new(&ctx);
    let canvas = [10001, 10001];
    let origin = [4999, 5001];
    let extent = [137, 109];
    let mut comparisons = 0;
    for boundary in [
        MakeupBoundary::NativeDisplaySrgbF32,
        MakeupBoundary::LegacyLinearF16,
        MakeupBoundary::LegacyLinearF32,
    ] {
        let factory = MakeupTileFactory::new(&ctx, boundary).unwrap();
        let base = plan(canvas, origin, extent, boundary, &params());
        assert_eq!((base.detect_radius, base.feather_radius), (55, 9));
        let expected = h.render(&factory, &base, 2, false, true, None);
        for grid in [[67, 53], [59, 47]] {
            for y in (0..extent[1]).step_by(grid[1] as usize) {
                for x in (0..extent[0]).step_by(grid[0] as usize) {
                    let p = plan(
                        canvas,
                        [origin[0] + x, origin[1] + y],
                        [grid[0].min(extent[0] - x), grid[1].min(extent[1] - y)],
                        boundary,
                        &params(),
                    );
                    let tile = h.render(&factory, &p, 2, false, true, None);
                    let relative =
                        |window: MakeupTileWindow, outer: MakeupTileWindow| MakeupTileWindow {
                            origin: [
                                window.origin[0] - outer.origin[0],
                                window.origin[1] - outer.origin[1],
                            ],
                            extent: window.extent,
                        };
                    compare_window(
                        &expected.main,
                        &tile.main,
                        base.output_window.extent,
                        relative(p.output_window, base.output_window),
                        if boundary == MakeupBoundary::NativeDisplaySrgbF32 {
                            16
                        } else {
                            8
                        },
                        "100MP global-domain sparse main",
                    );
                    compare_window(
                        &expected.raw,
                        &tile.raw,
                        base.detect_window.extent,
                        relative(p.detect_window, base.detect_window),
                        4,
                        "100MP detect support",
                    );
                    compare_window(
                        &expected.horizontal,
                        &tile.horizontal,
                        base.horizontal_window.extent,
                        relative(p.horizontal_window, base.horizontal_window),
                        4,
                        "100MP feather support",
                    );
                    for (stage, probe) in tile.probes.iter().enumerate() {
                        compare_window(
                            &expected.probes[stage],
                            probe,
                            base.output_window.extent,
                            relative(p.output_window, base.output_window),
                            16,
                            "100MP eye stage",
                        );
                    }
                    comparisons += 1;
                }
            }
        }
    }
    std::fs::write(directory().join("sparse-100mp-domain.json"),format!("{{\"full_canvas\":{canvas:?},\"executed_reference_origin\":{origin:?},\"executed_reference_extent\":{extent:?},\"tile_comparisons\":{comparisons},\"all_stages_bitexact\":true,\"detect_radius\":55,\"feather_radius\":9,\"peak_pool_bytes\":{},\"entire_100mp_executed\":false}}\n",h.pool.peak_allocated_bytes())).unwrap();
}
