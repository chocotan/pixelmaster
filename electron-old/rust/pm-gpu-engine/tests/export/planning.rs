use crate::export::*;
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

fn descriptor() -> SourceDescriptor {
    SourceDescriptor {
        extent: RenderExtent::source(10_000, 10_000).unwrap(),
        identity: (9, 1),
        encoding: SourceEncoding::LinearSrgb,
        element_type: ElementType::F16,
    }
}

#[test]
fn synthetic_100mp_covers_every_row_exactly_once_with_real_halo() {
    let plan = TilePlan::new(descriptor().extent, DEFAULT_CORE_EDGE, Halo::default()).unwrap();
    assert_eq!(plan.grid(), [5, 5]);
    assert_eq!(plan.tile_count(), 25);
    assert_eq!(
        plan.tiles().map(|t| t.region.extent.pixels()).sum::<u64>(),
        100_000_000
    );
    for y in 0..10_000 {
        let mut end = 0;
        for t in plan.tiles().filter(|t| {
            (t.region.origin_y..t.region.origin_y + t.region.extent.height).contains(&y)
        }) {
            assert_eq!(t.region.origin_x, end);
            assert_eq!(
                t.render_origin,
                [i64::from(end) - 192, i64::from(t.region.origin_y) - 192]
            );
            assert_eq!(t.render_extent.width, t.region.extent.width + 384);
            assert_eq!(t.core_offset, [192, 192]);
            end += t.region.extent.width;
        }
        assert_eq!(end, 10_000);
    }
    assert!(plan.tile(25).is_err());
    assert_eq!(plan.core_edge(), 2048);
    assert_eq!(plan.halo(), Halo::default());
}

#[test]
fn roi_retains_global_canvas_coordinates_and_covers_only_its_requested_area() {
    let canvas = RenderExtent::source(10_000, 10_000).unwrap();
    let extent = RenderExtent::source(4097, 3073).unwrap();
    let origin = [2047, 1931];
    let plan = TilePlan::roi(canvas, origin, extent, 2048, Halo::default()).unwrap();
    assert_eq!(plan.canvas(), canvas);
    assert_eq!(plan.roi_origin(), origin);
    assert_eq!(plan.output_extent(), extent);
    assert_eq!(plan.grid(), [3, 2]);
    assert_eq!(
        plan.tiles().map(|t| t.region.extent.pixels()).sum::<u64>(),
        extent.pixels()
    );
    for y in origin[1]..origin[1] + extent.height {
        let mut end = origin[0];
        for tile in plan.tiles().filter(|t| {
            (t.region.origin_y..t.region.origin_y + t.region.extent.height).contains(&y)
        }) {
            assert_eq!(tile.region.origin_x, end);
            assert_eq!(
                [tile.region.canvas_width, tile.region.canvas_height],
                [10000, 10000]
            );
            assert_eq!(tile.render_origin[0], i64::from(end) - 192);
            end += tile.region.extent.width;
        }
        assert_eq!(end, origin[0] + extent.width);
    }
    assert!(TilePlan::roi(canvas, [u32::MAX, 0], extent, 2048, Halo::default()).is_err());
    assert!(TilePlan::roi(canvas, [9000, 9000], extent, 2048, Halo::default()).is_err());
}

#[test]
fn rejects_invalid_envelopes_overflow_and_insufficient_algorithm_support() {
    assert!(TilePlan::new(RenderExtent::unchecked(u32::MAX, 2), 2048, Halo::default()).is_err());
    assert!(TilePlan::new(
        RenderExtent::unchecked(10_001, 10_000),
        2048,
        Halo::default()
    )
    .is_err());
    assert!(TilePlan::new(RenderExtent::unchecked(0, 1), 2048, Halo::default()).is_err());
    for edge in [0, 2049, u32::MAX] {
        assert!(TilePlan::new(descriptor().extent, edge, Halo::default()).is_err());
    }
    assert_eq!(Halo::serial(&[7, 12, 16]).unwrap().radius(), 35);
    assert_eq!(Halo::serial(&[]).unwrap().radius(), 0);
    assert!(Halo::serial(&[128, 128]).is_err());
    assert!(Halo::serial(&[u32::MAX, 1]).is_err());
    assert!(Halo::new(193).is_err());
}

#[test]
fn audits_100mp_tile_budget_and_rejects_global_oversubscription_before_allocation() {
    let src = descriptor();
    let tile = TilePlan::new(src.extent, 2048, Halo::default())
        .unwrap()
        .tile(6)
        .unwrap();
    let planner =
        AffineSource::new([10_000., 0., 0., 0., 10_000., 0.], Sampling::Bilinear).unwrap();
    let window = planner.window(&tile, src).unwrap();
    let r = ResourceRequirements {
        resident_gpu_bytes: 48 << 20,
        working_gpu_bytes: tile.render_extent.pixels() * 16,
        upload_staging_gpu_bytes: window.byte_len(src).unwrap() as u64,
        readback_slots: 1,
        resident_host_bytes: 800_000_000,
        working_host_bytes: tile.render_extent.pixels() * 32,
    };
    let audit = MemoryAudit::for_tile(
        tile,
        src,
        window,
        16,
        r,
        crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
        2_000_000_000,
    )
    .unwrap();
    assert!(audit.tracked_gpu_bytes < crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    assert!(audit.source_texture_bytes < 50 << 20);
    assert_eq!(audit.readback_gpu_bytes, 2432 * 2432 * 16);
    assert!(MemoryAudit::for_tile(
        tile,
        src,
        window,
        16,
        ResourceRequirements {
            readback_slots: 2,
            ..r
        },
        crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
        2_000_000_000
    )
    .is_err());
    let out =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/export");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("planning-report.json"), format!("{{\"scope\":\"100MP synthetic planning only; no 100MP GPU rendering\",\"canvas\":[10000,10000],\"tiles\":25,\"core_edge\":2048,\"halo\":192,\"covered_pixels\":100000000,\"source_window\":[{},{}],\"source_texture_bytes\":{},\"tracked_gpu_peak_bytes\":{},\"host_peak_bytes\":{},\"two_readback_slots_rejected\":true,\"global_gpu_budget_bytes\":402653184}}\n",
        window.extent.width, window.extent.height, audit.source_texture_bytes, audit.tracked_gpu_bytes, audit.host_peak_bytes)).unwrap();
    assert!(MemoryAudit::for_tile(tile, src, window, 16, r, 1, 2_000_000_000).is_err());
    assert!(MemoryAudit::for_tile(tile, src, window, 16, r, u64::MAX, 2_000_000_000).is_err());
    assert!(MemoryAudit::for_tile(
        tile,
        src,
        window,
        16,
        r,
        crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
        1
    )
    .is_err());
    for bad in [
        ResourceRequirements {
            resident_gpu_bytes: u64::MAX,
            ..r
        },
        ResourceRequirements {
            readback_slots: 3,
            ..r
        },
        ResourceRequirements {
            working_host_bytes: u64::MAX,
            ..r
        },
    ] {
        assert!(MemoryAudit::for_tile(
            tile,
            src,
            window,
            16,
            bad,
            crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
            u64::MAX
        )
        .is_err());
    }
}
