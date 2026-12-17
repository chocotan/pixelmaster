use crate::export::*;
use anyhow::Result;
use pm_render_contract::{
    render_parameter_index as idx, ElementType, RenderExtent, RenderParameterBlock,
    RevisionSnapshot, SourceEncoding, AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};

pub fn snapshot() -> RevisionSnapshot {
    RevisionSnapshot {
        source_id: 3,
        source_revision: 7,
        source_analysis_revision: 1,
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 5,
        generation: 10,
        ..Default::default()
    }
}
pub fn descriptor(size: [u32; 2]) -> SourceDescriptor {
    SourceDescriptor {
        extent: RenderExtent::source(size[0], size[1]).unwrap(),
        identity: (3, 7),
        encoding: SourceEncoding::LinearSrgb,
        element_type: ElementType::F32,
    }
}
pub fn parameters(hdr: bool, ev: f32) -> RenderParameterBlock {
    let mut p = RenderParameterBlock::default();
    p.set(idx::HDR_ENABLED, 1.);
    p.set(idx::EXPORT_HDR, if hdr { 1. } else { 0. });
    p.set(idx::HDR_MAX_EV, ev);
    p
}

#[test]
fn native_float_headroom_metadata_and_sdr_rendition_are_strictly_isolated() {
    for ev in [0., 0.5, 1., 3., 5.] {
        let mut p = parameters(true, ev);
        for i in 0..6 {
            p.set(idx::SDR_RENDITION_BASE + i, (i as f32 + 1.) * 10.);
        }
        let hdr = OutputContract::from_parameters(&p).unwrap();
        assert_eq!(hdr.sdr_rendition(), [0.; 6]);
        let meta: HdrColorMetadata = hdr.hdr().unwrap();
        assert_eq!(meta.peak_linear, 2.0f32.powf(ev));
        assert_eq!(meta.primaries, [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]);
        assert_eq!(meta.white_xy, [0.3127, 0.3290]);
        assert_eq!(meta.transfer, "linear");
        assert_eq!(meta.reference_white_nits, 100.);
        for alpha in [0., 0.003, 0.5, 1.] {
            let original = vec![meta.peak_linear, 0.18, 0., alpha];
            let pixels = TilePixels::Rgba32Float(original.clone());
            hdr.validate_pixels(&pixels, 1).unwrap();
            assert_eq!(pixels, TilePixels::Rgba32Float(original));
        }
        let above_peak = f32::from_bits(meta.peak_linear.to_bits() + 1);
        for bad in [
            [above_peak, 0., 0., 1.],
            [-f32::MIN_POSITIVE, 0., 0., 1.],
            [0., 0., f32::INFINITY, 1.],
            [0., 0., 0., f32::NAN],
            [0., 0., 0., 1.0000001],
        ] {
            assert!(hdr
                .validate_pixels(&TilePixels::Rgba32Float(bad.to_vec()), 1)
                .is_err());
        }
        assert!(!TilePixels::Rgba32Float(vec![0.; 4]).is_empty());
        assert!(hdr
            .validate_pixels(&TilePixels::Rgba8(vec![0; 4]), 1)
            .is_err());
        assert!(hdr
            .validate_pixels(&TilePixels::Rgba32Float(vec![0.; 3]), 1)
            .is_err());
        assert!(hdr
            .validate_pixels(&TilePixels::Rgba32Float(vec![]), u64::MAX)
            .is_err());
        p.set(idx::EXPORT_HDR, 0.);
        let sdr = OutputContract::from_parameters(&p).unwrap();
        assert_eq!(sdr.sdr_rendition(), [10., 20., 30., 40., 50., 60.]);
        assert_eq!(sdr.hdr(), None);
        p.set(idx::HDR_ENABLED, 0.);
        assert_eq!(
            OutputContract::from_parameters(&p).unwrap().sdr_rendition(),
            [0.; 6]
        );
    }
    for ev in [f32::NAN, -0.1, 5.0001] {
        assert!(OutputContract::from_parameters(&parameters(true, ev)).is_err());
    }
    let mut p = parameters(true, 3.);
    p.set(idx::HDR_ENABLED, 0.);
    assert!(OutputContract::from_parameters(&p).is_err());
}

// CPU-only orchestration fixture. It is never presented as a production GPU renderer.
struct CpuCoordinateRenderer {
    calls: usize,
    stale: bool,
    over_budget: bool,
}
impl TileRenderer for CpuCoordinateRenderer {
    fn resources(&self, r: &TileRequest<'_>) -> Result<ResourceRequirements> {
        Ok(ResourceRequirements {
            working_gpu_bytes: if self.over_budget { u64::MAX } else { 0 },
            working_host_bytes: r.tile.render_extent.pixels() * 16,
            ..Default::default()
        })
    }
    fn render(
        &mut self,
        r: &TileRequest<'_>,
        source: SourceWindowData<'_>,
    ) -> Result<RenderedTile> {
        r.parameters.validate()?;
        assert_eq!(
            source.bytes.len(),
            source.window.byte_len(source.descriptor)?
        );
        assert_eq!(r.source, source.descriptor);
        assert_eq!(r.window, source.window);
        self.calls += 1;
        let mut data = Vec::new();
        for y in 0..r.tile.render_extent.height {
            for x in 0..r.tile.render_extent.width {
                let gx = r.tile.render_origin[0] + i64::from(x);
                let gy = r.tile.render_origin[1] + i64::from(y);
                data.extend_from_slice(&[
                    (gx.rem_euclid(17) as f32) / 16.,
                    (gy.rem_euclid(11) as f32) / 10.,
                    2.5,
                    (gx.rem_euclid(5) as f32) / 4.,
                ]);
            }
        }
        let mut tile = RenderedTile::crop(r, TilePixels::Rgba32Float(data))?;
        if self.stale {
            tile.snapshot.params_revision += 1;
        }
        Ok(tile)
    }
}
struct Sink {
    pixels: Vec<f32>,
    size: [u32; 2],
    fail: bool,
}
impl TileSink for Sink {
    fn write_tile(&mut self, r: &TileRequest<'_>, tile: &RenderedTile) -> Result<()> {
        anyhow::ensure!(!self.fail, "test sink failure");
        let TilePixels::Rgba32Float(values) = &tile.pixels else {
            panic!()
        };
        let w = r.tile.region.extent.width as usize * 4;
        for (y, row) in values.chunks_exact(w).enumerate() {
            let start = ((r.tile.region.origin_y as usize + y) * self.size[0] as usize
                + r.tile.region.origin_x as usize)
                * 4;
            self.pixels[start..start + w].copy_from_slice(row);
        }
        Ok(())
    }
}

#[test]
fn streaming_crops_real_halo_stitches_exactly_and_freezes_revisions() {
    let source = descriptor([37, 29]);
    let bytes = vec![0; source.extent.pixels() as usize * 16];
    let mut reader = SliceSource::new(source, &bytes, 37 * 16).unwrap();
    let planner = AffineSource::new([37., 0., 0., 0., 29., 0.], Sampling::Bilinear).unwrap();
    let job = ExportJob::new(
        TilePlan::new(source.extent, 13, Halo::new(7).unwrap()).unwrap(),
        source,
        snapshot(),
        parameters(true, 3.),
        384 << 20,
        1 << 20,
    )
    .unwrap();
    assert_eq!(job.output().format(), ExportFormat::HdrRgba32Float);
    let mut renderer = CpuCoordinateRenderer {
        calls: 0,
        stale: false,
        over_budget: false,
    };
    let mut sink = Sink {
        pixels: vec![0.; 37 * 29 * 4],
        size: [37, 29],
        fail: false,
    };
    let report = job
        .execute(&mut reader, &planner, &mut renderer, &mut sink)
        .unwrap();
    assert_eq!(report.tiles_written, 9);
    assert_eq!(report.pixels_written, 37 * 29);
    assert_eq!(job.plan().tile_count(), 9);
    for y in 0..29 {
        for x in 0..37 {
            assert_eq!(
                &sink.pixels[(y * 37 + x) * 4..(y * 37 + x + 1) * 4],
                &[
                    (x % 17) as f32 / 16.,
                    (y % 11) as f32 / 10.,
                    2.5,
                    (x % 5) as f32 / 4.
                ]
            );
        }
    }
    let roi_extent = pm_render_contract::RenderExtent::source(27, 19).unwrap();
    let roi_job = ExportJob::new(
        TilePlan::roi(source.extent, [5, 7], roi_extent, 13, Halo::new(7).unwrap()).unwrap(),
        source,
        snapshot(),
        parameters(true, 3.),
        384 << 20,
        1 << 20,
    )
    .unwrap();
    let mut roi_sink = Sink {
        pixels: vec![-1.; 37 * 29 * 4],
        size: [37, 29],
        fail: false,
    };
    let roi_report = roi_job
        .execute(&mut reader, &planner, &mut renderer, &mut roi_sink)
        .unwrap();
    assert_eq!(roi_report.pixels_written, 27 * 19);
    assert_eq!(roi_report.tiles_written, 6);
    for y in 0..29 {
        for x in 0..37 {
            let offset = (y * 37 + x) * 4;
            if (5..32).contains(&x) && (7..26).contains(&y) {
                assert_eq!(
                    &roi_sink.pixels[offset..offset + 4],
                    &sink.pixels[offset..offset + 4]
                );
            } else {
                assert_eq!(&roi_sink.pixels[offset..offset + 4], &[-1.; 4]);
            }
        }
    }
    renderer.over_budget = true;
    assert!(job
        .execute(&mut reader, &planner, &mut renderer, &mut sink)
        .is_err());
    assert_eq!(renderer.calls, 15);
    renderer.over_budget = false;
    renderer.stale = true;
    assert!(job
        .execute(&mut reader, &planner, &mut renderer, &mut sink)
        .is_err());
    renderer.stale = false;
    sink.fail = true;
    assert!(job
        .execute(&mut reader, &planner, &mut renderer, &mut sink)
        .is_err());
    let mut stale = snapshot();
    stale.source_revision += 1;
    assert!(ExportJob::new(
        job.plan(),
        source,
        stale,
        parameters(true, 3.),
        384 << 20,
        1 << 20
    )
    .is_err());
    let mut overflow = snapshot();
    overflow.generation = u64::MAX;
    assert!(ExportJob::new(
        job.plan(),
        source,
        overflow,
        parameters(true, 3.),
        384 << 20,
        1 << 20
    )
    .is_err());
}

#[test]
fn source_revision_change_during_gather_never_reaches_renderer_or_sink() {
    struct ChangingSource(SourceDescriptor);
    impl SourceReader for ChangingSource {
        fn descriptor(&self) -> SourceDescriptor {
            self.0
        }
        fn read_window(&mut self, _: SourceWindow, output: &mut [u8]) -> Result<()> {
            output.fill(0);
            self.0.identity.1 += 1;
            Ok(())
        }
    }
    let source = descriptor([3, 2]);
    let mut reader = ChangingSource(source);
    let job = ExportJob::new(
        TilePlan::new(source.extent, 2, Halo::new(1).unwrap()).unwrap(),
        source,
        snapshot(),
        parameters(true, 3.),
        384 << 20,
        1 << 20,
    )
    .unwrap();
    let mut renderer = CpuCoordinateRenderer {
        calls: 0,
        stale: false,
        over_budget: false,
    };
    let mut sink = Sink {
        pixels: vec![0.; 24],
        size: [3, 2],
        fail: false,
    };
    assert!(job
        .execute(
            &mut reader,
            &AffineSource::new([3., 0., 0., 0., 2., 0.], Sampling::Bilinear).unwrap(),
            &mut renderer,
            &mut sink
        )
        .is_err());
    assert_eq!(renderer.calls, 0);
    assert_eq!(sink.pixels, vec![0.; 24]);
}

#[test]
fn crop_rejects_forged_tile_geometry_and_inexact_length() {
    let source = descriptor([3, 2]);
    let mut tile = TilePlan::new(source.extent, 2, Halo::new(1).unwrap())
        .unwrap()
        .tile(0)
        .unwrap();
    let p = parameters(true, 3.);
    let output = OutputContract::from_parameters(&p).unwrap();
    let w = SourceWindow {
        origin: [0, 0],
        extent: source.extent,
    };
    let request = |tile| TileRequest {
        tile,
        source,
        window: w,
        snapshot: snapshot(),
        parameters: &p,
        output,
    };
    assert!(RenderedTile::crop(&request(tile), TilePixels::Rgba32Float(vec![0.; 7])).is_err());
    tile.core_offset[0] = u32::MAX;
    assert!(RenderedTile::crop(&request(tile), TilePixels::Rgba32Float(vec![0.; 64])).is_err());
}
