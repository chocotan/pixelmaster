use super::{io, support::*};
use crate::{
    export::SourceReader,
    passes::portrait_beauty::{
        composition::*, correction::InpaintProtection, moisture::SourcePrecision,
        unification::SemanticPackedMask, BeautyInputs, NativeArithmetic,
    },
    portrait_stream::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{collections::HashMap, fs};
use wgpu::util::DeviceExt;
pub fn whole(ctx: &GpuContext, pool: &mut TexturePool, c: &Case) -> HashMap<usize, Vec<u8>> {
    let e = c.epoch.source.extent;
    if c.plan(32).composition().is_identity() {
        return [(0, fs::read(&c.source.path).unwrap())]
            .into_iter()
            .collect();
    }
    let mut plan = CompositionPlan::new(e.width, e.height, &c.p, c.coverage).unwrap();
    plan.allocation_keys.clear();
    for image in &mut plan.images {
        image.physical_slot = plan.allocation_keys.len();
        plan.allocation_keys.push(image.key);
    }
    let original = io::texture(
        &ctx.device,
        e.width,
        e.height,
        wgpu::TextureFormat::Rgba32Float,
    );
    io::upload(ctx, &original, &fs::read(&c.source.path).unwrap());
    let mask = io::texture(
        &ctx.device,
        c.mask.d.extent.width,
        c.mask.d.extent.height,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    io::upload(ctx, &mask, &fs::read(&c.mask.path).unwrap());
    let fields = io::texture(
        &ctx.device,
        e.width,
        e.height,
        wgpu::TextureFormat::Rgba32Float,
    );
    io::upload(ctx, &fields, &fs::read(&c.fields.path).unwrap());
    let occupancy = io::texture(
        &ctx.device,
        c.occupancy.d.extent.width,
        c.occupancy.d.extent.height,
        wgpu::TextureFormat::Rgba8Uint,
    );
    io::upload(ctx, &occupancy, &fs::read(&c.occupancy.path).unwrap());
    let sem = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("real original semantic bank"),
            contents: &fs::read(&c.semantics.reader.path).unwrap(),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let inputs = CompositionInputs {
        beauty: BeautyInputs {
            face_mask: Some(&mask),
            source_fields: Some(&fields),
            coverage: c.coverage,
            mask_revision: 1,
            geometry_revision: 1,
            canvas: [e.width, e.height],
            tile_origin: [0; 2],
        },
        source_precision: SourcePrecision::LinearRgba32,
        key: c.epoch.prepared.key,
        inpaint: Some(InpaintProtection {
            occupancy: &occupancy,
            key: c.epoch.prepared.key,
        }),
        statistics: Some(&c.stats),
        statistics_key: c.epoch.statistics,
        semantics: Some(SemanticPackedMask {
            buffer: &sem,
            extent: [c.mask.d.extent.width, c.mask.d.extent.height],
            key: c.epoch.statistics,
        }),
        hlf_mask: None,
    };
    let output = io::texture(
        &ctx.device,
        e.width,
        e.height,
        wgpu::TextureFormat::Rgba32Float,
    );
    let pass = CompositionPass::with_output_format_and_arithmetic(
        &ctx.device,
        wgpu::TextureFormat::Rgba32Float,
        NativeArithmetic::CanonicalSse41,
    )
    .unwrap();
    let caller = CallerReservation::for_inputs(
        &original,
        &output,
        &inputs,
        u64::from((e.width * 16).div_ceil(256) * 256) * u64::from(e.height),
    )
    .unwrap();
    let a = plan
        .allocate(&ctx.device, pool, c.epoch.prepared.key, caller)
        .unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(
        &ctx.device,
        &mut encoder,
        &original,
        &output,
        &plan,
        &inputs,
        Some(&a),
    )
    .unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    ctx.device.poll(wgpu::Maintain::Wait);
    ctx.check().unwrap();
    let mut bytes = HashMap::new();
    for (id, image) in plan.images.iter().enumerate() {
        if image.first_dispatch != usize::MAX {
            bytes.insert(
                id,
                io::read(
                    ctx,
                    ctx.device.create_command_encoder(&Default::default()),
                    a.image(&plan, id),
                ),
            );
        }
    }
    bytes.insert(
        plan.images.len(),
        io::read(
            ctx,
            ctx.device.create_command_encoder(&Default::default()),
            &output,
        ),
    );
    a.release(pool).unwrap();
    bytes
}
fn compare_tile(
    expected: &[u8],
    actual: &[u8],
    window: crate::export::SourceWindow,
    width: u32,
    bpp: usize,
    label: &str,
) {
    for (dy, row) in actual
        .chunks_exact(window.extent.width as usize * bpp)
        .enumerate()
    {
        let start =
            ((window.origin[1] as usize + dy) * width as usize + window.origin[0] as usize) * bpp;
        if let Some(i) = row
            .iter()
            .zip(&expected[start..start + row.len()])
            .position(|(a, b)| a != b)
        {
            panic!(
                "{label}: byte mismatch global [{},{}] byte{} actual {} expected {}",
                window.origin[0] as usize + i / bpp,
                window.origin[1] as usize + dy,
                i % bpp,
                row[i],
                expected[start + i]
            );
        }
    }
}
#[test]
#[ignore = "real GPU, full S3 byte DAG and two grids"]
fn full_byte_dag_matches_whole_gpu_two_grids() {
    let ctx = GpuContext::new().unwrap();
    let names = std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap_or_else(|_| {
        "photo-all-100,photo-moist-positive-clarity,photo-source-fraction".into()
    });
    fs::create_dir_all(qa()).unwrap();
    for name in names.split(',') {
        let mut c = case(name);
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let expected = whole(&ctx, &mut pool, &c);
        assert_eq!(pool.allocated_bytes(), 0);
        for edge in [31, 64] {
            let plan = c.plan(edge);
            let final_id = plan.composition().images.len();
            let extent = c.epoch.source.extent;
            let dir = qa().join(format!("{}-grid{edge}-{}", name, std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            let (counts, ledger) = ledger();
            let epoch = c.epoch.clone();
            let mut compared = 0;
            let mut candidate = plan
                .run(
                    &ctx,
                    &mut pool,
                    &mut c.inputs(),
                    &dir,
                    ledger.clone(),
                    |_, event| {
                        if event.point == StreamPoint::AfterGpu {
                            let id = event.image.unwrap();
                            let bpp = if id == final_id { 16 } else { 4 };
                            compare_tile(
                                expected.get(&id).unwrap(),
                                event.bytes.unwrap(),
                                event.window.unwrap(),
                                extent.width,
                                bpp,
                                &format!("{name}/{edge}/{}", event.entry),
                            );
                            compared += 1;
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert!(candidate.uses_ledger(&ledger));
            assert_eq!(
                candidate.stats().stage_pixels.len(),
                plan.composition().dispatch_count()
            );
            let mut actual = vec![0; extent.pixels() as usize * 16];
            {
                let mut reader = candidate.output().unwrap();
                for core in plan.windows() {
                    let mut bytes = vec![0; core.extent.pixels() as usize * 16];
                    reader.read_window(core, &mut bytes).unwrap();
                    for (dy, row) in bytes
                        .chunks_exact(core.extent.width as usize * 16)
                        .enumerate()
                    {
                        let start = ((core.origin[1] as usize + dy) * extent.width as usize
                            + core.origin[0] as usize)
                            * 16;
                        actual[start..start + row.len()].copy_from_slice(row);
                    }
                }
            }
            assert_eq!(
                actual,
                *expected.get(&final_id).unwrap(),
                "wholeGPU final {name}/{edge}"
            );
            fs::write(qa().join(format!("{name}-grid{edge}.f32")), &actual).unwrap();
            eprintln!(
                "STREAM {name} edge={edge} exact_tiles={compared} stages={} peak={} host={}",
                candidate.stats().stage_pixels.len(),
                candidate.stats().pool_peak_bytes,
                candidate.stats().host_reserved_bytes
            );
            let mut publishes = 0;
            candidate
                .accept(
                    &ctx,
                    &epoch,
                    &c.inputs(),
                    |_, _| Ok(()),
                    |candidate| {
                        publishes += 1;
                        drop(candidate);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(publishes, 1);
            assert_eq!(
                *counts.live.lock().unwrap(),
                crate::export::portrait_checkpoint::CheckpointMemory::default()
            );
            assert_eq!(pool.allocated_bytes(), 0);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        }
    }
}
