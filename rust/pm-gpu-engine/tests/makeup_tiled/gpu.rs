use super::*;
#[path = "io.rs"]
mod io;
use io::{bpp, read, upload};
#[path = "seams.rs"]
mod seams;
pub use seams::{seams, streamed};
#[path = "sparse.rs"]
mod sparse;
pub use sparse::sparse;
#[path = "failures.rs"]
mod failures;
pub use failures::failures;
use pm_gpu_engine::{
    aux::local_controls::{upload_mask, MaskMetadata, UploadedMask},
    export::{SliceSource, SourceDescriptor},
    graph::node::RenderPassNode,
    lut_registry::LutRegistry,
    passes::s1_geometry::{window::*, SourceWindowFactory},
    texture_pool::{
        ExternalReservation, PoolTexture, TextureKey, TexturePool, DEFAULT_TEXTURE_BUDGET,
    },
    uniforms::geometry::GeometryParams,
    GpuContext,
};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    sync::atomic::AtomicBool,
};

struct Harness<'a> {
    ctx: &'a GpuContext,
    pool: TexturePool,
    registry: LutRegistry,
    face: UploadedMask,
    sem: UploadedMask,
    curves: PoolTexture,
    contour: PoolTexture,
    warp: PoolTexture,
    _masks: ExternalReservation,
    s1_half: SourceWindowFactory<'a>,
    s1_float: SourceWindowFactory<'a>,
    original: Vec<u8>,
}
impl<'a> Harness<'a> {
    fn new(ctx: &'a GpuContext) -> Self {
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let face_bytes = face();
        let sem_bytes = semantics();
        let masks = pool
            .reserve_external((face_bytes.len() + sem_bytes.len()) as u64 + 56)
            .unwrap();
        let setup_upload = pool.reserve_external(139264 + 616).unwrap();
        let face = upload_mask(
            &ctx.device,
            MaskMetadata {
                width: FACE[0],
                height: FACE[1],
                channels: 4,
            },
            &face_bytes,
            u64::MAX,
        )
        .unwrap();
        let sem = upload_mask(
            &ctx.device,
            MaskMetadata {
                width: SEM[0],
                height: SEM[1],
                channels: 68,
            },
            &sem_bytes,
            u64::MAX,
        )
        .unwrap();
        let rp = MakeupResourcePlan::new(1, 1, &params(), true).unwrap();
        let curves = pool.acquire(&ctx.device, rp.keys[0]).unwrap();
        let contour = pool.acquire_array(&ctx.device, rp.keys[1], 2).unwrap();
        let raw = pool.acquire(&ctx.device, rp.keys[2]).unwrap();
        let horizontal = pool.acquire(&ctx.device, rp.keys[3]).unwrap();
        MakeupResources {
            curves: &curves.texture,
            contour: &contour.texture,
            catchlight_raw: &raw.texture,
            catchlight_horizontal: &horizontal.texture,
        }
        .upload_assets(&ctx.queue)
        .unwrap();
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        pool.discard(raw);
        pool.discard(horizontal);
        let warp = pool
            .acquire(
                &ctx.device,
                TextureKey {
                    width: 11,
                    height: 7,
                    format: wgpu::TextureFormat::Rg32Float,
                },
            )
            .unwrap();
        let flow: Vec<f32> = (0..77)
            .flat_map(|i| {
                [
                    if i % 11 == 5 { 3.75 } else { -0.125 },
                    if i / 11 == 3 { -2.25 } else { 0.375 },
                ]
            })
            .collect();
        upload(ctx, &warp.texture, bytemuck::cast_slice(&flow), 8);
        let original = (0..FULL[0] * FULL[1])
            .flat_map(|i| pixel(i % FULL[0], i / FULL[0]))
            .flat_map(f32::to_le_bytes)
            .collect();
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        drop(setup_upload);
        Self {
            ctx,
            pool,
            registry: LutRegistry::default(),
            face,
            sem,
            curves,
            contour,
            warp,
            _masks: masks,
            s1_half: SourceWindowFactory::new(&ctx.device, wgpu::TextureFormat::Rgba16Float)
                .unwrap(),
            s1_float: SourceWindowFactory::new(&ctx.device, wgpu::TextureFormat::Rgba32Float)
                .unwrap(),
            original,
        }
    }
    fn fields(
        &mut self,
        p: &MakeupTilePlan,
        input: &wgpu::Texture,
        fields: &wgpu::Texture,
        variant: u32,
    ) {
        let w = p.source_window;
        let mut geometry = GeometryParams {
            full_size: FULL,
            canvas_size: p.domain.full_canvas,
            tile_origin: w.origin,
            ..Default::default()
        };
        if variant > 0 {
            geometry.crop_affine = Some([-171., 17., 181., 11., 113., 3.]);
            geometry.long_legs = 71.;
        }
        let domain = GeometryWindowDomain {
            geometry,
            render_origin: w.origin.map(|v| v as i32),
            render_extent: w.extent,
            mip: WholeSourceMip {
                extent: FULL,
                level: 0,
            },
        };
        let source = SourceDescriptor {
            extent: RenderExtent::source(FULL[0], FULL[1]).unwrap(),
            identity: (17, 23),
            encoding: SourceEncoding::LinearSrgb,
            element_type: ElementType::F32,
        };
        let warp = (variant > 1)
            .then(|| GeometryWindowTexture::new(&self.ctx.device, &self.warp.texture, 31));
        let factory = if input.format() == wgpu::TextureFormat::Rgba16Float {
            &self.s1_half
        } else {
            &self.s1_float
        };
        let cancel = AtomicBool::new(false);
        let binding = factory
            .preflight(
                self.ctx,
                &mut self.pool,
                domain,
                source,
                warp,
                None,
                SourceWindowBudget::default(),
                &cancel,
            )
            .unwrap();
        let mut reader = SliceSource::new(source, &self.original, FULL[0] as usize * 16).unwrap();
        factory
            .render(
                self.ctx,
                &mut self.pool,
                &binding,
                &mut reader,
                GeometryWindowTexture::new(&self.ctx.device, input, 0),
                Some(GeometryWindowTexture::new(&self.ctx.device, fields, 31)),
                warp,
                None,
                SourceWindowBudget::default(),
                &cancel,
            )
            .unwrap();
    }
    fn render(
        &mut self,
        factory: &MakeupTileFactory,
        p: &MakeupTilePlan,
        variant: u32,
        whole: bool,
        checkpoints: bool,
        fixture: Option<usize>,
    ) -> Rendered {
        let ctx = self.ctx;
        let max_read = p.source_window.extent[0].max(p.output_window.extent[0]) * 16;
        let staging = u64::from(max_read.div_ceil(256) * 256)
            * u64::from(p.source_window.extent[1].max(p.output_window.extent[1]));
        let extra = if checkpoints {
            2 * p.output_window.pixels() * 16 + 2 * p.output_window.pixels() * 16
        } else {
            0
        };
        let budget = MakeupTileBudget {
            external_gpu_bytes: if whole && checkpoints { 2 * 448 } else { 0 },
            additional_asset_bytes: 8 * 1024 * 1024 + extra,
            upload_bytes: staging,
            readback_bytes: staging,
            resident_host_bytes: self.original.len() as u64,
            transient_host_bytes: p.source_window.pixels() * 32 + staging + extra + 8 * 1024 * 1024,
            host_limit: DEFAULT_TEXTURE_BUDGET,
        };
        let reservation = p.preflight(&mut self.pool, budget).unwrap();
        let input = self
            .pool
            .acquire(&ctx.device, p.source_window.key(p.boundary.input_format()))
            .unwrap();
        let fields = self
            .pool
            .acquire(
                &ctx.device,
                p.source_window.key(wgpu::TextureFormat::Rgba32Float),
            )
            .unwrap();
        let output = self
            .pool
            .acquire(&ctx.device, p.output_key().unwrap())
            .unwrap();
        let scratch: Vec<_> = p
            .scratch_keys()
            .into_iter()
            .map(|k| self.pool.acquire(&ctx.device, k).unwrap())
            .collect();
        let probes: Vec<_> = if checkpoints {
            (0..2)
                .map(|_| {
                    self.pool
                        .acquire(
                            &ctx.device,
                            p.output_window.key(wgpu::TextureFormat::Rgba32Float),
                        )
                        .unwrap()
                })
                .collect()
        } else {
            vec![]
        };
        self.fields(p, &input.texture, &fields.texture, variant);
        let source = pixels(p.source_window, p.boundary);
        upload(ctx, &input.texture, &source, bpp(&input.texture));
        let resources = MakeupResources {
            curves: &self.curves.texture,
            contour: &self.contour.texture,
            catchlight_raw: &scratch[0].texture,
            catchlight_horizontal: &scratch[1].texture,
        };
        if let Some(index) = fixture {
            let fieldbytes = read(ctx, &fields.texture);
            let mut bin = bytemuck::cast_slice(&[
                p.domain.full_canvas[0],
                p.domain.full_canvas[1],
                FACE[0],
                FACE[1],
                SEM[0],
                SEM[1],
                1u32,
            ])
            .to_vec();
            bin.extend_from_slice(bytemuck::cast_slice(&params().values()));
            let pose: Vec<f32> = poses()
                .iter()
                .flat_map(|p| {
                    p.source_to_template
                        .iter()
                        .flatten()
                        .copied()
                        .chain([f32::from(p.valid)])
                })
                .collect();
            bin.extend_from_slice(bytemuck::cast_slice(&pose));
            bin.extend_from_slice(&source);
            bin.extend_from_slice(&fieldbytes);
            bin.extend_from_slice(&face());
            bin.extend_from_slice(&semantics());
            std::fs::write(directory().join(format!("case-{index}.bin")), bin).unwrap();
            std::fs::write(
                directory().join(format!("case-{index}-original.f32")),
                &source,
            )
            .unwrap();
        }
        let masks = MakeupMasks {
            face: self.face.as_mask(),
            semantics: Some(self.sem.as_mask()),
            active_face: ActiveFace::All,
            has_coverage: true,
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        if whole {
            let pass = MakeupPass::new(ctx).unwrap();
            let native = MakeupPass::new_native_display_srgb_f32(ctx).unwrap();
            let pass = if p.boundary == MakeupBoundary::NativeDisplaySrgbF32 {
                &*native
            } else {
                &pass
            };
            let inputs = MakeupInputs {
                masks: Some(masks),
                geometry: Some(&fields.texture),
                poses: Some(poses()),
                revision_hash: 31,
                ..Default::default()
            };
            let node = pass
                .prepare(
                    ctx,
                    &mut self.pool,
                    &mut self.registry,
                    &params(),
                    inputs,
                    Some(resources),
                )
                .unwrap();
            node.encode(&ctx.device, &mut encoder, &input.texture, &output.texture)
                .unwrap();
            for (t, stage) in probes.iter().zip([
                MakeupCheckpoint::BeforeEyeRed,
                MakeupCheckpoint::AfterEyeRed,
            ]) {
                node.encode_checkpoint(
                    &ctx.device,
                    &mut encoder,
                    &input.texture,
                    &t.texture,
                    stage,
                )
                .unwrap();
            }
            ctx.queue.submit([encoder.finish()]);
            drop(node);
        } else {
            let inputs = MakeupTileInputs {
                full_source: FULL,
                producer: producer(),
                mask_owner: &ctx.device,
                masks,
                poses: Some(poses()),
                eye_highlight: None,
            };
            let wrap = |t, window| MakeupTileTexture::new(&ctx.device, t, window);
            let images = MakeupTileImages {
                source: wrap(&input.texture, p.source_window),
                source_fields: wrap(&fields.texture, p.source_window),
                output: wrap(&output.texture, p.output_window),
                resources,
                resource_owner: &ctx.device,
            };
            let node = factory
                .prepare(
                    &mut self.pool,
                    &mut self.registry,
                    p,
                    &params(),
                    inputs,
                    images,
                    &reservation,
                )
                .unwrap();
            node.encode(&ctx.device, &mut encoder, &producer(), |_| Ok(()))
                .unwrap();
            for (t, stage) in probes.iter().zip([
                MakeupCheckpoint::BeforeEyeRed,
                MakeupCheckpoint::AfterEyeRed,
            ]) {
                node.encode_checkpoint(&mut encoder, wrap(&t.texture, p.output_window), stage)
                    .unwrap();
            }
            ctx.queue.submit([encoder.finish()]);
            drop(node);
        }
        let result = Rendered {
            main: read(ctx, &output.texture),
            raw: if checkpoints {
                read(ctx, &scratch[0].texture)
            } else {
                vec![]
            },
            horizontal: if checkpoints {
                read(ctx, &scratch[1].texture)
            } else {
                vec![]
            },
            probes: probes.iter().map(|t| read(ctx, &t.texture)).collect(),
        };
        for (i, px) in result
            .main
            .chunks_exact(bpp(&output.texture) as usize)
            .enumerate()
        {
            let [x, y] = [
                p.output_window.origin[0] + i as u32 % p.output_window.extent[0],
                p.output_window.origin[1] + i as u32 / p.output_window.extent[0],
            ];
            let expected = pixel(x, y)[3];
            if p.boundary.output_format() == wgpu::TextureFormat::Rgba32Float {
                assert_eq!(
                    &px[12..16],
                    &expected.to_le_bytes(),
                    "native alpha at {x},{y}"
                );
            } else {
                assert_eq!(
                    &px[6..8],
                    &half::f16::from_f32(expected).to_le_bytes(),
                    "legacy alpha at {x},{y}"
                );
            }
        }
        for t in probes
            .into_iter()
            .chain(scratch)
            .chain([input, fields, output])
        {
            self.pool.discard(t);
        }
        drop(reservation);
        ctx.check().unwrap();
        result
    }
}
struct Rendered {
    main: Vec<u8>,
    raw: Vec<u8>,
    horizontal: Vec<u8>,
    probes: Vec<Vec<u8>>,
}
