use super::engine::{
    export::{
        moisture_pyramid::*, portrait_checkpoint::*, SourceDescriptor, SourceReader, SourceWindow,
    },
    passes::portrait_beauty::{
        correction::CorrectionKey,
        moisture::{MoistureParams, MoisturePlan},
        resource_plan::MaskCoverage,
    },
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Mutex,
};
use wgpu::util::DeviceExt;
pub fn root() -> PathBuf {
    std::env::var_os("PM_MOISTURE_PYRAMID_QA").map(PathBuf::from).unwrap_or_else(||
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/moisture-pyramid"))
}
pub fn epoch(w: u32, h: u32) -> PyramidEpoch {
    PyramidEpoch {
        prepared: CheckpointEpoch {
            key: CorrectionKey {
                source_id: 7,
                source_revision: 2,
                mask_revision: 3,
                geometry_revision: 4,
                repair_revision: 5,
                canvas: [w, h],
            },
            analysis_revision: 6,
            prepared_revision: 8,
            mip_level: 0,
            mip_revision: 9,
            mip_extent: RenderExtent {
                width: w,
                height: h,
            },
        },
        working_revision: 10,
        upstream_params: [11; 32],
        upstream_arithmetic: [12; 32],
    }
}
pub fn plan(e: PyramidEpoch, edge: u32) -> PyramidPlan {
    let [w, h] = e.prepared.key.canvas;
    let native = MoisturePlan::new(
        w,
        h,
        &MoistureParams {
            face_amount: 50.,
            ..Default::default()
        },
        MaskCoverage::Present,
    )
    .unwrap();
    PyramidPlan::new(e, edge, &native).unwrap()
}
#[derive(Default)]
pub struct Ledger {
    pub state: Mutex<(u64, u64)>,
    pub limits: Mutex<(u64, u64)>,
}
impl Ledger {
    pub fn unlimited() -> Self {
        Self {
            state: Mutex::new((0, 0)),
            limits: Mutex::new((u64::MAX, u64::MAX)),
        }
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let limits = *self.limits.lock().unwrap();
        ensure!(
            m.host_bytes <= limits.0.saturating_sub(state.0)
                && m.spool_bytes <= limits.1.saturating_sub(state.1),
            "injected shared ledger host/disk OOM"
        );
        state.0 += m.host_bytes;
        state.1 += m.spool_bytes;
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        let mut state = self.state.lock().unwrap();
        state.0 -= m.host_bytes;
        state.1 -= m.spool_bytes;
    }
}
pub struct FileSource {
    pub file: File,
    pub descriptor: SourceDescriptor,
    pub reads: u64,
    pub max_pixels: u64,
    pub fail_after: Option<u64>,
    pub revise_after: Option<u64>,
}
impl FileSource {
    pub fn new(path: &Path, e: &PyramidEpoch) -> Self {
        Self {
            file: File::open(path).unwrap(),
            descriptor: e.working_descriptor(),
            reads: 0,
            max_pixels: 0,
            fail_after: None,
            revise_after: None,
        }
    }
}
impl SourceReader for FileSource {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.reads += 1;
        ensure!(
            self.fail_after != Some(self.reads),
            "injected working IO failure"
        );
        self.max_pixels = self.max_pixels.max(w.extent.pixels());
        w.validate(self.descriptor.extent)?;
        ensure!(
            d.len() == w.extent.pixels() as usize * 4,
            "test source size"
        );
        for (dy, row) in d.chunks_exact_mut(w.extent.width as usize * 4).enumerate() {
            self.file.seek(SeekFrom::Start(
                ((u64::from(w.origin[1]) + dy as u64) * u64::from(self.descriptor.extent.width)
                    + u64::from(w.origin[0]))
                    * 4,
            ))?;
            self.file.read_exact(row)?;
        }
        if self.revise_after == Some(self.reads) {
            self.descriptor.identity.1 += 1;
        }
        Ok(())
    }
}
pub fn directory(path: &Path) -> PathBuf {
    fs::create_dir_all(path).unwrap();
    assert!(
        fs::read_dir(path).unwrap().next().is_none(),
        "private test directory contains old files: {}",
        path.display()
    );
    path.to_owned()
}
pub fn read_tile(path: &Path, full: RenderExtent, w: SourceWindow) -> Vec<u8> {
    let mut file = File::open(path).unwrap();
    let mut bytes = vec![0; w.extent.pixels() as usize * 8];
    for (dy, row) in bytes
        .chunks_exact_mut(w.extent.width as usize * 8)
        .enumerate()
    {
        file.seek(SeekFrom::Start(
            ((u64::from(w.origin[1]) + dy as u64) * u64::from(full.width) + u64::from(w.origin[0]))
                * 8,
        ))
        .unwrap();
        file.read_exact(row).unwrap();
    }
    bytes
}
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct U {
    size: [u32; 4],
    ab: [u32; 4],
    cd: [u32; 4],
    canvas: [u32; 4],
    controls: [f32; 4],
}
unsafe impl bytemuck::Zeroable for U {}
unsafe impl bytemuck::Pod for U {}
/// Comparison-only whole-GPU production source. Runtime under test never calls this.
pub fn whole(ctx: &GpuContext, dir: &Path, w: u32, h: u32, stages: &[PyramidStage; 5]) {
    let source = super::engine::passes::portrait_beauty::moisture::byte_shader_sources()[0].clone();
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unchanged whole-GPU oracle"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipelines = ["build", "down"].map(|name| {
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
    });
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("whole oracle working bytes"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Uint,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        texture.as_image_copy(),
        &fs::read(dir.join("working.rgba8")).unwrap(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        texture.size(),
    );
    let view = texture.create_view(&Default::default());
    let mut previous: Option<wgpu::Buffer> = None;
    for (lv, s) in stages.iter().enumerate() {
        let bytes = s.extent.pixels() * 8;
        let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oracle packed level"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oracle packed read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input = if lv == 0 {
            RenderExtent {
                width: 1,
                height: 1,
            }
        } else {
            stages[lv - 1].extent
        };
        let u = U {
            size: [s.extent.width, s.extent.height, lv as u32, 0],
            ab: [input.width, input.height, 1, 1],
            cd: [1; 4],
            canvas: [w, h, stages[0].extent.width, stages[0].extent.height],
            controls: [0.; 4],
        };
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: uniform.as_entire_binding(),
            },
        ];
        if let Some(p) = &previous {
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: p.as_entire_binding(),
            });
        } else {
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&view),
            });
        }
        let pipeline = &pipelines[usize::from(lv > 0)];
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(s.extent.width.div_ceil(8), s.extent.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
        ctx.queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range();
        fs::write(
            dir.join(format!("stage-{lv}.whole-gpu.native2word")),
            &mapped,
        )
        .unwrap();
        drop(mapped);
        read.unmap();
        previous = Some(out);
    }
    ctx.check().unwrap();
}

/// QA artifacts are copied from the bounded reader, never a private backing path.
pub fn write_spool_tile(file: &mut File, extent: RenderExtent, window: SourceWindow, bpp: usize, bytes: &[u8]) {
    use std::io::Write;
    assert_eq!(bytes.len(),window.extent.pixels() as usize*bpp);
    for (dy,row) in bytes.chunks_exact(window.extent.width as usize*bpp).enumerate() {
        file.seek(SeekFrom::Start(((u64::from(window.origin[1])+dy as u64)*u64::from(extent.width)+u64::from(window.origin[0]))*bpp as u64)).unwrap();
        file.write_all(row).unwrap();
    }
}
