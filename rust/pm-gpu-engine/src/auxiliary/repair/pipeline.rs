use super::{GatheredPixel, PreparedRepair};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

/// Six caller-owned STORAGE buffers in ResourcePlan::buffers order. gather and
/// points additionally need COPY_DST; output COPY_SRC for optional readback.
pub struct RepairBuffers<'a> {
    pub gather: &'a wgpu::Buffer,
    pub points: &'a wgpu::Buffer,
    pub scratch: [&'a wgpu::Buffer; 3],
    pub output: &'a wgpu::Buffer,
}
impl RepairBuffers<'_> {
    fn all(&self) -> [&wgpu::Buffer; 6] {
        [
            self.gather,
            self.points,
            self.scratch[0],
            self.scratch[1],
            self.scratch[2],
            self.output,
        ]
    }
    fn validate(&self, prepared: &PreparedRepair, allowance: u64) -> Result<()> {
        prepared.plan.validate_allowance(allowance)?;
        let all = self.all();
        for (i, (buffer, required)) in all.iter().zip(prepared.plan.buffers()).enumerate() {
            ensure!(
                buffer.size() == required && buffer.usage().contains(wgpu::BufferUsages::STORAGE),
                "repair buffer {i} must have exact planned size and STORAGE usage"
            );
            ensure!(!all[..i].contains(buffer), "repair buffers must not alias");
        }
        Ok(())
    }
}
pub fn upload_inputs(
    queue: &wgpu::Queue,
    prepared: &PreparedRepair,
    buffers: &RepairBuffers<'_>,
    pixels: &[GatheredPixel],
    allowance: u64,
) -> Result<()> {
    buffers.validate(prepared, allowance)?;
    ensure!(
        pixels.len() as u64 * 32 == prepared.plan.gather_bytes
            && pixels
                .iter()
                .flat_map(|p| p.base.iter().chain(&p.sampled))
                .all(|v| v.is_finite()),
        "invalid gathered repair payload"
    );
    ensure!(
        buffers
            .gather
            .usage()
            .contains(wgpu::BufferUsages::COPY_DST)
            && buffers
                .points
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST),
        "repair uploads need COPY_DST"
    );
    queue.write_buffer(buffers.gather, 0, bytemuck::cast_slice(pixels));
    queue.write_buffer(buffers.points, 0, bytemuck::cast_slice(prepared.points()));
    Ok(())
}
pub struct RepairPass {
    layout: wgpu::BindGroupLayout,
    patch: [wgpu::ComputePipeline; 3],
    eye: [wgpu::ComputePipeline; 2],
    scores: wgpu::ComputePipeline,
    diagnostic: [wgpu::ComputePipeline; 4],
}
impl RepairPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let entries: Vec<_> = (0..7)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 6 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding < 2,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("independent repair buffers"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("independent repair"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let sources = super::shader_sources();
        let modules: Vec<_> = sources
            .iter()
            .map(|s| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("native repair algorithm"),
                    source: wgpu::ShaderSource::Wgsl((*s).into()),
                })
            })
            .collect();
        let make = |module: usize, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &modules[module],
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        Self {
            patch: [
                make(0, "difference"),
                make(0, "horizontal"),
                make(0, "pack_patch"),
            ],
            eye: [make(1, "detect"), make(1, "eye_patch")],
            scores: make(2, "scores"),
            diagnostic: [
                make(3, "horizontal"),
                make(3, "around"),
                make(3, "texture_horizontal"),
                make(3, "diagnostic"),
            ],
            layout,
        }
    }
    /// Records only; no submit, readback, atlas acceptance, revision change or DAG mutation.
    /// Publish patches only after caller GPU-error checks AND a fresh epoch comparison.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &PreparedRepair,
        current_epoch: super::RepairEpoch,
        buffers: &RepairBuffers<'_>,
        allowance: u64,
    ) -> Result<()> {
        ensure!(current_epoch == prepared.epoch, "stale prepared repair job");
        buffers.validate(prepared, allowance)?;
        for size in prepared.plan.buffers() {
            ensure!(
                size <= u64::from(device.limits().max_storage_buffer_binding_size),
                "repair buffer exceeds adapter binding limit"
            );
        }
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("typed repair controls"),
            usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::bytes_of(&prepared.params),
        });
        let mut entries: Vec<_> = buffers
            .all()
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: uniform.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("repair caller resources"),
            layout: &self.layout,
            entries: &entries,
        });
        let p = &prepared.params;
        let w = p.extent[0];
        let h = p.extent[1];
        let mut dispatch = |pipeline: &wgpu::ComputePipeline, w: u32, h: u32| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("repair algorithm stage"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        };
        match p.operation[3] {
            0 => {
                if p.operation[0] != 2 {
                    dispatch(&self.patch[0], p.gather[2] as u32, p.gather[3] as u32);
                    dispatch(&self.patch[1], w, p.gather[3] as u32);
                }
                dispatch(&self.patch[2], w, h);
            }
            1 => dispatch(&self.scores, 48, 1),
            2 => {
                dispatch(&self.eye[0], 1, 1);
                dispatch(&self.eye[1], w, h);
            }
            3 => dispatch(&self.patch[2], w, h),
            4 | 5 => {
                dispatch(
                    &self.diagnostic[0],
                    w + 2 * p.operation[2],
                    h + 2 * p.operation[2],
                );
                dispatch(
                    &self.diagnostic[1],
                    w + 2 * p.operation[2],
                    h + 2 * p.operation[2],
                );
                if p.operation[3] == 4 {
                    dispatch(&self.diagnostic[2], w, h + 2 * p.operation[2]);
                }
                dispatch(&self.diagnostic[3], w, h);
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}
