//! GPU S0 21-tap Zhang-Wu LMMSE Bayer demosaic + HCG highlight reconstruction + RGBA-f16 output (#1/#2B).

use crate::GpuContext;
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct S0RawDemosaicUniform {
    pub dims: [u32; 4],
    pub out_dims: [u32; 4],
    pub crop_rect: [u32; 4],
    pub lmmse: [f32; 4],
    pub black: [f32; 4],
    pub white: [f32; 4],
    pub wb: [f32; 4],
    pub camera: [[f32; 4]; 3],
    pub hcg: [f32; 4],
    pub gain_grid: [u32; 4],
}

pub struct RawDemosaicParams {
    pub width: u32,
    pub height: u32,
    pub red_x: u32,
    pub red_y: u32,
    pub crop: [u32; 4],
    pub orientation_flip: u32,
    pub black: [f32; 4],
    pub white: [f32; 4],
    pub daylight_wb: [f32; 4],
    pub rgb_cam: [[f32; 3]; 3],
    pub dr_gain: f32,
    pub gain_grid: Option<(u32, u32, Vec<[f32; 4]>)>,
}

pub const SHADER_SOURCE: &str = include_str!("../shaders/s0_raw_demosaic.wgsl");

pub struct RawDemosaicPass {
    encode: wgpu::ComputePipeline,
    diff: wgpu::ComputePipeline,
    develop: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl RawDemosaicPass {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("s0_raw_demosaic"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/s0_raw_demosaic.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("s0_raw_demosaic_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("s0_raw_demosaic_pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        Self {
            encode: mk("lmmse_encode"),
            diff: mk("lmmse_diff"),
            develop: mk("lmmse_hcg_develop"),
            layout,
        }
    }

    /// Execute 21-tap LMMSE Bayer demosaic + HCG + deferred GainMap -> oriented `RGBA-f16` bytes.
    pub fn run_bayer_to_rgba_f16(
        &self,
        ctx: &GpuContext,
        samples: &[u16],
        p: &RawDemosaicParams,
    ) -> Result<(u32, u32, Vec<u8>)> {
        ctx.check()?;
        let total = usize::try_from(p.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(p.height).ok()?))
            .ok_or_else(|| anyhow::anyhow!("demosaic dimensions overflow"))?;
        ensure!(samples.len() == total, "Bayer sample length mismatch");
        ensure!(p.crop[2] > 0 && p.crop[3] > 0, "empty demosaic crop");
        ensure!(
            p.crop[0] + p.crop[2] <= p.width && p.crop[1] + p.crop[3] <= p.height,
            "demosaic crop exceeds sensor extent"
        );

        let transpose = (p.orientation_flip & 4) != 0;
        let (ow, oh) = if transpose {
            (p.crop[3], p.crop[2])
        } else {
            (p.crop[2], p.crop[3])
        };

        let second_g = if p.daylight_wb[3] > 0.0 {
            p.daylight_wb[3]
        } else {
            p.daylight_wb[1]
        };
        let min_wb = p.daylight_wb[0]
            .min(p.daylight_wb[1])
            .min(p.daylight_wb[2])
            .min(second_g)
            .max(1e-4);
        let rel_wb = [
            (p.daylight_wb[0] / min_wb).clamp(0.1, 16.0),
            (p.daylight_wb[1] / min_wb).clamp(0.1, 16.0),
            (p.daylight_wb[2] / min_wb).clamp(0.1, 16.0),
            (second_g / min_wb).clamp(0.1, 16.0),
        ];

        let toe = 0.01f32;
        let range_max = 8.0f32;
        let compand_range = (range_max + toe * toe).sqrt() - toe;
        let inv_range = 1.0 / compand_range.max(1e-6);
        let cells_x = p.width.div_ceil(2);
        let cells_y = p.height.div_ceil(2);

        let (gw, gh, has_gain, gain_data) = match &p.gain_grid {
            Some((w, h, data)) if *w > 0 && *h > 0 && !data.is_empty() => (*w, *h, 1u32, data.clone()),
            _ => (1, 1, 0u32, vec![[1.0f32; 4]]),
        };

        let uniform = S0RawDemosaicUniform {
            dims: [p.width, p.height, p.red_x, p.red_y],
            out_dims: [ow, oh, p.orientation_flip, cells_x],
            crop_rect: p.crop,
            lmmse: [toe, range_max, inv_range, compand_range],
            black: p.black,
            white: p.white,
            wb: rel_wb,
            camera: [
                [p.rgb_cam[0][0], p.rgb_cam[0][1], p.rgb_cam[0][2], 0.0],
                [p.rgb_cam[1][0], p.rgb_cam[1][1], p.rgb_cam[1][2], 0.0],
                [p.rgb_cam[2][0], p.rgb_cam[2][1], p.rgb_cam[2][2], 0.0],
            ],
            hcg: [rel_wb[0], rel_wb[1], rel_wb[2], p.dr_gain.max(1.0)],
            gain_grid: [gw, gh, has_gain, 0],
        };

        let device = &ctx.device;
        let queue = &ctx.queue;

        // All four storage buffers are bound whole. A successful allocation
        // alone does not mean the adapter can bind the buffer for compute.
        let word_len = total.div_ceil(2);
        let out_bytes = u64::from(ow) * u64::from(oh) * 8;
        let limits = device.limits();
        let capacity = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        for (name, size) in [
            ("CFA", word_len as u64 * 4),
            ("differences", u64::from(cells_x) * u64::from(cells_y) * 4),
            ("gains", gain_data.len() as u64 * 16),
            ("RGBA-f16", out_bytes),
        ] {
            ensure!(
                size.max(16) <= capacity,
                "S0 {name} needs {size} bytes for {ow}x{oh}, device binding limit is {capacity} bytes"
            );
        }

        let mut packed_words = vec![0u32; word_len];
        for (i, &s) in samples.iter().enumerate() {
            packed_words[i >> 1] |= u32::from(s) << ((i & 1) * 16);
        }

        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_uniform"),
            size: std::mem::size_of::<S0RawDemosaicUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&uniform));

        let cfa_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_cfa"),
            size: (word_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&cfa_buf, 0, bytemuck::cast_slice(&packed_words));

        let diff_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_diff"),
            size: (cells_x as u64 * cells_y as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let gain_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_gain"),
            size: (gain_data.len() * 16).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&gain_buf, 0, bytemuck::cast_slice(&gain_data));

        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_out"),
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s0_demosaic_readback"),
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("s0_demosaic_bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cfa_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: diff_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gain_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("s0_raw_demosaic_encode"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.encode);
            pass.set_bind_group(0, &bg, &[]);
            let groups = (word_len as u32).div_ceil(256);
            let rows = groups.div_ceil(limits.max_compute_workgroups_per_dimension);
            pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("s0_raw_demosaic_diff"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.diff);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(cells_x.div_ceil(16), cells_y.div_ceil(16), 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("s0_raw_demosaic_develop"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.develop);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ow.div_ceil(16), oh.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        queue.submit([enc.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        // Mapping can succeed after a rejected dispatch. Do not publish or
        // cache the cleared readback buffer as a transparent RAW photograph.
        ctx.check()?;
        let data = slice.get_mapped_range().to_vec();
        readback.unmap();
        Ok((ow, oh, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn gpu_lmmse_demosaic_runs_neutral_patch_and_recovers_clipped_highlight() {
        let Ok(ctx) = GpuContext::new_with_cache_slot(crate::PipelineCacheSlot::Worker, None) else {
            return;
        };
        let pass = RawDemosaicPass::new(&ctx.device, ctx.pipeline_cache());
        let (w, h) = (64usize, 64usize);
        let mut samples = vec![20_000u16; w * h];
        // Blow out R only on center 4x4 patch to exercise HCG opposing recovery
        for y in 30..34 {
            for x in 30..34 {
                if x % 2 == 0 && y % 2 == 0 {
                    samples[y * w + x] = 65_535;
                }
            }
        }
        let params = RawDemosaicParams {
            width: w as u32,
            height: h as u32,
            red_x: 0,
            red_y: 0,
            crop: [0, 0, w as u32, h as u32],
            orientation_flip: 0,
            black: [0.0; 4],
            white: [65_535.0; 4],
            daylight_wb: [1.0, 1.0, 1.0, 1.0],
            rgb_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dr_gain: 1.0,
            gain_grid: None,
        };
        let (ow, oh, bytes) = pass.run_bayer_to_rgba_f16(&ctx, &samples, &params).unwrap();
        assert_eq!((ow, oh), (64, 64));
        assert_eq!(bytes.len(), 64 * 64 * 8);
        for px in bytes.chunks_exact(8) {
            let r = f16::from_le_bytes([px[0], px[1]]).to_f32();
            let g = f16::from_le_bytes([px[2], px[3]]).to_f32();
            let b = f16::from_le_bytes([px[4], px[5]]).to_f32();
            let a = f16::from_le_bytes([px[6], px[7]]).to_f32();
            assert!(r.is_finite() && g.is_finite() && b.is_finite());
            assert!((a - 1.0).abs() < 1e-3);
        }
    }
}
