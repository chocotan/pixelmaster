//! Final display resize of already quantized RGBA8, using the SDK's separable area/byte bilinear contract.
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Span {
    lo: u32,
    hi: u32,
    first: f32,
    last: f32,
    inv: f32,
    fixed: u32,
}

fn axis_spans(src: u32, dst: u32) -> Vec<Span> {
    (0..dst)
        .map(|d| {
            if dst < src {
                let scale = src as f64 / dst as f64;
                let start = d as f64 * scale;
                let end = (d + 1) as f64 * scale;
                let lo = (start.floor() as u32).min(src - 1);
                let hi = ((end - 1e-9).floor().max(0.0) as u32).min(src - 1);
                Span {
                    lo,
                    hi,
                    first: (((lo + 1) as f64).min(end) - start) as f32,
                    last: if hi > lo {
                        (end - hi as f64) as f32
                    } else {
                        0.0
                    },
                    inv: (1.0 / scale) as f32,
                    fixed: 0,
                }
            } else {
                let p =
                    ((d as f64 + 0.5) * src as f64 / dst as f64 - 0.5).clamp(0.0, (src - 1) as f64);
                let lo = p.floor() as u32;
                let t = (p - lo as f64) as f32;
                Span {
                    lo,
                    hi: (lo + 1).min(src - 1),
                    first: 1.0 - t,
                    last: t,
                    inv: 1.0,
                    fixed: ((p - lo as f64) * 256.0).round() as u32,
                }
            }
        })
        .collect()
}

pub(crate) struct RetouchRgba8ResizePass {
    horizontal: wgpu::ComputePipeline,
    vertical: wgpu::ComputePipeline,
    upscale: wgpu::ComputePipeline,
    project_residual: wgpu::ComputePipeline,
}

impl RetouchRgba8ResizePass {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchRgba8ResizePass"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/retouch_rgba8_resize.wgsl").into(),
            ),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        let pass = Self {
            horizontal: pipeline("resize_horizontal"),
            vertical: pipeline("resize_vertical"),
            upscale: pipeline("resize_upscale"),
            project_residual: pipeline("project_residual"),
        };
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchRgba8ResizePass validation failed: {error}");
        }
        Ok(pass)
    }

    /// Match the settled viewport: shrink the signed correction only. The
    /// viewport's own source render supplies the actual pixels and alpha.
    pub(crate) fn encode_residual(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        canonical: &wgpu::Texture,
        reference: &wgpu::Texture,
        source: &wgpu::Texture,
        dst: &wgpu::Texture,
    ) -> Result<()> {
        ensure!(
            canonical.size() == reference.size()
                && source.size() == dst.size()
                && dst.width() <= canonical.width()
                && dst.height() <= canonical.height(),
            "display residual requires matching canonical and display pairs"
        );
        let inputs = [canonical, reference, source];
        ensure!(
            dst.format() == wgpu::TextureFormat::Rgba8Unorm
                && dst.usage().contains(wgpu::TextureUsages::STORAGE_BINDING)
                && inputs.iter().all(|&t| {
                    t != dst && t.format() == wgpu::TextureFormat::Rgba8Unorm
                        && t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                }),
            "display residual requires sampled RGBA8 inputs and a distinct RGBA8 output"
        );
        let views = [canonical, dst, reference, source].map(|t| t.create_view(&Default::default()));
        let bindings = [0, 2, 6, 7];
        let entries = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
            binding: bindings[i],
            resource: wgpu::BindingResource::TextureView(&views[i]),
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Retouch display residual"),
            layout: &self.project_residual.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Retouch display residual"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.project_residual);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(dst.width().div_ceil(8), dst.height().div_ceil(8), 1);
        Ok(())
    }

    pub(crate) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        scratch: Option<&wgpu::Texture>,
    ) -> Result<()> {
        let dims = [src.width(), src.height(), dst.width(), dst.height()];
        ensure!(
            dims.iter().all(|&n| n > 0),
            "RGBA8 resize requires nonempty extents"
        );
        ensure!(
            src != dst,
            "RGBA8 resize source and destination must not alias"
        );
        ensure!(
            src.format() == wgpu::TextureFormat::Rgba8Unorm
                && dst.format() == wgpu::TextureFormat::Rgba8Unorm,
            "RGBA8 resize must follow RGBA8 quantization"
        );
        ensure!(
            src.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RGBA8 resize texture usage mismatch"
        );
        let mut spans = axis_spans(dims[0], dims[2]);
        spans.extend(axis_spans(dims[1], dims[3]));
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Retouch display resize spans"),
            contents: bytemuck::cast_slice(&spans),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Retouch display resize extents"),
            contents: bytemuck::cast_slice(&dims),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src.create_view(&Default::default());
        let dst_view = dst.create_view(&Default::default());
        let shared = [
            wgpu::BindGroupEntry {
                binding: 3,
                resource: weights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniform.as_entire_binding(),
            },
        ];
        let mut dispatch = |pipeline: &wgpu::ComputePipeline,
                            textures: &[wgpu::BindGroupEntry<'_>],
                            w: u32,
                            h: u32| {
            let entries: Vec<_> = textures.iter().chain(&shared).cloned().collect();
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RetouchRgba8ResizePass::bind"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RetouchRgba8ResizePass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        };
        if dims[2] < dims[0] || dims[3] < dims[1] {
            let scratch =
                scratch.ok_or_else(|| anyhow::anyhow!("RGBA8 area resize requires f32 scratch"))?;
            ensure!(
                (scratch.width(), scratch.height(), scratch.format())
                    == (dims[2], dims[1], wgpu::TextureFormat::Rgba32Float),
                "RGBA8 resize scratch extent/format mismatch"
            );
            ensure!(
                scratch.usage().contains(
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING
                ),
                "RGBA8 resize scratch texture usage mismatch"
            );
            let scratch_view = scratch.create_view(&Default::default());
            dispatch(
                &self.horizontal,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&scratch_view),
                    },
                ],
                dims[2],
                dims[1],
            );
            dispatch(
                &self.vertical,
                &[
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&scratch_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                ],
                dims[2],
                dims[3],
            );
        } else {
            dispatch(
                &self.upscale,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                ],
                dims[2],
                dims[3],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an explicitly selected GPU; validates texture formats without model inference"]
    fn gpu_output_resize_rejects_unquantized_or_reinterpreted_formats() -> Result<()> {
        let ctx = crate::GpuContext::new()?;
        eprintln!("display resize format validation device={:?}", ctx.identity);
        let pass = RetouchRgba8ResizePass::new(&ctx.device, None)?;
        let texture = |format, width, height, usage| {
            ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("display resize format test"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let src = texture(
            wgpu::TextureFormat::Rgba8Unorm,
            7,
            5,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let dst = texture(
            wgpu::TextureFormat::Rgba8Unorm,
            3,
            2,
            wgpu::TextureUsages::STORAGE_BINDING,
        );
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for format in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureFormat::R8Unorm,
        ] {
            let bad_src = texture(format, 7, 5, wgpu::TextureUsages::TEXTURE_BINDING);
            let bad_dst = texture(format, 3, 2, wgpu::TextureUsages::TEXTURE_BINDING);
            for (source, destination) in [(&bad_src, &dst), (&src, &bad_dst)] {
                let error = pass
                    .encode(&ctx.device, &mut encoder, source, destination, None)
                    .unwrap_err();
                assert!(
                    error.to_string().contains("follow RGBA8 quantization"),
                    "{error}"
                );
            }
            eprintln!("rejected source/output format={format:?}");
        }
        for format in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let scratch = texture(format, 3, 5, wgpu::TextureUsages::TEXTURE_BINDING);
            let error = pass
                .encode(&ctx.device, &mut encoder, &src, &dst, Some(&scratch))
                .unwrap_err();
            assert!(
                error.to_string().contains("scratch extent/format mismatch"),
                "{error}"
            );
            eprintln!("rejected scratch format={format:?}");
        }
        ctx.check()?;
        Ok(())
    }

    #[test]
    fn spans_cover_noninteger_area_and_one_pixel_bilinear() {
        let area = axis_spans(7, 3);
        assert_eq!((area[1].lo, area[1].hi), (2, 4));
        assert_eq!(area[1].first, (2.0 / 3.0) as f32);
        assert_eq!(area[1].last, (2.0 / 3.0) as f32);
        for s in axis_spans(1, 7) {
            assert_eq!((s.lo, s.hi, s.fixed), (0, 0, 0));
        }
        let module =
            naga::front::wgsl::parse_str(include_str!("../../shaders/retouch_rgba8_resize.wgsl"))
                .unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
