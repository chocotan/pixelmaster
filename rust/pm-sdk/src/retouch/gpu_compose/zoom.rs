//! Resident correction for source-rendered zoom crops. Shrinking stays on the area sampler.
use super::{prepare_hd_rois, FlyawayGuide, Frame, HighResRoiDetail};
use crate::retouch::registry::StageId;
use wgpu::util::DeviceExt;

const PARAM_BYTES: usize = 48;
const ROI_BYTES: usize = 32;
const MAX_BYTES: usize = 128 * 1024 * 1024;

pub(crate) struct ZoomProjector {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    data: wgpu::Buffer,
    size: [u32; 2],
    roi_count: u32,
    flyaway_scale: f32,
}

impl ZoomProjector {
    pub(crate) fn new(
        device: &wgpu::Device,
        reference: &[u8],
        base: &[u8],
        canonical: &Frame,
        hd: &[HighResRoiDetail<'_>],
        flyaway: Option<FlyawayGuide<'_>>,
    ) -> Option<Self> {
        let size = [canonical.width, canonical.height];
        let plane = (size[0] as usize)
            .checked_mul(size[1] as usize)?
            .checked_mul(4)?;
        let limits = device.limits();
        if plane == 0
            || canonical.rgba.len() != plane
            || reference.len() != plane
            || base.len() != plane
            || limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 4
            || limits.max_non_sampler_bindings < 4
            || limits.max_storage_buffers_per_shader_stage < 1
            || limits.max_storage_textures_per_shader_stage < 1
            || limits.max_sampled_textures_per_shader_stage < 1
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < PARAM_BYTES as u32
            || limits.max_compute_invocations_per_workgroup < 64
            || limits.max_compute_workgroup_size_x < 8
            || limits.max_compute_workgroup_size_y < 8
            || limits.max_compute_workgroup_size_z < 1
            || limits.max_compute_workgroups_per_dimension
                < limits.max_texture_dimension_2d.div_ceil(8)
        {
            return None;
        }
        let budget = (MAX_BYTES - PARAM_BYTES)
            .min(limits.max_storage_buffer_binding_size as usize)
            .min(usize::try_from(limits.max_buffer_size).unwrap_or(usize::MAX));
        // Preflight all faces before prepare_hd_rois allocates any padded RGB patches.
        let mut bytes = plane.checked_mul(2)?;
        let mut count = 0;
        for detail in hd {
            let super::hd_roi::HighResRoiSource::Gpu512(batch, _) = detail.source else {
                return None;
            };
            let is_qyg = detail.stage_id == StageId::FaceDeoil;
            let is_quzhi = detail.stage_id == StageId::FaceMole;
            for (entry, &[l, t, r, b]) in batch.deltas.iter().zip(&batch.full_roi_rects) {
                let w = r.saturating_sub(l) as usize;
                let h = b.saturating_sub(t) as usize;
                let has_super_res = entry.edge > w.max(h);
                if w == 0 || h == 0 || (!has_super_res && !is_qyg && !is_quzhi) {
                    continue;
                }
                if entry.edge > 1024 || r > size[0] || b > size[1] {
                    return None;
                }
                let pixels = entry.edge * entry.edge;
                if entry.delta_512.len() != 3 * pixels || entry.mask_512.len() != pixels {
                    return None;
                }
                if count == 0 {
                    bytes = bytes.checked_add(plane)?; // L1 gain is only needed with HD.
                }
                let padded_bytes = if has_super_res { (w + 2) * (h + 2) * 12 } else { 0 };
                bytes = bytes.checked_add(ROI_BYTES + pixels * 16 + padded_bytes)?;
                if bytes > budget {
                    return None;
                }
                count += 1;
            }
        }
        if bytes > budget || limits.max_buffer_size < PARAM_BYTES as u64 {
            return None;
        }
        let rois = prepare_hd_rois(hd, 0.0, 0.0, size[0] as f64, size[1] as f64);
        if rois.len() != count {
            return None;
        }
        // Packed RGBA8 planes, then fixed-size ROI descriptors (word offsets), then f32 data.
        let mut packed = Vec::with_capacity(bytes);
        packed.extend_from_slice(reference);
        // The reference texture only supplies RGB. The output alpha always comes
        // from the live source, so we can reuse the fourth byte in this GPU copy.
        let mut flyaway_scale = 0.;
        if let Some(guide) = flyaway {
            if guide.coverage.len() != plane / 4 {
                return None;
            }
            for (pixel, weight) in packed.chunks_exact_mut(4).zip(guide.coverage) {
                pixel[3] = *weight;
            }
            flyaway_scale = guide.scale;
        }
        packed.extend_from_slice(&canonical.rgba);
        if count != 0 {
            packed.extend_from_slice(base);
        }
        let headers = packed.len();
        packed.resize(headers + count * ROI_BYTES, 0);
        for (i, roi) in rois.into_iter().enumerate() {
            let [l, t, r, b] = roi.rect;
            let divisor = if roi.mask_div_080 { 0.8f32 } else { 1.0 };
            let edge_flags = (roi.edge as u32)
                | (u32::from(roi.has_super_res) << 16)
                | (u32::from(roi.is_qyg_glint) << 17)
                | (u32::from(roi.is_quzhi_dark_core) << 18);
            let words = [
                l,
                t,
                r,
                b,
                edge_flags,
                roi.degree.to_bits(),
                divisor.to_bits(),
                (packed.len() / 4) as u32,
            ];
            let start = headers + i * ROI_BYTES;
            for (word, dst) in words.iter().zip(packed[start..].chunks_exact_mut(4)) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            for plane in [roi.delta.as_ref(), roi.mask.as_ref(), roi.canon_padded.as_slice()] {
                packed.extend(plane.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        debug_assert_eq!(packed.len(), bytes);
        let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("retouch zoom cache"),
            contents: &packed,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("retouch zoom"),
            source: wgpu::ShaderSource::Wgsl(include_str!("zoom.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("retouch zoom"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            layout: pipeline.get_bind_group_layout(0),
            pipeline,
            data,
            size,
            roi_count: count as u32,
            flyaway_scale,
        })
    }

    pub(crate) fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) {
        let [w, h] = self.size;
        let hd = w as f64 / (canvas[0] as f64) < 0.999 || h as f64 / (canvas[1] as f64) < 0.999;
        let exact_coords =
            (0..2).all(|i| 2 * canvas[i] as u64 * self.size[i] as u64 <= u32::MAX as u64);
        let words = [
            w,
            h,
            canvas[0],
            canvas[1],
            origin[0],
            origin[1],
            if hd { self.roi_count } else { 0 },
            u32::from(exact_coords),
            if hd { self.flyaway_scale.to_bits() } else { 0 },
        ];
        let mut params = [0; PARAM_BYTES];
        for (word, bytes) in words.iter().zip(params.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        // Each dispatch owns its viewport; concurrent callers never overwrite each other's origin.
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("retouch zoom viewport"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let input = src.create_view(&Default::default());
        let output = dst.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("retouch zoom"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&input),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&output),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("retouch zoom"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(dst.width().div_ceil(8), dst.height().div_ceil(8), 1);
        }
        queue.submit([encoder.finish()]);
    }
}
