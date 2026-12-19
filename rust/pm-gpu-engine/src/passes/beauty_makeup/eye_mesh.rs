//! S6 uses the S1 inverse source field to rasterize both eyes in the same space on every tile.
use super::eyelight_assets::{Asset, Cache};
use crate::{
    texture_pool::{ExternalReservation, TexturePool},
    uniforms::makeup::MakeupUniform,
    GpuContext,
};
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use pm_render_contract::eye_material::EyelightBank;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mesh {
    bounds: [f32; 4],
    // Proxy extent, template units per proxy pixel, normalized gain.
    scale: [f32; 4],
    transform: [f32; 4],
    vertices: [[f32; 4]; 49],
    lid: [[f32; 2]; 24],
    triangles: [u32; 72],
}

pub(super) struct Bindings {
    asset: Arc<Asset>,
    buffer: wgpu::Buffer,
    _charge: ExternalReservation,
}

impl Bindings {
    pub fn prepare(
        ctx: &GpuContext,
        pool: &mut TexturePool,
        cache: &Cache,
        params: pm_render_contract::eye_material::EyeMaterialParams,
        packed: &mut MakeupUniform,
        bank: Option<&EyelightBank>,
        selection: super::ActiveFace,
    ) -> Result<Self> {
        let mut meshes = Vec::new();
        if let Some(bank) = bank.filter(|_| params.active()) {
            let (s, c) = params.rotation.to_radians().sin_cos();
            let transform = [c, s, params.offset[0] / 200., -params.offset[1] / 200.];
            let [w, h] = bank.extent().map(|v| v as f32);
            for eye in bank.eyes() {
                let gain = params.amount * params.gains[eye.side as usize];
                if gain <= 0. || matches!(selection, super::ActiveFace::Index(id) if id != eye.face)
                {
                    continue;
                }
                let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                let vertices = std::array::from_fn(|i| {
                    let [x, y] = eye.vertices[i];
                    bounds = [
                        bounds[0].min(x),
                        bounds[1].min(y),
                        bounds[2].max(x),
                        bounds[3].max(y),
                    ];
                    [x, y, eye.uv[i][0], eye.uv[i][1]]
                });
                let triangles = std::array::from_fn(|i| {
                    let t = &eye.indices[i * 3..];
                    u32::from(t[0]) | (u32::from(t[1]) << 8) | (u32::from(t[2]) << 16)
                });
                meshes.push(Mesh {
                    bounds,
                    transform,
                    scale: [w, h, 110. / eye.radius, gain],
                    vertices,
                    lid: eye.lid,
                    triangles,
                });
            }
        }
        packed.eye_hl[1] = meshes.len() as u32;
        let id = if meshes.is_empty() {
            meshes.push(Mesh::zeroed());
            0
        } else {
            params.preset
        };
        let data = bytemuck::cast_slice(&meshes);
        let limits = ctx.device.limits();
        ensure!(
            data.len() as u64 <= limits.max_buffer_size
                && data.len() <= limits.max_storage_buffer_binding_size as usize,
            "S6 eyelight mesh exceeds device limits"
        );
        let charge = pool.reserve_external(data.len() as u64)?;
        let asset = cache.acquire(ctx, pool, id)?;
        let buffer = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("S6 iris XY/UV, eyelid contours and triangles"),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            });
        Ok(Self {
            asset,
            buffer,
            _charge: charge,
        })
    }

    pub fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 3] {
        [
            wgpu::BindGroupEntry {
                binding: 11,
                resource: self.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&self.asset.view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::Sampler(&self.asset.sampler),
            },
        ]
    }
}
