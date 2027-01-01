//! S6 uses the S1 inverse source field to rasterize eyes and lips in the same space on every tile.
use super::eyelight_assets::{Asset, Cache};
use crate::{
    texture_pool::{ExternalReservation, TexturePool},
    uniforms::makeup::MakeupUniform,
    GpuContext,
};
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use pm_render_contract::eye_material::EyelightBank;
use pm_render_contract::gpu_abi::MakeupSlotMask;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mesh {
    bounds: [f32; 4],
    // Proxy extent, template units per proxy pixel, normalized gain.
    scale: [f32; 4],
    transform: [f32; 4],
    mirror: [u32; 4], // Resolved per-eye U reflection, padded to the WGSL row alignment.
    vertices: [[f32; 4]; 49],
    lid: [[f32; 2]; 24],
    triangles: [u32; 72],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mouth {
    bounds: [f32; 4],
    // Slot, open state and proxy extent. A zero extent denotes an unbound mesh.
    metadata: [u32; 4],
    outer: [[f32; 2]; 36],
    inner: [[f32; 2]; 36],
    support: [[f32; 2]; 36],
}

pub(super) struct Bindings {
    asset: Arc<Asset>,
    buffer: wgpu::Buffer,
    mouths: wgpu::Buffer,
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
        // Paint protection can attenuate the selected skin bytes before upload,
        // so an exact comparison with the unprotected semantic bank can miss.
        // Recover only the SDK's explicit face-to-slot assignment. Never widen
        // selection to other people or remove the selected pixel mask.
        if let (super::ActiveFace::Index(face), Some(bank)) = (selection, bank) {
            if packed.flags[2..] == MakeupSlotMask::None.uniform_words() {
                let owners = bank
                    .eyes()
                    .iter()
                    .map(|e| (e.face, e.slot))
                    .chain(bank.lips().iter().map(|m| (m.face, m.slot)));
                let bits = owners
                    .filter(|&(owner, _)| owner == face)
                    .fold(0u64, |bits, (_, slot)| bits | (1u64 << slot));
                packed.flags[2..]
                    .copy_from_slice(&MakeupSlotMask::from_slot_bits(bits).uniform_words());
            }
        }
        let mut meshes = Vec::new();
        // When applying makeup, the open eyelid polygons are also exclusion
        // masks. Keep them available if a catchlight is off on one or both sides.
        let guard_eyes = packed.face[1] > 0.01
            || packed.eye[1..].iter().any(|&v| v != 0.)
            || f32::from_bits(packed.flags[0]) > 0.;
        let light_active = params.active();
        if let Some(bank) = bank.filter(|_| light_active || guard_eyes) {
            let poses = params.transforms().map(|pose| {
                let (s, c) = pose.rotation.to_radians().sin_cos();
                let transform = [c, s, pose.offset[0] / 200., -pose.offset[1] / 200.];
                (transform, u32::from(pose.mirror))
            });
            let [w, h] = bank.extent().map(|v| v as f32);
            for eye in bank.eyes() {
                // A blink can omit either side, so enumeration order is not a side ID.
                let (transform, mirror) = poses[eye.side as usize];
                let gain = if light_active {
                    params.amount * params.gains[eye.side as usize]
                } else {
                    0.
                };
                if (!guard_eyes && gain <= 0.)
                    || matches!(selection, super::ActiveFace::Index(id) if id != eye.face)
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
                    mirror: [mirror, 0, 0, 0],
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
            packed.eye_hl[2]
        };
        let mut mouths = Vec::new();
        if let Some(bank) = bank.filter(|_| packed.lip.iter().any(|&v| v != 0.)) {
            let [w, h] = bank.extent();
            for lip in bank.lips() {
                if matches!(selection, super::ActiveFace::Index(id) if id != lip.face) {
                    continue;
                }
                let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for &[x, y] in lip.mesh.support.iter().chain(&lip.mesh.outer) {
                    bounds = [
                        bounds[0].min(x),
                        bounds[1].min(y),
                        bounds[2].max(x),
                        bounds[3].max(y),
                    ];
                }
                mouths.push(Mouth {
                    bounds,
                    metadata: [lip.slot, u32::from(lip.mesh.open), w, h],
                    outer: lip.mesh.outer,
                    inner: lip.mesh.inner,
                    support: lip.mesh.support,
                });
            }
        }
        if mouths.is_empty() {
            mouths.push(Mouth::zeroed());
        }
        let data = bytemuck::cast_slice(&meshes);
        let lip_data = bytemuck::cast_slice(&mouths);
        let limits = ctx.device.limits();
        ensure!(
            [data.len(), lip_data.len()]
                .into_iter()
                .all(|len| len as u64 <= limits.max_buffer_size
                    && len <= limits.max_storage_buffer_binding_size as usize),
            "S6 cosmetic geometry exceeds device limits"
        );
        let charge = pool.reserve_external((data.len() + lip_data.len()) as u64)?;
        let asset = cache.acquire(ctx, pool, id)?;
        let buffer = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("S6 iris XY/UV, eyelid contours and triangles"),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mouths = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("S6 native lip rings and mouth opening"),
                contents: lip_data,
                usage: wgpu::BufferUsages::STORAGE,
            });
        Ok(Self {
            asset,
            buffer,
            mouths,
            _charge: charge,
        })
    }

    pub fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 4] {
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
            wgpu::BindGroupEntry {
                binding: 14,
                resource: self.mouths.as_entire_binding(),
            },
        ]
    }
}
