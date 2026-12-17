//! Accepted source-space repair document and transactional atlas candidate.
use crate::{
    aux::repair::{AcceptedRepairs, PreparedComposition, RepairEpoch},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{
    build_inpaint_bundle_with_flags,
    inpaint_geometry::{inpaint_tiles, subtract_repair_rect},
    BuiltInpaintBundle, InpaintBundlePatch, MAX_INPAINT_PATCH_EDGE,
};
use std::sync::Arc;
use wgpu::util::DeviceExt;
pub type Patch = ([u32; 4], Vec<u8>, bool);
#[derive(Clone)]
pub(crate) struct RepairFrame {
    pub epoch: RepairEpoch,
    pub bundle: Arc<BuiltInpaintBundle>,
    pub strength: f32,
    pub atlas: wgpu::Buffer,
    pub metadata: wgpu::Buffer,
}
#[derive(Default)]
pub(super) struct RepairStore {
    pub revision: u64,
    pub strength: f32,
    pub host: Option<Arc<BuiltInpaintBundle>>,
    pub automatic: Vec<Patch>,
    pub gpu: Option<(wgpu::Buffer, wgpu::Buffer)>,
}
impl RepairStore {
    pub fn bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |(a, m)| a.size() + m.size())
    }
    pub fn epoch(&self, source: (u64, u64)) -> RepairEpoch {
        RepairEpoch {
            source_id: source.0,
            source_revision: source.1,
            inpaint_revision: self.revision,
        }
    }
    pub fn snapshot(&self) -> Vec<Patch> {
        let Some(b) = &self.host else { return vec![] };
        b.header
            .patches
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let [x, y, w, h] = p.source_rect;
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                for row in 0..h {
                    let offset = ((p.atlas_rect[1] + row) * b.width + p.atlas_rect[0]) as usize * 4;
                    rgba.extend_from_slice(&b.bytes[offset..offset + w as usize * 4]);
                }
                ([x, y, w, h], rgba, b.header.manual_flags & (1 << i) != 0)
            })
            .collect()
    }
    pub fn append(&self, rect: [u32; 4], rgba: Vec<u8>) -> Result<Vec<Patch>> {
        let mut patches = vec![];
        for (old, bytes, manual) in self.snapshot() {
            for kept in subtract_repair_rect(old, rect) {
                let mut out = Vec::with_capacity((kept[2] * kept[3] * 4) as usize);
                for row in 0..kept[3] {
                    let start = ((kept[1] - old[1] + row) * old[2] + kept[0] - old[0]) as usize * 4;
                    out.extend_from_slice(&bytes[start..start + kept[2] as usize * 4]);
                }
                patches.push((kept, out, manual));
            }
        }
        patches.push((rect, rgba, true));
        ensure!(patches.len() <= 16, "repair exceeds 16 patch capacity");
        Ok(patches)
    }
    pub fn build(
        &self,
        source: (u64, u64),
        extent: [u32; 2],
        patches: &[Patch],
    ) -> Result<Arc<BuiltInpaintBundle>> {
        let refs: Vec<_> = patches.iter().map(|(r, b, _)| (*r, b.as_slice())).collect();
        let tiles = inpaint_tiles(extent[0], extent[1], &refs)?;
        let mut flags = 0u16;
        let mut index = 0;
        for (r, _, manual) in patches {
            let count =
                r[2].div_ceil(MAX_INPAINT_PATCH_EDGE) * r[3].div_ceil(MAX_INPAINT_PATCH_EDGE);
            for _ in 0..count {
                if *manual {
                    flags |= 1 << index;
                }
                index += 1;
            }
        }
        let borrowed: Vec<_> = tiles
            .iter()
            .map(|(r, b)| InpaintBundlePatch {
                source_rect: *r,
                rgba: b,
            })
            .collect();
        Ok(Arc::new(build_inpaint_bundle_with_flags(
            extent[0], extent[1], source.1, &borrowed, flags,
        )?))
    }
    fn upload(
        ctx: &GpuContext,
        source: (u64, u64),
        revision: u64,
        host: &BuiltInpaintBundle,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
        let descriptor = host.mapping_descriptor(source.0, revision)?;
        let accepted = AcceptedRepairs::new(
            RepairEpoch {
                source_id: source.0,
                source_revision: source.1,
                inpaint_revision: revision,
            },
            descriptor,
            &host.bytes,
        )?;
        let p = PreparedComposition::new(&accepted, [1, 1], 0.)?;
        ensure!(
            host.bytes.len() as u64
                <= u64::from(ctx.device.limits().max_storage_buffer_binding_size),
            "repair atlas exceeds binding limit"
        );
        let create = |label, data: &[u8]| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: data,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        };
        let atlas = create("accepted repair atlas", &host.bytes);
        let metadata = create(
            "accepted repair metadata",
            bytemuck::cast_slice(p.atlas_metadata()),
        );
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        ctx.check()?;
        Ok((atlas, metadata))
    }
}
impl super::SidecarStore {
    pub(crate) fn set_repair_strength(&mut self, value: f32) -> Result<()> {
        self.repair_epoch()?;
        self.repair.strength = value;
        Ok(())
    }
    pub(crate) fn repair_epoch(&self) -> Result<RepairEpoch> {
        Ok(self
            .repair
            .epoch(self.source.context("repair requires original source")?))
    }
    pub(crate) fn repair_host(&self) -> Option<Arc<BuiltInpaintBundle>> {
        self.repair.host.clone()
    }
    pub(crate) fn repair_snapshot(&self) -> Vec<Patch> {
        self.repair.snapshot()
    }
    pub(crate) fn automatic_snapshot(&self) -> Vec<Patch> {
        self.repair.automatic.clone()
    }
    pub(crate) fn repair_append(&self, rect: [u32; 4], rgba: Vec<u8>) -> Result<Vec<Patch>> {
        self.repair.append(rect, rgba)
    }
    pub(crate) fn replace_repairs(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        expected: RepairEpoch,
        extent: [u32; 2],
        patches: &[Patch],
    ) -> Result<u64> {
        ensure!(self.repair_epoch()? == expected, "stale repair publication");
        let revision = self
            .repair
            .revision
            .checked_add(1)
            .context("repair revision exhausted")?;
        let source = self.source.unwrap();
        let host = self.repair.build(source, extent, patches)?;
        let bytes = host.bytes.len() as u64 + host.header.patches.len().max(1) as u64 * 32;
        let old = self.gpu_bytes();
        pool.reserve_sidecars(old + bytes)?;
        let result = RepairStore::upload(ctx, source, revision, &host);
        match result {
            Ok(gpu) => {
                self.repair.host = Some(host);
                self.repair.gpu = Some(gpu);
                self.repair.revision = revision;
            }
            Err(e) => {
                pool.reserve_sidecars(old)?;
                return Err(e);
            }
        }
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(revision)
    }
    pub(crate) fn replace_automatic(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        extent: [u32; 2],
        patches: &[([u32; 4], &[u8])],
    ) -> Result<()> {
        let automatic: Vec<_> = patches
            .iter()
            .map(|(r, b)| (*r, b.to_vec(), false))
            .collect();
        let mut composed = automatic.clone();
        composed.extend(self.repair.snapshot().into_iter().filter(|(_, _, m)| *m));
        self.replace_repairs(ctx, pool, self.repair_epoch()?, extent, &composed)?;
        self.repair.automatic = automatic;
        Ok(())
    }
    pub(crate) fn repair_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
    ) -> Result<Option<RepairFrame>> {
        let Some(host) = self
            .repair
            .host
            .clone()
            .filter(|b| !b.header.patches.is_empty())
        else {
            return Ok(None);
        };
        let epoch = self.repair_epoch()?;
        if self.repair.gpu.is_none() {
            let old = self.gpu_bytes();
            let bytes = host.bytes.len() as u64 + host.header.patches.len().max(1) as u64 * 32;
            pool.reserve_sidecars(old + bytes)?;
            match RepairStore::upload(ctx, self.source.unwrap(), epoch.inpaint_revision, &host) {
                Ok(gpu) => self.repair.gpu = Some(gpu),
                Err(e) => {
                    pool.reserve_sidecars(old)?;
                    return Err(e);
                }
            }
        }
        let (atlas, metadata) = self.repair.gpu.as_ref().unwrap();
        Ok(Some(RepairFrame {
            epoch,
            bundle: host,
            strength: self.repair.strength,
            atlas: atlas.clone(),
            metadata: metadata.clone(),
        }))
    }
}
