//! Source-bound geometry sidecars. All image allocations go through TexturePool.
use crate::{texture_pool::{PoolTexture, TextureKey, TexturePool}, GpuContext};
use anyhow::{ensure, Result};
use crate::passes::face_surgery::{encode_face_surgery, Field};
use pm_render_contract::geometry::{SubjectRegions, WarpFieldView, WarpSampling};
use pm_render_contract::gpu_abi::warp_mode_b::{AnchorTable, ROWS_PER_FACE, SENTINEL_THRESHOLD};
use pm_render_contract::{geometry::FaceSurgeryPlan, semantics::PERSON_SLOTS};
use std::{hash::{Hash, Hasher}, sync::Arc};

#[derive(Clone, Debug)]
pub struct DenseWarp {
    pub size: [u32; 2],
    pub sampling: WarpSampling,
    /// Inverse displacement in full-source pixels, not UV or preview pixels.
    pub xy: Arc<[f32]>,
}

impl DenseWarp {
    pub fn new(width: u32, height: u32, xy: &[f32]) -> Result<Self> {
        ensure!(width > 0 && height > 0 && width <= 4096 && height <= 4096, "dense warp field extent out of bounds");
        ensure!(xy.len() as u64 == u64::from(width) * u64::from(height) * 2, "dense warp field float count mismatch");
        Ok(Self { size: [width, height], sampling: WarpSampling::WholeImage, xy: xy.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect() })
    }

    pub fn required_bytes(&self) -> u64 { self.xy.len() as u64 * 4 }

    fn upload(&self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<PoolTexture> {
        ctx.check()?;
        let candidate = pool.acquire(&ctx.device, TextureKey { width: self.size[0], height: self.size[1], format: wgpu::TextureFormat::Rg32Float })?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &candidate.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&self.xy),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.size[0] * 8), rows_per_image: Some(self.size[1]) },
            candidate.texture.size(),
        );
        // Flush pending writes before either candidate or previous texture can be destroyed.
        ctx.queue.submit([]);
        let error = pollster::block_on(ctx.device.pop_error_scope());
        if let Some(error) = error {
            pool.discard(candidate);
            anyhow::bail!("dense warp upload failed: {error}");
        }
        if let Err(error) = ctx.check() { pool.discard(candidate); return Err(error); }
        Ok(candidate)
    }
}

/// Raw anchor bits are retained: reference finite_or_zero applies to differences too.
#[derive(Clone, Debug)]
pub struct GeometryAnchors {
    rows: Arc<[[f32; 4]]>,
    stats: Arc<[[f32; 8]]>,
    signature: u64,
}

impl GeometryAnchors {
    pub(super) const MAX_ROWS: usize = PERSON_SLOTS * ROWS_PER_FACE;

    pub(super) fn buffer_bytes(rows: usize) -> u64 {
        (rows.max(1) * 16 + rows.div_ceil(ROWS_PER_FACE).max(1) * 32) as u64
    }

    pub fn new(faces: &[AnchorTable]) -> Self {
        let rows = faces[..faces.len().min(PERSON_SLOTS)].as_flattened();
        Self::from_rows(rows).expect("bounded face table")
    }

    /// Supports partial tables for C API/reference probes.
    pub fn from_rows(rows: &[[f32; 4]]) -> Result<Self> {
        ensure!(rows.len() <= Self::MAX_ROWS, "geometry anchor count exceeds {}", Self::MAX_ROWS);
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        rows.len().hash(&mut hash);
        for value in rows.iter().flatten() { value.to_bits().hash(&mut hash); }
        let mut stats = vec![[0.; 8]; rows.len().div_ceil(ROWS_PER_FACE).max(1)];
        for (face, chunk) in rows.chunks(ROWS_PER_FACE).enumerate() {
            let mut bbox = [1e20_f32, 1e20, -1e20, -1e20];
            let mut count = 0_u32;
            if finite(chunk[0][0]) >= SENTINEL_THRESHOLD {
                for row in chunk {
                    if row.iter().any(|&v| v != 0.) {
                        let [x, y] = [finite(row[0]), finite(row[1])];
                        bbox = [bbox[0].min(x), bbox[1].min(y), bbox[2].max(x), bbox[3].max(y)];
                        count += 1;
                    }
                }
            }
            stats[face][..4].copy_from_slice(&bbox);
            stats[face][4] = f32::from_bits(count);
        }
        Ok(Self { rows: rows.into(), stats: stats.into(), signature: hash.finish() })
    }
    pub fn rows(&self) -> &[[f32; 4]] { &self.rows }
    pub fn stats(&self) -> &[[f32; 8]] { &self.stats }
    pub fn signature(&self) -> u64 { self.signature }
    pub fn count(&self) -> u32 { self.rows.len() as u32 }
    pub fn required_bytes(&self) -> u64 { Self::buffer_bytes(self.rows.len()) }
}

fn finite(v: f32) -> f32 { if v.is_finite() && v.abs() <= 65504. { v } else { 0. } }

#[derive(Clone, Debug)]
pub enum WarpContent {
    Dense(DenseWarp),
    Anchors(GeometryAnchors),
    FaceSurgery { plan: Arc<FaceSurgeryPlan>, xy: Arc<[f32]> },
}

enum ResidentWarp {
    Pooled(PoolTexture),
    FaceSurgery(Field),
}

#[derive(Default)]
pub struct WarpSlot {
    source_id: Option<u64>,
    revision: u64,
    content: Option<WarpContent>,
    texture: Option<ResidentWarp>,
    // Published transactionally with the matching geometry, retained across trim.
    regions: SubjectRegions,
    region_revision: Option<u64>,
}

impl WarpSlot {
    pub(crate) fn subject_regions(&self) -> &SubjectRegions { &self.regions }
    pub(crate) fn region_revision(&self) -> Option<u64> { self.region_revision }
    fn publish_regions(&mut self, regions: &SubjectRegions, revision: u64) {
        // An intensity change can replace XY without changing the sampling
        // footprint. In that case keep the already resident person texture.
        if self.regions != *regions {
            self.regions = regions.clone();
            self.region_revision = (!regions.is_empty()).then_some(revision);
        }
    }
    pub fn source_id(&self) -> Option<u64> { self.source_id }
    pub fn revision(&self) -> u64 { self.revision }
    pub fn content(&self) -> Option<&WarpContent> { self.content.as_ref() }
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.texture.as_ref().map(|t| match t {
            ResidentWarp::Pooled(t) => &t.texture,
            ResidentWarp::FaceSurgery(t) => &t.texture,
        })
    }

    pub(crate) fn set_face_surgery(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source_id: u64,
        plan: Arc<FaceSurgeryPlan>,
        regions: &SubjectRegions,
    ) -> Result<Arc<[f32]>> {
        ensure!(self.source_id == Some(source_id), "face surgery source identity mismatch");
        ctx.check_cancellation()?;
        // A revision alone cannot identify a different plan with a reused key.
        if let Some(WarpContent::FaceSurgery { plan: published, xy }) = &self.content {
            if Arc::ptr_eq(published, &plan) && self.regions == *regions {
                if self.texture.is_none() {
                    let (field, rebuilt) = encode_face_surgery(ctx, pool, &plan)?;
                    ensure!(rebuilt == *xy, "face surgery revision {} changed after trim", plan.revision);
                    self.texture = Some(ResidentWarp::FaceSurgery(field));
                }
                return Ok(xy.clone());
            }
        }
        let revision = self.revision.checked_add(1).ok_or_else(|| anyhow::anyhow!("warp revision overflow"))?;
        let (field, xy) = encode_face_surgery(ctx, pool, &plan)?;
        ctx.check_cancellation()?;
        self.trim(pool);
        self.texture = Some(ResidentWarp::FaceSurgery(field));
        self.content = Some(WarpContent::FaceSurgery { plan, xy: xy.clone() });
        self.publish_regions(regions, revision);
        self.revision = revision;
        Ok(xy)
    }

    pub fn reset(&mut self, source_id: u64, pool: &mut TexturePool) -> Result<()> {
        let revision = self.revision.checked_add(1).ok_or_else(|| anyhow::anyhow!("warp revision overflow"))?;
        self.trim(pool);
        self.content = None;
        self.publish_regions(&SubjectRegions::default(), revision);
        self.source_id = Some(source_id);
        self.revision = revision;
        Ok(())
    }

    pub fn set_dense(&mut self, ctx: &GpuContext, pool: &mut TexturePool, source_id: u64, width: u32, height: u32, xy: &[f32]) -> Result<()> {
        self.set_field(ctx, pool, source_id, WarpFieldView {
            size: [width, height], xy, sampling: WarpSampling::WholeImage,
        }, &SubjectRegions::default())
    }

    pub(crate) fn set_field(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source_id: u64,
        field: WarpFieldView<'_>,
        regions: &SubjectRegions,
    ) -> Result<()> {
        ensure!(self.source_id == Some(source_id), "warp source identity mismatch");
        ensure!(
            regions.is_empty() || (regions.size() == field.size && field.sampling == WarpSampling::Subject),
            "regional sampling must match the subject warp lattice"
        );
        let revision = self.revision.checked_add(1).ok_or_else(|| anyhow::anyhow!("warp revision overflow"))?;
        let mut host = DenseWarp::new(field.size[0], field.size[1], field.xy)?;
        host.sampling = field.sampling;
        // Keep old and candidate charged concurrently; failed allocation leaves old usable.
        let candidate = host.upload(ctx, pool)?;
        self.trim(pool);
        self.texture = Some(ResidentWarp::Pooled(candidate));
        self.content = Some(WarpContent::Dense(host));
        self.publish_regions(regions, revision);
        self.revision = revision;
        Ok(())
    }

    pub fn set_anchors(&mut self, source_id: u64, anchors: GeometryAnchors, pool: &mut TexturePool) -> Result<()> {
        ensure!(self.source_id == Some(source_id), "warp source identity mismatch");
        let revision = self.revision.checked_add(1).ok_or_else(|| anyhow::anyhow!("warp revision overflow"))?;
        self.trim(pool);
        self.content = Some(WarpContent::Anchors(anchors));
        self.publish_regions(&SubjectRegions::default(), revision);
        self.revision = revision;
        Ok(())
    }

    pub fn ensure_dense(&mut self, ctx: &GpuContext, pool: &mut TexturePool, source_id: u64) -> Result<()> {
        ensure!(self.source_id == Some(source_id), "warp source identity mismatch");
        if self.texture.is_none() {
            if let Some(WarpContent::Dense(host)) = &self.content {
                self.texture = Some(ResidentWarp::Pooled(host.upload(ctx, pool)?));
            }
        }
        Ok(())
    }

    /// Caller must discard its candidate if this rejects a stale build.
    pub fn accepts_build(&self, source_id: u64, revision: u64) -> bool {
        self.source_id == Some(source_id) && self.revision == revision && matches!(self.content, Some(WarpContent::Anchors(_)))
    }
    pub fn commit_build(&mut self, candidate: PoolTexture, pool: &mut TexturePool) {
        self.trim(pool);
        self.texture = Some(ResidentWarp::Pooled(candidate));
    }
    pub fn trim(&mut self, pool: &mut TexturePool) {
        if let Some(ResidentWarp::Pooled(texture)) = self.texture.take() { pool.discard(texture); }
    }
}
