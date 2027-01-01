//! Source-owned materials published under the renderer's existing state lock.
//! A resident handle always has an accepted host. Trimming drops only the handle.
use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{anyhow, Result};

/// Old and candidate allocations coexist until the last fallible check. A
/// rejected transaction keeps the original reservation and the original slot.
pub(super) fn settle(pool: &mut TexturePool, total: u64, replaced: u64, staged: u64) -> Result<()> {
    let accepted = total
        .checked_sub(replaced)
        .and_then(|retained| retained.checked_add(staged))
        .ok_or_else(|| anyhow!("invalid sidecar replacement budget"))
        .and_then(|bytes| pool.reserve_sidecars(bytes));
    if accepted.is_err() {
        pool.reserve_sidecars(total)?;
    }
    accepted
}

pub(super) fn next_revision(current: u64, name: &str) -> Result<u64> {
    current
        .checked_add(1)
        .ok_or_else(|| anyhow!("{name} revision exhausted"))
}

pub(super) trait SidecarMaterial {
    type Resident;
    const NAME: &'static str;

    fn bytes(&self) -> u64;

    /// A repair atlas also uploads derived patch metadata.
    fn resident_bytes(&self, _resident: &Self::Resident) -> u64 {
        self.bytes()
    }

    /// Stage with buffers::stage_upload. Keep both versions charged on success
    /// and restore the previous charge on failure, including cancellation.
    fn upload(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        old_bytes: u64,
        revision: u64,
    ) -> Result<Self::Resident>;
}

struct Material<M: SidecarMaterial> {
    host: M,
    gpu: Option<M::Resident>,
}

pub(super) struct VersionedPublisher<M: SidecarMaterial> {
    material: Option<Material<M>>,
    revision: u64,
}

impl<M: SidecarMaterial> Default for VersionedPublisher<M> {
    fn default() -> Self {
        Self {
            material: None,
            revision: 0,
        }
    }
}

impl<M: SidecarMaterial> VersionedPublisher<M> {
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }
    pub(super) fn next_revision(&self) -> Result<u64> {
        next_revision(self.revision, M::NAME)
    }
    pub(super) fn host(&self) -> Option<&M> {
        self.material.as_ref().map(|m| &m.host)
    }
    pub(super) fn resident(&self) -> Option<&M::Resident> {
        self.material.as_ref()?.gpu.as_ref()
    }
    pub(super) fn is_present(&self) -> bool {
        self.material.is_some()
    }
    pub(super) fn retained_host_bytes(&self) -> u64 {
        self.host().map_or(0, M::bytes)
    }
    pub(super) fn bytes(&self) -> u64 {
        self.material.as_ref().map_or(0, |m| {
            m.gpu.as_ref().map_or(0, |gpu| m.host.resident_bytes(gpu))
        })
    }

    pub(super) fn trim(&mut self) {
        if let Some(m) = &mut self.material {
            m.gpu = None;
        }
    }

    /// A compound publication already settled its budget and advanced its
    /// document revision. Preserve the raster serial until the next upload.
    pub(super) fn discard_material(&mut self) {
        self.material = None;
    }

    pub(super) fn clear(&mut self, pool: &mut TexturePool, total: u64) -> Result<()> {
        if self.is_present() {
            let revision = self.next_revision()?;
            settle(pool, total, self.bytes(), 0)?;
            self.discard_material();
            self.revision = revision;
        }
        Ok(())
    }

    pub(super) fn publish(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        total: u64,
        matches: impl FnOnce(&M) -> bool,
        capture: impl FnOnce() -> M,
    ) -> Result<u64> {
        ctx.check_cancellation()?;
        if self.host().is_some_and(matches) {
            self.ensure_resident(ctx, pool, total)?;
            return Ok(self.revision);
        }
        self.replace(ctx, pool, total, capture())
    }

    /// An accepted edit always advances its serial, even on byte-identical undo.
    pub(super) fn replace(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        total: u64,
        host: M,
    ) -> Result<u64> {
        let candidate = self.stage(ctx, pool, total, host)?;
        settle(pool, total, self.bytes(), candidate.bytes())?;
        *self = candidate;
        Ok(self.revision)
    }

    /// The caller must settle and swap together with all dependent producers,
    /// or drop the candidate and restore the old aggregate on rejection.
    pub(super) fn stage(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        total: u64,
        host: M,
    ) -> Result<Self> {
        let revision = self.next_revision()?;
        let gpu = host.upload(ctx, pool, total, revision)?;
        Ok(Self {
            material: Some(Material {
                host,
                gpu: Some(gpu),
            }),
            revision,
        })
    }

    pub(super) fn ensure_resident(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        total: u64,
    ) -> Result<()> {
        if let Some(m) = &mut self.material {
            if m.gpu.is_none() {
                m.gpu = Some(m.host.upload(ctx, pool, total, self.revision)?);
            }
        }
        Ok(())
    }
}
