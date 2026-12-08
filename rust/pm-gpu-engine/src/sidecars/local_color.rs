use super::{buffers, SidecarStore};
use crate::{
    graph::node::fingerprint,
    texture_pool::TexturePool,
    uniforms::{
        local::LocalControlRecord,
        local_color::{identity_curves, validate_local_curves, LocalColorBindings, LocalColorSidecars},
    },
    GpuContext,
};
use anyhow::{ensure, Result};
use std::sync::Arc;
#[derive(Default)]
pub(super) struct ColorStore {
    host: Option<Arc<[u8]>>,
    curves: Option<wgpu::Buffer>,
    data: Option<wgpu::Buffer>,
    pub(super) revision: u64,
    pub(super) data_key: Option<u64>,
    explicit_curves: bool,
}
impl ColorStore {
    pub(super) fn accepts_private_lut(&self, lut: &[[f32; 4]]) -> bool {
        lut.iter().enumerate().all(|(i, row)| row.iter().enumerate().all(|(c, value)| {
            let neutral = (i % 256) as f32 / 255.;
            (*value - neutral).abs() <= 4. * f32::EPSILON || self.host.as_ref().and_then(|host| host.get(i * 16 + c * 4..i * 16 + c * 4 + 4))
                .is_some_and(|bytes| value.to_ne_bytes() == bytes)
        }))
    }
    pub(super) fn private_plan(&self) -> Self {
        Self { host: self.host.clone(), revision: self.revision, explicit_curves: self.explicit_curves, ..Default::default() }
    }
    pub(super) fn retained_host_bytes(&self)->u64 {self.host.as_ref().map_or(0,|h|h.len()as u64)}
    pub fn bytes(&self) -> u64 {
        self.curves.as_ref().map_or(0, wgpu::Buffer::size) + self.data.as_ref().map_or(0, wgpu::Buffer::size)
    }
    pub fn trim(&mut self) {
        self.curves = None;
        self.data = None;
        self.data_key = None;
    }
}
#[cfg(test)]
#[path = "../../tests/local_product/color_rollback.rs"]
mod tests;

impl SidecarStore {
    pub fn replace_local_curves(&mut self, ctx: &GpuContext, pool: &mut TexturePool, lut: &[[f32; 4]]) -> Result<()> {
        ensure!(self.source.is_some(), "local curves require a loaded source");
        validate_local_curves(lut)?;
        let revision = self
            .color
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("local curve revision exhausted"))?;
        let host: Arc<[u8]> = Arc::from(bytemuck::cast_slice(lut));
        let buffer = buffers::upload(ctx, pool, self.gpu_bytes(), &host, "record-major local curve LUT")?;
        self.color.host = Some(host);
        self.color.curves = Some(buffer);
        self.color.revision = revision;
        self.color.explicit_curves = true;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }
    pub fn local_color(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        records: &[LocalControlRecord],
        sidecars: &LocalColorSidecars,
    ) -> Result<Option<LocalColorBindings>> {
        sidecars.validate()?;
        crate::uniforms::local::validate_records(records)?;
        if records.is_empty() || (!self.color.explicit_curves && sidecars.hsl.iter().flatten().all(|v| *v == 0.)) {
            return Ok(None);
        }
        self.ensure_resident(ctx, pool, source)?;
        if self.color.curves.is_none() {
            let host = self
                .color
                .host
                .clone()
                .unwrap_or_else(|| Arc::from(bytemuck::cast_slice(&identity_curves())));
            let curves = buffers::upload(ctx, pool, self.gpu_bytes(), &host, "source local curves residency")?;
            self.color.curves = Some(curves);
            self.color.host = Some(host);
        }
        let bytes = sidecars.packed(records)?;
        let key = fingerprint(&bytes);
        if self.color.data_key != Some(key) || self.color.data.is_none() {
            let buffer = buffers::upload(ctx, pool, self.gpu_bytes(), &bytes, "typed local HSL and color records")?;
            self.color.data = Some(buffer);
            self.color.data_key = Some(key);
            pool.reserve_sidecars(self.gpu_bytes())?;
        }
        let (ai, custom) = self.masks();
        let fallback = custom.unwrap_or(ai);
        let ai_metadata = [
            ai.metadata.width,
            ai.metadata.height,
            ai.metadata.channels,
            u32::from(ai.metadata.channels == 68),
        ];
        let custom_metadata = custom
            .map(|m| [m.metadata.width, m.metadata.height, m.metadata.channels, 1])
            .unwrap_or([1, 1, 1, 0]);
        let version = fingerprint(&(source, self.revision(), self.color.revision, key));
        Ok(Some(LocalColorBindings {
            curves: self.color.curves.as_ref().unwrap().clone(),
            data: self.color.data.as_ref().unwrap().clone(),
            ai: ai.buffer.clone(),
            custom: fallback.buffer.clone(),
            ai_metadata,
            custom_metadata,
            record_count: records.len() as u32,
            version,
        }))
    }
}
