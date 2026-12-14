//! Caller-owned resources for the same prepared RGB8 DAG used by composition.
use super::composition::CompositionPlan;
use crate::{texture_pool::TextureKey, uniforms::beauty::BeautyParams};
use anyhow::{ensure, Result};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskCoverage { Empty, Present }
#[derive(Clone, Copy, Debug)]
pub struct TemporaryImage {
    pub id: usize, pub key: TextureKey, pub first_dispatch: u8, pub last_dispatch: u8,
    pub halo: u32,
}
#[derive(Clone, Debug)]
pub struct BeautyResourcePlan {
    pub width: u32, pub height: u32, pub canvas: [u32; 2],
    pub images: Vec<TemporaryImage>, pub dispatches: u8,
    pub(super) dag: CompositionPlan,
}
impl BeautyResourcePlan {
    pub fn new(width: u32, height: u32, params: &BeautyParams, coverage: MaskCoverage) -> Result<Self> {
        Self::new_for_canvas(width, height, width, height, params, coverage)
    }
    pub fn new_for_canvas(width: u32, height: u32, canvas_width: u32, canvas_height: u32, params: &BeautyParams, coverage: MaskCoverage) -> Result<Self> {
        params.validate()?;
        if coverage != MaskCoverage::Empty && !params.is_identity() {
            ensure!(params.unsupported().is_empty(), "standalone HLF does not consume other beauty controls: {:?}", params.unsupported());
        }
        let dag = CompositionPlan::new_for_canvas(width, height, canvas_width, canvas_height, params, coverage)?;
        let dispatches = dag.dispatch_count().try_into()?;
        let mut images: Vec<_> = dag.images.iter().enumerate().filter(|(_, i)| i.first_dispatch != usize::MAX).map(|(id, i)| TemporaryImage {
            id, key: i.key, first_dispatch: i.first_dispatch as u8, last_dispatch: i.last_dispatch as u8,
            halo: canvas_width.max(canvas_height),
        }).collect();
        if !dag.is_identity() {
            // Explicit empty repair occupancy for the shared project's prepare kernel.
            images.push(TemporaryImage { id: dag.images.len(), key: TextureKey {width: 1, height: 1, format: wgpu::TextureFormat::Rgba8Uint}, first_dispatch: 0, last_dispatch: 0, halo: 0 });
        }
        Ok(Self { width, height, canvas: [canvas_width, canvas_height], images, dispatches, dag })
    }
    pub fn is_identity(&self) -> bool { self.dispatches == 0 }
    pub fn total_halo(&self) -> u32 { if self.is_identity() {0} else {self.canvas[0].max(self.canvas[1])} }
    pub fn allocation_slot(&self, id: usize) -> usize {
        if id == self.dag.images.len() { self.dag.allocation_keys.len() } else { self.dag.images[id].physical_slot }
    }
    pub fn allocation_keys(&self) -> Vec<TextureKey> {
        let mut keys = self.dag.allocation_keys.clone();
        if !self.is_identity() { keys.push(self.images.last().unwrap().key); }
        keys
    }
    pub fn temporary_bytes(&self) -> u64 { self.dag.temporary_bytes() + if self.is_identity() {0} else {4} }
    pub fn reserved_bytes(&self) -> u64 { self.temporary_bytes() + self.dag.uniform_bytes() + self.dag.asset_bytes() }
}
/// Ordered as `BeautyResourcePlan::images`; physical aliases follow its lifetime plan.
pub struct BeautyResources<'a> { pub images: Vec<&'a wgpu::Texture> }
impl BeautyResources<'_> {
    pub(super) fn get(&self, plan: &BeautyResourcePlan, id: usize) -> &wgpu::Texture {
        self.images[plan.images.iter().position(|i| i.id == id).unwrap()]
    }
    pub fn validate(&self, plan: &BeautyResourcePlan) -> Result<()> {
        ensure!(self.images.len() == plan.images.len(), "HLF scratch image count mismatch");
        for (image, texture) in plan.images.iter().zip(&self.images) {
            ensure!((texture.width(), texture.height(), texture.format()) == (image.key.width, image.key.height, image.key.format), "HLF scratch extent/format mismatch");
            ensure!(texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING), "HLF scratch must be readable and writable");
        }
        for i in 0..plan.images.len() { for j in i+1..plan.images.len() {
            let a = plan.images[i]; let b = plan.images[j];
            if a.first_dispatch <= b.last_dispatch && b.first_dispatch <= a.last_dispatch {
                ensure!(self.images[i] != self.images[j], "HLF overlapping scratch cannot alias");
            }
        }}
        Ok(())
    }
}
