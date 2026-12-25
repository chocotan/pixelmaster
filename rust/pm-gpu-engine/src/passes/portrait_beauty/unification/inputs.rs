use super::super::{
    moisture::SourcePrecision,
    statistics::{PortraitStatistics, StatisticsKey},
    BeautyInputs,
};
use super::UnificationParams;
use anyhow::{ensure, Result};
use pm_render_contract::semantics::BANK_STRIDE;
use pm_render_contract::MAX_SOURCE_DIMENSION;
/// Original-source dense or ROI1 semantic data, packed little-endian in u32.
#[derive(Clone, Copy)]
pub struct SemanticPackedMask<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub extent: [u32; 2],
    /// Full consumer epoch, including source, analysis, selection and denoise.
    pub key: StatisticsKey,
}
impl SemanticPackedMask<'_> {
    pub(crate) fn validate(&self, device: &wgpu::Device, stats: Option<&PortraitStatistics>) -> Result<()> {
        let [w,h] = self.extent;
        ensure!(w>0 && h>0 && w.max(h)<=MAX_SOURCE_DIMENSION,"S3 semantic extent out of range");
        let bytes = if let Some((stats,(extent,bytes,_))) = stats.and_then(|s|s.semantic_layout.map(|layout|(s,layout))) {
            ensure!(extent == self.extent && stats.key()==self.key,"S3 stale measured semantic layout");
            bytes
        } else {
            u64::from(w)*u64::from(h)*BANK_STRIDE as u64
        };
        ensure!(self.buffer.size()==bytes && bytes<=u64::from(device.limits().max_storage_buffer_binding_size)
            && bytes<=device.limits().max_buffer_size && self.buffer.usage().contains(wgpu::BufferUsages::STORAGE),
            "S3 semantic bank extent/byte count/usage/device bounds mismatch");
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub struct UnificationInputs<'a> {
    pub beauty: BeautyInputs<'a>,
    pub statistics: Option<&'a PortraitStatistics>,
    pub expected_key: StatisticsKey,
    pub semantic_packed_mask: Option<SemanticPackedMask<'a>>,
    pub source_precision: SourcePrecision,
}
impl UnificationInputs<'_> {
    pub fn validate(&self, device: &wgpu::Device, size: [u32; 2], p: &UnificationParams) -> Result<()> {
        p.validate()?;
        self.beauty.validate(size[0], size[1])?;
        self.expected_key.validate()?;
        ensure!(
            self.expected_key.mask_revision == self.beauty.mask_revision,
            "S3 unification mask/statistics epoch mismatch"
        );
        let stats = self
            .statistics
            .ok_or_else(|| anyhow::anyhow!("S3 unification missing measured source statistics"))?;
        stats.require_key(self.expected_key)?;
        for t in [self.beauty.face_mask.unwrap(), self.beauty.source_fields.unwrap()] {
            validate_texture(device, t)?;
        }
        if let Some(bank) = self.semantic_packed_mask {
            ensure!(
                bank.key == self.expected_key && bank.key.semantic_revision > 0 && stats.has_semantics,
                "S3 unification stale semantic/source/analysis/selection/denoise epoch"
            );
            bank.validate(device, Some(stats))?;
        } else {
            ensure!(
                p.body <= 0.,
                "S3 body unification requires the real revisioned semantic bank"
            );
        }
        Ok(())
    }
}
/// Input is native `water_u8`, NOT an already deoiled/linearized image. References
/// are from the original S3 byte source. Output is `deoil_unif_u8`; alpha/HDR are
/// deliberately absent and must be restored once by the final S3 boundary.
#[derive(Clone, Copy)]
pub struct UnificationByteState<'a> {
    pub water_rgb: &'a wgpu::Texture,
    /// Native protected byte masks: [face, body, pouch, unpatched face].
    pub masks: &'a wgpu::Texture,
    pub fine: &'a wgpu::Texture,
    pub coarse: &'a wgpu::Texture,
    pub regional: &'a wgpu::Texture,
    pub wide: &'a wgpu::Texture,
    /// Native 2x1 RGBA32Float dominant RGB/conf, face then body.
    pub dominant: &'a wgpu::Texture,
    pub key: StatisticsKey,
    pub geometry_revision: u64,
}
impl UnificationByteState<'_> {
    pub(super) fn validate(
        &self,
        device: &wgpu::Device,
        size: [u32; 2],
        inputs: &UnificationInputs<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        ensure!(
            self.key == inputs.expected_key && self.geometry_revision == inputs.beauty.geometry_revision,
            "S3 unification stale byte-state source/geometry epoch"
        );
        let fields = inputs.beauty.source_fields.unwrap();
        let mask = inputs.beauty.face_mask.unwrap();
        let textures = [
            self.water_rgb,
            self.masks,
            self.fine,
            self.coarse,
            self.regional,
            self.wide,
            self.dominant,
        ];
        for (i, t) in textures.iter().enumerate() {
            let extent = if i == 6 { [2, 1] } else { size };
            let format = if i == 6 {
                wgpu::TextureFormat::Rgba32Float
            } else {
                wgpu::TextureFormat::Rgba8Uint
            };
            validate_texture(device, t)?;
            ensure!(
                [t.width(), t.height()] == extent
                    && t.format() == format
                    && t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "S3 unification byte reference format/extent/usage mismatch"
            );
            ensure!(
                *t != output && *t != fields && *t != mask,
                "S3 unification output/reference aliases external resource"
            );
            for prior in &textures[..i] {
                ensure!(*t != *prior, "S3 unification simultaneously live byte references alias");
            }
        }
        validate_texture(device, output)?;
        ensure!(
            [output.width(), output.height()] == size
                && output.format() == wgpu::TextureFormat::Rgba8Uint
                && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 unification byte output format/extent/usage mismatch"
        );
        Ok(())
    }
}
pub(super) fn validate_texture(device: &wgpu::Device, t: &wgpu::Texture) -> Result<()> {
    ensure!(
        t.width() > 0
            && t.height() > 0
            && t.width().max(t.height()) <= device.limits().max_texture_dimension_2d
            && t.dimension() == wgpu::TextureDimension::D2
            && t.depth_or_array_layers() == 1
            && t.sample_count() == 1
            && t.mip_level_count() == 1,
        "S3 unification texture exceeds 2D single-image/device contract"
    );
    Ok(())
}
