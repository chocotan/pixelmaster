use super::{MakeupBoundary, MakeupParams};
use crate::{
    lut_registry::{CurveId, CONTOUR_SOURCE},
    texture_pool::TextureKey,
};
use anyhow::{ensure, Result};
/// Caller owns these leases and uploads immutable assets once per allocation.
/// Recycle only after submission; no hidden texture allocation occurs in encode.
#[derive(Clone, Copy)]
pub struct MakeupResources<'a> {
    pub curves: &'a wgpu::Texture,
    /// 128x128 RGBA8Unorm, two layers = original eight interleaved atlas channels.
    pub contour: &'a wgpu::Texture,
    pub catchlight_raw: &'a wgpu::Texture,
    pub catchlight_horizontal: &'a wgpu::Texture,
}
#[derive(Clone, Debug)]
pub struct MakeupResourcePlan {
    pub keys: [TextureKey; 4],
    pub layers: [u32; 4],
    pub dispatches: u32,
    pub boundary: MakeupBoundary,
    pub output: TextureKey,
}
impl MakeupResourcePlan {
    pub fn new(width: u32, height: u32, params: &MakeupParams, has_coverage: bool) -> Result<Self> {
        Self::for_boundary(
            width,
            height,
            params,
            has_coverage,
            MakeupBoundary::LegacyLinearF16,
        )
    }
    pub fn for_boundary(
        width: u32,
        height: u32,
        params: &MakeupParams,
        has_coverage: bool,
        boundary: MakeupBoundary,
    ) -> Result<Self> {
        params.validate()?;
        let output = boundary.output_key([width, height])?;
        let spatial = params.eye_bright > 0. && has_coverage;
        let scratch = super::eyes::scratch_extent(width, height, params, has_coverage);
        Ok(Self {
            boundary,
            output,
            keys: [
                TextureKey {
                    width: 256,
                    height: 2,
                    format: wgpu::TextureFormat::Rgba32Float,
                },
                TextureKey {
                    width: 128,
                    height: 128,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                },
                TextureKey {
                    width: scratch[0],
                    height: scratch[1],
                    format: wgpu::TextureFormat::Rgba8Uint,
                },
                TextureKey {
                    width: scratch[0],
                    height: scratch[1],
                    format: wgpu::TextureFormat::Rgba8Uint,
                },
            ],
            layers: [1, 2, 1, 1],
            dispatches: if params.is_identity() || !has_coverage {
                0
            } else if spatial {
                3
            } else {
                1
            },
        })
    }
    /// Additional live images, excluding caller input/geometry, masks and the shared LUT bank.
    /// Identity aliases the input, so neither output nor scratch is materialized.
    pub fn required_texture_bytes(&self) -> Result<u64> {
        if self.dispatches == 0 {
            return Ok(0);
        }
        self.temporary_bytes()
            .checked_add(
                self.boundary
                    .output_bytes([self.output.width, self.output.height])?,
            )
            .ok_or_else(|| anyhow::anyhow!("S6 texture plan byte size overflow"))
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.keys
            .iter()
            .zip(self.layers)
            .map(|(k, l)| {
                u64::from(k.width)
                    * u64::from(k.height)
                    * u64::from(l)
                    * if k.format == wgpu::TextureFormat::Rgba32Float {
                        16
                    } else {
                        4
                    }
            })
            .sum()
    }
}
impl MakeupResources<'_> {
    pub fn validate(&self, params: &MakeupParams) -> Result<()> {
        self.validate_window()?;
        if params.eye_bright > 0. {
            ensure!(
                (self.catchlight_raw.width(), self.catchlight_raw.height())
                    == (
                        self.catchlight_horizontal.width(),
                        self.catchlight_horizontal.height()
                    ),
                "S6 scratch dimensions differ"
            );
        }
        Ok(())
    }
    pub(super) fn validate_window(&self) -> Result<()> {
        super::validation::image(
            self.curves,
            [256, 2],
            wgpu::TextureFormat::Rgba32Float,
            false,
        )?;
        ensure!(
            (
                self.contour.width(),
                self.contour.height(),
                self.contour.depth_or_array_layers(),
                self.contour.format()
            ) == (128, 128, 2, wgpu::TextureFormat::Rgba8Unorm)
                && self.contour.dimension() == wgpu::TextureDimension::D2
                && self.contour.sample_count() == 1
                && self.contour.mip_level_count() == 1
                && self
                    .contour
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "S6 invalid contour atlas"
        );
        for t in [self.catchlight_raw, self.catchlight_horizontal] {
            super::validation::image(
                t,
                [t.width(), t.height()],
                wgpu::TextureFormat::Rgba8Uint,
                false,
            )?;
            ensure!(
                t.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
                "S6 scratch requires storage usage"
            );
        }
        ensure!(
            self.catchlight_raw != self.catchlight_horizontal,
            "S6 catchlight scratch must not alias"
        );
        Ok(())
    }
    pub fn upload_assets(&self, queue: &wgpu::Queue) -> Result<()> {
        let white = CurveId::EyeWhiteArea.source();
        let other = CurveId::EyePupilOther.source();
        let high = CurveId::EyePupilHighlight.source();
        let mut curves: Vec<[f32; 4]> = (0..256)
            .map(|i| {
                [
                    white[i] as f32 / 255.,
                    other[i] as f32 / 255.,
                    high[i] as f32 / 255.,
                    0.,
                ]
            })
            .collect();
        // A texture load separates the native F32 multiply from the following
        // add, preventing driver FMA contraction at catchlight U8 rounding ties.
        curves.extend((0..256).map(|i| [0.06f32, 0.13, 0.19, 0.24].map(|w| w * i as f32)));
        for t in [self.curves, self.contour] {
            ensure!(
                t.usage().contains(wgpu::TextureUsages::COPY_DST),
                "S6 asset upload requires COPY_DST"
            );
        }
        queue.write_texture(
            self.curves.as_image_copy(),
            bytemuck::cast_slice(&curves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4096),
                rows_per_image: Some(2),
            },
            self.curves.size(),
        );
        ensure!(
            CONTOUR_SOURCE.len() == 128 * 128 * 8,
            "S6 contour source length"
        );
        let mut atlas = vec![0u8; CONTOUR_SOURCE.len()];
        for layer in 0..2 {
            for i in 0..128 * 128 {
                atlas[(layer * 128 * 128 + i) * 4..(layer * 128 * 128 + i + 1) * 4]
                    .copy_from_slice(&CONTOUR_SOURCE[i * 8 + layer * 4..i * 8 + layer * 4 + 4]);
            }
        }
        queue.write_texture(
            self.contour.as_image_copy(),
            &atlas,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512),
                rows_per_image: Some(128),
            },
            self.contour.size(),
        );
        Ok(())
    }
}
