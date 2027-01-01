//! One strength application per native material, followed by read-only projection.
//! Running model inputs and parallel final strips share the same pixel coordinates.
use super::*;
use crate::retouch::features::NativePatches;

impl StageData {
    pub(in crate::retouch) fn apply_native(
        &mut self,
        context: Option<&features::Context>,
        degree: f32,
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        match self {
            StageData::Hyq(data) => data.apply(degree, cancel)?,
            StageData::Qyd(data) => data.apply(degree, sub.wocan_keep, cancel)?,
            StageData::QygV21(data) => data.apply(degree, cancel)?,
            StageData::EyelidV2(data) => data.apply(degree, sub, cancel)?,
            StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data) => {
                data.apply(degree, sub, cancel)?
            }
            StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data) => {
                data.apply(degree, cancel)?
            }
            StageData::JwV6(data) => data.apply(degree, cancel)?,
            StageData::Wrinkles323(data) => data.apply(strengths, sub, cancel)?,
            StageData::CwV6(data) => data.apply(degree, cancel)?,
            StageData::Textured(data) => data.apply(degree, cancel)?,
            StageData::ClothesWrinkle(data) => {
                let ctx = context.context("missing context for ClothesWrinkle")?;
                data.apply(ctx, sub, cancel)?;
            }
            StageData::HairSmooth(data) => data.apply(degree, sub.hair_replacement, cancel)?,
            StageData::Jawline(data) => data.apply(degree, cancel)?,
            #[cfg(test)]
            StageData::Full(_) => {}
            StageData::Glasses(_)
            | StageData::Teeth(_)
            | StageData::Sparse(_)
            | StageData::Gpu512(_) => {}
        }
        Ok(())
    }

    /// Apply a native correction to an RGB strip. The local row range is
    /// relative to origin. The optional canvas distinguishes a preview of the
    /// entire image from a cropped viewport of the full-resolution source.
    pub(super) fn project_native_rgb(
        &self,
        rgb: &mut [f32],
        strip: RgbStrip,
        degree: f32,
    ) -> Result<()> {
        let RgbStrip {
            width,
            y,
            rows,
            canvas,
            origin,
        } = strip;
        // Each adapter retains a concrete type and sampling kernel. Only the
        // coordinate convention and the invocation are shared.
        macro_rules! project {
            ($data:ident) => {{
                let canvas = canvas.unwrap_or_else(|| $data.full_extent());
                $data.project_rgb_f32(rgb, width, y, rows, canvas, origin)
            }};
        }
        match self {
            Self::Hyq(data) => project!(data),
            Self::Qyd(data) => project!(data),
            Self::Textured(data) => project!(data),
            Self::HairSmooth(data) => project!(data),
            Self::Jawline(data) => project!(data),
            Self::QygV21(data) => project!(data),
            Self::EyelidV2(data) => project!(data),
            Self::SkinDbFlat(data) | Self::SkinDbStereo(data) => project!(data),
            Self::SxbV2Fold(data) | Self::SxbV2Shadow(data) => project!(data),
            Self::JwV6(data) => project!(data),
            Self::Wrinkles323(data) => data.project_with(|projection| project!(projection)),
            Self::CwV6(data) => project!(data),
            Self::ClothesWrinkle(data) => {
                // A clipped model row is still addressed in the full garment canvas.
                let stride = canvas.map_or(width, |size| size[0] as usize);
                let offset = (origin[1] as usize + y) * stride + origin[0] as usize;
                data.project_rgb_f32_slice(rgb, offset, degree)
            }
            #[cfg(test)]
            Self::Full(_) => bail!("expected native RGB stage"),
            Self::Glasses(_)
            | Self::Teeth(_)
            | Self::Sparse(_)
            | Self::Gpu512(_) => bail!("expected native RGB stage"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RgbStrip {
    pub width: usize,
    pub y: usize,
    pub rows: usize,
    pub canvas: Option<[u32; 2]>,
    pub origin: [u32; 2],
}

impl RgbStrip {
    pub fn new(
        view: View,
        origin: [u32; 2],
        width: usize,
        height: usize,
        y: usize,
        rows: usize,
    ) -> Self {
        let canvas = match view {
            View::Region { .. } => None,
            _ => Some([width as u32, height as u32]),
        };
        Self {
            width,
            y,
            rows,
            canvas,
            origin,
        }
    }
}
