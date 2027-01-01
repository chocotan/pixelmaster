//! The mask mode defines both model conditioning and the final pixel gate.
//! Keep this match exhaustive so a new mode has to choose its output policy.
use super::{
    body, eye,
    gate::{Gate, GridGuard, PixelGate},
    hair_halo, makeup, skin, tattoo, MaskRequest,
};
use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::MaskMode;
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

pub(super) enum SampledMask {
    HairHalo(hair_halo::HairHaloChannels),
    HairPersonHalo(hair_halo::HairPersonHaloChannels),
    TattooFill { skin: Vec<f32>, excl: Vec<f32> },
    MakeupRemoval(makeup::MakeupRemovalChannels),
    ProtectedSkin(skin::SkinChannels),
    Direct { mask: Vec<f32>, preserved: Vec<f32> },
}

impl SampledMask {
    fn single(mask: Vec<f32>) -> Self {
        Self::Direct {
            mask,
            preserved: Vec::new(),
        }
    }

    pub(super) fn sample(request: MaskRequest<'_>) -> Result<(Self, Gate)> {
        use MaskMode as M;
        let MaskRequest {
            context,
            roi,
            rect,
            edge,
            ..
        } = request;
        let grid = Gate::Grid(GridGuard::None);
        let semantic = Gate::Exact(PixelGate::Semantic);
        let regular = |gate| -> Result<_> {
            let (mask, preserved) = sample_standard_or_sclera(request)?;
            Ok((Self::Direct { mask, preserved }, gate))
        };
        let protected_skin =
            || -> Result<_> { Ok((Self::ProtectedSkin(skin::sample(request)?), grid)) };
        match roi.mode {
            M::HairHalo => Ok((
                Self::HairHalo(hair_halo::sample_hair_halo_channels(request)?),
                grid,
            )),
            M::HairPersonHalo => Ok((
                Self::HairPersonHalo(hair_halo::sample_hair_person_halo_channels(request)?),
                grid,
            )),
            M::HairGloss => Ok((
                Self::single(context.hair_gloss_mask(roi, rect, edge)?),
                grid,
            )),
            M::HairGray => Ok((Self::single(context.hair_gray_mask(roi, rect, edge)?), grid)),
            M::HairColorUnify => Ok((
                Self::single(context.hair_color_mask(roi, rect, edge)?),
                grid,
            )),
            M::ClavicleChest => {
                let (mask, preserved) = body::sample_clavicle(request)?;
                Ok((Self::Direct { mask, preserved }, semantic))
            }
            M::ArmpitFold => Ok((Self::single(body::sample_armpit(request)?), semantic)),
            M::EyelidCrease => Ok((
                Self::single(eye::sample_eyelid_crease(request)?),
                Gate::Grid(GridGuard::Eyelid),
            )),
            M::BodySkinFillInkHoles => {
                let (skin, excl) = tattoo::sample_tattoo_body_skin(request)?;
                Ok((
                    Self::TattooFill { skin, excl },
                    Gate::Grid(GridGuard::Tattoo),
                ))
            }
            M::MakeupRemoval => Ok((
                Self::MakeupRemoval(makeup::sample_makeup_removal(request)?),
                grid,
            )),
            M::StrictMole | M::BlemishVisibleEyeSafe | M::FaceSkinNoMakeupProtect => {
                protected_skin()
            }
            M::Standard
                if roi.semantic == Sem::FaceSkin as usize
                    || roi.semantic == Sem::AllSkin as usize =>
            {
                protected_skin()
            }
            M::TeethDilated(_) | M::HairDilated(_) | M::UpperEyelidOnly | M::EyeSclera => {
                regular(grid)
            }
            M::StretchMarks => regular(Gate::Exact(PixelGate::Stretch)),
            M::FootLowerLegClean(side) => regular(Gate::Exact(PixelGate::Foot(side))),
            M::Standard
            | M::IncludeLips
            | M::BodyBlemish
            | M::NeckSkinClean
            | M::BodySkinClean
            | M::BodySkinUnify
            | M::FaceRefClean => regular(semantic),
        }
    }

    pub(super) fn finish(self, request: MaskRequest<'_>) -> (Vec<f32>, Vec<f32>) {
        let MaskRequest {
            context,
            roi,
            rect,
            edge,
            ..
        } = request;
        let mask = match self {
            Self::HairHalo(ch) => hair_halo::build_hair_halo_mask(context, roi, rect, edge, &ch),
            Self::HairPersonHalo(ch) => {
                hair_halo::build_hair_person_halo_mask(context, roi, rect, edge, &ch)
            }
            Self::TattooFill { skin, excl } => tattoo::tattoo_fill_ink_holes(&skin, &excl, edge),
            Self::MakeupRemoval(ch) => makeup::build_makeup_removal_mask(&ch, edge),
            Self::ProtectedSkin(ch) => skin::build(request, &ch),
            Self::Direct { mask, preserved } => {
                let grid = match roi.mode {
                    MaskMode::TeethDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
                    MaskMode::HairDilated(rad) => context.hair_part_support(
                        roi,
                        rect,
                        edge,
                        dilate_blur_2d(&mask, edge, rad, 4),
                    ),
                    _ => mask,
                };
                return (grid, preserved);
            }
        };
        (mask, Vec::new())
    }
}
fn sample_standard_or_sclera(request: MaskRequest<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
    let is_eye_sclera = roi.mode == MaskMode::EyeSclera;
    let mut mask = vec![0.0f32; edge * edge];
    let fill_row = |y: usize, row: &mut [f32], mut preserve: Option<&mut [f32]>| -> Result<()> {
        checkpoint()?;
        let py = grid.y(y);
        for (x, value) in row.iter_mut().enumerate() {
            let px = grid.x(x);
            if is_eye_sclera {
                let pt = context.semantic_point(px, py);
                let (gate, core) = pt.eye_sclera_and_iris(roi.slot);
                *value = gate;
                if let Some(p) = preserve.as_deref_mut() {
                    p[x] = core;
                }
            } else {
                *value = context.allowed(px, py, roi);
                if let Some(p) = preserve.as_deref_mut() {
                    p[x] = context.mask(px, py, roi.slot, Sem::Iris as usize);
                }
            }
        }
        Ok(())
    };
    let preserved = if roi.iris {
        let mut preserved = vec![0.0f32; edge * edge];
        mask.par_chunks_exact_mut(edge)
            .zip(preserved.par_chunks_exact_mut(edge))
            .enumerate()
            .try_for_each(|(y, (row, preserve))| fill_row(y, row, Some(preserve)))?;
        preserved
    } else {
        mask.par_chunks_exact_mut(edge)
            .enumerate()
            .try_for_each(|(y, row)| fill_row(y, row, None))?;
        Vec::new()
    };
    Ok((mask, preserved))
}
