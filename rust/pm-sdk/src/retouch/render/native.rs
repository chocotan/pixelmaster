//! Projection of retained native materials onto a full frame or a source-aligned viewport.
//! Detection follows EXEC_ORDER. Projection has its own established blend order.
use super::*;
use crate::retouch::features::NativePatches;
use crate::CancellationToken;

pub(super) enum Surface {
    WholeCanvas,
    Viewport,
}

pub(super) struct NativeProjection<'a> {
    strengths: &'a [f32; COUNT],
    passes: Vec<(StageId, StageRoute)>,
    teeth: Vec<usize>,
    glasses: bool,
}

impl<'a> NativeProjection<'a> {
    /// Every active stage must be projectable. A mixed recipe must use the common
    /// compositor, otherwise it would silently drop the non-native corrections.
    pub fn select(
        cache: Option<&Cache>,
        strengths: &'a [f32; COUNT],
        routes: &StageRoutes,
        surface: Surface,
    ) -> Option<Self> {
        // A native-only projection bypasses group restores. Keep its exact
        // sampling path when no selected beard evidence or consumer exists.
        let beard = makeup_protect::Layer::Beard;
        if cache.and_then(|c| c.features.as_ref()).is_some_and(|ctx| beard.enabled(ctx))
            && beard.has_consumer(strengths)
        {
            return None;
        }
        let teeth = features::Teeth::active(cache, strengths);
        let glasses = features::Glasses::active(cache, strengths[StageId::GlassesGlare.index()]);
        let mut passes = Vec::new();
        for id in registry::EXEC_ORDER_IDS {
            let degree = strengths[id.index()];
            if degree == 0.0 {
                continue;
            }
            let route = routes.get(id);
            if degree < 0.0 && route != StageRoute::Texture {
                return None;
            }
            match route {
                StageRoute::Standard => return None,
                StageRoute::StripCandidate => {
                    if !teeth.contains(&id.index()) && !(id == StageId::GlassesGlare && glasses) {
                        return None;
                    }
                }
                // The garment pyramid uses whole-canvas pixels and has no viewport projector.
                StageRoute::Clothes if matches!(surface, Surface::Viewport) => return None,
                _ => passes.push((id, route)),
            }
        }
        if passes.is_empty() && teeth.is_empty() && !glasses {
            return None;
        }
        // Stable sort keeps the registered order of wrinkle zones sharing a producer.
        passes.sort_by_key(|&(_, route)| match route {
            StageRoute::Clothes => 0,
            StageRoute::DarkCircles => 1,
            StageRoute::EyeBag => 2,
            StageRoute::Texture => 3,
            StageRoute::Hair => 4,
            StageRoute::ChinFold => 5,
            StageRoute::Jawline => 6,
            StageRoute::ChinShadow => 7,
            StageRoute::Neck => 8,
            StageRoute::Wrinkles(_) => 9,
            StageRoute::Lip => 10,
            StageRoute::SkinFlat => 11,
            StageRoute::SkinStereo => 12,
            StageRoute::Deoil => 13,
            StageRoute::Eyelid => 14,
            StageRoute::Standard | StageRoute::StripCandidate => unreachable!(),
        });
        Some(Self {
            strengths,
            passes,
            teeth,
            glasses,
        })
    }

    pub fn project(
        self,
        cache: &mut Cache,
        sub: SparseSubParams,
        output: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        use StageRoute as R;
        for (id, route) in self.passes {
            let degree = self.strengths[id.index()];
            let data = &mut cache.stages[id.index()]
                .as_mut()
                .with_context(|| format!("missing native material for {}", id.component_id()))?
                .data;
            data.apply_native(cache.features.as_ref(), degree, self.strengths, sub, cancel)?;
            match (route, &*data) {
                (R::Clothes, StageData::ClothesWrinkle(d)) => d.project_frame(output, cancel)?,
                (R::DarkCircles, StageData::Hyq(d)) => d.project(output, canvas, origin, cancel)?,
                (R::EyeBag, StageData::Qyd(d)) => d.project(output, canvas, origin, cancel)?,
                (R::Texture, StageData::Textured(d)) => {
                    d.project(output, canvas, origin, cancel)?
                }
                (R::Hair, StageData::HairSmooth(d)) => d.project(output, canvas, origin, cancel)?,
                (R::ChinFold, StageData::SxbV2Fold(d))
                | (R::ChinShadow, StageData::SxbV2Shadow(d)) => {
                    d.project(output, canvas, origin, cancel)?
                }
                (R::Jawline, StageData::Jawline(d)) => d.project(output, canvas, origin, cancel)?,
                (R::Neck, StageData::JwV6(d)) => d.project(output, canvas, origin, cancel)?,
                (R::Wrinkles(_), StageData::Wrinkles323(d)) => {
                    d.project_with(|projection| projection.project(output, canvas, origin, cancel))?
                }
                (R::Lip, StageData::CwV6(d)) => d.project(output, canvas, origin, cancel)?,
                (R::SkinFlat, StageData::SkinDbFlat(d))
                | (R::SkinStereo, StageData::SkinDbStereo(d)) => {
                    d.project(output, canvas, origin, cancel)?
                }
                (R::Deoil, StageData::QygV21(d)) => d.project(output, canvas, origin, cancel)?,
                (R::Eyelid, StageData::EyelidV2(d)) => d.project(output, canvas, origin, cancel)?,
                _ => bail!(
                    "incompatible native stage material for {}",
                    id.component_id()
                ),
            }
        }
        features::Teeth::project_frame(
            cache,
            &self.teeth,
            self.strengths,
            output,
            canvas,
            origin,
            cancel,
        )?;
        if self.glasses {
            features::Glasses::project_frame(
                cache,
                self.strengths[StageId::GlassesGlare.index()],
                output,
                canvas,
                origin,
                cancel,
            )?;
        }
        Ok(())
    }
}
