//! Pass the expression and AI reshape landmarks into the local surgery kernels.
use super::{
    compose::Sampler,
    ordered::{take_eye_refinement, FacePrefix, LocalWarp},
};
use super::{
    face, BrowField, CanonicalContourField, ChinWidth, CranialArchField, CrownMeshField, Face,
    FaceFrame, FaceGrid, FaceProtection, Fluency, ForeheadField, HairVolumeMeshField,
    LiquifyParams, MouthField, NoseField, OrganFields, PhotoAnalysis, PreparedFace, SlimRoute,
    SmallFaceField, UvMeshField,
};
use crate::warp::uv_mesh::neighbor_face_points;
use std::borrow::Cow;

pub(super) fn faces(
    analysis: &PhotoAnalysis,
    active_face: Option<usize>,
    liquify: &LiquifyParams,
    grid: FaceGrid,
    protection: Option<FaceProtection<'_>>,
    fluency: &Fluency<'_>,
) -> Vec<PreparedFace> {
    let setup = Setup {
        analysis,
        active_face,
        liquify,
        grid,
        protection,
    };
    let sampler = Sampler {
        grid,
        guard: protection.map(|v| v.semantic),
    };
    let mut faces = Vec::new();
    for (idx, f) in analysis.context.faces.iter().enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        let has_smooth_flow = fluency.owns(idx);
        let raw_frame = FaceFrame::from_face(f);
        let (face, prefix) = FacePrefix::prepare(analysis, idx, liquify, &sampler, fluency);
        let frame = match &face {
            Cow::Borrowed(_) => raw_frame,
            Cow::Owned(moved) => FaceFrame::from_face(moved).or(raw_frame),
        };
        let entry = setup.prepare_face(idx, &face, frame.as_ref(), has_smooth_flow, prefix);
        if has_smooth_flow || entry.layer_bounds().next().is_some() {
            faces.push(entry);
        }
    }
    faces
}

struct Setup<'a> {
    analysis: &'a PhotoAnalysis,
    active_face: Option<usize>,
    liquify: &'a LiquifyParams,
    grid: FaceGrid,
    protection: Option<FaceProtection<'a>>,
}

impl Setup<'_> {
    fn prepare_face(
        &self,
        idx: usize,
        f_active: &Face,
        frame: Option<&FaceFrame>,
        has_smooth_flow: bool,
        prefix: FacePrefix,
    ) -> PreparedFace {
        let Self {
            analysis,
            active_face,
            liquify,
            grid,
            protection,
        } = *self;
        let guard = protection.map(|view| view.semantic);
        let [sw_f, sh_f] = grid.source_px();
        let [fw, fh] = grid.size;
        let [fscale_x, fscale_y] = grid.scale;
        let neighbors = neighbor_face_points(&analysis.context.faces, idx);
        let small_face = frame.and_then(|fr| {
            SmallFaceField::build(f_active, fr, liquify, guard, &neighbors, sw_f, sh_f, fw, fh)
        });
        let cranial =
            frame.and_then(|fr| CranialArchField::build(f_active, fr, liquify, guard, sw_f, sh_f));
        let hair_volume = HairVolumeMeshField::build(
            f_active,
            liquify,
            analysis,
            active_face,
            guard,
            &neighbors,
            [fw, fh],
        );
        let crown = CrownMeshField::build(f_active, liquify, guard, analysis, &neighbors, [fw, fh]);
        let uv_mesh = frame.and_then(|fr| {
            UvMeshField::build(
                f_active, fr, liquify, protection, &neighbors, sw_f, sh_f, fw, fh,
            )
        });
        // A 106-point face can also produce a UV mesh. Route by the
        // consumed slot, independently of the contour smoothing flow.
        let slim_route = if uv_mesh.as_ref().is_some_and(|u| u.has_face_lift) {
            SlimRoute::Uv
        } else {
            SlimRoute::Contour
        };
        let forehead = frame.and_then(|fr| ForeheadField::build(f_active, fr, liquify, sw_f, sh_f));
        let mut contour_input = *liquify;
        let chin_width = frame.and_then(|fr| {
            ChinWidth::take(
                f_active,
                fr,
                &mut contour_input,
                guard,
                [fscale_x, fscale_y],
            )
        });
        let contour = frame.and_then(|fr| {
            CanonicalContourField::build(
                f_active,
                fr,
                &contour_input,
                slim_route,
                has_smooth_flow,
                guard,
                fscale_x,
                fscale_y,
            )
        });
        let organs = self.prepare_organs(idx, f_active, frame);
        PreparedFace {
            small_face,
            cranial,
            hair_volume,
            crown,
            uv_mesh,
            contour,
            chin_width,
            forehead,
            prefix,
            organs,
        }
    }

    fn prepare_organs(
        &self,
        idx: usize,
        f_active: &Face,
        frame: Option<&FaceFrame>,
    ) -> OrganFields {
        let grid = self.grid;
        let analysis = self.analysis;
        let [sw, sh] = grid.source;
        let [sw_f, sh_f] = grid.source_px();
        let [fscale_x, fscale_y] = grid.scale;
        // Already consumed by the earlier expression and symmetry stages.
        let mut remaining = LiquifyParams {
            smile: 0.,
            smile_3d: 0.,
            upper_lip: 0.,
            eye_sym: 0.,
            ..*self.liquify
        };
        // Negative M is after the contour. Positive M is a UV atlas control.
        let negative_m = if remaining.mouth_m < 0. {
            let p = LiquifyParams {
                mouth_m: std::mem::take(&mut remaining.mouth_m),
                ..Default::default()
            };
            LocalWarp::mouth(f_active, p, analysis, idx, grid)
        } else {
            None
        };
        let mut late = take_eye_refinement(&mut remaining);
        let eye_refine =
            frame.and_then(|fr| face::EyeField::take(f_active, fr, &mut late, grid.source_px()));
        let centers = eye_refine.as_ref().map(|field| field.centers);
        let liquid_warp = face::prepare_organ_warp(f_active, &late, sw, sh, centers);

        // Only controls left after a successful mesh are sent to the
        // analytic fallback, including faces with just 106 landmarks.
        let eye_mesh =
            frame.and_then(|fr| face::EyeField::take(f_active, fr, &mut remaining, [sw_f, sh_f]));
        let eye_centers = eye_mesh.as_ref().map(|field| field.centers);
        let nose_mesh = NoseField::take(
            f_active,
            frame,
            &mut remaining,
            [sw_f, sh_f],
            [fscale_x, fscale_y],
        );
        let mouth_mesh = MouthField::take(f_active, &mut remaining, analysis, idx);
        let brow_mesh = frame.and_then(|fr| BrowField::take(f_active, fr, &mut remaining));
        let organ_warp = face::prepare_organ_warp(f_active, &remaining, sw, sh, eye_centers);
        let organ_bounds = grid.organ_bounds(frame);
        OrganFields {
            negative_m,
            eye_refine,
            liquid_warp,
            brow_mesh,
            mouth_mesh,
            nose_mesh,
            eye_mesh,
            organ_warp,
            organ_bounds,
        }
    }
}
