//! Prepare each selected face in detection order. Expression and eye
//! symmetry see the same post-TPS landmarks.
use super::{
    face, BrowField, CanonicalContourField, ChinWidth, CranialArchField, CrownMeshField, Face,
    FaceFrame, FaceGrid, FaceProtection, Fluency, ForeheadField, HairVolumeMeshField,
    LiquifyParams, MouthField, NoseField, OrganFields, PhotoAnalysis, PreparedFace, SlimRoute,
    SmallFaceField, SmileField, TpsSymmetryField, UvMeshField,
};
use crate::warp::uv_mesh::neighbor_face_points;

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
    let mut faces = Vec::new();
    for (idx, f) in analysis.context.faces.iter().enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        let has_smooth_flow = fluency.owns(idx);
        let raw_frame = FaceFrame::from_face(f);
        let warped_for_fluency = has_smooth_flow.then(|| fluency.forward(f));
        let f_active: &Face = warped_for_fluency.as_ref().unwrap_or(f);
        let frame = if warped_for_fluency.is_some() {
            FaceFrame::from_face(f_active).or(raw_frame)
        } else {
            raw_frame
        };
        let entry = setup.prepare_face(idx, f_active, frame.as_ref(), has_smooth_flow);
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
        let tps_sym =
            frame.and_then(|fr| TpsSymmetryField::build(f_active, fr, liquify, &neighbors));
        let organs = self.prepare_organs(idx, f_active, frame, tps_sym.as_ref());
        PreparedFace {
            small_face,
            cranial,
            hair_volume,
            crown,
            uv_mesh,
            contour,
            chin_width,
            forehead,
            tps_sym,
            organs,
        }
    }

    fn prepare_organs(
        &self,
        idx: usize,
        f_active: &Face,
        frame: Option<&FaceFrame>,
        tps_sym: Option<&TpsSymmetryField>,
    ) -> OrganFields {
        let Self {
            analysis,
            liquify,
            grid,
            protection,
            ..
        } = *self;
        let guard = protection.map(|view| view.semantic);
        let [sw, sh] = grid.source;
        let [sw_f, sh_f] = grid.source_px();
        let [fscale_x, fscale_y] = grid.scale;
        let eye_sym_stats = if liquify.eye_sym > 0.01 {
            guard.and_then(|g| g.eye_symmetry_stats(f_active, sw_f, sh_f))
        } else {
            None
        };
        // Each local mesh consumes its own controls once. The remaining controls
        // still use Mode B, including the 106-point compatibility path.
        let mut remaining = *liquify;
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
        // Fit expression and eye symmetry to the same post-TPS landmarks.
        let warped_face = tps_sym
            .filter(|_| liquify.eye_sym > 0.01 || liquify.smile > 0. || liquify.smile_3d > 0.)
            .map(|sym| sym.forward_warp_face(f_active, guard, fscale_x, fscale_y));
        let smile = SmileField::take(
            warped_face.as_ref().unwrap_or(f_active),
            &mut remaining,
            analysis,
            idx,
        );
        let eye_after_symmetry = warped_face.as_ref().filter(|_| liquify.eye_sym > 0.01);
        let (eye_sym_tables, remaining_eye_stats) = if let Some(warped_face) = eye_after_symmetry {
            let tables = face::build_eye_symmetry_geometry_tables(
                warped_face,
                liquify,
                sw,
                sh,
                eye_sym_stats,
            );
            remaining.eye_sym = 0.0;
            (tables, None)
        } else {
            (Vec::new(), eye_sym_stats)
        };
        let organ_tables = if remaining.organ_active() {
            face::build_organ_geometry_tables_with_eye_sym(
                f_active,
                &remaining,
                sw,
                sh,
                remaining_eye_stats,
                eye_centers,
            )
        } else {
            Vec::new()
        };
        let organ_bounds = if let Some(fr) = frame {
            let r = fr.bw.max(fr.fh) * 1.15;
            [
                fr.face_center[0] - r,
                fr.face_center[1] - r,
                fr.face_center[0] + r,
                fr.face_center[1] + r,
            ]
        } else {
            [0.0, 0.0, sw_f, sh_f]
        };
        OrganFields {
            smile,
            brow_mesh,
            mouth_mesh,
            nose_mesh,
            eye_mesh,
            eye_sym_tables,
            organ_tables,
            organ_bounds,
        }
    }
}
