//! Choose fixed samples once and share the result with the inverse
//! mapper and both stages of geometric relaxation.
use super::super::jacobian::{
    enforce_corner_fold_and_convergence_guard_with_pin, enforce_jacobian_safety_in_bbox_with_pin,
};
use super::{
    lift_solver::LiftSolver, FaceGrid, LiquifyParams, NoseField, PreparedFace, SemanticWarpGuard,
};
use std::borrow::Cow;

pub(super) struct FacePins<'a> {
    pub(super) has_width: bool,
    pub(super) mask: Option<Cow<'a, [u8]>>,
}

impl<'a> FacePins<'a> {
    pub(super) fn select(
        liquify: &LiquifyParams,
        faces: &[PreparedFace],
        grid: FaceGrid,
        guard: Option<&'a SemanticWarpGuard>,
    ) -> Self {
        let [fw, fh] = grid.size;
        // Width is an independent contribution. Its moving contacts must not
        // switch off the constraints of e.g. a chin tuck in a mixed edit.
        let has_width = faces.iter().any(|fe| fe.chin_width.is_some());
        let mut protected = *liquify;
        if has_width {
            protected.shouxiaba = 0.0;
        }
        let width_only = has_width && !protected.contour_active() && !protected.organ_active();
        // Hold FaceLift's already tapered occluder cores through both relaxation passes.
        // Other macro contours have no equivalent pre-taper and retain their own policy.
        let slim_only = {
            let mut rest = protected;
            rest.face_slim = 0.0;
            rest.face_slim_left = 0.0;
            rest.face_slim_right = 0.0;
            !rest.contour_active() && !rest.organ_active()
        };
        let macro_contour_active = liquify.face_slim != 0.0
            || liquify.face_slim_left != 0.0
            || liquify.face_slim_right != 0.0
            || liquify.v_face != 0.0
            || liquify.v_face_left != 0.0
            || liquify.v_face_right != 0.0
            || liquify.quangu != 0.0
            || liquify.quangu_left != 0.0
            || liquify.quangu_right != 0.0
            || liquify.hegu != 0.0
            || liquify.hegu_left != 0.0
            || liquify.hegu_right != 0.0
            || liquify.face_width != 0.0
            || liquify.face_width_left != 0.0
            || liquify.face_width_right != 0.0;
        let pin_mask = if width_only {
            None
        } else if slim_only {
            guard.map(SemanticWarpGuard::face_slim_pin_mask)
        } else if macro_contour_active {
            None
        } else {
            guard.and_then(SemanticWarpGuard::hand_pin_mask)
        };
        // In a nose-only edit the inner eyes, lips and jaw must remain fixed
        // through relaxation. Mixed edits can intentionally move those regions.
        let mut mask = pin_mask.map(Cow::Borrowed);
        if faces.iter().any(|fe| fe.organs.nose_mesh.is_some()) && NoseField::exclusive(protected) {
            let mut pins = pin_mask.map_or_else(|| vec![0; fw * fh], <[u8]>::to_vec);
            for nose in faces.iter().filter_map(|fe| fe.organs.nose_mesh.as_ref()) {
                nose.pin_samples(&mut pins, fw, fh);
            }
            mask = Some(Cow::Owned(pins));
        }
        Self { has_width, mask }
    }

    pub(super) fn relax(
        &self,
        xy: &mut [f32],
        grid: FaceGrid,
        bbox: [usize; 4],
        lift: Option<&LiftSolver<'_>>,
    ) {
        let [fw, fh] = grid.size;
        let [sw_f, sh_f] = grid.source_px();
        let pin_mask = self.mask.as_deref();
        // Layer 5b: Local Jacobian anti-fold relaxation + bilinear cell-corner convergence guard.
        let step_x = sw_f / fw as f32;
        let step_y = sh_f / fh as f32;

        if let Some(lift) = lift {
            lift.relax(xy, bbox, pin_mask);
        } else {
            enforce_jacobian_safety_in_bbox_with_pin(xy, fw, fh, step_x, step_y, bbox, pin_mask);
            enforce_corner_fold_and_convergence_guard_with_pin(
                xy, fw, fh, step_x, step_y, pin_mask,
            );
        }
    }
}
