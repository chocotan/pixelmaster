//! Fit expressions on the input face, carry landmarks forward to the next
//! stage, and retain the inverse maps for image sampling.
use super::compose::Sampler;
use super::{
    face, AnalyticWarp, Face, FaceFrame, FaceGrid, Fluency, LiquifyParams, MouthField,
    PhotoAnalysis, SemanticWarpGuard, SmileField, TpsSymmetryField,
};
use crate::warp::{uv_mesh::neighbor_face_points, GingivaPrefix};
use std::borrow::Cow;

type Point = [f32; 2];

impl GingivaPrefix {
    /// Materialize these controls before a visible gingiva correction.
    /// Without that correction the dense path samples them directly.
    pub fn for_controls(p: &LiquifyParams) -> Self {
        Self {
            smile: p.smile,
            smile_3d: p.smile_3d,
            upper_lip: p.upper_lip,
        }
    }

    pub fn active(self) -> bool {
        self.smile != 0. || self.smile_3d != 0. || self.upper_lip != 0.
    }

    fn for_landmarks(p: &LiquifyParams) -> Self {
        p.gingiva_prefix.unwrap_or_else(|| Self::for_controls(p))
    }
}

/// The fallback for missing native points travels in the same slot as its
/// mesh. A rejected native smile consumes its controls and never falls back.
pub(super) enum LocalWarp {
    Smile(SmileField),
    Mouth(MouthField),
    Analytic(AnalyticWarp, [f32; 4]),
}

impl LocalWarp {
    fn analytic(face: &Face, p: &LiquifyParams, grid: FaceGrid) -> Option<Self> {
        let [w, h] = grid.source;
        let warp = face::prepare_organ_warp(face, p, w, h, None);
        (!warp.is_empty())
            .then(|| Self::Analytic(warp, grid.organ_bounds(FaceFrame::from_face(face).as_ref())))
    }

    pub(super) fn mouth(
        face: &Face,
        mut p: LiquifyParams,
        analysis: &PhotoAnalysis,
        index: usize,
        grid: FaceGrid,
    ) -> Option<Self> {
        MouthField::take(face, &mut p, analysis, index)
            .map(Self::Mouth)
            .or_else(|| Self::analytic(face, &p, grid))
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        match self {
            Self::Smile(f) => f.bounds(),
            Self::Mouth(f) => f.bounds(),
            Self::Analytic(_, b) => *b,
        }
    }

    #[inline]
    pub(super) fn sample(&self, sampler: &Sampler<'_>, [x, y]: Point) -> Point {
        let [sx, sy] = sampler.grid.scale;
        match self {
            Self::Smile(f) => f.eval(x, y, sampler.guard, sx, sy),
            Self::Mouth(f) => f.eval(x, y, sampler.guard, sx, sy),
            Self::Analytic(t, b) => sampler.map_analytic(t, *b, [x, y]),
        }
    }
}

impl FaceGrid {
    pub(super) fn organ_bounds(self, frame: Option<&FaceFrame>) -> [f32; 4] {
        if let Some(fr) = frame {
            let [x, y] = fr.face_center;
            let radius = fr.bw.max(fr.fh) * 1.15;
            [x - radius, y - radius, x + radius, y + radius]
        } else {
            let [w, h] = self.source_px();
            [0., 0., w, h]
        }
    }
}

/// EyeRefine sits between the contour and UV layers. Remove these controls
/// before the earlier eye mesh or the 106-point fallback can consume them.
pub(super) fn take_eye_refinement(p: &mut LiquifyParams) -> LiquifyParams {
    macro_rules! transfer {
        ($($key:ident),+ $(,)?) => {
            LiquifyParams {
                $($key: std::mem::take(&mut p.$key),)+
                ..Default::default()
            }
        };
    }
    transfer!(
        eye_dist,
        eye_dist_left,
        eye_dist_right,
        eye_pos,
        eye_pos_left,
        eye_pos_right,
        eye_tilt,
        eye_tilt_left,
        eye_tilt_right,
        eye_width,
        eye_width_left,
        eye_width_right,
        eye_height,
        eye_height_left,
        eye_height_right,
        pupil_size,
        pupil_size_left,
        pupil_size_right,
    )
}

/// Inverse maps retained by the stages that also forward the detected points.
#[derive(Default)]
pub(super) struct FacePrefix {
    pub(super) smile: Option<LocalWarp>,
    pub(super) upper_lip: Option<LocalWarp>,
    pub(super) symmetry: Option<TpsSymmetryField>,
    pub(super) eye_warp: AnalyticWarp,
}

impl FacePrefix {
    pub(super) fn prepare<'a>(
        analysis: &'a PhotoAnalysis,
        index: usize,
        p: &LiquifyParams,
        sampler: &Sampler<'_>,
        fluency: &Fluency<'_>,
    ) -> (Cow<'a, Face>, Self) {
        let mut face = Cow::Borrowed(&analysis.context.faces[index]);
        let grid = sampler.grid;
        let mut prefix = Self::default();
        let controls = GingivaPrefix::for_landmarks(p);
        if controls.smile != 0. || controls.smile_3d != 0. {
            let mut expression = LiquifyParams {
                smile: controls.smile,
                smile_3d: controls.smile_3d,
                ..Default::default()
            };
            prefix.smile = SmileField::take(&face, &mut expression, analysis, index)
                .map(LocalWarp::Smile)
                .or_else(|| LocalWarp::analytic(&face, &expression, grid));
            if let Some(field) = &prefix.smile {
                forward(face.to_mut(), grid, |q| field.sample(sampler, q));
            }
        }
        if controls.upper_lip != 0. {
            let upper = LiquifyParams {
                upper_lip: controls.upper_lip,
                ..Default::default()
            };
            prefix.upper_lip = LocalWarp::mouth(&face, upper, analysis, index, grid);
            if let Some(field) = &prefix.upper_lip {
                forward(face.to_mut(), grid, |q| field.sample(sampler, q));
            }
        }
        if p.gingiva_prefix.is_some() {
            // G0 already changed the input image. Retain only the new coordinates.
            prefix.smile = None;
            prefix.upper_lip = None;
        }
        if fluency.owns(index) {
            face = Cow::Owned(fluency.forward(&face));
        }

        let [sx, sy] = grid.scale;
        prefix.symmetry = if p.sym_liquify > 0. {
            FaceFrame::from_face(&face).and_then(|frame| {
                TpsSymmetryField::build(
                    &face,
                    &frame,
                    p,
                    &neighbor_face_points(&analysis.context.faces, index),
                )
            })
        } else {
            None
        };
        if let Some(sym) = &prefix.symmetry {
            face = Cow::Owned(sym.forward_warp_face(&face, sampler.guard, sx, sy));
        }
        if p.eye_sym > 0.01 {
            let [w, h] = grid.source;
            let stats = sampler
                .guard
                .and_then(|g| g.eye_symmetry_stats(&face, w as f32, h as f32));
            prefix.eye_warp = face::prepare_eye_symmetry_warp(&face, p, w, h, stats);
            if !prefix.eye_warp.is_empty() {
                let bounds = grid.organ_bounds(FaceFrame::from_face(&face).as_ref());
                forward(face.to_mut(), grid, |q| {
                    sampler.map_analytic(&prefix.eye_warp, bounds, q)
                });
            }
        }
        (face, prefix)
    }
}

/// Invert the *guarded* backward sampler. Keep the best round trip when a
/// sharp protection edge makes the fixed-point solver oscillate.
fn forward(face: &mut Face, grid: FaceGrid, lookup: impl Fn(Point) -> Point) {
    let [w, h] = grid.source_px();
    for point in face
        .landmarks
        .iter_mut()
        .chain(face.landmarks_194.iter_mut().flatten())
    {
        let source = *point;
        if !(0.0..=w - 1.).contains(&source[0]) || !(0.0..=h - 1.).contains(&source[1]) {
            continue;
        }
        let mut q = source;
        let mut best = f32::INFINITY;
        for _ in 0..8 {
            let mapped = lookup(q);
            let error = [mapped[0] - source[0], mapped[1] - source[1]];
            let cost = error[0] * error[0] + error[1] * error[1];
            if !cost.is_finite() {
                break;
            }
            if cost < best {
                *point = q;
                best = cost;
                if cost < 1e-6 {
                    break;
                }
                q = [q[0] - error[0], q[1] - error[1]];
            } else {
                q = [(q[0] + point[0]) * 0.5, (q[1] + point[1]) * 0.5];
            }
        }
    }
}

/// The native 222 mesh is a consumer of the same post-80037000 landmarks.
/// Never feed the FaceLift displacement itself back into its no-lift baseline.
pub(in crate::warp::dense) fn forward_for_surgery(
    analysis: &PhotoAnalysis,
    p: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
    mut emit: impl FnMut(usize, Face),
) {
    if !(GingivaPrefix::for_landmarks(p).active()
        || p.face_fluency > 0.
        || p.sym_liquify > 0.
        || p.eye_sym > 0.01)
    {
        return;
    }
    let grid = FaceGrid::new(analysis.source_width, analysis.source_height, max_edge);
    let [w, h] = grid.size;
    let guard = SemanticWarpGuard::for_liquify(analysis, w, h, active_face, p);
    let sampler = Sampler {
        grid,
        guard: guard.as_deref(),
    };
    let fluency = Fluency::new(
        analysis,
        active_face,
        p.face_fluency,
        sampler.guard,
        grid.scale,
    );
    for index in 0..analysis.context.faces.len() {
        if active_face.is_some_and(|sel| sel != index) {
            continue;
        }
        let (face, _) = FacePrefix::prepare(analysis, index, p, &sampler, &fluency);
        if let Cow::Owned(face) = face {
            emit(index, face);
        }
    }
}
