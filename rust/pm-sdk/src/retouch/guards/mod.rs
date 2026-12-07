pub(crate) mod anatomy;
pub(crate) mod edges;

pub(crate) use anatomy::{
    face_landmarks_in_roi, rasterize_strict_mole_landmark_protection, HeadFrame, HeadRollBelt,
};
pub(crate) use edges::{
    apply_semantic_diff_gate, silhouette_interior_coverage, smooth_edge_keep, sunlit_cliff_keep,
};
