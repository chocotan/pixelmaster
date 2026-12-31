pub(crate) mod anatomy;
pub(crate) mod edges;

pub(crate) use anatomy::{
    eyelash_rim_protection_at_source_point, face_landmarks_in_roi,
    rasterize_eyelash_rim_protection, rasterize_strict_mole_landmark_protection, HeadFrame,
    HeadRollBelt,
};
pub(crate) use edges::apply_semantic_diff_gate;
