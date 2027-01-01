//! Canonical zero-cost anatomical indices, landmark topologies, skeleton bones,
//! and semantic class contracts shared across `pm-ai` inference and warp passes.
//!
//! All enums use explicit `#[repr(...)]` discriminants matching their ONNX model
//! ABIs so indexing compiles down to identical constants with zero runtime overhead.

use std::ops::Range;

// ---------------------------------------------------------------------------
// COCO-17 Body Pose Topology
// ---------------------------------------------------------------------------

/// Standard COCO 17-keypoint body pose ordering (YOLOv8-Pose & Sapiens COCO-17 prefix).
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coco17Keypoint {
    Nose = 0,
    LeftEye = 1,
    RightEye = 2,
    LeftEar = 3,
    RightEar = 4,
    LeftShoulder = 5,
    RightShoulder = 6,
    LeftElbow = 7,
    RightElbow = 8,
    LeftWrist = 9,
    RightWrist = 10,
    LeftHip = 11,
    RightHip = 12,
    LeftKnee = 13,
    RightKnee = 14,
    LeftAnkle = 15,
    RightAnkle = 16,
}

impl Coco17Keypoint {
    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

impl From<Coco17Keypoint> for usize {
    #[inline]
    fn from(keypoint: Coco17Keypoint) -> Self {
        keypoint as usize
    }
}

/// Number of COCO body keypoints per detected pose.
pub const COCO_KEYPOINT_COUNT: usize = 17;

/// YOLOv8-Pose per-candidate feature vector length: 4 bbox + 1 score + 17 * 3 keypoints.
pub const YOLO_POSE_ROW_STRIDE: usize = 56;
pub const YOLO_POSE_SCORE_INDEX: usize = 4;
pub const YOLO_POSE_KEYPOINT_OFFSET: usize = 5;
pub const YOLO_POSE_KEYPOINT_STRIDE: usize = 3;

/// 14 anatomical skeleton bones connecting COCO-17 joints.
pub const COCO_BONES: [(Coco17Keypoint, Coco17Keypoint); 14] = [
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::RightShoulder),
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::LeftHip),
    (Coco17Keypoint::RightShoulder, Coco17Keypoint::RightHip),
    (Coco17Keypoint::LeftHip, Coco17Keypoint::RightHip),
    (Coco17Keypoint::LeftShoulder, Coco17Keypoint::LeftElbow),
    (Coco17Keypoint::LeftElbow, Coco17Keypoint::LeftWrist),
    (Coco17Keypoint::RightShoulder, Coco17Keypoint::RightElbow),
    (Coco17Keypoint::RightElbow, Coco17Keypoint::RightWrist),
    (Coco17Keypoint::LeftHip, Coco17Keypoint::LeftKnee),
    (Coco17Keypoint::LeftKnee, Coco17Keypoint::LeftAnkle),
    (Coco17Keypoint::RightHip, Coco17Keypoint::RightKnee),
    (Coco17Keypoint::RightKnee, Coco17Keypoint::RightAnkle),
    (Coco17Keypoint::Nose, Coco17Keypoint::LeftShoulder),
    (Coco17Keypoint::Nose, Coco17Keypoint::RightShoulder),
];

/// Head-cluster keypoints (nose, eyes, ears) used for head localization and frontal visibility.
pub const COCO_HEAD_KEYPOINTS: [Coco17Keypoint; 5] = [
    Coco17Keypoint::Nose,
    Coco17Keypoint::LeftEye,
    Coco17Keypoint::RightEye,
    Coco17Keypoint::LeftEar,
    Coco17Keypoint::RightEar,
];

/// 9 upper-body & core keypoints used to score overall pose reliability.
pub const COCO_IMPORTANT_KEYPOINTS: [Coco17Keypoint; 9] = [
    Coco17Keypoint::Nose,
    Coco17Keypoint::LeftEye,
    Coco17Keypoint::RightEye,
    Coco17Keypoint::LeftShoulder,
    Coco17Keypoint::RightShoulder,
    Coco17Keypoint::LeftElbow,
    Coco17Keypoint::RightElbow,
    Coco17Keypoint::LeftHip,
    Coco17Keypoint::RightHip,
];

/// Indices of shoulders, hips, knees, and ankles required by lower-body / leg-chain geometry.
pub const COCO_LEG_CHAIN_INDICES: [usize; 8] = [
    Coco17Keypoint::LeftShoulder as usize,
    Coco17Keypoint::RightShoulder as usize,
    Coco17Keypoint::LeftHip as usize,
    Coco17Keypoint::RightHip as usize,
    Coco17Keypoint::LeftKnee as usize,
    Coco17Keypoint::RightKnee as usize,
    Coco17Keypoint::LeftAnkle as usize,
    Coco17Keypoint::RightAnkle as usize,
];

/// Shared keypoint & detection confidence thresholds across pose consumers.
pub mod pose_confidence {
    pub const RELAXED: f32 = 0.20;
    pub const MEDIUM: f32 = 0.25;
    pub const MODERATE: f32 = 0.28;
    pub const DEFAULT: f32 = 0.30;
    pub const STRICT: f32 = 0.35;
}

// ---------------------------------------------------------------------------
// 5-Point Facial Landmarks (SCRFD / ArcFace Ordering)
// ---------------------------------------------------------------------------

/// SCRFD / ArcFace 5-point facial landmark ordering.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Face5Keypoint {
    LeftEye = 0,
    RightEye = 1,
    Nose = 2,
    LeftMouth = 3,
    RightMouth = 4,
}

impl Face5Keypoint {
    pub const ALL: [Self; FACE5_KEYPOINT_COUNT] = [
        Self::LeftEye,
        Self::RightEye,
        Self::Nose,
        Self::LeftMouth,
        Self::RightMouth,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

impl From<Face5Keypoint> for usize {
    #[inline]
    fn from(keypoint: Face5Keypoint) -> Self {
        keypoint as usize
    }
}

pub const FACE5_KEYPOINT_COUNT: usize = 5;
pub const FACE5_FLAT_FLOATS: usize = FACE5_KEYPOINT_COUNT * 2;

// ---------------------------------------------------------------------------
// Legacy 2D-106 Facial Landmark Topology (Compatibility Projection Layout)
// ---------------------------------------------------------------------------

/// 106-point facial landmark compatibility layout.
///
/// The third-party `landmark_2d106.onnx` runtime model has been retired; runtime
/// `Face::landmarks` is now projected zero-cost from our self-trained `pm_landmark_142`
/// (`landmarks_194`) via [`project_lm194_to_lm106`].
pub mod lm106 {
    use super::Range;

    pub const COUNT: usize = 106;
    pub const FLAT_FLOATS: usize = COUNT * 2;
    pub const JAW_CONTOUR_COUNT: usize = 33;

    pub const LEFT_EYE: Range<usize> = 33..43;
    pub const LEFT_BROW: Range<usize> = 43..52;
    pub const MOUTH: Range<usize> = 52..72;
    pub const NOSE: Range<usize> = 72..87;
    pub const RIGHT_EYE: Range<usize> = 87..97;
    pub const RIGHT_BROW: Range<usize> = 97..106;

    pub const BOTH_BROWS: [usize; 18] = [
        43, 44, 45, 46, 47, 48, 49, 50, 51,
        97, 98, 99, 100, 101, 102, 103, 104, 105,
    ];

    /// Ordered 33-point outer jawline contour (left temple -> chin -> right temple),
    /// matching `lm194::JAW` (`109..142`) 1:1.
    pub const JAW_33: [usize; JAW_CONTOUR_COUNT] = [
        1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0,
        24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27, 26, 25, 17,
    ];

    pub const LEFT_CONTOUR: [usize; 11] = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3];
    pub const RIGHT_CONTOUR: [usize; 11] = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19];

    pub const CHIN_TIP: usize = 0;
    pub const LEFT_TEMPLE: usize = 1;
    pub const RIGHT_TEMPLE: usize = 17;

    pub const LEFT_EYE_BOTTOM: usize = 33;
    pub const LEFT_EYE_OUTER: usize = 35;
    pub const LEFT_EYE_PUPIL: usize = 38;
    pub const LEFT_EYE_INNER: usize = 39;
    pub const LEFT_EYE_TOP: usize = 40;

    pub const RIGHT_EYE_BOTTOM: usize = 87;
    pub const RIGHT_EYE_PUPIL: usize = 88;
    pub const RIGHT_EYE_INNER: usize = 89;
    pub const RIGHT_EYE_OUTER: usize = 93;
    pub const RIGHT_EYE_TOP: usize = 94;

    pub const NOSE_BRIDGE_TOP: usize = 72;
    pub const NOSE_BRIDGE_MID: usize = 73;
    pub const NOSE_BRIDGE_LOWER: usize = 74;
    pub const NOSE_LEFT_WING: usize = 77;
    pub const NOSE_LEFT_NOSTRIL: usize = 78;
    pub const NOSE_SUBNASALE: usize = 80;
    pub const NOSE_RIGHT_WING: usize = 83;
    pub const NOSE_RIGHT_NOSTRIL: usize = 84;
    pub const NOSE_TIP: usize = 86;

    pub const MOUTH_LEFT_CORNER: usize = 52;
    pub const MOUTH_LOWER_CENTER: usize = 53;
    pub const MOUTH_RIGHT_CORNER: usize = 61;
    pub const MOUTH_UPPER_CENTER: usize = 71;
}

// ---------------------------------------------------------------------------
// 194-Point Cranial Landmark Topology (142 Primary + 52 Forehead/Temple)
// ---------------------------------------------------------------------------

/// Two-stage 194-point cranial landmark layout (`142 primary + 52 ext52`).
pub mod lm194 {
    use super::Range;

    pub const BASE_142: usize = 142;
    pub const EXTRA_52: usize = 52;
    pub const TOTAL: usize = BASE_142 + EXTRA_52;
    pub const FLAT_142: usize = BASE_142 * 2;
    pub const FLAT_52: usize = EXTRA_52 * 2;
    pub const POSE_EULER_LEN: usize = 3;
    pub const JAW_CONTOUR_COUNT: usize = 33;

    pub const LEFT_BROW: Range<usize> = 0..9;
    pub const RIGHT_BROW: Range<usize> = 9..18;
    pub const BROWS: Range<usize> = 0..18;

    /// Left eye in native model order: lid (`18..26`), auxiliary anchor (`26`), iris ring (`27..35`), center (`35`).
    /// Lid contour order: `18` outer corner, `19..21` upper lid (outer->inner, `20` top),
    /// `22` inner corner, `23..25` lower lid (inner->outer, `24` bottom).
    pub const LEFT_EYE: Range<usize> = 18..26;
    pub const LEFT_EYE_BLOCK: Range<usize> = 18..36;
    pub const LEFT_EYE_OUTER: usize = 18;
    pub const LEFT_EYE_TOP: usize = 20;
    pub const LEFT_EYE_INNER: usize = 22;
    pub const LEFT_EYE_BOTTOM: usize = 24;
    pub const LEFT_EYE_ANCHOR: usize = 26;
    pub const LEFT_IRIS_RING: Range<usize> = 27..35;
    pub const LEFT_PUPIL: usize = 35;

    /// Right eye in native model order: lid (`36..44`), auxiliary anchor (`44`), iris ring (`45..53`), center (`53`).
    /// Lid contour order: `36` outer corner, `37..39` upper lid (outer->inner, `38` top),
    /// `40` inner corner, `41..43` lower lid (inner->outer, `42` bottom).
    pub const RIGHT_EYE: Range<usize> = 36..44;
    pub const RIGHT_EYE_BLOCK: Range<usize> = 36..54;
    pub const RIGHT_EYE_OUTER: usize = 36;
    pub const RIGHT_EYE_TOP: usize = 38;
    pub const RIGHT_EYE_INNER: usize = 40;
    pub const RIGHT_EYE_BOTTOM: usize = 42;
    pub const RIGHT_EYE_ANCHOR: usize = 44;
    pub const RIGHT_IRIS_RING: Range<usize> = 45..53;
    pub const RIGHT_PUPIL: usize = 53;

    /// Nose bridge (`54..59`), viewer-left flank/wing/nostril (`59..66`), viewer-right flank/wing/nostril (`66..73`).
    pub const NOSE: Range<usize> = 54..73;
    pub const NOSE_BRIDGE_TOP: usize = 54;
    pub const NOSE_BRIDGE_MID: usize = 55;
    pub const NOSE_BRIDGE_LOWER: usize = 56;
    pub const NOSE_TIP: usize = 57;
    pub const NOSE_SUBNASALE: usize = 58;
    pub const NOSE_LEFT_WING: usize = 63;
    pub const NOSE_LEFT_NOSTRIL_OUTER: usize = 64;
    pub const NOSE_LEFT_NOSTRIL_CENTER: usize = 65;
    pub const NOSE_RIGHT_WING: usize = 70;
    pub const NOSE_RIGHT_NOSTRIL_OUTER: usize = 71;
    pub const NOSE_RIGHT_NOSTRIL_CENTER: usize = 72;

    /// Upper/lower outer (`73..95`) & inner (`95..107`) lip contours, followed by chin dimple (`107..109`).
    pub const MOUTH: Range<usize> = 73..107;
    pub const MOUTH_OUTER: Range<usize> = 73..95;
    pub const MOUTH_LEFT_CORNER: usize = 73;
    pub const MOUTH_UPPER_CENTER: usize = 78;
    pub const MOUTH_RIGHT_CORNER: usize = 83;
    pub const MOUTH_LOWER_CENTER: usize = 89;
    pub const MOUTH_INNER_UPPER_CENTER: usize = 98;
    pub const MOUTH_INNER_LOWER_CENTER: usize = 104;
    pub const CHIN_DIMPLE: Range<usize> = 107..109;

    /// 33-point outer jawline contour (`109..142`) matching `lm106::JAW_33`.
    pub const JAW: Range<usize> = 109..142;
    /// 17-point lower jawline chain (`117..134`: left jaw angle -> chin tip -> right jaw angle).
    pub const JAW_LOWER_17: Range<usize> = 117..134;
    pub const LEFT_TEMPLE: usize = 109;
    pub const LEFT_JAW_ANGLE: usize = 117;
    pub const CHIN_TIP: usize = 125;
    pub const RIGHT_JAW_ANGLE: usize = 133;
    pub const RIGHT_TEMPLE: usize = 141;

    /// 23-point forehead arch (`142..165`, right temple -> top -> left temple).
    pub const FOREHEAD_ARCH: Range<usize> = 142..165;
    pub const FOREHEAD_RIGHT: usize = 148;
    pub const FOREHEAD_TOP: usize = 153;
    pub const FOREHEAD_LEFT: usize = 158;

    /// Combined 56-point outer facial & forehead contour (`109..165`).
    pub const OUTER_CONTOUR: Range<usize> = 109..165;

    /// 25-point crown arch (`165..190`, left -> right) outlining the top of the skull.
    pub const CROWN_ARCH: Range<usize> = 165..190;
    /// Glabella / forehead-midline start (`190`): radial pole of the crown mesh.
    pub const GLABELLA_CENTER: usize = 190;
    /// 4-point forehead midline anchors (`190..194`, glabella -> forehead top).
    pub const MIDLINE: Range<usize> = 190..194;
    pub const EXTRA_REGION: Range<usize> = 142..194;
}

/// Verified anatomical index table mapping each legacy 106-point slot (`0..106`)
/// to its corresponding primary landmark index in `lm194` (`0..142`).
pub const LM106_FROM_LM194: [usize; lm106::COUNT] = [
    // 0..33: 33-point jawline (exact inverse of `lm106::JAW_33` -> `lm194::JAW`)
    125, 109, 118, 119, 120, 121, 122, 123, 124, 110, 111, 112, 113, 114, 115, 116, 117,
    141, 132, 131, 130, 129, 128, 127, 126, 140, 139, 138, 137, 136, 135, 134, 133,
    // 33..43: left eye (8-pt lid contour + true pupil `35` at slots 34 & 38)
    24, 35, 18, 25, 23, 35, 22, 20, 19, 21,
    // 43..52: left brow (exact 9-pt bijection with `lm194::LEFT_BROW`)
    0, 8, 7, 5, 6, 1, 2, 4, 3,
    // 52..72: mouth (outer + inner lip contours)
    73, 89, 106, 93, 91, 102, 85, 87, 104, 83, 98, 77, 75, 95, 96, 79, 81, 101, 100, 78,
    // 72..87: nose (bridge 54..56, tip 57, subnasale 58, L/R flanks, wings & nostrils)
    54, 55, 56, 59, 62, 63, 64, 65, 58, 66, 69, 70, 71, 72, 57,
    // 87..97: right eye (8-pt lid contour + true pupil `53` at slots 88 & 92)
    42, 53, 40, 41, 43, 53, 36, 38, 39, 37,
    // 97..106: right brow (exact 9-pt bijection with `lm194::RIGHT_BROW`)
    14, 15, 16, 17, 9, 13, 12, 11, 10,
];

/// Project 142- or 194-point landmarks (`pm_landmark_142` / `landmarks_194`) into
/// the legacy 106-point compatibility layout with zero model overhead.
/// Returns an empty `Vec` if `pts` has fewer than 142 points or contains non-finite coordinates.
pub fn project_lm194_to_lm106(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.len() < lm194::BASE_142
        || !pts[..lm194::BASE_142].iter().flatten().all(|v| v.is_finite())
    {
        return Vec::new();
    }
    LM106_FROM_LM194.iter().map(|&idx| pts[idx]).collect()
}

// ---------------------------------------------------------------------------
// Body Shaping Local 11-Class Limb Segmentation
// ---------------------------------------------------------------------------

/// 11-class vocabulary for `body_shaping_local_v1.onnx`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LocalLimbClass {
    Background = 0,
    LeftUpperArm = 1,
    LeftLowerArm = 2,
    RightUpperArm = 3,
    RightLowerArm = 4,
    LeftHand = 5,
    RightHand = 6,
    LeftUpperLeg = 7,
    LeftLowerLeg = 8,
    RightUpperLeg = 9,
    RightLowerLeg = 10,
}

impl LocalLimbClass {
    pub const COUNT: usize = 11;
    pub const ENCODED_LABEL_SCALE: u8 = 10;

    #[inline]
    pub const fn encode_u8(self) -> u8 {
        self as u8 * Self::ENCODED_LABEL_SCALE
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Background),
            1 => Some(Self::LeftUpperArm),
            2 => Some(Self::LeftLowerArm),
            3 => Some(Self::RightUpperArm),
            4 => Some(Self::RightLowerArm),
            5 => Some(Self::LeftHand),
            6 => Some(Self::RightHand),
            7 => Some(Self::LeftUpperLeg),
            8 => Some(Self::LeftLowerLeg),
            9 => Some(Self::RightUpperLeg),
            10 => Some(Self::RightLowerLeg),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_encoded_u8(encoded: u8) -> Option<Self> {
        if !encoded.is_multiple_of(Self::ENCODED_LABEL_SCALE) {
            return None;
        }
        Self::from_u8(encoded / Self::ENCODED_LABEL_SCALE)
    }

    #[inline]
    pub const fn is_hand(self) -> bool {
        matches!(self, Self::LeftHand | Self::RightHand)
    }

    #[inline]
    pub const fn is_arm_or_hand(self) -> bool {
        matches!(
            self,
            Self::LeftUpperArm
                | Self::LeftLowerArm
                | Self::RightUpperArm
                | Self::RightLowerArm
                | Self::LeftHand
                | Self::RightHand
        )
    }

    #[inline]
    pub const fn is_leg(self) -> bool {
        matches!(
            self,
            Self::LeftUpperLeg | Self::LeftLowerLeg | Self::RightUpperLeg | Self::RightLowerLeg
        )
    }

    #[inline]
    pub const fn is_limb(self) -> bool {
        !matches!(self, Self::Background)
    }
}

// ---------------------------------------------------------------------------
// Body Parsing v5 (Goliath-29 Semantic Head + 4 Calibrated Task Heads)
// ---------------------------------------------------------------------------

/// Sapiens2 Goliath-29 semantic classes & calibrated task-head indices (`goliath29_v1.json`).
pub mod goliath29 {
    use super::Range;

    pub const NUM_CLASSES: usize = 29;
    pub const TASK_LOGITS: usize = 4;

    /// Task-logit head order defined by the `retouch-mask-v1` ONNX contract.
    #[repr(usize)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum TaskHead {
        BodySkin = 0,
        Clothes = 1,
        Hair = 2,
        Person = 3,
    }

    pub const TASK_BODY_SKIN: usize = TaskHead::BodySkin as usize;
    pub const TASK_CLOTHES: usize = TaskHead::Clothes as usize;
    pub const TASK_HAIR: usize = TaskHead::Hair as usize;
    pub const TASK_PERSON: usize = TaskHead::Person as usize;

    pub const BACKGROUND: usize = 0;
    pub const APPAREL: usize = 1;
    pub const EYEGLASS: usize = 2;
    pub const FACE_NECK: usize = 3;
    pub const HAIR: usize = 4;
    pub const LEFT_FOOT: usize = 5;
    pub const LEFT_HAND: usize = 6;
    pub const LEFT_LOW_ARM: usize = 7;
    pub const LEFT_LOW_LEG: usize = 8;
    pub const LEFT_SHOE: usize = 9;
    pub const LEFT_SOCK: usize = 10;
    pub const LEFT_UP_ARM: usize = 11;
    pub const LEFT_UP_LEG: usize = 12;
    pub const LOWER_CLOTH: usize = 13;
    pub const RIGHT_FOOT: usize = 14;
    pub const RIGHT_HAND: usize = 15;
    pub const RIGHT_LOW_ARM: usize = 16;
    pub const RIGHT_LOW_LEG: usize = 17;
    pub const RIGHT_SHOE: usize = 18;
    pub const RIGHT_SOCK: usize = 19;
    pub const RIGHT_UP_ARM: usize = 20;
    pub const RIGHT_UP_LEG: usize = 21;
    pub const TORSO: usize = 22;
    pub const UPPER_CLOTH: usize = 23;
    pub const LOWER_LIP: usize = 24;
    pub const UPPER_LIP: usize = 25;
    pub const LOWER_TEETH: usize = 26;
    pub const UPPER_TEETH: usize = 27;
    pub const TONGUE: usize = 28;

    /// Semantic head indices before the derived BodyHairOwner channel.
    pub(crate) const FINE_CLASSES: [usize; pm_render_contract::semantics::FineSemantic::BodyHairOwner as usize] = [
        LEFT_FOOT,
        LEFT_HAND,
        LEFT_LOW_ARM,
        LEFT_LOW_LEG,
        LEFT_SHOE,
        LEFT_SOCK,
        LEFT_UP_ARM,
        LEFT_UP_LEG,
        RIGHT_FOOT,
        RIGHT_HAND,
        RIGHT_LOW_ARM,
        RIGHT_LOW_LEG,
        RIGHT_SHOE,
        RIGHT_SOCK,
        RIGHT_UP_ARM,
        RIGHT_UP_LEG,
        TORSO,
        EYEGLASS,
        UPPER_CLOTH,
        LOWER_CLOTH,
    ];

    /// Auxiliary facial-mouth ranges consumed by `body_parser`.
    pub const LIPS: Range<usize> = LOWER_LIP..LOWER_TEETH;
    pub const TEETH: Range<usize> = LOWER_TEETH..TONGUE;
    pub const MOUTH: Range<usize> = LOWER_LIP..NUM_CLASSES;
    pub const ORAL_CAVITY: usize = TONGUE;
}

// ---------------------------------------------------------------------------
// FaceParsing-SegNeXt 22-Class Schema
// ---------------------------------------------------------------------------

/// 22-class CelebAMask-HQ extended face-parsing schema (`face_parsing_segnext22.onnx`).
pub mod face_parse22 {
    pub const NUM_CLASSES: usize = 22;

    #[repr(usize)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum FaceParseClass {
        Background = 0,
        Skin = 1,
        Nose = 2,
        EyeGlasses = 3,
        LeftEyeWhite = 4,
        RightEyeWhite = 5,
        LeftBrow = 6,
        RightBrow = 7,
        LeftEar = 8,
        RightEar = 9,
        Mouth = 10,
        UpperLip = 11,
        LowerLip = 12,
        Hair = 13,
        Hat = 14,
        Earring = 15,
        Necklace = 16,
        Neck = 17,
        Cloth = 18,
        LeftIris = 19,
        RightIris = 20,
        Teeth = 21,
    }

    pub const FACE_SKIN_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::Skin,
        FaceParseClass::Nose,
        FaceParseClass::LeftEar,
        FaceParseClass::RightEar,
    ];
    pub const BROWS_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::LeftBrow,
        FaceParseClass::RightBrow,
    ];
    pub const EYES_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::LeftEyeWhite,
        FaceParseClass::RightEyeWhite,
        FaceParseClass::LeftIris,
        FaceParseClass::RightIris,
    ];
    pub const EYE_WHITE_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::LeftEyeWhite,
        FaceParseClass::RightEyeWhite,
    ];
    pub const IRIS_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::LeftIris,
        FaceParseClass::RightIris,
    ];
    pub const LIPS_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::UpperLip,
        FaceParseClass::LowerLip,
    ];
    pub const ALL_FACE_CLASSES: &[FaceParseClass] = &[
        FaceParseClass::Skin,
        FaceParseClass::Nose,
        FaceParseClass::EyeGlasses,
        FaceParseClass::LeftEyeWhite,
        FaceParseClass::RightEyeWhite,
        FaceParseClass::LeftBrow,
        FaceParseClass::RightBrow,
        FaceParseClass::LeftEar,
        FaceParseClass::RightEar,
        FaceParseClass::Mouth,
        FaceParseClass::UpperLip,
        FaceParseClass::LowerLip,
        FaceParseClass::LeftIris,
        FaceParseClass::RightIris,
        FaceParseClass::Teeth,
    ];
}
