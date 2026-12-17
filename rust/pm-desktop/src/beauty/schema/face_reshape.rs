//! Facial reshape schema (3): 5 anatomical sub-tabs and bottom symmetry switch.
use super::{Control, FaceReshapeTab, Kind, Requirement};

// 3. 面部重塑 (5 分区 Tab + 脸型预设 + 对称液化)
pub(crate) const FACE_RESHAPE_TABS: &[FaceReshapeTab] = &[
    FaceReshapeTab {
        label: "脸型",
        controls: &[
            control!(face_fluency, "AI 面部流畅", [], requirement: Requirement::Face),
            face_slider!(face_small, "小脸"),
            face_slider!(short_face, "短脸"),
            face_split!(face_slim, "瘦脸", face_slim_left, "瘦脸-左", face_slim_right, "瘦脸-右"),
            face_split!(v_face, "V 脸", v_face_left, "V 脸-左", v_face_right, "V 脸-右"),
            face_split!(temple, "丰太阳穴", temple_left, "太阳穴-左", temple_right, "太阳穴-右"),
            face_split!(face_width, "脸宽", face_width_left, "脸宽-左", face_width_right, "脸宽-右"),
            face_split!(quangu, "颧骨", quangu_left, "颧骨-左", quangu_right, "颧骨-右"),
            face_split!(hegu, "下颌", hegu_left, "下颌-左", hegu_right, "下颌-右"),
            face_slider!(chin_tuck, "收下巴"),
            face_slider!(chin_len, "下巴长短"),
            face_slider!(dianxiaba, "垫下巴"),
            face_slider!(shouxiaba, "瘦下巴"),
            face_split!(
                chin_sharp,
                "下巴尖度",
                chin_sharp_left,
                "下巴尖度-左",
                chin_sharp_right,
                "下巴尖度-右"
            ),
            face_slider!(philtrum, "人中"),
            face_slider!(mid_face, "中庭"),
            face_slider!(lower_face, "下庭"),
            face_slider!(hairline, "发际线"),
            face_slider!(forehead_width, "额宽"),
            face_slider!(forehead_height, "额高"),
            face_slider!(face3d_pitch, "3D 塑颜-上下"),
            face_slider!(face3d_yaw, "3D 塑颜-左右"),
            face_slider!(face3d_roll, "3D 塑颜-倾斜"),
        ],
    },
    FaceReshapeTab {
        label: "眼睛",
        controls: &[
            face_split!(eye_size, "整体大小", eye_size_left, "整体大小-左", eye_size_right, "整体大小-右"),
            control!(
                pupil_size,
                "放大瞳孔",
                [],
                requirement: Requirement::Face,
                children: &[
                    control!(pupil_size_left, "放大瞳孔-左", [], requirement: Requirement::Face),
                    control!(pupil_size_right, "放大瞳孔-右", [], requirement: Requirement::Face),
                ]
            ),
            face_split!(eye_height, "眼高", eye_height_left, "眼高-左", eye_height_right, "眼高-右"),
            face_split!(eye_width, "眼宽", eye_width_left, "眼宽-左", eye_width_right, "眼宽-右"),
            face_slider!(eye_dist, "眼距"),
            face_split!(eye_pos, "眼高低", eye_pos_left, "眼高低-左", eye_pos_right, "眼高低-右"),
            face_split!(eye_corner_in, "内眼角", eye_corner_in_left, "内眼角-左", eye_corner_in_right, "内眼角-右"),
            face_split!(eye_corner_out, "外眼角", eye_corner_out_left, "外眼角-左", eye_corner_out_right, "外眼角-右"),
            face_split!(eye_lid_down, "眼睑下至", eye_lid_down_left, "眼睑下至-左", eye_lid_down_right, "眼睑下至-右"),
            face_split!(eye_tilt, "倾斜", eye_tilt_left, "倾斜-左", eye_tilt_right, "倾斜-右"),
        ],
    },
    FaceReshapeTab {
        label: "鼻子",
        controls: &[
            face_slider!(nose_size, "大小"),
            face_slider!(nose_len, "鼻高"),
            face_slider!(nose_wing, "鼻翼"),
            face_slider!(nose_bridge, "鼻梁"),
            face_slider!(nose_root, "瘦山根"),
            face_slider!(nose_tip, "鼻尖"),
            face_slider!(nose_shift, "鼻子偏移"),
        ],
    },
    FaceReshapeTab {
        label: "嘴巴",
        controls: &[
            face_slider!(mouth_size, "大小"),
            face_slider!(mouth_width, "嘴宽"),
            face_slider!(mouth_pos, "上下"),
            face_slider!(mouth_shift, "嘴部偏移"),
            face_slider!(upper_lip, "丰上唇"),
            face_slider!(lower_lip, "丰下唇"),
            face_slider!(mouth_m, "M 唇"),
            face_slider!(mouth_tilt, "嘴部倾斜"),
            control!(
                gum_reduce,
                "露龈调整",
                [],
                requirement: Requirement::Face,
                children: &[
                    control!(gum_reduce_left, "露龈调整-左", [], requirement: Requirement::Face),
                    control!(gum_reduce_right, "露龈调整-右", [], requirement: Requirement::Face),
                ]
            ),
        ],
    },
    FaceReshapeTab {
        label: "眉毛",
        controls: &[
            face_split!(brow_thick, "粗细", brow_thick_left, "粗细-左", brow_thick_right, "粗细-右"),
            face_split!(brow_tilt, "倾斜", brow_tilt_left, "倾斜-左", brow_tilt_right, "倾斜-右"),
            face_split!(brow_height, "位置", brow_height_left, "位置-左", brow_height_right, "位置-右"),
            face_slider!(brow_dist, "眉间距"),
            face_split!(brow_shape, "眉型", brow_shape_left, "眉型-左", brow_shape_right, "眉型-右"),
            face_split!(brow_len, "眉头长短", brow_len_left, "眉头长短-左", brow_len_right, "眉头长短-右"),
            face_split!(brow_tail, "眉尾长短", brow_tail_left, "眉尾长短-左", brow_tail_right, "眉尾长短-右"),
        ],
    },
];

pub(crate) const SYMMETRY_CONTROL: Control = control!(
    sym_liquify,
    "对称液化",
    [],
    kind: Kind::Switch,
    requirement: Requirement::Face,
    hint: Some("自动对称修正左右脸颊与五官比例")
);
