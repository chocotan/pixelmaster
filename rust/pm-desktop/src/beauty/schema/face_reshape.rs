//! Facial reshape schema (3): 6 anatomical sub-tabs and bottom symmetry switch.
use super::{Control, FaceReshapeTab, Kind, Requirement};

// 3. 面部重塑 (6 分区 Tab + 脸型预设 + 对称液化)
// 双向 `-100..+100` 滑块均通过 `"名称 · 负向/正向"` 标注真实引擎极性，由 `ResetSlider` 渲染为精简副标签与方向提示。
pub(crate) const FACE_RESHAPE_TABS: &[FaceReshapeTab] = &[
    FaceReshapeTab {
        label: "脸型",
        controls: &[
            face_split_unipolar!(face_slim, "瘦脸", face_slim_left, "左脸微调", face_slim_right, "右脸微调"),
            face_split!(temple, "太阳穴 · 收/扩", temple_left, "左侧微调 · 收/扩", temple_right, "右侧微调 · 收/扩"),
            face_split!(quangu, "颧骨 · 收/扩", quangu_left, "左侧微调 · 收/扩", quangu_right, "右侧微调 · 收/扩"),
            face_split!(hegu, "下颌 · 收/扩", hegu_left, "左侧微调 · 收/扩", hegu_right, "右侧微调 · 收/扩"),
            control!(face_fluency, "AI 面部流畅", [], requirement: Requirement::Face),
            face_slider!(face_small, "小脸 · 大/小"),
            face_split!(v_face, "V 脸 · 宽/尖", v_face_left, "左侧微调 · 宽/尖", v_face_right, "右侧微调 · 宽/尖"),
            face_slider!(short_face, "短脸 · 长/短"),
            face_split!(face_width, "脸宽 · 窄/宽", face_width_left, "左侧微调 · 窄/宽", face_width_right, "右侧微调 · 窄/宽"),
            face_slider!(hairline, "发际线 · 下/上"),
            face_absolute!(forehead_width, "额头宽度 · 窄/宽", forehead_width_left, forehead_width_right),
            face_absolute!(forehead_height, "额头高度 · 低/高", forehead_height_left, forehead_height_right),
            face_slider!(philtrum, "人中 · 短/长"),
            face_slider!(mid_face, "中庭 · 短/长"),
            face_slider!(lower_face, "下庭 · 短/长"),
            face_slider!(chin_len, "下巴长短 · 短/长"),
            face_split!(
                chin_sharp,
                "尖下巴 · 圆/尖",
                chin_sharp_left,
                "左侧微调 · 圆/尖",
                chin_sharp_right,
                "右侧微调 · 圆/尖"
            ),
            face_slider!(chin_tuck, "收下巴 · 收/外"),
            face_slider!(dianxiaba, "垫下巴 · 收/丰"),
            face_slider!(shouxiaba, "瘦下巴 · 宽/窄"),
        ],
    },
    FaceReshapeTab {
        label: "3D塑颜",
        controls: &[
            face_slider!(face3d_pitch, "3D 塑颜-上下 · 仰/俯"),
            face_slider!(face3d_yaw, "3D 塑颜-左右 · 左/右"),
            face_slider!(face3d_roll, "3D 塑颜-倾斜 · 左/右"),
        ],
    },
    FaceReshapeTab {
        label: "眉毛",
        controls: &[
            face_split!(brow_thick, "粗细 · 细/粗", brow_thick_left, "左眉微调 · 细/粗", brow_thick_right, "右眉微调 · 细/粗"),
            face_split!(brow_tilt, "倾斜 · 垂/挑", brow_tilt_left, "左眉微调 · 垂/挑", brow_tilt_right, "右眉微调 · 垂/挑"),
            face_split!(brow_height, "位置 · 下/上", brow_height_left, "左眉微调 · 下/上", brow_height_right, "右眉微调 · 下/上"),
            face_absolute!(brow_dist, "眉间距 · 近/远", brow_dist_left, brow_dist_right),
            face_split!(brow_shape, "眉型 · 平/挑", brow_shape_left, "左眉微调 · 平/挑", brow_shape_right, "右眉微调 · 平/挑"),
            face_split!(brow_len, "眉头长短 · 短/长", brow_len_left, "左眉微调 · 短/长", brow_len_right, "右眉微调 · 短/长"),
            face_split!(brow_tail, "眉尾长短 · 短/长", brow_tail_left, "左眉微调 · 短/长", brow_tail_right, "右眉微调 · 短/长"),
        ],
    },
    FaceReshapeTab {
        label: "眼睛",
        controls: &[
            face_split!(eye_size, "整体大小 · 小/大", eye_size_left, "左眼微调 · 小/大", eye_size_right, "右眼微调 · 小/大"),
            face_split!(pupil_size, "眼瞳大小 · 小/大", pupil_size_left, "左瞳微调 · 小/大", pupil_size_right, "右瞳微调 · 小/大"),
            face_split!(eye_height, "眼高 · 扁/高", eye_height_left, "左眼微调 · 扁/高", eye_height_right, "右眼微调 · 扁/高"),
            face_split!(eye_width, "眼宽 · 窄/宽", eye_width_left, "左眼微调 · 窄/宽", eye_width_right, "右眼微调 · 窄/宽"),
            face_absolute!(eye_dist, "眼距 · 近/远", eye_dist_left, eye_dist_right),
            face_split!(eye_pos, "眼高低 · 下/上", eye_pos_left, "左眼微调 · 下/上", eye_pos_right, "右眼微调 · 下/上"),
            face_split!(eye_corner_in, "内眼角 · 钝/开", eye_corner_in_left, "左眼微调 · 钝/开", eye_corner_in_right, "右眼微调 · 钝/开"),
            face_split!(eye_corner_out, "外眼角 · 收/开", eye_corner_out_left, "左眼微调 · 收/开", eye_corner_out_right, "右眼微调 · 收/开"),
            face_split!(eye_lid_down, "眼睑下至 · 收/下", eye_lid_down_left, "左眼微调 · 收/下", eye_lid_down_right, "右眼微调 · 收/下"),
            face_split!(eye_tilt, "倾斜 · 垂/挑", eye_tilt_left, "左眼微调 · 垂/挑", eye_tilt_right, "右眼微调 · 垂/挑"),
        ],
    },
    FaceReshapeTab {
        label: "鼻子",
        controls: &[
            face_slider!(nose_size, "大小 · 小/大"),
            face_slider!(nose_len, "鼻高 · 长/短"),
            face_slider!(nose_wing, "鼻翼 · 窄/宽"),
            face_slider!(nose_bridge, "鼻梁 · 窄/宽"),
            face_slider!(nose_root, "瘦山根 · 宽/窄"),
            face_slider!(nose_tip, "鼻尖 · 小/大"),
            face_slider!(nose_shift, "鼻子偏移 · 左/右"),
        ],
    },
    FaceReshapeTab {
        label: "嘴巴",
        controls: &[
            face_slider!(mouth_size, "大小 · 小/大"),
            face_slider!(mouth_width, "嘴宽 · 窄/宽"),
            face_slider!(mouth_pos, "上下 · 下/上"),
            face_slider!(mouth_shift, "嘴部偏移 · 左/右"),
            face_slider!(upper_lip, "丰上唇 · 薄/厚"),
            face_slider!(lower_lip, "丰下唇 · 薄/厚"),
            face_slider!(mouth_m, "M 唇 · 平/翘"),
            face_slider!(mouth_tilt, "嘴部倾斜 · 逆/顺"),
        ],
    },
];

pub(crate) const SYMMETRY_CONTROL: Control = control!(
    sym_liquify,
    "对称液化",
    [],
    kind: Kind::Switch,
    requirement: Requirement::Face,
    hint: Some("自动对称修正左右脸颊与五官比例（大角度侧脸时自动减弱）")
);
