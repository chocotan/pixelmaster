//! Preset swatches and facial reshape presets matching Electron's portrait schema.
use pm_engine::AdjustParams;

#[derive(Clone, Copy)]
pub(crate) struct SwatchPreset {
    pub id: u8,
    pub label: &'static str,
    pub swatch: Option<u32>,
}

macro_rules! swatch {
    ($id:literal, $label:literal) => {
        SwatchPreset {
            id: $id,
            label: $label,
            swatch: None,
        }
    };
    ($id:literal, $label:literal, $rgb:literal) => {
        SwatchPreset {
            id: $id,
            label: $label,
            swatch: Some($rgb),
        }
    };
}

pub(crate) const SKIN_TONE_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "原色"),
    swatch!(1, "粉白皮", 0xFADCD6),
    swatch!(2, "暖白皮", 0xF7E0C8),
    swatch!(3, "红润", 0xF0BFB4),
    swatch!(4, "冷白皮", 0xEFE0E8),
    swatch!(5, "浅古铜黄", 0xD6A474),
    swatch!(6, "浅古铜红", 0xCE9276),
    swatch!(7, "深古铜", 0xA66F48),
    swatch!(8, "冷棕古铜", 0x9E7B6A),
];

pub(super) const LEGACY_HAIR_COLOR_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "原色"),
    swatch!(1, "乌黑", 0x1D1B18),
    swatch!(2, "蓝黑", 0x262C44),
    swatch!(3, "蓝紫", 0x4E3E5C),
    swatch!(4, "清冷灰", 0x66645A),
    swatch!(5, "冷棕", 0x564234),
    swatch!(6, "葡萄紫", 0x602E44),
    swatch!(7, "亚麻蓝", 0x484A3E),
    swatch!(8, "橘棕", 0x86401E),
    swatch!(9, "粉棕", 0x764A48),
    swatch!(10, "藤粉", 0xA26668),
    swatch!(11, "酒红", 0x802626),
    swatch!(12, "红棕", 0x582828),
    swatch!(13, "茶棕", 0x6C4228),
];

// Only the PM swatch is reused. Legacy selections keep their original identity.
const fn hair_color(id: u8, label: &'static str, legacy_swatch: usize) -> SwatchPreset {
    SwatchPreset { id, label, swatch: LEGACY_HAIR_COLOR_PRESETS[legacy_swatch].swatch }
}

pub(crate) const HAIR_COLOR_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "无"),
    hair_color(1, "蜜茶棕", 13),
    hair_color(8, "栗棕", 12),
    hair_color(2, "落日橘", 8),
    hair_color(11, "冷茶棕", 5),
    hair_color(5, "苦亚麻", 4),
    hair_color(4, "自然黑", 1),
    hair_color(3, "玫瑰紫", 6),
    hair_color(7, "蓝黑", 2),
    hair_color(10, "鸢尾蓝紫", 3),
    hair_color(13, "树莓粉棕", 9),
    hair_color(9, "枫叶红", 11),
    hair_color(6, "苔绿", 7),
    hair_color(12, "薄藤粉", 10),
];

pub(super) fn apply_hair_color_preset(p: &mut AdjustParams, id: u8) -> bool {
    let catalog = if id == 0 { 1 } else { 2 };
    if p.hair_color_catalog == catalog && p.hair_color_preset == f32::from(id)
        && (id != 0 || p.hair_color_amount == 0.)
    {
        return false;
    }
    p.hair_color_amount = match id {
        0 => 0.,
        1 | 2 | 8 | 12 => 60.,
        11 => 80.,
        3..=7 | 9 | 10 | 13 => 70.,
        _ => return false,
    };
    p.hair_color_catalog = catalog;
    p.hair_color_preset = f32::from(id);
    true
}

pub(crate) const EYELIGHT_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "无"),
    swatch!(1, "柔光圆"),
    swatch!(2, "碎光源"),
    swatch!(3, "椭圆反光"),
    swatch!(4, "自然窗光"),
    swatch!(5, "双方灯"),
    swatch!(6, "蓝红光点"),
    swatch!(7, "双点反光"),
    swatch!(8, "弧形反光"),
    swatch!(9, "八角灯"),
    swatch!(10, "环形灯"),
    swatch!(11, "长条窗"),
    swatch!(12, "双八角灯"),
];

pub(crate) const MAKEUP_THEME_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "无"),
    swatch!(1, "清新裸妆", 0xDCA090),
    swatch!(2, "日杂蜜桃", 0xE88C84),
    swatch!(3, "复古港风", 0xC4222C),
    swatch!(4, "纯欲微醺", 0xD66080),
    swatch!(5, "轻欧美", 0x923634),
    swatch!(6, "清冷白开", 0xC87886),
    swatch!(7, "氛围红唇", 0xAC3A30),
];

pub(crate) const MAKEUP_LIP_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "原色"),
    swatch!(1, "豆沙", 0xC06C72),
    swatch!(2, "正红", 0xC4222C),
    swatch!(3, "烂番茄", 0xCE3E2E),
    swatch!(4, "奶茶", 0xBA7A66),
    swatch!(5, "梅子", 0x983458),
    swatch!(6, "珊瑚橘", 0xE06652),
    swatch!(7, "玫瑰粉", 0xD66080),
    swatch!(8, "红棕", 0x923634),
    swatch!(9, "蜜桃", 0xE4807A),
    swatch!(10, "砖红", 0xAC3A30),
];

pub(crate) const MAKEUP_BLUSH_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "无"),
    swatch!(1, "蜜桃粉", 0xEC9298),
    swatch!(2, "杏橘", 0xEA9C7E),
    swatch!(3, "玫瑰豆沙", 0xD67C88),
    swatch!(4, "微醺莓果", 0xC65C7E),
    swatch!(5, "日杂奶橘", 0xEEA686),
    swatch!(6, "晒伤红", 0xD86660),
    swatch!(7, "紫粉膨胀", 0xE298BC),
    swatch!(8, "修容裸棕", 0xBA8672),
];

pub(crate) const MAKEUP_CONTACT_PRESETS: &[SwatchPreset] = &[
    swatch!(0, "无"),
    swatch!(1, "琥珀棕", 0x926238),
    swatch!(2, "混血灰", 0x7A8692),
    swatch!(3, "深邃黑", 0x202024),
    swatch!(4, "橄榄绿", 0x627E56),
    swatch!(5, "雾霾蓝", 0x587CA6),
    swatch!(6, "玫瑰粉", 0x9C6676),
    swatch!(7, "焦糖金", 0xA87A40),
    swatch!(8, "紫罗兰", 0x7E609E),
];

pub(crate) struct FacialPreset {
    pub id: usize,
    pub label: &'static str,
    pub values: &'static [(fn(&mut AdjustParams) -> &mut f32, f32, bool)],
}

macro_rules! fp {
    ($field:ident, $val:expr) => {
        (|p: &mut AdjustParams| &mut p.$field, $val as f32, false)
    };
    ($field:ident, $val:expr, nonneg) => {
        (|p: &mut AdjustParams| &mut p.$field, $val as f32, true)
    };
}

pub(crate) const FACIAL_PRESETS: &[FacialPreset] = &[
    FacialPreset {
        id: 0,
        label: "无",
        values: &[],
    },
    FacialPreset {
        id: 1,
        label: "经典",
        values: &[
            fp!(face_slim, 35),
            fp!(temple, 12),
            fp!(quangu, 31),
            fp!(hegu, 16),
            fp!(face_small, 6),
            fp!(short_face, 30),
            fp!(face_width, -32),
            fp!(mid_face, -12),
            fp!(lower_face, -5),
            fp!(chin_tuck, 5),
            fp!(hairline, 12),
            fp!(eye_size, 45),
            fp!(pupil_size, 18, nonneg),
            fp!(eye_height, 10),
            fp!(eye_width, 10),
            fp!(eye_dist, -4),
            fp!(nose_size, -38),
            fp!(nose_wing, -12),
            fp!(nose_tip, -10),
            fp!(mouth_size, -14),
            fp!(mouth_width, -5),
        ],
    },
    FacialPreset {
        id: 2,
        label: "幼态",
        values: &[
            fp!(face_slim, 24),
            fp!(temple, 22),
            fp!(quangu, 22),
            fp!(hegu, 16),
            fp!(face_fluency, 54, nonneg),
            fp!(face_small, 30),
            fp!(short_face, 38),
            fp!(face_width, -28),
            fp!(philtrum, 8),
            fp!(mid_face, -19),
            fp!(lower_face, -23),
            fp!(chin_len, -8),
            fp!(hairline, 8),
            fp!(brow_thick, -8),
            fp!(brow_dist, 45),
            fp!(brow_tilt, -12),
            fp!(brow_shape, -18),
            fp!(brow_height, 35),
            fp!(eye_size, 27),
            fp!(pupil_size, 32, nonneg),
            fp!(eye_height, 16),
            fp!(eye_width, -8),
            fp!(eye_dist, 25),
            fp!(eye_tilt, -12),
            fp!(eye_pos, -26),
            fp!(nose_size, -42),
            fp!(nose_len, -8),
            fp!(nose_bridge, -6),
            fp!(nose_wing, -40),
            fp!(mouth_size, -22),
            fp!(mouth_width, -16),
            fp!(upper_lip, 22),
            fp!(lower_lip, 38),
        ],
    },
    FacialPreset {
        id: 3,
        label: "英气",
        values: &[
            fp!(face_slim, 50),
            fp!(temple, -39),
            fp!(quangu, 18),
            fp!(hegu, -55),
            fp!(face_small, 18),
            fp!(short_face, 60),
            fp!(face_width, -48),
            fp!(mid_face, -15),
            fp!(lower_face, -15),
            fp!(chin_tuck, -8),
            fp!(hairline, 8),
            fp!(brow_thick, 35),
            fp!(brow_dist, -12),
            fp!(brow_height, -24),
            fp!(eye_size, 39),
            fp!(pupil_size, 5, nonneg),
            fp!(eye_height, 22),
            fp!(eye_width, 12),
            fp!(eye_dist, -25),
            fp!(eye_pos, 22),
            fp!(nose_size, -25),
            fp!(nose_bridge, 8),
            fp!(nose_wing, -38),
            fp!(mouth_width, -8),
            fp!(upper_lip, 18),
            fp!(lower_lip, 22),
        ],
    },
    FacialPreset {
        id: 4,
        label: "少年",
        values: &[
            fp!(temple, 10),
            fp!(quangu, 20),
            fp!(hegu, -43),
            fp!(face_fluency, 70, nonneg),
            fp!(short_face, -13),
            fp!(philtrum, 2),
            fp!(mid_face, -5),
            fp!(lower_face, -11),
            fp!(chin_len, -10),
            fp!(chin_tuck, 28),
            fp!(hairline, 25),
            fp!(brow_thick, 12),
            fp!(brow_dist, 32),
            fp!(brow_tilt, 32),
            fp!(brow_shape, 25),
            fp!(brow_height, -61),
            fp!(eye_size, 25),
            fp!(pupil_size, 15, nonneg),
            fp!(eye_height, 20),
            fp!(eye_width, 14),
            fp!(eye_tilt, 8),
            fp!(eye_pos, 12),
            fp!(nose_size, -27),
            fp!(nose_len, -5),
            fp!(nose_bridge, -8),
            fp!(nose_wing, -18),
            fp!(nose_tip, -6),
            fp!(mouth_size, -15),
            fp!(mouth_width, -18),
            fp!(mouth_pos, 22),
            fp!(upper_lip, 12),
            fp!(lower_lip, 12),
        ],
    },
    FacialPreset {
        id: 5,
        label: "圆脸适用",
        values: &[
            fp!(face_slim, 51),
            fp!(quangu, 29),
            fp!(hegu, 22),
            fp!(face_small, 10),
            fp!(short_face, 28),
            fp!(face_width, -20),
            fp!(chin_len, 12),
            fp!(chin_tuck, 11),
            fp!(hairline, 5),
            fp!(brow_thick, -14),
            fp!(brow_shape, 35),
            fp!(brow_height, -20),
            fp!(eye_size, 32),
            fp!(pupil_size, 16, nonneg),
            fp!(eye_height, 8),
            fp!(eye_width, 5),
            fp!(nose_size, -22),
            fp!(nose_bridge, -7),
            fp!(nose_wing, -25),
            fp!(nose_tip, -18),
            fp!(mouth_size, -14),
            fp!(mouth_pos, 5),
        ],
    },
    FacialPreset {
        id: 6,
        label: "长脸适用",
        values: &[
            fp!(face_slim, 21),
            fp!(temple, -8),
            fp!(quangu, 4),
            fp!(face_small, 5),
            fp!(short_face, 5),
            fp!(face_width, -21),
            fp!(philtrum, 8),
            fp!(mid_face, -25),
            fp!(lower_face, -18),
            fp!(chin_tuck, 17),
            fp!(hairline, 10),
            fp!(brow_shape, -22),
            fp!(eye_size, 35),
            fp!(pupil_size, 8, nonneg),
            fp!(eye_height, 4),
            fp!(nose_size, -42),
            fp!(nose_len, -15),
            fp!(nose_bridge, -25),
            fp!(nose_wing, -14),
            fp!(nose_tip, -6),
            fp!(mouth_size, -20),
            fp!(mouth_width, -8),
            fp!(mouth_pos, 10),
        ],
    },
    FacialPreset {
        id: 7,
        label: "方脸适用",
        values: &[
            fp!(face_slim, 28),
            fp!(temple, 24),
            fp!(quangu, 31),
            fp!(hegu, 65),
            fp!(face_fluency, 32, nonneg),
            fp!(face_small, 12),
            fp!(short_face, 8),
            fp!(face_width, -30),
            fp!(lower_face, -33),
            fp!(chin_tuck, 18),
            fp!(hairline, 8),
            fp!(eye_size, 31),
            fp!(pupil_size, 18, nonneg),
            fp!(eye_height, 12),
            fp!(eye_width, 8),
            fp!(nose_size, -27),
            fp!(nose_wing, -27),
            fp!(mouth_size, -20),
            fp!(mouth_width, -8),
            fp!(mouth_pos, 12),
        ],
    },
];

/// Single source of truth for all facial parameters reset/controlled by `FACIAL_PRESETS`
/// (matches `FACIAL_PRESET_KEYS` in Electron).
const FACIAL_PRESET_KEYS: &[(fn(&AdjustParams) -> f32, fn(&mut AdjustParams) -> &mut f32)] = &[
    (|p| p.face_fluency, |p| &mut p.face_fluency),
    (|p| p.face_small, |p| &mut p.face_small),
    (|p| p.short_face, |p| &mut p.short_face),
    (|p| p.face_slim, |p| &mut p.face_slim),
    (|p| p.face_slim_left, |p| &mut p.face_slim_left),
    (|p| p.face_slim_right, |p| &mut p.face_slim_right),
    (|p| p.v_face, |p| &mut p.v_face),
    (|p| p.v_face_left, |p| &mut p.v_face_left),
    (|p| p.v_face_right, |p| &mut p.v_face_right),
    (|p| p.temple, |p| &mut p.temple),
    (|p| p.temple_left, |p| &mut p.temple_left),
    (|p| p.temple_right, |p| &mut p.temple_right),
    (|p| p.face_width, |p| &mut p.face_width),
    (|p| p.face_width_left, |p| &mut p.face_width_left),
    (|p| p.face_width_right, |p| &mut p.face_width_right),
    (|p| p.quangu, |p| &mut p.quangu),
    (|p| p.quangu_left, |p| &mut p.quangu_left),
    (|p| p.quangu_right, |p| &mut p.quangu_right),
    (|p| p.hegu, |p| &mut p.hegu),
    (|p| p.hegu_left, |p| &mut p.hegu_left),
    (|p| p.hegu_right, |p| &mut p.hegu_right),
    (|p| p.chin_len, |p| &mut p.chin_len),
    (|p| p.chin_tuck, |p| &mut p.chin_tuck),
    (|p| p.dianxiaba, |p| &mut p.dianxiaba),
    (|p| p.shouxiaba, |p| &mut p.shouxiaba),
    (|p| p.philtrum, |p| &mut p.philtrum),
    (|p| p.mid_face, |p| &mut p.mid_face),
    (|p| p.lower_face, |p| &mut p.lower_face),
    (|p| p.hairline, |p| &mut p.hairline),
    (|p| p.forehead_width, |p| &mut p.forehead_width),
    (|p| p.forehead_height, |p| &mut p.forehead_height),
    (|p| p.eye_size, |p| &mut p.eye_size),
    (|p| p.eye_size_left, |p| &mut p.eye_size_left),
    (|p| p.eye_size_right, |p| &mut p.eye_size_right),
    (|p| p.pupil_size, |p| &mut p.pupil_size),
    (|p| p.pupil_size_left, |p| &mut p.pupil_size_left),
    (|p| p.pupil_size_right, |p| &mut p.pupil_size_right),
    (|p| p.eye_height, |p| &mut p.eye_height),
    (|p| p.eye_height_left, |p| &mut p.eye_height_left),
    (|p| p.eye_height_right, |p| &mut p.eye_height_right),
    (|p| p.eye_width, |p| &mut p.eye_width),
    (|p| p.eye_width_left, |p| &mut p.eye_width_left),
    (|p| p.eye_width_right, |p| &mut p.eye_width_right),
    (|p| p.eye_dist, |p| &mut p.eye_dist),
    (|p| p.eye_tilt, |p| &mut p.eye_tilt),
    (|p| p.eye_tilt_left, |p| &mut p.eye_tilt_left),
    (|p| p.eye_tilt_right, |p| &mut p.eye_tilt_right),
    (|p| p.eye_pos, |p| &mut p.eye_pos),
    (|p| p.eye_pos_left, |p| &mut p.eye_pos_left),
    (|p| p.eye_pos_right, |p| &mut p.eye_pos_right),
    (|p| p.brow_thick, |p| &mut p.brow_thick),
    (|p| p.brow_thick_left, |p| &mut p.brow_thick_left),
    (|p| p.brow_thick_right, |p| &mut p.brow_thick_right),
    (|p| p.brow_height, |p| &mut p.brow_height),
    (|p| p.brow_height_left, |p| &mut p.brow_height_left),
    (|p| p.brow_height_right, |p| &mut p.brow_height_right),
    (|p| p.brow_dist, |p| &mut p.brow_dist),
    (|p| p.brow_tilt, |p| &mut p.brow_tilt),
    (|p| p.brow_tilt_left, |p| &mut p.brow_tilt_left),
    (|p| p.brow_tilt_right, |p| &mut p.brow_tilt_right),
    (|p| p.brow_shape, |p| &mut p.brow_shape),
    (|p| p.brow_shape_left, |p| &mut p.brow_shape_left),
    (|p| p.brow_shape_right, |p| &mut p.brow_shape_right),
    (|p| p.brow_len, |p| &mut p.brow_len),
    (|p| p.brow_len_left, |p| &mut p.brow_len_left),
    (|p| p.brow_len_right, |p| &mut p.brow_len_right),
    (|p| p.brow_tail, |p| &mut p.brow_tail),
    (|p| p.brow_tail_left, |p| &mut p.brow_tail_left),
    (|p| p.brow_tail_right, |p| &mut p.brow_tail_right),
    (|p| p.nose_size, |p| &mut p.nose_size),
    (|p| p.nose_len, |p| &mut p.nose_len),
    (|p| p.nose_bridge, |p| &mut p.nose_bridge),
    (|p| p.nose_root, |p| &mut p.nose_root),
    (|p| p.nose_wing, |p| &mut p.nose_wing),
    (|p| p.nose_tip, |p| &mut p.nose_tip),
    (|p| p.mouth_size, |p| &mut p.mouth_size),
    (|p| p.mouth_width, |p| &mut p.mouth_width),
    (|p| p.mouth_pos, |p| &mut p.mouth_pos),
    (|p| p.mouth_m, |p| &mut p.mouth_m),
    (|p| p.mouth_tilt, |p| &mut p.mouth_tilt),
    (|p| p.upper_lip, |p| &mut p.upper_lip),
    (|p| p.lower_lip, |p| &mut p.lower_lip),
];

/// ECMAScript `Math.round(x)` semantics in `f64` (ties round toward +infinity: `-2.5 -> -2.0`).
#[inline]
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

pub(crate) fn apply_facial_preset(p: &mut AdjustParams, preset_id: usize, strength: f32) {
    // Validate `preset_id` BEFORE mutating/resetting any user parameters.
    let Some(preset) = FACIAL_PRESETS.iter().find(|item| item.id == preset_id) else {
        return;
    };
    for control in super::schema::face_reshape_fields().filter(|c| c.absolute.is_some()) {
        control.reset(p);
    }
    for &(_, field_mut) in FACIAL_PRESET_KEYS {
        *field_mut(p) = 0.;
    }
    if preset.id == 0 {
        return;
    }
    let k = f64::from(strength.clamp(0., 100.)) / 100.0;
    for &(field, base, nonneg) in preset.values {
        let mut scaled = js_round(f64::from(base) * k);
        scaled = if nonneg {
            scaled.clamp(0.0, 100.0)
        } else {
            scaled.clamp(-100.0, 100.0)
        };
        *field(p) = scaled as f32;
    }
}

/// True iff every controlled facial parameter in `p` still matches `preset_id` at `strength`.
/// Detects Undo/Redo or manual parameter edits so preset-strength drag never clobbers custom state.
pub(crate) fn matches_facial_preset(p: &AdjustParams, preset_id: usize, strength: f32) -> bool {
    if preset_id == 0 {
        return true;
    }
    if !FACIAL_PRESETS.iter().any(|item| item.id == preset_id) {
        return false;
    }
    let mut expected = AdjustParams::default();
    apply_facial_preset(&mut expected, preset_id, strength);
    let mut effective = *p;
    effective.normalize_reshape_key();
    if effective.has_reshape_sides() {
        return false;
    }
    let p = &effective;
    FACIAL_PRESET_KEYS
        .iter()
        .all(|&(get, _)| (get(p) - get(&expected)).abs() <= 0.01)
}
