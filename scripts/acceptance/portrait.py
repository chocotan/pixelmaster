"""Bind actual desktop-generated recipes to local, independently annotated photo regions.

All coordinates are per mille of the oriented input. Annotation never uses the
changed pixels or the production segmentation. The scan is not a model score.
"""

from collections import defaultdict
from hashlib import sha256

# Area definitions are intentionally per scene, never used to alter a render.
# The separate geometry checks also verify physical direction and shape.
CORNER = (4, 4, 60, 74)
DEFAULT = ("face_blemish_01", (120, 60, 880, 934), CORNER)
EYES = ("eyelid_gen_01", (235, 272, 770, 527), (315, 645, 695, 788))
BODY = ("DSC02636", (240, 292, 750, 950), CORNER)
SCENES = {}
# These controls move source coordinates, including the source alpha channel.
# Other controls are always required to preserve alpha at the original pixel.
GEOMETRY = {
    "temple",
    "quangu",
    "hegu",
    "face_small",
    "v_face",
    "short_face",
    "face_width",
    "hairline",
    "forehead_width",
    "forehead_height",
    "philtrum",
    "mid_face",
    "lower_face",
    "chin_len",
    "chin_sharp",
    "chin_tuck",
    "dianxiaba",
    "shouxiaba",
    "face3d_pitch",
    "face3d_roll",
    "face3d_yaw",
    "brow_thick",
    "brow_tilt",
    "brow_height",
    "brow_dist",
    "brow_shape",
    "brow_len",
    "brow_tail",
    "eye_size",
    "pupil_size",
    "eye_height",
    "eye_width",
    "eye_dist",
    "eye_pos",
    "eye_corner_in",
    "eye_corner_out",
    "eye_lid_down",
    "eye_tilt",
    "nose_size",
    "nose_len",
    "nose_wing",
    "nose_bridge",
    "nose_root",
    "nose_tip",
    "nose_shift",
    "mouth_size",
    "mouth_width",
    "mouth_pos",
    "mouth_shift",
    "upper_lip",
    "lower_lip",
    "mouth_m",
    "mouth_tilt",
    "facial_preset",
    "eye_sym",
    "smile",
    "smile_3d",
    "sym_liquify",
    "face_fluency",
    "face_slim",
    "hair_crown",
    "hair_crown_top",
    "hair_volume",
    "slim_neck",
    "swan_neck",
    "neck_len",
    "right_shoulder",
    "shoulder_width",
    "little_head",
    "slim_arm",
    "slim_waist",
    "chest_enlarge",
    "chest_lift",
    "hips",
    "body_slim",
    "body_bg_protect",
    "body_slim_inc",
    "pregnant_protect",
    "thigh",
    "calf",
    "body_height",
    "upper_body_len",
    "waist_len",
    "long_legs",
    "body_fluency",
}


def bind(fields, scene, target, protected=CORNER):
    for name in fields.split():
        if name in SCENES:
            raise ValueError(f"duplicate portrait annotation {name}")
        SCENES[name] = (scene, target, protected)


bind("retouch_blemish", "face_blemish_01", (170, 95, 830, 810), (434, 676, 568, 717))
bind("retouch_mole", "face_mole_01", (278, 386, 424, 551), (398, 652, 572, 766))
bind("dark_circle retouch_eye_bag", "eye_care_01", (166, 338, 864, 583), (362, 682, 640, 792))
bind("retouch_lip_wrinkles", "lip_wrinkles_01", (310, 603, 708, 823), (310, 345, 651, 425))
bind("retouch_double_chin", "double_chin_01", (275, 382, 725, 691), (350, 220, 640, 316))
bind("retouch_jawline", "jawline_01", (200, 299, 800, 660))
bind("retouch_beard retouch_beard_protect", "beard_stubble_01", (160, 386, 842, 836), (385, 109, 583, 210))
bind("retouch_neck_wrinkles", "neck_wrinkles_01", (80, 225, 920, 912))
bind("makeup_protect retouch_makeup_removal", "makeup_removal_02", (195, 208, 831, 837))
bind("retouch_forehead_wrinkles", "face_wrinkles_01", (242, 152, 754, 373), (420, 674, 609, 767))
bind("retouch_frown_wrinkles", "face_wrinkles_06", (372, 183, 606, 535), (406, 661, 613, 786))
bind("retouch_crow_feet", "face_wrinkles_11", (97, 320, 929, 567), (397, 661, 610, 755))
bind("retouch_nasal_wrinkles", "face_wrinkles_16", (354, 278, 655, 609), (393, 655, 606, 730))
bind("retouch_nasolabial_folds", "face_wrinkles_21", (228, 405, 744, 778), (260, 208, 728, 285))
bind("retouch_cheek_wrinkles", "face_wrinkles_27", (105, 404, 874, 770), (373, 199, 628, 272))
bind("retouch_marionette_lines", "face_wrinkles_32", (212, 552, 770, 856), (300, 230, 666, 345))
bind("retouch_perioral_wrinkles", "face_wrinkles_37", (276, 507, 747, 869), (245, 217, 720, 310))
bind(
    "retouch_body_blemish retouch_body_neutral_gray retouch_body_hlsmooth body_moisturize body_skin_uniform",
    "body_blemish_02",
    (86, 415, 925, 977),
    (325, 44, 610, 250),
)
bind("retouch_armpit_fold", "armpit_clavicle_01", (159, 414, 833, 702), (364, 160, 637, 306))
bind("retouch_clavicle", "armpit_clavicle_03", (190, 292, 841, 608), (339, 116, 620, 235))
bind("retouch_stretch_marks", "stretch_marks_01", (136, 274, 846, 849))
bind("retouch_tattoo_remove", "tattoo_remove_02", (157, 88, 664, 939), (765, 92, 950, 255))
bind("eye_sym eye_bright retouch_eyelid eye_red retouch_eye_redness eyelight_preset silkworm", *EYES)
bind("retouch_glasses_glare", "DSC06729", (374, 293, 708, 492), (348, 686, 522, 821))
bind("teeth_white retouch_teeth_blemish", "teeth_02", (317, 540, 700, 794), (245, 265, 770, 429))
bind("gum_reduce", "teeth_repair_02", (247, 420, 755, 846))
bind("smile smile_3d", "DSC01881", (325, 273, 690, 452))
bind("brow_enhance", "makeup_removal_02", (179, 224, 791, 440), (364, 620, 673, 767))
bind("eye_makeup_enhance", "makeup_removal_02", (149, 236, 827, 542), (365, 657, 630, 749))
bind("lip_enhance", "makeup_removal_02", (294, 536, 730, 765), (269, 301, 712, 451))
bind("makeup_contact_preset", "eyelid_gen_01", (213, 331, 782, 491), (359, 618, 616, 783))
bind("makeup_lip_color", "eyelid_gen_01", (295, 609, 704, 814), (240, 315, 770, 478))
bind("makeup_blush_color", "eyelid_gen_01", (103, 373, 888, 747), (450, 134, 560, 221))
bind("retouch_hair_gray", "hair_gray_01", (128, 0, 854, 454), (371, 498, 656, 623))
bind("retouch_hair_part", "hair_part_01", (82, 12, 905, 856))
bind("retouch_hair_remove", "hair_flyaway_01", (1, 1, 999, 859), (3, 931, 85, 991))
bind(
    "hair_crown hair_crown_top hair_volume retouch_hair_smooth retouch_hair_gloss "
    "retouch_hair_color_unify hair_color_preset hair_color_amount",
    "hair_gloss_color_02",
    (52, 13, 932, 867),
    (462, 410, 529, 470),
)
bind("retouch_hand_veins", "hand_veins_01", (35, 708, 732, 995), (340, 89, 646, 292))
bind("retouch_hand_neutral", "hand_neutral_01", (36, 703, 810, 995), (374, 121, 646, 300))
# The foot treatment extends along the lower leg. The upper strip contains
# hands and clothing, with neither shin crossing its lower boundary.
bind("retouch_foot_veins", "foot_veins_01", (200, 637, 736, 978), (0, 0, 1000, 155))
bind(
    "retouch_clothes_coarse retouch_clothes_detail",
    "clothes_wrinkle_03",
    (84, 276, 893, 991),
    (418, 72, 603, 207),
)
bind(
    "body_height upper_body_len waist_len long_legs", "DSC08394", (332, 190, 830, 988), (900, 973, 975, 998)
)
bind("body_fluency", "DSC04124", (186, 391, 788, 939))
bind(
    "slim_neck swan_neck neck_len right_shoulder shoulder_width little_head",
    "DSC02636",
    (206, 276, 802, 544),
)
bind(
    "slim_arm slim_waist chest_enlarge chest_lift hips body_slim body_bg_protect body_slim_inc pregnant_protect",
    "DSC02636",
    (216, 298, 798, 800),
)
bind("thigh calf", "DSC08394", (478, 573, 804, 959))
bind("sym_liquify", "DSC01881", (268, 109, 744, 490))
bind("face_fluency", "DSC07526", (369, 291, 646, 448))
bind("face_slim", "DSC07526", (389, 287, 640, 454))
bind("deoil", "face_deoil_01", (130, 73, 880, 885))

# Section fallback is restricted to the declared primary parameters. New
# controls require an owner and a meaningful target before the sweep can pass.
bind(
    "skin_smooth neutral_gray_stereoscopic retouch_textured_smooth face_hl_smooth face_moisturize "
    "retouch_plump skin_glow skin_texture skin_clarity skin_translucency skin_whiten skin_ruddy "
    "retouch_face_skin_unify skin_tone_preset skin_tone_preset_amount skin_picker_amount skin_temperature "
    "skin_tint face_bright texture_preset stereo_highlight stereo_shadow makeup_theme facial_preset",
    *DEFAULT,
)
bind(
    "temple quangu hegu face_small v_face short_face face_width hairline forehead_width forehead_height "
    "philtrum mid_face lower_face chin_len chin_sharp chin_tuck dianxiaba shouxiaba face3d_pitch "
    "face3d_roll face3d_yaw",
    *DEFAULT,
)
bind(
    "brow_thick brow_tilt brow_height brow_dist brow_shape brow_len brow_tail",
    "face_blemish_01",
    (164, 169, 864, 449),
    (297, 594, 701, 817),
)
bind(
    "eye_size pupil_size eye_height eye_width eye_dist eye_pos eye_corner_in eye_corner_out eye_lid_down eye_tilt",
    "face_blemish_01",
    (166, 249, 816, 562),
    (364, 632, 637, 762),
)
bind(
    "nose_size nose_len nose_wing nose_bridge nose_root nose_tip nose_shift",
    "face_blemish_01",
    (320, 296, 675, 673),
    (410, 682, 614, 730),
)
bind(
    "mouth_size mouth_width mouth_pos mouth_shift upper_lip lower_lip mouth_m mouth_tilt",
    "face_blemish_01",
    (225, 537, 779, 852),
    (230, 345, 787, 445),
)


def plan(controls, images, suites, identity):
    groups = defaultdict(list)
    ids = set()
    disabled = []
    for c in controls:
        field = c["field"]
        if field in ids:
            raise ValueError(f"duplicate field: {field}")
        ids.add(field)
        if c.get("disabled"):
            disabled.append({"field": field, "label": c["label"], "reason": c["disabled"]})
            continue
        key = c.get("parent") or field
        if key not in SCENES or not c["cases"]:
            raise ValueError(f"missing feature contract: {key}/{field}")
        scene, target, protect = SCENES[key]
        for case in c["cases"]:
            groups[scene].append(
                {
                    "field": field,
                    "label": c["label"],
                    "parent": key,
                    "geometry": key in GEOMETRY,
                    "target": target,
                    "protect": protect,
                    **case,
                }
            )
    scenes = []
    for sample, cases in groups.items():
        if sample.startswith("DSC"):
            path = images / (sample + ".jpg")
        else:
            folder = sample.rsplit("_", 1)[0] + "_50"
            path = suites / folder / "images" / (sample + ".png")
        digest = sha256(path.read_bytes()).hexdigest()
        if identity.get(path.name) != digest:
            raise ValueError(f"sample changed: {path.name}")
        scenes.append({"path": str(path), "sample": sample, "digest": digest, "cases": cases})
    return {"scenes": scenes, "disabled": disabled, "entries": len(ids)}
