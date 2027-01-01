//! Pure mapper checks: no GPU, worker, LUT loading, or Native pixel claims.
use super::*;
use crate::backend::wgpu_params::{self, GpuSourceInfo};
use pm_gpu_engine::passes::portrait_beauty::{
    composition::{native_enabled, CompositionPlan},
    resource_plan::MaskCoverage,
};
use pm_gpu_engine::uniforms::beauty::BeautyParams;
use std::hash::{Hash, Hasher};

// JSON field, Native slot, typed lane, raw recipe accessor.
type Control = (
    &'static str,
    usize,
    usize,
    fn(&mut AdjustParams) -> &mut f32,
);
const CONTROLS: &[Control] = &[
    ("faceHlSmooth", 1796, 0, |p| &mut p.face_hl_smooth),
    ("faceHlHigh", 1797, 1, |p| &mut p.face_hl_high),
    ("faceHlLow", 1798, 2, |p| &mut p.face_hl_low),
    ("retouchBodyHLSmooth", 1815, 4, |p| {
        &mut p.retouch_body_hlsmooth
    }),
    ("bodyHlHigh", 1816, 5, |p| &mut p.body_hl_high),
    ("bodyHlLow", 1817, 6, |p| &mut p.body_hl_low),
    ("skinSmooth", 154, 8, |p| &mut p.skin_smooth),
    ("keepTexture", 156, 9, |p| &mut p.keep_texture),
    ("neutralGrayStereoscopic", 1742, 10, |p| {
        &mut p.neutral_gray_stereoscopic
    }),
    ("skinGlow", 159, 11, |p| &mut p.skin_glow),
    ("blemish", 155, 12, |p| &mut p.blemish),
    ("darkCircle", 1606, 13, |p| &mut p.dark_circle),
    ("deoil", 157, 14, |p| &mut p.deoil),
    ("skinTexture", 158, 15, |p| &mut p.skin_texture),
    ("faceSkinUniform", 163, 16, |p| &mut p.face_skin_uniform),
    ("bodySkinUniform", 1605, 17, |p| &mut p.body_skin_uniform),
    ("skinClarity", 1792, 18, |p| &mut p.skin_clarity),
    ("faceMoisturize", 1799, 20, |p| &mut p.face_moisturize),
    ("bodyMoisturize", 1800, 21, |p| &mut p.body_moisturize),
];
fn words(p: &BeautyParams) -> [u32; 24] {
    let groups = [
        p.face_hl,
        p.body_hl,
        p.smooth,
        p.repair,
        p.unify,
        p.moisturize,
    ];
    std::array::from_fn(|i| groups[i / 4][i % 4].to_bits())
}
fn signature(p: &BeautyParams) -> u64 {
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    words(p).hash(&mut hash);
    hash.finish()
}
fn source() -> GpuSourceInfo {
    GpuSourceInfo {
        width: 600,
        height: 400,
        encoding: crate::SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        exposure_bias: 0.,
    }
}
fn check_pack(p: &AdjustParams) -> Result<pm_gpu_engine::uniforms::RenderParams> {
    wgpu_params::pack_with_geometry(p, source(), 300, 200, false)
}

#[test]
fn every_s3_field_matches_native_slot_and_changes_exactly_its_typed_signature_lane() {
    let default = words(&BeautyParams::default());
    for &(name, slot, lane, field) in CONTROLS {
        assert_eq!(
            wgpu_params::fields::disposition(name),
            Some(wgpu_params::fields::Disposition::Supported)
        );
        for value in [0., 1., 17.25, 52., 73., 100.] {
            let mut p = AdjustParams::default();
            *field(&mut p) = value;
            let packed = pack(&p).unwrap();
            let mut expected = default;
            expected[lane] = value.to_bits();
            assert_eq!(words(&packed.beauty), expected, "{name}={value}");
            let native = crate::HalideParameterSnapshot::new(1, p, [])
                .unwrap()
                .render_parameters();
            assert_eq!(
                native.get(slot).to_bits(),
                expected[lane],
                "Native slot {slot}: {name}"
            );
            check_pack(&p).unwrap();
            assert_eq!(
                signature(&packed.beauty) == signature(&BeautyParams::default()),
                expected == default,
                "{name}"
            );
        }
    }
    assert_eq!(CONTROLS.len(), 19);
    assert_eq!(std::mem::size_of::<BeautyParams>(), 96);
}

#[test]
fn old_ui_defaults_and_selection_stay_compatible_without_s3_activation() {
    let p: AdjustParams = serde_json::from_str("{}").unwrap();
    let packed = pack(&p).unwrap();
    assert_eq!(words(&packed.beauty), words(&BeautyParams::default()));
    assert!(packed.is_identity());
    assert_eq!(
        (
            packed.makeup.teeth_brightness,
            packed.makeup.teeth_desaturation
        ),
        (70., 70.)
    );
    assert_eq!(
        (
            packed.makeup.eye_white,
            packed.makeup.eye_highlight,
            packed.makeup.eye_pupil
        ),
        (80., 40., 80.)
    );
    for selected in [-1., 0., 1., 2., 3., 4., 49.] {
        let p = AdjustParams {
            active_face: selected,
            ..p
        };
        let packed = pack(&p).unwrap();
        let expected = if selected < 0. {
            ActiveFace::All
        } else {
            ActiveFace::Index(selected as u32)
        };
        assert_eq!(packed.skin.active_face, expected);
        assert_eq!(packed.makeup.active_face, expected);
        assert_eq!(words(&packed.beauty), words(&BeautyParams::default()));
        assert!(!native_enabled(&packed.beauty));
        check_pack(&p).unwrap();
    }
    let mut mismatch = packed;
    mismatch.makeup.active_face = ActiveFace::Index(1);
    assert!(mismatch.validate().is_err());
}

#[test]
fn modifiers_are_preserved_but_never_enable_s3_without_main_controls() {
    let p = AdjustParams {
        face_hl_high: 0.,
        face_hl_low: 100.,
        body_hl_high: 27.,
        body_hl_low: 83.,
        keep_texture: 100.,
        ..Default::default()
    };
    let packed = pack(&p).unwrap();
    assert_ne!(
        signature(&packed.beauty),
        signature(&BeautyParams::default())
    );
    assert!(packed.is_identity());
    assert!(!native_enabled(&packed.beauty));
    assert!(
        CompositionPlan::new(127, 67, &packed.beauty, MaskCoverage::Present)
            .unwrap()
            .is_identity()
    );
}

#[test]
fn signed_values_and_native_outer_threshold_are_not_normalized_or_clamped() {
    for &(_, _, lane, field) in CONTROLS {
        // Native HLF and skin clarity are nonnegative.
        if lane < 8 || lane == 18 {
            continue;
        }
        let mut p = AdjustParams::default();
        *field(&mut p) = -37.5;
        let packed = pack(&p).unwrap();
        assert_eq!(words(&packed.beauty)[lane], (-37.5f32).to_bits());
        check_pack(&p).unwrap();
    }
    for &(_, _, lane, field) in CONTROLS {
        if [1, 2, 5, 6, 9].contains(&lane) {
            continue;
        }
        for value in [-0.00002f32, -0.00001, 0., 0.00001, 0.00002] {
            if (lane < 8 || lane == 18) && value < 0. {
                continue;
            }
            let mut p = AdjustParams::default();
            *field(&mut p) = value;
            let beauty = pack(&p).unwrap().beauty;
            assert_eq!(words(&beauty)[lane], value.to_bits());
            assert_eq!(native_enabled(&beauty), value.abs() > 0.00001);
            assert_eq!(
                CompositionPlan::new(127, 67, &beauty, MaskCoverage::Present)
                    .unwrap()
                    .is_identity(),
                matches!(lane, 11 | 15 | 18) || value.abs() <= 0.00001
            );
        }
    }
}

#[test]
fn signed_blemish_keeps_native_raw_bits_while_legacy_atlas_clamps_only_strength() {
    let default = words(&BeautyParams::default());
    let mut signatures = std::collections::HashSet::new();
    for value in [-100.0f32, -37.5, -1., -0., 0., 1., 37.5, 100.] {
        let p = AdjustParams {
            blemish: value,
            ..Default::default()
        };
        let atlas_strength = wgpu_params::repair_strength(&p).unwrap();
        assert_eq!(atlas_strength.to_bits(), value.max(0.).to_bits());
        let packed = pack(&p).unwrap();
        let mut expected = default;
        expected[12] = value.to_bits();
        assert_eq!(words(&packed.beauty), expected, "blemish={value}");
        let native = crate::HalideParameterSnapshot::new(1, p, [])
            .unwrap()
            .render_parameters();
        assert_eq!(native.get(155).to_bits(), value.to_bits());
        check_pack(&p).unwrap();
        assert_eq!(
            signature(&packed.beauty) == signature(&BeautyParams::default()),
            expected == default
        );
        assert!(signatures.insert(signature(&packed.beauty)));
        assert_eq!(native_enabled(&packed.beauty), value.abs() > 0.00001);
    }
    assert_eq!(signatures.len(), 8);
}

#[test]
fn legacy_atlas_rejects_invalid_signed_blemish_before_any_clamp_or_profile() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
        let p = AdjustParams {
            blemish: invalid,
            profile_id: 4.,
            ..Default::default()
        };
        assert!(wgpu_params::repair_strength(&p).is_err(), "blemish={invalid}");
        assert!(pack(&p).is_err(), "blemish={invalid}");
        assert!(check_pack(&p).is_err(), "blemish={invalid}");
    }
}

#[test]
fn face_bright_is_only_s4_and_never_changes_s3_payload_or_outer_gate() {
    for value in [-100., -52., 0., 1., 52., 100.] {
        let p = AdjustParams {
            face_bright: value,
            ..Default::default()
        };
        let packed = pack(&p).unwrap();
        assert_eq!(packed.skin.face_bright, value);
        assert_eq!(words(&packed.beauty), words(&BeautyParams::default()));
        assert!(!native_enabled(&packed.beauty));
        check_pack(&p).unwrap();
        let native = crate::HalideParameterSnapshot::new(1, p, [])
            .unwrap()
            .render_parameters();
        assert_eq!(native.get(162), value);
    }
}

#[test]
fn portrait_defaults_do_not_depend_on_raster_or_raw_source_defaults() {
    let p = AdjustParams::default();
    for (encoding, as_shot_wb, expected_kelvin) in [
        (crate::SourceEncoding::GammaSrgb, None, 0.),
        (crate::SourceEncoding::LinearSrgb, None, 6500.),
        (
            crate::SourceEncoding::LinearSrgb,
            Some(crate::AsShotWb {
                kelvin: 4321.,
                tint: 13.,
            }),
            4321.,
        ),
    ] {
        let src = GpuSourceInfo {
            encoding,
            as_shot_wb,
            ..source()
        };
        let gpu = wgpu_params::pack_with_geometry(&p, src, 300, 200, false).unwrap();
        assert_eq!(gpu.tone.white_balance[0], expected_kelvin);
        assert_eq!(
            words(&pack(&p).unwrap().beauty),
            words(&BeautyParams::default())
        );
    }
    let invalid = GpuSourceInfo {
        width: 0,
        ..source()
    };
    assert!(wgpu_params::pack_with_geometry(&p, invalid, 300, 200, false).is_err());
}

#[test]
fn every_raw_s3_input_is_validated_before_profiles_or_abs_gates_can_hide_errors() {
    for &(name, _, lane, field) in CONTROLS {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
            let mut p = AdjustParams {
                profile_id: 4.,
                ..Default::default()
            };
            *field(&mut p) = invalid;
            assert!(pack(&p).is_err(), "{name}={invalid}");
            assert!(check_pack(&p).is_err(), "raw {name}={invalid}");
        }
        if lane < 8 {
            let mut p = AdjustParams::default();
            *field(&mut p) = -0.01;
            assert!(pack(&p).is_err(), "unsigned HLF {name}");
        }
    }
    for invalid in [-100.01, 100.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p = AdjustParams {
            face_bright: invalid,
            ..Default::default()
        };
        assert!(pack(&p).is_err());
        assert!(check_pack(&p).is_err());
    }
    for invalid in [-2., 50., 0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p = AdjustParams {
            active_face: invalid,
            ..Default::default()
        };
        assert!(pack(&p).is_err());
        assert!(check_pack(&p).is_err());
    }
}

#[test]
fn reserved_lanes_are_always_zero_and_the_factory_rejects_nonzero_payloads() {
    let beauty = pack(&AdjustParams::default()).unwrap().beauty;
    for lane in [3, 7, 19, 22, 23] {
        assert_eq!(words(&beauty)[lane], 0);
    }
    let reserved: [fn(&mut BeautyParams) -> &mut f32; 5] = [
        |p| &mut p.face_hl[3],
        |p| &mut p.body_hl[3],
        |p| &mut p.unify[3],
        |p| &mut p.moisturize[2],
        |p| &mut p.moisturize[3],
    ];
    for field in reserved {
        let mut invalid = beauty;
        *field(&mut invalid) = 1.;
        assert!(
            CompositionPlan::new(127, 67, &invalid, MaskCoverage::Present)
                .unwrap_err()
                .to_string()
                .contains("reserved")
        );
    }
}

#[test]
fn remaining_ai_controls_are_explicit_errors_even_with_geometry() {
    let baseline = serde_json::to_value(AdjustParams::default()).unwrap();
    for (name, value) in baseline.as_object().unwrap() {
        if (!name.starts_with("retouch") && name != "aiDenoiseAmount")
            || name == "retouchBodyHLSmooth"
        {
            continue;
        }
        let mut input = baseline.clone();
        input[name] = serde_json::json!(if value.as_f64().unwrap() == 100. {
            99.
        } else {
            1.
        });
        let p: AdjustParams = serde_json::from_value(input).unwrap();
        for geometry in [false, true] {
            let result = wgpu_params::pack_with_geometry(&p, source(), 300, 200, geometry);
            assert!(result.is_err(), "unconnected AI field accepted: {name}");
            let error = result.unwrap_err().to_string();
            assert!(error.contains(name), "{name}: {error}");
        }
    }
}
