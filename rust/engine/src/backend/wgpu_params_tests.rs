use super::*;
use crate::render_params::RecipeValidator;
use fields::Disposition;
use pm_gpu_engine::export::ExportFormat;
use serde_json::{json, Value};
use std::hash::{Hash, Hasher};
fn source() -> GpuSourceInfo {
    GpuSourceInfo {
        width: 600,
        height: 400,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        exposure_bias: 0.0,
    }
}
fn fingerprint(params: &AdjustParams) -> Result<u64> {
    let packed = pack(params, source(), 300, 200)?;
    let format = if params.hdr_enabled {
        ExportFormat::HdrRgba32Float
    } else {
        ExportFormat::SdrRgba8
    };
    let output = RecipeValidator::output(1, params, format)?;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    format!(
        "{packed:?}{output:?}{:?}{:?}{:?}{:?}{:?}",
        repair_strength(params)?,
        local_records(params)?,
        local_color_sidecars(params)?.hsl,
        portrait::pack(params)?,
        optical_controls(params)?,
    )
    .hash(&mut hash);
    // These are consumed outside the typed pass uniforms.
    params.role_selection().hash(&mut hash);
    format!("{:?}", ColorSourceInputs::resolve(params)).hash(&mut hash);
    Ok(hash.finish())
}
#[test]
fn typed_packing_matches_profile_adjusted_controls_and_sdr_rendition() {
    let p = AdjustParams {
        exposure: 1.25,
        contrast: 23.0,
        highlights: -37.0,
        shadows: 42.0,
        whites: 18.0,
        blacks: -12.0,
        temperature: 34.0,
        tint: -15.0,
        calib_rh: 12.0,
        calib_gh: -9.0,
        calib_bh: 5.0,
        calib_rs: 12.0,
        calib_gs: -18.0,
        calib_bs: 7.0,
        brightness: 17.0,
        texture: -22.0,
        clarity: 35.0,
        noise_reduction: 28.0,
        color_noise: 42.0,
        dehaze: 24.0,
        noise_reduction_detail: 38.0,
        noise_reduction_contrast: 12.0,
        color_noise_detail: 24.0,
        color_noise_smoothness: 67.0,
        sharpen: 55.0,
        sharpen_radius: 1.7,
        sharpen_detail: 48.0,
        sharpen_masking: 26.0,
        hdr_enabled: true,
        sdr_brightness: 20.0,
        sdr_contrast: -12.0,
        sdr_highlights: 16.0,
        sdr_shadows: -8.0,
        sdr_whites: 7.0,
        sdr_clarity: 13.0,
        profile_id: 3.0,
        profile_amount: 65.0,
        body_height: 25.0,
        long_legs: 14.0,
        saturation: -12.0,
        vibrance: 17.0,
        grain_amount: 30.0,
        grain_size: 1.2,
        grain_roughness: 65.0,
        vignette: -22.0,
        vignette_mid: 40.0,
        vignette_feather: 62.0,
        vignette_roundness: -20.0,
        vignette_highlights: 40.0,
        color_grading: [
            [32.0, 20.0, -10.0],
            [80.0, 35.0, 5.0],
            [190.0, 40.0, 12.0],
            [270.0, 12.0, -8.0],
        ],
        grading_blending: 64.0,
        grading_balance: -24.0,
        bw_mix: [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0],
        parametric_regions: [-15.0, 20.0, -7.0, 12.0],
        parametric_splits: [20.0, 45.0, 80.0],
        ..Default::default()
    };
    let output = RecipeValidator::output(1, &p, ExportFormat::SdrRgba8).unwrap();
    let gpu = pack(&p, source(), 300, 200).unwrap();
    let p = crate::profiles::effective(&p);
    let [brightness, contrast, highlights, shadows, whites, clarity] = output.sdr_rendition();
    assert_eq!(
        gpu.tone.basic,
        [
            (p.exposure + brightness / 100.0).clamp(-5.0, 5.0),
            (p.contrast + contrast).clamp(-100.0, 100.0),
            (p.highlights + highlights).clamp(-100.0, 100.0),
            (p.shadows + shadows).clamp(-100.0, 100.0),
        ]
    );
    assert_eq!(
        gpu.tone.endpoints[..3],
        [
            (p.whites + whites).clamp(-100.0, 100.0),
            p.blacks,
            p.brightness
        ]
    );
    assert_eq!(gpu.tone.white_balance, [p.kelvin, 0.0, 0.0, 1.0]);
    let wb = crate::native_wb_tables::native_wb_matrix(p.temperature, p.tint);
    let (calibration, enabled) = crate::calibration_matrix(&p);
    for row in 0..3 {
        assert_eq!(gpu.tone.wb_matrix[row][..3], wb[row * 3..row * 3 + 3]);
        assert_eq!(gpu.tone.calibration[row][..3], calibration[row]);
    }
    assert_eq!(gpu.tone.calibration[0][3], enabled);
    assert_eq!(
        gpu.tone.detail,
        [p.texture, p.clarity + clarity, p.sharpen, p.noise_reduction]
    );
    assert_eq!(
        gpu.geometry.long_legs,
        (p.long_legs + p.body_height * 0.65).clamp(-100.0, 100.0)
    );
    assert_eq!(gpu.denoise.luminance_amount, p.noise_reduction);
    assert_eq!(gpu.denoise.chroma_amount, p.color_noise);
    assert_eq!(gpu.denoise.luminance_detail, p.noise_reduction_detail);
    assert_eq!(gpu.denoise.luminance_contrast, p.noise_reduction_contrast);
    assert_eq!(gpu.denoise.color_detail, p.color_noise_detail);
    assert_eq!(gpu.denoise.color_smoothness, p.color_noise_smoothness);
    assert_eq!(gpu.denoise.dehaze, p.dehaze);
    for (row, wheel) in p.color_grading.into_iter().enumerate() {
        assert_eq!(
            gpu.color.grading[row][..3],
            crate::render_params::grading_wheel(wheel)
        );
    }
    for i in 0..8 {
        assert_eq!(gpu.color.bw_mix[i / 4][i % 4], p.bw_mix[i] / 100.0);
        assert_eq!(gpu.color.hsl[i][..3], p.hsl[i]);
    }
    assert_eq!(
        gpu.color.grade_control,
        [
            1.0,
            p.grading_blending / 100.0,
            p.grading_balance / 100.0,
            p.bw_enabled
        ]
    );
    assert_eq!(
        gpu.color.calibration_sat[..3],
        [p.calib_rs, p.calib_gs, p.calib_bs]
    );
    assert_eq!(
        gpu.color.parametric_splits[..3],
        p.parametric_splits.map(|v| v / 100.0)
    );
    assert_eq!(
        gpu.color.vignette,
        [
            p.vignette,
            p.vignette_mid,
            p.vignette_feather / 100.0,
            p.vignette_roundness / 100.0
        ]
    );
    assert_eq!(
        gpu.color.finish[..3],
        [p.grain_amount, p.grain_size, p.grain_roughness / 100.0]
    );
}

#[test]
fn raw_source_defaults_point_colors_and_crop_use_existing_math() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<GpuSourceInfo>();
    assert!(std::mem::size_of::<GpuSourceInfo>() <= 40);
    let mut raw = source();
    raw.encoding = SourceEncoding::LinearSrgb;
    raw.exposure_bias = 1.25;
    raw.as_shot_wb = Some(AsShotWb {
        kelvin: 4321.0,
        tint: 13.0,
    });
    let p = AdjustParams {
        tint: -5.0,
        ..Default::default()
    };
    let gpu = pack(&p, raw, 300, 200).unwrap();
    assert_eq!(gpu.tone.white_balance[0], 4321.0);
    assert_eq!(gpu.tone.white_balance[2], 0.0);
    assert_eq!(gpu.tone.white_balance[3], 1.0);
    let expected = crate::native_wb_tables::native_wb_matrix(0.0, 8.0);
    for row in 0..3 {
        assert_eq!(gpu.tone.wb_matrix[row][..3], expected[row * 3..row * 3 + 3]);
    }
    assert_eq!(gpu.tone.source, [1.0, (-(0.7 - 1.25f32)).exp2(), 0.0, 0.0]);
    assert_eq!(gpu.color.finish[3], 1.0);
    raw.as_shot_wb = None;
    assert_eq!(
        pack(&AdjustParams::default(), raw, 300, 200)
            .unwrap()
            .tone
            .white_balance[0],
        6500.0
    );
    assert_eq!(
        pack(
            &AdjustParams {
                kelvin: 5700.0,
                ..Default::default()
            },
            raw,
            300,
            200
        )
        .unwrap()
        .tone
        .white_balance[0],
        5700.0
    );
    let mut p = AdjustParams {
        point_count: 2.0,
        ..Default::default()
    };
    p.point_colors[0] = crate::point_color::PointColor {
        lum: 0.6,
        chroma: 0.1,
        hue: 30.0,
        hue_shift: 18.0,
        sat_shift: -25.0,
        lum_shift: 10.0,
        variance: 15.0,
        ..Default::default()
    };
    p.crop.rect = crate::crop::CropRect {
        x: 0.1,
        y: 0.1,
        width: 0.8,
        height: 0.8,
    };
    p.crop.flip_h = true;
    let gpu = pack(&p, source(), 300, 200).unwrap();
    let words = p.point_colors[0].words();
    assert_eq!(gpu.color.config[1], 1);
    assert_eq!(
        gpu.color.points[0].sample,
        [words[0], words[1], words[2], words[6]]
    );
    assert_eq!(
        gpu.color.points[0].adjustment,
        [words[3], words[4], words[5], 0.0]
    );
    assert_eq!(
        gpu.color.points[0].widths,
        [words[7], words[8], words[9], 0.0]
    );
    assert_eq!(
        gpu.geometry.crop_affine,
        Some(
            p.crop
                .frame(crate::crop::SourceSize {
                    width: 600,
                    height: 400
                })
                .unwrap()
                .sampling_affine()
        )
    );
    assert_eq!(
        gpu.tone.statistics[3], 0.0,
        "source EV statistics must be attached by the graph, never invented"
    );
}

#[test]
fn local_bank_precedence_and_all_canonical_slots_match_reference() {
    let mut p = AdjustParams {
        lt_mask: 1.0,
        lt_semantic: 0.0,
        lt_exposure: 0.7,
        ..Default::default()
    };
    assert_eq!(local_records(&p).unwrap()[0].values[0], 0.7);
    p.lt_adjustment_bank[0] = 0.3;
    assert_eq!(local_records(&p).unwrap().len(), 1);
    assert_eq!(local_records(&p).unwrap()[0].values[0], 0.3);
    const N: usize = crate::LOCAL_ADJUSTMENT_VALUES;
    for slot in 0..crate::LOCAL_ADJUSTMENT_RECORDS {
        for control in 0..N {
            p.lt_adjustment_bank[slot * N + control] = (control + 1) as f32;
        }
    }
    let records = local_records(&p).unwrap();
    assert_eq!(records.len(), crate::LOCAL_ADJUSTMENT_RECORDS);
    RecipeValidator::validate(1, &p).unwrap();
    for (i, record) in records.iter().enumerate() {
        assert_eq!(
            (record.mask, record.semantic),
            pm_render_contract::local_adjustment_address(i).unwrap()
        );
        assert_eq!(record.values[..], p.lt_adjustment_bank[i * N..(i + 1) * N]);
    }
}
fn leaves(value: &Value, path: String, out: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                leaves(value, format!("{path}/{key}"), out)
            }
        }
        Value::Array(values) => {
            for (i, value) in values.iter().enumerate() {
                leaves(value, format!("{path}/{i}"), out)
            }
        }
        _ => out.push(path),
    }
}
fn context(root: &str) -> Value {
    let mut p = AdjustParams::default();
    match root {
        "colorMatchStats" | "colorMatchColor" | "colorMatchTone" | "colorMatchSkinProtect" => {
            p.color_match_strength = 75.;
            p.color_match_stats = crate::color_match::ColorMatchStats {
                valid: 1., l_quantiles: [5.,18.,30.,48.,60.,81.,95.],
                a_mean: 3., a_std: 6., b_mean: 4., b_std: 5.,
            };
        }
        "creativeLookStrength" | "creativeLookIlluminant" => {
            p.creative_look_id = 1.;
            p.creative_look_strength = 50.;
        }
        "globalLutStrength" | "globalLutColorSpace" => {
            p.global_lut_id = crate::cube_lut::CUSTOM_GLOBAL_LUT_ID as f32;
            p.global_lut_strength = 50.;
        }
        "relightEnabled" | "relightAmount" | "relightLights" => {
            p.relight_enabled = true;
            p.relight_amount = 70.;
            for light in &mut p.relight_lights {
                light.enabled = true;
                light.kind = 2;
                light.color_sat = 50.;
                light.intensity = 80.;
            }
        }
        _ => {}
    }
    if root == "crop" {
        p.crop.rect = crate::crop::CropRect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
        };
    }
    if root.starts_with("sdr") || root == "hdrMaxEv" {
        p.hdr_enabled = true;
    }
    if root == "hdrEnabled" {
        p.sdr_contrast = 25.0;
    }
    if root == "profileAmount" {
        p.profile_id = 2.0;
    }
    if root == "colorGrading" {
        p.color_grading = [[20.0, 25.0, 0.0]; 4];
    }
    if root == "pointColors" || root == "pointCount" {
        p.point_count = if root == "pointCount" { 0.0 } else { 8.0 };
        for point in &mut p.point_colors {
            point.hue_shift = 10.0;
        }
    }
    if root == "ltMask" || root == "ltSemantic" {
        p.lt_mask = 1.0;
        p.lt_exposure = 0.5;
    }
    if root.starts_with("lt")
        && !matches!(
            root,
            "ltAdjustmentBank" | "ltHslBank" | "ltCurveActive" | "ltMask" | "ltSemantic"
        )
    {
        p.lt_mask = 1.0;
    }
    serde_json::to_value(p).unwrap()
}
fn perturb(path: &str, old: &Value) -> Value {
    match old {
        Value::Bool(v) => json!(!v),
        Value::String(_) => json!("original"),
        Value::Number(n) if n.is_u64() => json!(n.as_u64().unwrap() + 1),
        Value::Number(n) => {
            let v = n.as_f64().unwrap();
            json!(match path {
                "/colorMatchStats/valid" => 0.0,
                "/applyCurve" => 0.0,
                "/lensAutoCrop" => 0.0,
                "/bwEnabled" => 1.0,
                "/ltMask" => 3.0,
                "/pointCount" => 1.0,
                p if p.starts_with("/crop/rect/") => v + 0.01,
                _ =>
                    if v >= 100.0 {
                        v - 1.0
                    } else {
                        v + 1.0
                    },
            })
        }
        _ => panic!("not a leaf"),
    }
}
#[test]
fn every_serialized_field_and_nested_component_is_owned_and_cannot_silently_disappear() {
    let default = serde_json::to_value(AdjustParams::default()).unwrap();
    let object = default.as_object().unwrap();
    // Optional controls do not appear in the serialized neutral recipe.
    // Cover the union of both representations and still reject stale entries.
    let mut optional = AdjustParams::default();
    optional.reshape_sides_version = Some(1);
    optional.eye_dist_left = Some(1.);
    optional.eye_dist_right = Some(2.);
    optional.brow_dist_left = Some(1.);
    optional.brow_dist_right = Some(2.);
    optional.forehead_width_left = Some(1.);
    optional.forehead_width_right = Some(2.);
    optional.forehead_height_left = Some(1.);
    optional.forehead_height_right = Some(2.);
    optional.retouch_clothes_v2 = Some([1.; 6]);
    optional.makeup_presets = Some(Default::default());
    optional.relight_anchor = Some([0.5, 0.5, 0.4, 0.]);
    let populated = serde_json::to_value(optional).unwrap();
    let expected: std::collections::BTreeSet<_> = object.keys()
        .chain(populated.as_object().unwrap().keys()).map(String::as_str).collect();
    let names: std::collections::BTreeSet<_> =
        fields::FIELDS.iter().map(|(name, _)| *name).collect();
    assert_eq!(names.len(), fields::FIELDS.len(), "duplicate field classification");
    assert_eq!(names, expected);
    let mut paths = Vec::new();
    leaves(&default, String::new(), &mut paths);
    let mut supported = 0;
    let mut legacy = 0;
    let mut deferred = 0;
    for path in &paths {
        let root = path.trim_start_matches('/').split('/').next().unwrap();
        let mut input = context(root);
        let before: AdjustParams = serde_json::from_value(input.clone()).unwrap();
        let old = input.pointer(path).unwrap().clone();
        *input.pointer_mut(path).unwrap() = perturb(path, &old);
        let after: AdjustParams =
            serde_json::from_value(input).unwrap_or_else(|e| panic!("{path}: {e}"));
        match fields::disposition_path(path).unwrap_or_else(|| panic!("unclassified {path}")) {
            Disposition::Supported => {
                supported += 1;
                match fingerprint(&after) {
                    Ok(hash) => assert_ne!(
                        hash,
                        fingerprint(&before).unwrap(),
                        "mapped field disappeared: {path}"
                    ),
                    Err(error) => panic!("valid supported field was rejected at {path}: {error}"),
                }
            }
            Disposition::LegacyNoOp(reason) => {
                legacy += 1;
                assert!(!reason.is_empty());
                assert_eq!(
                    fingerprint(&after).unwrap(),
                    fingerprint(&before).unwrap(),
                    "legacy reason no longer applies: {path}"
                );
            }
            Disposition::SidecarDriven => {
                let error = pack(&after, source(), 300, 200).unwrap_err().to_string();
                assert!(
                    error.contains(root),
                    "missing sidecar must reject {path}: {error}"
                );
                let a = pack_with_geometry(&after, source(), 300, 200, true).unwrap();
                let b = pack_with_geometry(&before, source(), 300, 200, true).unwrap();
                assert_eq!(
                    format!("{a:?}"),
                    format!("{b:?}"),
                    "SDK geometry must not be reapplied as a GPU uniform: {path}"
                );
                assert_ne!(
                    fields::geometry_intent_key(&after),
                    fields::geometry_intent_key(&before),
                    "sidecar intent lost {path}"
                );
            }
            Disposition::DeferredPhase2or3 => {
                deferred += 1;
                let error = pack(&after, source(), 300, 200).unwrap_err().to_string();
                assert!(error.contains(root), "wrong rejection for {path}: {error}");
            }
        }
    }
    // Custom-aspect metadata is absent from the default enum variant; cover it too.
    let mut custom = AdjustParams::default();
    custom.crop.aspect = crate::crop::CropAspect::Custom {
        width: 3.0,
        height: 2.0,
    };
    let hash = fingerprint(&custom).unwrap();
    custom.crop.aspect = crate::crop::CropAspect::Custom {
        width: 6.0,
        height: 4.0,
    };
    assert_eq!(fingerprint(&custom).unwrap(), hash);
    assert!(matches!(
        fields::disposition_path("/crop/aspect/width"),
        Some(Disposition::LegacyNoOp(_))
    ));
    eprintln!("GPU coverage: {} top-level fields; {} numeric/bool/enum leaves: {supported} supported, {legacy} documented no-ops, {deferred} explicitly deferred, {} SDK-sidecar-driven",names.len(),paths.len(),paths.len()-supported-legacy-deferred);
}
