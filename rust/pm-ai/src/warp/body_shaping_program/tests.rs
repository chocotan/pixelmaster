mod fixtures;

use super::super::{
    body_shaping_legs::prepare_long_legs,
    body_shaping_mesh::{MeshPoint, PointKind, DEFAULT_MIN_AREA_RATIO},
    build_dense_warp_with_report,
};
use super::local_mesh::TriangleBins;
use super::*;
use crate::{
    body_shaping_materials::BodyShapingPersonMaterial, body_shaping_scene::rgb_sha256,
    body_shaping_v1_inputs::prepare_inputs,
};
use fixtures::{feedback, fixture, set_field, synthetic_mesh};

fn support<'a>(p: &'a PreparedBodyProgram<'_>, key: &str) -> &'a BodyFeatureSupport {
    p.report
        .features
        .iter()
        .find(|s| s.feature_key == key)
        .unwrap()
}
fn close(a: Point, b: Point) {
    assert!(
        (a[0] - b[0]).abs() < 0.003 && (a[1] - b[1]).abs() < 0.003,
        "{a:?} != {b:?}"
    );
}

#[test]
fn capped_local_mesh_keeps_full_signed_slider_range() {
    let mut points: Vec<_> = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0]]
        .into_iter().map(|position| MeshPoint {
            position, move_to: position, move_back: position,
            point_kind: PointKind::Fixed, influence_radius: 0.0,
            distort_strength_inner: 1.0, zone: 0, is_out: true,
        }).collect();
    points[4].point_kind = PointKind::Variable;
    points[4].move_to = [20.0, 5.0];
    points[4].move_back = [-10.0, 5.0];
    for sign in [-1.0, 1.0] {
        let (full, cap) = LocalMesh::new_feasible(&points, sign, [10.0, 10.0]).unwrap();
        assert!(cap.capped && cap.alpha > 0.0 && cap.alpha < 0.5);
        for step in 0..=100 {
            let strength = step as f32 / 100.0;
            let (partial, _) = LocalMesh::new_feasible(&points, sign * strength, [10.0, 10.0]).unwrap();
            for i in 0..points.len() {
                for axis in 0..2 {
                    let delta = partial.target[i][axis] - partial.source[i][axis];
                    let expected = strength * (full.target[i][axis] - full.source[i][axis]);
                    assert!((delta - expected).abs() < 0.00001, "sign={sign}, strength={strength}, vertex={i}: {delta} != {expected}");
                }
            }
            assert_eq!(partial.map([11.0, 5.0], true), [11.0, 5.0]);
            for i in 0..4 { assert_eq!(partial.target[i], points[i].position); }
            if step == 0 { assert_eq!(partial.target, partial.source); }
            assert!(super::super::body_shaping_mesh::check_triangle_area_ratios(
                &partial.source.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                &partial.target, &partial.triangles, DEFAULT_MIN_AREA_RATIO,
            ).is_ok());
        }
    }
    points[4].move_to = [5.4, 5.1];
    points[4].move_back = [4.7, 4.8];
    for step in -100..=100 {
        let intensity = step as f32 / 100.0;
        let (actual, feasible) = LocalMesh::new_feasible(&points, intensity, [10.0, 10.0]).unwrap();
        let original = LocalMesh::new(&points, intensity, [10.0, 10.0]).unwrap();
        assert!(!feasible.capped);
        assert_eq!(actual.target, original.target, "uncapped ExpectedPosition changed at {step}");
    }
    for invalid in [f32::NAN, f32::INFINITY, -1.01, 1.01] {
        assert!(LocalMesh::new_feasible(&points, invalid, [10.0, 10.0]).is_err());
    }
}

#[test]
fn unsupported_body_controls_preserve_valid_height_and_reset_from_source() {
    let (mut a, _) = fixture(1);
    a.context.poses[0].keypoints[15][1] = 250.0;
    a.context.poses[0].keypoints[16][1] = 250.0;
    let height = LiquifyParams { body_height: 50.0, ..Default::default() };
    let combined = LiquifyParams {
        body_height: 50.0, long_legs: 50.0, long_legs_thigh: 50.0, long_legs_calf: 50.0,
        neck_len: 63.0, upper_body_len: 61.0, chest_lift: 83.0, slim_waist: 81.0,
        body_fluency: 50.0, ..Default::default()
    };
    let expected = build_dense_warp_with_report(&a, &height, None, 768).unwrap();
    assert!(!expected.field.is_identity());
    for _ in 0..2 {
        let build = build_dense_warp_with_report(&a, &combined, None, 768).unwrap();
        assert_eq!(build.field.xy, expected.field.xy, "unavailable controls must preserve the valid geometry");
        assert!(build.body_support.feature("bodyHeight").unwrap().applied);
        for key in ["longLegs", "neckLen", "upperBodyLen", "chestLift", "slimWaist", "bodyFluency"] {
            assert_eq!(build.body_support.feature(key).unwrap().status, BodySupportStatus::NotApplicable, "{key}");
        }
        assert!(build.body_support.feature("longLegs").unwrap().reason.contains("bottom margin"));
        let reset = build_dense_warp_with_report(&a, &LiquifyParams::default(), None, 768).unwrap();
        assert!(reset.field.is_identity());
        assert!(reset.body_support.features.iter().all(|f| f.raw_value == 0.0 && !f.applied));
    }
    assert_eq!(combined.neck_len, 63.0);
    assert_eq!(combined.slim_waist, 81.0);
}

#[test]
#[ignore = "requires PM_GEOMETRY_QA_CACHE pointing to an existing analysis; CPU geometry only"]
fn cached_photo_geometry_support_and_reset() {
    use std::io::Read;
    let cache = std::path::PathBuf::from(std::env::var_os("PM_GEOMETRY_QA_CACHE").unwrap());
    let mut file = std::fs::File::open(&cache).unwrap();
    let read = |file: &mut std::fs::File, n: usize| {
        let mut bytes = vec![0; n];
        file.read_exact(&mut bytes).unwrap();
        bytes
    };
    assert_eq!(read(&mut file, 8), b"PMAIC12\0");
    let n = u32::from_le_bytes(read(&mut file, 4).try_into().unwrap()) as usize;
    read(&mut file, n);
    let n = u64::from_le_bytes(read(&mut file, 8).try_into().unwrap()) as usize;
    let photo = String::from_utf8(read(&mut file, n)).unwrap();
    read(&mut file, 16);
    let photo_digest = read(&mut file, 32).try_into().unwrap();
    let models_digest = read(&mut file, 32).try_into().unwrap();
    let key = crate::analysis_cache::AnalysisCacheKey::from_digests(
        std::path::Path::new(&photo), photo_digest, models_digest,
    ).unwrap();
    let a = crate::analysis_cache::read_in(&key, cache.parent().unwrap()).unwrap();
    eprintln!("source={}x{}, proxy={}x{}, poses={}, smooth_flows={}, body_materials={}",
        a.source_width, a.source_height, a.proxy_width, a.proxy_height,
        a.context.poses.len(), a.face_smooth_flows.iter().flatten().count(), a.body_shaping_materials.len());
    for strength in [0.0, 50.0, 100.0, 0.0] {
        let p = LiquifyParams { face_fluency: strength, ..Default::default() };
        let build = build_dense_warp_with_report(&a, &p, None, 768).unwrap();
        let max = build.field.xy.chunks_exact(2).map(|p| p[0].hypot(p[1])).fold(0.0_f32, f32::max);
        eprintln!("faceFluency raw={strength} maxSourceDisplacement={max}");
        if strength == 0.0 { assert!(build.field.is_identity()); }
        else { assert!(max > 0.0, "loaded cached flow must contribute at nonzero strength"); }
    }
    let samples = [
        LiquifyParams::default(),
        LiquifyParams { body_fluency: 50.0, ..Default::default() },
        LiquifyParams { upper_body_len: 61.0, neck_len: 63.0, chest_lift: 83.0, slim_waist: 81.0, ..Default::default() },
        LiquifyParams { long_legs: 50.0, long_legs_thigh: 50.0, long_legs_calf: 50.0, body_height: 50.0,
            body_fluency: 50.0, neck_len: 50.0, slim_neck: 50.0, slim_waist: 50.0,
            upper_body_len: 50.0, chest_lift: 50.0, shoulder_width: 50.0, ..Default::default() },
        LiquifyParams::default(),
    ];
    for p in samples {
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        for feature in program.report.features.iter().filter(|f| f.raw_value != 0.0) {
            eprintln!("{} raw={} {:?}: {}", feature.feature_key, feature.raw_value, feature.status, feature.reason);
        }
        for y in 0..32 {
            for x in 0..32 {
                let point = [x as f32 * a.source_width as f32 / 32.0, y as f32 * a.source_height as f32 / 32.0];
                let back = program.inverse_pixel_center(point).unwrap();
                assert!(back.iter().all(|v| v.is_finite()));
                if !p.body_active() { assert_eq!(back, point); }
            }
        }
    }
}

#[test]
fn local_vertex_identity_keeps_subpixel_guards_and_exact_fixed_duplicates() {
    let fixed = |position| MeshPoint {
        position,
        move_to: position,
        move_back: position,
        point_kind: PointKind::Fixed,
        influence_radius: 0.0,
        distort_strength_inner: 1.0,
        zone: 0,
        is_out: true,
    };
    let mut points = vec![
        fixed([0.0, 0.0]),
        fixed([10.0, 0.0]),
        fixed([0.0, 10.0]),
        fixed([0.1, 0.2]),
        fixed([0.8, 0.9]),
    ];
    points[0].position[0] = -0.0;
    points[0].point_kind = PointKind::Variable;
    points[0].move_to = [-1.0, 0.0];
    points.push(fixed([0.0, 0.0]));
    let mesh = LocalMesh::new(&points, 0.7, [10.0, 10.0]).unwrap();
    assert_eq!(mesh.source, mesh.target);
    assert_eq!(mesh.source[3], [0.1, 0.2]);
    assert_eq!(mesh.source[4], [0.8, 0.9]);
    for query in [[0.1, 0.2], [0.8, 0.9], [1.0, 1.0], [3.0, 4.0]] {
        close(mesh.map(query, true), query);
    }
}

#[test]
fn indexed_backmap_equals_linear_reference_on_random_edges_and_last_hits() {
    let mut mesh = synthetic_mesh(1.0);
    // Overlapping triangles deliberately require the last global hit to win.
    let overlapping = mesh.triangles[0];
    let first = mesh.source.len();
    for vertex in overlapping {
        mesh.target.push(mesh.target[vertex]);
        mesh.source
            .push([mesh.source[vertex][0] + 7.0, mesh.source[vertex][1] - 9.0]);
    }
    mesh.triangles.push([first, first + 1, first + 2]);
    mesh.target_bins = TriangleBins::new(&mesh.target, &mesh.triangles);
    let centroid = std::array::from_fn(|axis| {
        overlapping
            .iter()
            .map(|&i| mesh.target[i][axis])
            .sum::<f32>()
            / 3.0
    });
    let before_last: Vec<_> = (0..mesh.triangles.len() - 1).collect();
    let earlier = mesh.map_triangles(centroid, true, Some(&before_last));
    close(
        mesh.map(centroid, true),
        [earlier[0] + 7.0, earlier[1] - 9.0],
    );
    let mut points = Vec::new();
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|i| mesh.target[i]);
        points.extend([
            a,
            b,
            c,
            [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5],
            [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0],
            [a[0] - 1e-7 * (b[0] - a[0]), a[1] - 1e-7 * (b[1] - a[1])],
        ]);
    }
    let mut state = 0x42u32;
    for _ in 0..4000 {
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as f32 / u32::MAX as f32
        };
        points.push([sample() * 1100.0 - 30.0, sample() * 1600.0 - 30.0]);
    }
    points.extend([
        [0.0, -0.00001],
        [-0.00001, 0.0],
        [1024.0, 1536.0],
        [1024.0001, 1536.0],
    ]);
    for point in points {
        assert_eq!(
            mesh.map(point, true),
            mesh.map_triangles(point, true, None),
            "query {point:?}"
        );
    }
    for cell in &mesh.target_bins.cells {
        assert!(cell.windows(2).all(|p| p[0] < p[1]));
    }
}

#[test]
#[ignore = "explicit CPU synthetic timing; no model or GPU"]
fn benchmark_indexed_multizone_cpu() {
    use std::{hint::black_box, time::Instant};
    let (a, _) = fixture(0);
    let mut program =
        PreparedBodyProgram::prepare(&a, &LiquifyParams::default(), None).unwrap();
    let start = Instant::now();
    program.locals = (0..8)
        .map(|i| synthetic_mesh(0.25 + i as f32 * 0.05))
        .collect();
    eprintln!(
        "CPU synthetic prepare: zones=8 triangles_per_zone={} elapsed_ms={:.3}",
        program.locals[0].triangles.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
    for edge in [192, 768] {
        let height = edge;
        let width = edge * 2 / 3;
        let start = Instant::now();
        let mut checksum = 0.0_f64;
        for y in 0..height {
            for x in 0..width {
                let point = [
                    (x as f32 + 0.5) * 1024.0 / width as f32 - 0.5,
                    (y as f32 + 0.5) * 1536.0 / height as f32 - 0.5,
                ];
                let source = black_box(program.inverse_pixel_center(black_box(point)).unwrap());
                checksum += f64::from(source[0]) + f64::from(source[1]);
            }
        }
        assert!(checksum.is_finite());
        eprintln!("CPU synthetic full inverse: grid={width}x{height} zones=8 elapsed_ms={:.3} checksum={checksum:.4}",
            start.elapsed().as_secs_f64()*1000.0);
    }
}

#[test]
fn constant_and_ramp_f1_f2_are_strict_composition_with_raw_gains() {
    for ramp in [0.0, 0.05] {
        let (mut a, proxy) = fixture(1);
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            2.0,
            ramp,
        );
        feedback(&mut a, &proxy, 2.0, 0.04);
        let p = LiquifyParams {
            body_slim: 100.0,
            body_slim_inc: 50.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        let point = [100.0, 100.0];
        let after2 = [103.0, 100.0];
        close(
            program.inverse_pixel_center(point).unwrap(),
            [after2[0] + 2.0 + ramp * after2[0], 100.0],
        );
        assert!(support(&program, "bodySlimInc").applied);
        assert_eq!(
            a.body_shaping_materials[0].feedback_scopes[0]
                .key
                .source_rgb_sha256,
            rgb_sha256(&proxy)
        );
        let dense = build_dense_warp_with_report(&a, &p, None, 64).unwrap();
        let (dx, dy) = dense.field.sample_at_source(point[0], point[1]);
        close(
            [point[0] + dx, point[1] + dy],
            program.inverse_pixel_center(point).unwrap(),
        );
    }
}

#[test]
fn people_overlap_add_at_one_point_and_disjoint_people_do_not_dilute() {
    let (mut a, _) = fixture(2);
    set_field(
        &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
        2.0,
        0.04,
    );
    set_field(
        &mut a.body_shaping_materials[1].base_fields.as_mut().unwrap()[0],
        2.0,
        0.06,
    );
    let p = LiquifyParams {
        body_slim: 50.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    // Overlapping people compose via backward remap: f1(100) + f0(100 + f1(100)) = 4.0 + (1.0 + 0.02 * 104.0) = 7.08.
    close(
        program.inverse_pixel_center([100.0, 90.0]).unwrap(),
        [107.08, 90.0],
    );
    drop(program);
    // Keep true crop provenance while translating one person's real bbox out of this ROI.
    a.context.poses[1].bbox = [180.0, 20.0, 255.0, 100.0];
    let inputs = prepare_inputs(
        &vec![0; 256 * 256 * 3],
        256,
        256,
        a.context.poses[1].bbox,
        &a.context.poses[1].keypoints,
    )
    .unwrap();
    let m = &mut a.body_shaping_materials[1];
    m.source_bbox = a.context.poses[1].bbox;
    m.proxy_bbox = m.source_bbox;
    m.base_fields = Some(std::array::from_fn(|code| {
        BodyShapingFlowField::from_planar_output(
            &inputs,
            &[1, 2, 256, 256],
            &vec![5.0; 2 * 256 * 256],
            code as i64,
        )
        .unwrap()
    }));
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    close(
        program.inverse_pixel_center([30.0, 180.0]).unwrap(),
        [31.6, 180.0],
    );
}

#[test]
fn conditions_missing_routes_and_increment_gate_keep_parameters() {
    let (mut a, proxy) = fixture(1);
    for code in 0..3 {
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[code],
            (code + 1) as f32,
            0.0,
        );
    }
    feedback(&mut a, &proxy, 7.0, 0.0);
    for (pregnant, expected) in [(0.5, 1.0), (0.5001, 3.0)] {
        let p = LiquifyParams {
            body_slim: 100.0,
            pregnant_protect: pregnant,
            ..Default::default()
        };
        close(
            PreparedBodyProgram::prepare(&a, &p, None)
                .unwrap()
                .inverse_pixel_center([100.0, 100.0])
                .unwrap(),
            [100.0 + expected, 100.0],
        );
    }
    for base in [0.0, 80.0, 99.9] {
        let p = LiquifyParams {
            body_slim: base,
            body_slim_inc: 80.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert!(!support(&program, "bodySlimInc").applied);
        assert!(support(&program, "bodySlimInc")
            .reason
            .contains("base approximately 100"));
        assert_eq!(support(&program, "bodySlimInc").raw_value, 80.0);
    }
    a.body_shaping_materials[0].feedback_scopes.clear();
    let p = LiquifyParams {
        body_slim: 100.0,
        body_slim_inc: 80.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    close(
        program.inverse_pixel_center([100.0, 100.0]).unwrap(),
        [101.0, 100.0],
    );
    assert_eq!(
        support(&program, "bodySlimInc").status,
        BodySupportStatus::NotApplicable
    );
    drop(program);
    a.body_shaping_materials[0].normal_condition = None;
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    assert!(program.is_identity());
    assert!(support(&program, "bodySlim").reason.contains("route"));
}

#[test]
fn invalid_fields_and_mismatched_common_o1_are_errors() {
    let (mut a, proxy) = fixture(2);
    feedback(&mut a, &proxy, 1.0, 0.0);
    a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "e".repeat(64);
    assert!(PreparedBodyProgram::prepare(&a, &LiquifyParams::default(), None).is_err());
    let (mut a, _) = fixture(1);
    a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[7] = f32::NAN;
    assert!(build_dense_warp_with_report(
        &a,
        &LiquifyParams {
            body_slim: 100.0,
            ..Default::default()
        },
        None,
        64
    )
    .is_err());
    a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[7] = f32::MAX;
    assert!(build_dense_warp_with_report(
        &a,
        &LiquifyParams {
            body_slim: 100.0,
            ..Default::default()
        },
        None,
        64
    )
    .is_err());
}

#[test]
fn zero_ai_is_exact_identity_at_canvas_guards_and_material_forward_is_unclamped() {
    let (mut a, _) = fixture(1);
    let p = LiquifyParams {
        body_slim: 100.0,
        ..Default::default()
    };
    let zero = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    for boundary in [
        [0.0, 0.0],
        [256.0, 0.0],
        [0.0, 256.0],
        [256.0, 256.0],
        [-8.0, 128.0],
        [264.0, 128.0],
    ] {
        assert_eq!(zero.forward_before_legs(boundary).unwrap(), Some(boundary));
        let center = [boundary[0] - 0.5, boundary[1] - 0.5];
        assert_eq!(zero.inverse_pixel_center(center).unwrap(), center);
    }
    drop(zero);
    set_field(
        &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
        6.0,
        0.0,
    );
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    for boundary in [[0.0, 128.0], [-8.0, 128.0], [264.0, 128.0]] {
        let forward = program.forward_before_legs(boundary).unwrap().unwrap();
        close(forward, boundary);
        close(
            program
                .inverse_pixel_center([forward[0] - 0.5, forward[1] - 0.5])
                .unwrap(),
            [boundary[0] - 0.5, boundary[1] - 0.5],
        );
    }
    for interior in [[128.0, 128.0], [100.0, 160.0]] {
        let forward = program.forward_before_legs(interior).unwrap().unwrap();
        close(forward, [interior[0] - 6.0, interior[1]]);
        close(
            program
                .inverse_pixel_center([forward[0] - 0.5, forward[1] - 0.5])
                .unwrap(),
            [interior[0] - 0.5, interior[1] - 0.5],
        );
    }
    close(
        program.inverse_pixel_center([-6.5, 127.5]).unwrap(),
        [-6.5, 127.5],
    );
    assert_eq!(
        program
            .stage1
            .source_address(-6.5, 127.5, 256, 256)
            .unwrap(),
        (0.0, 127.5)
    );
}

#[test]
fn absent_whole_feedback_scope_keeps_f1_but_partial_scope_is_an_error() {
    let (mut a, proxy) = fixture(2);
    for m in &mut a.body_shaping_materials {
        set_field(&mut m.base_fields.as_mut().unwrap()[0], 2.0, 0.0);
    }
    feedback(&mut a, &proxy, 4.0, 0.0);
    for m in &mut a.body_shaping_materials {
        m.feedback_scopes
            .retain(|fb| fb.key.condition_codes == [2, 2]);
    }
    let p = LiquifyParams {
        body_slim: 100.0,
        body_slim_inc: 73.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    close(
        program.inverse_pixel_center([100.0, 100.0]).unwrap(),
        [104.0, 100.0],
    );
    let inc = support(&program, "bodySlimInc");
    assert_eq!(inc.status, BodySupportStatus::NotApplicable);
    assert_eq!(inc.raw_value, 73.0);
    assert!(inc.reason.contains("exact selected scope"));
    drop(program);
    a.body_shaping_materials[1].feedback_scopes.clear();
    assert!(PreparedBodyProgram::prepare(&a, &p, None)
        .err()
        .unwrap()
        .to_string()
        .contains("missing selected person"));
}

#[test]
fn finite_but_invalid_height_numbers_propagate_as_errors() {
    let (mut a, _) = fixture(1);
    a.source_width = 65_535;
    a.source_height = 65_535;
    a.body_shaping_materials.clear();
    a.context.poses[0].keypoints[5] = [1.0, 1.0, 1.0];
    a.context.poses[0].keypoints[6] = [50_000.0, 50_000.0, 1.0];
    let p = LiquifyParams {
        body_height: 73.0,
        ..Default::default()
    };
    let error = build_dense_warp_with_report(&a, &p, None, 64).unwrap_err();
    assert!(format!("{error:#}").contains("squared-sum overflow"));
    assert_eq!(p.body_height, 73.0);
}

#[test]
fn signed_body_is_not_clipped_faded_or_smoothed_and_max_edges_agree() {
    let (mut a, _) = fixture(1);
    set_field(
        &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
        80.0,
        0.0,
    );
    let mut signed_interior = [0.0f32; 2];
    for value in [-100.0, 0.0, 100.0] {
        let p = LiquifyParams {
            body_slim: value,
            ..Default::default()
        };
        let live = build_dense_warp_with_report(&a, &p, None, 64).unwrap();
        let settled = build_dense_warp_with_report(&a, &p, None, 768).unwrap();
        assert_eq!(live.field.xy, settled.field.xy);
        let (edge_dx, edge_dy) = live.field.sample_at_source(1.0, 100.0);
        let (mid_dx, mid_dy) = live.field.sample_at_source(100.0, 100.0);
        assert!(edge_dy.abs() < 1e-3 && mid_dy.abs() < 1e-3);
        if value == 0.0 {
            close([edge_dx, edge_dy], [0.0, 0.0]);
            close([mid_dx, mid_dy], [0.0, 0.0]);
        } else {
            let sign = value.signum();
            assert!(mid_dx * sign > 10.0 && mid_dx.abs() <= 0.045 * 256.0 + 1e-3, "mid_dx={mid_dx}");
            assert!(edge_dx.abs() < 0.5 && edge_dx.abs() < mid_dx.abs() * 0.1, "edge_dx={edge_dx}");
            signed_interior[usize::from(value > 0.0)] = mid_dx;
        }
    }
    assert!((signed_interior[0] + signed_interior[1]).abs() < 1e-3);
}

#[test]
fn legs_use_real_forwarded_pose_parent_zero_and_half_body_never_fake_bands() {
    let (mut a, _) = fixture(1);
    let point = [120.0, 190.0];
    for sign in [-1.0, 1.0] {
        let p = LiquifyParams {
            long_legs: sign * 60.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert!(support(&program, "longLegs").applied);
        close(
            program.inverse_pixel_center([100.0, 70.0]).unwrap(),
            [100.0, 70.0],
        );
        assert!((program.inverse_pixel_center(point).unwrap()[1] - point[1]) * sign < 0.0);
    }
    let p = LiquifyParams {
        long_legs_thigh: 100.0,
        long_legs_calf: 80.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    assert!(program.is_identity());
    assert!(support(&program, "longLegsThigh")
        .reason
        .contains("zero parent"));
    drop(program);
    for k in &mut a.context.poses[0].keypoints[13..] {
        k[2] = 0.0;
    }
    let p = LiquifyParams {
        long_legs: 100.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    assert_eq!(
        support(&program, "longLegs").status,
        BodySupportStatus::NotApplicable
    );
    close(program.inverse_pixel_center(point).unwrap(), point);
}

#[test]
fn all_local_targets_and_fixed_guards_forward_before_mesh_then_legs() {
    let (mut a, _) = fixture(1);
    let mut bank = vec![0; 256 * 256 * 68];
    for y in 55..126 {
        for x in 80..177 {
            bank[(y * 256 + x) * 68] = 255;
        }
    }
    a.local_tone_bank = Some(bank);
    let mut labels = vec![0; 256 * 256];
    for y in 108..112 {
        for x in 62..66 {
            labels[y * 256 + x] = 50;
        }
    }
    for y in 100..104 {
        for x in 0..3 {
            labels[y * 256 + x] = 60;
        }
    }
    a.body_shaping_materials[0].local_mask =
        Some(crate::body_shaping_local_v1::LocalBodyShapingMask {
            width: 256,
            height: 256,
            source_width: 256,
            source_height: 256,
            roi_origin: [0.0, 0.0],
            source_from_mask: [1.0, 1.0],
            encoded_labels: labels,
        });
    let zero_params = LiquifyParams {
        body_slim: 100.0,
        slim_waist: 20.0,
        ..Default::default()
    };
    let zero_controls = build_local_controls(&a, &zero_params, None);
    let zero = PreparedBodyProgram::prepare(&a, &zero_params, None).unwrap();
    assert!(support(&zero, "slimWaist").applied);
    for (point, actual) in zero_controls.zones[0]
        .points
        .iter()
        .chain(&zero_controls.zones[0].guards)
        .zip(&zero.locals[0].source)
    {
        assert_eq!(&point.position, actual);
    }
    drop(zero);
    set_field(
        &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
        6.0,
        0.0,
    );
    let p = LiquifyParams {
        body_slim: 100.0,
        slim_waist: 20.0,
        long_legs: 50.0,
        body_bg_protect: 0.0,
        ..Default::default()
    };
    let controls = build_local_controls(&a, &p, None);
    assert!(
        !controls.zones.is_empty(),
        "measured whole-person contour must supply local guides"
    );
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    let zone = &controls.zones[0];
    let mesh = &program.locals[0];
    assert!(
        zone.guards.iter().any(|p| p.position[0] == 0.0
            && (100.0..104.0).contains(&p.position[1])
            && !zone.canvas_anchors.contains(&p.position)),
        "edge hand points must remain material guides"
    );
    assert!(
        zone.guards
            .iter()
            .any(|p| (62.0..=66.0).contains(&p.position[0])
                && (108.0..=112.0).contains(&p.position[1])),
        "real hand guards are present"
    );
    for (i, point) in zone.points.iter().chain(&zone.guards).enumerate() {
        let canvas_anchor =
            i >= zone.points.len() && zone.canvas_anchors.contains(&point.position);
        let forward_stage1 = |pt: Point| {
            let c = program.stage1.forward([pt[0] - 0.5, pt[1] - 0.5]).unwrap().unwrap();
            [c[0] + 0.5, c[1] + 0.5]
        };
        let expected_src = if canvas_anchor {
            point.position
        } else {
            forward_stage1(point.position)
        };
        close(mesh.source[i], expected_src);
        if i < zone.points.len() && point.position[1] >= 75.0 {
            close(mesh.source[i], [point.position[0] - 6.0, point.position[1]]);
        } else if !canvas_anchor && point.position[0] == 0.0 {
            assert!((mesh.source[i][0] - point.position[0]).abs() < 0.25, "edge guard shifted: {:?}", mesh.source[i]);
        }
        let expected = point.expected_position(zone.intensity).unwrap();
        let expected_dst = if canvas_anchor {
            expected
        } else {
            forward_stage1(expected)
        };
        close(mesh.target[i], expected_dst);
        if point.point_kind == PointKind::Fixed {
            close(mesh.target[i], mesh.source[i]);
        }
    }
    let mut current = a.context.poses.clone();
    for k in &mut current[0].keypoints {
        let q = program
            .forward_before_legs([k[0] + 0.5, k[1] + 0.5])
            .unwrap()
            .unwrap();
        k[0] = q[0];
        k[1] = q[1];
    }
    let direct = prepare_long_legs(&current, &[], &p, None, [256.0, 256.0]).unwrap();
    assert_eq!(
        program.legs.as_ref().unwrap().control_lines(),
        direct.control_lines()
    );
    let q = program.inverse_pixel_center([120.0, 190.0]).unwrap();
    let mut back = direct.inverse_top_left([120.5, 190.5]).unwrap();
    for mesh in program.locals.iter().rev() {
        back = mesh.map(back, true);
    }
    close(q, [back[0] - 0.5 + 6.0, back[1] - 0.5]);
}

#[test]
fn real_height_items_all_directions_match_prepared_adapter_and_missing_items_report() {
    use super::super::body_shaping_height_items::HeightOrientation as O;
    for direction in [O::Right, O::Bottom, O::Left, O::Top] {
        let (mut a, _) = fixture(1);
        a.body_shaping_materials.clear();
        a.source_width = 1000;
        a.source_height = 1000;
        let mut pg = [[0.0; 3]; 17];
        for (i, [y, x]) in [
            (0, [100.0, 500.0]),
            (5, [200.0, 400.0]),
            (6, [200.0, 600.0]),
            (7, [300.0, 350.0]),
            (8, [300.0, 650.0]),
            (9, [400.0, 300.0]),
            (10, [400.0, 700.0]),
            (11, [500.0, 450.0]),
            (12, [500.0, 550.0]),
            (13, [650.0, 450.0]),
            (14, [650.0, 550.0]),
            (15, [850.0, 460.0]),
            (16, [850.0, 560.0]),
        ] {
            pg[i] = [y, x, 1.0];
        }
        let current = pg.map(|[y, x, s]| {
            let [y, x] = match direction {
                O::Right => [1000.0 - x, y],
                O::Bottom => [y, x],
                O::Left => [x, 1000.0 - y],
                O::Top => [1000.0 - y, 1000.0 - x],
            };
            [x, 1000.0 - y, s]
        });
        a.context.poses[0].keypoints = current.map(|[x, y, s]| [x - 0.5, y - 0.5, s]);
        let p = LiquifyParams {
            body_height: 100.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert!(
            support(&program, "bodyHeight").applied,
            "{}",
            support(&program, "bodyHeight").reason
        );
        assert_eq!(program.height.as_ref().unwrap().orientation, direction);
        let mut poses = a.context.poses.clone();
        poses[0].keypoints = current;
        let direct = prepare_height(&poses, 100.0, [1000, 1000]).unwrap();
        for point in [[200.0, 300.0], [500.0, 500.0], [800.0, 800.0]] {
            let expected = direct
                .inverse_top_left([point[0] + 0.5, point[1] + 0.5])
                .unwrap();
            close(
                program.inverse_pixel_center(point).unwrap(),
                [expected[0] - 0.5, expected[1] - 0.5],
            );
        }
    }
    let (mut a, _) = fixture(1);
    a.context.poses[0].keypoints = [[0.0; 3]; 17];
    let p = LiquifyParams {
        body_height: 100.0,
        ..Default::default()
    };
    let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
    assert_eq!(
        support(&program, "bodyHeight").status,
        BodySupportStatus::NotApplicable
    );
    assert_eq!(support(&program, "bodyHeight").raw_value, 100.0);
}

#[test]
fn shoulder_width_full_range_and_extreme_combos_never_flip_or_crash() {
    fn verify_program<'a>(
        a: &'a PhotoAnalysis,
        p: &LiquifyParams,
        label: &str,
    ) -> PreparedBodyProgram<'a> {
        let program = PreparedBodyProgram::prepare(a, p, None)
            .unwrap_or_else(|e| panic!("{label} must succeed without flip error: {e:#}"));
        for (mi, mesh) in program.locals.iter().enumerate() {
            for &[ia, ib, ic] in &mesh.triangles {
                let s_area = signed_area_f64(
                    [mesh.source[ia][0] as f64, mesh.source[ia][1] as f64],
                    [mesh.source[ib][0] as f64, mesh.source[ib][1] as f64],
                    [mesh.source[ic][0] as f64, mesh.source[ic][1] as f64],
                );
                let t_area = signed_area_f64(
                    [mesh.target[ia][0] as f64, mesh.target[ia][1] as f64],
                    [mesh.target[ib][0] as f64, mesh.target[ib][1] as f64],
                    [mesh.target[ic][0] as f64, mesh.target[ic][1] as f64],
                );
                assert!(
                    s_area != 0.0 && (t_area / s_area) > 0.04,
                    "{label} mesh {mi} triangle ({ia},{ib},{ic}) flipped or collapsed: s={s_area}, t={t_area}"
                );
            }
        }
        if p.shoulder_width.abs() > 1e-3 {
            let sw = support(&program, "shoulderWidth");
            assert!(sw.applied, "{label} shoulderWidth must apply cleanly: {}", sw.reason);
            if program.report.is_bounded("shoulderWidth") {
                assert!(sw.reason.contains("bounded/capped"), "{}", sw.reason);
            }
        }
        program
    }

    // 1. Standard figure across full [-100, +100] sweep including DSC08947 observed +84.
    let (mut base_a, _) = fixture(1);
    let mut base_bank = vec![0u8; 256 * 256 * 68];
    for y in 45..135 {
        for x in 80..177 {
            base_bank[(y * 256 + x) * 68] = 255;
        }
    }
    base_a.local_tone_bank = Some(base_bank);
    for sw in [-100.0, -50.0, 50.0, 84.0, 100.0] {
        let p = LiquifyParams {
            shoulder_width: sw,
            ..Default::default()
        };
        verify_program(&base_a, &p, &format!("base shoulderWidth={sw}"));
    }

    // 2. Narrow torso with tight upper shoulder spacing + asymmetry + bodySlim = 100 + rightShoulder.
    let (mut narrow_a, narrow_proxy) = fixture(1);
    let mut narrow_bank = vec![0u8; 256 * 256 * 68];
    for y in 46..142 {
        for x in 114..143 {
            narrow_bank[(y * 256 + x) * 68] = 255;
        }
    }
    narrow_a.local_tone_bank = Some(narrow_bank);
    narrow_a.context.poses[0].bbox = [110.0, 40.0, 146.0, 224.0];
    narrow_a.context.poses[0].keypoints[0] = [128.0, 50.0, 1.0]; // nose
    narrow_a.context.poses[0].keypoints[5] = [116.0, 62.0, 1.0]; // l_shoulder (raised)
    narrow_a.context.poses[0].keypoints[6] = [140.0, 74.0, 1.0]; // r_shoulder (lower asymmetric)
    narrow_a.context.poses[0].keypoints[7] = [94.0, 86.0, 1.0]; // l_elbow
    narrow_a.context.poses[0].keypoints[8] = [164.0, 96.0, 1.0]; // r_elbow
    narrow_a.context.poses[0].keypoints[9] = [84.0, 114.0, 1.0]; // l_wrist
    narrow_a.context.poses[0].keypoints[10] = [174.0, 122.0, 1.0]; // r_wrist
    narrow_a.context.poses[0].keypoints[11] = [118.0, 132.0, 1.0]; // l_hip
    narrow_a.context.poses[0].keypoints[12] = [138.0, 134.0, 1.0]; // r_hip
    let narrow_pose = &narrow_a.context.poses[0];
    let narrow_inputs = prepare_inputs(
        narrow_proxy.as_raw(),
        256,
        256,
        narrow_pose.bbox,
        &narrow_pose.keypoints,
    )
    .unwrap();
    narrow_a.body_shaping_materials = vec![BodyShapingPersonMaterial {
        pose_index: 0,
        source_bbox: narrow_pose.bbox,
        proxy_bbox: narrow_pose.bbox,
        normal_condition: Some(0),
        base_fields: Some(std::array::from_fn(|code| {
            BodyShapingFlowField::from_planar_output(
                &narrow_inputs,
                &[1, 2, 256, 256],
                &vec![0.0; 2 * 256 * 256],
                code as i64,
            )
            .unwrap()
        })),
        feedback_scopes: vec![],
        local_mask: None,
    }];
    set_field(
        &mut narrow_a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
        -6.4,
        0.05,
    );

    for (sw, rs, slim) in [
        (84.0, 0.0, 100.0),
        (100.0, 100.0, 100.0),
        (100.0, -100.0, 100.0),
        (-100.0, 100.0, 100.0),
        (-100.0, -100.0, 100.0),
    ] {
        let p = LiquifyParams {
            shoulder_width: sw,
            right_shoulder: rs,
            body_slim: slim,
            ..Default::default()
        };
        let program = verify_program(
            &narrow_a,
            &p,
            &format!("narrow asym sw={sw} rs={rs} slim={slim}"),
        );
        let q = program.inverse_pixel_center([128.0, 80.0]).unwrap();
        assert!(q[0].is_finite() && q[1].is_finite());
    }
}

fn signed_area_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
