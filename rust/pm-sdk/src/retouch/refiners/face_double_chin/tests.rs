use super::*;
use crate::retouch::features::MaskMode;
use crate::retouch::registry::StageId;
use crate::AdjustParams;
use pm_ai::analyzer::PhotoAnalysis;
use rayon::{ThreadPool, ThreadPoolBuilder};
use sha2::{Digest, Sha256};
use std::{hint::black_box, sync::Arc, time::Instant};

const CASES: [&str; 8] = [
    "frontal",
    "profile_roll",
    "crop_rotate_flip_warp",
    "clothes_mouth_hands",
    "missing_landmarks",
    "nonfinite_landmarks",
    "degenerate_eye_axis",
    "offset_slot",
];

const JAW_CHAIN: [usize; 17] = [
    16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32,
];

fn fixture(name: &str) -> (Context, Roi) {
    let (source, proxy) = (320u32, 96u32);
    let slot = if name == "offset_slot" { 2 } else { 0 };
    let occluded = name == "clothes_mouth_hands";
    let mut landmarks = vec![[160.0, 100.0]; 106];
    landmarks[35] = [125.0, 90.0];
    landmarks[39] = [135.0, 90.0];
    landmarks[89] = [185.0, 90.0];
    landmarks[93] = [195.0, 90.0];
    landmarks[80] = [160.0, 120.0];
    landmarks[52] = [152.0, 140.0];
    landmarks[61] = [168.0, 140.0];
    for (k, &idx) in JAW_CHAIN.iter().enumerate() {
        let t = (k as f32 / 16.0) * 2.0 - 1.0;
        landmarks[idx] = [160.0 + t * 55.0, 158.0 - 43.0 * t * t];
    }
    if name == "profile_roll" {
        let (sin, cos) = 0.29f32.sin_cos();
        for p in &mut landmarks {
            let (x, y) = ((p[0] - 160.0) * 0.65, p[1] - 120.0);
            *p = [160.0 + x * cos - y * sin, 120.0 + x * sin + y * cos];
        }
    }
    match name {
        "missing_landmarks" => landmarks.clear(),
        "nonfinite_landmarks" => landmarks[80][0] = f32::NAN,
        "degenerate_eye_axis" => {
            for i in [35, 39, 89, 93] {
                landmarks[i] = [160.0, 90.0];
            }
        }
        _ => {}
    }
    let mut bank = vec![0; proxy as usize * proxy as usize * 68];
    for y in 0..proxy as usize {
        for x in 0..proxy as usize {
            let sx = (x as f32 + 0.5) * source as f32 / proxy as f32;
            let sy = (y as f32 + 0.5) * source as f32 / proxy as f32;
            let p = &mut bank[(y * proxy as usize + x) * 68..][..68];
            let s = slot * 17;
            if (80.0..240.0).contains(&sx) && (32.0..256.0).contains(&sy) {
                p[s] = 255;
                p[s + 2] = if x % 13 == 0 { 32 } else { 255 };
                p[s + 3] = if sy < 160.0 { 220 } else { 0 };
                p[s + 4] = if sy >= 160.0 { 220 } else { 0 };
            }
            if (72.0..100.0).contains(&sy) || (222.0..244.0).contains(&sx) {
                p[s + 5] = ((x * 17 + y * 11) % 256) as u8;
            }
            if sx > 214.0 && sy > 146.0 {
                p[((slot + 1) % 4) * 17] = 110;
            }
            if occluded {
                if sy >= 186.0 {
                    p[s + 1] = 255;
                }
                if (136.0..184.0).contains(&sx) && (132.0..148.0).contains(&sy) {
                    p[s + 8 + (x + y) % 3] = 255;
                }
                if (185.0..200.0).contains(&sx) && (150.0..162.0).contains(&sy) {
                    p[s + 14] = 255;
                }
                if (122.0..132.0).contains(&sx) {
                    p[s + 1] = if x % 2 == 0 { 1 } else { 2 };
                }
            }
        }
    }
    let face = pm_ai::Face {
        bbox: [100.0, 40.0, 220.0, 160.0],
        score: 1.0,
        kps: [
            [130.0, 90.0],
            [190.0, 90.0],
            [160.0, 120.0],
            [152.0, 140.0],
            [168.0, 140.0],
        ],
        landmarks,
        landmarks_194: None,
        visibility_142: None,
        pose_euler: None,
        skin_tone: [0.5; 3],
        person_id: Some(0),
        instance_id: None,
        regions: None,
    };
    let mut slot_faces = [-1; 4];
    slot_faces[slot] = 0;
    let mut analysis = PhotoAnalysis {
        context: pm_ai::AIContext {
            faces: vec![face],
            ..Default::default()
        },
        source_width: source,
        source_height: source,
        proxy_width: proxy,
        proxy_height: proxy,
        person_count: 1,
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        retouch_patches: vec![],
        slot_faces,
        person_previews: std::array::from_fn(|_| None),
        face_smooth_flows: vec![],
        body_shaping_materials: vec![],
    };
    if occluded {
        let mut keypoints = [[0.0; 3]; 17];
        keypoints[7] = [134.0, 204.0, 0.9];
        keypoints[9] = [151.0, 166.0, 0.9];
        keypoints[10] = [187.0, 175.0, 0.9];
        analysis.context.poses.push(pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [80.0, 40.0, 240.0, 300.0],
            score: 1.0,
            keypoints,
            face_index: Some(0),
            reliability: 1.0,
        });
    }
    let mut params = AdjustParams::default();
    if name == "crop_rotate_flip_warp" {
        params.crop.rect.x = 0.10;
        params.crop.rect.y = 0.08;
        params.crop.rect.width = 0.80;
        params.crop.rect.height = 0.84;
        params.crop.quarter_turns = 1;
        params.crop.flip_h = true;
        params.crop.straighten = 7.0;
        params.face_fluency = 80.0;
        let template = [
            [97.0, 120.5],
            [159.0, 120.5],
            [128.0, 159.0],
            [100.8, 185.0],
            [155.2, 185.0],
        ];
        let (m, rot) =
            pm_ai::face_flow::fit_similarity_2d(&analysis.context.faces[0].kps, &template).unwrap();
        let size = pm_ai::face_flow::FLOW_SIZE as usize;
        let mut flow = vec![0.0; size * size * 2];
        for y in 0..size {
            for x in 0..size {
                flow[(y * size + x) * 2] = if x < size / 2 { -18.0 } else { 4.0 };
            }
        }
        analysis.face_smooth_flows = vec![Some(pm_ai::face_flow::FaceFlowField {
            width: size as u32,
            height: size as u32,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: flow,
            subtle_xy: Vec::new(),
        })];
    }
    let analysis = Arc::new(analysis);
    let mut context = Context::new(analysis.clone(), &params, (320, 320)).unwrap();
    if name == "crop_rotate_flip_warp" {
        params.face_fluency = 0.0;
        let unwarped = Context::new(analysis, &params, (320, 320)).unwrap();
        assert!(
            (32..288).step_by(8).any(|y| (32..288).step_by(8).any(|x| {
                context.mask(x as f64, y as f64, slot, 2).to_bits()
                    != unwarped.mask(x as f64, y as f64, slot, 2).to_bits()
            })),
            "fixture must exercise a nonidentity warp"
        );
    }
    if name == "offset_slot" {
        context.origin = [11, 7];
    }
    let roi = Roi {
        rect: [64, 48, 256, 240],
        slot,
        semantic: 2,
        iris: false,
        mode: MaskMode::Standard,
    };
    (context, roi)
}

fn inputs(edge: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rgb = vec![0.0; edge * edge * 3];
    let mut delta = rgb.clone();
    let mut mask = vec![0.0; edge * edge];
    let thresholds = [
        0.0,
        0.02,
        f32::from_bits(0.02f32.to_bits() + 1),
        0.05,
        f32::from_bits(0.05f32.to_bits() + 1),
        0.25,
        1.0,
    ];
    for y in 0..edge {
        for x in 0..edge {
            let i = y * edge + x;
            mask[i] = thresholds[(x * 7 + y * 11) % thresholds.len()];
            for c in 0..3 {
                let fold = if y > edge / 2 && y < edge * 3 / 5 {
                    0.12
                } else {
                    0.0
                };
                rgb[i * 3 + c] =
                    0.72 - c as f32 * 0.09 - fold + ((x * 3 + y * 5) % 11) as f32 * 0.002;
                delta[i * 3 + c] = [0.0, -0.0, -0.03, 0.02, 0.07][(i + c) % 5];
            }
        }
    }
    (rgb, mask, delta)
}

fn assert_bits(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}] nonfinite output"
        );
        assert_eq!(a.to_bits(), e.to_bits(), "{label}[{i}]: {a} vs {e}");
    }
}

fn guarded_semantics(sem: &[f32], clothes: &[f32], mouth: &[f32], edge: usize) -> Vec<f32> {
    let mut sem = sem.to_vec();
    let clothes = dilate_blur_2d(clothes, edge, 3, 2);
    let mouth = dilate_blur_2d(mouth, edge, 3, 2);
    for i in 0..sem.len() {
        if sem[i] <= 0.0 {
            continue;
        }
        let cl_b = 1.0 - smoothstep(0.02, 0.30, clothes[i]);
        let mo_b = 1.0 - smoothstep(0.02, 0.30, mouth[i]);
        sem[i] *= cl_b * mo_b;
    }
    sem
}

fn geometry_and_hands(ctx: &RefineCtx<'_>) -> Option<(JawSubmentalGeom, Vec<HandCapsule>)> {
    let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
    let geom = JawSubmentalGeom::from_landmarks(&lm)?;
    let [l, t, r, b] = ctx.rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let ox = (l + ctx.context.origin[0]) as f64;
    let oy = (t + ctx.context.origin[1]) as f64;
    let edge_f = ctx.edge as f64;
    let hands = hand_capsules(
        ctx.context,
        ctx.roi,
        |xy| {
            let uv = ctx.context.source_to_output(xy)?;
            let gx = uv[0] * ctx.context.canvas.0 as f64;
            let gy = uv[1] * ctx.context.canvas.1 as f64;
            Some([
                ((gx - ox) * edge_f / rw) as f32,
                ((gy - oy) * edge_f / rh) as f32,
            ])
        },
        geom.jaw_w,
    );
    Some((geom, hands))
}

#[test]
fn row_preparation_and_full_refine_are_bitwise_equal_to_scalar_on_1_2_4_threads() {
    let pools: Vec<_> = [1, 2, 4]
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .into();
    for name in CASES {
        let (context, roi) = fixture(name);
        for edge in [96, 127] {
            let (input_px, mask_px, initial_delta) = inputs(edge);
            let ctx = RefineCtx {
                stage: StageId::DoubleChin,
                context: &context,
                roi,
                rect: roi.rect,
                edge,
                input_px: &input_px,
                mask_px: &mask_px,
            };
            let mut expected_sem: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; edge * edge]);
            let [s, c, m] = &mut expected_sem;
            scalar_reference::semantic_arrays(&ctx, s, c, m);
            assert!(
                s.iter().any(|&v| v > 0.0),
                "{name}: active semantic fixture"
            );
            if name == "clothes_mouth_hands" {
                assert!(c.iter().any(|&v| v > 0.005) && m.iter().any(|&v| v > 0.005));
            }
            let sem = guarded_semantics(s, c, m, edge);
            let geometry = geometry_and_hands(&ctx);
            assert_eq!(
                geometry.is_some(),
                !matches!(
                    name,
                    "missing_landmarks" | "nonfinite_landmarks" | "degenerate_eye_axis"
                ),
                "{name} geometry branch"
            );
            let mut expected_safety: [Vec<f32>; 4] =
                std::array::from_fn(|_| vec![0.0; edge * edge]);
            if let Some((geom, hands)) = &geometry {
                if name == "clothes_mouth_hands" {
                    assert_eq!(hands.len(), 2);
                    assert_ne!(hands[0].a, hands[0].b);
                    assert_eq!(hands[1].a, hands[1].b);
                    assert!((0..edge).any(|y| (0..edge).any(|x| eval_hand_keep(
                        hands,
                        x as f32 + 0.5,
                        y as f32 + 0.5
                    ) == 0.0)));
                    assert!((0..edge).any(|y| (0..edge).any(|x| {
                        let keep = eval_hand_keep(hands, x as f32 + 0.5, y as f32 + 0.5);
                        keep > 0.0 && keep < 1.0
                    })));
                }
                let [f, y, s, r] = &mut expected_safety;
                scalar_reference::safety_arrays(&ctx, &sem, geom, hands, f, y, s, r);
                for values in &expected_safety {
                    assert!(
                        values.iter().any(|&v| v > 0.0),
                        "{name}: active anatomy fixture"
                    );
                    assert!(values.contains(&0.0), "{name}: protected anatomy fixture");
                }
            }
            let mut expected_delta = initial_delta.clone();
            let expected_yy =
                pools[0].install(|| scalar_reference::refine(&ctx, &mut expected_delta));
            for pool in &pools {
                let label = format!("{name}/{edge}/threads={}", pool.current_num_threads());
                pool.install(|| {
                    let mut actual_sem: [Vec<f32>; 3] =
                        std::array::from_fn(|_| vec![0.0; edge * edge]);
                    let [s, c, m] = &mut actual_sem;
                    prepare_submental_semantics(&ctx, s, c, m);
                    for (a, e) in actual_sem.iter().zip(&expected_sem) {
                        assert_bits(a, e, &label);
                    }
                    if let Some((geom, hands)) = &geometry {
                        let mut actual: [Vec<f32>; 4] =
                            std::array::from_fn(|_| vec![0.0; edge * edge]);
                        let [f, y, s, r] = &mut actual;
                        prepare_submental_safety(&ctx, &sem, geom, hands, f, y, s, r);
                        for (a, e) in actual.iter().zip(&expected_safety) {
                            assert_bits(a, e, &label);
                        }
                    }
                    let mut actual_delta = initial_delta.clone();
                    let actual_yy = DoubleChinRefiner.refine(&ctx, &mut actual_delta);
                    assert_bits(&actual_delta, &expected_delta, &label);
                    assert_eq!(actual_yy.is_some(), expected_yy.is_some(), "{label}");
                    if let (Some(a), Some(e)) = (actual_yy, &expected_yy) {
                        assert_bits(&a, e, &label);
                    }
                });
            }
        }
    }
}

#[test]
fn row_preparation_preserves_empty_small_and_threshold_branches() {
    let (context, roi) = fixture("frontal");
    let (input, mask, _) = inputs(96);
    let base = RefineCtx {
        stage: StageId::DoubleChin,
        context: &context,
        roi,
        rect: roi.rect,
        edge: 96,
        input_px: &input,
        mask_px: &mask,
    };
    let (geom, _) = geometry_and_hands(&base).unwrap();
    let pools: Vec<ThreadPool> = [1, 2, 4]
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .into();
    for edge in [0, 1, 7, 31] {
        let (input, mask, _) = inputs(edge);
        let ctx = RefineCtx {
            edge,
            input_px: &input,
            mask_px: &mask,
            rect: [64, 48, 64, 48],
            ..base
        };
        let mut sem: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; edge * edge]);
        let [s, c, m] = &mut sem;
        scalar_reference::semantic_arrays(&ctx, s, c, m);
        let keeps: Vec<_> = (0..edge * edge)
            .map(|i| [0.0, 1e-4, f32::from_bits(1e-4f32.to_bits() + 1), 0.5, 1.0][i % 5])
            .collect();
        let mut expected: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; edge * edge]);
        let [f, y, s, r] = &mut expected;
        scalar_reference::safety_arrays(&ctx, &keeps, &geom, &[], f, y, s, r);
        for pool in &pools {
            pool.install(|| {
                let mut actual: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; edge * edge]);
                let [s, c, m] = &mut actual;
                prepare_submental_semantics(&ctx, s, c, m);
                for (a, e) in actual.iter().zip(&sem) {
                    assert_bits(a, e, "small semantics");
                }
                let mut actual: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; edge * edge]);
                let [f, y, s, r] = &mut actual;
                prepare_submental_safety(&ctx, &keeps, &geom, &[], f, y, s, r);
                for (a, e) in actual.iter().zip(&expected) {
                    assert_bits(a, e, "threshold anatomy");
                }
            });
        }
    }
}

fn output_hash(arrays: &[Vec<f32>]) -> String {
    let mut digest = Sha256::new();
    for values in arrays {
        for value in values {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn paired_samples(mut scalar: impl FnMut(), mut parallel: impl FnMut()) -> (Vec<f64>, Vec<f64>) {
    for _ in 0..2 {
        scalar();
        parallel();
    }
    let (mut old, mut new) = (Vec::new(), Vec::new());
    let timed = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        start.elapsed().as_secs_f64() * 1000.0
    };
    for i in 0..7 {
        if i % 2 == 0 {
            old.push(timed(&mut scalar));
            new.push(timed(&mut parallel));
        } else {
            new.push(timed(&mut parallel));
            old.push(timed(&mut scalar));
        }
    }
    (old, new)
}

fn measurement(
    kernel: &str,
    case: &str,
    edge: usize,
    threads: usize,
    old: Vec<f64>,
    new: Vec<f64>,
    hash: String,
) -> serde_json::Value {
    let median = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (old_median, new_median) = (median(&old), median(&new));
    eprintln!("{kernel} {case} {edge}x{edge} threads={threads}: scalar={old_median:.3}ms parallel={new_median:.3}ms speedup={:.2}", old_median / new_median);
    serde_json::json!({ "kernel": kernel, "case": case, "shape": [edge, edge], "threads": threads, "scalar_ms": old, "parallel_ms": new, "scalar_median_ms": old_median, "parallel_median_ms": new_median, "speedup": old_median / new_median, "f32_bits_sha256_le": hash, "bitwise_equal": true })
}

#[test]
#[ignore = "manual small CPU-only probe; writes measured timings under ml/qa"]
fn cpu_preparation_probe() {
    let mut measurements = Vec::new();
    for name in ["frontal", "clothes_mouth_hands", "crop_rotate_flip_warp"] {
        let (context, roi) = fixture(name);
        for edge in [256, 512] {
            let (input, mask, _) = inputs(edge);
            let ctx = RefineCtx {
                stage: StageId::DoubleChin,
                context: &context,
                roi,
                rect: roi.rect,
                edge,
                input_px: &input,
                mask_px: &mask,
            };
            let (geom, hands) = geometry_and_hands(&ctx).unwrap();
            for threads in [1, 2, 4] {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let mut old: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; edge * edge]);
                    let mut new = old.clone();
                    let [os, oc, om] = &mut old;
                    let [ns, nc, nm] = &mut new;
                    let (old_ms, new_ms) = paired_samples(
                        || {
                            scalar_reference::semantic_arrays(black_box(&ctx), os, oc, om);
                            black_box((&*os, &*oc, &*om));
                        },
                        || {
                            prepare_submental_semantics(black_box(&ctx), ns, nc, nm);
                            black_box((&*ns, &*nc, &*nm));
                        },
                    );
                    for (a, e) in new.iter().zip(&old) {
                        assert_bits(a, e, name);
                    }
                    measurements.push(measurement(
                        "semantic_arrays",
                        name,
                        edge,
                        threads,
                        old_ms,
                        new_ms,
                        output_hash(&new),
                    ));
                    let sem = guarded_semantics(&old[0], &old[1], &old[2], edge);
                    let mut old: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; edge * edge]);
                    let mut new = old.clone();
                    let [of, oy, os, or] = &mut old;
                    let [nf, ny, ns, nr] = &mut new;
                    let (old_ms, new_ms) = paired_samples(
                        || {
                            scalar_reference::safety_arrays(
                                black_box(&ctx),
                                &sem,
                                &geom,
                                &hands,
                                of,
                                oy,
                                os,
                                or,
                            );
                            black_box((&*of, &*oy, &*os, &*or));
                        },
                        || {
                            prepare_submental_safety(
                                black_box(&ctx),
                                &sem,
                                &geom,
                                &hands,
                                nf,
                                ny,
                                ns,
                                nr,
                            );
                            black_box((&*nf, &*ny, &*ns, &*nr));
                        },
                    );
                    for (a, e) in new.iter().zip(&old) {
                        assert_bits(a, e, name);
                    }
                    measurements.push(measurement(
                        "anatomical_safety_arrays",
                        name,
                        edge,
                        threads,
                        old_ms,
                        new_ms,
                        output_hash(&new),
                    ));
                });
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/double_chin_rows");
    std::fs::create_dir_all(&root).unwrap();
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix("model name\t: "))
        .unwrap_or("unknown")
        .to_owned();
    let compiler = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .unwrap();
    let report = serde_json::json!({
        "scope": "Two DoubleChinRefiner preparation loops only; excludes blur, allocation, model, GPU, GUI and full slider latency",
        "debug_assertions": cfg!(debug_assertions), "wgpu_backend_compiled": cfg!(feature = "wgpu-backend"),
        "cpu": cpu, "logical_cpus": std::thread::available_parallelism().unwrap().get(),
        "compiler": String::from_utf8_lossy(&compiler.stdout).trim(),
        "unix_seconds": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
        "warmups_per_implementation": 2, "samples_per_implementation": 7,
        "measurement": "Instant inside a prebuilt Rayon pool; alternating scalar/parallel order; preallocated outputs; hashes and equality checks outside timed spans",
        "source_sha256": format!("{:x}", Sha256::digest(include_str!("../face_double_chin.rs").as_bytes())),
        "scalar_reference_sha256": format!("{:x}", Sha256::digest(include_str!("scalar_reference.rs").as_bytes())),
        "measurements": measurements,
    });
    let path = root.join(if cfg!(debug_assertions) {
        "cpu_probe_debug.json"
    } else {
        "cpu_probe_release.json"
    });
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    eprintln!("CPU preparation probe: {}", path.display());
}
