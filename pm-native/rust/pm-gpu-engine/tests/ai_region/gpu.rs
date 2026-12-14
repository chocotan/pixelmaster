use crate::{
    ai_region::*,
    contracts::{bridge, descriptor, transaction},
    support::*,
};
use pm_gpu_engine::GpuContext;
use pm_render_contract::{AiDiscardReason, ElementType, TensorDirection, TensorModel};
use std::{fs, path::PathBuf};
#[test]
#[ignore = "requires local CPU AOT oracle and actual GPU; run ml/tools/verify_ai_region.sh"]
fn native_aot_preprocess_postprocess_and_stale_discard() {
    let reference =
        PathBuf::from(std::env::var_os("PM_AI_REGION_REFERENCE").expect("local AOT oracle required"));
    let dir = PathBuf::from(std::env::var_os("PM_AI_REGION_QA").expect("QA path required"));
    fs::create_dir_all(&dir).unwrap();
    let _ = fs::remove_file(dir.join("report.json"));
    let ctx = GpuContext::new().unwrap();
    eprintln!("AI region adapter {:?}", ctx.identity);
    let pass = AiRegionPass::new(&ctx.device);
    ctx.check().unwrap();
    let mut reports = Vec::new();
    let models = [
        TensorModel::Scrfd,
        TensorModel::Landmark,
        TensorModel::Pose,
        TensorModel::FaceParser,
        TensorModel::BodyParser,
        TensorModel::Lama,
    ];
    for (index, model) in models.into_iter().enumerate() {
        for (shape, [w, h]) in [[31, 19], [7, 37], [1, 1]].into_iter().enumerate() {
            let p = dir.join(format!("prepare-{index}-{shape}"));
            let t = transaction(model);
            let source = rgba(w, h, u32::from(shape == 2));
            let m = mask(w, h);
            let d = descriptor(w, h, 4, ElementType::U8);
            let plan = PreparePlan::native_aot(t.clone(), d, Sampling::Letterbox).unwrap();
            let (ow, oh) = model.aot_input_extent();
            meta(
                &p,
                index as u32,
                w,
                h,
                ow,
                oh,
                3,
                t.transform.source_from_output,
            );
            fs::write(suffix(&p, ".rgba"), &source).unwrap();
            fs::write(suffix(&p, ".mask"), &m).unwrap();
            oracle(&reference, &p, "prepare");
            let buffer = upload(&ctx, &source);
            let words: Vec<u32> = m.iter().map(|v| u32::from(*v)).collect();
            let mb = upload(&ctx, &words);
            let b = bridge();
            let ticket = b.begin(t).unwrap();
            let mut md = descriptor(w, h, 1, ElementType::U8);
            md.revision = 12;
            assert!(pass
                .prepare(
                    &ctx.device,
                    &ctx.queue,
                    &plan,
                    &buffer,
                    Some(&mb),
                    plan.resource_plan().total_bytes - 1
                )
                .is_err());
            let values = if model == TensorModel::BodyParser {
                let gpu = pass
                    .prepare(
                        &ctx.device,
                        &ctx.queue,
                        &plan,
                        &buffer,
                        None,
                        plan.resource_plan().total_bytes,
                    )
                    .unwrap();
                assert!(gpu
                    .readback(&ctx.device, &ctx.queue, plan.resource_plan().host_bytes)
                    .is_err());
                gpu.readback_aot_prototype(&ctx.device, &ctx.queue, plan.resource_plan().host_bytes)
                    .unwrap()
            } else {
                let prepared = b
                    .prepare(
                        &pass,
                        &ctx.device,
                        &ctx.queue,
                        &ticket,
                        &plan,
                        &buffer,
                        Some((&mb, md)),
                        plan.resource_plan().total_bytes,
                    )
                    .unwrap();
                assert_eq!(prepared.bundle.nchw(0).unwrap().0, [1, 3, oh, ow]);
                if model == TensorModel::Lama {
                    assert_eq!(prepared.bundle.nchw(1).unwrap().0, [1, 1, oh, ow]);
                }
                prepared.bundle.values().to_vec()
            };
            reports.push(compare_float(&p, &values, 0.000001));
            b.cancel(&ticket, AiDiscardReason::Cancelled).unwrap();
            assert!(b.check(&ticket).is_err());
            ctx.check().unwrap();
        }
    }
    for (i, model) in [
        TensorModel::Scrfd,
        TensorModel::Landmark,
        TensorModel::FaceParser,
    ]
    .into_iter()
    .enumerate()
    {
        for flip in [false, true] {
            let p = dir.join(format!("affine-{i}-{flip}"));
            let mut t = transaction(model);
            let (ow, oh) = model.input_extent();
            t.transform.output_width = ow;
            t.transform.output_height = oh;
            t.transform.source_from_output = if flip {
                [-0.08, 0.01, 32.25, 0.005, 0.06, -3.25]
            } else {
                [0.075, 0.01, -4.25, -0.005, 0.06, 1.75]
            };
            let source = rgba(31, 19, 0);
            let plan = PreparePlan::new(
                t.clone(),
                descriptor(31, 19, 4, ElementType::U8),
                Sampling::Affine,
            )
            .unwrap();
            meta(
                &p,
                [0, 1, 3][i],
                31,
                19,
                ow,
                oh,
                3,
                t.transform.source_from_output,
            );
            fs::write(suffix(&p, ".rgba"), &source).unwrap();
            fs::write(suffix(&p, ".mask"), []).unwrap();
            oracle(&reference, &p, "affine");
            let buffer = upload(&ctx, &source);
            let gpu = pass
                .prepare(
                    &ctx.device,
                    &ctx.queue,
                    &plan,
                    &buffer,
                    None,
                    plan.resource_plan().total_bytes,
                )
                .unwrap();
            let owned = gpu
                .readback(
                    &ctx.device,
                    &ctx.queue,
                    plan.resource_plan().staging_bytes + plan.resource_plan().host_bytes,
                )
                .unwrap();
            reports.push(compare_float(
                &p,
                owned.values(),
                if model == TensorModel::Landmark {
                    0.00006103515625
                } else {
                    0.000002
                },
            ));
            ctx.check().unwrap();
        }
    }
    for kind in 0..5 {
        let p = dir.join(format!("crop-{kind}"));
        let mut t = transaction(TensorModel::FaceParser);
        t.transform.source_from_output = if kind % 2 == 0 {
            [0.5, 0.125, -1.75, -0.125, 0.75, 0.25]
        } else {
            [-0.5, 0.125, 16.75, 0.125, 0.75, -2.25]
        };
        let source: Vec<f32> = (0..31 * 19 * 4)
            .map(|i| {
                if i % 4 == 3 {
                    1.0
                } else {
                    match kind {
                        0 => (i % 255) as f32 / 255.0,
                        1 => 0.18,
                        2 => (i % 512) as f32 / 100.0 - 1.0,
                        3 => {
                            if i % 19 == 0 {
                                f32::NAN
                            } else {
                                0.5
                            }
                        }
                        _ => {
                            if i % 29 == 0 {
                                f32::INFINITY
                            } else {
                                65504.0
                            }
                        }
                    }
                }
            })
            .collect();
        let plan = CropPlan::new(descriptor(31, 19, 4, ElementType::F32), &t.transform).unwrap();
        meta(&p, 3, 31, 19, 31, 19, 4, t.transform.source_from_output);
        save_f32(suffix(&p, ".linear"), &source);
        oracle(&reference, &p, "crop");
        let buffer = upload(&ctx, &source);
        assert!(pass
            .crop(
                &ctx.device,
                &ctx.queue,
                &plan,
                &buffer,
                plan.resource_plan().total_bytes - 1
            )
            .is_err());
        let gpu = pass
            .crop(
                &ctx.device,
                &ctx.queue,
                &plan,
                &buffer,
                plan.resource_plan().total_bytes,
            )
            .unwrap();
        let values = gpu
            .readback(
                &ctx.device,
                &ctx.queue,
                plan.resource_plan().staging_bytes + plan.resource_plan().host_bytes,
            )
            .unwrap();
        reports.push(compare_pixels(&p, &values, false));
        ctx.check().unwrap();
    }
    for (i, model) in [TensorModel::Scrfd, TensorModel::Landmark, TensorModel::Pose]
        .into_iter()
        .enumerate()
    {
        let p = dir.join(format!("finite-{i}"));
        let t = transaction(model);
        let values = vec![
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            65504.0,
            65505.0,
            -65504.0,
            -65505.0,
            0.5,
            -0.25,
        ];
        let tensor = OwnedTensorBundle::pack(
            &t,
            TensorDirection::Output,
            vec![TensorValues {
                slot: 0,
                shape: vec![1, 9],
                values: values.clone(),
            }],
        )
        .unwrap();
        let plan = PostprocessPlan::new(t.clone(), &tensor).unwrap();
        meta(&p, i as u32, 9, 1, 9, 1, 1, t.transform.source_from_output);
        save_f32(suffix(&p, ".tensor"), &values);
        oracle(&reference, &p, "finite");
        let artifact = pass
            .postprocess(
                &ctx.device,
                &ctx.queue,
                &plan,
                &tensor,
                None,
                None,
                plan.resource_plan().total_bytes,
            )
            .unwrap();
        let OwnedArtifactPayload::Tensor(result) = artifact.payload else {
            panic!()
        };
        reports.push(compare_float(&p, result.values(), 0.0));
        ctx.check().unwrap();
    }
    for model in [TensorModel::FaceParser, TensorModel::BodyParser] {
        for kind in 0..4 {
            let index = if model == TensorModel::FaceParser {
                3
            } else {
                4
            };
            let p = dir.join(format!("parser-{index}-{kind}"));
            let mut t = transaction(model);
            if model == TensorModel::BodyParser {
                t.transform.output_width = 47 - kind as u32 * 7;
                t.transform.output_height = 11 + kind as u32 * 9;
            }
            let (w, h) = if kind == 0 { (512, 512) } else { (31, 19) };
            let classes = if kind == 3 {
                256
            } else if model == TensorModel::BodyParser {
                29
            } else {
                22
            };
            let source = rgba(w, h, u32::from(kind == 1));
            let plane = (w * h) as usize;
            let mut values = vec![-1.0; plane * classes];
            for pixel in 0..plane {
                let cls = if kind == 1 {
                    0
                } else {
                    (pixel * 7 + kind * 3) % 22
                };
                values[cls * plane + pixel] = 3.0;
            }
            if kind == 2 {
                for c in 0..classes {
                    values[c * plane] = -1.0;
                }
                values[0] = f32::NAN;
                values[plane] = 0.0;
                values[2 * plane] = 65505.0;
            }
            if kind == 3 {
                for pixel in (0..plane).step_by(31) {
                    values[255 * plane + pixel] = 4.0;
                }
            }
            let tensor = OwnedTensorBundle::pack(
                &t,
                TensorDirection::Output,
                vec![TensorValues {
                    slot: 0,
                    shape: vec![1, classes as u32, h, w],
                    values: values.clone(),
                }],
            )
            .unwrap();
            let plan = PostprocessPlan::native_aot(t.clone(), &tensor).unwrap();
            let d = plan.output_descriptor().unwrap();
            meta(
                &p,
                index,
                w,
                h,
                d.width,
                d.height,
                classes as u32,
                t.transform.source_from_output,
            );
            fs::write(suffix(&p, ".rgba"), &source).unwrap();
            save_f32(suffix(&p, ".tensor"), &values);
            oracle(&reference, &p, "parser");
            let buffer = upload(&ctx, &source);
            let b = bridge();
            let ticket = b.begin(t).unwrap();
            let artifact = b
                .postprocess(
                    &pass,
                    &ctx.device,
                    &ctx.queue,
                    &ticket,
                    &plan,
                    &tensor,
                    Some((&buffer, descriptor(w, h, 4, ElementType::U8))),
                    None,
                    plan.resource_plan().total_bytes,
                )
                .unwrap();
            let OwnedArtifactPayload::Pixels { bytes, .. } = &artifact.payload else {
                panic!()
            };
            reports.push(compare_pixels(&p, bytes, true));
            if kind == 0 {
                b.replace_source(SourceEpoch {
                    source_id: 9,
                    source_revision: 1,
                    source_analysis_revision: 1,
                })
                .unwrap();
                assert!(b.commit(&ticket, artifact).is_err());
            } else {
                b.commit(&ticket, artifact.clone()).unwrap();
                assert!(b.commit(&ticket, artifact).is_err());
            }
            ctx.check().unwrap();
        }
    }
    for kind in 0..4 {
        let p = dir.join(format!("lama-{kind}"));
        let mut t = transaction(TensorModel::Lama);
        let [w, h] = [[31, 19], [9, 37], [1, 1], [47, 11]][kind];
        t.transform.output_width = w;
        t.transform.output_height = h;
        let source = rgba(w, h, 0);
        let mixed_mask = mask(w, h);
        let m: Vec<u8> = (0..w * h)
            .map(|i| {
                if kind == 0 {
                    0
                } else if kind == 1 {
                    255
                } else {
                    mixed_mask[i as usize]
                }
            })
            .collect();
        let values: Vec<f32> = (0..3 * 512 * 512)
            .map(|i| {
                if kind == 3 && i % 17 == 0 {
                    f32::NAN
                } else {
                    (i % 300) as f32 - 10.0
                }
            })
            .collect();
        let tensor = OwnedTensorBundle::pack(
            &t,
            TensorDirection::Output,
            vec![TensorValues {
                slot: 0,
                shape: vec![1, 3, 512, 512],
                values: values.clone(),
            }],
        )
        .unwrap();
        let plan = PostprocessPlan::new(t.clone(), &tensor).unwrap();
        meta(&p, 5, 512, 512, w, h, 3, t.transform.source_from_output);
        fs::write(suffix(&p, ".rgba"), &source).unwrap();
        fs::write(suffix(&p, ".mask"), &m).unwrap();
        save_f32(suffix(&p, ".tensor"), &values);
        oracle(&reference, &p, "lama");
        let buffer = upload(&ctx, &source);
        let words: Vec<u32> = m.iter().map(|v| u32::from(*v)).collect();
        let mb = upload(&ctx, &words);
        let mut md = descriptor(w, h, 1, ElementType::U8);
        md.revision = 12;
        let b = bridge();
        let ticket = b.begin(t).unwrap();
        let mut bad = md;
        bad.revision += 1;
        assert!(b
            .postprocess(
                &pass,
                &ctx.device,
                &ctx.queue,
                &ticket,
                &plan,
                &tensor,
                Some((&buffer, descriptor(w, h, 4, ElementType::U8))),
                Some((&mb, bad)),
                plan.resource_plan().total_bytes
            )
            .is_err());
        let artifact = b
            .postprocess(
                &pass,
                &ctx.device,
                &ctx.queue,
                &ticket,
                &plan,
                &tensor,
                Some((&buffer, descriptor(w, h, 4, ElementType::U8))),
                Some((&mb, md)),
                plan.resource_plan().total_bytes,
            )
            .unwrap();
        let OwnedArtifactPayload::Pixels { bytes, .. } = artifact.payload else {
            panic!()
        };
        reports.push(compare_pixels(&p, &bytes, false));
        ctx.check().unwrap();
    }
    assert!(reports.len() >= 20);
    fs::write(
        dir.join("report.json"),
        format!(
            "{{\"scope\":\"independent-module-native-AOT-only\",\"case_count\":{},\"cases\":[{}]}}",
            reports.len(),
            reports.join(",")
        ),
    )
    .unwrap();
}
