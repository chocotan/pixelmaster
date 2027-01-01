use crate::{
    ai_region::*,
    contracts::{bridge, descriptor, transaction},
    support::*,
};
use pm_gpu_engine::GpuContext;
use pm_render_contract::{AiDiscardReason, ElementType, TensorDirection, TensorModel};

#[test]
#[ignore = "requires an actual GPU"]
fn preprocess_postprocess_and_stale_discard() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("AI region adapter {:?}", ctx.identity);
    let pass = AiRegionPass::new(&ctx.device);
    ctx.check().unwrap();
    let models = [
        TensorModel::Scrfd,
        TensorModel::Landmark,
        TensorModel::Pose,
        TensorModel::FaceParser,
        TensorModel::BodyParser,
        TensorModel::Lama,
    ];
    for model in models {
        for (shape, [w, h]) in [[31, 19], [7, 37], [1, 1]].into_iter().enumerate() {
            let t = transaction(model);
            let source = rgba(w, h, u32::from(shape == 2));
            let m = mask(w, h);
            let d = descriptor(w, h, 4, ElementType::U8);
            let plan = PreparePlan::new(t.clone(), d, Sampling::Letterbox).unwrap();
            let (ow, oh) = model.input_extent();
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
            b.cancel(&ticket, AiDiscardReason::Cancelled).unwrap();
            assert!(b.check(&ticket).is_err());
            ctx.check().unwrap();
        }
    }
    for model in [
        TensorModel::Scrfd,
        TensorModel::Landmark,
        TensorModel::FaceParser,
    ] {
        for flip in [false, true] {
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
            gpu.readback(
                &ctx.device,
                &ctx.queue,
                plan.resource_plan().staging_bytes + plan.resource_plan().host_bytes,
            )
            .unwrap();
            ctx.check().unwrap();
        }
    }
    for kind in 0..5 {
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
        gpu.readback(
            &ctx.device,
            &ctx.queue,
            plan.resource_plan().staging_bytes + plan.resource_plan().host_bytes,
        )
        .unwrap();
        ctx.check().unwrap();
    }
    for model in [TensorModel::Scrfd, TensorModel::Landmark, TensorModel::Pose] {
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
                values,
            }],
        )
        .unwrap();
        let plan = PostprocessPlan::new(t.clone(), &tensor).unwrap();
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
        let OwnedArtifactPayload::Tensor(_) = artifact.payload else {
            panic!()
        };
        ctx.check().unwrap();
    }
    for model in [TensorModel::FaceParser, TensorModel::BodyParser] {
        for kind in 0..2 {
            let mut t = transaction(model);
            if model == TensorModel::BodyParser {
                t.transform.output_width = 47 - kind as u32 * 7;
                t.transform.output_height = 11 + kind as u32 * 9;
            }
            let (w, h, classes) = if model == TensorModel::BodyParser {
                (384, 512, 29)
            } else if kind == 0 {
                (512, 512, 22)
            } else {
                (31, 19, 22)
            };
            let (ow, oh) = (t.transform.output_width, t.transform.output_height);
            let source = rgba(ow, oh, u32::from(kind == 1));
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
            let tensor = OwnedTensorBundle::pack(
                &t,
                TensorDirection::Output,
                vec![TensorValues {
                    slot: 0,
                    shape: vec![1, classes as u32, h, w],
                    values,
                }],
            )
            .unwrap();
            let plan = PostprocessPlan::new(t.clone(), &tensor).unwrap();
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
                    Some((&buffer, descriptor(ow, oh, 4, ElementType::U8))),
                    None,
                    plan.resource_plan().total_bytes,
                )
                .unwrap();
            let OwnedArtifactPayload::Pixels { .. } = &artifact.payload else {
                panic!()
            };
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
                values,
            }],
        )
        .unwrap();
        let plan = PostprocessPlan::new(t.clone(), &tensor).unwrap();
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
        let OwnedArtifactPayload::Pixels { .. } = artifact.payload else {
            panic!()
        };
        ctx.check().unwrap();
    }
}
