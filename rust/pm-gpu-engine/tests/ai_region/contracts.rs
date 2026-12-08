use crate::ai_region::*;
use pm_render_contract::{
    AiDiscardReason, AiTransaction, AiTransform, ElementType, MappingDescriptor, MappingRole,
    TensorDirection, TensorModel,
};
use std::sync::Arc;
pub fn transaction(model: TensorModel) -> AiTransaction {
    AiTransaction {
        model,
        request_id: 11,
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        tensor_revision: 9,
        ai_revision: 10,
        auxiliary_revision: 12,
        transform: AiTransform {
            identity: 14,
            output_width: 31,
            output_height: 19,
            source_from_output: [1.0, 0.0, -0.5, 0.0, 1.0, -0.5],
        },
    }
}
pub fn descriptor(w: u32, h: u32, c: u16, e: ElementType) -> MappingDescriptor {
    MappingDescriptor::tight(MappingRole::Sidecar, e, w, h, c, 7, 3).unwrap()
}
pub fn bridge() -> HostTensorBridge {
    HostTensorBridge::new(SourceEpoch {
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
    })
    .unwrap()
}
#[test]
fn owned_layout_reuses_validation_and_readonly_arc() {
    let t = transaction(TensorModel::Scrfd);
    let b = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Output,
        vec![
            TensorValues {
                slot: 0,
                shape: vec![1, 1, 1, 3],
                values: vec![1.0, 2.0, 3.0],
            },
            TensorValues {
                slot: 1,
                shape: vec![1, 1, 1, 2],
                values: vec![4.0, 5.0],
            },
        ],
    )
    .unwrap();
    assert_eq!(b.descriptor().slots[1].offset, 64);
    assert_eq!(b.nchw(0).unwrap(), ([1, 1, 1, 3], &[1.0, 2.0, 3.0][..]));
    assert_eq!(b.slot(1).unwrap().1, &[4.0, 5.0]);
    let a = b.shared_values();
    let clone = b.clone();
    assert!(Arc::ptr_eq(&a, &clone.shared_values()));
    assert!(b.slot(2).is_err());
    let mut d = b.descriptor().clone();
    d.slots[1].offset = 4;
    assert!(OwnedTensorBundle::new(&t, TensorDirection::Output, d, b.shared_values()).is_err());
    assert!(OwnedTensorBundle::new(
        &t,
        TensorDirection::Input,
        b.descriptor().clone(),
        b.shared_values()
    )
    .is_err());
    assert!(OwnedTensorBundle::pack(
        &t,
        TensorDirection::Output,
        vec![TensorValues {
            slot: 0,
            shape: vec![2],
            values: vec![1.0]
        }]
    )
    .is_err());
}
#[test]
fn cancel_supersede_source_swap_and_exact_ticket_identity() {
    let b = bridge();
    let t = transaction(TensorModel::Pose);
    let ticket = b.begin(t.clone()).unwrap();
    b.cancel(&ticket, AiDiscardReason::Cancelled).unwrap();
    assert_eq!(ticket.check(), Err(AiDiscardReason::Cancelled));
    assert!(b.begin(t.clone()).is_err());
    assert!(b.check(&ticket).is_err());
    let mut next = t.clone();
    next.request_id += 1;
    let live = b.begin(next.clone()).unwrap();
    next.request_id += 1;
    next.ai_revision += 1;
    let newer = b.begin(next.clone()).unwrap();
    assert_eq!(live.check(), Err(AiDiscardReason::Superseded));
    assert!(b.check(&live).is_err());
    assert!(b.check(&newer).is_ok());
    let other = bridge();
    assert!(other.check(&newer).is_err());
    b.replace_source(SourceEpoch {
        source_id: 8,
        source_revision: 1,
        source_analysis_revision: 1,
    })
    .unwrap();
    assert_eq!(newer.check(), Err(AiDiscardReason::SourceReplaced));
    assert!(b.begin(next.clone()).is_err());
    next.request_id += 1;
    next.source_id = 8;
    next.source_revision = 1;
    next.source_analysis_revision = 1;
    let a = b.begin(next).unwrap();
    assert!(b.check(&a).is_ok());
}
#[test]
fn plans_reject_nan_infinite_roi_layout_source_epoch_and_unsupported_models() {
    let t = transaction(TensorModel::Lama);
    let d = descriptor(31, 19, 4, ElementType::U8);
    let p = PreparePlan::new(t.clone(), d, Sampling::Letterbox).unwrap();
    assert_eq!(p.descriptor().slots.len(), 2);
    assert_eq!(p.descriptor().slots[1].shape, [1, 1, 512, 512]);
    assert_eq!(p.descriptor().slots[1].offset, 512 * 512 * 3 * 4);
    for value in [f32::NAN, f32::INFINITY, 1e38] {
        let mut bad = t.clone();
        bad.transform.source_from_output[0] = value;
        assert!(CropPlan::new(descriptor(31, 19, 4, ElementType::F32), &bad.transform).is_err());
    }
    let mut bad = t.clone();
    bad.source_revision += 1;
    assert!(PreparePlan::new(bad, d, Sampling::Letterbox).is_err());
    assert!(PreparePlan::new(
        t.clone(),
        descriptor(31, 19, 3, ElementType::U8),
        Sampling::Letterbox
    )
    .is_err());
    assert!(PreparePlan::new(
        transaction(TensorModel::RawNindBayer),
        d,
        Sampling::Letterbox
    )
    .is_err());
    assert!(PreparePlan::new(t, d, Sampling::Affine).is_err());
    let mut invalid = transaction(TensorModel::FaceParser);
    invalid.transform.output_width = 0;
    assert!(bridge().begin(invalid).is_err());
}
#[test]
fn capacity_is_bounded_without_mutating_live_work_on_failure() {
    let b = bridge();
    let mut t = transaction(TensorModel::Pose);
    let mut tickets = Vec::new();
    for _ in 0..8 {
        tickets.push(b.begin(t.clone()).unwrap());
        t.request_id += 1;
    }
    assert!(b.begin(t.clone()).is_err());
    for a in &tickets {
        b.check(a).unwrap();
    }
    b.cancel(&tickets[0], AiDiscardReason::Cancelled).unwrap();
    let last = b.begin(t).unwrap();
    b.check(&last).unwrap();
}
#[test]
fn prepared_inputs_validate_model_shape_finite_values_and_raw_channel_count() {
    let t = transaction(TensorModel::Landmark);
    let tensor = TensorValues {
        slot: 0,
        shape: vec![1, 3, 192, 192],
        values: vec![0.0; 3 * 192 * 192],
    };
    let bundle = OwnedTensorBundle::pack(&t, TensorDirection::Input, vec![tensor]).unwrap();
    let prepared = OwnedPreparedAiInput {
        transaction: t.clone(),
        bundle,
    };
    prepared.validate().unwrap();
    let mut other = prepared.clone();
    other.transaction.source_analysis_revision = 0;
    assert!(other.validate().is_err());
    let mut bad = vec![0.0; 3 * 192 * 192];
    bad[0] = f32::NAN;
    assert!(OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 192, 192],
            values: bad
        }]
    )
    .is_err());
    assert!(OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 1, 1],
            values: vec![0.0; 3]
        }]
    )
    .is_err());
    assert!(OwnedTensorBundle::pack(
        &t,
        TensorDirection::Output,
        vec![TensorValues {
            slot: 0,
            shape: vec![u32::MAX, u32::MAX],
            values: vec![0.0]
        }]
    )
    .is_err());
    let raw = transaction(TensorModel::RawNindBayer);
    let raw_bundle = OwnedTensorBundle::pack(
        &raw,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 4, 512, 512],
            values: vec![0.0; 4 * 512 * 512],
        }],
    )
    .unwrap();
    assert_eq!(raw_bundle.nchw(0).unwrap().0, [1, 4, 512, 512]);
}
#[test]
fn unordered_unique_requests_and_explicit_executor_failure() {
    struct FailingExecutor;
    impl OwnedModelExecutor for FailingExecutor {
        fn model(&self) -> TensorModel {
            TensorModel::Landmark
        }
        fn execute_owned(&mut self, _: OwnedPreparedAiInput) -> anyhow::Result<OwnedTensorBundle> {
            anyhow::bail!("control-path failure: no numerical reference or inference")
        }
    }
    let b = bridge();
    let mut t = transaction(TensorModel::Landmark);
    t.request_id = 100;
    let first = b.begin(t.clone()).unwrap();
    t.request_id = 99;
    let second = b.begin(t.clone()).unwrap();
    b.check(&first).unwrap();
    b.check(&second).unwrap();
    let bundle = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 192, 192],
            values: vec![0.0; 3 * 192 * 192],
        }],
    )
    .unwrap();
    assert!(b
        .execute(
            &second,
            &mut FailingExecutor,
            OwnedPreparedAiInput {
                transaction: t,
                bundle
            }
        )
        .is_err());
    assert_eq!(second.check(), Err(AiDiscardReason::Cancelled));
    b.check(&first).unwrap();
}
#[test]
fn body_native_shape_is_separate_from_square_aot_prototype() {
    let t = transaction(TensorModel::BodyParser);
    assert_eq!(t.model.input_extent(), (768, 1024));
    assert_eq!(t.model.aot_input_extent(), (512, 512));
    let d = descriptor(31, 19, 4, ElementType::U8);
    let native = PreparePlan::new(t.clone(), d, Sampling::Letterbox).unwrap();
    let aot = PreparePlan::native_aot(t.clone(), d, Sampling::Letterbox).unwrap();
    assert_eq!(native.descriptor().slots[0].shape, [1, 3, 1024, 768]);
    assert_eq!(aot.descriptor().slots[0].shape, [1, 3, 512, 512]);
    assert!(native.resource_plan().gpu_bytes > native.descriptor().byte_len);
    for shape in [[1, 3, 512, 512], [1, 3, 768, 1024], [1, 4, 1024, 768]] {
        let values = vec![0.0; shape.iter().product::<u32>() as usize];
        let error = OwnedTensorBundle::pack(
            &t,
            TensorDirection::Input,
            vec![TensorValues {
                slot: 0,
                shape: shape.to_vec(),
                values,
            }],
        )
        .unwrap_err();
        assert!(error.to_string().contains("NCHW contract"));
    }
    for shape in [[1, 29, 512, 512], [1, 29, 192, 256], [1, 22, 256, 192]] {
        let values = vec![0.0; shape.iter().product::<u32>() as usize];
        let output = OwnedTensorBundle::pack(
            &t,
            TensorDirection::Output,
            vec![TensorValues {
                slot: 0,
                shape: shape.to_vec(),
                values,
            }],
        )
        .unwrap();
        assert!(PostprocessPlan::new(t.clone(), &output).is_err());
        assert!(PostprocessPlan::native_aot(t.clone(), &output).is_ok());
    }
    let mut values = vec![0.0; 29 * 256 * 192];
    values[0] = f32::NAN;
    let output = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Output,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 29, 256, 192],
            values,
        }],
    )
    .unwrap();
    assert!(PostprocessPlan::new(t, &output).is_err());
}

#[test]
fn complete_shader_bundles_validate_with_naga() {
    for (name, source) in SHADER_COMPONENTS.iter().zip(shader_sources()) {
        assert!(source.lines().count() < 350, "WGSL file limit: {name}");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
