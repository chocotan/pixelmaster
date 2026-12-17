use super::testing::{prepared, session, transaction};
use super::*;

#[test]
fn checked_output_dimensions_reject_overflow_zero_scalar_and_rank_mismatch() {
    let t = transaction(TensorModel::Landmark);
    for shape in [
        vec![-1],
        vec![i64::MAX],
        vec![u32::MAX as i64 + 1],
        vec![0],
        vec![],
        vec![1; 9],
    ] {
        assert!(checked_shape(&t, 0, &shape, 1).is_err(), "{shape:?}");
    }
    assert!(checked_shape(&t, 0, &[1, 3, 192, 192], 1).is_err());
    assert_eq!(
        checked_shape(&t, 0, &[1, 3, 192, 192], 3 * 192 * 192).unwrap(),
        [1, 3, 192, 192]
    );
}
#[test]
#[ignore = "real ORT fixtures; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_invalid_outputs_and_input_metadata() -> Result<()> {
    for (name, model, message) in [
        ("raw-bad-shape", TensorModel::RawNindBayer, "camera RGB"),
        ("raw-nonfinite", TensorModel::RawNindBayer, "non-finite"),
        ("bad-output-type", TensorModel::Landmark, "output tensor"),
        ("scalar-output", TensorModel::Landmark, "rank"),
        ("too-many-outputs", TensorModel::Landmark, "slot count"),
        ("wrong-session-input", TensorModel::Landmark, "run"),
    ] {
        let error = execute_session(&mut session(name)?, model, prepared(model)?).unwrap_err();
        ensure!(format!("{error:#}").contains(message), "{name}: {error:#}");
    }
    let mut s = session("Landmark")?;
    let input = prepared(TensorModel::Landmark)?;
    assert!(execute_session(&mut s, TensorModel::Pose, input.clone()).is_err());
    let mut changed = input.clone();
    changed.transaction.source_revision += 1;
    assert!(execute_session(&mut s, TensorModel::Landmark, changed).is_err());
    let mut changed = input.clone();
    changed.transaction.request_id += 1;
    assert!(execute_session(&mut s, TensorModel::Landmark, changed).is_err());
    let mut changed = input.clone();
    changed.transaction.source_analysis_revision = 0;
    assert!(execute_session(&mut s, TensorModel::Landmark, changed).is_err());
    let mut changed = input.clone();
    changed.transaction.transform.source_from_output[0] = f32::NAN;
    assert!(execute_session(&mut s, TensorModel::Landmark, changed).is_err());
    let output_bundle = OwnedTensorBundle::pack(
        &input.transaction,
        TensorDirection::Output,
        vec![TensorValues {
            slot: 0,
            shape: vec![1],
            values: vec![f32::NAN],
        }],
    )?;
    let changed = OwnedPreparedAiInput {
        transaction: input.transaction,
        bundle: output_bundle,
    };
    assert!(execute_session(&mut s, TensorModel::Landmark, changed).is_err());
    Ok(())
}
#[test]
#[ignore = "real ORT fixtures; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_invalid_outputs_and_input_metadata_discards_after_run() -> Result<()> {
    use pm_gpu_engine::aux::ai_region::{AiTicket, HostTensorBridge, SourceEpoch};
    use pm_render_contract::AiDiscardReason;
    struct InvalidateAfterRun<'a> {
        session: Session,
        bridge: &'a HostTensorBridge,
        ticket: AiTicket,
        replace: bool,
    }
    impl OwnedModelExecutor for InvalidateAfterRun<'_> {
        fn model(&self) -> TensorModel {
            TensorModel::Landmark
        }
        fn execute_owned(&mut self, input: OwnedPreparedAiInput) -> Result<OwnedTensorBundle> {
            let output = execute_session(&mut self.session, TensorModel::Landmark, input)?;
            if self.replace {
                self.bridge.replace_source(SourceEpoch {
                    source_id: 8,
                    source_revision: 1,
                    source_analysis_revision: 1,
                })?;
            } else {
                self.bridge
                    .cancel(&self.ticket, AiDiscardReason::Cancelled)?;
            }
            Ok(output)
        }
    }
    for replace in [false, true] {
        let input = prepared(TensorModel::Landmark)?;
        let bridge = HostTensorBridge::new(SourceEpoch {
            source_id: 7,
            source_revision: 3,
            source_analysis_revision: 5,
        })?;
        let ticket = bridge.begin(input.transaction.clone())?;
        let mut executor = InvalidateAfterRun {
            session: session("Landmark")?,
            bridge: &bridge,
            ticket: ticket.clone(),
            replace,
        };
        assert!(bridge.execute(&ticket, &mut executor, input).is_err());
        assert_eq!(
            ticket.check(),
            Err(if replace {
                AiDiscardReason::SourceReplaced
            } else {
                AiDiscardReason::Cancelled
            })
        );
    }
    Ok(())
}
#[test]
fn raw_and_lama_owned_inputs_cannot_forge_shapes_missing_slots_or_nonfinite_values() {
    for model in [
        TensorModel::RawNindBayer,
        TensorModel::Lama,
        TensorModel::Landmark,
    ] {
        let t = transaction(model);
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
    }
    let t = transaction(TensorModel::Landmark);
    let mut values = vec![0.0; 3 * 192 * 192];
    values[0] = f32::NAN;
    assert!(OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 192, 192],
            values
        }]
    )
    .is_err());
}
