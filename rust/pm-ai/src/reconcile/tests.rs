    use super::*;

    struct SequenceGenerator {
        ids: Vec<InstanceId>,
        index: usize,
    }

    impl SequenceGenerator {
        fn new(values: &[u8]) -> Self {
            Self {
                ids: values
                    .iter()
                    .map(|value| InstanceId::from_bytes([*value; 16]).unwrap())
                    .collect(),
                index: 0,
            }
        }
    }

    impl IdGenerator for SequenceGenerator {
        fn next_id(&mut self) -> Result<InstanceId, String> {
            let id = self.ids.get(self.index).copied().ok_or("exhausted")?;
            self.index += 1;
            Ok(id)
        }
    }

    fn face(x: f32) -> Face {
        Face {
            bbox: [x, 10.0, x + 40.0, 50.0],
            score: 0.9,
            kps: [
                [x + 10.0, 20.0],
                [x + 30.0, 20.0],
                [x + 20.0, 30.0],
                [x + 13.0, 40.0],
                [x + 27.0, 40.0],
            ],
            landmarks: (0..106)
                .map(|index| [x + 5.0 + index as f32 * 0.2, 25.0])
                .collect(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.5; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn pose(x: f32, reliability: f32, face_index: Option<usize>) -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for (index, point) in keypoints.iter_mut().enumerate() {
            *point = [x + 20.0, 10.0 + index as f32 * 3.0, reliability];
        }
        PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [x, 0.0, x + 50.0, 100.0],
            score: 0.9,
            keypoints,
            face_index,
            reliability,
        }
    }

    fn context(xs: &[f32]) -> AIContext {
        AIContext {
            faces: xs.iter().map(|x| face(*x)).collect(),
            poses: xs
                .iter()
                .enumerate()
                .map(|(index, x)| pose(*x, 0.95, Some(index)))
                .collect(),
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        }
    }

    fn reconcile(
        previous: Option<&AIContext>,
        next: &mut AIContext,
        ids: &[u8],
    ) -> AssignmentReport {
        let mut generator = SequenceGenerator::new(ids);
        reconcile_ledger(
            previous.and_then(|value| value.source_key.as_deref()),
            previous.map_or(&[], |value| value.identity_ledger.as_slice()),
            next,
            "source-a",
            &mut generator,
        )
        .unwrap()
    }

    fn active_ids(context: &AIContext) -> Vec<InstanceId> {
        context
            .faces
            .iter()
            .map(|face| face.instance_id.unwrap())
            .collect()
    }

    fn id(value: u8) -> InstanceId {
        InstanceId::from_bytes([value; 16]).unwrap()
    }

    fn face_pose_observation(face_x: f32, pose_x: f32) -> IdentityObservation {
        let face = face(face_x);
        let pose = pose(pose_x, 0.95, None);
        entity(Some(0), Some(0), Some(&face), Some(&pose)).observation
    }

    fn snapshot(context: &AIContext) -> serde_json::Value {
        serde_json::to_value(context).unwrap()
    }

    fn seed_stale_identity_state(context: &mut AIContext) {
        for face in &mut context.faces {
            face.instance_id = Some(id(90));
        }
        for pose in &mut context.poses {
            pose.instance_id = Some(id(91));
        }
        context.source_key = Some("stale-source".into());
        context.identity_ledger = vec![IdentityRecord {
            id: id(92),
            state: InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            },
            observation: face_pose_observation(900.0, 900.0),
        }];
    }

    #[test]
    fn reversed_detector_order_inherits_by_geometry() {
        let mut previous = context(&[0.0, 100.0]);
        reconcile(None, &mut previous, &[1, 2]);
        let expected = active_ids(&previous);
        let mut next = context(&[100.0, 0.0]);
        let report = reconcile(Some(&previous), &mut next, &[3, 4]);
        assert_eq!(active_ids(&next), vec![expected[1], expected[0]]);
        assert_eq!(report.reused.len(), 2);
        assert!(report.created.is_empty());
    }

    #[test]
    fn delete_middle_and_add_or_disappear_touch_only_corresponding_ids() {
        let mut previous = context(&[0.0, 100.0, 200.0]);
        reconcile(None, &mut previous, &[1, 2, 3]);
        let old = active_ids(&previous);
        let mut next = context(&[0.0, 200.0, 300.0]);
        let report = reconcile(Some(&previous), &mut next, &[4, 5]);
        assert_eq!(
            active_ids(&next)[..2],
            old[..1]
                .iter()
                .chain(old[2..].iter())
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(report.created.len(), 1);
        assert_eq!(report.retired, vec![old[1]]);
    }

    #[test]
    fn source_boundary_and_retired_records_never_inherit() {
        let mut previous = context(&[0.0]);
        reconcile(None, &mut previous, &[1]);
        let old = active_ids(&previous)[0];
        previous.identity_ledger[0].state = InstanceState::Retired {
            reason: InstanceRetirementReason::UserDeleted,
        };
        let mut next = context(&[0.0]);
        let report = reconcile(Some(&previous), &mut next, &[2]);
        assert_ne!(active_ids(&next)[0], old);
        assert_eq!(report.created.len(), 1);
        assert!(next.identity_ledger.iter().any(|record| {
            record.id == old
                && record.state
                    == InstanceState::Retired {
                        reason: InstanceRetirementReason::UserDeleted,
                    }
        }));

        previous.source_key = Some("different".into());
        let mut other = context(&[0.0]);
        let report = reconcile(Some(&previous), &mut other, &[3]);
        assert_eq!(report.created.len(), 1);
        assert!(report.reused.is_empty());
    }

    #[test]
    fn near_tied_similar_people_are_new_instead_of_cross_inherited() {
        let id1 = InstanceId::from_bytes([1; 16]).unwrap();
        let id2 = InstanceId::from_bytes([2; 16]).unwrap();
        let observation = entity(Some(0), None, Some(&face(20.0)), None).observation;
        let previous = vec![
            IdentityRecord {
                id: id1,
                state: InstanceState::Active,
                observation: observation.clone(),
            },
            IdentityRecord {
                id: id2,
                state: InstanceState::Active,
                observation,
            },
        ];
        let mut next = context(&[20.0, 20.0]);
        next.poses.clear();
        let mut generator = SequenceGenerator::new(&[3, 4]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous,
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(report.ambiguous.len(), 2);
        assert_eq!(report.created.len(), 2);
        assert_eq!(report.retired.len(), 2);
    }

    #[test]
    fn pose_only_has_strict_reliability_and_iou_gate() {
        let old_id = InstanceId::from_bytes([1; 16]).unwrap();
        let old_pose = pose(0.0, 0.90, None);
        let previous = vec![IdentityRecord {
            id: old_id,
            state: InstanceState::Active,
            observation: entity(None, Some(0), None, Some(&old_pose)).observation,
        }];
        for (x, reliability, should_reuse) in
            [(2.0, 0.90, true), (2.0, 0.84, false), (20.0, 0.90, false)]
        {
            let mut next = AIContext {
                faces: vec![],
                poses: vec![pose(x, reliability, None)],
                model: "fixture".into(),
                source_key: None,
                identity_ledger: vec![],
            };
            let mut generator = SequenceGenerator::new(&[2]);
            let report = reconcile_ledger(
                Some("source-a"),
                &previous,
                &mut next,
                "source-a",
                &mut generator,
            )
            .unwrap();
            assert_eq!(!report.reused.is_empty(), should_reuse);
        }
    }

    #[test]
    fn nan_and_degenerate_observations_have_no_edge() {
        let id = InstanceId::from_bytes([1; 16]).unwrap();
        let mut bad = face(0.0);
        bad.bbox[2] = bad.bbox[0];
        bad.kps[0][0] = f32::NAN;
        let previous = vec![IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity(Some(0), None, Some(&bad), None).observation,
        }];
        let mut next = context(&[0.0]);
        next.poses.clear();
        let mut generator = SequenceGenerator::new(&[2]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous,
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut bad_landmarks = face(0.0);
        bad_landmarks.landmarks[10][1] = f32::INFINITY;
        let valid = face(0.0);
        assert!(edge_cost(
            &entity(Some(0), None, Some(&bad_landmarks), None).observation,
            &entity(Some(0), None, Some(&valid), None).observation,
        )
        .is_none());
    }

    #[test]
    fn modality_mismatch_nonfinite_pose_and_duplicate_ledger_are_rejected() {
        let id = InstanceId::from_bytes([1; 16]).unwrap();
        let old_pose = pose(0.0, 0.95, None);
        let record = IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity(None, Some(0), None, Some(&old_pose)).observation,
        };
        let mut face_only = context(&[0.0]);
        face_only.poses.clear();
        let mut generator = SequenceGenerator::new(&[2]);
        let report = reconcile_ledger(
            Some("source-a"),
            std::slice::from_ref(&record),
            &mut face_only,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut bad_pose = pose(0.0, 0.95, None);
        bad_pose.keypoints[3][0] = f32::NAN;
        let mut next = AIContext {
            faces: vec![],
            poses: vec![bad_pose],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            std::slice::from_ref(&record),
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut duplicate_next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[4]);
        assert_eq!(
            reconcile_ledger(
                Some("source-a"),
                &[record.clone(), record],
                &mut duplicate_next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::DuplicateLedgerId(id))
        );
    }

    #[test]
    fn eight_by_eight_exact_assignment_is_bounded_and_order_invariant() {
        let xs = (0..8).map(|index| index as f32 * 80.0).collect::<Vec<_>>();
        let mut previous = context(&xs);
        reconcile(None, &mut previous, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let expected = active_ids(&previous);
        let mut reversed = xs.clone();
        reversed.reverse();
        let mut next = context(&reversed);
        let report = reconcile(Some(&previous), &mut next, &[9]);
        assert_eq!(report.reused.len(), 8);
        assert_eq!(
            active_ids(&next),
            expected.into_iter().rev().collect::<Vec<_>>()
        );
    }

    #[test]
    fn id_collision_retries_and_exhaustion_is_explicit() {
        let mut previous = context(&[0.0]);
        reconcile(None, &mut previous, &[1]);
        let mut next = context(&[200.0]);
        let mut retry = SequenceGenerator::new(&[1, 2]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous.identity_ledger,
            &mut next,
            "source-a",
            &mut retry,
        )
        .unwrap();
        assert_eq!(
            report.created,
            vec![InstanceId::from_bytes([2; 16]).unwrap()]
        );

        struct Collision(InstanceId);
        impl IdGenerator for Collision {
            fn next_id(&mut self) -> Result<InstanceId, String> {
                Ok(self.0)
            }
        }
        let mut collision = Collision(InstanceId::from_bytes([1; 16]).unwrap());
        let mut next = context(&[200.0]);
        assert_eq!(
            reconcile_ledger(
                Some("source-a"),
                &previous.identity_ledger,
                &mut next,
                "source-a",
                &mut collision
            ),
            Err(ReconcileError::IdCollisionExhausted)
        );
    }

    #[test]
    fn point_distance_is_rms_euclidean_not_mean_euclidean() {
        let left = [[0.0; 2]; 5];
        let mut right = left;
        right[0] = [3.0, 4.0];

        let distance = point_rms_distance(&left, &right).unwrap();
        assert!((distance - 5.0_f64.sqrt()).abs() < 1e-12, "{distance}");
        assert!((distance - 1.0).abs() > 1.0);
    }

    #[test]
    fn dense_distance_trims_squared_distances_before_rms() {
        let left = vec![[0.0, 0.0]; 10];
        let mut right = vec![[1.0, 0.0]; 10];
        right[8] = [3.0, 0.0];
        right[9] = [100.0, 0.0];

        let distance = trimmed_squared_rms_distance(&left, &right).unwrap();
        let expected = (17.0_f64 / 9.0).sqrt();
        assert!((distance - expected).abs() < 1e-12, "{distance}");
        assert!((distance - 11.0 / 9.0).abs() > 0.1);

        let dense = vec![[0.0, 0.0]; 100];
        assert_eq!(dense_landmark_rms_distance(&dense, &dense), Some(0.0));
        assert_eq!(dense_landmark_rms_distance(&dense, &dense[..99]), None);
        let mut invalid_dense = dense.clone();
        invalid_dense[0][0] = f32::NAN;
        assert_eq!(dense_landmark_rms_distance(&dense, &invalid_dense), None);
    }

    #[test]
    fn face_cost_uses_distinct_dense_and_no_dense_formulas() {
        let with_dense = face_cost(0.50, 0.09, Some(0.03));
        let without_dense = face_cost(0.50, 0.09, None);
        assert!((with_dense - 0.425).abs() < 1e-12, "{with_dense}");
        assert!((without_dense - 0.50).abs() < 1e-12, "{without_dense}");

        let missing_dense_audit_cost = face_cost(0.25, 0.0, None);
        assert!((missing_dense_audit_cost - 0.45).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(missing_dense_audit_cost), None);
    }

    #[test]
    fn face_geometry_gates_and_missing_dense_audit_case_are_enforced() {
        let old_face = face(0.0);
        let old = entity(Some(0), None, Some(&old_face), None).observation;

        let mut missing_dense = old_face.clone();
        missing_dense.bbox = [24.0, 10.0, 64.0, 50.0];
        missing_dense.kps = old_face.kps;
        missing_dense.landmarks.clear();
        assert_eq!(bbox_iou(old_face.bbox, missing_dense.bbox), Some(0.25));
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&missing_dense), None).observation
        )
        .is_none());

        let mut d5_boundary = old_face.clone();
        for point in &mut d5_boundary.kps {
            point[0] += 7.2;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d5_boundary), None).observation
        )
        .is_some());
        d5_boundary.kps[0][0] += 0.2;
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d5_boundary), None).observation
        )
        .is_none());

        let mut d106_boundary = old_face.clone();
        for point in &mut d106_boundary.landmarks {
            point[0] += 4.8;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d106_boundary), None).observation
        )
        .is_some());
        for point in &mut d106_boundary.landmarks {
            point[0] += 0.01;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d106_boundary), None).observation
        )
        .is_none());
    }

    #[test]
    fn pose_policy_conflict_and_pose_only_boundaries_are_exact() {
        assert!(pose_conflicts(0.75, 0.099_999));
        assert!(!pose_conflicts(0.75, 0.10));
        assert!(!pose_conflicts(0.749_999, 0.0));

        let boundary_pose_cost = face_pose_cost(0.30, 0.10, 0.75);
        assert!((boundary_pose_cost - 0.39).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(boundary_pose_cost), None);

        let low_reliability_cost = face_pose_cost(0.0, 0.0, 0.50);
        assert!((low_reliability_cost - 0.10).abs() < 1e-12);
        let pose_only_boundary_cost = pose_only_cost(0.80);
        assert!((pose_only_boundary_cost - 0.20).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(pose_only_boundary_cost), Some(200_000));
    }

    #[test]
    fn different_source_ledger_is_still_validated_and_reserves_every_id() {
        let old_id = id(1);
        let record = IdentityRecord {
            id: old_id,
            state: InstanceState::Active,
            observation: face_pose_observation(0.0, 0.0),
        };
        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[1, 2]);
        let report = reconcile_ledger(
            Some("source-b"),
            std::slice::from_ref(&record),
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(report.created, vec![id(2)]);
        assert!(report.reused.is_empty());
        assert!(!next.identity_ledger.iter().any(|item| item.id == old_id));

        let mut duplicate_next = context(&[0.0]);
        let before = snapshot(&duplicate_next);
        let mut generator = SequenceGenerator::new(&[3]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &[record.clone(), record],
                &mut duplicate_next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::DuplicateLedgerId(old_id))
        );
        assert_eq!(snapshot(&duplicate_next), before);
    }

    #[test]
    fn every_error_path_leaves_next_completely_unchanged() {
        let mut too_many = context(
            &(0..=MAX_ENTITIES)
                .map(|index| index as f32 * 100.0)
                .collect::<Vec<_>>(),
        );
        seed_stale_identity_state(&mut too_many);
        let before = snapshot(&too_many);
        let mut generator = SequenceGenerator::new(&[1]);
        assert_eq!(
            reconcile_ledger(None, &[], &mut too_many, "source-a", &mut generator),
            Err(ReconcileError::TooManyEntities(MAX_ENTITIES + 1))
        );
        assert_eq!(snapshot(&too_many), before);

        // The first generated ID remains local when generating the second entity fails.
        let mut generator_error = context(&[0.0, 100.0]);
        seed_stale_identity_state(&mut generator_error);
        let before = snapshot(&generator_error);
        let mut generator = SequenceGenerator::new(&[1]);
        assert_eq!(
            reconcile_ledger(None, &[], &mut generator_error, "source-a", &mut generator,),
            Err(ReconcileError::IdGenerator("exhausted".into()))
        );
        assert_eq!(snapshot(&generator_error), before);

        struct Collision(InstanceId);
        impl IdGenerator for Collision {
            fn next_id(&mut self) -> Result<InstanceId, String> {
                Ok(self.0)
            }
        }
        let previous = vec![IdentityRecord {
            id: id(1),
            state: InstanceState::Active,
            observation: face_pose_observation(0.0, 0.0),
        }];
        let mut collision_error = context(&[200.0]);
        seed_stale_identity_state(&mut collision_error);
        let before = snapshot(&collision_error);
        let mut generator = Collision(id(1));
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &previous,
                &mut collision_error,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::IdCollisionExhausted)
        );
        assert_eq!(snapshot(&collision_error), before);
    }

    #[test]
    fn final_raw_cost_boundary_is_quantized_without_clamping() {
        assert_eq!(bounded_inherit_cost(0.320_000), Some(MAX_INHERIT_COST));
        assert_eq!(bounded_inherit_cost(0.320_001), None);
        assert_eq!(bounded_inherit_cost(0.402), None);
    }

    #[test]
    fn six_near_neighbor_pairs_inherit_exact_geometry_outside_margin() {
        let xs = (0..6)
            .flat_map(|pair| {
                let base = pair as f32 * 100.0;
                [base, base + 1.5]
            })
            .collect::<Vec<_>>();
        let mut previous = context(&xs);
        let first_ids = (1..=12).collect::<Vec<_>>();
        reconcile(None, &mut previous, &first_ids);
        let old_ids = active_ids(&previous).into_iter().collect::<HashSet<_>>();

        let swapped = xs
            .chunks_exact(2)
            .flat_map(|pair| [pair[1], pair[0]])
            .collect::<Vec<_>>();
        let mut next = context(&swapped);
        let report = reconcile(Some(&previous), &mut next, &[13]);

        assert_eq!(report.reused.len(), MAX_ENTITIES);
        assert!(report.created.is_empty());
        assert!(report.ambiguous.is_empty());
        assert!(report.retired.is_empty());
        assert!(active_ids(&next)
            .iter()
            .all(|instance_id| old_ids.contains(instance_id)));
    }

    #[test]
    fn user_deleted_tombstone_vetoes_nearby_active_inheritance() {
        let deleted = IdentityRecord {
            id: id(1),
            state: InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            },
            observation: face_pose_observation(0.0, 0.0),
        };
        let active = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 1.5),
        };
        let new_observation = face_pose_observation(0.0, 0.0);
        assert!(edge_cost(&deleted.observation, &new_observation).is_some());
        assert!(edge_cost(&active.observation, &new_observation).is_some());

        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[deleted, active],
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&next), vec![id(3)]);
        assert_eq!(report.created, vec![id(3)]);
        assert_eq!(report.retired, vec![id(2)]);
        assert!(report.ambiguous.is_empty());
    }

    #[test]
    fn valid_pose_candidate_suppresses_face_only_competitor_but_has_fallback() {
        let face_only = IdentityRecord {
            id: id(1),
            state: InstanceState::Active,
            observation: {
                let face = face(0.0);
                entity(Some(0), None, Some(&face), None).observation
            },
        };
        let pose_aware = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 0.0),
        };
        let new_observation = face_pose_observation(0.0, 0.0);
        assert!(
            edge_cost(&face_only.observation, &new_observation)
                < edge_cost(&pose_aware.observation, &new_observation)
        );

        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[face_only.clone(), pose_aware],
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&next), vec![id(2)]);
        assert_eq!(report.reused, vec![id(2)]);

        let invalid_pose_candidate = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 200.0),
        };
        assert!(edge_cost(&invalid_pose_candidate.observation, &new_observation).is_none());
        let mut fallback = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[face_only, invalid_pose_candidate],
            &mut fallback,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&fallback), vec![id(1)]);
        assert_eq!(report.reused, vec![id(1)]);
    }

    #[test]
    fn ledger_is_bounded_across_rounds_and_preserves_user_deleted_first() {
        let xs = (0..MAX_ENTITIES)
            .map(|index| index as f32 * 100.0)
            .collect::<Vec<_>>();
        let mut previous = context(&xs);
        reconcile(None, &mut previous, &(1..=12).collect::<Vec<_>>());
        let mut user_deleted_id = None;

        for round in 1..=8 {
            let shifted = xs
                .iter()
                .map(|x| x + round as f32 * 2_000.0)
                .collect::<Vec<_>>();
            let mut next = context(&shifted);
            let first_id = 1 + round * MAX_ENTITIES;
            let generated = (first_id..first_id + MAX_ENTITIES)
                .map(|value| value as u8)
                .collect::<Vec<_>>();
            let report = reconcile(Some(&previous), &mut next, &generated);
            assert_eq!(report.retired.len(), MAX_ENTITIES);
            let active_count = next
                .identity_ledger
                .iter()
                .filter(|record| record.state == InstanceState::Active)
                .count();
            let retired_count = next.identity_ledger.len() - active_count;
            assert_eq!(active_count, MAX_ACTIVE_IDENTITY_RECORDS);
            assert_eq!(
                retired_count,
                (round * MAX_ENTITIES).min(MAX_RETIRED_IDENTITY_RECORDS)
            );
            assert!(next.identity_ledger.len() <= MAX_IDENTITY_LEDGER_RECORDS);

            if round == 5 {
                let record = next
                    .identity_ledger
                    .iter_mut()
                    .find(|record| matches!(record.state, InstanceState::Retired { .. }))
                    .unwrap();
                record.state = InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                };
                user_deleted_id = Some(record.id);
            }
            previous = next;
        }

        let user_deleted_id = user_deleted_id.unwrap();
        assert!(previous.identity_ledger.iter().any(|record| {
            record.id == user_deleted_id
                && record.state
                    == InstanceState::Retired {
                        reason: InstanceRetirementReason::UserDeleted,
                    }
        }));
    }

    #[test]
    fn oversized_ledgers_are_explicit_errors_without_mutating_next() {
        let observation = face_pose_observation(0.0, 0.0);
        let records = |count: usize, state: InstanceState| {
            (1..=count)
                .map(|value| IdentityRecord {
                    id: id(value as u8),
                    state,
                    observation: observation.clone(),
                })
                .collect::<Vec<_>>()
        };

        let mut next = context(&[0.0]);
        seed_stale_identity_state(&mut next);
        let before = snapshot(&next);
        let retired = records(
            MAX_RETIRED_IDENTITY_RECORDS + 1,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            },
        );
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &retired,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyRetiredRecords(
                MAX_RETIRED_IDENTITY_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);

        let active = records(MAX_ACTIVE_IDENTITY_RECORDS + 1, InstanceState::Active);
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &active,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyActiveRecords(
                MAX_ACTIVE_IDENTITY_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);

        let total = records(
            MAX_IDENTITY_LEDGER_RECORDS + 1,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            },
        );
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &total,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyLedgerRecords(
                MAX_IDENTITY_LEDGER_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);
    }

    #[test]
    fn dense_twelve_by_twelve_near_cost_assignment_uses_u16_bound() {
        let costs = (0..MAX_ENTITIES)
            .map(|new_index| {
                (0..MAX_ENTITIES)
                    .map(|old_index| {
                        Some(100_000 + (new_index as i64 - old_index as i64).abs() * 1_000)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let assignment = solve_assignment(&costs, None);
        assert_eq!(assignment.cost, MAX_ENTITIES as i64 * 100_000);
        assert_eq!(
            assignment.assignment,
            (0..MAX_ENTITIES).map(Some).collect::<Vec<_>>()
        );
    }

    #[test]
    fn geometry_key_collision_does_not_swap_inherited_ids_when_input_is_permuted() {
        let common_face = face(0.0);
        let mut previous = AIContext {
            faces: vec![common_face.clone(), common_face.clone()],
            poses: vec![pose(0.0, 0.95, Some(0)), pose(32.0, 0.95, Some(1))],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        reconcile(None, &mut previous, &[1, 2]);
        let old = active_ids(&previous);

        let mut next = AIContext {
            faces: vec![common_face.clone(), common_face],
            poses: vec![pose(32.0, 0.95, Some(0)), pose(0.0, 0.95, Some(1))],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        let entities = build_entities(&next);
        assert_eq!(entities[0].key, entities[1].key);
        let report = reconcile(Some(&previous), &mut next, &[3, 4]);
        assert_eq!(report.reused.len(), 2);
        assert!(report.created.is_empty());
        assert_eq!(active_ids(&next), vec![old[1], old[0]]);
        assert_eq!(
            next.poses
                .iter()
                .map(|pose| pose.instance_id.unwrap())
                .collect::<Vec<_>>(),
            vec![old[1], old[0]]
        );
    }

    #[test]
    fn mark_user_deleted_is_narrow_and_transactional() {
        let mut next = context(&[0.0, 100.0]);
        reconcile(None, &mut next, &[1, 2]);
        let deleted = next.faces[0].instance_id.unwrap();
        let survivor = next.faces[1].instance_id.unwrap();
        let observation = next
            .identity_ledger
            .iter()
            .find(|record| record.id == deleted)
            .unwrap()
            .observation
            .clone();

        assert_eq!(mark_user_deleted(&mut next, deleted), Ok(true));
        let record = next
            .identity_ledger
            .iter()
            .find(|record| record.id == deleted)
            .unwrap();
        assert_eq!(
            record.state,
            InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            }
        );
        assert_eq!(record.observation, observation);
        assert_eq!(next.faces[0].instance_id, None);
        assert_eq!(next.poses[0].instance_id, None);
        assert_eq!(next.faces[1].instance_id, Some(survivor));
        assert_eq!(next.poses[1].instance_id, Some(survivor));
        assert_eq!(mark_user_deleted(&mut next, deleted), Ok(false));

        let mut invalid = context(&[0.0]);
        reconcile(None, &mut invalid, &[3]);
        let target = invalid.faces[0].instance_id.unwrap();
        invalid
            .identity_ledger
            .push(invalid.identity_ledger[0].clone());
        let before = snapshot(&invalid);
        assert_eq!(
            mark_user_deleted(&mut invalid, target),
            Err(ReconcileError::DuplicateLedgerId(target))
        );
        assert_eq!(snapshot(&invalid), before);
    }

    #[test]
    fn fixed_cost_and_margin_boundaries_are_inclusive() {
        assert_eq!(bounded_inherit_cost(0.320_000), Some(MAX_INHERIT_COST));
        assert_eq!(bounded_inherit_cost(0.320_001), None);
        let costs = vec![vec![Some(100_000), Some(100_000 + AMBIGUITY_MARGIN)]];
        let best = solve_assignment(&costs, None);
        let alternative = solve_assignment(&costs, Some((0, 0)));
        assert_eq!(alternative.cost - best.cost, AMBIGUITY_MARGIN);
        assert_eq!(ambiguous_assignments(&costs, &best), vec![false]);
    }
