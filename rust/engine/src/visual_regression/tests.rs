use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

    fn temporary_path(name: &str) -> PathBuf {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root).expect("create visual-test temp root");
        root.join(format!(
            "pixelmaster-visual-regression-{}-{}-{name}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn test_authority() -> VisualAuthorityIdentity {
        VisualAuthorityIdentity {
            performance_schema_version: 6,
            harness_executable_sha256: "1".repeat(64),
            worker_sha256: "2".repeat(64),
            deterministic_aot_manifest_sha256: "3".repeat(64),
            target_request: "host-cuda".into(),
            schedule_revision: "schedule-v1".into(),
            source_manifest_sha256: "4".repeat(64),
            source_hashes: BTreeMap::from([("graph".into(), "5".repeat(64))]),
        }
    }

    fn test_case(id: &str) -> VisualCase {
        VisualCase {
            id: id.into(),
            params: AdjustParams::default(),
            curve: VisualCurve::Linear,
            local_mask: false,
            golden: true,
            thresholds: None,
        }
    }

    #[test]
    fn ciede2000_matches_all_sharma_reference_vectors() {
        let pairs = [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
            ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
            ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, -1.1848, -84.8006], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, -0.9009, -85.5211], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            ([50.0, -1.0, 2.0], [50.0, 0.0, 0.0], 2.3669),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0009], 7.1792),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0010], 7.1792),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0011], 7.2195),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0012], 7.2195),
            ([50.0, -0.001, 2.49], [50.0, 0.0009, -2.49], 4.8045),
            ([50.0, -0.001, 2.49], [50.0, 0.0010, -2.49], 4.8045),
            ([50.0, -0.001, 2.49], [50.0, 0.0011, -2.49], 4.7461),
            ([50.0, -0.001, 2.49], [50.0, 0.0012, -2.49], 4.7461),
            ([50.0, 2.5, 0.0], [50.0, 0.0, -2.5], 4.3065),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([50.0, 2.5, 0.0], [61.0, -5.0, 29.0], 22.8977),
            ([50.0, 2.5, 0.0], [56.0, -27.0, -3.0], 31.9030),
            ([50.0, 2.5, 0.0], [58.0, 24.0, 15.0], 19.4535),
            ([50.0, 2.5, 0.0], [50.0, 3.1736, 0.5854], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 3.2972, 0.0], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 1.8634, 0.5757], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 3.2592, 0.3350], 1.0000),
            (
                [60.2574, -34.0099, 36.2677],
                [60.4626, -34.1751, 39.4387],
                1.2644,
            ),
            (
                [63.0109, -31.0961, -5.8663],
                [62.8187, -29.7946, -4.0864],
                1.2630,
            ),
            (
                [61.2901, 3.7196, -5.3901],
                [61.4292, 2.2480, -4.9620],
                1.8731,
            ),
            (
                [35.0831, -44.1164, 3.7933],
                [35.0232, -40.0716, 1.5901],
                1.8645,
            ),
            (
                [22.7233, 20.0904, -46.6940],
                [23.0331, 14.9730, -42.5619],
                2.0373,
            ),
            (
                [36.4612, 47.8580, 18.3852],
                [36.2715, 50.5065, 21.2231],
                1.4146,
            ),
            (
                [90.8027, -2.0831, 1.4410],
                [91.1528, -1.6435, 0.0447],
                1.4441,
            ),
            (
                [90.9257, -0.5406, -0.9208],
                [88.6381, -0.8985, -0.7239],
                1.5381,
            ),
            (
                [6.7747, -0.2908, -2.4247],
                [5.8714, -0.0985, -2.2286],
                0.6377,
            ),
        ];
        for (index, (first, second, expected)) in pairs.into_iter().enumerate() {
            let first = Lab {
                l: first[0],
                a: first[1],
                b: first[2],
            };
            let second = Lab {
                l: second[0],
                a: second[1],
                b: second[2],
            };
            let actual = ciede2000(first, second);
            assert!(
                (actual - expected).abs() < 0.0001,
                "Sharma vector {}: expected {expected}, got {actual}",
                index + 1
            );
        }
    }

    #[test]
    fn identity_metrics_are_exact() {
        let image = RgbImage::from_fn(17, 11, |x, y| {
            Rgb([(x * 7) as u8, (y * 11) as u8, ((x + y) * 5) as u8])
        });
        let metrics = golden_metrics(&image, &image).unwrap();
        assert_eq!(metrics.changed_pixels, 0);
        assert_eq!(metrics.max_absolute_error, 0);
        assert_eq!(metrics.rmse, 0.0);
        assert!((metrics.ssim - 1.0).abs() < 1e-12);
        assert_eq!(metrics.delta_e_p95, 0.0);
    }

    #[test]
    fn ssim_partial_windows_are_weighted_by_pixel_count() {
        let reference = RgbImage::from_pixel(9, 8, Rgb([0, 0, 0]));
        let mut actual = reference.clone();
        for y in 0..8 {
            actual.put_pixel(8, y, Rgb([255, 255, 255]));
        }
        let reference_main = imageops::crop_imm(&reference, 0, 0, 8, 8).to_image();
        let actual_main = imageops::crop_imm(&actual, 0, 0, 8, 8).to_image();
        let reference_edge = imageops::crop_imm(&reference, 8, 0, 1, 8).to_image();
        let actual_edge = imageops::crop_imm(&actual, 8, 0, 1, 8).to_image();
        let expected = (ssim_8x8(&reference_main, &actual_main).unwrap() * 64.0
            + ssim_8x8(&reference_edge, &actual_edge).unwrap() * 8.0)
            / 72.0;
        assert!((ssim_8x8(&reference, &actual).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn strict_schema_rejects_unknown_fields_and_duplicate_cases() {
        let unknown = r#"
            schema_version = 1
            suite = "test-suite"
            input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            render_width = 16
            surprise = true
            [[cases]]
            id = "neutral"
        "#;
        assert!(toml::from_str::<VisualSuite>(unknown).is_err());

        let unknown_parameter = r#"
            schema_version = 1
            suite = "test-suite"
            input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            render_width = 16
            [[cases]]
            id = "neutral"
            params = { typoBrightness = 1.0 }
        "#;
        assert!(validate_parameter_keys(unknown_parameter)
            .unwrap_err()
            .to_string()
            .contains("unknown visual adjustment parameter"));

        let duplicate = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![
                VisualCase {
                    id: "neutral".into(),
                    params: AdjustParams::default(),
                    curve: VisualCurve::Linear,
                    local_mask: false,
                    golden: true,
                    thresholds: None,
                },
                VisualCase {
                    id: "neutral".into(),
                    params: AdjustParams::default(),
                    curve: VisualCurve::Linear,
                    local_mask: false,
                    golden: true,
                    thresholds: None,
                },
            ],
            assertions: Vec::new(),
        };
        assert!(validate_suite(&duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate"));
    }

    #[test]
    fn missing_assertion_case_and_empty_region_fail_closed() {
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![VisualCase {
                id: "neutral".into(),
                params: AdjustParams::default(),
                curve: VisualCurve::Linear,
                local_mask: false,
                golden: true,
                thresholds: None,
            }],
            assertions: vec![VisualAssertion::VisibleRmse {
                id: "missing-pair".into(),
                actual: "missing".into(),
                reference: "neutral".into(),
                region: VisualRegion::Full,
                roi: None,
                min: Some(1.0),
                max: None,
            }],
        };
        assert!(validate_suite(&suite)
            .unwrap_err()
            .to_string()
            .contains("missing case"));
        let image = RgbImage::new(8, 8);
        assert!(
            selected_indices(&image, VisualRegion::Full, Some([0.0, 0.0, 0.0001, 0.0001])).is_err()
        );
    }

    #[test]
    fn replacement_requires_rebind_when_authority_changes() {
        assert!(validate_approval_replacement(true, false).is_err());
        assert!(validate_approval_replacement(false, true).is_err());
        validate_approval_replacement(false, false).unwrap();
        validate_approval_replacement(true, true).unwrap();

        let authority = VisualAuthorityIdentity {
            performance_schema_version: 6,
            harness_executable_sha256: "0".repeat(64),
            worker_sha256: "a".repeat(64),
            deterministic_aot_manifest_sha256: "b".repeat(64),
            target_request: "host".into(),
            schedule_revision: "schedule".into(),
            source_manifest_sha256: "c".repeat(64),
            source_hashes: BTreeMap::new(),
        };
        let manifest = VisualBaselineManifest {
            schema_version: 1,
            suite: "test-suite".into(),
            backend: "cpu".into(),
            input_sha256: "d".repeat(64),
            preset_manifest_sha256: "e".repeat(64),
            width: 16,
            height: 16,
            authority: authority.clone(),
            approval: VisualApproval {
                reason: "test".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::new(),
        };
        let mut changed = manifest.clone();
        assert!(!baseline_rebind_required(&manifest, &changed));
        changed.authority.worker_sha256 = "f".repeat(64);
        assert!(baseline_rebind_required(&manifest, &changed));
    }

    #[test]
    fn nearest_rank_percentile_is_stable() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(&values, 0.0).unwrap(), 1.0);
        assert_eq!(percentile(&values, 0.5).unwrap(), 3.0);
        assert_eq!(percentile(&values, 0.8).unwrap(), 4.0);
        assert_eq!(percentile(&values, 0.81).unwrap(), 5.0);
        assert_eq!(percentile(&values, 1.0).unwrap(), 5.0);
    }

    #[test]
    fn luma_bin_includes_exact_white_at_closed_upper_endpoint() {
        let reference = RgbImage::from_pixel(1, 1, Rgb([255, 255, 255]));
        let actual = RgbImage::from_pixel(1, 1, Rgb([254, 254, 254]));
        assert!(luma_bin_delta(&actual, &reference, VisualRegion::Full, None, 0.9, 1.0).is_ok());
    }

    #[test]
    fn laplacian_ratio_rejects_flat_reference() {
        let image = RgbImage::from_pixel(8, 8, Rgb([64, 64, 64]));
        let frames = BTreeMap::from([
            (
                "actual".into(),
                LoadedFrame {
                    image: image.clone(),
                },
            ),
            ("reference".into(), LoadedFrame { image }),
        ]);
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 8,
            golden: GoldenThresholds::default(),
            cases: vec![test_case("actual"), test_case("reference")],
            assertions: vec![VisualAssertion::LaplacianEnergyRatio {
                id: "flat-detail".into(),
                actual: "actual".into(),
                reference: "reference".into(),
                region: VisualRegion::Full,
                roi: None,
                min: Some(1.0),
                max: None,
            }],
        };
        assert!(evaluate_assertions(&suite, &frames)
            .unwrap_err()
            .to_string()
            .contains("below epsilon"));
    }

    #[test]
    fn frame_paths_and_content_hashes_fail_closed() {
        for invalid in ["/tmp/00-neutral.png", "../00-neutral.png", "00-other.png"] {
            assert!(
                validate_render_filename("neutral", invalid).is_err(),
                "{invalid}"
            );
        }
        validate_render_filename("neutral", "00-neutral.png").unwrap();
        for invalid in ["/tmp/neutral.png", "../neutral.png", "other.png"] {
            assert!(
                validate_baseline_filename("neutral", invalid).is_err(),
                "{invalid}"
            );
        }

        let root = temporary_path("swapped-frames");
        fs::create_dir(&root).unwrap();
        let first = root.join("00-first.png");
        let second = root.join("01-second.png");
        RgbImage::from_pixel(2, 2, Rgb([1, 2, 3]))
            .save(&first)
            .unwrap();
        RgbImage::from_pixel(2, 2, Rgb([4, 5, 6]))
            .save(&second)
            .unwrap();
        let first_entry = VisualRenderFrame {
            file: "00-first.png".into(),
            sha256: sha256_file(&first).unwrap(),
        };
        let first_bytes = fs::read(&first).unwrap();
        let second_bytes = fs::read(&second).unwrap();
        fs::write(&first, second_bytes).unwrap();
        fs::write(&second, first_bytes).unwrap();
        assert!(validate_render_frame(&root, "first", &first_entry)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch"));

        let disguised = root.join("02-disguised.png");
        image::DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([7, 8, 9])))
            .save_with_format(&disguised, image::ImageFormat::Jpeg)
            .unwrap();
        let disguised_sha256 = sha256_file(&disguised).unwrap();
        assert!(
            load_rgb_bound(&disguised, &disguised_sha256, "rendered visual frame")
                .unwrap_err()
                .to_string()
                .contains("lossless PNG bytes")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn baseline_root_symlink_is_rejected() {
        use std::os::unix::fs::symlink;

        let target = temporary_path("baseline-target");
        let link = temporary_path("baseline-link");
        fs::create_dir(&target).unwrap();
        symlink(&target, &link).unwrap();
        assert!(
            validate_directory_if_exists(&link, "approved baseline directory")
                .unwrap_err()
                .to_string()
                .contains("real directory")
        );
        fs::remove_file(link).unwrap();
        fs::remove_dir(target).unwrap();
    }

    #[test]
    fn baseline_paths_hashes_and_unknown_fields_fail_closed() {
        let root = temporary_path("baseline-validation");
        fs::create_dir(&root).unwrap();
        let frame_path = root.join("neutral.png");
        fs::write(&frame_path, b"approved-frame").unwrap();
        let mut manifest = VisualBaselineManifest {
            schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            authority: test_authority(),
            approval: VisualApproval {
                reason: "approved".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::from([(
                "neutral".into(),
                BaselineFrame {
                    file: "neutral.png".into(),
                    sha256: sha256_file(&frame_path).unwrap(),
                },
            )]),
        };
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        load_baseline_manifest(&root).unwrap();

        manifest.frames.get_mut("neutral").unwrap().file = "../neutral.png".into();
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        assert!(load_baseline_manifest(&root).is_err());
        manifest.frames.get_mut("neutral").unwrap().file = "neutral.png".into();
        manifest.frames.get_mut("neutral").unwrap().sha256 = "f".repeat(64);
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        assert!(load_baseline_manifest(&root)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch"));

        let mut session_value = serde_json::to_value(VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            performance_report_sha256: "c".repeat(64),
            authority: test_authority(),
            frames: BTreeMap::new(),
        })
        .unwrap();
        session_value
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), true.into());
        assert!(serde_json::from_value::<VisualRenderSession>(session_value).is_err());

        let mut baseline_value = serde_json::to_value(&manifest).unwrap();
        baseline_value
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), true.into());
        assert!(serde_json::from_value::<VisualBaselineManifest>(baseline_value).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn authority_drift_is_nonfatal_and_field_complete() {
        let baseline = test_authority();
        let mut current = baseline.clone();
        current.performance_schema_version += 1;
        current.harness_executable_sha256 = "6".repeat(64);
        current.worker_sha256 = "7".repeat(64);
        current.deterministic_aot_manifest_sha256 = "8".repeat(64);
        current.target_request = "host".into();
        current.schedule_revision = "schedule-v2".into();
        current.source_manifest_sha256 = "9".repeat(64);
        current.source_hashes.insert("graph".into(), "a".repeat(64));
        assert_eq!(
            authority_drift(&baseline, &current),
            vec![
                "performance-schema-version",
                "harness-executable-sha256",
                "worker-sha256",
                "aot-manifest-sha256",
                "target-request",
                "schedule-revision",
                "source-manifest-sha256",
                "source-hashes"
            ]
        );
    }

    #[test]
    fn u8x1_local_mask_rejects_unsupported_semantics() {
        let mut case = test_case("local");
        case.local_mask = true;
        case.params.lt_mask = 1.0;
        case.params.lt_semantic = 1.0;
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![case],
            assertions: Vec::new(),
        };
        assert!(validate_suite(&suite)
            .unwrap_err()
            .to_string()
            .contains("ltSemantic 0 or 2"));
    }

    #[test]
    fn failing_assertion_refuses_approval_without_baseline_writes() {
        let root = temporary_path("approval-refusal");
        let actual_dir = root.join("actual");
        let report_dir = root.join("report");
        let baseline_dir = root.join("baseline");
        fs::create_dir_all(&actual_dir).unwrap();
        let suite_path = root.join("suite.toml");
        fs::write(
            &suite_path,
            r#"schema_version = 1
suite = "test-suite"
input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
render_width = 2
[[cases]]
id = "neutral"
[[cases]]
id = "changed"
golden = false
[[assertions]]
kind = "exact"
id = "must-reset"
actual = "changed"
reference = "neutral"
max_absolute_error = 0
"#,
        )
        .unwrap();
        let loaded = load_visual_suite(&suite_path).unwrap();
        let neutral_path = actual_dir.join("00-neutral.png");
        let changed_path = actual_dir.join("01-changed.png");
        RgbImage::from_pixel(2, 2, Rgb([10, 10, 10]))
            .save(&neutral_path)
            .unwrap();
        RgbImage::from_pixel(2, 2, Rgb([11, 10, 10]))
            .save(&changed_path)
            .unwrap();
        let authority = test_authority();
        let performance = serde_json::json!({
            "schema_version": authority.performance_schema_version,
            "harness": { "measured_process_executable_sha256": authority.harness_executable_sha256 },
            "worker": { "sha256": authority.worker_sha256 },
            "aot": {
                "deterministic_manifest_sha256": authority.deterministic_aot_manifest_sha256,
                "target_request": authority.target_request,
                "schedule_revision": authority.schedule_revision
            },
            "source": {
                "input_sha256": loaded.suite.input_sha256,
                "aot_source_manifest_sha256": authority.source_manifest_sha256,
                "hashes": authority.source_hashes
            },
            "measurement": { "width": 2, "height": 2, "gate_passed": true }
        });
        let performance_bytes = serde_json::to_vec_pretty(&performance).unwrap();
        fs::write(
            actual_dir.join("performance-report.json"),
            &performance_bytes,
        )
        .unwrap();
        let session = VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: loaded.sha256,
            width: 2,
            height: 2,
            performance_report_sha256: sha256_bytes(&performance_bytes),
            authority,
            frames: BTreeMap::from([
                (
                    "neutral".into(),
                    VisualRenderFrame {
                        file: "00-neutral.png".into(),
                        sha256: sha256_file(&neutral_path).unwrap(),
                    },
                ),
                (
                    "changed".into(),
                    VisualRenderFrame {
                        file: "01-changed.png".into(),
                        sha256: sha256_file(&changed_path).unwrap(),
                    },
                ),
            ]),
        };
        atomic_write_json(&actual_dir.join("render-session.json"), &session).unwrap();
        let error = approve_visual_run(ApproveOptions {
            suite_path: &suite_path,
            actual_dir: &actual_dir,
            baseline_dir: &baseline_dir,
            report_dir: &report_dir,
            backend: "cuda",
            reason: "must not publish",
            replace: false,
            rebind: false,
        })
        .unwrap_err();
        assert!(error.to_string().contains("report_dir="));
        assert!(!baseline_dir.exists());
        assert!(report_dir.join("must-reset-diff.png").is_file());
        assert!(report_dir.join("must-reset-heatmap.png").is_file());
        assert!(report_dir.join("must-reset-triptych.png").is_file());
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(report_dir.join("report.json")).unwrap()).unwrap();
        assert_eq!(report["assertions"][0]["threshold_max"], 0.0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn baseline_binding_mismatch_fails_closed() {
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 2,
            golden: GoldenThresholds::default(),
            cases: vec![test_case("neutral")],
            assertions: Vec::new(),
        };
        let loaded = LoadedVisualSuite {
            suite,
            sha256: "b".repeat(64),
        };
        let session = VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            performance_report_sha256: "c".repeat(64),
            authority: test_authority(),
            frames: BTreeMap::from([(
                "neutral".into(),
                VisualRenderFrame {
                    file: "00-neutral.png".into(),
                    sha256: "d".repeat(64),
                },
            )]),
        };
        let baseline = VisualBaselineManifest {
            schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
            suite: "wrong-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            authority: test_authority(),
            approval: VisualApproval {
                reason: "approved".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::from([(
                "neutral".into(),
                BaselineFrame {
                    file: "neutral.png".into(),
                    sha256: "d".repeat(64),
                },
            )]),
        };
        assert!(
            validate_baseline_binding(&loaded, &session, &baseline, "cuda")
                .unwrap_err()
                .to_string()
                .contains("binding")
        );
    }

    #[test]
    fn checked_in_tone_suite_is_valid() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/visual/tone-core-v1.toml");
        let suite = load_visual_suite(&path).unwrap();
        assert_eq!(suite.suite.cases.len(), 18);
        assert_eq!(suite.suite.assertions.len(), 25);
    }

    #[test]
    #[cfg(unix)]
    fn atomic_output_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let root = temporary_path("atomic");
        fs::create_dir(&root).unwrap();
        atomic_write(&root.join("result.json"), b"{}").unwrap();
        assert_eq!(
            fs::metadata(&root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(root.join("result.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        fs::remove_dir_all(root).unwrap();
    }
