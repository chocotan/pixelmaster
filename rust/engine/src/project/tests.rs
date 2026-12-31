use super::*;

/// 存量 Qt 版 .pmp（用户真实工程文件）必须能 load——格式兼容回归。
/// 注意：此测试直接暴露解析错误，不像 list_projects 那样静默跳过。
#[test]
fn qt_created_pmp_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qt-test.pmp");
    let project = Project::load(&path);
    assert!(project.is_ok(), "Qt .pmp load failed: {:#?}", project.err());
    let project = project.unwrap();
    assert!(!project.photos.is_empty(), "Qt .pmp photos lost");
}


    #[test]
    fn history_full_snapshot_photo_isolation_and_disk_restore() {
        let path = std::env::temp_dir().join(format!(
            "pixelmaster-history-{}-{}.pmp",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut project = Project {
            version: 2,
            current: 0,
            path: Some(path.clone()),
            meta: Default::default(),
            photos: vec![
                PhotoEntry::new("a.ARW".into()),
                PhotoEntry::new("b.ARW".into()),
            ],
        };
        project.edit_photo(0, Some("曲线与蒙版"), |photo| {
            photo.params.exposure = 1.25;
            photo.params.lt_adjustment_bank[0] = 0.7;
            photo.params.lt_curve_active[0] = 1;
            photo.curves[0].insert(1, (0.5, 0.7));
            photo.local_curves.insert(0, photo.curves.clone());
            photo.local_masks = serde_json::json!({"1:0":{"brush":[[0.2,0.3]],"opacity":0.8}});
            photo.tool_state = serde_json::json!({"crop":{"rect":[0.1,0.2,0.8,0.9]},"remove":{"strokes":[[0.1,0.2]]}});
            photo.extras.insert("futureParam".into(), serde_json::json!({"strength":7}));
            photo.set_editor_snapshot(photo.params, photo.curves.clone(), &photo.local_curves.clone());
        }).unwrap();
        let edited = serde_json::to_value(project.photos[0].editor_snapshot()).unwrap();
        let mut b = AdjustParams::default();
        b.contrast = 25.0;
        project.sync_photo(1, b, identity_curves(), &HashMap::new());
        project.photos[0]
            .apply_history(HistoryAction::Undo)
            .unwrap();
        assert_eq!(project.photos[0].params.exposure, 0.0);
        assert_eq!(project.photos[1].params.contrast, 25.0);
        project.save().unwrap();
        let mut restored = Project::load(&path).unwrap();
        assert!(restored.photos[0].history.can_redo());
        let redo = restored.photos[0]
            .apply_history(HistoryAction::Redo)
            .unwrap();
        assert_eq!(serde_json::to_value(redo).unwrap(), edited);
        restored.save().unwrap();
        let restored = Project::load(&path).unwrap();
        assert_eq!(
            serde_json::to_value(restored.photos[0].editor_snapshot()).unwrap(),
            edited
        );
        assert_eq!(restored.photos[1].history.steps().len(), 2);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn history_local_slider_first_slot_and_repeated_drag_are_one_step() {
        let mut project = Project {
            version: 2,
            current: 0,
            path: None,
            meta: Default::default(),
            photos: vec![PhotoEntry::new("a.ARW".into())],
        };
        project.photos[0].history.begin_gesture();
        let base_params = project.photos[0].params;
        for value in [0.1, 0.2, 0.3] {
            let mut params = base_params;
            params.lt_adjustment_bank[0] = value;
            project.sync_photo(0, params, identity_curves(), &HashMap::new());
        }
        assert_eq!(project.photos[0].history.steps().len(), 2);
        project.photos[0].history.end_gesture();
        let mut params = project.photos[0].params;
        params.lt_adjustment_bank[0] = 0.4;
        project.sync_photo(0, params, identity_curves(), &HashMap::new());
        assert_eq!(project.photos[0].history.steps().len(), 3);
        let saved = serde_json::to_value(&project).unwrap();
        let mut loaded: Project = serde_json::from_value(saved).unwrap();
        assert_eq!(
            loaded.photos[0]
                .apply_history(HistoryAction::Undo)
                .unwrap()
                .params
                .lt_adjustment_bank[0],
            0.3
        );
    }

    #[test]
    fn debounce_keeps_pending_saves_for_each_project() {
        let root = std::env::temp_dir().join(format!(
            "pixelmaster-save-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let a = Project {
            version: 2,
            current: -1,
            photos: vec![],
            meta: Default::default(),
            path: Some(root.join("a.pmp")),
        };
        let b = Project {
            path: Some(root.join("b.pmp")),
            ..a.clone()
        };
        let saves = SaveDebouncer::new();
        saves.schedule(&a);
        saves.schedule(&b);
        thread::sleep(Duration::from_millis(900));
        assert!(
            a.path.as_ref().unwrap().exists(),
            "switching projects discarded A's pending save"
        );
        assert!(b.path.as_ref().unwrap().exists());
        let mut updated = a.clone();
        updated.photos.push(PhotoEntry::new(root.join("photo.png")));
        saves.schedule(&updated);
        saves.flush().unwrap();
        assert_eq!(
            Project::load(a.path.as_ref().unwrap())
                .unwrap()
                .photos
                .len(),
            1
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn existing_qt_project_load_save_round_trip_when_available() {
        let source = std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|home| home.join("PixelMaster/test.pmp"));
        let Some(source) = source.filter(|path| path.exists()) else {
            return;
        };
        let mut project = Project::load(&source).unwrap();
        let before = project
            .photos
            .iter()
            .map(|photo| {
                (
                    photo.path.clone(),
                    photo.params.exposure,
                    photo.params.hsl,
                    photo.local_masks.clone(),
                )
            })
            .collect::<Vec<_>>();
        let target = std::env::temp_dir().join(format!(
            "pixelmaster-pmp-roundtrip-{}.pmp",
            std::process::id()
        ));
        project.path = Some(target.clone());
        project.save().unwrap();
        let round_trip = Project::load(&target).unwrap();
        let after = round_trip
            .photos
            .iter()
            .map(|photo| {
                (
                    photo.path.clone(),
                    photo.params.exposure,
                    photo.params.hsl,
                    photo.local_masks.clone(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(before, after);
        assert!(round_trip
            .photos
            .first()
            .map(|photo| photo.photo_extras.contains_key("ai"))
            .unwrap_or(true));
        let _ = std::fs::remove_file(target);
    }
    #[test]
    fn reset_keeps_created_local_mask_without_resurrecting_values() {
        let input = serde_json::json!({
            "version": 2, "current": 0,
            "photos": [{"path": "/tmp/a.ARW", "params": {"localMasks": {"1:0": {"ltExposure": 1.0, "hsl": [[5,0,0]], "curves": [[[0,0],[0.5,0.9],[1,1]]], "vendorNote": "keep"}}}}]
        });
        let mut project: Project = serde_json::from_value(input).unwrap();
        assert_eq!(project.photos[0].params.lt_adjustment_bank[0], 1.0);
        assert_eq!(project.photos[0].params.lt_curve_active[0], 1);
        project.sync_photo(
            0,
            AdjustParams::default(),
            identity_curves(),
            &HashMap::new(),
        );
        project.path = Some(PathBuf::from("/tmp/test.pmp"));
        let output = serde_json::to_value(&project).unwrap();
        let slot = &output["photos"][0]["params"]["localMasks"]["1:0"];
        assert_eq!(slot["vendorNote"], "keep");
        assert!(
            slot.get("ltExposure").is_none()
                && slot.get("hsl").is_none()
                && slot.get("curves").is_none()
        );
        assert!(output["photos"][0]["params"]["localMasks"]
            .get("1:0")
            .is_some());
        let reloaded: Project = serde_json::from_value(output).unwrap();
        assert_eq!(reloaded.photos[0].params.lt_adjustment_bank[0], 0.0);
        assert_eq!(reloaded.photos[0].params.lt_hsl_bank[0], 0.0);
        assert_eq!(reloaded.photos[0].params.lt_curve_active[0], 0);
        assert!(reloaded.photos[0].local_curves.is_empty());
        assert!(reloaded.photos[0]
            .local_masks
            .as_object()
            .is_some_and(|masks| masks.contains_key("1:0")));
    }

    #[test]
    fn qt_nested_params_round_trip_and_legacy_aliases() {
        let input = serde_json::json!({
            "version": 1,
            "current": 0,
            "photos": [{"path": "/tmp/a.ARW", "params": {"exposure": 1.5, "neutralGraySmooth": 22, "curves": [[[0,0],[1,1]],[],[],[]], "localMasks": {"1:0": {"ltExposure": 0.5}}}}]
        });
        let mut project: Project = serde_json::from_value(input).unwrap();
        let photo = &project.photos[0];
        assert_eq!(photo.params.exposure, 1.5);
        assert_eq!(photo.params.skin_smooth, 22.0);
        assert_eq!(photo.params.lt_adjustment_bank[0], 0.5);
        project.path = Some(PathBuf::from("/tmp/test.pmp"));
        let output = serde_json::to_value(&project).unwrap();
        let params = &output["photos"][0]["params"];
        assert_eq!(params["neutralGraySmooth"], 22.0);
        assert!(params["curves"].is_array());
        assert!(params["localMasks"]["1:0"].is_object());
    }

    #[test]
    fn pmn_relight_anchor_reset_does_not_leak_back_via_extras() {
        let input = serde_json::json!({
            "version": 2,
            "current": 0,
            "photos": [{
                "path": "/tmp/portrait.jpg",
                "params": {
                    "relightEnabled": true,
                    "relightPreset": 1,
                    "relightAmount": 100.0,
                    "relightAnchor": [0.48, 0.36, 0.28, -5.0]
                }
            }]
        });
        let mut project: Project = serde_json::from_value(input).unwrap();
        assert_eq!(
            project.photos[0].params.relight_anchor,
            Some([0.48, 0.36, 0.28, -5.0])
        );
        assert!(!project.photos[0].extras.contains_key("relightAnchor"));
        project.photos[0].params.reset_relight();
        assert!(project.photos[0].params.relight_anchor.is_none());

        let saved = serde_json::to_value(&project).unwrap();
        assert!(
            saved["photos"][0]["params"].get("relightAnchor").is_none(),
            "relightAnchor must not resurrect after reset_relight(): {}",
            saved["photos"][0]["params"]
        );
        let reloaded: Project = serde_json::from_value(saved).unwrap();
        assert_eq!(reloaded.photos[0].params.relight_anchor, None);
    }
