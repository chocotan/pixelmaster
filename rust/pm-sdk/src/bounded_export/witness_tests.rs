//! CPU-only checks; no adapter, models, user source or sidecar files are opened.
use super::*;

#[test]
fn retry_requires_admitted_native_work_and_never_retries_stale_or_cancellation() -> Result<()> {
    let backend = pm_engine::backend::snapshot::BackendRevisionSnapshot::Wgpu {
        source_content: (0, 0, 0),
        sidecars: Default::default(),
        accepted_graph: Vec::new(),
        curves: Default::default(),
        local_curves: Vec::new(),
        raw_amount: None,
    };
    assert!(retry_backend(&anyhow::anyhow!("actual shared budget exceeded")).is_none());
    assert!(retry_backend(&anyhow::anyhow!("stale native bounded export witness")
        .context("previous bounded export attempt: capacity exceeded")).is_none());
    let error = anyhow::anyhow!("actual shared budget exceeded")
        .context(native::ExportRetryWitness { backend: backend.clone() });
    assert_eq!(retry_backend(&error), Some(&backend));
    let (sdk, _, _) = crate::backend_tests::session(0, false);
    let stamp = sdk.cancel.operation_stamp();
    sdk.cancel.cancel(); sdk.cancel.reset();
    let error = sdk.cancel.check_stamp(&stamp).unwrap_err()
        .context("shared capacity exceeded earlier")
        .context(native::ExportRetryWitness { backend });
    assert!(error.is::<SdkCancellation>());
    assert!(retry_backend(&error).is_none());
    Ok(())
}

#[test]
fn work_rebinding_keeps_sdk_source_dcp_and_cancel_guards_and_writes_no_png() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/raw_export_witness/task142");
    fs::create_dir_all(&root)?;
    for change in ["source", "dcp", "recipe-tools", "cancel"] {
        let directory = tempfile::tempdir_in(&root)?;
        let source = directory.path().join("source.png");
        let dcp = directory.path().join("profile.dcp");
        let target = directory.path().join("export.png");
        image::RgbaImage::from_pixel(1,1,image::Rgba([7,19,31,255])).save(&source)?;
        fs::write(&dcp,b"pinned profile")?;
        let (mut sdk, _, _) = crate::backend_tests::session(0, false);
        sdk.open(&source)?;
        let witness = sdk.capture_revision_witness()?.context("loaded witness")?;
        let operation = sdk.cancel.operation_stamp();
        let files = vec![FilePin::capture(&source)?,FilePin::capture(&dcp)?];
        match change {
            "source" => fs::write(&source,b"changed photograph")?,
            "dcp" => fs::write(&dcp,b"changed profile")?,
            "recipe-tools" => { sdk.tools.repair.push_stroke(crate::repair::RepairStroke {
                mode:crate::repair::RepairMode::Stamp,blend_mode:crate::repair::CloneBlendMode::Normal,
                points:vec![[0.5,0.5]],radius:0.1,feather:0.3,opacity:1.,source_offset:Some([-0.1,0.]),
            },None); },
            "cancel" => { sdk.cancel.cancel(); sdk.cancel.reset(); },
            _ => unreachable!(),
        }
        let session = RefCell::new(&mut sdk);
        let current = Current { session:&session,witness,operation,files,unlocked:false, last_checked: std::cell::Cell::new(None) };
        assert!(current.check().is_err(),"{change} must be rejected before encoding");
        assert!(!target.exists(),"stale export created a PNG");
        fs::write(&target,b"previous output")?;
        assert!(current.commit(&mut || { fs::write(&target,b"must not publish")?; Ok(()) }).is_err());
        assert_eq!(fs::read(&target)?,b"previous output");
        assert_eq!(fs::read_dir(directory.path())?.count(),3,"private output leaked");
    }
    Ok(())
}
