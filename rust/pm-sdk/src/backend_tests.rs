use super::*;
use pm_engine::backend::RawDenoiseBackend;
use pm_render_contract::{GpuIdentity, RendererState};
use std::sync::{atomic::AtomicBool, Mutex};

mod request_execution;

type Calls = Arc<Mutex<Vec<String>>>;
struct Renderer {
    identity: GpuIdentity,
    calls: Calls,
    failures: Mutex<u64>,
    unavailable: AtomicBool,
    mask: Mutex<u8>,
    fail_mask_upload: Arc<AtomicBool>,
}
impl RawDenoiseBackend for Renderer {}
impl RenderBackend for Renderer {
    fn backend_identity(&self) -> &GpuIdentity {
        &self.identity
    }
    fn renderer_state(&self) -> Result<RendererState> {
        Ok(if self.unavailable.load(Ordering::Acquire) {
            RendererState::Unavailable
        } else {
            RendererState::Ready
        })
    }
    fn explicit_retry_renderer(&self) -> Result<()> {
        self.calls.lock().unwrap().push("retry".into());
        self.unavailable.store(false, Ordering::Release);
        Ok(())
    }
    fn load_source(&self, _: &pm_engine::DecodedImage) -> Result<()> {
        self.calls.lock().unwrap().push("source".into());
        Ok(())
    }
    fn source_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn source_identity(&self) -> Option<(u64, u64)> {
        Some((1, 1))
    }
    fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> {
        Ok((1, 1))
    }
    fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        assert!(channel < 4);
        assert_eq!(points, &[(0.0, 0.0), (1.0, 1.0)]);
        Ok(())
    }
    fn set_warp_field(&self, width: u32, height: u32, xy: &[f32]) -> Result<()> {
        assert_eq!((width, height, xy), (1, 1, &[0.0, 0.0][..]));
        Ok(())
    }
    fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        bank: &[u8],
    ) -> Result<()> {
        assert_eq!((width, height, channels, bank.len()), (1, 1, 68, 68));
        self.calls.lock().unwrap().push("semantics".into());
        Ok(())
    }
    fn set_selected_face_mask_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        active_face: f32,
    ) -> Result<()> {
        assert_eq!((width, height, rgba.len()), (1, 1, 4));
        self.calls
            .lock()
            .unwrap()
            .push(format!("selected-face:{active_face}:{}", rgba[0]));
        if self.fail_mask_upload.load(Ordering::Acquire) {
            bail!("selected face mask upload failed")
        }
        *self.mask.lock().unwrap() = rgba[0];
        Ok(())
    }
    fn render_region_rgba(
        &self,
        _: u32,
        _: u32,
        width: u32,
        height: u32,
        params: &AdjustParams,
    ) -> Result<pm_engine::Frame> {
        self.render_preview_rgba(width, height, params)
    }
    fn export_rgba(&self, params: &AdjustParams) -> Result<pm_engine::Frame> {
        self.render_preview_rgba(1, 1, params)
    }
    fn export_hdr_f32(&self, _: &AdjustParams) -> Result<pm_engine::hdr::HdrFrame> {
        self.calls.lock().unwrap().push("hdr-export".into());
        Ok(pm_engine::hdr::HdrFrame {
            width: 1,
            height: 1,
            rgba: vec![2.5, 0.18, 8.0, 0.33123457],
            color: pm_engine::hdr::HdrColorMetadata {
                primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
                white_xy: [0.3127, 0.3290],
                reference_white_nits: 100.0,
                peak_linear: 8.0,
                transfer: "linear",
            },
        })
    }
    fn render_preview_rgba(
        &self,
        width: u32,
        height: u32,
        _: &AdjustParams,
    ) -> Result<pm_engine::Frame> {
        self.calls.lock().unwrap().push("render".into());
        let mut failures = self.failures.lock().unwrap();
        if *failures > 0 {
            *failures -= 1;
            bail!("device render failed")
        }
        Ok(pm_engine::Frame {
            width,
            height,
            rgba: [*self.mask.lock().unwrap(), 19, 3, 255].repeat((width * height) as usize),
            gpu_ms: 0.0,
            mip: 0,
        })
    }
}
pub(crate) fn session(failures: u64, unavailable: bool) -> (Session, Calls, Arc<AtomicBool>) {
    let calls = Calls::default();
    let fail_mask_upload = Arc::new(AtomicBool::new(false));
    let mut session = Session::new(SdkConfig::default()).unwrap();
    session.engine = Some(Box::new(Renderer {
        identity: GpuIdentity {
            backend: "test".into(),
            device_index: -1,
            name: "SDK boundary test".into(),
            uuid: String::new(),
            compute_capability_major: 0,
            compute_capability_minor: 0,
            cuda_driver_api_version: 0,
            nvidia_kernel_driver: String::new(),
            halide_target: String::new(),
            ptx_target: String::new(),
            platform_name: String::new(),
            platform_vendor: String::new(),
            device_vendor: String::new(),
            device_type: String::new(),
        },
        calls: calls.clone(),
        failures: Mutex::new(failures),
        unavailable: AtomicBool::new(unavailable),
        mask: Mutex::new(37),
        fail_mask_upload: fail_mask_upload.clone(),
    }));
    (session, calls, fail_mask_upload)
}

#[test]
fn session_dispatches_without_worker_configuration_and_retries_once() {
    let params = AdjustParams::default();
    for (failures, unavailable, expected) in [
        (0, false, vec!["render"]),
        (1, false, vec!["render", "retry", "render"]),
        (0, true, vec!["retry", "render"]),
    ] {
        let (mut sdk, calls, _) = session(failures, unavailable);
        let observed = sdk.capabilities().renderer_identity.unwrap();
        assert_eq!(observed, *sdk.engine.as_ref().unwrap().backend_identity());
        assert_eq!(sdk.probe_backend().unwrap().backend, "test");
        assert_eq!(sdk.capabilities().renderer_identity.unwrap(), observed);
        let frame = run_with_renderer_retry(&mut sdk, &params, |backend| {
            backend.render_preview_rgba(1, 1, &params)
        })
        .unwrap();
        assert_eq!(frame.rgba, [37, 19, 3, 255]);
        assert_eq!(*calls.lock().unwrap(), expected);
    }
}

#[test]
fn persistent_backend_failure_is_returned_after_one_retry() {
    let (mut sdk, calls, _) = session(2, false);
    let params = AdjustParams::default();
    let error = run_with_renderer_retry(&mut sdk, &params, |backend| {
        backend.render_preview_rgba(1, 1, &params)
    })
    .err()
    .expect("persistent failure must not return a frame");
    assert!(error.to_string().contains("retry failed"));
    assert_eq!(*calls.lock().unwrap(), ["render", "retry", "render"]);
}

#[test]
fn unsupported_raw_denoise_never_falls_back_to_a_worker() {
    let (mut sdk, calls, _) = session(0, false);
    let backend = sdk.ensure_engine().unwrap();
    assert!(backend
        .next_ai_revisions()
        .unwrap_err()
        .to_string()
        .contains("AI transaction revisions"));
    assert!(calls.lock().unwrap().is_empty());
}

fn photo_fixture(sdk: &mut Session) -> Result<tempfile::TempDir> {
    let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/sdk_contracts");
    fs::create_dir_all(&qa)?;
    let directory = tempfile::tempdir_in(qa)?;
    let path = directory.path().join("source.png");
    image::RgbaImage::from_pixel(1, 1, image::Rgba([120, 110, 100, 255])).save(&path)?;
    sdk.open(path)?;
    Ok(directory)
}

#[test]
fn exr_export_uses_float_backend_and_preserves_target_on_unsupported_effects() -> Result<()> {
    let (mut sdk, calls, _) = session(0, false);
    let directory = photo_fixture(&mut sdk)?;
    let target = directory.path().join("output.exr");
    fs::write(&target, b"previous output")?;
    calls.lock().unwrap().clear();
    let mut recipe = Recipe::default();
    recipe.params.hdr_enabled = true;
    recipe.params.hdr_max_ev = 3.;
    let options = || ExportOptions {
        path: target.clone(),
        format: "exr".into(),
        quality: 90,
    };
    for requested_ev in [0.5, 3.0] {
        recipe.params.hdr_max_ev = requested_ev;
        let exported = sdk.export(&recipe, options())?;
        let actual = exported.hdr_color_metadata.as_ref().unwrap();
        // The test renderer deliberately returns peak 8 even for requested EV .5.
        assert_eq!(actual.peak_linear, 8.0);
        assert_eq!(actual.reference_white_nits, 100.0);
        let json = serde_json::to_value(&exported)?;
        assert_eq!(json["hdrColorMetadata"]["peakLinear"], 8.0);
        assert_eq!(serde_json::from_value::<ExportResult>(json)?.hdr_color_metadata, exported.hdr_color_metadata);
        assert_eq!(exported.bytes_written, fs::metadata(&target)?.len());
    }
    let bytes = fs::read(&target)?;
    assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 0x01]);
    assert_eq!(*calls.lock().unwrap(), ["hdr-export", "hdr-export"]);
    let complete = bytes;
    recipe.params.makeup_lip_color = 1.;
    recipe.params.makeup_lip_amount = 50.;
    assert!(sdk.export(&recipe, options()).is_err());
    assert_eq!(fs::read(&target)?, complete);
    assert_eq!(*calls.lock().unwrap(), ["hdr-export", "hdr-export"]);
    recipe.params = AdjustParams::default();
    assert!(sdk
        .export(&recipe, options())
        .unwrap_err()
        .to_string()
        .contains("HDR enabled"));
    assert_eq!(fs::read(&target)?, complete);
    let sdr = sdk.export(&recipe, ExportOptions { path: target.with_extension("png"), format: "png".into(), quality: 90 })?;
    assert!(sdr.hdr_color_metadata.is_none());
    let json = serde_json::to_value(&sdr)?;
    assert!(json.get("hdrColorMetadata").is_none());
    assert!(serde_json::from_value::<ExportResult>(json)?.hdr_color_metadata.is_none());
    sdk.close();
    assert!(sdk.capabilities().renderer_identity.is_none());
    Ok(())
}

fn analysis_with_bank(bank: Vec<u8>) -> Arc<PhotoAnalysis> {
    Arc::new(PhotoAnalysis {
        context: pm_ai::AIContext::default(),
        source_width: 1,
        source_height: 1,
        proxy_width: 1,
        proxy_height: 1,
        person_count: 2,
        face_mask_rgba: None,
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [0, 1, -1, -1],
        person_previews: std::array::from_fn(|_| None),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    })
}

#[test]
fn analysis_upload_preserves_selected_mask_provenance() {
    let mut bank = vec![0; 68];
    bank[3] = 240;
    bank[17 + 3] = 127;
    let analysis = analysis_with_bank(bank);
    for (selected, coverage) in [(-1.0, 240), (1.0, 127)] {
        let (sdk, calls, _) = session(0, false);
        upload_analysis_to_engine(sdk.engine.as_deref().unwrap(), &analysis, selected, None).unwrap();
        assert_eq!(
            *calls.lock().unwrap(),
            [
                "semantics".to_owned(),
                format!("selected-face:{selected}:{coverage}")
            ]
        );
    }
}

fn masked_analysis(coverage: u8) -> Arc<PhotoAnalysis> {
    let mut bank = vec![0; 68];
    bank[3] = coverage;
    analysis_with_bank(bank)
}

fn render_count(calls: &Calls) -> usize {
    calls
        .lock()
        .unwrap()
        .iter()
        .filter(|call| *call == "render")
        .count()
}

#[test]
fn installed_analysis_replaces_settled_preview_once_for_the_same_recipe() {
    let (mut sdk, calls, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk).unwrap();
    let recipe = Recipe::default();
    let options = PreviewOptions::default();
    install_analysis(&mut sdk, masked_analysis(51)).unwrap();
    let first = sdk.render_preview(&recipe, options).unwrap();
    assert_eq!(first.rgba, [51, 19, 3, 255]);
    assert_eq!(
        sdk.render_preview(&recipe, options).unwrap().rgba,
        first.rgba
    );
    assert_eq!(
        render_count(&calls),
        1,
        "the accepted preview must be cached"
    );
    let key = sdk.sync.base_preview_cache.as_ref().unwrap().0.clone();
    let revision = sdk.retouch_revision.load(Ordering::Acquire);

    let replacement = masked_analysis(211);
    install_analysis(&mut sdk, replacement.clone()).unwrap();
    assert!(Arc::ptr_eq(
        sdk.doc.analysis.as_ref().unwrap(),
        &replacement
    ));
    assert_eq!(
        calls.lock().unwrap().last().unwrap(),
        "selected-face:-1:211"
    );
    assert_eq!(sdk.retouch_revision.load(Ordering::Acquire), revision);
    let updated = sdk.render_preview(&recipe, options).unwrap();
    assert_eq!(
        updated.rgba,
        [211, 19, 3, 255],
        "Some-to-Some analysis must replace stale mask pixels"
    );
    assert_eq!(render_count(&calls), 2);
    assert_eq!(sdk.sync.base_preview_cache.as_ref().unwrap().0, key);
    assert_eq!(
        sdk.render_preview(&recipe, options).unwrap().rgba,
        updated.rgba
    );
    assert_eq!(
        render_count(&calls),
        2,
        "the replacement preview must be cached again"
    );
}

#[test]
fn failed_analysis_upload_preserves_the_accepted_settled_preview() {
    let (mut sdk, calls, fail_mask_upload) = session(0, false);
    let _photo = photo_fixture(&mut sdk).unwrap();
    let recipe = Recipe::default();
    let options = PreviewOptions::default();
    let accepted = masked_analysis(51);
    install_analysis(&mut sdk, accepted.clone()).unwrap();
    let first = sdk.render_preview(&recipe, options).unwrap();
    assert_eq!(first.rgba, [51, 19, 3, 255]);
    assert_eq!(
        sdk.render_preview(&recipe, options).unwrap().rgba,
        first.rgba
    );
    assert_eq!(render_count(&calls), 1);
    let cached = sdk.sync.base_preview_cache.clone();

    fail_mask_upload.store(true, Ordering::Release);
    let error = install_analysis(&mut sdk, masked_analysis(211)).unwrap_err();
    assert_eq!(error.to_string(), "selected face mask upload failed");
    assert!(Arc::ptr_eq(sdk.doc.analysis.as_ref().unwrap(), &accepted));
    assert_eq!(sdk.sync.base_preview_cache, cached);
    assert_eq!(
        sdk.render_preview(&recipe, options).unwrap().rgba,
        first.rgba
    );
    assert_eq!(
        render_count(&calls),
        1,
        "failed installation must retain the accepted cache hit"
    );
}
