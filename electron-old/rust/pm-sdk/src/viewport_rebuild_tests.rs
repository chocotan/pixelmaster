use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize};

#[test]
fn render_viewport_unified_path_handles_tiling_pan_overscan_and_never_wipes_global_histogram(
) -> Result<()> {
    struct CountingViewportBackend {
        identity: pm_render_contract::GpuIdentity,
        preview_calls: Arc<AtomicUsize>,
        region_calls: Arc<AtomicUsize>,
        preview_extents: Arc<std::sync::Mutex<Vec<(u32, u32)>>>,
        has_geometry: Arc<AtomicBool>,
    }
    impl pm_engine::backend::RawDenoiseBackend for CountingViewportBackend {}
    impl pm_engine::RenderBackend for CountingViewportBackend {
        fn backend_identity(&self) -> &pm_render_contract::GpuIdentity {
            &self.identity
        }
        fn renderer_state(&self) -> Result<pm_render_contract::RendererState> {
            Ok(pm_render_contract::RendererState::Ready)
        }
        fn load_source(&self, _: &pm_engine::DecodedImage) -> Result<()> {
            self.has_geometry.store(false, Ordering::Release);
            Ok(())
        }
        fn source_size(&self) -> Option<(u32, u32)> {
            Some((64, 48))
        }
        fn source_identity(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn output_size(&self, p: &AdjustParams) -> Result<(u32, u32)> {
            if (p.brow_thick != 0.0 || p.face_slim != 0.0)
                && !self.has_geometry.load(Ordering::Acquire)
            {
                anyhow::bail!("wgpu field requires an SDK-prepared geometry sidecar");
            }
            Ok((64, 48))
        }
        fn render_preview_rgba(
            &self,
            width: u32,
            height: u32,
            _: &AdjustParams,
        ) -> Result<pm_engine::Frame> {
            self.preview_calls.fetch_add(1, Ordering::Relaxed);
            self.preview_extents.lock().unwrap().push((width, height));
            Ok(pm_engine::Frame {
                width,
                height,
                rgba: vec![180; (width * height * 4) as usize],
                gpu_ms: 0.25,
                mip: 0,
            })
        }
        fn render_region_rgba(
            &self,
            ox: u32,
            oy: u32,
            width: u32,
            height: u32,
            _: &AdjustParams,
        ) -> Result<pm_engine::Frame> {
            self.region_calls.fetch_add(1, Ordering::Relaxed);
            let mut rgba = vec![0u8; (width * height * 4) as usize];
            for row in 0..height {
                for col in 0..width {
                    let i = (row as usize * width as usize + col as usize) * 4;
                    rgba[i] = ((ox + col) & 0xff) as u8;
                    rgba[i + 1] = ((oy + row) & 0xff) as u8;
                    rgba[i + 2] = 99;
                    rgba[i + 3] = 255;
                }
            }
            Ok(pm_engine::Frame {
                width,
                height,
                rgba,
                gpu_ms: 0.1,
                mip: 0,
            })
        }
        fn set_curve_points(&self, _: u8, _: &[(f32, f32)]) -> Result<()> {
            Ok(())
        }
        fn set_local_curve_points(&self, _: u8, _: u8, _: &[(f32, f32)]) -> Result<()> {
            Ok(())
        }
        fn set_face_mask_rgba(&self, _: u32, _: u32, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn set_selected_face_mask_rgba(&self, _: u32, _: u32, _: &[u8], _: f32) -> Result<()> {
            Ok(())
        }
        fn set_local_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn set_custom_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn set_custom_mask_document_for_crop(
            &self,
            _: pm_render_contract::CustomMaskDocument,
            _: Option<u8>,
            _: Option<CropSettings>,
        ) -> Result<Option<Vec<u8>>> {
            Ok(None)
        }
        fn set_geometry_anchors(&self, _: &[[[f32; 4]; 64]]) -> Result<()> {
            self.has_geometry.store(true, Ordering::Release);
            Ok(())
        }
        fn set_warp_field(&self, _: u32, _: u32, _: &[f32]) -> Result<()> {
            self.has_geometry.store(true, Ordering::Release);
            Ok(())
        }
        fn replace_automatic_inpaint_patches(&self, _: &[([u32; 4], &[u8])]) -> Result<()> {
            Ok(())
        }
        fn apply_remove_operation(&self, _: &pm_render_contract::RemoveOperation) -> Result<u64> {
            Ok(0)
        }
        fn remove_patch(&self, _: &pm_render_contract::RemoveOperation) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }
        fn remove_scores(&self, _: &pm_render_contract::RemoveOperation) -> Result<[f32; 48]> {
            Ok([0.0; 48])
        }
        fn export_rgba(&self, p: &AdjustParams) -> Result<pm_engine::Frame> {
            self.render_region_rgba(0, 0, 64, 48, p)
        }
        fn export_hdr_f32(&self, _: &AdjustParams) -> Result<pm_engine::hdr::HdrFrame> {
            unreachable!()
        }
        fn repair_state(&self) -> Result<(u64, u64, u64)> {
            Ok((0, 0, 0))
        }
        fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
            Ok(Vec::new())
        }
        fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
            Ok(Vec::new())
        }
        fn replace_inpaint_patches(&self, _: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> {
            Ok(())
        }
    }

    let dir = tempfile::tempdir()?;
    let img = dir.path().join("viewport_photo.png");
    image::RgbaImage::from_pixel(64, 48, image::Rgba([140, 120, 100, 255])).save(&img)?;
    let preview_calls = Arc::new(AtomicUsize::new(0));
    let region_calls = Arc::new(AtomicUsize::new(0));
    let preview_extents = Arc::new(std::sync::Mutex::new(Vec::new()));
    let has_geometry = Arc::new(AtomicBool::new(false));
    let mut sdk = Session::new(SdkConfig::default())?;
    sdk.engine = Some(Box::new(CountingViewportBackend {
        identity: pm_render_contract::GpuIdentity {
            backend: "wgpu-vulkan".into(),
            device_index: 1,
            name: "Mock Viewport GPU".into(),
            uuid: "GPU-9999".into(),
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
        preview_calls: Arc::clone(&preview_calls),
        region_calls: Arc::clone(&region_calls),
        preview_extents: Arc::clone(&preview_extents),
        has_geometry: Arc::clone(&has_geometry),
    }));
    sdk.open(&img)?;
    assert!(sdk.sync.last_params.is_none());
    assert!(sdk.doc.analysis.is_none());
    assert!(sdk.latest_recipe.is_none());

    let analysis_notifications = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&analysis_notifications);
    sdk.set_progress_handler(Some(Arc::new(move |progress| {
        if progress.operation == "analyze" {
            observed.fetch_add(1, Ordering::Relaxed);
        }
    })));
    // Missing configured models make an accidental geometry analysis fail immediately.
    sdk.config.models_dir = Some(dir.path().join("missing-models"));
    let mut geometry_recipe = Recipe::default();
    geometry_recipe.params.face_slim = 25.0;
    geometry_recipe.params.brow_thick = 74.0;
    geometry_recipe.params.rotate = 7.0;
    geometry_recipe.params.zoom = 1.1;
    for neutral in [false, true] {
        assert_eq!(
            sdk.output_size_for_recipe(&geometry_recipe, neutral)?,
            (64, 48)
        );
        assert!(sdk.sync.last_params.is_none());
        assert!(sdk.doc.analysis.is_none());
        assert!(sdk.latest_recipe.is_none());
    }
    assert_eq!(analysis_notifications.load(Ordering::Relaxed), 0);
    assert_eq!(preview_calls.load(Ordering::Relaxed), 0);
    assert_eq!(region_calls.load(Ordering::Relaxed), 0);
    assert!(sdk.sync.last_geometry_sig.is_empty());
    assert!(sdk.sync.last_curves_sig.is_empty());
    sdk.config.models_dir = None;
    sdk.set_progress_handler(None);

    let recipe = Recipe::default();

    let hist0 = sdk.compute_global_histogram(&recipe)?;
    assert_eq!(hist0.mip_level, 3);
    assert!(!hist0.source_digest.is_empty());
    assert!(!hist0.recipe_digest.is_empty());
    assert!(!hist0.geometry_digest.is_empty());
    assert!(hist0.bins_luma.iter().sum::<u32>() > 0);
    let exact_extent = ViewportJob::for_full_canvas(
        pm_render_contract::RenderExtent::unchecked(64, 48),
        pm_render_contract::RenderExtent::unchecked(31, 23),
        RenderFidelity::ExactSettled,
    );
    let exact = sdk.render_viewport(&recipe, exact_extent, None)?;
    assert_eq!((exact.width, exact.height), (31, 23));
    assert_eq!(preview_extents.lock().unwrap().last(), Some(&(31, 23)));
    let previews_after_hist = preview_calls.load(Ordering::Relaxed);

    let vp_zoom = ViewportJob::for_region(
        pm_render_contract::RenderExtent::unchecked(64, 48),
        ViewportRect::new(12, 10, 16, 12),
        pm_render_contract::RenderExtent::unchecked(24, 20),
        4,
        8,
        RenderFidelity::InteractiveApprox,
    );
    let plan = vp_zoom.validate_and_plan()?;
    assert_eq!(plan.render_rect, ViewportRect::new(8, 6, 24, 20));
    assert_eq!(plan.algorithm_padded_rect, ViewportRect::new(0, 0, 40, 34));
    let zoom_res = sdk.render_viewport(&recipe, vp_zoom, None)?;
    assert_eq!(zoom_res.width, 24);
    assert_eq!(zoom_res.height, 20);
    assert_eq!(&zoom_res.pixels[..4], &[8, 6, 99, 255]);
    assert_eq!(
        &zoom_res.pixels[zoom_res.pixels.len() - 4..],
        &[31, 25, 99, 255]
    );
    assert!(!zoom_res.execution_contract.disk_cache_eligible);
    assert_eq!(zoom_res.execution_contract.viewport_backend, "wgpu-vulkan");
    assert_eq!(preview_calls.load(Ordering::Relaxed), previews_after_hist);
    assert!(region_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(sdk.cached_global_histogram(), Some(hist0.clone()));

    let _reg = sdk.render_region(&recipe, 4, 4, 16, 16, false)?;
    assert_eq!(sdk.cached_global_histogram(), Some(hist0.clone()));
    assert_eq!(preview_calls.load(Ordering::Relaxed), previews_after_hist);

    let mut vp_tiled = ViewportJob::for_full_canvas(
        pm_render_contract::RenderExtent::unchecked(64, 48),
        pm_render_contract::RenderExtent::unchecked(64, 48),
        RenderFidelity::ExactSettled,
    );
    vp_tiled.max_texture_edge = 32;
    let tiled_plan = vp_tiled.validate_and_plan()?;
    assert!(tiled_plan.needs_interior_tiling);
    let region_calls_before_tiled = region_calls.load(Ordering::Relaxed);
    let tiled_res = sdk.render_viewport(&recipe, vp_tiled, None)?;
    assert_eq!(tiled_res.width, 64);
    assert_eq!(tiled_res.height, 48);
    assert!(tiled_res.execution_contract.tiled_execution);
    assert!(tiled_res.execution_contract.disk_cache_eligible);
    assert!(region_calls.load(Ordering::Relaxed) >= region_calls_before_tiled + 4);
    assert_eq!(tiled_res.pixels.len(), 64 * 48 * 4);
    for row in 0..48usize {
        for col in 0..64usize {
            let offset = (row * 64 + col) * 4;
            assert_eq!(
                &tiled_res.pixels[offset..offset + 4],
                &[col as u8, row as u8, 99, 255]
            );
        }
    }
    Ok(())
}

#[cfg(feature = "wgpu-backend")]
#[test]
#[ignore = "requires a real GPU; run explicitly for device viewport QA"]
fn real_wgpu_brow_thick_render_viewport_succeeds_without_prior_sidecar() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let img = dir.path().join("brow_thick.png");
    image::RgbaImage::from_pixel(64, 48, image::Rgba([140, 120, 100, 255])).save(&img)?;
    let mut sdk = Session::new(SdkConfig {
        backend: Backend::Cpu,
        render_backend: Some(RenderBackendKind::Wgpu),
        ..Default::default()
    })?;
    sdk.open(&img)?;
    let mut recipe = Recipe::default();
    recipe.params.brow_thick = 74.0;
    recipe.params.face_slim = 17.0;
    let (full_w, full_h) = sdk.output_size_for_recipe(&recipe, false)?;
    assert_eq!((full_w, full_h), (64, 48));
    let job = ViewportJob::for_full_canvas(
        pm_render_contract::RenderExtent::unchecked(full_w, full_h),
        pm_render_contract::RenderExtent::unchecked(64, 48),
        RenderFidelity::InteractiveApprox,
    );
    let rendered = sdk.render_viewport(&recipe, job, None)?;
    assert_eq!((rendered.width, rendered.height), (64, 48));
    assert!(sdk.engine.as_ref().is_some());
    Ok(())
}
