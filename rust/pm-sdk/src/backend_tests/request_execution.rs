use super::*;
use crate::execution::{CacheAccess, StageState};

fn stages(session: &Session) -> Vec<&'static str> {
    session
        .materials
        .trace
        .iter()
        .map(|stage| stage.stage_id)
        .collect()
}

fn assert_registered(session: &Session) {
    let ids: std::collections::HashSet<_> = session.materials.registry.registered_components()
        .map(|stage| stage.id).collect();
    assert_eq!(ids.len(), 12 + 7 + crate::retouch::COUNT);
    assert!(session.materials.trace.iter().all(|stage| ids.contains(stage.stage_id)));
    assert!(session.materials.active_exchange.is_none(), "request must release its active Exchange");
}

#[test]
fn all_render_entries_and_export_share_real_source_materials() -> Result<()> {
    let (mut sdk, _, _) = session(0, false);
    let photo = photo_fixture(&mut sdk)?;
    let original = sdk.doc.decoded.clone().unwrap();
    let mut recipe = Recipe::default();
    sdk.render_preview(&recipe, PreviewOptions::default())?;
    let expected = stages(&sdk);
    assert_eq!(expected.len(), 19);
    assert_registered(&sdk);
    assert!(matches!(
        sdk.materials.trace[2].state,
        StageState::Ready {
            access: CacheAccess::Produced,
            ..
        }
    ));
    let source = match sdk.materials.trace[2].state {
        StageState::Ready { artifact, .. } => artifact,
        _ => panic!("ReadFile must bind a real source"),
    };
    recipe.params.exposure = 1.25;
    sdk.render_preview(&recipe, PreviewOptions::default())?;
    assert_eq!(stages(&sdk), expected);
    assert!(
        matches!(sdk.materials.trace[2].state, StageState::Ready { access: CacheAccess::Hit, artifact, .. } if artifact == source)
    );
    assert!(Arc::ptr_eq(sdk.doc.decoded.as_ref().unwrap(), &original));
    sdk.render_region(&recipe, 0, 0, 1, 1, false)?;
    assert_eq!(stages(&sdk), expected);
    let extent = pm_render_contract::RenderExtent::unchecked(1, 1);
    sdk.render_viewport(
        &recipe,
        ViewportJob::for_full_canvas(extent, extent, RenderFidelity::ExactSettled),
        None,
    )?;
    assert_registered(&sdk);
    let viewport_stages = stages(&sdk);
    assert_eq!(&viewport_stages[..14], &expected[..14]);
    assert_eq!(&viewport_stages[viewport_stages.len() - 5..], &expected[14..]);
    let editing = sdk.latest_recipe.as_ref().unwrap().clone();
    sdk.render_preview(&recipe, PreviewOptions { neutral_compare: true, ..Default::default() })?;
    assert_registered(&sdk);
    assert_eq!(stages(&sdk), expected);
    assert!(Arc::ptr_eq(sdk.latest_recipe.as_ref().unwrap(), &editing));
    let mut export_recipe = recipe.clone();
    export_recipe.params.exposure = 2.0;
    sdk.export(
        &export_recipe,
        ExportOptions {
            path: photo.path().join("result.png"),
            format: "png".into(),
            quality: 90,
            ..Default::default()
        },
    )?;
    assert_eq!(stages(&sdk), expected);
    assert!(
        Arc::ptr_eq(sdk.latest_recipe.as_ref().unwrap(), &editing),
        "export must not replace the editing target"
    );
    assert!(Arc::ptr_eq(sdk.doc.decoded.as_ref().unwrap(), &original));
    assert_eq!(sdk.render_metrics().total_renders, 6);
    sdk.close();
    assert!(sdk.pipeline_diagnostics().is_empty());
    Ok(())
}

#[test]
fn installed_analysis_is_shared_and_same_model_replacement_invalidates_real_material() -> Result<()>
{
    use crate::execution::{AnalysisRequest, InstalledAnalysisContract, MaterialQuality};
    fn install(sdk: &mut Session, analysis: Arc<PhotoAnalysis>) -> Result<()> {
        install_analysis(sdk, analysis.clone())?;
        sdk.doc.analysis_contract = Some(InstalledAnalysisContract::new(
            sdk.doc.source_sha256.unwrap(),
            AnalysisRequest {
                model_id: [7; 32],
                preprocess_id: [8; 32],
                quality: MaterialQuality::Exact,
                required: false,
            },
            sdk.cache_hub.analysis_component_digest_cached(&analysis),
            crate::execution::analysis_resident_bytes(&analysis),
            &analysis,
        )?);
        Ok(())
    }
    let (mut sdk, _, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk)?;
    let first = masked_analysis(51);
    install(&mut sdk, first.clone())?;
    let mut recipe = Recipe::default();
    sdk.render_preview(&recipe, PreviewOptions::default())?;
    let old_artifact = match sdk.materials.trace[5].state {
        StageState::Ready {
            access: CacheAccess::Produced,
            artifact,
            ..
        } => artifact,
        _ => panic!("combined analysis must acquire the installed real material"),
    };
    recipe.params.exposure = 0.5;
    sdk.render_preview(&recipe, PreviewOptions::default())?;
    assert!(
        matches!(sdk.materials.trace[5].state, StageState::Ready { access: CacheAccess::Hit, artifact, .. } if artifact == old_artifact)
    );
    assert!(Arc::ptr_eq(sdk.doc.analysis.as_ref().unwrap(), &first));
    let replacement = masked_analysis(211);
    install(&mut sdk, replacement.clone())?;
    let result = sdk.render_preview(&recipe, PreviewOptions::default())?;
    assert_eq!(result.rgba[0], 211);
    assert!(matches!(
        sdk.materials.trace[2].state,
        StageState::Ready {
            access: CacheAccess::Hit,
            ..
        }
    ));
    assert!(
        matches!(sdk.materials.trace[5].state, StageState::Ready { access: CacheAccess::Produced, artifact, .. } if artifact != old_artifact)
    );
    assert!(Arc::ptr_eq(
        sdk.doc.analysis.as_ref().unwrap(),
        &replacement
    ));
    assert_eq!(first.local_tone_bank.as_ref().unwrap()[3], 51);
    Ok(())
}

#[test]
fn installed_source_larger_than_retention_quota_still_opens_and_renders_small_preview() -> Result<()>
{
    let (mut sdk, calls, _) = session(0, false);
    sdk.materials.cache = Arc::new(crate::execution::CacheManager::new(1, 2));
    let _photo = photo_fixture(&mut sdk)?;
    let original = sdk.doc.decoded.clone().unwrap();
    assert!(original.pixels_f16.len() > 1);
    assert!(sdk.doc.analysis.is_none());
    assert!(sdk.config.models_dir.is_none());
    let mut recipe = Recipe::default();
    for exposure in [0.0, 1.0] {
        recipe.params.exposure = exposure;
        let frame = sdk.render_preview(&recipe, PreviewOptions::default())?;
        assert_eq!((frame.width, frame.height), (1, 1));
        assert!(Arc::ptr_eq(sdk.doc.decoded.as_ref().unwrap(), &original));
        assert_eq!(sdk.materials.cache.resident_bytes(), 0);
        let diagnostics = serde_json::to_value(sdk.pipeline_diagnostics())?;
        for stage in [2, 3, 4] {
            assert_eq!(
                diagnostics[stage]["result"]["details"]["access"],
                "borrowed"
            );
            if stage != 2 { assert_eq!(diagnostics[stage]["cacheLookups"], serde_json::json!([])); }
        }
        assert!(matches!(
            sdk.materials.trace[5].state,
            StageState::Identity(_)
        ));
    }
    assert_eq!(render_count(&calls), 2);
    assert_eq!(
        calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| *call == "source")
            .count(),
        1
    );
    Ok(())
}

#[test]
fn invalid_recipe_closes_each_entered_render_lifecycle_once() -> Result<()> {
    let (mut sdk, calls, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk)?;
    let mut invalid = Recipe::default();
    invalid.version = 0;
    assert!(sdk
        .render_preview(&invalid, PreviewOptions::default())
        .is_err());
    assert!(sdk.render_region(&invalid, 0, 0, 1, 1, false).is_err());
    let extent = pm_render_contract::RenderExtent::unchecked(1, 1);
    assert!(sdk
        .render_viewport(
            &invalid,
            ViewportJob::for_full_canvas(extent, extent, RenderFidelity::ExactSettled),
            None,
        )
        .is_err());
    let metrics = sdk.render_metrics();
    assert_eq!(metrics.failed_renders, 3);
    assert_eq!(metrics.total_renders, 0);
    assert_eq!(render_count(&calls), 0);
    Ok(())
}

#[test]
fn base_hits_skip_only_pixels_and_false_bindings_recompute() -> Result<()> {
    let (mut sdk, calls, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk)?;
    let recipe = Recipe::default();
    let frame = sdk.render_preview(&recipe, PreviewOptions::default())?;
    assert_eq!(render_count(&calls), 1);
    let produced = sdk.materials.trace.iter().find(|t| t.stage_id == "RenderPixels").unwrap().clone();
    assert!(matches!(produced.state, StageState::Ready { access: CacheAccess::Produced, .. }));
    assert_eq!(produced.materials.lookups.len(), 1);
    assert_eq!(produced.materials.outputs[0].id(), sdk.sync.base_preview_artifact);
    if let crate::execution::LookupRequest::Native { key, .. } = &produced.materials.lookups[0].request {
        assert_eq!(key["key"], sdk.sync.base_preview_cache.as_ref().unwrap().0);
    } else { panic!("base cache must trace its native lookup key"); }
    for _ in 0..2 {
        let hit = sdk.render_preview(&recipe, PreviewOptions::default())?;
        assert_eq!(hit.rgba, frame.rgba);
        assert_eq!(hit.histogram_luma, frame.histogram_luma);
        assert_eq!(render_count(&calls), 1);
        let render = sdk.materials.trace.iter().find(|t| t.stage_id == "RenderPixels").unwrap();
        assert_eq!(render.cache_lookups, vec![CacheAccess::Hit]);
        assert_eq!(render.materials.lookups[0].request, produced.materials.lookups[0].request);
        assert_eq!(render.materials.outputs, produced.materials.outputs);
        assert_eq!(render.materials.lookups[0].output, Some(produced.materials.outputs[0].clone()));
        assert!(matches!(render.state, StageState::Ready { access: CacheAccess::Hit, .. }));
        assert!(sdk.materials.trace.iter().any(|t| t.stage_id == "Histogram" && matches!(t.state, StageState::Completed { .. })));
        assert_registered(&sdk);
    }
    sdk.sync.base_preview_cache.as_mut().unwrap().3.pop();
    let recomputed = sdk.render_preview(&recipe, PreviewOptions::default())?;
    assert_eq!(recomputed.rgba, frame.rgba);
    assert_eq!(render_count(&calls), 2, "FalseHit: matching key cannot bind truncated pixels");
    assert_eq!(sdk.materials.trace.iter().find(|t| t.stage_id == "RenderPixels").unwrap().cache_lookups,
        vec![CacheAccess::Produced]);
    sdk.sync.base_preview_cache.as_mut().unwrap().1 += 1;
    assert_eq!(sdk.render_preview(&recipe, PreviewOptions::default())?.rgba, frame.rgba);
    assert_eq!(render_count(&calls), 3, "FalseHit: output extent must match the material contract");
    Ok(())
}

#[test]
fn cache_disabled_requests_and_identity_stages_have_no_lookup_key() -> Result<()> {
    let (mut sdk, _, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk)?;
    for (interactive, neutral_compare) in [(true, false), (false, true)] {
        sdk.render_preview_with_flags(&Recipe::default(), PreviewOptions {
            neutral_compare, ..PreviewOptions::default()
        }, interactive, false)?;
        let render = sdk.materials.trace.iter().find(|t| t.stage_id == "RenderPixels").unwrap();
        assert!(render.cache_lookups.is_empty());
        assert!(render.materials.lookups.is_empty());
        assert_eq!(render.materials.outputs.len(), 1);
        assert!(render.materials.outputs[0].id().is_some());
        let json = serde_json::to_value(sdk.pipeline_diagnostics())?;
        for (trace, diagnostic) in sdk.materials.trace.iter().zip(json.as_array().unwrap()) {
            if matches!(trace.state, StageState::Identity(_)) {
                assert_eq!(diagnostic["cacheLookups"], serde_json::json!([]));
                assert_eq!(diagnostic["materials"]["lookups"], serde_json::json!([]));
                assert_eq!(diagnostic["materials"]["outputs"], serde_json::json!([]));
            }
        }
    }
    Ok(())
}

#[test]
fn numerical_content_keys_ignore_request_versions_and_reject_changed_dependencies() -> Result<()> {
    let (mut sdk, _, _) = session(0, false);
    let directory = photo_fixture(&mut sdk)?;
    let recipe = Recipe::default();
    let options = PreviewOptions::default();
    let key = sdk.base_cache_key(&recipe, 1, 1, options)?;
    sdk.retouch_revision.fetch_add(1, Ordering::AcqRel);
    assert_eq!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    let mut changed = recipe.clone();
    changed.params.exposure = f32::from_bits(1);
    assert_ne!(sdk.base_cache_key(&changed, 1, 1, options)?, key);
    sdk.doc.custom_masks_digest.lock().unwrap()[0] ^= 1;
    assert_ne!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    sdk.doc.custom_masks_digest.lock().unwrap()[0] ^= 1;
    sdk.doc.remove_ops_digest[0] ^= 1;
    assert_ne!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    sdk.doc.remove_ops_digest[0] ^= 1;
    sdk.doc.dcp_content_sha256 = Some([99; 32]);
    assert_ne!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    sdk.doc.dcp_content_sha256 = None;
    sdk.doc.source_sha256.as_mut().unwrap()[0] ^= 1;
    assert_ne!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    sdk.doc.source_sha256.as_mut().unwrap()[0] ^= 1;
    assert_eq!(sdk.base_cache_key(&recipe, 1, 1, options)?, key);
    let models = directory.path().join("model-identity-fixture");
    fs::create_dir_all(&models)?;
    let model = pm_ai::model_paths::resolve_retouch_paths(&models, crate::retouch::STAGE_SPECS[0].preset.key()).model;
    fs::create_dir_all(model.parent().unwrap())?;
    fs::write(&model, b"synthetic identity A; never loaded")?;
    let inactive = AdjustParams::default();
    let before = sdk.render_material_identity(&inactive, Some(&models))?;
    fs::write(&model, b"synthetic identity B; never loaded")?;
    assert_eq!(sdk.render_material_identity(&inactive, Some(&models))?, before);
    let active = AdjustParams { retouch_textured_smooth: 35.0, ..inactive };
    let active_before = sdk.render_material_identity(&active, Some(&models))?;
    fs::write(&model, b"synthetic identity C; never loaded")?;
    assert_ne!(sdk.render_material_identity(&active, Some(&models))?, active_before);
    fs::remove_file(&model)?;
    assert_eq!(sdk.render_material_identity(&inactive, Some(&models))?, before);
    assert!(sdk.render_material_identity(&active, Some(&models)).is_err());
    fs::create_dir_all(&model)?; // Unused non-file paths must not be opened or hashed.
    assert_eq!(sdk.render_material_identity(&inactive, Some(&models))?, before);
    Ok(())
}

#[test]
fn model_scope_uses_only_enabled_stages_and_deduplicates_shared_presets() -> Result<()> {
    let (mut sdk, _, _) = session(0, false);
    let directory = photo_fixture(&mut sdk)?;
    let models = directory.path().join("active-model-scope");
    fs::create_dir_all(&models)?;
    let write_model = |preset: pm_ai::retouch_endpoint::RetouchPreset, bytes: &[u8]| -> Result<PathBuf> {
        let path = pm_ai::model_paths::resolve_retouch_paths(&models, preset.key()).model;
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(&path, bytes)?;
        Ok(path)
    };
    use crate::retouch::StageId;
    let active = write_model(StageId::FaceTexturedSmooth.spec().preset, b"active A")?;
    let inactive = write_model(StageId::FaceSkinUnify.spec().preset, b"inactive A")?;
    sdk.config.retouch_models_dir = Some(models.clone());
    let mut recipe = Recipe::default();
    recipe.params.retouch_textured_smooth = 25.0;
    let key = sdk.base_cache_key(&recipe, 1, 1, PreviewOptions::default())?;
    let scope = sdk.render_material_identity(&recipe.params, Some(&models))?;
    fs::write(&inactive, b"inactive B")?;
    assert_eq!(sdk.base_cache_key(&recipe, 1, 1, PreviewOptions::default())?, key);
    fs::remove_file(&inactive)?;
    assert_eq!(sdk.render_material_identity(&recipe.params, Some(&models))?, scope);
    #[cfg(unix)] {
        use std::os::unix::fs::PermissionsExt;
        fs::write(&inactive, b"unreadable unused model")?;
        fs::set_permissions(&inactive, fs::Permissions::from_mode(0o000))?;
        assert_eq!(sdk.render_material_identity(&recipe.params, Some(&models))?, scope);
        fs::set_permissions(&inactive, fs::Permissions::from_mode(0o600))?;
    }
    fs::write(&active, b"active B")?;
    assert_ne!(sdk.base_cache_key(&recipe, 1, 1, PreviewOptions::default())?, key);
    assert_ne!(sdk.render_material_identity(&recipe.params, Some(&models))?, scope);
    write_model(StageId::HairFlyaway.spec().preset, b"qsf producer")?;
    write_model(StageId::HairStrand.spec().preset, b"hair strand producer")?;
    let shared = AdjustParams { retouch_hair_flyaway: 10.0, retouch_hair_strand: 20.0, ..AdjustParams::default() };
    let map = sdk.cache_hub.active_retouch_model_digests(&shared, Some(&models), true)?.unwrap();
    assert_eq!(map.len(), 2, "each enabled hair flyaway stage tracks its own preset");
    assert!(map.contains_key(StageId::HairFlyaway.spec().preset.key()));
    assert!(map.contains_key(StageId::HairStrand.spec().preset.key()));
    Ok(())
}

#[test]
fn base_keys_track_only_consumed_analysis_and_keep_native_masks_strict() -> Result<()> {
    let (mut sdk, _, _) = session(0, false);
    let _photo = photo_fixture(&mut sdk)?;
    let mut recipes = vec![Recipe::default(); 6];
    recipes[1].params.exposure = 1.0;
    recipes[2].params.eye_size = 25.0;
    recipes[3].params.skin_smooth = 50.0;
    recipes[4].params.lt_mask = 1.0;
    recipes[4].params.lt_exposure = 0.5;
    recipes[5].params.hair_color_preset = 1.0;
    recipes[5].params.hair_color_amount = 50.0;
    install_analysis(&mut sdk, masked_analysis(51))?;
    let options = PreviewOptions::default();
    let before: Vec<_> = recipes.iter().map(|recipe| sdk.base_cache_key(recipe, 1, 1, options)).collect::<Result<_>>()?;
    install_analysis(&mut sdk, masked_analysis(211))?;
    for (index, recipe) in recipes.iter().enumerate() {
        let after = sdk.base_cache_key(recipe, 1, 1, options)?;
        if index < 2 {
            assert_eq!(after, before[index], "unconsumed analysis is not a palette/base dependency");
        } else {
            assert_ne!(after, before[index], "geometry, native masks, local semantics and overlays require actual analysis identity");
        }
    }
    Ok(())
}

#[test]
fn numerical_error_and_cancel_trace_close_request_without_publishing() -> Result<()> {
    let (mut sdk, calls, _) = session(2, false);
    let _photo = photo_fixture(&mut sdk)?;
    assert!(sdk.render_preview(&Recipe::default(), PreviewOptions::default()).is_err());
    let failed = sdk.materials.trace.last().unwrap();
    assert_eq!(failed.stage_id, "RenderPixels");
    assert!(matches!(failed.state, StageState::Failed(crate::execution::MaterialError::ProducerFailed(_))));
    assert_eq!(failed.cache_lookups, vec![CacheAccess::Produced]);
    assert_eq!(render_count(&calls), 2);
    assert!(sdk.sync.base_preview_cache.is_none());
    assert_registered(&sdk);
    assert_eq!(sdk.render_metrics().failed_renders, 1);
    Ok(())
}
