//! Shared application boundary for all typed rendering commands.
use crate::*;
use execution::TypedRenderCommand;

impl Session {
    /// Shared numerical provenance; file/content digests are supplied by the existing cacheHub.
    #[cfg(test)]
    pub(crate) fn render_material_identity(&self, params: &AdjustParams, retouch_dir: Option<&Path>) -> Result<execution::ArtifactKey> {
        self.render_material_identity_with_analysis(params, retouch_dir, true)
    }

    /// L1/base material provenance independent of which downstream L2 ONNX stages are toggled on.
    /// Per-stage ONNX file digests are tracked independently by `RetouchRuntime::sync_model_digests`
    /// so activating a second retouch slider never evicts L1 base, ROI masks, or upstream stages.
    pub(crate) fn render_l1_material_identity(&self, uses_analysis: bool) -> Result<execution::ArtifactKey> {
        let source = self.doc.source_sha256.zip(self.doc.path.as_deref())
            .map(|(source, path)| (source, super::super::materials::decoder_identity(path)));
        let analysis = self.doc.analysis.as_ref().filter(|_| uses_analysis)
            .map(|a| self.cache_hub.analysis_component_digest_cached(a));
        let masks = *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner());
        let device = self.cache_hub.gpu_coordinator().device_key().canonical_uuid_or_key();
        let backend = self.engine.as_ref().map(|e| e.backend_identity().backend.as_str());
        let encoding = self.doc.decoded.as_ref().map(|d| (&d.format, d.as_shot_wb.as_ref()));
        let optical = self.sync.active_optical_lut.as_ref().map(|l| l.content_hash());
        Ok(crate::structured_hash::fast_artifact_key(
            "render/l1-material-scope",
            1,
            &(
                source,
                analysis,
                masks,
                self.doc.dcp_content_sha256,
                &self.doc.raw_color_meta,
                encoding,
                optical,
                self.doc.remove_ops_digest,
                device,
                backend,
            ),
        )?)
    }

    #[cfg(test)]
    pub(crate) fn render_material_identity_with_analysis(&self, params: &AdjustParams, retouch_dir: Option<&Path>, uses_analysis: bool) -> Result<execution::ArtifactKey> {
        let uses_analysis = uses_analysis || masks::skin_texture::requested(params);
        let source = self.doc.source_sha256.zip(self.doc.path.as_deref())
            .map(|(source, path)| execution::ArtifactKey::new("source/decode", 1,
                &[&source, &super::super::materials::decoder_identity(path)]).0);
        let analysis = self.doc.analysis.as_ref().filter(|_| uses_analysis)
            .map(|a| self.cache_hub.analysis_component_digest_cached(a));
        let masks = *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner());
        let models = self.cache_hub.active_retouch_model_digests(params, retouch_dir, true)?
            .context("active retouch model identity unavailable")?;
        let device = self.cache_hub.gpu_coordinator().device_key().canonical_uuid_or_key();
        let backend = self.engine.as_ref().map(|e| e.backend_identity().backend.as_str());
        let encoding = self.doc.decoded.as_ref().map(|d| (&d.format, d.as_shot_wb.as_ref()));
        let optical = self.sync.active_optical_lut.as_ref().map(|l| l.content_hash());
        let fields = serde_json::to_vec(&(source, analysis, masks, self.doc.dcp_content_sha256,
            &self.doc.raw_color_meta, encoding, optical, self.doc.remove_ops_digest, models, device, backend,
            self.tools.liquify.content_digest(), self.tools.repair.content_digest()))?;
        Ok(execution::ArtifactKey::new("render/material-scope", 1, &[&fields]))
    }

    /// Ephemeral preview cache identity that avoids synchronous multi-MB ONNX SHA-256 on first activation.
    pub(crate) fn render_preview_material_identity(&self, params: &AdjustParams, retouch_dir: Option<&Path>, uses_analysis: bool) -> Result<execution::ArtifactKey> {
        let uses_analysis = uses_analysis || masks::skin_texture::requested(params);
        let source = self.doc.source_sha256.zip(self.doc.path.as_deref())
            .map(|(source, path)| (source, super::super::materials::decoder_identity(path)));
        let analysis = self.doc.analysis.as_ref().filter(|_| uses_analysis)
            .map(|a| self.cache_hub.analysis_component_digest_cached(a));
        let masks = *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner());
        let models = self.cache_hub.active_retouch_model_identity_fast(params, retouch_dir)?;
        let device = self.cache_hub.gpu_coordinator().device_key().canonical_uuid_or_key();
        let backend = self.engine.as_ref().map(|e| e.backend_identity().backend.as_str());
        let encoding = self.doc.decoded.as_ref().map(|d| (&d.format, d.as_shot_wb.as_ref()));
        let optical = self.sync.active_optical_lut.as_ref().map(|l| l.content_hash());
        Ok(crate::structured_hash::fast_artifact_key(
            "render/preview-material-scope",
            1,
            &(
                source,
                analysis,
                masks,
                self.doc.dcp_content_sha256,
                &self.doc.raw_color_meta,
                encoding,
                optical,
                self.doc.remove_ops_digest,
                models,
                device,
                backend,
            ),
        )?)
    }

    pub(in crate::session) fn execute_render_request<C: TypedRenderCommand>(
        &mut self,
        recipe: &Recipe,
        context: RenderContext,
        command: C,
    ) -> Result<C::Output> {
        use pm_ai::portrait_trace as trace;
        let _trace = trace::enter(trace::start(self.doc.source_sha256));
        let started = trace::timer();
        trace::event("render_start", || serde_json::json!({
            "kind":format!("{:?}",context.kind),"neutral":context.neutral,"interactive":context.interactive,
            "width":context.requested_width,"height":context.requested_height,
            "installed_payload":self.doc.analysis_payload_key,
        }));
        self.materials.trace.clear();
        let _span_scope = pm_render_contract::span_timing::SpanRequestScope::start();
        let neutral = context.neutral;
        let kind = context.kind;
        let extent = [0, 0, context.requested_width, context.requested_height];
        let invocation = self.interceptors.begin(context.clone())?;
        let result = (|| {
            recipe.validate()?;
            let _retouch_catalog = if neutral {
                None
            } else {
                self.verify_retouch_request(&recipe.params)?
            };
            let snapshot = Arc::new(recipe.clone());
            if !neutral && kind != RenderKind::Export {
                self.latest_recipe = Some(snapshot.clone());
                pm_render_contract::span_timing::measure("request.preprocess", "backend.total", || {
                    self.schedule_retouch_preprocess_for_current_recipe(&snapshot)
                })?;
            }
            let exchange = pm_render_contract::span_timing::measure("request.materials", "backend.total", || {
                self.execute_material_stages(snapshot, context)
            })?;
            // Never reserve while producing or joining Base. Only legacy whole-frame exports
            // lack a finer dispatch boundary; WGPU yields inside the bounded producer.
            let _whole = if kind == RenderKind::Export && !(cfg!(feature = "wgpu-backend") && uses_wgpu_backend(self)) {
                runtime::work_admission::raster(&self.cache_hub.gpu_coordinator(), "whole_export", extent,
                    runtime::work_admission::Priority::Export, || self.cancel.check())?
            } else { None };
            let registry = self.materials.registry.clone();
            registry.execute_command(exchange, self, recipe, command)
        })();
        let mut completed = None;
        let result = invocation.finish(result, |value| {
            let outcome = C::outcome(value);
            completed = Some(outcome);
            outcome
        });
        if let Some(outcome) = completed {
            self.events.emit(DomainEvent::RenderCompleted {
                kind,
                width: outcome.width,
                height: outcome.height,
                gpu_ms: outcome.gpu_ms,
                total_ms: outcome.total_ms,
            });
        }
        trace::event("render_finish", || serde_json::json!({
            "request_ms":trace::ms(started), "installed_payload":self.doc.analysis_payload_key,
            "error":result.as_ref().err().map(|e|format!("{e:#}")),
        }));
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use execution::{CommandStage, StageState, TypedRenderCommand};

    struct CancelAfterPrepare(super::super::preview::PreviewCommand);
    impl TypedRenderCommand for CancelAfterPrepare {
        type Output = RenderedFrame;
        fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
            let state = self.0.execute(stage, session, recipe)?;
            if stage == CommandStage::Prepare { session.cancel.cancel(); }
            Ok(state)
        }
        fn finish(self, session: &mut Session) -> Result<RenderedFrame> { self.0.finish(session) }
        fn outcome(f: &RenderedFrame) -> RenderOutcome { super::super::preview::PreviewCommand::outcome(f) }
    }

    #[test]
    fn cancellation_after_real_prepare_is_traced_and_finalized_once() -> Result<()> {
        let (mut session, calls, _) = crate::backend_tests::session(0, false);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8");
        fs::create_dir_all(&root)?;
        let directory = tempfile::tempdir_in(root)?;
        let path = directory.path().join("cancel-source.png");
        image::RgbaImage::from_pixel(1, 1, image::Rgba([7, 19, 31, 255])).save(&path)?;
        session.open(path)?;
        let recipe = Recipe::default();
        let context = RenderContext { kind: RenderKind::Preview, requested_width: 1, requested_height: 1,
            interactive: false, neutral: false, retouch_active: false };
        let error = session.execute_render_request(&recipe, context, CancelAfterPrepare(
            super::super::preview::PreviewCommand::new(PreviewOptions::default(), false, false, Instant::now())
        )).unwrap_err();
        assert!(error.is::<SdkCancellation>());
        let trace = session.materials.trace.last().unwrap();
        assert_eq!(trace.stage_id, "RenderPixels");
        assert_eq!(trace.state, StageState::Failed(execution::MaterialError::Cancelled));
        assert!(trace.cache_lookups.is_empty());
        assert!(session.materials.active_exchange.is_none());
        assert!(session.sync.base_preview_cache.is_none());
        assert!(!calls.lock().unwrap().iter().any(|call| call == "render"));
        assert_eq!(session.render_metrics().failed_renders, 1);
        assert_eq!(session.render_metrics().total_renders, 0);
        Ok(())
    }
}
