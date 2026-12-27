//! Foreground source opening, decode reuse and per-photo state installation.

use crate::session_state::SourceVersion;
use crate::*;

impl Session {
    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        self.open_source(
            path.as_ref(),
            true,
            pm_engine::raw_decode_cache::DecodePriority::Foreground,
            true,
        )
    }

    /// Desktop presents the source first; analysis-dependent renders join the analysis job.
    pub fn open_for_preview(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        self.open_source(
            path.as_ref(),
            false,
            pm_engine::raw_decode_cache::DecodePriority::Foreground,
            true,
        )
    }

    /// Batch export opens photos at `ExportNext` priority without polluting the UI's warm
    /// decoded-source LRU cache (`decoded_cache`) or eagerly restoring unpinned analysis
    /// before `pin_export_analysis` binds the export revision.
    pub fn open_for_export(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        let _export_vram = self.enter_export_vram_scope();
        if self.export_vram_plan().proactive_evict {
            let _ = self.evict_caches_for_low_vram_export(true);
        }
        self.open_source(
            path.as_ref(),
            false,
            pm_engine::raw_decode_cache::DecodePriority::ExportNext,
            false,
        )
    }

    fn open_source(
        &mut self,
        path: &Path,
        restore_analysis: bool,
        priority: pm_engine::raw_decode_cache::DecodePriority,
        populate_decoded_cache: bool,
    ) -> Result<LoadedPhotoInfo> {
        let _perf_scope = pm_ai::perf_trace::enter(self.trace_id());
        let started = Instant::now();
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        self.warmup.invalidate();
        self.cancel_retouch_preprocess();
        let _lease = self.cancel.enter(None)?;
        self.notify("open", "decode", 0.0);
        self.cancel.check()?;
        let DecodedSource {
            path,
            version,
            decoded,
            raw_meta,
            from_decode_cache,
        } = read_source(
            path,
            Some(&self.cache_hub.decoded_cache),
            &self.cache_hub,
            &self.cancel,
            priority,
        )?;
        self.cancel.check()?;
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        let upload_started = Instant::now();
        let mut info = super::metadata::loaded_photo_info(&path, &decoded, raw_meta.as_ref());
        let mut sha_hex = String::with_capacity(64);
        for b in version.sha256 {
            use std::fmt::Write;
            let _ = write!(&mut sha_hex, "{b:02x}");
        }
        info.source_sha256 = Some(sha_hex);
        self.notify("open", "upload", 0.6);
        self.cancel.check()?;
        let cancel = self.cancel.clone();
        let config = self.config.clone();
        let engine = self.ensure_engine()?;
        if engine.renderer_state()? == pm_render_contract::RendererState::Unavailable {
            engine.explicit_retry_renderer()?;
        }
        cancel.check()?;
        // Rayon workers do not inherit the export worker's thread-local catalog.
        let catalog = raw_meta.is_some().then(ModelCatalogSnapshot::capture_runtime);
        let readiness = || {
            let _catalog = match &catalog {
                Some(Ok(snapshot)) => Some(snapshot.enter()),
                Some(Err(error)) => anyhow::bail!("{error:#}"),
                None => None,
            };
            Self::check_raw_source(&config, engine, raw_meta.is_some())
        };
        let ready = if raw_meta.is_some() && config.backend != Backend::Cpu {
            let (loaded, ready) = rayon::join(|| engine.load_source(&decoded), readiness);
            loaded?;
            ready
        } else {
            engine.load_source(&decoded)?;
            readiness()
        };
        engine.set_creative_look_source(Some(&path), raw_meta.as_ref())?;
        info.raw_denoise_unavailable_reason = ready.err().map(|error| format!("{error:#}"));
        info.raw_denoise_ready = info.raw_denoise_unavailable_reason.is_none();
        if populate_decoded_cache && !from_decode_cache {
            self.cache_hub.decoded_cache.lock().unwrap_or_else(|e| e.into_inner())
                .insert(path.clone(), version, decoded.clone(), raw_meta.clone());
        }
        self.materials.document_opened()?;
        let (src_w, src_h) = (decoded.width, decoded.height);
        let prev_doc = self.doc.path.take().zip(self.doc.source_version());
        // Take the incoming handle before charging the outgoing one against the same L2 budget.
        let (reopening, analysis) = if !restore_analysis && self.config.pipeline_cache_slot == Some(PipelineCacheSlotKind::Ui) {
            let reopening = self.retouch.take_stashed_analysis(&path, version);
            let key = self.doc.analysis_version.as_ref().and_then(|v| v.shared_key);
            // A rapid switch can cancel GPU binding after the first frame. Preserve only the old key and Arc.
            let outgoing = key.zip(self.doc.analysis.take()).or_else(|| self.doc.reopening_analysis.take());
            // The preview queue may have skipped the intermediate photo entirely.
            if prev_doc.as_ref().is_some_and(|(p, v)| p == &path && *v == version) {
                (outgoing.or(reopening), None)
            } else {
                (reopening, outgoing)
            }
        } else {
            (None, None)
        };
        self.retouch.stash_outgoing_photo(
            prev_doc,
            analysis,
            self.cache_hub.ram_budgets().retouch_stash_bytes,
        );
        self.doc.clear();
        self.doc.reopening_analysis = reopening;
        self.latest_recipe = None;
        self.doc.path = Some(path.clone());
        self.doc.decoded = Some(decoded.clone());
        self.doc.source_stamp = Some(version.stamp);
        self.doc.source_sha256 = Some(version.sha256);
        self.doc.raw_color_meta = raw_meta;
        self.last_pyramid_digest = None;
        self.histogram_cache = None;
        *self
            .async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
        self.tools.reset_for_source(src_w, src_h);
        self.tools.ai_remove.unload_heavy_models();
        self.tools.local_ai_models.unload();
        self.retouch.trim_on_photo_switch();
        self.sync.reset_for_photo();
        #[cfg(feature = "wgpu-backend")]
        self.sync.raw_owned.source_loaded(decoded);

        let upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;
        let analysis_started = Instant::now();
        if restore_analysis {
            info.ai_analysis = self.restore_cached_analysis()?;
            if info.ai_analysis.is_none() {
                self.retouch.restore_stashed_photo(&path, version);
            }
        }
        let analysis_restore_ms = analysis_started.elapsed().as_secs_f64() * 1000.0;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[pm-sdk] open phases decode_ms={decode_ms:.2} upload_ms={upload_ms:.2} analysis_restore_ms={analysis_restore_ms:.2} total_ms={total_ms:.2} decoded_cache={from_decode_cache} analysis_cached={} analysis_deferred={}", info.ai_analysis.is_some(), !restore_analysis);
        if pm_ai::perf_trace::enabled() {
            pm_ai::perf_trace::emit(
                "sdk_open",
                &format!(
                    "decode_ms={decode_ms:.2} upload_ms={upload_ms:.2} analysis_restore_ms={analysis_restore_ms:.2} total_ms={total_ms:.2} cache_hit={from_decode_cache} analysis_cached={} analysis_deferred={}",
                    info.ai_analysis.is_some(),
                    !restore_analysis,
                ),
            );
        }
        self.notify("open", "ready", 1.0);
        self.events.emit(DomainEvent::PhotoOpened {
            path, width: info.width, height: info.height, is_raw: info.is_raw,
        });
        Ok(info)
    }

    fn restore_cached_analysis(&mut self) -> Result<Option<AnalysisSummary>> {
        use pm_ai::analyzer::AnalysisScope;
        if self.config.models_dir.is_none() || (self.cache_hub.store().is_none() && self.config.cache_dir.is_none()) {
            return Ok(None);
        }
        // Opening a photo does not require analysis. Only probe compatible scopes;
        // an explicit request still reports the original binding error.
        self.cancel.check()?;
        let Ok(catalog) = ModelCatalogSnapshot::capture() else {
            crate::runtime::analysis_models::retire_idle_analysis_models(&self.cache_hub.gpu_coordinator());
            return Ok(None);
        };
        let preferred = if catalog.validate_analysis(AnalysisScope::Full).is_ok() {
            AnalysisScope::Full
        } else {
            AnalysisScope::Base
        };
        let job = {
            let _guard = catalog.enter();
            self.prepare_analysis_job_with_scope(false, preferred, Default::default())?
        };
        for scope in [AnalysisScope::Full, AnalysisScope::Base] {
            if !preferred.satisfies(scope) {
                continue;
            }
            if let Some(outcome) = job.cached_outcome(scope)? {
                match self.commit_prepared_analysis(outcome) {
                    Ok(summary) => {
                        self.doc.open_analysis_install_id = Some(self.doc.analysis_install_id);
                        return Ok(Some(summary));
                    }
                    Err(error) => {
                        self.doc.analysis = None;
                        self.doc.analysis_scope = None;
                        self.doc.analysis_contract = None;
                        self.doc.analysis_version = None;
                        self.doc.analysis_payload_key = None;
                        return Err(error.context("restore cached analysis sidecars"));
                    }
                }
            }
        }
        Ok(None)
    }
}

pub(super) fn read_material(
    snapshot: &crate::execution::SourceSnapshot,
    hub: &cache_hub::SessionCacheHub,
    cancel: &CancellationToken,
) -> Result<crate::execution::SourceMaterial> {
    let source = read_source(
        &snapshot.path,
        None,
        hub,
        cancel,
        pm_engine::raw_decode_cache::DecodePriority::Foreground,
    )?;
    if source.version.stamp != snapshot.stamp
        || source.version.sha256 != snapshot.verified_source_id
        || super::materials::decoder_identity(&source.path) != snapshot.decoder_id
    {
        bail!("source changed during material restoration; reopen the photo");
    }
    Ok(crate::execution::SourceMaterial {
        source_id: source.version.sha256,
        decoder_id: snapshot.decoder_id,
        decoded: source.decoded,
        raw_metadata: source.raw_meta.map(Arc::new),
    })
}

pub(crate) fn source_stamp(path: &Path) -> Result<(u64, std::time::SystemTime)> {
    let m = fs::metadata(path)?;
    Ok((m.len(), m.modified()?))
}

struct DecodedSource {
    path: PathBuf,
    version: SourceVersion,
    decoded: Arc<pm_engine::DecodedImage>,
    raw_meta: Option<pm_engine::dcp::RawColorMeta>,
    from_decode_cache: bool,
}

/// Read a stable source without publishing it to the active document or renderer.
fn read_source(
    path: &Path,
    decoded_cache: Option<&std::sync::Mutex<DecodedLruCache>>,
    cache_hub: &cache_hub::SessionCacheHub,
    cancel: &CancellationToken,
    priority: pm_engine::raw_decode_cache::DecodePriority,
) -> Result<DecodedSource> {
    let path = fs::canonicalize(path).with_context(|| format!("open {}", path.display()))?;
    let stamp = source_stamp(&path)?;
    // A stamp only locates a candidate. Verify the bytes before promoting it.
    if let Some(cache) = decoded_cache.filter(|c| c.lock().unwrap_or_else(|e| e.into_inner()).has_candidate(&path, stamp)) {
        let version = SourceVersion { stamp, sha256: cache_hub.source_sha256(&path)? };
        cancel.check()?;
        let hit = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&path, version);
        if let Some((decoded, raw_meta)) = hit {
            if source_stamp(&path)? != stamp {
                bail!("source changed during decode; reopen the photo");
            }
            return Ok(DecodedSource { path, version, decoded, raw_meta, from_decode_cache: true });
        }
    }
    let entry = cache_hub.decode_source(&path, priority)?;
    cancel.check()?;
    if source_stamp(&path)? != stamp {
        bail!("source changed during decode; reopen the photo");
    }
    Ok(DecodedSource {
        path,
        version: SourceVersion { stamp, sha256: entry.source_sha256 },
        decoded: Arc::clone(&entry.image),
        raw_meta: entry.raw_meta.clone(),
        from_decode_cache: false,
    })
}
