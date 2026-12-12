//! Foreground source opening, decode reuse and per-photo state installation.

use crate::*;

impl Session {
    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        let started = Instant::now();
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        self.warmup.invalidate();
        self.cancel_retouch_preprocess();
        let _lease = self.cancel.enter(None)?;
        self.notify("open", "decode", 0.0);
        self.cancel.check()?;
        let DecodedSource {
            path,
            before,
            decoded,
            raw_meta,
            source_sha256,
            from_decode_cache,
        } = read_source(
            path.as_ref(),
            &mut self.decoded_cache,
            &self.cache_hub,
            &self.cancel,
        )?;
        self.cancel.check()?;
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        let upload_started = Instant::now();
        let mut info = super::metadata::loaded_photo_info(&path, &decoded, raw_meta.as_ref());
        self.notify("open", "upload", 0.6);
        self.cancel.check()?;
        let cancel = self.cancel.clone();
        let engine = self.ensure_engine()?;
        if engine.renderer_state()? == pm_render_contract::RendererState::Unavailable {
            engine.explicit_retry_renderer()?;
        }
        cancel.check()?;
        engine.load_source(&decoded)?;
        if !from_decode_cache {
            self.decoded_cache
                .insert(path.clone(), before, decoded.clone(), raw_meta.clone());
        }
        self.materials.document_opened()?;
        let (src_w, src_h) = (decoded.width, decoded.height);
        let prev_doc = self.doc.path.take().zip(self.doc.source_stamp.take());
        // P1-5 step 1: Stash outgoing preview L2 bounded by host-RAM quota without touching other photos.
        self.retouch
            .stash_outgoing_photo(prev_doc, self.cache_hub.ram_budgets().retouch_stash_bytes);
        self.doc.clear();
        self.latest_recipe = None;
        self.doc.path = Some(path.clone());
        self.doc.decoded = Some(decoded.clone());
        self.doc.source_stamp = Some(before);
        self.doc.source_sha256 = Some(source_sha256);
        self.doc.raw_color_meta = raw_meta;
        self.last_pyramid_digest = None;
        self.histogram_cache = None;
        *self
            .async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
        self.tools.reset_for_source(src_w, src_h);
        self.tools.ai_remove.unload_heavy_models();
        self.sync.reset_for_photo();
        #[cfg(feature = "wgpu-backend")]
        self.sync.raw_owned.source_loaded(decoded);

        let upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;
        let analysis_started = Instant::now();
        // P1-5 step 2: Restore persistent semantic analysis (`PMAIC11`) BEFORE L2 retouch restore.
        if let (Some(models), Some(doc_path)) = (&self.config.models_dir, &self.doc.path) {
            if let Some(key) = self.cache_hub.analysis_cache_key_cached(doc_path, models) {
                let restored_analysis = self
                    .cache_hub
                    .store()
                    .and_then(|s| analysis_cache::read_from_store(s, &key))
                    .or_else(|| {
                        self.config
                            .cache_dir
                            .as_ref()
                            .and_then(|cache| analysis_cache::read_in(&key, cache))
                    });
                if let Some(analysis) = restored_analysis {
                    let summary = analysis_summary(&analysis, true);
                    match install_analysis(self, Arc::new(analysis)) {
                        Ok(()) => {
                            self.remember_analysis_contract(key.modelset_digest())?;
                            info.ai_analysis = Some(summary);
                        }
                        Err(error) => {
                            self.doc.analysis = None;
                            self.doc.analysis_payload_key = None;
                            return Err(error.context("restore cached analysis sidecars"));
                        }
                    }
                }
            }
        }
        // P1-5 step 3: Only after `source` + `analysis` match, restore stashed in-memory preview L2.
        self.retouch.restore_stashed_photo(&path, before);
        let analysis_restore_ms = analysis_started.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[pm-sdk] open phases decode_ms={decode_ms:.2} upload_ms={upload_ms:.2} analysis_restore_ms={analysis_restore_ms:.2} total_ms={:.2} decoded_cache={from_decode_cache} analysis_cached={}", started.elapsed().as_secs_f64() * 1000.0, info.ai_analysis.is_some());
        info.raw_denoise_unavailable_reason = self.raw_denoise_readiness().err().map(|error| format!("{error:#}"));
        info.raw_denoise_ready = info.raw_denoise_unavailable_reason.is_none();
        self.notify("open", "ready", 1.0);
        if let Some(p) = self.doc.path.clone() {
            self.events.emit(DomainEvent::PhotoOpened {
                path: p,
                width: info.width,
                height: info.height,
                is_raw: info.is_raw,
            });
        }
        Ok(info)
    }
}

pub(super) fn read_material(
    snapshot: &crate::execution::SourceSnapshot,
    hub: &cache_hub::SessionCacheHub,
    cancel: &CancellationToken,
) -> Result<crate::execution::SourceMaterial> {
    let source = read_source(
        &snapshot.path,
        &mut DecodedLruCache::with_capacity(0),
        hub,
        cancel,
    )?;
    if source.before != snapshot.stamp
        || source.source_sha256 != snapshot.verified_source_id
        || super::materials::decoder_identity(&source.path) != snapshot.decoder_id
    {
        bail!("source changed during material restoration; reopen the photo");
    }
    Ok(crate::execution::SourceMaterial {
        source_id: source.source_sha256,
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
    before: (u64, std::time::SystemTime),
    decoded: Arc<pm_engine::DecodedImage>,
    raw_meta: Option<pm_engine::dcp::RawColorMeta>,
    source_sha256: [u8; 32],
    from_decode_cache: bool,
}

/// Read a stable source without publishing it to the active document or renderer.
fn read_source(
    path: &Path,
    decoded_cache: &mut DecodedLruCache,
    cache_hub: &cache_hub::SessionCacheHub,
    cancel: &CancellationToken,
) -> Result<DecodedSource> {
    let path = fs::canonicalize(path).with_context(|| format!("open {}", path.display()))?;
    let before = source_stamp(&path)?;
    let cached = decoded_cache.get(&path, before);
    let from_decode_cache = cached.is_some();
    let (decoded, raw_meta, source_sha256) = if let Some((cached_dec, cached_meta)) = cached {
        let sha = cache_hub.source_sha256(&path)?;
        if source_stamp(&path)? != before {
            bail!("source changed during decode; reopen the photo");
        }
        (cached_dec, cached_meta, sha)
    } else if let Some(raw_coord) = cache_hub.raw_coordinator().cloned() {
        let (entry, _from_disk_raw) = raw_coord.load_or_decode_default(
            &path,
            pm_engine::raw_decode_cache::DecodePriority::Foreground,
            true,
        )?;
        if source_stamp(&path)? != before {
            bail!("source changed during decode; reopen the photo");
        }
        cancel.check()?;
        (
            Arc::clone(&entry.image),
            entry.raw_meta.clone(),
            entry.source_sha256,
        )
    } else {
        let (fresh_decoded, fresh_meta) = decode_file_with_meta(&path)?;
        if source_stamp(&path)? != before {
            bail!("source changed during decode; reopen the photo");
        }
        let sha = cache_hub.source_sha256(&path)?;
        let arc = Arc::new(fresh_decoded);
        cancel.check()?;
        (arc, fresh_meta, sha)
    };
    Ok(DecodedSource {
        path,
        before,
        decoded,
        raw_meta,
        source_sha256,
        from_decode_cache,
    })
}
