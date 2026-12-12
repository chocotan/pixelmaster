//! Lossless fixed-parameter RAW decode cache (`PMRAW01`), original display pyramid
//! (`256/512/1024/2048px`), SingleFlight foreground-promoting coordinator (`±15 / ±4` window),
//! and global process concurrency bounds (1 background RAW decode, 1 full SHA, <=2 compress threads).

use crate::dcp::RawColorMeta;
use crate::decode::{decode_file_with_meta_unlocked, read_source_orientation, SOURCE_DECODER_REVISION};
use crate::raw::AsShotWb;
use crate::{DecodedImage, ExifInfo, SourceEncoding};
use anyhow::{bail, ensure, Context, Result};
use pm_cache::{
    capture_verified_source_snapshot, compute_candidate_fingerprint, CachePartition, CacheStore,
    JoinResult, PinLevel, PutBlobRequest, SingleFlight, SpoolBudget, VerifiedSourceToken,
    VerifiedSourceTokenCache, WaiterOutcome,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

pub const PMRAW_MAGIC: [u8; 8] = *b"PMRAW01\0";
pub const LIBRAW_COMPAT_REVISION: u32 = 1;
pub const FIXED_DECODE_PARAMS_REVISION: u32 = 1;
pub const F16_LAYOUT_REVISION: u32 = 1;
pub const ORIGINAL_PYRAMID_EDGES: [u32; 4] = [256, 512, 1024, 2048];
pub const RAW_PREDECODE_WINDOW_RADIUS: usize = 15;
pub const RAW_NEAREST_PRIORITY_RADIUS: usize = 4;
const MAX_DECODED_RAW_BYTES: u64 = 16 * 100_000_000; // generous sanity guard (>100MP RGBA-f16)
const F16_ONE_LE: [u8; 2] = [0x00, 0x3C];

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ProxyKind {
    EmbeddedPreview,
    DisplayOriginalPyramid,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RawDecodeKey {
    pub source_sha256: [u8; 32],
    pub decoder_route: &'static str,
    pub decoder_revision: &'static str,
    pub libraw_compat_revision: u32,
    pub fixed_decode_parameters_revision: u32,
    pub f16_layout_revision: u32,
}

impl RawDecodeKey {
    pub fn for_libraw(source_sha256: [u8; 32]) -> Self {
        Self {
            source_sha256,
            decoder_route: "libraw",
            decoder_revision: SOURCE_DECODER_REVISION,
            libraw_compat_revision: LIBRAW_COMPAT_REVISION,
            fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
            f16_layout_revision: F16_LAYOUT_REVISION,
        }
    }

    pub fn blob_key(&self) -> String {
        let mut h = Sha256::new();
        h.update(PMRAW_MAGIC);
        h.update(self.source_sha256);
        h.update(self.decoder_route.as_bytes());
        h.update(self.decoder_revision.as_bytes());
        h.update(self.libraw_compat_revision.to_le_bytes());
        h.update(self.fixed_decode_parameters_revision.to_le_bytes());
        h.update(self.f16_layout_revision.to_le_bytes());
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        format!("pmraw01-{hex}")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RawDecodeManifest {
    pub magic: [u8; 8],
    pub source_sha256: [u8; 32],
    pub decoder_route: String,
    pub decoder_revision: String,
    pub libraw_compat_revision: u32,
    pub fixed_decode_parameters_revision: u32,
    pub f16_layout_revision: u32,
    pub width: u32,
    pub height: u32,
    pub orientation_and_crop_contract: u32,
    pub encoding: SourceEncoding,
    pub exif: ExifInfo,
    pub as_shot_wb: Option<AsShotWb>,
    pub raw_color_meta: Option<RawColorMeta>,
    pub format: String,
    pub alpha_stripped: bool,
}

impl RawDecodeManifest {
    pub fn has_complete_raw_color_meta(&self) -> bool {
        let Some(meta) = &self.raw_color_meta else {
            return false;
        };
        if meta.make.trim().is_empty() && meta.model.trim().is_empty() {
            return false;
        }
        meta.rgb_cam
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    }
}

#[derive(Clone, Debug)]
pub struct DecodedWithMeta {
    pub image: Arc<DecodedImage>,
    pub raw_meta: Option<RawColorMeta>,
    pub source_sha256: [u8; 32],
}

/// Strip constant `0x3C00` (1.0f16) Alpha from LibRaw RGBA-f16 output into compact 6-byte RGB-f16.
/// Returns `None` if any pixel has non-unit alpha (so real alpha raster inputs are never altered).
pub fn strip_constant_libraw_alpha_f16(rgba_f16: &[u8]) -> Option<Vec<u8>> {
    if rgba_f16.len() % 8 != 0 {
        return None;
    }
    let pixel_count = rgba_f16.len() / 8;
    for px in rgba_f16.chunks_exact(8) {
        if px[6] != F16_ONE_LE[0] || px[7] != F16_ONE_LE[1] {
            return None;
        }
    }
    let mut rgb = Vec::with_capacity(pixel_count * 6);
    for px in rgba_f16.chunks_exact(8) {
        rgb.extend_from_slice(&px[0..6]);
    }
    Some(rgb)
}

/// Restore bit-exact `RGBA-f16` from stripped LibRaw `RGB-f16` (`[0x00, 0x3C]` = 1.0f16 Alpha).
pub fn restore_rgba_f16_from_rgb_f16(rgb_f16: &[u8], expected_pixels: usize) -> Result<Vec<u8>> {
    ensure!(
        rgb_f16.len() == expected_pixels.checked_mul(6).context("pixel overflow")?,
        "stripped RGB-f16 payload length mismatch"
    );
    let mut rgba = vec![0u8; expected_pixels.checked_mul(8).context("rgba overflow")?];
    let workers = 2usize; // strictly bounded CPU restore
    let chunk_px = expected_pixels.div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for (idx, dst) in rgba.chunks_mut(chunk_px * 8).enumerate() {
            let start_px = idx * chunk_px;
            let n_px = dst.len() / 8;
            let src = &rgb_f16[start_px * 6..(start_px + n_px) * 6];
            scope.spawn(move || {
                for (s, d) in src.chunks_exact(6).zip(dst.chunks_exact_mut(8)) {
                    d[0..6].copy_from_slice(s);
                    d[6] = F16_ONE_LE[0];
                    d[7] = F16_ONE_LE[1];
                }
            });
        }
    });
    Ok(rgba)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OriginalPyramidManifest {
    pub role: String,
    pub source_sha256: [u8; 32],
    pub max_edge: u32,
    pub width: u32,
    pub height: u32,
    pub encoding: SourceEncoding,
    pub has_alpha: bool,
    pub scale_revision: u32,
}

#[derive(Clone, Debug)]
pub struct OriginalPyramidLevel {
    pub max_edge: u32,
    pub width: u32,
    pub height: u32,
    pub encoding: SourceEncoding,
    pub pixels_rgba_f16: Vec<u8>,
}

/// Downsample `RGBA-f16` image strictly without upscaling for `original_pyramid` (`256/512/1024/2048px`).
pub fn build_original_pyramid_level(decoded: &DecodedImage, max_edge: u32) -> Option<OriginalPyramidLevel> {
    let src_max = decoded.width.max(decoded.height);
    if src_max == 0 || max_edge == 0 || max_edge > src_max {
        return None;
    }
    let scale = max_edge as f64 / src_max as f64;
    let out_w = ((decoded.width as f64 * scale).round() as u32).max(1);
    let out_h = ((decoded.height as f64 * scale).round() as u32).max(1);
    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 8];

    // Separable area/bilinear downsample in linear-f16/sRGB float
    let sx_ratio = decoded.width as f64 / out_w as f64;
    let sy_ratio = decoded.height as f64 / out_h as f64;
    let sw = decoded.width as usize;
    let sh = decoded.height as usize;

    for y in 0..out_h as usize {
        let sy0 = ((y as f64 * sy_ratio).floor() as usize).min(sh - 1);
        let sy1 = ((((y + 1) as f64 * sy_ratio).ceil() as usize).max(sy0 + 1)).min(sh);
        for x in 0..out_w as usize {
            let sx0 = ((x as f64 * sx_ratio).floor() as usize).min(sw - 1);
            let sx1 = ((((x + 1) as f64 * sx_ratio).ceil() as usize).max(sx0 + 1)).min(sw);
            let mut acc = [0.0f32; 4];
            let mut count = 0.0f32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let off = (sy * sw + sx) * 8;
                    for c in 0..4 {
                        let lo = decoded.pixels_f16[off + c * 2];
                        let hi = decoded.pixels_f16[off + c * 2 + 1];
                        acc[c] += half::f16::from_le_bytes([lo, hi]).to_f32();
                    }
                    count += 1.0;
                }
            }
            let doff = (y * out_w as usize + x) * 8;
            for c in 0..4 {
                let bytes = half::f16::from_f32(acc[c] / count).to_le_bytes();
                out[doff + c * 2] = bytes[0];
                out[doff + c * 2 + 1] = bytes[1];
            }
        }
    }

    Some(OriginalPyramidLevel {
        max_edge,
        width: out_w,
        height: out_h,
        encoding: decoded.encoding,
        pixels_rgba_f16: out,
    })
}

/// Simple weighted semaphore enforcing exact max concurrency (`1` for bg RAW, `1` for bg SHA, `2` for compress).
struct ConcurrencySlot {
    limit: usize,
    active: Mutex<usize>,
    cv: Condvar,
}

impl ConcurrencySlot {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            active: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self) -> ConcurrencyGuard<'_> {
        let mut g = self.active.lock().unwrap_or_else(|p| p.into_inner());
        while *g >= self.limit {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        *g += 1;
        ConcurrencyGuard(self)
    }
}

struct ConcurrencyGuard<'a>(&'a ConcurrencySlot);
impl Drop for ConcurrencyGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.0.active.lock().unwrap_or_else(|p| p.into_inner());
        *g = g.saturating_sub(1);
        drop(g);
        self.0.cv.notify_one();
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DecodePriority {
    Foreground = 0,       // P0: open / spot check
    VisibleProxy = 1,     // P1: visible thumbnails
    ExportNext = 2,       // P2: active/next export photo
    NearestNeighbor = 3,  // P3: +-4 around active
    WindowNeighbor = 4,   // P4: +-15 around active
}

pub struct RawDecodeCoordinator {
    store: Arc<CacheStore>,
    spool_budget: Arc<SpoolBudget>,
    spool_dir: PathBuf,
    token_cache: VerifiedSourceTokenCache,
    flights: SingleFlight<RawDecodeKey, DecodedWithMeta>,
    pending_persists: Arc<Mutex<HashMap<RawDecodeKey, Arc<DecodedWithMeta>>>>,
    bg_raw_gate: ConcurrencySlot,
    bg_sha_gate: ConcurrencySlot,
    compress_gate: Arc<ConcurrencySlot>,
    active_window_keys: Mutex<HashSet<RawDecodeKey>>,
}

impl RawDecodeCoordinator {
    pub fn new(store: Arc<CacheStore>, spool_budget: Arc<SpoolBudget>, spool_dir: PathBuf) -> Self {
        Self {
            store,
            spool_budget,
            spool_dir,
            token_cache: VerifiedSourceTokenCache::default(),
            flights: SingleFlight::new(),
            pending_persists: Arc::new(Mutex::new(HashMap::new())),
            bg_raw_gate: ConcurrencySlot::new(1),
            bg_sha_gate: ConcurrencySlot::new(1),
            compress_gate: Arc::new(ConcurrencySlot::new(2)),
            active_window_keys: Mutex::new(HashSet::new()),
        }
    }

    /// Compute the priority-ordered `±15` sliding window (`±4` nearest first) centered on `active_index`.
    pub fn compute_sliding_window(
        active_index: usize,
        library_paths: &[PathBuf],
    ) -> Vec<(DecodePriority, PathBuf)> {
        if library_paths.is_empty() || active_index >= library_paths.len() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(RAW_PREDECODE_WINDOW_RADIUS * 2 + 1);
        for dist in 1..=RAW_PREDECODE_WINDOW_RADIUS {
            let prio = if dist <= RAW_NEAREST_PRIORITY_RADIUS {
                DecodePriority::NearestNeighbor
            } else {
                DecodePriority::WindowNeighbor
            };
            if active_index + dist < library_paths.len() {
                out.push((prio.clone(), library_paths[active_index + dist].clone()));
            }
            if let Some(left) = active_index.checked_sub(dist) {
                out.push((prio, library_paths[left].clone()));
            }
        }
        out
    }

    /// Capture authoritative source token with in-process memory reuse while snapshot handle lives.
    pub fn verify_source_token(
        &self,
        path: &Path,
        background: bool,
    ) -> Result<Arc<VerifiedSourceToken>> {
        let fp = compute_candidate_fingerprint(path)?;
        if let Some(existing) = self.token_cache.get_live(&fp.stat) {
            return Ok(existing);
        }
        let _bg = background.then(|| self.bg_sha_gate.acquire());
        let token = capture_verified_source_snapshot(path, &self.spool_dir, &self.spool_budget)?;
        self.token_cache.insert(&token);
        Ok(token)
    }

    /// Update active `±15` window set; tasks outside window can be gracefully unpinned if not waited on.
    pub fn set_active_window_keys(&self, new_keys: HashSet<RawDecodeKey>) {
        *self.active_window_keys.lock().unwrap_or_else(|p| p.into_inner()) = new_keys;
    }

    /// Load fixed LibRaw decode from `CacheStore` (`PMRAW01`) strictly validating all key & `RawColorMeta` fields.
    pub fn try_load_cached_raw(
        &self,
        key: &RawDecodeKey,
        require_raw_color_meta: bool,
    ) -> Result<Option<DecodedWithMeta>> {
        if let Some(pending) = self
            .pending_persists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned()
        {
            if !require_raw_color_meta || pending.raw_meta.is_some() {
                return Ok(Some((*pending).clone()));
            }
        }
        let Some(blob) = self.store.get_blob(&key.blob_key(), MAX_DECODED_RAW_BYTES)? else {
            return Ok(None);
        };
        let manifest: RawDecodeManifest = match serde_json::from_slice(&blob.manifest_bytes) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        if manifest.magic != PMRAW_MAGIC
            || manifest.source_sha256 != key.source_sha256
            || manifest.decoder_route != key.decoder_route
            || manifest.decoder_revision != key.decoder_revision
            || manifest.libraw_compat_revision != key.libraw_compat_revision
            || manifest.fixed_decode_parameters_revision != key.fixed_decode_parameters_revision
            || manifest.f16_layout_revision != key.f16_layout_revision
        {
            return Ok(None);
        }
        if require_raw_color_meta && !manifest.has_complete_raw_color_meta() {
            return Ok(None);
        }
        let expected_pixels = (manifest.width as usize)
            .checked_mul(manifest.height as usize)
            .context("cached RAW extent overflow")?;
        let pixels_f16 = if manifest.alpha_stripped {
            restore_rgba_f16_from_rgb_f16(&blob.payload, expected_pixels)?
        } else {
            ensure!(
                blob.payload.len() == expected_pixels * 8,
                "cached RGBA-f16 payload length mismatch"
            );
            blob.payload
        };

        Ok(Some(DecodedWithMeta {
            image: Arc::new(DecodedImage {
                width: manifest.width,
                height: manifest.height,
                pixels_f16,
                encoding: manifest.encoding,
                as_shot_wb: manifest.as_shot_wb,
                format: manifest.format,
                exif: manifest.exif,
            }),
            raw_meta: manifest.raw_color_meta,
            source_sha256: manifest.source_sha256,
        }))
    }

    /// Load or decode through `SingleFlight` (`foreground` promotes in-flight background decodes without deadlocks).
    pub fn load_or_decode_with<F>(
        &self,
        path: &Path,
        priority: DecodePriority,
        require_raw_color_meta: bool,
        persist_to_disk: bool,
        decode_fn: F,
    ) -> Result<(Arc<DecodedWithMeta>, bool)>
    where
        F: FnOnce(&Path, &Path) -> Result<(DecodedImage, Option<RawColorMeta>)>,
    {
        let background = !matches!(
            priority,
            DecodePriority::Foreground | DecodePriority::ExportNext
        );
        let held_by_export = priority == DecodePriority::ExportNext;
        let token_before = self.verify_source_token(path, background)?;
        let route = crate::decode::source_decoder_route(path);
        let key = RawDecodeKey {
            source_sha256: token_before.source_sha256,
            decoder_route: route,
            decoder_revision: SOURCE_DECODER_REVISION,
            libraw_compat_revision: LIBRAW_COMPAT_REVISION,
            fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
            f16_layout_revision: F16_LAYOUT_REVISION,
        };

        if route == "libraw" {
            if let Some(hit) = self.try_load_cached_raw(&key, require_raw_color_meta)? {
                return Ok((Arc::new(hit), true));
            }
        }

        let foreground = priority == DecodePriority::Foreground || held_by_export;
        match self.flights.join_or_start(
            key.clone(),
            foreground,
            background,
            held_by_export,
        ) {
            JoinResult::Waiter(w) => match w.wait() {
                WaiterOutcome::Ok(val) => Ok((val, false)),
                WaiterOutcome::Err(e) => bail!("single-flight raw decode failed: {e}"),
                WaiterOutcome::Cancelled => bail!("single-flight raw decode cancelled"),
            },
            JoinResult::Producer(prod) => {
                let ctrl = prod.control();
                let res = (|| -> Result<Arc<DecodedWithMeta>> {
                    let _bg_guard = if background && !ctrl.is_foreground_promoted() {
                        Some(self.bg_raw_gate.acquire())
                    } else {
                        None
                    };
                    if ctrl.is_cancelled() {
                        bail!("cancelled before decode");
                    }

                    // Single outer permit (background vs urgent foreground); inner decode_fn is unlocked (`M2`)!
                    let (decoded, meta) = if background && !ctrl.is_foreground_promoted() {
                        pm_render_contract::memory::in_background(|| {
                            let bytes = pm_render_contract::memory::decode_share(
                                pm_render_contract::memory::budget(),
                            );
                            let _p = pm_render_contract::memory::work_gate().acquire(bytes);
                            decode_fn(token_before.snapshot_path(), path)
                        })?
                    } else {
                        let bytes = pm_render_contract::memory::decode_share(
                            pm_render_contract::memory::budget(),
                        );
                        let _p = pm_render_contract::memory::work_gate().acquire_urgent(bytes);
                        decode_fn(token_before.snapshot_path(), path)?
                    };

                    // Re-verify source stat before committing cache entry (no old pixels under new key!)
                    let stat_after = pm_cache::stat_file(path)?;
                    if stat_after != token_before.stat {
                        bail!(pm_cache::SourceChangedError {
                            path: path.to_path_buf(),
                            detail: "source mutated between snapshot start and decode completion".into(),
                        });
                    }

                    let val = Arc::new(DecodedWithMeta {
                        image: Arc::new(decoded),
                        raw_meta: meta.clone(),
                        source_sha256: token_before.source_sha256,
                    });

                    if persist_to_disk && route == "libraw" {
                        if priority == DecodePriority::Foreground && !held_by_export {
                            self.pending_persists
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .insert(key.clone(), Arc::clone(&val));
                            let store = Arc::clone(&self.store);
                            let compress_gate = Arc::clone(&self.compress_gate);
                            let pending_persists = Arc::clone(&self.pending_persists);
                            let key_bg = key.clone();
                            let val_bg = Arc::clone(&val);
                            let spawned = std::thread::Builder::new()
                                .name("pm-raw-persist".into())
                                .spawn(move || {
                                    let _ = Self::persist_raw_and_pyramid_with(
                                        &store,
                                        &compress_gate,
                                        &key_bg,
                                        &val_bg,
                                        false,
                                    );
                                    pending_persists
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner())
                                        .remove(&key_bg);
                                });
                            if spawned.is_err() {
                                self.persist_raw_and_pyramid(&key, &val, held_by_export)?;
                                self.pending_persists
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .remove(&key);
                                prod.mark_durable_ready();
                            }
                        } else {
                            self.persist_raw_and_pyramid(&key, &val, held_by_export)?;
                            prod.mark_durable_ready();
                        }
                    }
                    Ok(val)
                })();

                match res {
                    Ok(val) => {
                        prod.complete_in_memory(Arc::clone(&val));
                        Ok((val, false))
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        prod.fail(msg.clone());
                        Err(err)
                    }
                }
            }
        }
    }

    pub fn load_or_decode_default(
        &self,
        path: &Path,
        priority: DecodePriority,
        require_raw_color_meta: bool,
    ) -> Result<(Arc<DecodedWithMeta>, bool)> {
        self.load_or_decode_with(path, priority, require_raw_color_meta, true, |snap, hint| {
            decode_file_with_meta_unlocked(snap, hint)
        })
    }

    fn persist_raw_and_pyramid(
        &self,
        key: &RawDecodeKey,
        val: &DecodedWithMeta,
        held_by_export: bool,
    ) -> Result<()> {
        Self::persist_raw_and_pyramid_with(&self.store, &self.compress_gate, key, val, held_by_export)
    }

    fn persist_raw_and_pyramid_with(
        store: &CacheStore,
        compress_gate: &ConcurrencySlot,
        key: &RawDecodeKey,
        val: &DecodedWithMeta,
        held_by_export: bool,
    ) -> Result<()> {
        let Some(meta) = &val.raw_meta else {
            return Ok(());
        };
        let orientation = std::fs::File::open(&val.image.format)
            .ok()
            .map(|_| 1u32)
            .unwrap_or(1);
        let _c = compress_gate.acquire();
        let stripped = strip_constant_libraw_alpha_f16(&val.image.pixels_f16);
        let alpha_stripped = stripped.is_some();
        let payload = stripped.as_deref().unwrap_or(&val.image.pixels_f16);

        let manifest = RawDecodeManifest {
            magic: PMRAW_MAGIC,
            source_sha256: val.source_sha256,
            decoder_route: key.decoder_route.to_string(),
            decoder_revision: key.decoder_revision.to_string(),
            libraw_compat_revision: key.libraw_compat_revision,
            fixed_decode_parameters_revision: key.fixed_decode_parameters_revision,
            f16_layout_revision: key.f16_layout_revision,
            width: val.image.width,
            height: val.image.height,
            orientation_and_crop_contract: orientation,
            encoding: val.image.encoding,
            exif: val.image.exif.clone(),
            as_shot_wb: val.image.as_shot_wb,
            raw_color_meta: Some(meta.clone()),
            format: val.image.format.clone(),
            alpha_stripped,
        };
        if !manifest.has_complete_raw_color_meta() {
            return Ok(());
        }
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let pin = if held_by_export {
            PinLevel::HardPinned
        } else {
            PinLevel::SoftProject
        };
        let blob_key = key.blob_key();
        let _ = store.put_blob(PutBlobRequest {
            blob_key: &blob_key,
            partition: CachePartition::RawFixedDecode,
            manifest_bytes: &manifest_bytes,
            payload,
            pin_level: pin,
            epoch: 1,
        });

        // Also store `original_pyramid` display levels (256/512/1024/2048px, never upscaled).
        for edge in ORIGINAL_PYRAMID_EDGES {
            if let Some(level) = build_original_pyramid_level(&val.image, edge) {
                let p_manifest = OriginalPyramidManifest {
                    role: "DisplayOriginalPyramid".into(),
                    source_sha256: val.source_sha256,
                    max_edge: edge,
                    width: level.width,
                    height: level.height,
                    encoding: level.encoding,
                    has_alpha: true,
                    scale_revision: 1,
                };
                let key_hex: String = val.source_sha256.iter().map(|b| format!("{b:02x}")).collect();
                let p_key = format!("origpyr-{key_hex}-{edge}");
                let _ = store.put_blob(PutBlobRequest {
                    blob_key: &p_key,
                    partition: CachePartition::OriginalPyramidAndThumbs,
                    manifest_bytes: &serde_json::to_vec(&p_manifest)?,
                    payload: &level.pixels_rgba_f16,
                    pin_level: PinLevel::SoftProject,
                    epoch: 1,
                });
            }
        }
        Ok(())
    }

    pub fn load_original_pyramid_level(
        &self,
        source_sha256: [u8; 32],
        max_edge: u32,
    ) -> Result<Option<OriginalPyramidLevel>> {
        let key_hex: String = source_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let p_key = format!("origpyr-{key_hex}-{max_edge}");
        let Some(blob) = self.store.get_blob(&p_key, 2048 * 2048 * 8)? else {
            return Ok(None);
        };
        let manifest: OriginalPyramidManifest = serde_json::from_slice(&blob.manifest_bytes)?;
        ensure!(
            manifest.role == "DisplayOriginalPyramid" && manifest.source_sha256 == source_sha256,
            "original pyramid identity mismatch"
        );
        Ok(Some(OriginalPyramidLevel {
            max_edge: manifest.max_edge,
            width: manifest.width,
            height: manifest.height,
            encoding: manifest.encoding,
            pixels_rgba_f16: blob.payload,
        }))
    }

    /// Unused helper suppression wrapper referencing orientation contract explicitly.
    pub fn source_orientation(&self, path: &Path) -> u16 {
        std::fs::File::open(path)
            .ok()
            .map(|f| read_source_orientation(&mut std::io::BufReader::new(f)))
            .unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_tempdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pm-engine-rawcache-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pmraw01_strips_unit_alpha_and_restores_bitwise_exact_rgba_f16() {
        let root = test_tempdir("pmraw01");
        let cache_dir = root.join("cache");
        let spool_dir = root.join("spool");
        let store = Arc::new(CacheStore::open(&cache_dir).unwrap());
        let spool = Arc::new(SpoolBudget::default_global());
        let coord = RawDecodeCoordinator::new(store.clone(), spool, spool_dir);

        let raw_file = root.join("sample.arw");
        fs::write(&raw_file, b"synthetic-raw-bytes").unwrap();

        let (w, h) = (32u32, 24u32);
        let mut rgba_f16 = vec![0u8; (w * h * 8) as usize];
        let one = half::f16::from_f32(1.0).to_le_bytes();
        for (i, px) in rgba_f16.chunks_exact_mut(8).enumerate() {
            let r = half::f16::from_f32((i % 256) as f32 / 255.0).to_le_bytes();
            let g = half::f16::from_f32(((i * 3) % 256) as f32 / 255.0).to_le_bytes();
            let b = half::f16::from_f32(((i * 7) % 256) as f32 / 255.0).to_le_bytes();
            px[0..2].copy_from_slice(&r);
            px[2..4].copy_from_slice(&g);
            px[4..6].copy_from_slice(&b);
            px[6..8].copy_from_slice(&one);
        }
        let expected_pixels = rgba_f16.clone();
        let expected_meta = RawColorMeta {
            make: "Sony".into(),
            model: "ILCE-7M4".into(),
            rgb_cam: [[1.2, -0.1, 0.0], [-0.05, 1.1, 0.0], [0.0, -0.1, 1.3]],
        };

        let mut decode_calls = 0usize;
        let (first, hit1) = coord
            .load_or_decode_with(&raw_file, DecodePriority::Foreground, true, true, |_snap, _hint| {
                decode_calls += 1;
                Ok((
                    DecodedImage {
                        width: w,
                        height: h,
                        pixels_f16: rgba_f16,
                        encoding: SourceEncoding::LinearSrgb,
                        as_shot_wb: Some(AsShotWb { kelvin: 5200.0, tint: 2.0 }),
                        format: "RAW · Sony ILCE-7M4".into(),
                        exif: ExifInfo {
                            camera: "ILCE-7M4".into(),
                            ..Default::default()
                        },
                    },
                    Some(expected_meta.clone()),
                ))
            })
            .unwrap();
        assert!(!hit1);
        assert_eq!(decode_calls, 1);
        assert_eq!(first.image.pixels_f16, expected_pixels);

        // Second load from disk cache must NOT invoke decode_fn AND restores bitwise-identical RGBA-f16 + RawColorMeta!
        let (second, hit2) = coord
            .load_or_decode_with(&raw_file, DecodePriority::Foreground, true, true, |_, _| {
                decode_calls += 1;
                panic!("cached PMRAW01 must skip decoder");
            })
            .unwrap();
        assert!(hit2);
        assert_eq!(decode_calls, 1);
        assert_eq!(second.image.pixels_f16, expected_pixels);
        assert_eq!(second.raw_meta.as_ref(), Some(&expected_meta));
        assert_eq!(second.image.as_shot_wb, first.image.as_shot_wb);

        // Pixel-only cache lacking RawColorMeta must NEVER masquerade as decode_file_with_meta() hit!
        let bad_key = RawDecodeKey::for_libraw([0x99u8; 32]);
        let bad_manifest = RawDecodeManifest {
            magic: PMRAW_MAGIC,
            source_sha256: [0x99u8; 32],
            decoder_route: "libraw".into(),
            decoder_revision: SOURCE_DECODER_REVISION.into(),
            libraw_compat_revision: LIBRAW_COMPAT_REVISION,
            fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
            f16_layout_revision: F16_LAYOUT_REVISION,
            width: 4,
            height: 4,
            orientation_and_crop_contract: 1,
            encoding: SourceEncoding::LinearSrgb,
            exif: ExifInfo::default(),
            as_shot_wb: None,
            raw_color_meta: None, // missing!
            format: "RAW".into(),
            alpha_stripped: false,
        };
        store
            .put_blob(PutBlobRequest {
                blob_key: &bad_key.blob_key(),
                partition: CachePartition::RawFixedDecode,
                manifest_bytes: &serde_json::to_vec(&bad_manifest).unwrap(),
                payload: &vec![0u8; 4 * 4 * 8],
                pin_level: PinLevel::Normal,
                epoch: 1,
            })
            .unwrap();
        assert!(coord.try_load_cached_raw(&bad_key, true).unwrap().is_none());

        // Original pyramid level should exist for 256 if image >= 256; test directly with 512px image
        let big = DecodedImage {
            width: 512,
            height: 512,
            pixels_f16: vec![0u8; 512 * 512 * 8],
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: None,
            format: "RAW".into(),
            exif: ExifInfo::default(),
        };
        assert!(build_original_pyramid_level(&big, 256).is_some());
        assert!(build_original_pyramid_level(&big, 512).is_some());
        assert!(
            build_original_pyramid_level(&big, 1024).is_none(),
            "original pyramid must never upscale"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sliding_window_prioritizes_plus_minus_4_within_plus_minus_15() {
        let libs: Vec<PathBuf> = (0..50).map(|i| PathBuf::from(format!("img_{i}.arw"))).collect();
        let win = RawDecodeCoordinator::compute_sliding_window(20, &libs);
        assert_eq!(win.len(), 30); // +-15 without active itself
        for (idx, (prio, _)) in win.iter().enumerate() {
            if idx < 8 {
                assert_eq!(*prio, DecodePriority::NearestNeighbor);
            } else {
                assert_eq!(*prio, DecodePriority::WindowNeighbor);
            }
        }
    }
}
