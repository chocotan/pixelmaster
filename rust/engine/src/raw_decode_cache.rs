//! Lossless fixed-parameter RAW decode cache (`PMRAW01`), original display pyramid
//! (`256/512/1024/2048px`), SingleFlight foreground-promoting coordinator (`±15 / ±4` window),
//! and global process concurrency bounds (1 background RAW decode, 1 full SHA, <=2 compress threads).

use crate::dcp::RawColorMeta;
use crate::decode::{decode_file_with_meta_unlocked, read_source_orientation, SOURCE_DECODER_REVISION};
use crate::raw::AsShotWb;
use crate::{DecodedImage, ExifInfo, SourceEncoding};
use anyhow::{bail, ensure, Context, Result};
use pm_cache::{
    capture_verified_source_snapshot, stat_file, CachePartition, CacheStore,
    JoinResult, PinLevel, PutBlobRequest, SingleFlight, SourceFileStat, SpoolBudget, VerifiedSourceToken,
    VerifiedSourceTokenCache, WaiterOutcome,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

pub const PMRAW_MAGIC: [u8; 8] = *b"PMRAW01\0";
pub const PMRAW02_MAGIC: [u8; 8] = *b"PMRAW02\0";
pub const LIBRAW_COMPAT_REVISION: u32 = 1;
// Old PMRAW01 entries may lack embedded Sony tables (before revision 2)
// or contain overlapping GPU CFA encode rows on large sensors (before 3).
pub const FIXED_DECODE_PARAMS_REVISION: u32 = 3;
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
    #[serde(default)]
    pub optical: Option<crate::optical::RawOpticalMeta>,
    pub format: String,
    pub alpha_stripped: bool,
}

impl RawDecodeManifest {
    pub fn has_complete_raw_color_meta(&self) -> bool {
        complete_raw_meta(self.raw_color_meta.as_ref())
    }
}

fn complete_raw_meta(meta: Option<&RawColorMeta>) -> bool {
    meta.is_some_and(|m| {
        !(m.make.trim().is_empty() && m.model.trim().is_empty())
            && m.rgb_cam.iter().flatten().all(|v| v.is_finite())
    })
}

/// Compact 2 B/px RAW mosaic manifest (`PMRAW02`) feeding GPU LMMSE+HCG demosaic (#1).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Pmraw02Manifest {
    pub magic: [u8; 8],
    pub source_sha256: [u8; 32],
    pub width: u32,
    pub height: u32,
    pub cfa_2x2: [[u8; 2]; 2],
    pub black_levels: [f32; 4],
    pub white_levels: [f32; 4],
    pub daylight_wb: [f32; 4],
    pub rgb_cam: [[f32; 3]; 3],
    pub orientation: i32,
    pub exif: ExifInfo,
    pub as_shot_wb: Option<AsShotWb>,
    pub raw_color_meta: Option<RawColorMeta>,
    pub optical: Option<crate::optical::RawOpticalMeta>,
    pub format: String,
}

impl Pmraw02Manifest {
    pub fn blob_key(&self) -> String {
        let mut h = Sha256::new();
        h.update(PMRAW02_MAGIC);
        h.update(self.source_sha256);
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        format!("pmraw02-{hex}")
    }
}

/// Encode `u16` CFA samples as tightly packed little-endian `2 B/px` bytes (`PMRAW02`).
pub fn pack_pmraw02_samples(samples: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode tightly packed `2 B/px` little-endian `u16` CFA samples (`PMRAW02`).
pub fn unpack_pmraw02_samples(bytes: &[u8], expected_pixels: usize) -> Result<Vec<u16>> {
    ensure!(
        bytes.len() == expected_pixels.checked_mul(2).context("PMRAW02 pixel overflow")?,
        "PMRAW02 payload length mismatch: expected {}, got {}",
        expected_pixels * 2,
        bytes.len()
    );
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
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
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(8);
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

fn downsample_rgba_f16(
    src_pixels: &[u8],
    src_w: u32,
    src_h: u32,
    encoding: SourceEncoding,
    max_edge: u32,
) -> Option<OriginalPyramidLevel> {
    let src_max = src_w.max(src_h);
    if src_max == 0 || max_edge == 0 || max_edge > src_max {
        return None;
    }
    let scale = max_edge as f64 / src_max as f64;
    let out_w = ((src_w as f64 * scale).round() as u32).max(1);
    let out_h = ((src_h as f64 * scale).round() as u32).max(1);
    if out_w == src_w && out_h == src_h {
        return Some(OriginalPyramidLevel {
            max_edge,
            width: out_w,
            height: out_h,
            encoding,
            pixels_rgba_f16: src_pixels.to_vec(),
        });
    }
    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 8];

    // Area box-filter downsample across bounded worker stripes.
    let sx_ratio = src_w as f64 / out_w as f64;
    let sy_ratio = src_h as f64 / out_h as f64;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let row_bytes = (out_w as usize) * 8;
    let workers = 2usize;
    let rows_per_chunk = (out_h as usize).div_ceil(workers).max(1);

    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * row_bytes).enumerate() {
            let y_base = chunk_idx * rows_per_chunk;
            scope.spawn(move || {
                for (dy, dst_row) in out_chunk.chunks_exact_mut(row_bytes).enumerate() {
                    let y = y_base + dy;
                    let sy0 = ((y as f64 * sy_ratio).floor() as usize).min(sh - 1);
                    let sy1 = ((((y + 1) as f64 * sy_ratio).ceil() as usize).max(sy0 + 1)).min(sh);
                    for x in 0..out_w as usize {
                        let sx0 = ((x as f64 * sx_ratio).floor() as usize).min(sw - 1);
                        let sx1 =
                            ((((x + 1) as f64 * sx_ratio).ceil() as usize).max(sx0 + 1)).min(sw);
                        let mut acc = [0.0f32; 4];
                        let mut count = 0.0f32;
                        for sy in sy0..sy1 {
                            for sx in sx0..sx1 {
                                let off = (sy * sw + sx) * 8;
                                for c in 0..4 {
                                    let lo = src_pixels[off + c * 2];
                                    let hi = src_pixels[off + c * 2 + 1];
                                    acc[c] += half::f16::from_le_bytes([lo, hi]).to_f32();
                                }
                                count += 1.0;
                            }
                        }
                        let doff = x * 8;
                        for c in 0..4 {
                            let bytes = half::f16::from_f32(acc[c] / count).to_le_bytes();
                            dst_row[doff + c * 2] = bytes[0];
                            dst_row[doff + c * 2 + 1] = bytes[1];
                        }
                    }
                }
            });
        }
    });

    Some(OriginalPyramidLevel {
        max_edge,
        width: out_w,
        height: out_h,
        encoding,
        pixels_rgba_f16: out,
    })
}

/// Downsample `RGBA-f16` image strictly without upscaling for `original_pyramid` (`256/512/1024/2048px`).
pub fn build_original_pyramid_level(decoded: &DecodedImage, max_edge: u32) -> Option<OriginalPyramidLevel> {
    downsample_rgba_f16(
        &decoded.pixels_f16,
        decoded.width,
        decoded.height,
        decoded.encoding,
        max_edge,
    )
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

struct SourceIdentity {
    sha256: [u8; 32],
    snapshot: Option<Arc<VerifiedSourceToken>>,
}

type PendingMap = Arc<Mutex<HashMap<RawDecodeKey, Arc<DecodedWithMeta>>>>;

struct PendingPersist {
    map: PendingMap,
    completed: Arc<Condvar>,
    key: RawDecodeKey,
    value: Arc<DecodedWithMeta>,
}

impl Drop for PendingPersist {
    fn drop(&mut self) {
        let mut map = self.map.lock().unwrap_or_else(|p| p.into_inner());
        if map.get(&self.key).is_some_and(|v| Arc::ptr_eq(v, &self.value)) {
            map.remove(&self.key);
            self.completed.notify_all();
        }
    }
}

pub struct RawDecodeCoordinator {
    store: Arc<CacheStore>,
    spool_budget: Arc<SpoolBudget>,
    spool_dir: PathBuf,
    token_cache: VerifiedSourceTokenCache,
    source_flights: SingleFlight<SourceFileStat, SourceIdentity>,
    source_digests: Mutex<HashMap<SourceFileStat, [u8; 32]>>,
    flights: SingleFlight<RawDecodeKey, (Arc<DecodedWithMeta>, bool)>,
    pending_persists: PendingMap,
    persist_completed: Arc<Condvar>,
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
            source_flights: SingleFlight::new(),
            source_digests: Mutex::new(HashMap::new()),
            flights: SingleFlight::new(),
            pending_persists: Arc::new(Mutex::new(HashMap::new())),
            persist_completed: Arc::new(Condvar::new()),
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
        let mut seen = HashSet::from([&library_paths[active_index]]);
        let mut out = Vec::with_capacity(RAW_PREDECODE_WINDOW_RADIUS * 2);
        for dist in 1..=RAW_PREDECODE_WINDOW_RADIUS {
            let prio = if dist <= RAW_NEAREST_PRIORITY_RADIUS {
                DecodePriority::NearestNeighbor
            } else {
                DecodePriority::WindowNeighbor
            };
            for path in [library_paths.get(active_index + dist), active_index.checked_sub(dist).map(|i| &library_paths[i])]
                .into_iter().flatten()
            {
                if crate::decode::source_decoder_route(path) == "libraw" && seen.insert(path) {
                    out.push((prio.clone(), path.clone()));
                }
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
        let stat = stat_file(path)?;
        if let Some(existing) = self.token_cache.get_live(&stat) {
            return Ok(existing);
        }
        let _bg = background.then(|| self.bg_sha_gate.acquire());
        if background {
            if let Some(existing) = self.token_cache.get_live(&stat_file(path)?) {
                return Ok(existing);
            }
        }
        let token = capture_verified_source_snapshot(path, &self.spool_dir, &self.spool_budget)?;
        self.token_cache.insert(&token);
        Ok(token)
    }

    /// Scheduling hint only. Cache hits require a live snapshot or full verification.
    fn cached_source_sha256(&self, stat: &SourceFileStat) -> Option<[u8; 32]> {
        self.source_digests.lock().unwrap_or_else(|p| p.into_inner()).get(stat).copied()
    }

    pub fn source_sha256(&self, path: &Path) -> Result<[u8; 32]> {
        let stat = stat_file(path)?;
        if !cfg!(unix) {
            // Without inode/ctime, a new file can share the stat of an in-flight snapshot.
            return pm_cache::source_token::verified_file_sha256(path, &stat);
        }
        Ok(self.identify_source(path, &stat, false, false)?.sha256)
    }

    /// Skip speculative work only. A lease is not a verified RAW hit.
    pub fn prefetch_raw(
        &self, path: &Path, priority: DecodePriority, stop: impl Fn() -> bool,
    ) -> Result<Option<[u8; 32]>> {
        if stop() || crate::decode::source_decoder_route(path) != "libraw" {
            return Ok(None);
        }
        let stat = stat_file(path)?;
        let present = |digest| -> Result<bool> {
            let key = RawDecodeKey::for_libraw(digest);
            if self.pending_persists.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&key) {
                return Ok(true);
            }
            Ok(self.store.acquire_read_lease(&key.blob_key())?.is_some())
        };
        let hint = self.cached_source_sha256(&stat);
        if let Some(digest) = hint {
            if present(digest)? {
                return Ok(None);
            }
        }
        // Keep the snapshot alive through the normal load path on a cold miss.
        let source = self.identify_source(path, &stat, true, true)?;
        if stop() || (hint != Some(source.sha256) && present(source.sha256)?) {
            return Ok(None);
        }
        let (decoded, _) = self.load_or_decode_default(path, priority, true)?;
        Ok(Some(decoded.source_sha256))
    }

    fn identify_source(
        &self, path: &Path, stat: &SourceFileStat, background: bool, snapshot: bool,
    ) -> Result<Arc<SourceIdentity>> {
        if !snapshot {
            if let Some(sha256) = self.cached_source_sha256(stat) {
                return Ok(Arc::new(SourceIdentity {
                    sha256,
                    snapshot: self.token_cache.get_live(stat),
                }));
            }
        }
        let producer = match self.source_flights.join_or_start(stat.clone(), !background, background, false) {
            JoinResult::Waiter(w) => return match w.wait() {
                WaiterOutcome::Ok(identity) => Ok(identity),
                WaiterOutcome::Err(e) => bail!("source verification failed: {e}"),
                WaiterOutcome::Cancelled => bail!("source verification cancelled"),
            },
            JoinResult::Producer(p) => p,
        };
        let result = (|| -> Result<SourceIdentity> {
            let token = if snapshot {
                Some(self.verify_source_token(path, background)?)
            } else {
                self.token_cache.get_live(stat)
            };
            let mut candidate_fp: Option<pm_cache::CandidateFingerprint> = None;
            let sha256 = if let Some(t) = &token {
                if t.stat != *stat {
                    bail!(pm_cache::SourceChangedError {
                        path: path.to_path_buf(), detail: "source changed before snapshot".into(),
                    });
                }
                t.source_sha256
            } else {
                if cfg!(unix) {
                    if let Ok(fp) = pm_cache::source_token::compute_candidate_fingerprint(path) {
                        if fp.stat == *stat {
                            if let Ok(Some(hit)) = self.store.lookup_candidate_sha256(
                                &fp.stat.canonical_path,
                                fp.stat.volume_id,
                                fp.stat.file_id,
                                fp.stat.byte_len,
                                fp.stat.mtime_ns,
                                fp.stat.ctime_ns,
                                &fp.sample_sha256,
                            ) {
                                return Ok(SourceIdentity { sha256: hit, snapshot: None });
                            }
                            candidate_fp = Some(fp);
                        }
                    }
                }
                let _bg = background.then(|| self.bg_sha_gate.acquire());
                pm_cache::source_token::verified_file_sha256(path, stat)?
            };
            if cfg!(unix) {
                let fp = candidate_fp.or_else(|| pm_cache::source_token::compute_candidate_fingerprint(path).ok());
                if let Some(fp) = fp.filter(|fp| fp.stat == *stat) {
                    let _ = self.store.upsert_candidate_file(&pm_cache::store::CandidateRecord {
                        canonical_path: fp.stat.canonical_path,
                        volume_id: fp.stat.volume_id,
                        file_id: fp.stat.file_id,
                        byte_len: fp.stat.byte_len,
                        mtime_ns: fp.stat.mtime_ns,
                        ctime_ns: fp.stat.ctime_ns,
                        sample_sha256: fp.sample_sha256,
                        full_sha256: sha256,
                    });
                }
            }
            Ok(SourceIdentity { sha256, snapshot: token })
        })();
        match result {
            Ok(identity) => {
                let identity = Arc::new(identity);
                let mut digests = self.source_digests.lock().unwrap_or_else(|p| p.into_inner());
                if digests.len() >= 16384 {
                    let mut keep = true;
                    digests.retain(|_, _| {
                        keep = !keep;
                        keep
                    });
                }
                digests.insert(stat.clone(), identity.sha256);
                drop(digests);
                producer.complete_in_memory(Arc::clone(&identity));
                Ok(identity)
            }
            Err(err) => {
                producer.fail(format!("{err:#}"));
                Err(err)
            }
        }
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
            if !require_raw_color_meta || complete_raw_meta(pending.raw_meta.as_ref()) {
                return Ok(Some((*pending).clone()));
            }
        }
        self.load_stored_raw(key, require_raw_color_meta, &|| Ok(()))
    }

    /// A foreground decode may have delivered pixels before its asynchronous
    /// publication. Project preparation must not mistake those pixels for a disk hit.
    pub fn verify_prepared_raw(&self, source: [u8; 32], check: &dyn Fn() -> Result<()>) -> Result<SourceFileStat> {
        let key = RawDecodeKey::for_libraw(source);
        loop {
            check()?;
            let pending = self.pending_persists.lock().unwrap_or_else(|p| p.into_inner());
            if !pending.contains_key(&key) { break; }
            drop(self.persist_completed.wait_timeout(pending, std::time::Duration::from_millis(50))
                .unwrap_or_else(|p| p.into_inner()));
        }
        let path = self.store.root().join(CacheStore::rel_path_for(CachePartition::RawFixedDecode, &key.blob_key()));
        let stamp = stat_file(&path)?;
        ensure!(self.load_stored_raw(&key, true, check)?.is_some(), "no committed RAW decode");
        ensure!(stat_file(&path)? == stamp, "RAW cache changed during verification");
        Ok(stamp)
    }

    fn load_stored_raw(&self, key: &RawDecodeKey, require_raw_color_meta: bool, check: &dyn Fn() -> Result<()>) -> Result<Option<DecodedWithMeta>> {
        let Some(blob) = self.store.get_blob_with_check(&key.blob_key(), MAX_DECODED_RAW_BYTES, check)? else {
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
            || manifest.orientation_and_crop_contract != 1
            || manifest.width == 0 || manifest.height == 0
        {
            return Ok(None);
        }
        if require_raw_color_meta && !manifest.has_complete_raw_color_meta() {
            return Ok(None);
        }
        let expected_pixels = (manifest.width as usize)
            .checked_mul(manifest.height as usize)
            .context("cached RAW extent overflow")?;
        let expected_bytes = expected_pixels.checked_mul(8).context("cached RAW size overflow")?;
        ensure!(expected_bytes as u64 <= MAX_DECODED_RAW_BYTES, "cached RAW exceeds size cap");
        let pixels_f16 = if manifest.alpha_stripped {
            restore_rgba_f16_from_rgb_f16(&blob.payload, expected_pixels)?
        } else {
            ensure!(
                blob.payload.len() == expected_bytes,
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
                optical: manifest.optical,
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
        let route = crate::decode::source_decoder_route(path);
        let stat = stat_file(path)?;
        let need_snapshot = if background || route != "libraw" {
            true
        } else if let Some(hint) = self.cached_source_sha256(&stat) {
            let hint_key = RawDecodeKey {
                source_sha256: hint,
                decoder_route: route,
                decoder_revision: SOURCE_DECODER_REVISION,
                libraw_compat_revision: LIBRAW_COMPAT_REVISION,
                fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
                f16_layout_revision: F16_LAYOUT_REVISION,
            };
            let has_cached = self.pending_persists.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&hint_key)
                || self.store.acquire_read_lease(&hint_key.blob_key()).ok().flatten().is_some();
            !has_cached
        } else if cfg!(unix) {
            // Probe SQLite candidate_files before forcing a cold 50MB spool snapshot.
            let has_cached = pm_cache::source_token::compute_candidate_fingerprint(path)
                .ok()
                .filter(|fp| fp.stat == stat)
                .and_then(|fp| self.store.lookup_candidate_sha256(
                    &fp.stat.canonical_path, fp.stat.volume_id, fp.stat.file_id,
                    fp.stat.byte_len, fp.stat.mtime_ns, fp.stat.ctime_ns, &fp.sample_sha256,
                ).ok().flatten())
                .is_some_and(|digest| {
                    let hint_key = RawDecodeKey {
                        source_sha256: digest,
                        decoder_route: route,
                        decoder_revision: SOURCE_DECODER_REVISION,
                        libraw_compat_revision: LIBRAW_COMPAT_REVISION,
                        fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
                        f16_layout_revision: F16_LAYOUT_REVISION,
                    };
                    self.pending_persists.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&hint_key)
                        || self.store.acquire_read_lease(&hint_key.blob_key()).ok().flatten().is_some()
                });
            !has_cached
        } else {
            false
        };
        let identity = self.identify_source(path, &stat, background, need_snapshot)?;
        let key = RawDecodeKey {
            source_sha256: identity.sha256,
            decoder_route: route,
            decoder_revision: SOURCE_DECODER_REVISION,
            libraw_compat_revision: LIBRAW_COMPAT_REVISION,
            fixed_decode_parameters_revision: FIXED_DECODE_PARAMS_REVISION,
            f16_layout_revision: F16_LAYOUT_REVISION,
        };

        let check_source = || -> Result<()> {
            if stat_file(path)? != stat
                || (!cfg!(unix) && pm_cache::source_token::verified_file_sha256(path, &stat)? != key.source_sha256)
            {
                bail!(pm_cache::SourceChangedError {
                    path: path.to_path_buf(), detail: "source changed during RAW lookup or decode".into(),
                });
            }
            Ok(())
        };
        let prod = loop {
            match self.flights.join_or_start(key.clone(), !background, background, held_by_export) {
                JoinResult::Producer(p) => break p,
                JoinResult::Waiter(w) => match w.wait() {
                    WaiterOutcome::Ok(result) => {
                        check_source()?;
                        // A pixel-only disk hit cannot satisfy a stricter waiter.
                        if result.1 && require_raw_color_meta && !complete_raw_meta(result.0.raw_meta.as_ref()) {
                            continue;
                        }
                        return Ok((*result).clone());
                    }
                    WaiterOutcome::Err(e) => bail!("single-flight raw decode failed: {e}"),
                    WaiterOutcome::Cancelled => bail!("single-flight raw decode cancelled"),
                },
            }
        };
        let ctrl = prod.control();
        let res = (|| -> Result<(Arc<DecodedWithMeta>, bool)> {
            use pm_render_contract::memory;
            let _bg = (background && !ctrl.is_foreground_promoted()).then(|| self.bg_raw_gate.acquire());
            ensure!(!ctrl.is_cancelled(), "cancelled before RAW restore");
            let bytes = memory::decode_share(memory::budget());
            let _permit = if background && !ctrl.is_foreground_promoted() {
                memory::work_gate().acquire(bytes)
            } else {
                memory::work_gate().acquire_urgent(bytes)
            };
            if route == "libraw" {
                match self.try_load_cached_raw(&key, require_raw_color_meta) {
                    Ok(Some(hit)) => {
                        check_source()?;
                        return Ok((Arc::new(hit), true));
                    }
                    Ok(None) => {}
                    Err(error) => {
                        // Only the disposable cache read is recoverable. The source
                        // snapshot and cancellation checks below remain mandatory.
                        eprintln!("[pm-engine] RAW cache restore failed; decoding source: {error:#}");
                    }
                }
            }
            let token = match &identity.snapshot {
                Some(token) => Arc::clone(token),
                None => self.verify_source_token(path, background && !ctrl.is_foreground_promoted())?,
            };
            if token.stat != stat || token.source_sha256 != key.source_sha256 {
                bail!(pm_cache::SourceChangedError {
                    path: path.to_path_buf(), detail: "source changed before decode snapshot".into(),
                });
            }
            ensure!(!ctrl.is_cancelled(), "cancelled before decode");
            let decode = || decode_fn(token.snapshot_path(), path);
            let (decoded, meta) = if background && !ctrl.is_foreground_promoted() {
                memory::in_background(decode)?
            } else {
                decode()?
            };
            check_source()?;
            Ok((Arc::new(DecodedWithMeta {
                image: Arc::new(decoded), raw_meta: meta, source_sha256: key.source_sha256,
            }), false))
        })();
        let (val, hit) = match res {
            Ok(result) => result,
            Err(err) => {
                prod.fail(format!("{err:#}"));
                return Err(err);
            }
        };
        let pending = (!hit && persist_to_disk && route == "libraw" && complete_raw_meta(val.raw_meta.as_ref()))
            .then(|| {
                self.pending_persists.lock().unwrap_or_else(|p| p.into_inner())
                    .insert(key.clone(), Arc::clone(&val));
                Arc::new(PendingPersist {
                    map: Arc::clone(&self.pending_persists), completed: Arc::clone(&self.persist_completed),
                    key: key.clone(), value: Arc::clone(&val),
                })
            });
        // Register pending before removing the flight: even a late opener can reuse these pixels.
        prod.complete_in_memory(Arc::new((Arc::clone(&val), hit)));
        if let Some(pending) = pending {
            if priority == DecodePriority::Foreground {
                let store = Arc::clone(&self.store);
                let gate = Arc::clone(&self.compress_gate);
                let job = Arc::clone(&pending);
                let spawned = std::thread::Builder::new().name("pm-raw-persist".into()).spawn(move || {
                    let _ = Self::persist_raw_and_pyramid_with(&store, &gate, &job.key, &job.value, false);
                });
                if spawned.is_ok() {
                    return Ok((val, hit));
                }
            }
            if self.persist_raw_and_pyramid(&key, &val, held_by_export)? {
                self.flights.mark_durable_ready(&key);
            }
        }
        Ok((val, hit))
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
    ) -> Result<bool> {
        Self::persist_raw_and_pyramid_with(&self.store, &self.compress_gate, key, val, held_by_export)
    }

    fn persist_raw_and_pyramid_with(
        store: &CacheStore,
        compress_gate: &ConcurrencySlot,
        key: &RawDecodeKey,
        val: &DecodedWithMeta,
        held_by_export: bool,
    ) -> Result<bool> {
        let _c = compress_gate.acquire();
        let pixels = &val.image.pixels_f16;
        let alpha_stripped = pixels.len() % 8 == 0
            && pixels.chunks_exact(8).all(|px| px[6..] == F16_ONE_LE);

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
            orientation_and_crop_contract: 1,
            encoding: val.image.encoding,
            exif: val.image.exif.clone(),
            as_shot_wb: val.image.as_shot_wb,
            raw_color_meta: val.raw_meta.clone(),
            optical: val.image.optical.clone(),
            format: val.image.format.clone(),
            alpha_stripped,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let pin = if held_by_export {
            PinLevel::SoftBatch
        } else {
            PinLevel::SoftProject
        };
        let blob_key = key.blob_key();
        let published = store.put_blob_stream_with_check(pm_cache::store::PutBlobStreamRequest {
            blob_key: &blob_key,
            partition: CachePartition::RawFixedDecode,
            manifest_bytes: &manifest_bytes,
            payload_len: if alpha_stripped { pixels.len() / 8 * 6 } else { pixels.len() },
            pin_level: pin,
            epoch: 1,
        }, &|| Ok(()), |out| {
            if alpha_stripped {
                // Pack bounded batches, not a second full-resolution RGB image.
                let mut rgb = Vec::with_capacity(6 * 8192);
                for batch in pixels.chunks(8 * 8192) {
                    rgb.clear();
                    for px in batch.chunks_exact(8) {
                        rgb.extend_from_slice(&px[..6]);
                    }
                    out.write_all(&rgb)?;
                }
            } else {
                out.write_all(pixels)?;
            }
            Ok(())
        }).inspect_err(|error| eprintln!("[pm-engine] RAW cache publication failed: {error:#}")).is_ok();

        // Cascade `original_pyramid` display levels (2048 -> 1024 -> 512 -> 256px, never upscaled)
        // so we read the full 45-61MP buffer at most once instead of 4 redundant full-frame passes.
        let mut prev_level: Option<OriginalPyramidLevel> = None;
        for edge in ORIGINAL_PYRAMID_EDGES.into_iter().rev() {
            let next_level = match &prev_level {
                Some(prev) => downsample_rgba_f16(
                    &prev.pixels_rgba_f16,
                    prev.width,
                    prev.height,
                    prev.encoding,
                    edge,
                ),
                None => build_original_pyramid_level(&val.image, edge),
            };
            if let Some(level) = next_level {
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
                prev_level = Some(level);
            }
        }
        Ok(published)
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
                        optical: None,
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
            optical: None,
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
            optical: None,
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

    #[test]
    fn pmraw02_packs_2bytes_per_pixel_and_restores_mosaic_samples() {
        let samples: Vec<u16> = (0..64 * 32).map(|i| ((i * 37) & 0x3FFF) as u16).collect();
        let packed = pack_pmraw02_samples(&samples);
        assert_eq!(packed.len(), samples.len() * 2, "PMRAW02 must be exact 2 B/px");
        let manifest = Pmraw02Manifest {
            magic: PMRAW02_MAGIC,
            source_sha256: [0xAB; 32],
            width: 64,
            height: 32,
            cfa_2x2: [[0, 1], [3, 2]],
            black_levels: [512.0; 4],
            white_levels: [16383.0; 4],
            daylight_wb: [2.0, 1.0, 1.5, 1.0],
            rgb_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            orientation: 0,
            exif: ExifInfo::default(),
            as_shot_wb: None,
            raw_color_meta: None,
            optical: None,
            format: "RAW".into(),
        };
        assert!(manifest.blob_key().starts_with("pmraw02-"));
        let unpacked = unpack_pmraw02_samples(&packed, 64 * 32).unwrap();
        assert_eq!(unpacked, samples);
    }
}
