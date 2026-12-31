//! Offline AI Smart Culling batch orchestration, fast RAW/raster proxy loader,
//! EXIF capture-time extraction, and persistent per-photo cache.

use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Instant, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

pub use pm_ai::culling::{
    cluster_and_rank_bursts, CullingAnalyzer, CullingConfig, CullingReason, CullingStatus,
    FaceCullingMetrics, PhotoCullingResult, VisualFingerprint,
};

use crate::CancellationToken;

const CULLING_CACHE_SCHEMA: &str = "pm-culling-v1";
const DEFAULT_MAX_PROXY_EDGE: u32 = 1280;

/// Request payload for offline batch AI culling across a folder or project photo list.
#[derive(Debug, Clone)]
pub struct CullingBatchRequest {
    pub paths: Vec<PathBuf>,
    pub models_dir: PathBuf,
    pub cache_dir: Option<PathBuf>,
    pub ort_library: Option<PathBuf>,
    pub config: CullingConfig,
    /// Maximum long-edge resolution used for fast culling analysis (default `1280`).
    pub max_proxy_edge: u32,
    /// Optional explicit CPU worker thread count (`0` = auto `2..=4`).
    pub worker_threads: usize,
}

impl CullingBatchRequest {
    pub fn new(paths: Vec<PathBuf>, models_dir: PathBuf) -> Self {
        Self {
            paths,
            models_dir,
            cache_dir: None,
            ort_library: None,
            config: CullingConfig::default(),
            max_proxy_edge: DEFAULT_MAX_PROXY_EDGE,
            worker_threads: 0,
        }
    }

    pub fn with_cache_dir(mut self, cache_dir: Option<PathBuf>) -> Self {
        self.cache_dir = cache_dir;
        self
    }

    pub fn with_ort_library(mut self, ort_library: Option<PathBuf>) -> Self {
        self.ort_library = ort_library;
        self
    }

    pub fn with_config(mut self, config: CullingConfig) -> Self {
        self.config = config;
        self
    }
}

/// Real-time batch progress update emitted after each photo finishes or hits cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CullingProgress {
    pub completed: usize,
    pub total: usize,
    pub cached_hits: usize,
    pub failed: usize,
    pub current_file: Option<String>,
}

/// Per-photo outcome within a batch culling report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoCullingEntry {
    pub path: PathBuf,
    pub result: std::result::Result<PhotoCullingResult, String>,
    pub from_cache: bool,
}

/// Summary and per-photo results produced by a batch AI culling run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CullingBatchReport {
    pub items: Vec<PhotoCullingEntry>,
    pub elapsed_ms: u64,
    pub cached_hits: usize,
    pub analyzed_fresh: usize,
    pub failed: usize,
    pub cancelled: bool,
    pub group_count: u32,
    pub pick_count: usize,
    pub closed_eye_count: usize,
    pub blurry_count: usize,
    pub reject_count: usize,
}

/// Non-blocking handle for a background batch culling job (used by desktop UI).
pub struct CullingJobHandle {
    pub cancel: CancellationToken,
    pub progress_rx: mpsc::Receiver<CullingProgress>,
    pub result_rx: mpsc::Receiver<Result<CullingBatchReport>>,
}

impl Drop for CullingJobHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Spawn a non-blocking offline AI culling batch job on a background coordinator thread.
pub fn spawn_culling_batch(
    req: CullingBatchRequest,
    on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
) -> Result<CullingJobHandle> {
    let cancel = CancellationToken::default();
    let cancel_bg = cancel.clone();
    let (progress_tx, progress_rx) = mpsc::channel::<CullingProgress>();
    let (result_tx, result_rx) = mpsc::channel::<Result<CullingBatchReport>>();

    let wake_progress = on_wake.clone();
    let progress_cb: Arc<dyn Fn(CullingProgress) + Send + Sync> = Arc::new(move |prog| {
        let _ = progress_tx.send(prog);
        if let Some(wake) = &wake_progress {
            wake();
        }
    });

    thread::Builder::new()
        .name("pm-culling-batch".into())
        .spawn(move || {
            let res = analyze_culling_batch(req, &cancel_bg, Some(progress_cb));
            let _ = result_tx.send(res);
            if let Some(wake) = &on_wake {
                wake();
            }
        })
        .context("spawn AI culling batch thread")?;

    Ok(CullingJobHandle {
        cancel,
        progress_rx,
        result_rx,
    })
}

/// Run offline AI Smart Culling synchronously over all photos in `req`.
///
/// - Uses CPU-only ONNX sessions (`0 MB` GPU VRAM) so active GPU rendering/training is untouched.
/// - Reuses fast camera-embedded JPEG previews on RAW files (no full demosaic).
/// - Persists per-photo analysis metrics in `<cache_dir>/culling_v1/` keyed by file stamp.
/// - Clusters burst frames by EXIF capture time + perceptual fingerprint and marks best picks.
pub fn analyze_culling_batch(
    req: CullingBatchRequest,
    cancel: &CancellationToken,
    on_progress: Option<Arc<dyn Fn(CullingProgress) + Send + Sync>>,
) -> Result<CullingBatchReport> {
    let started = Instant::now();
    let total = req.paths.len();
    let max_proxy_edge = req.max_proxy_edge.clamp(384, 2048);

    if let Some(ort_lib) = req.ort_library.as_deref() {
        let _ = pm_ai::session::configure_ort_library(ort_lib);
    }

    if total == 0 {
        return Ok(CullingBatchReport {
            items: Vec::new(),
            elapsed_ms: 0,
            cached_hits: 0,
            analyzed_fresh: 0,
            failed: 0,
            cancelled: false,
            group_count: 0,
            pick_count: 0,
            closed_eye_count: 0,
            blurry_count: 0,
            reject_count: 0,
        });
    }

    let cache_root = req.cache_dir.as_ref().map(|dir| dir.join("culling_v1"));
    if let Some(dir) = &cache_root {
        let _ = fs::create_dir_all(dir);
    }
    let config_hash = config_digest(&req.config, max_proxy_edge);

    // Pre-allocate slots preserving exact caller photo order.
    let mut entries: Vec<Option<PhotoCullingEntry>> = (0..total).map(|_| None).collect();
    let mut uncached_indices: Vec<(usize, Option<PathBuf>)> = Vec::new();
    let completed = Arc::new(AtomicUsize::new(0));
    let cached_hits = Arc::new(AtomicUsize::new(0));
    let failed = Arc::new(AtomicUsize::new(0));

    // Phase 1: Fast persistent disk cache lookup.
    for (idx, path) in req.paths.iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        let cache_file = cache_root
            .as_deref()
            .and_then(|root| photo_cache_path(root, path, &config_hash));
        if let Some(cf) = &cache_file {
            if let Some(hit) = read_cached_result(cf) {
                entries[idx] = Some(PhotoCullingEntry {
                    path: path.clone(),
                    result: Ok(hit),
                    from_cache: true,
                });
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                let hits = cached_hits.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(cb) = &on_progress {
                    cb(CullingProgress {
                        completed: done,
                        total,
                        cached_hits: hits,
                        failed: failed.load(Ordering::Relaxed),
                        current_file: file_name_string(path),
                    });
                }
                continue;
            }
        }
        uncached_indices.push((idx, cache_file));
    }

    // Phase 2: Parallel CPU analysis for uncached photos (each worker holds its own CPU ORT session).
    let analyzed_fresh = Arc::new(AtomicUsize::new(0));
    if !uncached_indices.is_empty() && !cancel.is_cancelled() {
        let auto_threads = thread::available_parallelism()
            .map(|n| (n.get() / 3).clamp(2, 4))
            .unwrap_or(2);
        let worker_count = if req.worker_threads > 0 {
            req.worker_threads.min(8)
        } else {
            auto_threads
        }
        .min(uncached_indices.len())
        .max(1);

        let queue = Arc::new(uncached_indices);
        let next_pos = Arc::new(AtomicUsize::new(0));
        let paths_arc = Arc::new(req.paths.clone());
        let results_slot: Arc<Mutex<Vec<Option<PhotoCullingEntry>>>> = Arc::new(Mutex::new(entries));
        let init_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        thread::scope(|scope| {
            for worker_id in 0..worker_count {
                let queue = Arc::clone(&queue);
                let next_pos = Arc::clone(&next_pos);
                let paths = Arc::clone(&paths_arc);
                let results_slot = Arc::clone(&results_slot);
                let init_error = Arc::clone(&init_error);
                let models_dir = req.models_dir.clone();
                let config = req.config.clone();
                let cancel = cancel.clone();
                let completed = Arc::clone(&completed);
                let cached_hits = Arc::clone(&cached_hits);
                let failed = Arc::clone(&failed);
                let analyzed_fresh = Arc::clone(&analyzed_fresh);
                let on_progress = on_progress.clone();

                let _ = thread::Builder::new()
                    .name(format!("pm-cull-w{worker_id}"))
                    .spawn_scoped(scope, move || {
                        let mut analyzer = match CullingAnalyzer::new(&models_dir, config) {
                            Ok(a) => a,
                            Err(err) => {
                                let mut guard = init_error.lock().unwrap_or_else(|e| e.into_inner());
                                if guard.is_none() {
                                    *guard = Some(format!("{err:#}"));
                                }
                                return;
                            }
                        };

                        loop {
                            if cancel.is_cancelled() {
                                break;
                            }
                            let pos = next_pos.fetch_add(1, Ordering::Relaxed);
                            let Some((idx, cache_file)) = queue.get(pos) else {
                                break;
                            };
                            let idx = *idx;
                            let path = &paths[idx];

                            let outcome = analyze_single_photo(&mut analyzer, path, max_proxy_edge);
                            let entry = match outcome {
                                Ok(res) => {
                                    if let Some(cf) = cache_file {
                                        let _ = write_cached_result(cf, &res);
                                    }
                                    analyzed_fresh.fetch_add(1, Ordering::Relaxed);
                                    PhotoCullingEntry {
                                        path: path.clone(),
                                        result: Ok(res),
                                        from_cache: false,
                                    }
                                }
                                Err(err) => {
                                    failed.fetch_add(1, Ordering::Relaxed);
                                    PhotoCullingEntry {
                                        path: path.clone(),
                                        result: Err(format!("{err:#}")),
                                        from_cache: false,
                                    }
                                }
                            };

                            {
                                let mut guard =
                                    results_slot.lock().unwrap_or_else(|e| e.into_inner());
                                guard[idx] = Some(entry);
                            }

                            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                            if let Some(cb) = &on_progress {
                                cb(CullingProgress {
                                    completed: done,
                                    total,
                                    cached_hits: cached_hits.load(Ordering::Relaxed),
                                    failed: failed.load(Ordering::Relaxed),
                                    current_file: file_name_string(path),
                                });
                            }
                        }
                    });
            }
        });

        if let Some(err) = init_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let any_done = analyzed_fresh.load(Ordering::Relaxed) > 0
                || cached_hits.load(Ordering::Relaxed) > 0;
            if !any_done {
                anyhow::bail!("AI culling engine failed to initialize: {err}");
            }
        }

        entries = Arc::try_unwrap(results_slot)
            .map_err(|_| anyhow::anyhow!("culling results lock still shared"))?
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
    }

    let cancelled = cancel.is_cancelled();
    let mut items: Vec<PhotoCullingEntry> = entries
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| PhotoCullingEntry {
                path: req.paths[idx].clone(),
                result: Err(if cancelled {
                    "cancelled".into()
                } else {
                    "not analyzed".into()
                }),
                from_cache: false,
            })
        })
        .collect();

    // Phase 3: Cross-photo burst clustering & best-pick ranking over all valid items.
    let valid_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.result.is_ok().then_some(i))
        .collect();
    let mut valid_results: Vec<PhotoCullingResult> = valid_indices
        .iter()
        .map(|&i| items[i].result.as_ref().unwrap().clone())
        .collect();
    cluster_and_rank_bursts(&mut valid_results, &req.config);

    let mut max_group = 0u32;
    let mut pick_count = 0usize;
    let mut closed_eye_count = 0usize;
    let mut blurry_count = 0usize;
    let mut reject_count = 0usize;

    for (slot_idx, res) in valid_indices.into_iter().zip(valid_results.into_iter()) {
        if let Some(gid) = res.group_id {
            max_group = max_group.max(gid);
        }
        if res.is_group_best && !res.eyes_closed && !res.is_blurry {
            pick_count += 1;
        }
        if res.eyes_closed {
            closed_eye_count += 1;
        }
        if res.is_blurry {
            blurry_count += 1;
        }
        if res.status == CullingStatus::Reject {
            reject_count += 1;
        }
        items[slot_idx].result = Ok(res);
    }

    Ok(CullingBatchReport {
        items,
        elapsed_ms: started.elapsed().as_millis() as u64,
        cached_hits: cached_hits.load(Ordering::Relaxed),
        analyzed_fresh: analyzed_fresh.load(Ordering::Relaxed),
        failed: failed.load(Ordering::Relaxed),
        cancelled,
        group_count: max_group,
        pick_count,
        closed_eye_count,
        blurry_count,
        reject_count,
    })
}

fn analyze_single_photo(
    analyzer: &mut CullingAnalyzer,
    path: &Path,
    max_proxy_edge: u32,
) -> Result<PhotoCullingResult> {
    let rgb = load_culling_proxy_rgb(path, max_proxy_edge)
        .with_context(|| format!("decode culling proxy {}", path.display()))?;
    let capture_ts = extract_exif_capture_timestamp_ms(path);
    let af_box = pm_engine::focus_point::extract_focus_area(path, [rgb.width(), rgb.height()])
        .map(|area| pm_ai::culling::FocusPointBox {
            center: area.center,
            size: area.size,
        });
    analyzer.analyze_rgb_with_af_box(&rgb, capture_ts, af_box)
}

/// Fast proxy loader:
/// - RAW files (`ARW/CR3/CR2/NEF/DNG/...`): extracts camera-embedded JPEG preview via LibRaw
///   (skipping full AHD demosaic!) and orients/scales to `max_edge`.
/// - Raster files (`JPEG/PNG/TIFF/WebP`): decodes directly with orientation & Lanczos/Triangle
///   downscaling without redundant JPEG re-encoding.
pub fn load_culling_proxy_rgb(path: &Path, max_edge: u32) -> Result<image::RgbImage> {
    let max_edge = max_edge.max(64);
    if pm_engine::source_decoder_route(path) == "libraw" {
        let jpeg = pm_engine::thumbnail(path, max_edge)
            .with_context(|| format!("extract RAW preview {}", path.display()))?;
        let img = image::load_from_memory(&jpeg)
            .with_context(|| format!("decode RAW preview JPEG {}", path.display()))?;
        return Ok(img.into_rgb8());
    }

    let bytes = fs::read(path).with_context(|| format!("read image {}", path.display()))?;
    let orientation = pm_engine::read_source_orientation(&mut Cursor::new(&bytes));
    let mut img = image::ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .context("detect raster image format")?
        .decode()
        .context("decode raster image")?;
    if orientation != 1 {
        if let Some(ori) =
            image::metadata::Orientation::from_exif(orientation.min(u8::MAX as u16) as u8)
        {
            img.apply_orientation(ori);
        }
    }
    let (w, h) = (img.width(), img.height());
    if w.max(h) > max_edge {
        let scale = max_edge as f32 / w.max(h) as f32;
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        img = img.resize_exact(nw, nh, FilterType::Triangle);
    }
    Ok(img.into_rgb8())
}

/// Extract EXIF capture timestamp (`DateTimeOriginal` / `DateTimeDigitized` / `DateTime`,
/// plus `SubSecTimeOriginal` when present) as Unix epoch milliseconds for any RAW or raster file.
pub fn extract_exif_capture_timestamp_ms(path: &Path) -> Option<i64> {
    let tiff = pm_engine::read_source_exif_tiff_bytes(path)?;
    parse_tiff_capture_timestamp_ms(&tiff)
}

fn parse_tiff_capture_timestamp_ms(data: &[u8]) -> Option<i64> {
    if data.len() < 8 {
        return None;
    }
    let le = match &data[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let b: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
        Some(if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let read_ascii = |entry_off: usize, count: u32| -> Option<String> {
        let len = count as usize;
        if len == 0 || len > 128 {
            return None;
        }
        let slice = if len <= 4 {
            data.get(entry_off + 8..entry_off + 8 + len)?
        } else {
            let val_off = read_u32(entry_off + 8)? as usize;
            data.get(val_off..val_off + len)?
        };
        let s = String::from_utf8_lossy(slice)
            .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace())
            .to_owned();
        (!s.is_empty()).then_some(s)
    };

    if read_u16(2)? != 42 {
        return None;
    }
    let ifd0_off = read_u32(4)? as usize;
    let ifd0_count = read_u16(ifd0_off)? as usize;

    let mut dt_ifd0: Option<String> = None;
    let mut exif_ifd_off: Option<usize> = None;
    for i in 0..ifd0_count {
        let eoff = ifd0_off + 2 + i * 12;
        let Some(tag) = read_u16(eoff) else { break };
        let Some(ty) = read_u16(eoff + 2) else { break };
        let Some(cnt) = read_u32(eoff + 4) else { break };
        if tag == 0x0132 && ty == 2 {
            dt_ifd0 = read_ascii(eoff, cnt);
        } else if tag == 0x8769 {
            exif_ifd_off = read_u32(eoff + 8).map(|v| v as usize);
        }
    }

    let mut dt_orig: Option<String> = None;
    let mut dt_dig: Option<String> = None;
    let mut subsec_orig: Option<String> = None;

    if let Some(eifd) = exif_ifd_off {
        if let Some(cnt_entries) = read_u16(eifd) {
            for i in 0..cnt_entries as usize {
                let eoff = eifd + 2 + i * 12;
                let Some(tag) = read_u16(eoff) else { break };
                let Some(ty) = read_u16(eoff + 2) else { break };
                let Some(cnt) = read_u32(eoff + 4) else { break };
                if ty != 2 {
                    continue;
                }
                match tag {
                    0x9003 => dt_orig = read_ascii(eoff, cnt),
                    0x9004 => dt_dig = read_ascii(eoff, cnt),
                    0x9291 => subsec_orig = read_ascii(eoff, cnt),
                    _ => {}
                }
            }
        }
    }

    let raw_dt = dt_orig.or(dt_dig).or(dt_ifd0)?;
    parse_exif_datetime_ms(&raw_dt, subsec_orig.as_deref())
}

fn parse_exif_datetime_ms(dt: &str, subsec: Option<&str>) -> Option<i64> {
    // Format: "YYYY:MM:DD HH:MM:SS" (some tools use '-' instead of ':').
    let s = dt.trim();
    if s.len() < 19 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let minute: i64 = s.get(14..16)?.parse().ok()?;
    let second: i64 = s.get(17..19)?.parse().ok()?;
    if !(1970..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + hour * 3_600 + minute * 60 + second;
    let ms_part = subsec
        .map(|sub| {
            let digits: String = sub.chars().filter(|c| c.is_ascii_digit()).take(3).collect();
            match digits.len() {
                1 => digits.parse::<i64>().unwrap_or(0) * 100,
                2 => digits.parse::<i64>().unwrap_or(0) * 10,
                3 => digits.parse::<i64>().unwrap_or(0),
                _ => 0,
            }
        })
        .unwrap_or(0);
    Some(secs * 1000 + ms_part)
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn config_digest(config: &CullingConfig, max_proxy_edge: u32) -> String {
    let mut h = Sha256::new();
    h.update(CULLING_CACHE_SCHEMA.as_bytes());
    h.update(max_proxy_edge.to_le_bytes());
    if let Ok(json) = serde_json::to_vec(config) {
        h.update(&json);
    }
    hex_prefix(&h.finalize(), 12)
}

fn photo_cache_path(cache_root: &Path, path: &Path, config_hash: &str) -> Option<PathBuf> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let mut h = Sha256::new();
    h.update(config_hash.as_bytes());
    h.update(path.to_string_lossy().as_bytes());
    h.update(meta.len().to_le_bytes());
    h.update(mtime_ns.to_le_bytes());
    let key = hex_prefix(&h.finalize(), 16);
    Some(cache_root.join(format!("{key}.json")))
}

fn read_cached_result(cache_file: &Path) -> Option<PhotoCullingResult> {
    let bytes = fs::read(cache_file).ok()?;
    serde_json::from_slice::<PhotoCullingResult>(&bytes).ok()
}

fn write_cached_result(cache_file: &Path, result: &PhotoCullingResult) -> Result<()> {
    let Some(dir) = cache_file.parent() else {
        return Ok(());
    };
    fs::create_dir_all(dir)?;
    let mut tmp = NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp, result)?;
    tmp.persist(cache_file)
        .map_err(|e| anyhow::anyhow!("persist culling cache {}: {}", cache_file.display(), e.error))?;
    Ok(())
}

fn hex_prefix(bytes: &[u8], num_bytes: usize) -> String {
    let mut out = String::with_capacity(num_bytes * 2);
    for &b in bytes.iter().take(num_bytes) {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn file_name_string(path: &Path) -> Option<String> {
    path.file_name().map(|n| n.to_string_lossy().into_owned())
}
