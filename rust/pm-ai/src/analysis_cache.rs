//! Persistent on-disk cache for `PhotoAnalysis`, shared by every frontend.
//!
//! Running the native analyzer means loading eight ONNX models and pushing a
//! 2048px proxy through each of them. The result only depends on the photo
//! bytes, the installed model files and the analysis pipeline revision, so it
//! is written once and reused across sessions instead of being recomputed
//! every time a project is opened.
//!
//! A cache entry is keyed by the photo path + file metadata (nanosecond mtime
//! + byte length) + the canonical model directory + every model file's
//! metadata, and the payload is validated against `MODEL_REVISION`. Any change
//! to the photo, the installed models or the pipeline therefore invalidates it.
//!
//! Format (all little-endian):
//!   magic(8) rev_len u32 + rev | path_len u64 + path | mtime u64 | size u64
//!   source_w/h u32 | proxy_w/h u32 | person_count u32 | slot_faces 4xi32
//!   face_mask_len u64 + bytes (0 = absent) | bank_len u64 + bytes
//!   retouch_count u32 + { rect 4xu32, len u64 + bytes }*
//!   context_json_len u64 + bytes
//!   person_previews 4x { len u64 + bytes (0 = absent) }

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::analyzer::{PhotoAnalysis, MODEL_REVISION};
use crate::face_flow::FaceFlowField;
use crate::retouch::RetouchPatch;
use crate::AIContext;

const CACHE_MAGIC: &[u8; 8] = b"PMAIC7\0\0";
const MODELSET_SALT: &[u8] = &*b"pm-ai-modelset-cache-v1\0";
const MAX_BLOB_BYTES: usize = 512 * 1024 * 1024;
const MAX_CONTEXT_BYTES: usize = 16 * 1024 * 1024;
/// 64px JPEG face crops; far below this even with pathological EXIF.
const MAX_PREVIEW_BYTES: usize = 256 * 1024;
const PREVIEW_SLOTS: usize = 4;
const ANALYSIS_MAX_EDGE: u32 = 2048;

// Keep in sync with the files loaded by NativePhotoAnalyzer::analyze.
const ANALYSIS_MODEL_FILES: [&str; 8] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "yolov8n_pose.onnx",
    "body_parsing_convnext29.onnx",
    "face_parsing_segnext22.onnx",
    "face_slim_flow.onnx",
    "face_smooth_flow.onnx",
    "body_slim_flow.onnx",
];

/// Identity of one cacheable analysis.
///
/// Build it with [`AnalysisCacheKey::for_photo`] right before reading or
/// writing; a key built from stale metadata simply misses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisCacheKey {
    path: PathBuf,
    /// (mtime nanoseconds since UNIX_EPOCH, byte length) of the photo.
    photo_meta: (u64, u64),
    modelset: [u8; 32],
}

impl AnalysisCacheKey {
    /// Resolve the cache identity of `path` for the models under `models_dir`.
    ///
    /// Returns `None` when the photo or model directory metadata cannot be
    /// read; callers must then skip caching entirely for that call, because a
    /// cache entry could neither be validated nor safely keyed.
    pub fn for_photo(path: &Path, models_dir: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some(Self {
            path: path.to_path_buf(),
            photo_meta: (u64::try_from(mtime).ok()?, meta.len()),
            modelset: modelset_key(models_dir)?,
        })
    }

    /// The file this entry lives in, or `None` when no cache directory is
    /// configured (`PM_AI_CACHE_DIR`, `XDG_CACHE_HOME` or `HOME`).
    pub fn path(&self) -> Option<PathBuf> {
        cache_file(self)
    }
}

/// Hash the canonical model directory together with the size and nanosecond
/// mtime of every analysis model. Missing models hash as absent so that
/// installing one invalidates a detector-only cache.
///
/// Equal size and mtime cannot detect replaced weights; hash contents if that
/// is ever required.
pub fn modelset_key(models_dir: &Path) -> Option<[u8; 32]> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    let directory_bytes = directory.as_os_str().as_encoded_bytes();
    let mut hash = Sha256::new();
    hash.update((directory_bytes.len() as u64).to_le_bytes());
    hash.update(directory_bytes);
    for name in ANALYSIS_MODEL_FILES {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match std::fs::metadata(crate::model_paths::resolve_model_file(&directory, name)) {
            Ok(meta) if meta.is_file() => {
                hash.update([1]);
                hash.update(meta.len().to_le_bytes());
                hash.update(
                    meta.modified()
                        .ok()?
                        .duration_since(std::time::UNIX_EPOCH)
                        .ok()?
                        .as_nanos()
                        .to_le_bytes(),
                );
            }
            Ok(_) => hash.update([0]),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => hash.update([0]),
            Err(_) => return None,
        }
    }
    Some(hash.finalize().into())
}

fn cache_file(key: &AnalysisCacheKey) -> Option<PathBuf> {
    Some(cache_file_in(key, &cache_root()?))
}

/// Cache location under an explicit per-session root; never changes env vars.
pub fn cache_file_in(key: &AnalysisCacheKey, root: &Path) -> PathBuf {
    let mut hash = Sha256::new();
    hash.update(MODELSET_SALT);
    hash.update(key.modelset);
    hash.update(key.path.as_os_str().as_encoded_bytes());
    let name = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    root.join(format!("{name}.bin"))
}

fn cache_root() -> Option<PathBuf> {
    std::env::var_os("PM_AI_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
                .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
                .or_else(|| {
                    std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join(".cache"))
                })
                .map(|dir| dir.join("pixelmaster").join("ai"))
        })
}

/// Load the cached analysis for `key`, or `None` when it is absent, stale,
/// truncated or fails any structural check.
pub fn read(key: &AnalysisCacheKey) -> Option<PhotoAnalysis> {
    read_file(key, &cache_file(key)?)
}

pub fn read_in(key: &AnalysisCacheKey, root: &Path) -> Option<PhotoAnalysis> {
    read_file(key, &cache_file_in(key, root))
}

fn read_file(key: &AnalysisCacheKey, path: &Path) -> Option<PhotoAnalysis> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).ok()?;
    if &magic != CACHE_MAGIC {
        return None;
    }
    let revision_len = read_u32(&mut reader)? as usize;
    if revision_len != MODEL_REVISION.len()
        || read_bytes(&mut reader, revision_len)? != MODEL_REVISION.as_bytes()
    {
        return None;
    }
    let path_len = read_u64(&mut reader)? as usize;
    let expected_path = key.path.to_string_lossy();
    if path_len != expected_path.len()
        || read_bytes(&mut reader, path_len)? != expected_path.as_bytes()
    {
        return None;
    }
    if read_u64(&mut reader)? != key.photo_meta.0 || read_u64(&mut reader)? != key.photo_meta.1 {
        return None;
    }
    let source_width = read_u32(&mut reader)?;
    let source_height = read_u32(&mut reader)?;
    let proxy_width = read_u32(&mut reader)?;
    let proxy_height = read_u32(&mut reader)?;
    if source_width == 0
        || source_height == 0
        || proxy_width == 0
        || proxy_height == 0
        || proxy_width > ANALYSIS_MAX_EDGE
        || proxy_height > ANALYSIS_MAX_EDGE
    {
        return None;
    }
    let person_count = read_u32(&mut reader)?;
    if person_count as usize > crate::body_parser::LOCAL_TONE_PERSON_SLOTS {
        return None;
    }
    let mut slot_faces = [-1; 4];
    for slot in &mut slot_faces {
        *slot = read_i32(&mut reader)?;
    }

    let face_mask_len = read_u64(&mut reader)? as usize;
    if face_mask_len != 0 && face_mask_len != proxy_width as usize * proxy_height as usize * 4 {
        return None;
    }
    let face_mask_rgba = optional_bytes(&mut reader, face_mask_len)?;

    let bank_len = read_u64(&mut reader)? as usize;
    let expected_bank_len = (proxy_width as usize)
        .checked_mul(proxy_height as usize)?
        .checked_mul(crate::body_parser::LOCAL_TONE_CHANNELS)?;
    if bank_len != 0 && bank_len != expected_bank_len {
        return None;
    }
    let local_tone_bank = optional_bytes(&mut reader, bank_len)?;

    let retouch_count = read_u32(&mut reader)? as usize;
    if retouch_count > PREVIEW_SLOTS {
        return None;
    }
    let mut retouch_patches = Vec::with_capacity(retouch_count);
    let mut tiles = 0u64;
    for _ in 0..retouch_count {
        let source_rect = [
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
        ];
        if source_rect[2] == 0
            || source_rect[3] == 0
            || u64::from(source_rect[0]) + u64::from(source_rect[2]) > u64::from(source_width)
            || u64::from(source_rect[1]) + u64::from(source_rect[3]) > u64::from(source_height)
        {
            return None;
        }
        tiles += u64::from(source_rect[2].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE))
            * u64::from(source_rect[3].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE));
        if tiles > pm_render_contract::MAX_INPAINT_PATCHES as u64 {
            return None;
        }
        let length = read_u64(&mut reader)? as usize;
        let expected = (source_rect[2] as usize)
            .checked_mul(source_rect[3] as usize)?
            .checked_mul(4)?;
        if length != expected {
            return None;
        }
        retouch_patches.push(RetouchPatch {
            source_rect,
            rgba: read_bytes(&mut reader, length)?,
        });
    }

    let context_len = read_u64(&mut reader)? as usize;
    if context_len > MAX_CONTEXT_BYTES {
        return None;
    }
    let context: AIContext = serde_json::from_slice(&read_bytes(&mut reader, context_len)?).ok()?;
    if context.model != MODEL_REVISION
        || slot_faces
            .iter()
            .any(|index| *index < -1 || (*index >= 0 && *index as usize >= context.faces.len()))
    {
        return None;
    }

    let mut person_previews = [None, None, None, None];
    for slot in person_previews.iter_mut() {
        let length = read_u64(&mut reader)? as usize;
        if length > MAX_PREVIEW_BYTES {
            return None;
        }
        if length != 0 {
            let preview = read_bytes(&mut reader, length)?;
            // face_preview_jpeg always emits a JPEG; anything else is corruption.
            if !preview.starts_with(&[0xFF, 0xD8]) {
                return None;
            }
            *slot = Some(preview);
        }
    }

    let face_flows = read_flow_list(&mut reader, true)?;
    let face_smooth_flows = read_flow_list(&mut reader, false)?;
    let body_slim_flows = read_flow_list(&mut reader, false)?;

    let mut trailing = [0; 1];
    if reader.read(&mut trailing).ok()? != 0 {
        return None;
    }
    Some(PhotoAnalysis {
        context,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
        person_count,
        face_mask_rgba,
        local_tone_bank,
        retouch_patches,
        slot_faces,
        person_previews,
        face_flows,
        face_smooth_flows,
        body_slim_flows,
    })
}

/// Persist `analysis` under `key` atomically (temporary file + rename).
/// Failures are logged and swallowed: a cache that cannot be written is only a
/// missed optimization, never a failed analysis.
pub fn write(key: &AnalysisCacheKey, analysis: &PhotoAnalysis) {
    if let Some(file) = cache_file(key) {
        write_file(key, analysis, &file);
    }
}

pub fn write_in(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, root: &Path) {
    write_file(key, analysis, &cache_file_in(key, root));
}

fn write_file(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, file: &Path) {
    let Ok(context_json) = serde_json::to_vec(&analysis.context) else {
        return;
    };
    if let Some(parent) = file.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temporary = file.with_extension(format!("{}.{sequence}.tmp", std::process::id()));
    let write_result = (|| -> std::io::Result<()> {
        let mut out = BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?,
        );
        out.write_all(CACHE_MAGIC)?;
        out.write_all(&(MODEL_REVISION.len() as u32).to_le_bytes())?;
        out.write_all(MODEL_REVISION.as_bytes())?;
        let path_bytes = key.path.to_string_lossy();
        out.write_all(&(path_bytes.len() as u64).to_le_bytes())?;
        out.write_all(path_bytes.as_bytes())?;
        out.write_all(&key.photo_meta.0.to_le_bytes())?;
        out.write_all(&key.photo_meta.1.to_le_bytes())?;
        for value in [
            analysis.source_width,
            analysis.source_height,
            analysis.proxy_width,
            analysis.proxy_height,
            analysis.person_count,
        ] {
            out.write_all(&value.to_le_bytes())?;
        }
        for slot in analysis.slot_faces {
            out.write_all(&slot.to_le_bytes())?;
        }
        let face_mask = analysis.face_mask_rgba.as_deref().unwrap_or(&[]);
        out.write_all(&(face_mask.len() as u64).to_le_bytes())?;
        out.write_all(face_mask)?;
        let bank = analysis.local_tone_bank.as_deref().unwrap_or(&[]);
        out.write_all(&(bank.len() as u64).to_le_bytes())?;
        out.write_all(bank)?;
        out.write_all(&(analysis.retouch_patches.len() as u32).to_le_bytes())?;
        for patch in &analysis.retouch_patches {
            for value in patch.source_rect {
                out.write_all(&value.to_le_bytes())?;
            }
            out.write_all(&(patch.rgba.len() as u64).to_le_bytes())?;
            out.write_all(&patch.rgba)?;
        }
        out.write_all(&(context_json.len() as u64).to_le_bytes())?;
        out.write_all(&context_json)?;
        for preview in &analysis.person_previews {
            let bytes = preview.as_deref().unwrap_or(&[]);
            out.write_all(&(bytes.len() as u64).to_le_bytes())?;
            out.write_all(bytes)?;
        }
        write_flow_list(&mut out, &analysis.face_flows, true)?;
        write_flow_list(&mut out, &analysis.face_smooth_flows, false)?;
    write_flow_list(&mut out, &analysis.body_slim_flows, false)?;
        out.flush()?;
        drop(out);
        std::fs::rename(&temporary, &file)
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        eprintln!("[pm-ai] analysis cache write failed: {error}");
    }
}

fn optional_bytes(reader: &mut impl Read, len: usize) -> Option<Option<Vec<u8>>> {
    if len == 0 {
        Some(None)
    } else {
        read_bytes(reader, len).map(Some)
    }
}

fn read_u32(reader: &mut impl Read) -> Option<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Option<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_i32(reader: &mut impl Read) -> Option<i32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(i32::from_le_bytes(bytes))
}

fn read_f32(reader: &mut impl Read) -> Option<f32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    let v = f32::from_le_bytes(bytes);
    v.is_finite().then_some(v)
}

const FLOW_QUANT_SCALE: f32 = 128.0;

fn write_quantized_flow(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = (v * FLOW_QUANT_SCALE).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    out.write_all(&buf)
}

fn read_quantized_flow(reader: &mut impl Read, count: usize) -> Option<Vec<f32>> {
    let raw = read_bytes(reader, count.checked_mul(2)?)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(2) {
        let q = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(q as f32 / FLOW_QUANT_SCALE);
    }
    Some(out)
}

fn write_flow_list(
    out: &mut impl Write,
    flows: &[Option<FaceFlowField>],
    with_subtle: bool,
) -> std::io::Result<()> {
    out.write_all(&(flows.len() as u32).to_le_bytes())?;
    for flow_opt in flows {
        match flow_opt {
            None => out.write_all(&[0u8])?,
            Some(flow) => {
                out.write_all(&[1u8])?;
                out.write_all(&flow.width.to_le_bytes())?;
                out.write_all(&flow.height.to_le_bytes())?;
                for v in flow.flow_from_source {
                    out.write_all(&v.to_le_bytes())?;
                }
                for v in flow.source_from_flow_rot {
                    out.write_all(&v.to_le_bytes())?;
                }
                write_quantized_flow(out, &flow.primary_xy)?;
                if with_subtle {
                    write_quantized_flow(out, &flow.subtle_xy)?;
                }
            }
        }
    }
    Ok(())
}

fn read_flow_list(
    reader: &mut impl Read,
    with_subtle: bool,
) -> Option<Vec<Option<FaceFlowField>>> {
    let flow_count = read_u32(reader)? as usize;
    if flow_count > 64 {
        return None;
    }
    let mut flows = Vec::with_capacity(flow_count);
    for _ in 0..flow_count {
        let mut present = [0u8; 1];
        reader.read_exact(&mut present).ok()?;
        if present[0] == 0 {
            flows.push(None);
            continue;
        }
        let width = read_u32(reader)?;
        let height = read_u32(reader)?;
        if width == 0 || height == 0 || width > 512 || height > 512 {
            return None;
        }
        let mut flow_from_source = [0.0f32; 6];
        for v in &mut flow_from_source {
            *v = read_f32(reader)?;
        }
        let mut source_from_flow_rot = [0.0f32; 4];
        for v in &mut source_from_flow_rot {
            *v = read_f32(reader)?;
        }
        let count = (width as usize).checked_mul(height as usize)?.checked_mul(2)?;
        let primary_xy = read_quantized_flow(reader, count)?;
        let subtle_xy = if with_subtle {
            read_quantized_flow(reader, count)?
        } else {
            Vec::new()
        };
        flows.push(Some(FaceFlowField {
            width,
            height,
            flow_from_source,
            source_from_flow_rot,
            primary_xy,
            subtle_xy,
        }));
    }
    Some(flows)
}

fn read_bytes(reader: &mut impl Read, len: usize) -> Option<Vec<u8>> {
    if len > MAX_BLOB_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_parser::{LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS};
    use crate::pose::PoseInstance;
    use crate::Face;

    /// Every test gets its own photo path, so entries never collide inside the
    /// shared cache directory and can be removed through the key afterwards.
    fn test_directory(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "pm-ai-cache-{name}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(directory.join("models")).unwrap();
        directory
    }

    fn photo_key(photo: &Path) -> AnalysisCacheKey {
        AnalysisCacheKey::for_photo(photo, &photo.parent().unwrap().join("models")).unwrap()
    }

    fn sample_analysis(previews: bool) -> PhotoAnalysis {
        let pixels = 2 * 2;
        let mut bank = vec![0u8; pixels * LOCAL_TONE_CHANNELS];
        bank[LOCAL_TONE_PERSON_SLOTS * 0 + 0] = 200;
        bank[LOCAL_TONE_PERSON_SLOTS * 1 + 3] = 150;
        PhotoAnalysis {
            context: AIContext {
                faces: vec![Face {
                    bbox: [10.0, 20.0, 110.0, 160.0],
                    score: 0.98,
                    kps: [
                        [40.0, 60.0],
                        [90.0, 60.0],
                        [65.0, 90.0],
                        [45.0, 120.0],
                        [85.0, 120.0],
                    ],
                    landmarks: vec![[1.5, 2.5], [3.5, 4.5]],
                    skin_tone: [0.8, 0.6, 0.5],
                    regions: Some(crate::FaceRegions {
                        eye_l: [40.0, 60.0, 8.0],
                        eye_r: [90.0, 60.0, 8.0],
                        mouth: [65.0, 120.0, 20.0, 10.0],
                    }),
                    person_id: None,
                    instance_id: None,
                }],
                poses: Vec::<PoseInstance>::new(),
                model: MODEL_REVISION.into(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: 4000,
            source_height: 3000,
            proxy_width: 2,
            proxy_height: 2,
            person_count: 1,
            face_mask_rgba: Some(vec![42; pixels * 4]),
            local_tone_bank: Some(bank),
            retouch_patches: vec![RetouchPatch {
                source_rect: [1, 2, 3, 4],
                rgba: vec![7; 3 * 4 * 4],
            }],
            slot_faces: [0, -1, -1, -1],
            person_previews: if previews {
                [
                    Some(vec![0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3]),
                    None,
                    None,
                    None,
                ]
            } else {
                [None, None, None, None]
            },
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
        }
    }

    fn cleanup(directory: &Path, keys: &[AnalysisCacheKey]) {
        for key in keys {
            if let Some(file) = key.path() {
                let _ = std::fs::remove_file(file);
            }
        }
        let _ = std::fs::remove_dir_all(directory);
    }

    fn assert_same_analysis(actual: PhotoAnalysis, expected: &PhotoAnalysis) {
        assert_eq!(
            serde_json::to_vec(&actual.context).unwrap(),
            serde_json::to_vec(&expected.context).unwrap()
        );
        assert_eq!(actual.source_width, expected.source_width);
        assert_eq!(actual.source_height, expected.source_height);
        assert_eq!(actual.proxy_width, expected.proxy_width);
        assert_eq!(actual.proxy_height, expected.proxy_height);
        assert_eq!(actual.person_count, expected.person_count);
        assert_eq!(actual.face_mask_rgba, expected.face_mask_rgba);
        assert_eq!(actual.local_tone_bank, expected.local_tone_bank);
        assert_eq!(actual.retouch_patches.len(), expected.retouch_patches.len());
        for (patch, expected) in actual.retouch_patches.iter().zip(&expected.retouch_patches) {
            assert_eq!(patch.source_rect, expected.source_rect);
            assert_eq!(patch.rgba, expected.rgba);
        }
        assert_eq!(actual.slot_faces, expected.slot_faces);
        assert_eq!(actual.person_previews, expected.person_previews);
    }

    #[test]
    fn explicit_cache_roots_are_isolated_without_environment_changes() {
        let dir = test_directory("explicit-roots");
        let photo = dir.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let a = dir.join("cache-a");
        let b = dir.join("cache-b");
        let before = std::env::var_os("PM_AI_CACHE_DIR");
        write_in(&key, &sample_analysis(false), &a);
        assert!(read_in(&key, &a).is_some());
        assert!(read_in(&key, &b).is_none());
        assert_ne!(cache_file_in(&key, &a), cache_file_in(&key, &b));
        assert_eq!(before, std::env::var_os("PM_AI_CACHE_DIR"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_writers_publish_complete_cache_entries() {
        let dir = test_directory("concurrent");
        let photo = dir.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let root = dir.join("cache");
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let key = key.clone();
                let root = root.clone();
                std::thread::spawn(move || write_in(&key, &sample_analysis(false), &root))
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        assert_same_analysis(read_in(&key, &root).unwrap(), &sample_analysis(false));
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn round_trip_preserves_every_field() {
        let directory = test_directory("roundtrip");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let analysis = sample_analysis(true);
        write(&key, &analysis);
        assert!(key.path().unwrap().is_file());
        assert_same_analysis(read(&key).unwrap(), &analysis);
        cleanup(&directory, &[key]);
    }

    #[test]
    fn round_trip_without_optional_payloads() {
        let directory = test_directory("minimal");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let mut analysis = sample_analysis(false);
        analysis.face_mask_rgba = None;
        analysis.local_tone_bank = None;
        analysis.retouch_patches.clear();
        analysis.slot_faces = [-1; 4];
        analysis.person_count = 0;
        write(&key, &analysis);
        assert_same_analysis(read(&key).unwrap(), &analysis);
        cleanup(&directory, &[key]);
    }

    #[test]
    fn modelset_key_tracks_directory_and_model_metadata() {
        let directory = test_directory("modelset");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        std::fs::write(directory.join("other.png"), b"other").unwrap();
        let models = directory.join("models");
        let other_models = directory.join("other-models");
        std::fs::create_dir(&other_models).unwrap();
        let key = modelset_key(&models).unwrap();
        let other_key = modelset_key(&other_models).unwrap();
        assert_ne!(key, other_key);
        assert_eq!(key, modelset_key(&models.join(".")).unwrap());
        assert!(modelset_key(&directory.join("missing-models")).is_none());

        let key = photo_key(&photo);
        let other_dir_key = AnalysisCacheKey::for_photo(&photo, &other_models).unwrap();
        let other_photo_key = photo_key(&directory.join("other.png"));
        assert_ne!(key.path(), other_dir_key.path());
        assert_ne!(key.path(), other_photo_key.path());
        write(&key, &sample_analysis(false));
        assert!(
            read(&other_dir_key).is_none(),
            "another model set never reuses an entry"
        );
        assert!(
            read(&other_photo_key).is_none(),
            "another photo never reuses an entry"
        );
        assert_same_analysis(read(&key).unwrap(), &sample_analysis(false));
        cleanup(&directory, &[key]);
    }

    #[test]
    fn installing_replacing_or_removing_a_model_invalidates_entries() {
        let directory = test_directory("metadata");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let models = directory.join("models");
        std::fs::write(models.join(ANALYSIS_MODEL_FILES[0]), b"detector").unwrap();
        let initial = photo_key(&photo);
        write(&initial, &sample_analysis(false));
        let mut written = vec![initial.clone()];
        // Every optional model must invalidate a detector-only cache when installed.
        for name in &ANALYSIS_MODEL_FILES[1..] {
            let model = models.join(name);
            std::fs::write(&model, b"model").unwrap();
            assert_ne!(initial.modelset, photo_key(&photo).modelset);
            assert!(read(&photo_key(&photo)).is_none());
            std::fs::remove_file(model).unwrap();
        }
        let model = models.join(ANALYSIS_MODEL_FILES[4]);
        std::fs::write(&model, b"model").unwrap();
        let added = photo_key(&photo);
        write(&added, &sample_analysis(false));
        written.push(added.clone());
        std::fs::write(&model, b"larger model").unwrap();
        assert_ne!(
            added.modelset,
            photo_key(&photo).modelset,
            "size change must invalidate"
        );
        assert!(read(&photo_key(&photo)).is_none());
        let model_file = std::fs::File::options().write(true).open(&model).unwrap();
        let modified = std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 1_000);
        model_file
            .set_times(std::fs::FileTimes::new().set_modified(modified))
            .unwrap();
        let before = photo_key(&photo);
        write(&before, &sample_analysis(false));
        written.push(before.clone());
        model_file
            .set_times(
                std::fs::FileTimes::new()
                    .set_modified(modified + std::time::Duration::from_micros(1)),
            )
            .unwrap();
        drop(model_file);
        assert_ne!(
            before.modelset,
            photo_key(&photo).modelset,
            "mtime change must invalidate"
        );
        assert!(read(&photo_key(&photo)).is_none());
        std::fs::remove_file(model).unwrap();
        assert_eq!(initial.modelset, photo_key(&photo).modelset);
        assert!(
            read(&photo_key(&photo)).is_some(),
            "restoring the original models restores the entry"
        );
        cleanup(&directory, &written);
    }

    #[test]
    fn editing_the_photo_invalidates_its_entry() {
        let directory = test_directory("photo-meta");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        write(&key, &sample_analysis(false));
        assert!(read(&key).is_some());
        std::fs::write(&photo, b"photo, edited").unwrap();
        let edited = photo_key(&photo);
        assert_ne!(key, edited);
        assert!(
            read(&edited).is_none(),
            "changed bytes must not reuse the stale entry"
        );
        cleanup(&directory, &[key]);
    }

    #[test]
    fn read_rejects_invalid_metadata_and_contents() {
        let directory = test_directory("invalid");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        write(&key, &sample_analysis(false));
        let file = key.path().unwrap();
        assert!(read(&AnalysisCacheKey {
            path: key.path.clone(),
            photo_meta: (key.photo_meta.0 + 1, key.photo_meta.1),
            modelset: key.modelset,
        })
        .is_none());
        assert!(read(&AnalysisCacheKey {
            path: key.path.clone(),
            photo_meta: (key.photo_meta.0, key.photo_meta.1 + 1),
            modelset: key.modelset,
        })
        .is_none());

        let valid = std::fs::read(&file).unwrap();
        let old_revision = b"scrfd_2.5g+lm106+sapiens2-pose308+sapiens2-seg1b-logits29+segnext22-protected+modelscope-retouch-b011563+eye-white-iris-v1+sapiens2-matting1b+pipeline-v29";
        let mut old = valid[..8].to_vec();
        old.extend_from_slice(&(old_revision.len() as u32).to_le_bytes());
        old.extend_from_slice(old_revision);
        old.extend_from_slice(&valid[12 + MODEL_REVISION.len()..]);
        std::fs::write(&file, &old).unwrap();
        assert!(
            read(&key).is_none(),
            "wrong detector/landmark coordinates from the prior revision cannot be reused"
        );
        // magic, revision string, photo path
        for offset in [0, 12, 12 + MODEL_REVISION.len() + 8] {
            let mut invalid = valid.clone();
            invalid[offset] ^= 1;
            std::fs::write(&file, invalid).unwrap();
            assert!(read(&key).is_none());
        }
        std::fs::write(&file, &valid[..valid.len() - 1]).unwrap();
        assert!(read(&key).is_none(), "truncated payloads are rejected");
        let mut trailing = valid.clone();
        trailing.push(0);
        std::fs::write(&file, trailing).unwrap();
        assert!(read(&key).is_none(), "trailing bytes are rejected");
        std::fs::write(&file, &valid).unwrap();
        assert!(read(&key).is_some());
        cleanup(&directory, &[key]);
    }

    #[test]
    fn read_bytes_rejects_oversized_lengths_before_allocating() {
        assert_eq!(
            read_bytes(&mut &[1, 2, 3][..], 3).as_deref(),
            Some(&[1, 2, 3][..])
        );
        assert!(
            read_bytes(&mut &[1, 2, 3][..], 4).is_none(),
            "short payloads are rejected"
        );
        assert!(read_bytes(&mut &[][..], MAX_BLOB_BYTES + 1).is_none());
        assert!(read_bytes(&mut &[][..], usize::MAX).is_none());
    }

    #[test]
    fn read_rejects_non_jpeg_person_previews() {
        let directory = test_directory("previews");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let mut analysis = sample_analysis(false);
        analysis.person_previews[1] = Some(vec![1, 2, 3]);
        write(&key, &analysis);
        assert!(
            read(&key).is_none(),
            "a preview that is not a JPEG is corruption"
        );
        cleanup(&directory, &[key]);
    }

    #[test]
    fn missing_photo_or_model_directory_disables_caching() {
        let directory = test_directory("disabled");
        let photo = directory.join("photo.png");
        assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("models")).is_none());
        std::fs::write(&photo, b"photo").unwrap();
        assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("missing-models")).is_none());
        assert!(AnalysisCacheKey::for_photo(&photo, &directory.join("models")).is_some());
        cleanup(&directory, &[]);
    }
}
