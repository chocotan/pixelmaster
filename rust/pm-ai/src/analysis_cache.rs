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
//!   magic(8) rev_len u32 + rev | path_len u64 + path | mtime u64 | size u64 | photo_sha256(32)
//!   source_w/h u32 | proxy_w/h u32 | person_count u32 | slot_faces 4xi32
//!   face_mask_len u64 + bytes (0 = absent) | bank_len u64 + bytes
//!   retouch_count u32 + { rect 4xu32, len u64 + bytes }*
//!   context_json_len u64 + bytes
//!   person_previews 4x { len u64 + bytes (0 = absent) }
//!   legacy face/smooth/body flow lists (i16 quantized, unchanged)
//!   body_materials_len u64 + bounded section: pose/source+proxy bbox,
//!     ordinary route (None/0/1), optional three-condition base F32 fields,
//!     bounded scoped feedback (selection, conditions, source/O1 hashes, raw F32),
//!     optional local rectangle

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::analyzer::{PhotoAnalysis, MODEL_REVISION};
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::body_shaping_materials::{validate_materials, BodyShapingPersonMaterial, ScopedBodyFeedback, MAX_FEEDBACK_SCOPES, MAX_PERSON_MATERIALS};
use crate::body_shaping_scene::SceneKey;
use crate::body_shaping_v1::BodyShapingFlowField;
use crate::face_flow::FaceFlowField;
use crate::retouch::RetouchPatch;
use crate::AIContext;

const CACHE_MAGIC: &[u8; 8] = b"PMAIC11\0";
pub const MODELSET_SALT: &[u8] = &*b"pm-ai-modelset-cache-v2\0";
const MAX_BLOB_BYTES: usize = 512 * 1024 * 1024;
const MAX_CONTEXT_BYTES: usize = 16 * 1024 * 1024;
/// 64px JPEG face crops; far below this even with pathological EXIF.
const MAX_PREVIEW_BYTES: usize = 256 * 1024;
const PREVIEW_SLOTS: usize = 4;
const ANALYSIS_MAX_EDGE: u32 = 2048;

// Keep in sync with the files loaded by NativePhotoAnalyzer::analyze.
const ANALYSIS_MODEL_FILES: [&str; 13] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "yolov8n_pose.onnx",
    "body_parsing_v5_base.onnx",
    "face_parsing_segnext22.onnx",
    "face_slim_flow.onnx",
    "face_smooth_flow.onnx",
    "body_slim_flow.onnx",
    "pm_landmark_142.onnx",
    "pm_landmark_ext52.onnx",
    crate::body_condition_v1::MODEL_FILENAME,
    crate::body_shaping_v1::MODEL_FILENAME,
    crate::body_shaping_local_v1::MODEL_FILENAME,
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
    photo_sha256: [u8; 32],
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
            photo_sha256: file_sha256(path)?,
            modelset: modelset_key(models_dir)?,
        })
    }

    /// Build a cache identity reusing pre-computed `(photo_sha256, modelset)` digests
    /// (avoiding redundant multi-megabyte RAW hashing and model directory scans).
    pub fn from_digests(path: &Path, photo_sha256: [u8; 32], modelset: [u8; 32]) -> Option<Self> {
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
            photo_sha256,
            modelset,
        })
    }

    /// The verified model set that produced or validated this analysis entry.
    pub fn modelset_digest(&self) -> [u8; 32] {
        self.modelset
    }

    /// The file this entry lives in, or `None` when no cache directory is
    /// configured (`PM_AI_CACHE_DIR`, `XDG_CACHE_HOME` or `HOME`).
    pub fn path(&self) -> Option<PathBuf> {
        cache_file(self)
    }
}

fn file_sha256(path: &Path) -> Option<[u8; 32]> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Some(hash.finalize().into())
}

/// Cheap version guard for the same files consumed by `modelset_key`.
/// Contents are hashed only when one of these file identities changes.
pub fn modelset_file_stamps(models_dir: &Path) -> Option<Vec<Option<pm_cache::SourceFileStat>>> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    ANALYSIS_MODEL_FILES.iter().map(|name| {
        let path = crate::model_paths::resolve_model_file(&directory, name);
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => pm_cache::stat_file(&path).ok().map(Some),
            Ok(_) => None,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match path.symlink_metadata() {
                    Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => Some(None),
                    _ => None,
                }
            }
            Err(_) => None,
        }
    }).collect()
}

/// Hash the canonical model directory together with the size and nanosecond
/// mtime of every analysis model. The body condition and two body-shaping models
/// also hash file contents and their input versions. Missing models hash as absent so that
/// installing one invalidates a detector-only cache.
///
/// Legacy models retain their metadata identity.
pub fn modelset_key(models_dir: &Path) -> Option<[u8; 32]> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    let directory_bytes = directory.as_os_str().as_encoded_bytes();
    let mut hash = Sha256::new();
    hash.update(crate::body_condition_v1::INPUT_VERSION.as_bytes());
    hash.update(crate::body_shaping_v1::INPUT_VERSION.as_bytes());
    hash.update(crate::body_shaping_local_v1::INPUT_VERSION.as_bytes());
    hash.update(crate::body_shaping_scene::RGB_RECONSTRUCTION_VERSION.as_bytes());
    hash.update((directory_bytes.len() as u64).to_le_bytes());
    hash.update(directory_bytes);
    for name in ANALYSIS_MODEL_FILES {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        let path = crate::model_paths::resolve_model_file(&directory, name);
        match std::fs::metadata(&path) {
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
                // P0-2: hash actual loaded content of every present analysis model.
                hash.update(file_sha256(&path)?);
            }
            Ok(_) => return None,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match path.symlink_metadata() {
                    Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => hash.update([0]),
                    _ => return None,
                }
            }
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
    hash.update(CACHE_MAGIC);
    hash.update(MODEL_REVISION.as_bytes());
    hash.update(key.photo_sha256);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisComponent {
    DetectorsAndLandmarks,
    FaceAndSkinMasks,
    LocalToneBank,
    FaceFlows,
    BodyShapingMaterials,
}

#[derive(Clone, Debug, Default)]
pub struct AnalysisRequirements {
    pub components: Vec<AnalysisComponent>,
}

/// Verify that `analysis` contains every component required by active consumers
/// before allowing `AnalysisReady` transition (`Q2.4`).
pub fn photo_analysis_covers(analysis: &PhotoAnalysis, req: &AnalysisRequirements) -> bool {
    if analysis.context.model != MODEL_REVISION {
        return false;
    }
    for comp in &req.components {
        let ok = match comp {
            AnalysisComponent::DetectorsAndLandmarks => true,
            AnalysisComponent::FaceAndSkinMasks => analysis.face_mask_rgba.is_some(),
            AnalysisComponent::LocalToneBank => analysis.local_tone_bank.is_some(),
            AnalysisComponent::FaceFlows => {
                analysis.context.faces.is_empty()
                    || !analysis.face_flows.is_empty()
                    || !analysis.face_smooth_flows.is_empty()
            }
            AnalysisComponent::BodyShapingMaterials => {
                analysis.context.poses.is_empty()
                    || analysis.body_shaping_materials.len() == analysis.context.poses.len()
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Read an optional typed chunk (`0` = None, `1` = verified-zero buffer, `2` = Zstd level-1 + SHA256).
fn read_typed_chunk(reader: &mut impl Read, expected_exact_len: Option<usize>) -> Option<Option<Vec<u8>>> {
    let mut tag = [0u8; 1];
    reader.read_exact(&mut tag).ok()?;
    match tag[0] {
        0 => Some(None),
        1 => {
            let raw_len = read_u64(reader)? as usize;
            if raw_len > MAX_BLOB_BYTES || expected_exact_len.is_some_and(|exp| raw_len != exp) {
                return None;
            }
            let mut buf = Vec::new();
            buf.try_reserve_exact(raw_len).ok()?;
            buf.resize(raw_len, 0);
            Some(Some(buf))
        }
        2 => {
            let raw_len = read_u64(reader)? as usize;
            let comp_len = read_u64(reader)? as usize;
            if raw_len > MAX_BLOB_BYTES
                || comp_len > MAX_BLOB_BYTES + 4096
                || expected_exact_len.is_some_and(|exp| raw_len != exp)
            {
                return None;
            }
            let expected_sha = read_bytes(reader, 32)?;
            let comp = read_bytes(reader, comp_len)?;
            let decoded = zstd::bulk::decompress(&comp, raw_len).ok()?;
            if decoded.len() != raw_len {
                return None;
            }
            let actual_sha: [u8; 32] = Sha256::digest(&decoded).into();
            if actual_sha.as_slice() != expected_sha.as_slice() {
                return None;
            }
            Some(Some(decoded))
        }
        _ => None,
    }
}

/// Write an optional typed chunk. Never uses `slot_faces < 0` to skip buffers: only marks `AllZero`
/// when every single byte in `bytes` is genuinely zero (`body_parser.rs` background channel stays intact).
fn write_typed_chunk(out: &mut impl Write, data: Option<&[u8]>) -> std::io::Result<()> {
    let Some(bytes) = data else {
        return out.write_all(&[0u8]);
    };
    if bytes.iter().all(|&b| b == 0) {
        out.write_all(&[1u8])?;
        out.write_all(&(bytes.len() as u64).to_le_bytes())?;
        return Ok(());
    }
    let comp = zstd::bulk::compress(bytes, 1).map_err(std::io::Error::other)?;
    let sha: [u8; 32] = Sha256::digest(bytes).into();
    out.write_all(&[2u8])?;
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(&(comp.len() as u64).to_le_bytes())?;
    out.write_all(&sha)?;
    out.write_all(&comp)
}

fn read_file(key: &AnalysisCacheKey, path: &Path) -> Option<PhotoAnalysis> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    decode_from_reader(key, &mut reader)
}

fn decode_from_reader(key: &AnalysisCacheKey, reader: &mut impl Read) -> Option<PhotoAnalysis> {
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).ok()?;
    if &magic != CACHE_MAGIC {
        return None;
    }
    let revision_len = read_u32(reader)? as usize;
    if revision_len != MODEL_REVISION.len()
        || read_bytes(reader, revision_len)? != MODEL_REVISION.as_bytes()
    {
        return None;
    }
    let path_len = read_u64(reader)? as usize;
    let expected_path = key.path.to_string_lossy();
    if path_len != expected_path.len()
        || read_bytes(reader, path_len)? != expected_path.as_bytes()
    {
        return None;
    }
    if read_u64(reader)? != key.photo_meta.0
        || read_u64(reader)? != key.photo_meta.1
        || read_bytes(reader, 32)? != key.photo_sha256
        || read_bytes(reader, 32)? != key.modelset
    {
        return None;
    }
    let source_width = read_u32(reader)?;
    let source_height = read_u32(reader)?;
    let proxy_width = read_u32(reader)?;
    let proxy_height = read_u32(reader)?;
    if source_width == 0
        || source_height == 0
        || proxy_width == 0
        || proxy_height == 0
        || proxy_width > ANALYSIS_MAX_EDGE
        || proxy_height > ANALYSIS_MAX_EDGE
    {
        return None;
    }
    let person_count = read_u32(reader)?;
    if person_count as usize > crate::body_parser::LOCAL_TONE_PERSON_SLOTS {
        return None;
    }
    let mut slot_faces = [-1; 4];
    for slot in &mut slot_faces {
        *slot = read_i32(reader)?;
    }

    let expected_face_len = (proxy_width as usize).checked_mul(proxy_height as usize)?.checked_mul(4)?;
    let face_mask_rgba = read_typed_chunk(reader, Some(expected_face_len))?;

    let expected_bank_len = (proxy_width as usize)
        .checked_mul(proxy_height as usize)?
        .checked_mul(crate::body_parser::LOCAL_TONE_CHANNELS)?;
    let local_tone_bank = read_typed_chunk(reader, Some(expected_bank_len))?;

    let retouch_count = read_u32(reader)? as usize;
    if retouch_count > PREVIEW_SLOTS {
        return None;
    }
    let mut retouch_patches = Vec::with_capacity(retouch_count);
    let mut tiles = 0u64;
    for _ in 0..retouch_count {
        let source_rect = [
            read_u32(reader)?,
            read_u32(reader)?,
            read_u32(reader)?,
            read_u32(reader)?,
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
        let expected = (source_rect[2] as usize)
            .checked_mul(source_rect[3] as usize)?
            .checked_mul(4)?;
        let rgba = read_typed_chunk(reader, Some(expected))??;
        retouch_patches.push(RetouchPatch { source_rect, rgba });
    }

    // Compact metadata tail (`context + previews + flows + body_materials`) inside one Zstd chunk
    let tail_bytes = read_typed_chunk(reader, None)??;
    let mut tail = std::io::Cursor::new(&tail_bytes);

    let context_len = read_u64(&mut tail)? as usize;
    if context_len > MAX_CONTEXT_BYTES {
        return None;
    }
    let context: AIContext = serde_json::from_slice(&read_bytes(&mut tail, context_len)?).ok()?;
    if context.model != MODEL_REVISION
        || slot_faces
            .iter()
            .any(|index| *index < -1 || (*index >= 0 && *index as usize >= context.faces.len()))
    {
        return None;
    }

    let mut person_previews = [None, None, None, None];
    for slot in person_previews.iter_mut() {
        let length = read_u64(&mut tail)? as usize;
        if length > MAX_PREVIEW_BYTES {
            return None;
        }
        if length != 0 {
            let preview = read_bytes(&mut tail, length)?;
            if !preview.starts_with(&[0xFF, 0xD8]) {
                return None;
            }
            *slot = Some(preview);
        }
    }

    let face_flows = read_flow_list(&mut tail, true)?;
    let face_smooth_flows = read_flow_list(&mut tail, false)?;
    let body_slim_flows = read_flow_list(&mut tail, false)?;
    let body_shaping_materials = read_body_materials(
        &mut tail,
        &context.poses,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
    )?;

    let mut tail_trailing = [0; 1];
    if tail.read(&mut tail_trailing).ok()? != 0 {
        return None;
    }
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
        body_shaping_materials,
    })
}

/// Persist `analysis` under `key` atomically (temporary file + rename).
pub fn write(key: &AnalysisCacheKey, analysis: &PhotoAnalysis) {
    if let Some(file) = cache_file(key) {
        write_file(key, analysis, &file);
    }
}

pub fn write_in(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, root: &Path) {
    write_file(key, analysis, &cache_file_in(key, root));
}

pub fn store_blob_key(key: &AnalysisCacheKey) -> String {
    let mut hash = Sha256::new();
    hash.update(MODELSET_SALT);
    hash.update(CACHE_MAGIC);
    hash.update(MODEL_REVISION.as_bytes());
    hash.update(key.photo_sha256);
    hash.update(key.modelset);
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("pmaic11-{hex}")
}

/// Store `PhotoAnalysis` (`PMAIC11\0`) inside unified `pm_cache::CacheStore` under the 6 GiB `BaseCache` partition.
pub fn write_to_store(
    store: &pm_cache::CacheStore,
    key: &AnalysisCacheKey,
    analysis: &PhotoAnalysis,
    pin: pm_cache::PinLevel,
) -> anyhow::Result<()> {
    let encoded = encode_to_bytes(key, analysis)?;
    let manifest = serde_json::json!({
        "magic": "PMAIC11",
        "model_rev": MODEL_REVISION,
        "source_w": analysis.source_width,
        "source_h": analysis.source_height,
        "proxy_w": analysis.proxy_width,
        "proxy_h": analysis.proxy_height,
        "person_count": analysis.person_count,
    });
    store.put_blob(pm_cache::PutBlobRequest {
        blob_key: &store_blob_key(key),
        partition: pm_cache::CachePartition::BaseCache,
        manifest_bytes: &serde_json::to_vec(&manifest)?,
        payload: &encoded,
        pin_level: pin,
        epoch: 1,
    })?;
    Ok(())
}

pub fn read_from_store(store: &pm_cache::CacheStore, key: &AnalysisCacheKey) -> Option<PhotoAnalysis> {
    let decoded = store
        .get_blob(&store_blob_key(key), MAX_BLOB_BYTES as u64)
        .ok()??;
    let mut cursor = std::io::Cursor::new(&decoded.payload);
    decode_from_reader(key, &mut cursor)
}

fn encode_to_bytes(key: &AnalysisCacheKey, analysis: &PhotoAnalysis) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    write_encoded(key, analysis, &mut out)?;
    Ok(out)
}

fn write_encoded(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, out: &mut impl Write) -> std::io::Result<()> {
    validate_materials(
        &analysis.body_shaping_materials,
        &analysis.context.poses,
        analysis.source_width,
        analysis.source_height,
        analysis.proxy_width,
        analysis.proxy_height,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e:#}")))?;
    let context_json = serde_json::to_vec(&analysis.context)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    out.write_all(CACHE_MAGIC)?;
    out.write_all(&(MODEL_REVISION.len() as u32).to_le_bytes())?;
    out.write_all(MODEL_REVISION.as_bytes())?;
    let path_bytes = key.path.to_string_lossy();
    out.write_all(&(path_bytes.len() as u64).to_le_bytes())?;
    out.write_all(path_bytes.as_bytes())?;
    out.write_all(&key.photo_meta.0.to_le_bytes())?;
    out.write_all(&key.photo_meta.1.to_le_bytes())?;
    out.write_all(&key.photo_sha256)?;
    out.write_all(&key.modelset)?;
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
    write_typed_chunk(out, analysis.face_mask_rgba.as_deref())?;
    write_typed_chunk(out, analysis.local_tone_bank.as_deref())?;
    out.write_all(&(analysis.retouch_patches.len() as u32).to_le_bytes())?;
    for patch in &analysis.retouch_patches {
        for value in patch.source_rect {
            out.write_all(&value.to_le_bytes())?;
        }
        write_typed_chunk(out, Some(&patch.rgba))?;
    }

    let mut tail = Vec::new();
    tail.write_all(&(context_json.len() as u64).to_le_bytes())?;
    tail.write_all(&context_json)?;
    for preview in &analysis.person_previews {
        let bytes = preview.as_deref().unwrap_or(&[]);
        tail.write_all(&(bytes.len() as u64).to_le_bytes())?;
        tail.write_all(bytes)?;
    }
    write_flow_list(&mut tail, &analysis.face_flows, true)?;
    write_flow_list(&mut tail, &analysis.face_smooth_flows, false)?;
    write_flow_list(&mut tail, &analysis.body_slim_flows, false)?;
    write_body_materials(&mut tail, &analysis.body_shaping_materials)?;
    write_typed_chunk(out, Some(&tail))?;
    out.flush()
}

fn write_file(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, file: &Path) {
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
        write_encoded(key, analysis, &mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::rename(&temporary, file)
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        eprintln!("[pm-ai] analysis cache write failed: {error}");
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

// Independent from the legacy i16 flow codec: preserve every F32 bit and both axes.
const BODY_FLOW_VALUES: usize = 256 * 256 * 2;
const BODY_FIELD_BYTES: usize = 8 + 8 + 40 + 8 + BODY_FLOW_VALUES * 4;
const MAX_BODY_SCOPE_BYTES: usize = 4 + MAX_PERSON_MATERIALS * 5 + 128 + BODY_FIELD_BYTES;
const MAX_BODY_SECTION_BYTES: usize = 4 + MAX_PERSON_MATERIALS
    * (43 + 3 * BODY_FIELD_BYTES + MAX_FEEDBACK_SCOPES * MAX_BODY_SCOPE_BYTES + 40 + 512 * 512);

fn body_materials_bytes(materials: &[BodyShapingPersonMaterial]) -> usize {
    4 + materials.iter().map(|material| {
        43 + usize::from(material.base_fields.is_some()) * 3 * BODY_FIELD_BYTES
            + material.feedback_scopes.iter().map(|scope| 4 + scope.key.pose_indices.len() * 5 + 128 + BODY_FIELD_BYTES).sum::<usize>()
            + material.local_mask.as_ref().map_or(0, |mask| 40 + mask.encoded_labels.len())
    }).sum::<usize>()
}

fn write_f32s(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn write_body_field(out: &mut impl Write, field: &BodyShapingFlowField) -> std::io::Result<()> {
    out.write_all(&field.width.to_le_bytes())?;
    out.write_all(&field.height.to_le_bytes())?;
    out.write_all(&field.condition.to_le_bytes())?;
    write_f32s(out, &field.flow_from_source)?;
    write_f32s(out, &field.source_from_flow)?;
    out.write_all(&(field.interleaved_xy.len() as u64).to_le_bytes())?;
    write_f32s(out, &field.interleaved_xy)
}

fn write_body_materials(out: &mut impl Write, materials: &[BodyShapingPersonMaterial]) -> std::io::Result<()> {
    let length = body_materials_bytes(materials);
    if length > MAX_BODY_SECTION_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "body material section too large"));
    }
    out.write_all(&(length as u64).to_le_bytes())?;
    out.write_all(&(materials.len() as u32).to_le_bytes())?;
    for material in materials {
        out.write_all(&(material.pose_index as u32).to_le_bytes())?;
        write_f32s(out, &material.source_bbox)?;
        write_f32s(out, &material.proxy_bbox)?;
        let normal_condition = match material.normal_condition {
            None => 0,
            Some(0) => 1,
            Some(1) => 2,
            Some(_) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid ordinary body condition")),
        };
        out.write_all(&[normal_condition])?;
        out.write_all(&[u8::from(material.base_fields.is_some())])?;
        if let Some(fields) = &material.base_fields {
            for field in fields { write_body_field(out, field)?; }
        }
        if material.feedback_scopes.len() > MAX_FEEDBACK_SCOPES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "too many body feedback scopes"));
        }
        out.write_all(&(material.feedback_scopes.len() as u32).to_le_bytes())?;
        for feedback in &material.feedback_scopes {
            feedback.key.validate(materials.len()).map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
            if !crate::body_shaping_scene::is_sha256_hex(&feedback.stage_rgb_sha256) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid body feedback O1 SHA256"));
            }
            out.write_all(&(feedback.key.pose_indices.len() as u32).to_le_bytes())?;
            for &index in &feedback.key.pose_indices { out.write_all(&(index as u32).to_le_bytes())?; }
            out.write_all(&feedback.key.condition_codes)?;
            out.write_all(feedback.key.source_rgb_sha256.as_bytes())?;
            out.write_all(feedback.stage_rgb_sha256.as_bytes())?;
            write_body_field(out, &feedback.field)?;
        }
        out.write_all(&[u8::from(material.local_mask.is_some())])?;
        if let Some(mask) = &material.local_mask {
            for value in [mask.width, mask.height, mask.source_width, mask.source_height] {
                out.write_all(&value.to_le_bytes())?;
            }
            write_f32s(out, &mask.roi_origin)?;
            write_f32s(out, &mask.source_from_mask)?;
            out.write_all(&(mask.encoded_labels.len() as u64).to_le_bytes())?;
            out.write_all(&mask.encoded_labels)?;
        }
    }
    Ok(())
}

fn read_presence(reader: &mut impl Read) -> Option<bool> {
    let mut byte = [0];
    reader.read_exact(&mut byte).ok()?;
    match byte[0] {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

fn read_f32_array<const N: usize>(reader: &mut impl Read) -> Option<[f32; N]> {
    let raw = read_bytes(reader, N * 4)?;
    let mut values = [0.0; N];
    for (slot, chunk) in values.iter_mut().zip(raw.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        *slot = v;
    }
    Some(values)
}

fn read_body_field(reader: &mut impl Read, expected_condition: i64) -> Option<BodyShapingFlowField> {
    let width = read_u32(reader)?;
    let height = read_u32(reader)?;
    let mut condition = [0; 8];
    reader.read_exact(&mut condition).ok()?;
    let condition = i64::from_le_bytes(condition);
    if width != 256 || height != 256 || condition != expected_condition {
        return None;
    }
    let flow_from_source = read_f32_array(reader)?;
    let source_from_flow = read_f32_array(reader)?;
    if read_u64(reader)? != BODY_FLOW_VALUES as u64 {
        return None;
    }
    let raw = read_bytes(reader, BODY_FLOW_VALUES * 4)?;
    let mut interleaved_xy = Vec::new();
    interleaved_xy.try_reserve_exact(BODY_FLOW_VALUES).ok()?;
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        interleaved_xy.push(v);
    }
    let field = BodyShapingFlowField { width, height, condition, flow_from_source, source_from_flow, interleaved_xy };
    field.validate().ok()?;
    Some(field)
}

fn read_body_fields(reader: &mut impl Read) -> Option<Option<[BodyShapingFlowField; 3]>> {
    if !read_presence(reader)? {
        return Some(None);
    }
    Some(Some([read_body_field(reader, 0)?, read_body_field(reader, 1)?, read_body_field(reader, 2)?]))
}

fn read_body_materials(
    reader: &mut impl Read,
    poses: &[crate::pose::PoseInstance],
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> Option<Vec<BodyShapingPersonMaterial>> {
    let length = read_u64(reader)?;
    if length < 4 || length > MAX_BODY_SECTION_BYTES as u64 {
        return None;
    }
    let mut section = reader.take(length);
    let count = read_u32(&mut section)? as usize;
    if count > MAX_PERSON_MATERIALS || (count != 0 && count != poses.len()) {
        return None;
    }
    let mut materials = Vec::with_capacity(count);
    for index in 0..count {
        let pose_index = read_u32(&mut section)? as usize;
        if pose_index != index {
            return None;
        }
        let source_bbox = read_f32_array(&mut section)?;
        let proxy_bbox = read_f32_array(&mut section)?;
        let mut normal_condition = [0];
        section.read_exact(&mut normal_condition).ok()?;
        let normal_condition = match normal_condition[0] {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            _ => return None,
        };
        let base_fields = read_body_fields(&mut section)?;
        let scope_count = read_u32(&mut section)? as usize;
        if scope_count > MAX_FEEDBACK_SCOPES { return None; }
        let mut feedback_scopes = Vec::with_capacity(scope_count);
        for _ in 0..scope_count {
            let selected_count = read_u32(&mut section)? as usize;
            if selected_count == 0 || selected_count > poses.len() || selected_count > MAX_PERSON_MATERIALS { return None; }
            let mut pose_indices = Vec::with_capacity(selected_count);
            for _ in 0..selected_count { pose_indices.push(read_u32(&mut section)? as usize); }
            let condition_codes = read_bytes(&mut section, selected_count)?;
            let source_rgb_sha256 = String::from_utf8(read_bytes(&mut section, 64)?).ok()?;
            let key = SceneKey { pose_indices, condition_codes, source_rgb_sha256 };
            key.validate(poses.len()).ok()?;
            let position = key.pose_indices.binary_search(&pose_index).ok()?;
            let stage_rgb_sha256 = String::from_utf8(read_bytes(&mut section, 64)?).ok()?;
            if !crate::body_shaping_scene::is_sha256_hex(&stage_rgb_sha256) { return None; }
            let field = read_body_field(&mut section, i64::from(key.condition_codes[position]))?;
            feedback_scopes.push(ScopedBodyFeedback { key, stage_rgb_sha256, field });
        }
        let local_mask = if read_presence(&mut section)? {
            let width = read_u32(&mut section)?;
            let height = read_u32(&mut section)?;
            if width == 0 || height == 0 || width > 512 || height > 512 {
                return None;
            }
            let mask_source_width = read_u32(&mut section)?;
            let mask_source_height = read_u32(&mut section)?;
            let roi_origin = read_f32_array(&mut section)?;
            let source_from_mask = read_f32_array(&mut section)?;
            if read_u64(&mut section)? != u64::from(width) * u64::from(height) {
                return None;
            }
            Some(LocalBodyShapingMask {
                width, height, source_width: mask_source_width, source_height: mask_source_height,
                roi_origin, source_from_mask,
                encoded_labels: read_bytes(&mut section, width as usize * height as usize)?,
            })
        } else {
            None
        };
        materials.push(BodyShapingPersonMaterial { pose_index, source_bbox, proxy_bbox, normal_condition, base_fields, feedback_scopes, local_mask });
    }
    if section.limit() != 0 {
        return None;
    }
    validate_materials(&materials, poses, source_width, source_height, proxy_width, proxy_height).ok()?;
    Some(materials)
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
                    landmarks_194: None,
                    pose_euler: None,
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
            body_shaping_materials: Vec::new(),
        }
    }

    fn sample_body_analysis() -> PhotoAnalysis {
        let mut analysis = sample_analysis(false);
        analysis.proxy_width = 2048;
        analysis.proxy_height = 1536;
        analysis.face_mask_rgba = None;
        analysis.local_tone_bank = None;
        let sx = (analysis.source_width - 1) as f32 / (analysis.proxy_width - 1) as f32;
        let sy = (analysis.source_height - 1) as f32 / (analysis.proxy_height - 1) as f32;
        for pose_index in 0..2 {
            let proxy_bbox = [10.0 + pose_index as f32, 20.0, 13.0 + pose_index as f32, 22.0];
            let bbox = [proxy_bbox[0] * sx, proxy_bbox[1] * sy, proxy_bbox[2] * sx, proxy_bbox[3] * sy];
            let (x, y, side) = crate::body_shaping_v1_inputs::crop_for_bbox(2048, 1536, proxy_bbox).unwrap();
            let scale = (256.0 / f64::from(side)) as f32;
            let inverse = (f64::from(side) / 256.0) as f32;
            analysis.context.poses.push(PoseInstance {
                person_id: pose_index as u8, instance_id: None, bbox, score: 1.0,
                keypoints: [[0.0; 3]; 17], face_index: None, reliability: 1.0,
            });
            analysis.body_shaping_materials.push(BodyShapingPersonMaterial {
                pose_index, source_bbox: bbox, proxy_bbox, normal_condition: None,
                base_fields: Some(std::array::from_fn(|condition| {
                    let mut interleaved_xy: Vec<_> = (0..BODY_FLOW_VALUES)
                        .map(|index| f32::from_bits(0x3e800000 + index as u32 + condition as u32)).collect();
                    interleaved_xy[..3].copy_from_slice(&[-0.0, 1e-30, -1234.5678]);
                    let mut field = BodyShapingFlowField {
                        width: 256, height: 256, condition: condition as i64,
                        flow_from_source: [scale, 0.0, (-f64::from(x) * 256.0 / f64::from(side) - 0.25) as f32,
                            0.0, scale, (-f64::from(y) * 256.0 / f64::from(side) - 0.25) as f32],
                        source_from_flow: [inverse, 0.0, 0.0, inverse], interleaved_xy,
                    };
                    field.scale_to_source(sx, sy).unwrap();
                    field
                })),
                feedback_scopes: Vec::new(),
                local_mask: Some(LocalBodyShapingMask {
                    width: 3, height: 2, encoded_labels: vec![0, 10, 50, 60, 90, 100],
                    roi_origin: [proxy_bbox[0] * sx, proxy_bbox[1] * sy], source_from_mask: [sx, sy],
                    source_width: analysis.source_width, source_height: analysis.source_height,
                }),
            });
        }
        analysis
    }

    fn add_test_feedback(analysis: &mut PhotoAnalysis) {
        let keys = crate::body_shaping_scene::reachable_scene_keys(&analysis.context.poses,
            &analysis.body_shaping_materials, &"a".repeat(64)).unwrap();
        for material in &mut analysis.body_shaping_materials { material.feedback_scopes.clear(); }
        for key in keys {
            for (&index, &code) in key.pose_indices.iter().zip(&key.condition_codes) {
                let material = &mut analysis.body_shaping_materials[index];
                let mut field = material.base_fields.as_ref().unwrap()[code as usize].clone();
                // Test-only independent raw prediction values, sharing crop metadata.
                field.interleaved_xy.fill(-0.9876543 - index as f32);
                field.interleaved_xy[0] = -0.0;
                material.feedback_scopes.push(ScopedBodyFeedback {
                    key: key.clone(), stage_rgb_sha256: "b".repeat(64), field,
                });
            }
        }
    }

    #[test]
    fn body_material_cache_round_trip_preserves_float_bits_geometry_and_optional_states() {
        let dir = test_directory("body-roundtrip");
        let photo = dir.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let root = dir.join("cache");
        let mut analysis = sample_body_analysis();
        analysis.context.faces.push(analysis.context.faces[0].clone());
        for (index, pose) in analysis.context.poses.iter_mut().enumerate() { pose.face_index = Some(index); }
        for normal_condition in [None, Some(0), Some(1)] {
            for empty in [false, true] {
                let mut analysis = analysis.clone();
                analysis.body_shaping_materials[0].normal_condition = normal_condition;
                analysis.body_shaping_materials[1].normal_condition = normal_condition.map(|value| 1 - value);
                if empty {
                    analysis.body_shaping_materials[0].base_fields = None;
                    analysis.body_shaping_materials[1].local_mask = None;
                } else {
                    add_test_feedback(&mut analysis);
                    assert!(analysis.body_shaping_materials.iter().all(|material|
                        material.feedback_scopes.len() == if normal_condition.is_some() { 4 } else { 2 }));
                }
                write_in(&key, &analysis, &root);
                let actual = read_in(&key, &root).unwrap();
                assert_same_analysis(actual.clone(), &analysis);
                let mut expected_bytes = Vec::new();
                let mut actual_bytes = Vec::new();
                write_body_materials(&mut expected_bytes, &analysis.body_shaping_materials).unwrap();
                write_body_materials(&mut actual_bytes, &actual.body_shaping_materials).unwrap();
                assert!(actual_bytes == expected_bytes, "all float bits, conditions, geometry and options must round-trip");
                assert_eq!(actual.body_shaping_materials[0].normal_condition, normal_condition);
                assert_eq!(actual.body_shaping_materials[1].normal_condition, normal_condition.map(|value| 1 - value));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn body_material_cache_rejects_corruption_and_unbounded_sections() {
        let analysis = sample_body_analysis();
        let mut valid = Vec::new();
        write_body_materials(&mut valid, &analysis.body_shaping_materials).unwrap();
        let decode = |bytes: &[u8]| read_body_materials(&mut &bytes[..], &analysis.context.poses, analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height);
        assert!(decode(&valid).is_some());
        const FIELD: usize = 8 + 4 + 4 + 32 + 1 + 1;
        let scope_count = FIELD + 3 * BODY_FIELD_BYTES;
        let local = scope_count + 5;
        let second_pose = local + 40 + 6;
        let changes: Vec<(usize, Vec<u8>)> = vec![
            (0, u64::MAX.to_le_bytes().to_vec()),
            (8, 65u32.to_le_bytes().to_vec()),
            (8, 1u32.to_le_bytes().to_vec()),
            (12, 9u32.to_le_bytes().to_vec()),
            (second_pose, 0u32.to_le_bytes().to_vec()),
            (16, f32::NAN.to_le_bytes().to_vec()),
            (16, 101.0f32.to_le_bytes().to_vec()),
            (32, 11.0f32.to_le_bytes().to_vec()),
            (FIELD - 2, vec![3]),
            (FIELD - 2, vec![255]),
            (FIELD - 1, vec![2]),
            (FIELD, 255u32.to_le_bytes().to_vec()),
            (FIELD + 8, (-1i64).to_le_bytes().to_vec()),
            (FIELD + 16, f32::INFINITY.to_le_bytes().to_vec()),
            (FIELD + 40, 9.0f32.to_le_bytes().to_vec()),
            (FIELD + 56, u64::MAX.to_le_bytes().to_vec()),
            (FIELD + 64, f32::NAN.to_le_bytes().to_vec()),
            (FIELD + BODY_FIELD_BYTES + 8, 0i64.to_le_bytes().to_vec()),
            (FIELD + BODY_FIELD_BYTES + 24, (-11.0f32).to_le_bytes().to_vec()),
            (scope_count, 5u32.to_le_bytes().to_vec()),
            (local - 1, vec![2]),
            (local, 513u32.to_le_bytes().to_vec()),
            (local + 8, (analysis.source_width + 1).to_le_bytes().to_vec()),
            (local + 16, f32::NAN.to_le_bytes().to_vec()),
            (local + 24, 0.0f32.to_le_bytes().to_vec()),
            (local + 32, u64::MAX.to_le_bytes().to_vec()),
            (local + 40, vec![1]),
            (local + 40, vec![110]),
        ];
        for (offset, bytes) in changes {
            let mut corrupt = valid.clone();
            corrupt[offset..offset + bytes.len()].copy_from_slice(&bytes);
            assert!(decode(&corrupt).is_none(), "accepted corrupted offset {offset}");
        }
        let mut wrong_source = valid.clone();
        for condition in 0..3 {
            let offset = FIELD + condition * BODY_FIELD_BYTES + 24;
            wrong_source[offset..offset + 4].copy_from_slice(&(-1000.0f32).to_le_bytes());
        }
        assert!(decode(&wrong_source).is_none(), "three matching invertible matrices still require the correct source crop");
        for length in [0, 7, 8, FIELD + 64, valid.len() - 1] {
            assert!(decode(&valid[..length]).is_none());
        }
        let mut oversized = ((MAX_BODY_SECTION_BYTES as u64) + 1).to_le_bytes().to_vec();
        oversized.extend_from_slice(&0u32.to_le_bytes());
        assert!(decode(&oversized).is_none());
    }

    #[test]
    fn body_material_cache_write_rejects_invalid_owned_data_without_replacing_valid_entry() {
        let dir = test_directory("body-write");
        let photo = dir.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let key = photo_key(&photo);
        let root = dir.join("cache");
        let analysis = sample_body_analysis();
        write_in(&key, &analysis, &root);
        let file = cache_file_in(&key, &root);
        let valid = std::fs::read(&file).unwrap();
        let changes: &[fn(&mut PhotoAnalysis)] = &[
            |a| a.body_shaping_materials[0].normal_condition = Some(2),
            |a| a.body_shaping_materials[0].normal_condition = Some(255),
            |a| a.body_shaping_materials[0].pose_index = 1,
            |a| a.body_shaping_materials[1].pose_index = 0,
            |a| { a.body_shaping_materials.pop(); },
            |a| a.body_shaping_materials[0].source_bbox[0] += 1.0,
            |a| a.body_shaping_materials[0].proxy_bbox[0] += 1.0,
            |a| { for field in a.body_shaping_materials[0].base_fields.as_mut().unwrap() { field.flow_from_source[2] += 1.0; } },
            |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().roi_origin[0] += 1.0,
            |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_from_mask[0] += 1.0,
            |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[1].condition = 0,
            |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].width = 255,
            |a| { a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy.pop(); },
            |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[0] = f32::NAN,
            |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].source_from_flow[0] = 9.0,
            |a| a.body_shaping_materials[0].base_fields.as_mut().unwrap()[1].flow_from_source[2] += 1.0,
            |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_height += 1,
            |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().encoded_labels[0] = 1,
            |a| a.body_shaping_materials[0].local_mask.as_mut().unwrap().source_from_mask[1] = 0.0,
            |a| { add_test_feedback(a); a.body_shaping_materials[1].feedback_scopes.clear(); },
            |a| { add_test_feedback(a); a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "c".repeat(64); },
            |a| { add_test_feedback(a); a.body_shaping_materials[0].feedback_scopes[0].key.condition_codes[0] = 0; },
            |a| { add_test_feedback(a); a.body_shaping_materials[0].base_fields = None; },
            |a| { a.context.poses[0].bbox[2] = a.context.poses[0].bbox[0]; a.body_shaping_materials[0].source_bbox = a.context.poses[0].bbox; },
        ];
        for change in changes {
            let mut invalid = analysis.clone();
            change(&mut invalid);
            write_in(&key, &invalid, &root);
            assert!(std::fs::read(&file).unwrap() == valid, "invalid write replaced valid entry");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scoped_feedback_cache_rejects_missing_peers_routes_hashes_and_bad_field_metadata() {
        let mut analysis = sample_body_analysis();
        add_test_feedback(&mut analysis);
        let decode = |bytes: &[u8]| read_body_materials(&mut &bytes[..], &analysis.context.poses,
            analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height);
        let mut valid = Vec::new();
        write_body_materials(&mut valid, &analysis.body_shaping_materials).unwrap();
        assert!(decode(&valid).is_some());
        let changes: &[fn(&mut PhotoAnalysis)] = &[
            |a| a.body_shaping_materials[1].feedback_scopes.clear(),
            |a| a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "c".repeat(64),
            |a| a.body_shaping_materials[1].feedback_scopes[0].key.source_rgb_sha256 = "c".repeat(64),
            |a| { let scope = a.body_shaping_materials[0].feedback_scopes[0].clone(); a.body_shaping_materials[0].feedback_scopes.push(scope); },
            |a| a.body_shaping_materials[0].feedback_scopes[0].field.condition = 0,
            |a| a.body_shaping_materials[0].feedback_scopes[0].field.flow_from_source[2] += 1.0,
            |a| a.body_shaping_materials[0].feedback_scopes[0].field.interleaved_xy[1] = f32::NAN,
            |a| a.body_shaping_materials[0].base_fields = None,
        ];
        for change in changes {
            let mut invalid = analysis.clone();
            change(&mut invalid);
            let mut bytes = Vec::new();
            write_body_materials(&mut bytes, &invalid.body_shaping_materials).unwrap();
            assert!(decode(&bytes).is_none());
        }
        const FIELD: usize = 8 + 4 + 4 + 32 + 1 + 1;
        let count = FIELD + 3 * BODY_FIELD_BYTES;
        let scope = count + 4;
        let source_hash = scope + 4 + 2 * 5;
        let field = source_hash + 128;
        for (offset, patch) in [
            (count, 5u32.to_le_bytes().to_vec()),
            (scope, 0u32.to_le_bytes().to_vec()),
            (scope, 65u32.to_le_bytes().to_vec()),
            (scope + 4, 1u32.to_le_bytes().to_vec()),
            (scope + 8, 0u32.to_le_bytes().to_vec()),
            (scope + 12, vec![3]),
            (source_hash, vec![b'G']),
            (source_hash + 64, vec![b'Z']),
            (field + 8, 0i64.to_le_bytes().to_vec()),
            (field + 56, u64::MAX.to_le_bytes().to_vec()),
            (field + 64, f32::NAN.to_le_bytes().to_vec()),
        ] {
            let mut bytes = valid.clone();
            bytes[offset..offset + patch.len()].copy_from_slice(&patch);
            assert!(decode(&bytes).is_none(), "accepted corrupted scope offset {offset}");
        }
        // A successful ordinary cache is tied to every selected person's route.
        analysis.body_shaping_materials[0].normal_condition = Some(0);
        analysis.body_shaping_materials[1].normal_condition = Some(1);
        add_test_feedback(&mut analysis);
        analysis.body_shaping_materials[0].normal_condition = Some(1);
        assert!(validate_materials(&analysis.body_shaping_materials, &analysis.context.poses,
            analysis.source_width, analysis.source_height, analysis.proxy_width, analysis.proxy_height).is_err());
    }

    #[test]
    fn source_content_hash_invalidates_same_size_same_mtime_without_removing_old_cache() {
        let directory = test_directory("photo-content");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"photo").unwrap();
        let modified = std::fs::metadata(&photo).unwrap().modified().unwrap();
        let first = photo_key(&photo);
        let root = directory.join("cache");
        write_in(&first, &sample_analysis(false), &root);
        std::fs::write(&photo, b"other").unwrap();
        std::fs::File::options().write(true).open(&photo).unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(modified)).unwrap();
        let second = photo_key(&photo);
        assert_eq!(first.photo_meta, second.photo_meta);
        assert_ne!(first.photo_sha256, second.photo_sha256);
        assert_ne!(cache_file_in(&first, &root), cache_file_in(&second, &root));
        assert!(read_in(&second, &root).is_none());
        assert!(cache_file_in(&first, &root).exists());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn body_model_content_hash_invalidates_same_size_same_mtime_weights() {
        let dir = test_directory("body-content-hash");
        let models = dir.join("models");
        for filename in [crate::body_condition_v1::MODEL_FILENAME, crate::body_shaping_v1::MODEL_FILENAME, crate::body_shaping_local_v1::MODEL_FILENAME] {
            let path = models.join(filename);
            let absent = modelset_key(&models).unwrap();
            std::fs::write(&path, b"first").unwrap();
            let original_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
            let before = modelset_key(&models).unwrap();
            assert_ne!(absent, before, "installing a candidate must invalidate the absent-model cache");
            std::fs::write(&path, b"other").unwrap();
            std::fs::File::options().write(true).open(&path).unwrap()
                .set_times(std::fs::FileTimes::new().set_modified(original_mtime)).unwrap();
            assert_ne!(before, modelset_key(&models).unwrap(), "new weights must hash actual contents: {filename}");
            std::fs::remove_file(&path).unwrap();
            assert_eq!(absent, modelset_key(&models).unwrap());
            std::fs::create_dir(&path).unwrap();
            assert!(modelset_key(&models).is_none(), "invalid installed directories cannot reuse absent-model caches");
            std::fs::remove_dir(&path).unwrap();
            #[cfg(unix)] {
                std::os::unix::fs::symlink("missing-candidate.onnx", &path).unwrap();
                assert!(modelset_key(&models).is_none(), "invalid installed symlinks cannot reuse absent-model caches");
                std::fs::remove_file(path).unwrap();
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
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
            photo_sha256: key.photo_sha256,
            modelset: key.modelset,
        })
        .is_none());
        assert!(read(&AnalysisCacheKey {
            path: key.path.clone(),
            photo_meta: (key.photo_meta.0, key.photo_meta.1 + 1),
            photo_sha256: key.photo_sha256,
            modelset: key.modelset,
        })
        .is_none());

        let valid = std::fs::read(&file).unwrap();
        let mut previous_format = valid.clone();
        previous_format[..8].copy_from_slice(b"PMAIC10\0");
        std::fs::write(&file, &previous_format).unwrap();
        assert!(read(&key).is_none(), "prior cache format cannot omit scoped RGB feedback");
        assert_eq!(std::fs::read(&file).unwrap(), previous_format, "rejected local caches are retained");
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

    #[test]
    fn no_face_background_channel_preserved_and_large_buffers_compress() {
        let directory = test_directory("pmaic11-no-face-bg");
        let photo = directory.join("bg.png");
        std::fs::write(&photo, b"no-face-photo").unwrap();
        let key = photo_key(&photo);

        let w = 256u32;
        let h = 256u32;
        let px = (w * h) as usize;
        // Simulate body_parser.rs:458 writing background probability into local_tone_bank while slot_faces is [-1; 4]!
        let mut bank = vec![0u8; px * LOCAL_TONE_CHANNELS];
        for i in 0..px {
            bank[i * LOCAL_TONE_CHANNELS + (LOCAL_TONE_CHANNELS - 1)] = 255;
        }
        let analysis = PhotoAnalysis {
            context: AIContext {
                faces: Vec::new(),
                poses: Vec::new(),
                model: MODEL_REVISION.into(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: 2560,
            source_height: 2560,
            proxy_width: w,
            proxy_height: h,
            person_count: 0,
            face_mask_rgba: Some(vec![0u8; px * 4]), // truly all-zero -> uses zero marker
            local_tone_bank: Some(bank.clone()),     // non-zero background despite slot_faces=[-1;4]
            retouch_patches: Vec::new(),
            slot_faces: [-1; 4],
            person_previews: [None, None, None, None],
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        };

        write(&key, &analysis);
        let disk_len = std::fs::metadata(key.path().unwrap()).unwrap().len();
        let raw_len = (px * (4 + LOCAL_TONE_CHANNELS)) as u64;
        assert!(
            disk_len * 20 < raw_len,
            "expected >=20x compression on uniform/zero planes, got disk={disk_len}, raw={raw_len}"
        );

        let roundtrip = read(&key).expect("PMAIC11 read must succeed");
        assert_eq!(roundtrip.slot_faces, [-1; 4]);
        assert_eq!(roundtrip.face_mask_rgba.as_deref(), Some(vec![0u8; px * 4].as_slice()));
        assert_eq!(roundtrip.local_tone_bank.as_deref(), Some(bank.as_slice()));

        let req = AnalysisRequirements {
            components: vec![
                AnalysisComponent::FaceAndSkinMasks,
                AnalysisComponent::LocalToneBank,
            ],
        };
        assert!(photo_analysis_covers(&roundtrip, &req));
        cleanup(&directory, &[key]);
    }
}
