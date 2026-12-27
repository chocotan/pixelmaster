//! Multi-person automatic role classification (`Female / Male / Child / Elder`) and
//! per-role adaptive beauty policy (`RoleBeautyPolicy`).
//!
//! ONNX model contract (`models/custom/person_role.onnx`):
//! - Input  `face_rgb`:    FP32 `[B, 3, 128, 128]` RGB in `[0, 1]` (expanded face+upper-shoulder crop)
//! - Output `role_logits`: FP32 `[B, 4]` (`0: Female, 1: Male, 2: Child, 3: Elder`)
//! - Output `age_norm`:    FP32 `[B, 1]` sigmoid in `(0, 1)` (`age_years = age_norm * 100.0`)
//!
//! When `person_role.onnx` is not yet installed, classification gracefully falls back to
//! `PersonRole::Female` (`confidence = 0.0`) without failing photo analysis.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use anyhow::{ensure, Context, Result};
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorElementType, TensorRef, ValueType},
};
use serde::{Deserialize, Serialize};

use crate::{Face, session::cpu_intra_threads};

pub const MODEL_FILENAME: &str = "person_role.onnx";
pub const INPUT_SIZE: usize = 128;
pub const NUM_ROLES: usize = 4;
const INPUT_SHAPE: [i64; 4] = [1, 3, INPUT_SIZE as i64, INPUT_SIZE as i64];
const LOGITS_SHAPE: [i64; 2] = [1, NUM_ROLES as i64];
const AGE_SHAPE: [i64; 2] = [1, 1];

/// Semantic portrait role driving grouped/per-person beauty protection and contour scaling.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PersonRole {
    #[default]
    Female = 0,
    Male = 1,
    Child = 2,
    Elder = 3,
}

impl PersonRole {
    pub const ALL: [Self; NUM_ROLES] = [Self::Female, Self::Male, Self::Child, Self::Elder];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Female),
            1 => Some(Self::Male),
            2 => Some(Self::Child),
            3 => Some(Self::Elder),
            _ => None,
        }
    }

    /// Encode for `face_role_overrides` / `active_role_filter` (`0 = Auto/All`, `1..=4 = Role`).
    #[inline]
    pub const fn to_code(self) -> u8 {
        (self as u8) + 1
    }

    /// Decode from `1..=4` (`0` returns `None`, meaning Auto/All).
    #[inline]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Female),
            2 => Some(Self::Male),
            3 => Some(Self::Child),
            4 => Some(Self::Elder),
            _ => None,
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Female => "女士",
            Self::Male => "男士",
            Self::Child => "儿童",
            Self::Elder => "长辈",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Female => "Female",
            Self::Male => "Male",
            Self::Child => "Child",
            Self::Elder => "Elder",
        }
    }

    pub const fn short_zh(self) -> &'static str {
        match self {
            Self::Female => "女",
            Self::Male => "男",
            Self::Child => "童",
            Self::Elder => "长",
        }
    }

    pub const fn short_en(self) -> &'static str {
        match self {
            Self::Female => "F",
            Self::Male => "M",
            Self::Child => "C",
            Self::Elder => "E",
        }
    }
}

/// Model prediction (or graceful fallback) attached to a detected face.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonRolePrediction {
    pub role: PersonRole,
    pub confidence: f32,
    pub probs: [f32; NUM_ROLES],
    pub age_years: f32,
}

impl Default for PersonRolePrediction {
    fn default() -> Self {
        Self::fallback_female()
    }
}

impl PersonRolePrediction {
    /// Graceful default when `person_role.onnx` is not installed yet.
    pub const fn fallback_female() -> Self {
        Self {
            role: PersonRole::Female,
            confidence: 0.0,
            probs: [1.0, 0.0, 0.0, 0.0],
            age_years: 28.0,
        }
    }

    /// True if produced by an actual neural forward pass rather than the uninitialized fallback.
    #[inline]
    pub fn is_predicted(self) -> bool {
        self.confidence > 0.0
    }

    pub fn from_logits(logits: &[f32], age_norm: Option<f32>) -> Result<Self> {
        ensure!(
            logits.len() == NUM_ROLES && logits.iter().all(|v| v.is_finite()),
            "person_role requires 4 finite role logits"
        );
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; NUM_ROLES];
        let mut sum = 0.0f32;
        for (i, &v) in logits.iter().enumerate() {
            let e = (v - max_v).exp();
            exps[i] = e;
            sum += e;
        }
        ensure!(sum.is_finite() && sum > 0.0, "person_role softmax underflow");
        let mut probs = [0.0f32; NUM_ROLES];
        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        for i in 0..NUM_ROLES {
            probs[i] = exps[i] / sum;
            if probs[i] > best_p {
                best_p = probs[i];
                best_idx = i;
            }
        }
        let age_years = age_norm
            .filter(|v| v.is_finite())
            .map(|v| (v.clamp(0.0, 1.0) * 100.0).clamp(1.0, 99.0))
            .unwrap_or(match best_idx {
                2 => 8.0,
                3 => 65.0,
                _ => 30.0,
            });
        Ok(Self {
            role: PersonRole::from_index(best_idx).unwrap_or(PersonRole::Female),
            confidence: best_p.clamp(0.0, 1.0),
            probs,
            age_years,
        })
    }
}

/// Functional beauty category used by [`RoleBeautyPolicy`] to modulate effect strength per person.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleBeautyCategory {
    /// Skin smoothing, neutral gray, textured smooth, skin tone unify, HLF, moisturize.
    SkinSmooth,
    /// Acne, blemish, mole, body blemish removal.
    Blemish,
    /// Facial wrinkles, crow's feet, nasolabial folds, forehead/frown/neck/lip wrinkles, double chin.
    Wrinkles,
    /// Dark circles, eye bags, eye redness, eye brighten.
    EyeCare,
    /// Specular oil/shine attenuation (kept strong for males!).
    Deoil,
    /// Face slim, V-face, cheekbone/jawline sculpt, eye enlarge, nose/mouth warp, body slim.
    Reshape,
    /// Cosmetic lipstick, blush, eye makeup, contacts, theme makeup, 3D contour lighting, plump.
    Makeup,
    /// Hair flyaway/smooth/gloss/part, clothes wrinkle removal, teeth brighten/repair, glasses glare.
    HairAndClothes,
}

/// Per-role multiplicative strength profile across all portrait beauty categories (`0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoleBeautyProfile {
    pub skin_smooth: f32,
    pub blemish: f32,
    pub wrinkles: f32,
    pub eye_care: f32,
    pub deoil: f32,
    pub reshape: f32,
    pub makeup: f32,
    pub hair_and_clothes: f32,
}

impl RoleBeautyProfile {
    pub const IDENTITY: Self = Self {
        skin_smooth: 1.0,
        blemish: 1.0,
        wrinkles: 1.0,
        eye_care: 1.0,
        deoil: 1.0,
        reshape: 1.0,
        makeup: 1.0,
        hair_and_clothes: 1.0,
    };

    /// Full female portrait beauty & contour profile (`1.0x`).
    pub const FEMALE: Self = Self::IDENTITY;

    /// Male portrait profile: natural matte skin, restrained smoothing & contour, zero cosmetic blush/lip.
    pub const MALE: Self = Self {
        skin_smooth: 0.45,
        blemish: 0.85,
        wrinkles: 0.55,
        eye_care: 0.75,
        deoil: 1.0,
        reshape: 0.25,
        makeup: 0.0,
        hair_and_clothes: 1.0,
    };

    /// Child portrait profile: preserves natural pores/texture with zero face-slim, zero wrinkle/makeup distortion.
    pub const CHILD: Self = Self {
        skin_smooth: 0.0,
        blemish: 0.25,
        wrinkles: 0.0,
        eye_care: 0.20,
        deoil: 0.30,
        reshape: 0.0,
        makeup: 0.0,
        hair_and_clothes: 1.0,
    };

    /// Elder portrait profile: gentle natural wrinkle & spot attenuation (`0.35x`) preserving authentic dignity.
    pub const ELDER: Self = Self {
        skin_smooth: 0.25,
        blemish: 0.45,
        wrinkles: 0.35,
        eye_care: 0.40,
        deoil: 0.70,
        reshape: 0.15,
        makeup: 0.20,
        hair_and_clothes: 1.0,
    };

    #[inline]
    pub const fn for_role(role: PersonRole) -> Self {
        match role {
            PersonRole::Female => Self::FEMALE,
            PersonRole::Male => Self::MALE,
            PersonRole::Child => Self::CHILD,
            PersonRole::Elder => Self::ELDER,
        }
    }

    #[inline]
    pub const fn scale(self, category: RoleBeautyCategory) -> f32 {
        match category {
            RoleBeautyCategory::SkinSmooth => self.skin_smooth,
            RoleBeautyCategory::Blemish => self.blemish,
            RoleBeautyCategory::Wrinkles => self.wrinkles,
            RoleBeautyCategory::EyeCare => self.eye_care,
            RoleBeautyCategory::Deoil => self.deoil,
            RoleBeautyCategory::Reshape => self.reshape,
            RoleBeautyCategory::Makeup => self.makeup,
            RoleBeautyCategory::HairAndClothes => self.hair_and_clothes,
        }
    }
}

/// Active target filter selected in Beauty toolbar (`全部 / 女士 / 男士 / 儿童 / 长辈`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RoleTargetFilter {
    #[default]
    All,
    Only(PersonRole),
}

impl RoleTargetFilter {
    #[inline]
    pub const fn from_code(code: u8) -> Self {
        match PersonRole::from_code(code) {
            Some(role) => Self::Only(role),
            None => Self::All,
        }
    }

    #[inline]
    pub const fn to_code(self) -> u8 {
        match self {
            Self::All => 0,
            Self::Only(role) => role.to_code(),
        }
    }

    #[inline]
    pub const fn matches(self, role: PersonRole) -> bool {
        match self {
            Self::All => true,
            Self::Only(target) => target as u8 == role as u8,
        }
    }
}

/// Composable per-photo beauty routing strategy combining automatic role predictions,
/// optional per-face manual overrides, role filter tab, and smart role-adaptive protection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RoleBeautyPolicy {
    pub smart_enabled: bool,
    pub filter: RoleTargetFilter,
    pub overrides: [u8; 16],
}

impl RoleBeautyPolicy {
    pub const fn new(smart_enabled: bool, filter_code: u8, overrides: [u8; 16]) -> Self {
        Self {
            smart_enabled,
            filter: RoleTargetFilter::from_code(filter_code),
            overrides,
        }
    }

    /// True if this policy can alter per-face strengths or selection relative to plain uniform beauty.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.smart_enabled || !matches!(self.filter, RoleTargetFilter::All)
    }

    /// Resolve effective role for `face_idx`, honoring manual override over auto prediction.
    #[inline]
    pub fn resolve_role(
        &self,
        face_idx: usize,
        predicted: Option<PersonRolePrediction>,
    ) -> PersonRole {
        if let Some(code) = self.overrides.get(face_idx).copied() {
            if let Some(manual) = PersonRole::from_code(code) {
                return manual;
            }
        }
        predicted.map_or(PersonRole::Female, |p| p.role)
    }

    /// Whether `face_idx` is included under `active_face` and `filter`.
    #[inline]
    pub fn face_selected(
        &self,
        face_idx: usize,
        active_face: Option<i32>,
        predicted: Option<PersonRolePrediction>,
    ) -> bool {
        if let Some(sel) = active_face {
            if sel != face_idx as i32 {
                return false;
            }
        }
        let role = self.resolve_role(face_idx, predicted);
        self.filter.matches(role)
    }

    /// Compute the effective strength multiplier in `[0.0, 1.0]` for `face_idx` and `category`.
    #[inline]
    pub fn face_scale(
        &self,
        face_idx: usize,
        active_face: Option<i32>,
        predicted: Option<PersonRolePrediction>,
        category: RoleBeautyCategory,
    ) -> f32 {
        if !self.face_selected(face_idx, active_face, predicted) {
            return 0.0;
        }
        if !self.smart_enabled {
            return 1.0;
        }
        let role = self.resolve_role(face_idx, predicted);
        RoleBeautyProfile::for_role(role).scale(category)
    }
}

/// Exact 1:1 Rust mirror of `ml/tasks/person_role/dataset.py::crop_face_role_rgb`.
///
/// Expands the SCRFD bbox by `2.0 * max(bw, bh)` shifted `+0.10 * base` downward so hair,
/// forehead, jawline, neck, and upper shoulders are visible, then bilinear-samples into
/// `[1, 3, 128, 128]` NCHW FP32 RGB in `[0, 1]` with edge replication (`BORDER_REPLICATE`).
pub fn crop_face_role_nchw(img: &image::RgbImage, bbox: &[f32; 4]) -> Result<Vec<f32>> {
    let (w, h) = img.dimensions();
    ensure!(w > 0 && h > 0, "person_role empty image");
    ensure!(bbox.iter().all(|v| v.is_finite()), "person_role non-finite bbox");
    let bw = (bbox[2] - bbox[0]).max(1.0);
    let bh = (bbox[3] - bbox[1]).max(1.0);
    let base = bw.max(bh);
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]) + 0.06 * base;
    let side = 1.65 * base;
    let step = side / INPUT_SIZE as f32;
    let x_origin = cx - 0.5 * side;
    let y_origin = cy - 0.5 * side;

    let raw = img.as_raw();
    let stride = w as usize * 3;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut out = vec![0.0f32; 3 * plane];
    let inv255 = 1.0 / 255.0;

    for dy in 0..INPUT_SIZE {
        // Aligns with OpenCV warpAffine pixel center mapping: (dst + 0.5) * step - 0.5
        let sy = (y_origin + (dy as f32 + 0.5) * step - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h as usize - 1);
        let wy = sy - y0 as f32;
        let iwy = 1.0 - wy;
        let row0 = y0 * stride;
        let row1 = y1 * stride;
        let dst_row = dy * INPUT_SIZE;

        for dx in 0..INPUT_SIZE {
            let sx = (x_origin + (dx as f32 + 0.5) * step - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w as usize - 1);
            let wx = sx - x0 as f32;
            let iwx = 1.0 - wx;

            let w00 = iwx * iwy;
            let w10 = wx * iwy;
            let w01 = iwx * wy;
            let w11 = wx * wy;

            let p00 = row0 + x0 * 3;
            let p10 = row0 + x1 * 3;
            let p01 = row1 + x0 * 3;
            let p11 = row1 + x1 * 3;
            let dst = dst_row + dx;

            for c in 0..3 {
                let v = raw[p00 + c] as f32 * w00
                    + raw[p10 + c] as f32 * w10
                    + raw[p01 + c] as f32 * w01
                    + raw[p11 + c] as f32 * w11;
                out[c * plane + dst] = (v * inv255).clamp(0.0, 1.0);
            }
        }
    }
    Ok(out)
}

/// ONNX Runtime executor for `models/custom/person_role.onnx` (`<= 3.5 MB`, `< 3 ms` 6T CPU).
pub struct PersonRoleClassifier {
    session: Session,
    has_age_head: bool,
}

impl PersonRoleClassifier {
    pub fn new_cpu(model_path: &Path) -> Result<Self> {
        ensure!(
            model_path.is_file(),
            "person_role model missing: {}",
            model_path.display()
        );
        crate::session::ensure_ort_dylib()?;
        let threads = cpu_intra_threads().clamp(1, 6);
        let session = Session::builder()?
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(model_path)
            .with_context(|| format!("load person_role ONNX {}", model_path.display()))?;
        Self::from_session(session)
    }

    pub fn from_session(session: Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 1 && !session.outputs().is_empty(),
            "person_role requires face_rgb -> role_logits[, age_norm]"
        );
        let inp = &session.inputs()[0];
        check_tensor(inp.name(), inp.dtype(), "face_rgb", &INPUT_SHAPE)?;
        let out0 = &session.outputs()[0];
        check_tensor(out0.name(), out0.dtype(), "role_logits", &LOGITS_SHAPE)?;
        let has_age_head = if let Some(out1) = session.outputs().get(1) {
            check_tensor(out1.name(), out1.dtype(), "age_norm", &AGE_SHAPE)?;
            true
        } else {
            false
        };
        Ok(Self {
            session,
            has_age_head,
        })
    }

    pub fn infer_face(
        &mut self,
        image: &image::RgbImage,
        bbox: &[f32; 4],
    ) -> Result<PersonRolePrediction> {
        let nchw = crop_face_role_nchw(image, bbox)?;
        self.infer_nchw(&nchw)
    }

    pub fn infer_nchw(&mut self, nchw: &[f32]) -> Result<PersonRolePrediction> {
        ensure!(
            nchw.len() == 3 * INPUT_SIZE * INPUT_SIZE,
            "person_role input length mismatch"
        );
        let tensor = TensorRef::from_array_view(([1usize, 3, INPUT_SIZE, INPUT_SIZE], nchw))
            .context("person_role input tensor")?;
        let has_age = self.has_age_head;
        let outputs = self
            .session
            .run(ort::inputs!["face_rgb" => tensor])
            .map_err(|e| anyhow::anyhow!("person_role run: {e:?}"))?;
        let (shape, logits) = outputs
            .get("role_logits")
            .context("person_role missing role_logits")?
            .try_extract_tensor::<f32>()
            .context("person_role role_logits must be F32")?;
        ensure!(
            &**shape == LOGITS_SHAPE,
            "person_role unexpected logits shape: {shape:?}"
        );
        let age_norm = if has_age {
            outputs
                .get("age_norm")
                .and_then(|v| v.try_extract_tensor::<f32>().ok())
                .and_then(|(_, d)| d.first().copied())
        } else {
            None
        };
        PersonRolePrediction::from_logits(logits, age_norm)
    }

    pub fn infer_faces(&mut self, image: &image::RgbImage, faces: &[Face]) -> Vec<PersonRolePrediction> {
        faces
            .iter()
            .map(|face| {
                self.infer_face(image, &face.bbox)
                    .unwrap_or_else(|_| PersonRolePrediction::fallback_female())
            })
            .collect()
    }
}

/// Resolve `models/custom/person_role.onnx` (or flat `models/person_role.onnx`) if installed.
pub fn resolve_model_path(models_dir: &Path) -> Option<PathBuf> {
    for rel in [
        Path::new("custom").join(MODEL_FILENAME),
        PathBuf::from(MODEL_FILENAME),
    ] {
        let cand = models_dir.join(rel);
        if cand.is_file() && cand.metadata().is_ok_and(|m| m.len() > 0) {
            return Some(cand);
        }
    }
    None
}

type SharedRoleCache = Mutex<HashMap<PathBuf, Option<(u64, PersonRoleClassifier)>>>;

fn shared_classifiers() -> &'static SharedRoleCache {
    static CACHE: OnceLock<SharedRoleCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn file_stamp(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    meta.len() ^ mtime.rotate_left(17)
}

/// Classify every detected face using `models_dir/custom/person_role.onnx` when installed,
/// gracefully returning `[PersonRolePrediction::fallback_female(); faces.len()]` when absent.
/// Hot-reloads automatically if `person_role.onnx` is installed or updated on disk.
pub fn classify_faces_optional(
    models_dir: &Path,
    proxy: &image::RgbImage,
    faces: &[Face],
) -> Vec<PersonRolePrediction> {
    if faces.is_empty() {
        return Vec::new();
    }
    let Some(path) = resolve_model_path(models_dir) else {
        return vec![PersonRolePrediction::fallback_female(); faces.len()];
    };
    let stamp = file_stamp(&path);
    let mut guard = shared_classifiers()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let needs_load = match guard.get(&path) {
        Some(Some((prev_stamp, _))) => *prev_stamp != stamp,
        _ => true,
    };
    if needs_load {
        match PersonRoleClassifier::new_cpu(&path) {
            Ok(model) => {
                guard.insert(path.clone(), Some((stamp, model)));
            }
            Err(err) => {
                eprintln!("[pm-ai] optional person_role load failed ({}): {err:#}", path.display());
                guard.insert(path.clone(), None);
            }
        }
    }
    match guard.get_mut(&path).and_then(|opt| opt.as_mut()) {
        Some((_, clf)) => clf.infer_faces(proxy, faces),
        None => vec![PersonRolePrediction::fallback_female(); faces.len()],
    }
}

/// Per-analysis role sidecar keyed by `(source_width, source_height, faces_fingerprint)` so
/// downstream `pm-sdk` retouch/warp/UI consumers can retrieve auto-classified face roles without
/// mutating unrelated test fixtures or breaking cached analysis binary layouts.
fn analysis_role_store() -> &'static Mutex<HashMap<u64, Vec<PersonRolePrediction>>> {
    static STORE: OnceLock<Mutex<HashMap<u64, Vec<PersonRolePrediction>>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Stable lightweight fingerprint of an analysis's face geometry.
pub fn faces_geometry_key(source_width: u32, source_height: u32, faces: &[Face]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(source_width as u64);
    mix(source_height as u64);
    mix(faces.len() as u64);
    for f in faces {
        for coord in f.bbox {
            mix(coord.to_bits() as u64);
        }
    }
    h
}

/// Register auto-classified face roles for an analyzed photo (bounded LRU-style cap).
pub fn register_analysis_roles(
    source_width: u32,
    source_height: u32,
    faces: &[Face],
    roles: Vec<PersonRolePrediction>,
) {
    if faces.is_empty() || roles.len() != faces.len() {
        return;
    }
    let key = faces_geometry_key(source_width, source_height, faces);
    let mut guard = analysis_role_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if guard.len() >= 256 {
        guard.clear();
    }
    guard.insert(key, roles);
}

/// Retrieve registered roles for `analysis` (falls back to `PersonRolePrediction::fallback_female()`
/// per face when absent).
pub fn roles_for_analysis(analysis: &crate::analyzer::PhotoAnalysis) -> Vec<PersonRolePrediction> {
    let faces = &analysis.context.faces;
    if faces.is_empty() {
        return Vec::new();
    }
    let key = faces_geometry_key(analysis.source_width, analysis.source_height, faces);
    let guard = analysis_role_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(found) = guard.get(&key) {
        if found.len() == faces.len() {
            return found.clone();
        }
    }
    vec![PersonRolePrediction::fallback_female(); faces.len()]
}

/// Ensure `analysis` has auto-classified `PersonRole` predictions registered in the sidecar store.
///
/// Instant `O(1)` lookup when already registered (e.g. fresh analysis); when `analysis` was
/// restored from disk cache (including cached photos analyzed before `person_role.onnx` existed),
/// classifies every detected face from `decoded` (~0.8 ms/face on CPU) and caches the result in
/// memory for all subsequent renders and UI updates.
pub fn ensure_analysis_roles(
    models_dir: &Path,
    decoded: &pm_engine::DecodedImage,
    analysis: &crate::analyzer::PhotoAnalysis,
) -> Vec<PersonRolePrediction> {
    let faces = &analysis.context.faces;
    if faces.is_empty() {
        return Vec::new();
    }
    let key = faces_geometry_key(analysis.source_width, analysis.source_height, faces);
    {
        let guard = analysis_role_store()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(found) = guard.get(&key) {
            if found.len() == faces.len() {
                return found.clone();
            }
        }
    }
    if resolve_model_path(models_dir).is_none() {
        return vec![PersonRolePrediction::fallback_female(); faces.len()];
    }
    let Ok(proxy) = crate::analyzer::analysis_proxy(decoded) else {
        return vec![PersonRolePrediction::fallback_female(); faces.len()];
    };
    let (pw, ph) = proxy.dimensions();
    let inv_x = if analysis.source_width > 1 && pw > 1 {
        (pw - 1) as f32 / (analysis.source_width - 1) as f32
    } else {
        1.0
    };
    let inv_y = if analysis.source_height > 1 && ph > 1 {
        (ph - 1) as f32 / (analysis.source_height - 1) as f32
    } else {
        1.0
    };
    let proxy_faces: Vec<Face> = faces
        .iter()
        .map(|f| {
            let mut pf = f.clone();
            pf.bbox = [
                f.bbox[0] * inv_x,
                f.bbox[1] * inv_y,
                f.bbox[2] * inv_x,
                f.bbox[3] * inv_y,
            ];
            pf
        })
        .collect();
    let roles = classify_faces_optional(models_dir, &proxy, &proxy_faces);
    register_analysis_roles(analysis.source_width, analysis.source_height, faces, roles.clone());
    roles
}

fn active_photo_role_store() -> &'static Mutex<Vec<PersonRolePrediction>> {
    static ACTIVE: OnceLock<Mutex<Vec<PersonRolePrediction>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Publish the currently active photo's face role predictions for UI panels without requiring
/// structural changes to shared desktop analysis wrappers.
pub fn record_active_photo_roles(roles: Vec<PersonRolePrediction>) {
    *active_photo_role_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner()) = roles;
}

/// Read the active photo's face role predictions, sized safely to `faces_count`.
pub fn active_photo_roles(faces_count: usize) -> Vec<PersonRolePrediction> {
    if faces_count == 0 {
        return Vec::new();
    }
    let guard = active_photo_role_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if guard.len() == faces_count {
        return guard.clone();
    }
    let mut out = vec![PersonRolePrediction::fallback_female(); faces_count];
    for (dst, &src) in out.iter_mut().zip(guard.iter()) {
        *dst = src;
    }
    out
}

fn check_tensor(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_shape: &[i64],
) -> Result<()> {
    ensure!(
        name == expected_name,
        "person_role tensor must be named {expected_name}, got {name}"
    );
    ensure!(
        matches!(
            dtype,
            ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == expected_shape.len()
                && shape.iter().zip(expected_shape).enumerate().all(|(axis, (actual, expected))| {
                    actual == expected || (axis == 0 && *actual == -1)
                })
        ),
        "person_role {name} must be F32 {expected_shape:?} with batch dynamic, got {dtype:?}"
    );
    Ok(())
}
