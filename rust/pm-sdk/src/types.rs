use anyhow::{bail, Result};
pub use pm_engine::project::CurveBank;
pub use pm_engine::{AdjustParams, Frame};
pub use pm_render_contract::makeup_presets::{
    FilterId, FilterType, LayerChoice, LipChoice, LipFinish, LipShade, MakeupPresetsV2,
    OverrideState, ThemeChoice,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::PathBuf};

pub const SDK_ABI_VERSION: u32 = 1;
pub const RECIPE_VERSION: u32 = 2;
/// Backend-atomic accepted state plus fields actually owned by this exclusive Session.
/// Payload keys are process-local content identities, not cross-domain revision numbers.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionRevisionSnapshot {
    pub backend: Option<pm_engine::backend::snapshot::BackendRevisionSnapshot>,
    pub sdk: SdkOwnedSnapshot,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SdkOwnedSnapshot {
    pub scope: String,
    pub source_path: Option<PathBuf>,
    pub source_stamp: Option<(u64, std::time::SystemTime)>,
    pub analysis_payload_key: Option<String>,
    pub retouch_revision: u64,
    pub manual_repair_revision: u64,
    pub manual_liquify_revision: u64,
    pub retouch: RetouchSnapshot,
    /// None when the SDK-owned RAW AI path has no accepted publication.
    pub raw: Option<OwnedRawSnapshot>,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OwnedRawSnapshot {
    pub scope: String,
    pub transaction: pm_render_contract::AiTransaction,
    pub raw: pm_render_contract::MappingDescriptor,
    pub metadata: pm_render_contract::BayerMetadata,
    pub model_identity: serde_json::Value,
    pub model_session: u64,
    pub weights_sha256: [u8; 32],
    pub accepted_content: (u64, u64, u64),
    pub accepted_auxiliary: u64,
    pub amount: f32,
    pub dcp_key: String,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RetouchSnapshot {
    pub cache_payload_key: String,
    pub models: Vec<RetouchModelSnapshot>,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RetouchModelSnapshot {
    pub id: String,
    pub weights_sha256: String,
    pub report_sha256: String,
    pub provider: Option<String>,
    pub session_loaded: bool,
}

pub const SDK_VERSION: &str = env!("CARGO_PKG_VERSION");
fn identity_curves() -> CurveBank {
    std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MakeupFaceOverride {
    pub face_id: u64,
    pub makeup_presets: MakeupPresetsV2,
}

fn serialize_params<S: serde::Serializer>(p: &AdjustParams, s: S) -> Result<S::Ok, S::Error> {
    use serde::ser::Error;
    let mut canonical = *p;
    canonical.canonicalize_reshape_sides().map_err(S::Error::custom)?;
    if canonical.makeup_presets.is_none() {
        return canonical.serialize(s);
    }
    crate::overlays::resolve_makeup(p).map_err(S::Error::custom)?;
    let mut json = serde_json::to_value(canonical).map_err(S::Error::custom)?;
    let fields = json.as_object_mut().expect("AdjustParams serializes as an object");
    for key in ["makeupTheme", "makeupThemeAmount", "makeupLipColor", "makeupLipAmount",
        "makeupBlushColor", "makeupBlushAmount", "makeupContactPreset", "makeupContactAmount"] {
        fields.remove(key);
    }
    json.serialize(s)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    #[serde(serialize_with = "serialize_params")]
    pub params: AdjustParams,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub makeup_face_overrides: Vec<MakeupFaceOverride>,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    #[serde(default, skip_serializing_if = "pm_engine::local_pro_grading::LocalProGradingBank::is_empty")]
    pub local_pro_grading: pm_engine::local_pro_grading::LocalProGradingBank,
    pub dcp_profile_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_lut_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_match_ref_path: Option<PathBuf>,
    pub lens_profile_override: Option<String>,
}
impl Default for Recipe {
    fn default() -> Self {
        Self {
            version: RECIPE_VERSION,
            params: AdjustParams::default(),
            makeup_face_overrides: Vec::new(),
            curves: identity_curves(),
            local_curves: HashMap::new(),
            local_pro_grading: pm_engine::local_pro_grading::LocalProGradingBank::new(),
            dcp_profile_path: None,
            global_lut_path: None,
            color_match_ref_path: None,
            lens_profile_override: None,
        }
    }
}
impl Recipe {
    pub(crate) fn color_match_uses_skin_masks(&self) -> bool {
        self.params.color_match_strength > 0.0
            && self.params.color_match_skin_protect > 0.0
            && (self.params.color_match_stats.is_active() || self.color_match_ref_path.is_some())
    }

    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = std::fs::canonicalize(path.as_ref())?;
        let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        if let Some(params) = document.get_mut("params").and_then(|p| p.as_object_mut()) {
            if let Some(legacy) = params.remove("waterySmooth") {
                params.entry("skinGlow").or_insert(legacy);
            }
        }
        let mut recipe: Self = serde_json::from_value(document)?;
        if let Some(profile) = &mut recipe.dcp_profile_path {
            if profile.is_relative() {
                *profile = path
                    .parent()
                    .expect("canonical file has parent")
                    .join(&profile);
            }
        }
        if let Some(lut_path) = &mut recipe.global_lut_path {
            if lut_path.is_relative() {
                *lut_path = path
                    .parent()
                    .expect("canonical file has parent")
                    .join(&lut_path);
            }
        }
        if let Some(cm_path) = &mut recipe.color_match_ref_path {
            if cm_path.is_relative() {
                *cm_path = path
                    .parent()
                    .expect("canonical file has parent")
                    .join(&cm_path);
            }
        }
        recipe.validate()?;
        if recipe.version == 1 {
            recipe.params.migrate_legacy_skin_texture()?;
            recipe.version = RECIPE_VERSION;
        }
        Ok(recipe)
    }
    pub fn validate(&self) -> Result<()> {
        match self.version {
            1 if self.params.skin_texture_overrides.iter().any(Option::is_some) => {
                bail!("skinTextureOverrides requires recipe version 2");
            }
            1 if self.params.has_reshape_sides() || self.params.makeup_presets.is_some()
                || !self.makeup_face_overrides.is_empty() => {
                bail!("reshape sides and typed makeup require recipe version 2");
            }
            1 | RECIPE_VERSION => {}
            version => bail!("unsupported recipe version {version}; supported: 1, {RECIPE_VERSION}"),
        }
        if !crate::overlays::valid_hair_color(&self.params) {
            bail!("hairColorCatalog must be 1, 2 or 3, hairColorPreset an integer in 0..=13 and hairColorAmount in [0,100]");
        }
        let mut params = self.params;
        params.canonicalize_reshape_sides()?;
        crate::overlays::resolve_makeup(&params)?;
        let mut ids = std::collections::HashSet::new();
        for entry in &self.makeup_face_overrides {
            if entry.face_id == 0 || !ids.insert(entry.face_id) {
                bail!("invalid or duplicate makeup face ID {}", entry.face_id);
            }
            params.makeup_presets = Some(entry.makeup_presets);
            crate::overlays::resolve_makeup(&params)?;
        }
        self.params.validate_skin_texture()?;
        self.params.eyelight_params()?;
        crate::retouch::validate_strengths(&self.params)?;
        for degree in crate::retouch::degrees(&self.params) {
            if !degree.is_finite() || !(0.0..=100.0).contains(&degree) {
                bail!("AI retouch strengths must be finite in [0,100]");
            }
        }
        if self
            .local_curves
            .keys()
            .any(|k| usize::from(*k) >= pm_engine::LOCAL_ADJUSTMENT_RECORDS)
        {
            bail!("local curve record is out of range");
        }
        for (&rec, entry) in &self.local_pro_grading {
            if usize::from(rec) >= pm_engine::LOCAL_ADJUSTMENT_RECORDS {
                bail!("local pro grading record {rec} is out of range");
            }
            entry.validate()?;
        }
        for bank in std::iter::once(&self.curves).chain(self.local_curves.values()) {
            for points in bank {
                if points.len() < 2 || points.len() > 256 {
                    bail!("curves need 2..256 control points");
                }
                let mut previous = -f32::INFINITY;
                for &(x, y) in points {
                    if !x.is_finite()
                        || !y.is_finite()
                        || !(0.0..=1.0).contains(&x)
                        || !(0.0..=1.0).contains(&y)
                        || x <= previous
                    {
                        bail!("curve points must be finite, normalized and ordered by x");
                    }
                    previous = x;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct PreviewOptions {
    pub max_width: u32,
    pub max_height: u32,
    pub neutral_compare: bool,
}
impl Default for PreviewOptions {
    fn default() -> Self {
        Self {
            max_width: 2048,
            max_height: 2048,
            neutral_compare: false,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportOptions {
    pub path: PathBuf,
    pub format: String,
    pub quality: u32,
    /// Preserve source EXIF metadata (camera/lens/exposure). Stale `IFD1` thumbnails are always stripped.
    #[serde(default = "default_true")]
    pub include_metadata: bool,
    /// Strip `GPSInfo` (`0x8825`) coordinates when `include_metadata` is enabled.
    #[serde(default)]
    pub strip_gps: bool,
    /// When `false`, publish via atomic no-clobber hard-link using `_1`, `_2`, ... suffixes if `path` exists.
    #[serde(default = "default_true")]
    pub overwrite: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            format: "jpg".into(),
            quality: 95,
            include_metadata: true,
            strip_gps: false,
            overwrite: true,
        }
    }
}

/// 9-point anchor placement for exported image or text watermarks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WatermarkPosition {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    Center,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    #[default]
    BottomRight,
}

/// Extended delivery options for color-managed ICC gamut conversion, JPEG size caps,
/// resizing, exhibition borders, and text/image watermarks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ExportDeliveryOptions {
    pub color_space: pm_engine::ExportColorSpace,
    pub max_file_size_kb: Option<u32>,
    pub max_long_edge: Option<u32>,
    /// Exhibition frame padding width as percentage of `min(width, height)` (`0.0..=20.0`).
    pub border_width_pct: f32,
    /// Border fill color `[R, G, B]` (default white `[255, 255, 255]`).
    pub border_color_rgb: [u8; 3],
    /// Optional UTF-8 text watermark (rendered with shadow for contrast).
    pub watermark_text: Option<String>,
    /// Optional PNG/RGBA logo watermark path layered at `watermark_opacity`.
    pub watermark_image_path: Option<PathBuf>,
    /// Watermark opacity in `0.05..=1.0` (default `0.72`).
    pub watermark_opacity: f32,
    /// 9-point anchor placement inside the final image.
    pub watermark_position: WatermarkPosition,
}

impl Default for ExportDeliveryOptions {
    fn default() -> Self {
        Self {
            color_space: pm_engine::ExportColorSpace::default(),
            max_file_size_kb: None,
            max_long_edge: None,
            border_width_pct: 0.0,
            border_color_rgb: [255, 255, 255],
            watermark_text: None,
            watermark_image_path: None,
            watermark_opacity: 0.72,
            watermark_position: WatermarkPosition::BottomRight,
        }
    }
}

impl ExportDeliveryOptions {
    pub fn has_frame_overlay(&self) -> bool {
        self.border_width_pct > 0.01
            || self
                .watermark_text
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self.watermark_image_path.is_some()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub worker_path: String,
    pub ptx_target: String,
}

fn default_slot_faces() -> Vec<i32> {
    vec![-1; pm_render_contract::semantics::PERSON_SLOTS]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisSummary {
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub faces_count: u32,
    pub poses_count: u32,
    pub has_masks: bool,
    pub from_cache: bool,
    pub has_retouch_patches: bool,
    pub warnings: Vec<String>,
    #[serde(default = "default_slot_faces")]
    pub slot_faces: Vec<i32>,
    #[serde(default)]
    pub face_roles: Vec<pm_ai::person_role::PersonRolePrediction>,
    #[serde(default)]
    pub active_relight_anchor: Option<[f32; 4]>,
}

pub use pm_ai::person_role::{
    active_photo_roles as active_photo_face_roles, PersonRole, PersonRolePrediction,
    RoleBeautyCategory, RoleBeautyPolicy, RoleBeautyProfile, RoleTargetFilter,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LoadedOpticalInfo {
    pub has_embedded: bool,
    pub embedded_source: pm_engine::optical::OpticalProfileSource,
    pub auto_summary: pm_engine::optical::OpticalProfileSummary,
    pub lensfun_summary: Option<pm_engine::optical::OpticalProfileSummary>,
    pub focal_mm: f32,
    pub aperture: f32,
    pub focus_distance_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LoadedWbPreset {
    pub name: String,
    pub label: String,
    pub kelvin: f32,
    pub tint: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedPhotoInfo {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub camera: String,
    pub camera_make: String,
    pub camera_model: String,
    pub is_raw: bool,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
    pub exposure_bias: f64,
    pub as_shot_wb: Option<Vec<f64>>,
    #[serde(default)]
    pub raw_denoise_ready: bool,
    #[serde(default)]
    pub raw_denoise_unavailable_reason: Option<String>,
    #[serde(default)]
    pub source_sha256: Option<String>,
    pub ai_analysis: Option<AnalysisSummary>,
    #[serde(default)]
    pub optical: Option<LoadedOpticalInfo>,
    #[serde(default)]
    pub wb_presets: Vec<LoadedWbPreset>,
    #[serde(default)]
    pub default_dcp_path: Option<String>,
    #[serde(default)]
    pub sony_sr2: Option<pm_engine::sony_sr2::SonySr2Summary>,
}

/// Wall-clock costs for the base material in a prepared analysis. Acquisition includes
/// the producer's analysis or the wait for another subscriber, so these fields overlap.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnalysisTimings {
    pub cache_read_ms: f64,
    pub base_ms: f64,
    pub base_unload_ms: f64,
    pub base_acquire_ms: f64,
    pub digest_ms: f64,
    pub prewarm_ms: f64,
    pub payload_key_ms: f64,
}

/// Owned, tightly packed RGBA8 sRGB display pixels. Alpha is straight, stride
/// is width*4 bytes. No pointer to worker-owned memory escapes the SDK.
/// Host wall-clock stage measurements. L1 and backendWall are aggregates, not additive phases.
/// wgpuMs measures host preparation/encoding; readbackMs includes submitted GPU wait/map/copy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderStageTimings {
    #[serde(default)]
    pub raw_prepare: Vec<pm_render_contract::raw_timing::RawProfileCounters>,
    pub lock_wait_ms: f64,
    pub prepare_ms: f64,
    #[serde(default)]
    pub cache_key_ms: f64,
    #[serde(default)]
    pub cache_restore_ms: f64,
    #[serde(default)]
    pub cache_persist_ms: f64,
    pub l1_ms: f64,
    pub ort_ms: f64,
    pub cpu_compose_ms: f64,
    /// Backend call wall time including submission/readback; not GPU device execution time.
    pub backend_wall_ms: f64,
    /// Host wgpu preparation/encoding excluding the measured submission/readback interval.
    pub wgpu_ms: Option<f64>,
    pub l3_transfer_ms: f64,
    pub readback_ms: Option<f64>,
    pub histogram_ms: f64,
    pub total_native_ms: f64,
    pub cache_status: String,
    pub stage_hits: u32,
    pub stage_misses: u32,
    pub draft_evictions: u32,
    pub gpu_hits: Option<u32>,
    pub gpu_dispatches: Option<u32>,
    pub gpu_dirty_mask: Option<u16>,
    pub output_width: Option<u32>,
    pub output_height: Option<u32>,
    pub provider: Option<String>,
    pub device_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RenderedFrame {
    pub timings: RenderStageTimings,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub gpu_ms: f64,
    pub histogram_r: Vec<u32>,
    pub histogram_g: Vec<u32>,
    pub histogram_b: Vec<u32>,
    pub histogram_luma: Vec<u32>,
}
impl RenderedFrame {
    pub fn stride(&self) -> usize {
        self.width as usize * 4
    }
}
#[derive(Debug, Clone)]
pub struct RegionFrame {
    pub timings: RenderStageTimings,
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub rgba: Vec<u8>,
    pub gpu_ms: f64,
}
#[derive(Debug, Clone)]
pub struct OverlayFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HdrColorMetadata {
    pub primaries: [[f32; 2]; 3],
    pub white_xy: [f32; 2],
    pub reference_white_nits: f32,
    pub peak_linear: f32,
    pub transfer: String,
}
impl From<pm_engine::hdr::HdrColorMetadata> for HdrColorMetadata {
    fn from(color: pm_engine::hdr::HdrColorMetadata) -> Self {
        Self {
            primaries: color.primaries,
            white_xy: color.white_xy,
            reference_white_nits: color.reference_white_nits,
            peak_linear: color.peak_linear,
            transfer: color.transfer.into(),
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub ms: f64,
    pub bytes_written: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_color_metadata: Option<HdrColorMetadata>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HdrExportCapabilities {
    pub pixel_format: String,
    pub color_space: String,
    pub reference_white_nits: f32,
    pub alpha_mode: String,
    pub source_decode_pixel_format: String,
    pub preview: bool,
    pub supported_scopes: Vec<String>,
    pub limitations: Vec<String>,
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderBackendCapability {
    pub backend: String,
    /// Compile-time availability, not a device probe or a promise of readiness.
    pub compiled: bool,
    pub supported_scopes: Vec<String>,
    pub limitations: Vec<String>,
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    pub sdk_version: String,
    pub sdk_abi_version: u32,
    pub recipe_version: u32,
    pub render_schema_revision: u64,
    pub aot_pipeline_revision: u64,
    pub analysis_revision: String,
    pub pixel_format: String,
    pub color_space: String,
    pub export_formats: Vec<String>,
    pub hdr_export: HdrExportCapabilities,
    /// Only the identity already observed by this session; None while lazy/closed.
    pub renderer_identity: Option<pm_render_contract::GpuIdentity>,
    pub render_backends: Vec<RenderBackendCapability>,
    pub models_configured: bool,
    pub cache_enabled: bool,
    pub missing_models: Vec<String>,
}
