use anyhow::{bail, Result};
pub use pm_engine::project::CurveBank;
pub use pm_engine::{AdjustParams, Frame};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::PathBuf};

pub const SDK_ABI_VERSION: u32 = 1;
pub const RECIPE_VERSION: u32 = 1;
pub const SDK_VERSION: &str = env!("CARGO_PKG_VERSION");
fn identity_curves() -> CurveBank {
    std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    pub dcp_profile_path: Option<PathBuf>,
}
impl Default for Recipe {
    fn default() -> Self {
        Self {
            version: RECIPE_VERSION,
            params: AdjustParams::default(),
            curves: identity_curves(),
            local_curves: HashMap::new(),
            dcp_profile_path: None,
        }
    }
}
impl Recipe {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = std::fs::canonicalize(path.as_ref())?;
        let mut recipe: Self = serde_json::from_slice(&std::fs::read(&path)?)?;
        if let Some(profile) = &mut recipe.dcp_profile_path {
            if profile.is_relative() {
                *profile = path
                    .parent()
                    .expect("canonical file has parent")
                    .join(&profile);
            }
        }
        recipe.validate()?;
        Ok(recipe)
    }
    pub fn validate(&self) -> Result<()> {
        if self.version != RECIPE_VERSION {
            bail!(
                "unsupported recipe version {}; supported: {}",
                self.version,
                RECIPE_VERSION
            );
        }
        for degree in crate::student::degrees(&self.params) {
            if !degree.is_finite() || !(0.0..=100.0).contains(&degree) {
                bail!("student retouch strengths must be finite in [0,100]");
            }
        }
        if self
            .local_curves
            .keys()
            .any(|k| usize::from(*k) >= pm_engine::LOCAL_ADJUSTMENT_RECORDS)
        {
            bail!("local curve record is out of range");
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportOptions {
    pub path: PathBuf,
    pub format: String,
    pub quality: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub worker_path: String,
    pub ptx_target: String,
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
    pub ai_analysis: Option<AnalysisSummary>,
}

/// Owned, tightly packed RGBA8 sRGB display pixels. Alpha is straight, stride
/// is width*4 bytes. No pointer to worker-owned memory escapes the SDK.
#[derive(Debug, Clone)]
pub struct RenderedFrame {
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
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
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
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub ms: f64,
    pub bytes_written: u64,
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
    pub models_configured: bool,
    pub cache_enabled: bool,
    pub missing_models: Vec<String>,
}
