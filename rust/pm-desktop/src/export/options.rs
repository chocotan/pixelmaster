pub(super) use crate::filmstrip::BatchScope as Scope;
use pm_engine::project::project_root;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub(super) const FORMATS: [(&str, &str); 5] = [
    ("jpg", "JPEG (.jpg)"),
    ("png", "PNG 8-bit (.png)"),
    ("tiff", "TIFF (.tiff)"),
    ("jxl", "JPEG XL (.jxl)"),
    ("exr", "OpenEXR HDR (.exr)"),
];
const FILE: &str = ".pm_export_prefs_v1.json";

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(super) enum ResizeMode {
    #[default]
    Original,
    LongEdge(u32),
}

impl ResizeMode {
    pub fn max_long_edge(self) -> Option<u32> {
        match self {
            Self::Original => None,
            Self::LongEdge(px) => (px > 0).then_some(px),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Preferences {
    pub custom: bool,
    pub dir: String,
    pub format: String,
    pub quality: u32,
    #[serde(default)]
    pub suffix: String,
    #[serde(default)]
    pub overwrite: bool,
    #[serde(default = "default_true")]
    pub include_metadata: bool,
    #[serde(default)]
    pub strip_gps: bool,
    #[serde(default)]
    pub resize: ResizeMode,
    #[serde(default)]
    pub color_space: pm_engine::ExportColorSpace,
    #[serde(default)]
    pub max_file_size_kb: Option<u32>,
    #[serde(default)]
    pub border_width_pct: f32,
    #[serde(default = "default_border_color")]
    pub border_color_rgb: [u8; 3],
    #[serde(default)]
    pub watermark_enabled: bool,
    #[serde(default)]
    pub watermark_text: String,
    #[serde(default)]
    pub watermark_image_path: Option<String>,
    #[serde(default = "default_watermark_opacity")]
    pub watermark_opacity: f32,
    #[serde(default)]
    pub watermark_position: pm_sdk::WatermarkPosition,
}

fn default_border_color() -> [u8; 3] {
    [255, 255, 255]
}

fn default_watermark_opacity() -> f32 {
    0.72
}

impl Default for Preferences {
    fn default() -> Self {
        let stored = project_root()
            .ok()
            .and_then(|root| std::fs::read(root.join(FILE)).ok())
            .and_then(|bytes| serde_json::from_slice::<Self>(&bytes).ok());
        stored
            .filter(|s| {
                (50..=100).contains(&s.quality)
                    && FORMATS.iter().any(|(key, _)| *key == s.format)
                    && s.valid_suffix()
            })
            .unwrap_or_else(|| Self {
                custom: false,
                dir: String::new(),
                format: "jpg".into(),
                quality: 95,
                suffix: String::new(),
                overwrite: false,
                include_metadata: true,
                strip_gps: false,
                resize: ResizeMode::Original,
                color_space: pm_engine::ExportColorSpace::Srgb,
                max_file_size_kb: None,
                border_width_pct: 0.0,
                border_color_rgb: default_border_color(),
                watermark_enabled: false,
                watermark_text: String::new(),
                watermark_image_path: None,
                watermark_opacity: default_watermark_opacity(),
                watermark_position: pm_sdk::WatermarkPosition::BottomRight,
            })
    }
}

impl Preferences {
    pub fn valid_directory(&self) -> bool {
        !self.custom || (!self.dir.trim().is_empty() && !self.dir.contains(char::is_control))
    }

    pub fn valid_suffix(&self) -> bool {
        let s = self.suffix.trim();
        s.chars().count() <= 32
            && !s.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
            && !s.contains(char::is_control)
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let root = project_root()?;
        let mut file = tempfile::NamedTempFile::new_in(&root)?;
        serde_json::to_writer(&mut file, self)?;
        file.as_file().sync_all()?;
        file.persist(root.join(FILE))?;
        Ok(())
    }

    pub fn directory(&self, photo: &Path) -> PathBuf {
        if self.custom {
            PathBuf::from(self.dir.trim())
        } else {
            default_directory(photo)
        }
    }

    pub fn delivery_options(&self, format: &str) -> pm_sdk::ExportDeliveryOptions {
        let watermark_text = if self.watermark_enabled {
            let trimmed = self.watermark_text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        } else {
            None
        };
        let watermark_image_path = if self.watermark_enabled {
            self.watermark_image_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        } else {
            None
        };
        pm_sdk::ExportDeliveryOptions {
            color_space: self.color_space,
            max_file_size_kb: (format == "jpg").then_some(self.max_file_size_kb).flatten(),
            max_long_edge: self.resize.max_long_edge(),
            border_width_pct: if format == "exr" { 0.0 } else { self.border_width_pct },
            border_color_rgb: self.border_color_rgb,
            watermark_text: if format == "exr" { None } else { watermark_text },
            watermark_image_path: if format == "exr" { None } else { watermark_image_path },
            watermark_opacity: self.watermark_opacity,
            watermark_position: self.watermark_position,
        }
    }

    pub fn filename_preview(&self, photo: &Path) -> String {
        let stem = photo
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let suffix = self.suffix.trim();
        format!("{stem}{suffix}.{}", self.format)
    }
}

pub(super) fn default_directory(photo: &Path) -> PathBuf {
    photo
        .parent()
        .unwrap_or(Path::new("."))
        .join("pixelmaster_export")
}
