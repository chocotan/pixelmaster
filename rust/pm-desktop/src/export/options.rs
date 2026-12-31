pub(super) use crate::filmstrip::BatchScope as Scope;
use pm_engine::project::project_root;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub(super) const FORMATS: [(&str, &str); 4] = [
    ("jpg", "JPEG (.jpg)"),
    ("png", "PNG 8-bit (.png)"),
    ("tiff", "TIFF (.tiff)"),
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
