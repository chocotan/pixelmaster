use pm_engine::project::project_root;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Default, PartialEq, Clone, Copy)]
pub(super) enum Scope {
    #[default]
    Current,
    Selected,
    All,
}

impl Scope {
    pub fn count(self, selected: usize, total: usize) -> usize {
        match self {
            Self::Current => 1,
            Self::Selected => selected,
            Self::All => total,
        }
    }
}

pub(super) const FORMATS: [(&str, &str); 4] = [
    ("jpg", "JPEG (.jpg)"),
    ("png", "PNG 8-bit (.png)"),
    ("tiff", "TIFF (.tiff)"),
    ("exr", "OpenEXR HDR (.exr)"),
];
const FILE: &str = ".pm_export_prefs_v1.json";

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Preferences {
    pub custom: bool,
    pub dir: String,
    pub format: String,
    pub quality: u32,
}

impl Default for Preferences {
    fn default() -> Self {
        let stored = project_root()
            .ok()
            .and_then(|root| std::fs::read(root.join(FILE)).ok())
            .and_then(|bytes| serde_json::from_slice::<Self>(&bytes).ok());
        stored
            .filter(|s| {
                (50..=100).contains(&s.quality) && FORMATS.iter().any(|(key, _)| *key == s.format)
            })
            .unwrap_or_else(|| Self {
                custom: false,
                dir: String::new(),
                format: "jpg".into(),
                quality: 95,
            })
    }
}

impl Preferences {
    pub fn valid_directory(&self) -> bool {
        !self.custom || (!self.dir.trim().is_empty() && !self.dir.contains(char::is_control))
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
            PathBuf::from(&self.dir)
        } else {
            default_directory(photo)
        }
    }
}

pub(super) fn default_directory(photo: &Path) -> PathBuf {
    photo
        .parent()
        .unwrap_or(Path::new("."))
        .join("pixelmaster_export")
}
