//! Optional compatibility lookup for paths embedded in immutable historical reports.
//! Rendering and model discovery do not call this adapter.
use std::path::{Component, Path, PathBuf};

/// Retain a usable recorded path. Otherwise each supplied directory is an
/// explicit replacement for the old evaluations or pairs root. Never walk a
/// caller's parents or enumerate unrelated model directories.
pub fn relocate_legacy_ml_path(recorded: &str, roots: &[&Path]) -> PathBuf {
    let original = PathBuf::from(recorded);
    if original.is_file() {
        return original;
    }
    let normalized = recorded.replace('\\', "/");
    let suffix_after = |marker: &str| {
        normalized.strip_prefix(marker).or_else(|| {
            normalized.rsplit_once(&format!("/{marker}")).map(|(_, suffix)| suffix)
        })
    };
    let evaluation = suffix_after("evaluations/");
    let Some(suffix) = evaluation.or_else(|| suffix_after("data/pairs-")) else {
        return original;
    };
    let relative = Path::new(suffix);
    if suffix.is_empty() || !relative.components().all(|c| matches!(c, Component::Normal(_))) {
        return original;
    }
    for root in roots {
        let candidate = root.join(relative);
        if candidate.is_file() {
            return candidate;
        }
    }
    if evaluation.is_some() {
        if let Some(dir) = super::load_config().ok().and_then(|cfg| cfg.evaluations_dir) {
            let candidate = Path::new(&dir).join(relative);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    original
}
