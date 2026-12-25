//! Camera factory white balance presets (darktable `wb_presets.json` / `.json.zst`).
//!
//! Discovers and caches darktable's open-source camera white balance multiplier database with
//! `.json.zst` (zstd) priority and plain `.json` fallback, normalizing camera make/model strings
//! and regional aliases so callers can retrieve canonical factory WB presets per camera.

use crate::dcp::{
    camera_alias_class_for_keys, camera_lookup_keys, normalize_model, raw_profiles_root_candidates,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Upper bound on compressed or plain `wb_presets` file read (32 MiB).
const MAX_WB_PRESETS_FILE_BYTES: u64 = 32 << 20;

/// Factory camera white balance preset entry returned to UI / render layers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WbPresetEntry {
    /// Upstream darktable / camera preset identifier (e.g. `"Daylight"`, `"Tungsten"`).
    pub name: String,
    /// Localized Chinese display label (unknown preset names retain their original text).
    pub label: String,
    /// Linear RGB channel multipliers `[r, g, b]`.
    pub channels: [f32; 3],
}

#[derive(Deserialize)]
struct RawWbFile {
    #[serde(default)]
    wb_presets: Vec<RawMakerEntry>,
}

#[derive(Deserialize)]
struct RawMakerEntry {
    maker: String,
    #[serde(default)]
    models: Vec<RawModelEntry>,
}

#[derive(Deserialize)]
struct RawModelEntry {
    model: String,
    #[serde(default)]
    presets: Vec<RawPreset>,
}

#[derive(Deserialize)]
struct RawPreset {
    name: String,
    #[serde(default)]
    tuning: Option<i32>,
    #[serde(default)]
    channels: Vec<f64>,
}

struct WbPresetsDb {
    entries: Vec<Arc<[WbPresetEntry]>>,
    /// Exact normalized full camera key (e.g. `"canon eos r5 mark ii"`) -> index in `entries`.
    by_exact_key: HashMap<String, usize>,
    /// RawTherapee / built-in alias equivalence-class ID -> index in `entries`.
    by_alias_class: HashMap<usize, usize>,
    /// Unambiguous make-stripped model key (used only when caller omits `make`).
    by_model_only: HashMap<String, Option<usize>>,
}

impl WbPresetsDb {
    fn empty() -> Self {
        Self {
            entries: Vec::new(),
            by_exact_key: HashMap::new(),
            by_alias_class: HashMap::new(),
            by_model_only: HashMap::new(),
        }
    }

    fn from_raw(raw: RawWbFile) -> Self {
        let mut db = Self::empty();
        for maker_entry in raw.wb_presets {
            let maker = maker_entry.maker.trim();
            if maker.is_empty() {
                continue;
            }
            for model_entry in maker_entry.models {
                let model = model_entry.model.trim();
                if model.is_empty() {
                    continue;
                }
                let presets = collapse_and_sort_presets(&model_entry.presets);
                if presets.is_empty() {
                    continue;
                }
                let idx = db.entries.len();
                db.entries.push(Arc::from(presets));

                let keys = camera_lookup_keys(maker, model);
                for key in &keys {
                    db.by_exact_key.entry(key.clone()).or_insert(idx);
                }
                if let Some(cls) = camera_alias_class_for_keys(&keys) {
                    db.by_alias_class.entry(cls).or_insert(idx);
                }
                let bare_model = normalize_model(model);
                if !bare_model.is_empty() {
                    db.by_model_only
                        .entry(bare_model)
                        .and_modify(|slot| {
                            if *slot != Some(idx) {
                                *slot = None;
                            }
                        })
                        .or_insert(Some(idx));
                }
            }
        }
        db
    }

    fn lookup(&self, make: &str, model: &str) -> Vec<WbPresetEntry> {
        let keys = camera_lookup_keys(make, model);
        if keys.is_empty() {
            return Vec::new();
        }
        for key in &keys {
            if let Some(&idx) = self.by_exact_key.get(key) {
                return self.entries[idx].to_vec();
            }
        }
        if let Some(cls) = camera_alias_class_for_keys(&keys) {
            if let Some(&idx) = self.by_alias_class.get(&cls) {
                return self.entries[idx].to_vec();
            }
        }
        if make.trim().is_empty() || !is_known_camera_maker(make) {
            let bare = normalize_model(model);
            if let Some(Some(idx)) = self.by_model_only.get(&bare) {
                return self.entries[*idx].to_vec();
            }
            for key in &keys {
                if let Some(Some(idx)) = self.by_model_only.get(key) {
                    return self.entries[*idx].to_vec();
                }
            }
        }
        Vec::new()
    }
}

fn is_known_camera_maker(make: &str) -> bool {
    let norm = normalize_model(make);
    [
        "canon",
        "fujifilm",
        "fuji photo",
        "hasselblad",
        "kodak",
        "eastman kodak",
        "leaf",
        "leica",
        "minolta",
        "konica minolta",
        "nikon",
        "olympus",
        "om digital",
        "om system",
        "panasonic",
        "matsushita",
        "pentax",
        "phase one",
        "ricoh",
        "samsung",
        "sigma",
        "sony",
    ]
    .iter()
    .any(|brand| norm.starts_with(brand))
}

/// Map darktable WB preset English names to Chinese UI labels; unknown names keep original text.
fn localize_preset_name(name: &str) -> String {
    let trimmed = name.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "daylight" | "direct sunlight" | "sunny" => "日光".to_string(),
        "shade" | "shadow" => "阴影".to_string(),
        "cloudy" => "阴天".to_string(),
        "tungsten" | "incandescent" => "钨丝灯".to_string(),
        "incandescent warm" => "暖色钨丝灯".to_string(),
        "fluorescent" => "荧光灯".to_string(),
        "warm white fluorescent" => "暖白荧光灯".to_string(),
        "cool white fluorescent" => "冷白荧光灯".to_string(),
        "day white fluorescent" => "昼白荧光灯".to_string(),
        "daylight fluorescent" => "日光荧光灯".to_string(),
        "white fluorescent" => "白色荧光灯".to_string(),
        "neutral fluorescent" => "中性荧光灯".to_string(),
        "fluorescent high" => "高色温荧光灯".to_string(),
        "high temp. mercury-vapor" | "high temp. mercury-vapor fluorescent" => {
            "高温汞灯".to_string()
        }
        "sodium-vapor fluorescent" => "钠灯".to_string(),
        "flash" | "flash wb" | "flash (auto mode)" => "闪光灯".to_string(),
        "underwater" => "水下".to_string(),
        "evening sun" => "夕阳".to_string(),
        "black & white" => "黑白".to_string(),
        _ => trimmed.to_string(),
    }
}

/// Photographic sort key: Daylight / Shade / Cloudy / Tungsten / Fluorescent / Flash /
/// Underwater / Other named presets / numeric Kelvin presets (ascending K).
fn preset_sort_key(name: &str) -> (u8, u32, String) {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "daylight" => (0, 0, lower),
        "direct sunlight" => (0, 1, lower),
        "sunny" => (0, 2, lower),
        "shade" => (1, 0, lower),
        "shadow" => (1, 1, lower),
        "cloudy" => (2, 0, lower),
        "tungsten" => (3, 0, lower),
        "incandescent" => (3, 1, lower),
        "incandescent warm" => (3, 2, lower),
        "fluorescent" => (4, 0, lower),
        "warm white fluorescent" => (4, 1, lower),
        "cool white fluorescent" => (4, 2, lower),
        "day white fluorescent" => (4, 3, lower),
        "daylight fluorescent" => (4, 4, lower),
        "white fluorescent" => (4, 5, lower),
        "neutral fluorescent" => (4, 6, lower),
        "fluorescent high" => (4, 7, lower),
        "high temp. mercury-vapor" => (4, 8, lower),
        "high temp. mercury-vapor fluorescent" => (4, 9, lower),
        "sodium-vapor fluorescent" => (4, 10, lower),
        "flash" => (5, 0, lower),
        "flash wb" => (5, 1, lower),
        "flash (auto mode)" => (5, 2, lower),
        "underwater" => (6, 0, lower),
        _ => {
            if let Some(num_str) = lower.strip_suffix('k') {
                if let Ok(kelvin) = num_str.trim().parse::<u32>() {
                    return (8, kelvin, lower);
                }
            }
            (7, 0, lower)
        }
    }
}

fn collapse_and_sort_presets(raw_presets: &[RawPreset]) -> Vec<WbPresetEntry> {
    struct Candidate {
        abs_tuning: u32,
        tuning: i32,
        entry: WbPresetEntry,
    }

    let mut chosen: HashMap<String, Candidate> = HashMap::new();
    for preset in raw_presets {
        let name = preset.name.trim();
        if name.is_empty() || preset.channels.len() < 3 {
            continue;
        }
        let r = preset.channels[0] as f32;
        let g = preset.channels[1] as f32;
        let b = preset.channels[2] as f32;
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || r <= 0.0 || g <= 0.0 || b <= 0.0 {
            continue;
        }
        let tuning = preset.tuning.unwrap_or(0);
        let abs_tuning = tuning.unsigned_abs();
        let dedup_key = name.to_ascii_lowercase();
        let replace = match chosen.get(&dedup_key) {
            None => true,
            Some(prev) => {
                abs_tuning < prev.abs_tuning
                    || (abs_tuning == prev.abs_tuning && tuning > prev.tuning)
            }
        };
        if replace {
            chosen.insert(
                dedup_key,
                Candidate {
                    abs_tuning,
                    tuning,
                    entry: WbPresetEntry {
                        name: name.to_string(),
                        label: localize_preset_name(name),
                        channels: [r, g, b],
                    },
                },
            );
        }
    }

    let mut out: Vec<WbPresetEntry> = chosen.into_values().map(|c| c.entry).collect();
    out.sort_by(|a, b| preset_sort_key(&a.name).cmp(&preset_sort_key(&b.name)));
    out
}

fn wb_presets_candidate_paths() -> Vec<(PathBuf, bool)> {
    let mut paths = Vec::with_capacity(12);
    for root in raw_profiles_root_candidates() {
        paths.push((root.join("wb_presets.json.zst"), true));
        paths.push((root.join("wb_presets.json"), false));
    }
    #[cfg(target_os = "linux")]
    {
        paths.push((PathBuf::from("/usr/share/darktable/wb_presets.json"), false));
    }
    paths
}

fn read_bounded_file(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_WB_PRESETS_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_WB_PRESETS_FILE_BYTES {
        return None;
    }
    Some(buf)
}

fn load_wb_presets_db_from_disk() -> WbPresetsDb {
    for (path, compressed) in wb_presets_candidate_paths() {
        if !path.is_file() {
            continue;
        }
        let Some(raw_bytes) = read_bounded_file(&path) else {
            continue;
        };
        let json_bytes = if compressed {
            let Ok(decompressed) = zstd::decode_all(&raw_bytes[..]) else {
                continue;
            };
            decompressed
        } else {
            raw_bytes
        };
        let Ok(parsed) = serde_json::from_slice::<RawWbFile>(&json_bytes) else {
            continue;
        };
        if !parsed.wb_presets.is_empty() {
            return WbPresetsDb::from_raw(parsed);
        }
    }
    WbPresetsDb::empty()
}

fn cached_db() -> &'static WbPresetsDb {
    static DB: OnceLock<WbPresetsDb> = OnceLock::new();
    DB.get_or_init(load_wb_presets_db_from_disk)
}

/// Look up factory white balance presets for a camera `(make, model)`.
///
/// Supports case-insensitive matching, redundant brand prefix stripping, corporate make
/// normalization, Nikon Z spacing/generation variants, Canon `R5m2` <-> `EOS R5 Mark II`,
/// and RawTherapee regional camera aliases. Keeps only standard `tuning == 0` presets (or the
/// minimum `|tuning|` fallback if a preset name only provides non-zero tuning), deduplicated
/// by name and ordered in standard photographic order.
pub fn presets_for_camera(make: &str, model: &str) -> Vec<WbPresetEntry> {
    cached_db().lookup(make, model)
}
