//! Pure-Rust Lensfun (`lensfun = "0.7"`) database loader, camera/lens matcher,
//! 256-tap radial profile sampler, and UI lens search.

use crate::optical::meta::RawOpticalMeta;
use lensfun::{Camera, Database, FuzzyStrCmp, Lens, Modifier};
use pm_render_contract::OPTICAL_LUT_TAPS;
use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Resolved Lensfun camera/lens pair along with effective sensor crop factor.
#[derive(Clone, Copy, Debug)]
pub struct LensfunMatch<'a> {
    pub camera: Option<&'a Camera>,
    pub lens: &'a Lens,
    pub crop_factor: f32,
}

impl LensfunMatch<'_> {
    /// A fixed-focal profile is usable even if the image has no EXIF.
    /// The wide end of a zoom is not the focal length of the exposure.
    pub fn focal_mm(&self, shot_mm: f32) -> Option<f32> {
        if shot_mm.is_finite() && shot_mm > 0.0 {
            return Some(shot_mm);
        }
        let focal = self.lens.focal_min;
        (focal.is_finite() && focal > 0.0 && focal == self.lens.focal_max).then_some(focal)
    }
}

/// Nominal (100% strength) 256-tap radial optical curves sampled from `lensfun::Modifier`.
#[derive(Clone, Debug)]
pub struct LensfunSampledProfile {
    pub profile_name: String,
    pub camera_label: String,
    pub lens_label: String,
    /// Optical center in decoded pixel-boundary coordinates.
    pub optical_center_px: [f64; 2],
    /// Reciprocal normalization radius (`1 / half_diag_full_px`).
    pub inv_r_px: f64,
    /// Maximum normalized radius covered at tap 255 (covers all 4 decoded corners * 1.02).
    pub r_max: f64,
    pub has_distortion: bool,
    pub has_tca: bool,
    pub has_vignette: bool,
    pub distortion_scale: [f64; OPTICAL_LUT_TAPS],
    pub tca_r_scale: [f64; OPTICAL_LUT_TAPS],
    pub tca_b_scale: [f64; OPTICAL_LUT_TAPS],
    pub vignette_gain: [f64; OPTICAL_LUT_TAPS],
}

static LENSFUN_DB: OnceLock<Database> = OnceLock::new();

/// Lazily load bundled Lensfun XML database and merge optional external overlay directories.
pub fn database() -> &'static Database {
    LENSFUN_DB.get_or_init(|| {
        let mut db = Database::load_bundled().unwrap_or_else(|err| {
            eprintln!("[pm-engine] failed to load bundled lensfun DB: {err}");
            Database::new()
        });
        for dir in external_override_dirs() {
            merge_xml_dir(&mut db, &dir);
        }
        // Populate missing focal_min/focal_max/aperture_min on every parsed lens so
        // `interpolate_vignetting` (which normalizes focal delta by `focal_max - focal_min`)
        // and focal-range match checks work for XML entries that omit `<focal>`.
        // Normalize `F2.8` -> `f/2.8` first because upstream's regex is case-sensitive on `f`.
        for lens in &mut db.lenses {
            if lens.focal_min == 0.0 || lens.aperture_min == 0.0 {
                let mut probe = Lens {
                    model: normalize_lens_query(&lens.model),
                    focal_min: lens.focal_min,
                    focal_max: lens.focal_max,
                    aperture_min: lens.aperture_min,
                    aperture_max: lens.aperture_max,
                    ..Lens::default()
                };
                probe.guess_parameters();
                if lens.focal_min == 0.0 {
                    lens.focal_min = probe.focal_min;
                }
                if lens.focal_max == 0.0 {
                    lens.focal_max = probe.focal_max;
                }
                if lens.aperture_min == 0.0 {
                    lens.aperture_min = probe.aperture_min;
                }
            }
            lens.guess_parameters();
        }
        db
    })
}

fn external_override_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(root) = std::env::var_os("PM_RAW_PROFILES_DIR") {
        dirs.push(PathBuf::from(root).join("lensfun"));
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(xdg).join("pixelmaster/raw-profiles/lensfun"));
    } else if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(home).join(".local/share/pixelmaster/raw-profiles/lensfun"));
    } else if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(local).join("pixelmaster/raw-profiles/lensfun"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("raw-profiles/lensfun"));
            if let Some(grand) = parent.parent() {
                dirs.push(grand.join("Resources/raw-profiles/lensfun"));
            }
        }
    }
    dirs
}

fn merge_xml_dir(db: &mut Database, dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.is_file() && p.extension() == Some(OsStr::new("xml")))
        .collect();
    files.sort();
    for file in files {
        let _ = db.load_file(&file);
    }
}

fn normalize_maker(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    for (needle, canonical) in [
        ("nikon", "Nikon"),
        ("canon", "Canon"),
        ("sony", "Sony"),
        ("fujifilm", "Fujifilm"),
        ("fuji", "Fujifilm"),
        ("olympus", "Olympus"),
        ("om digital", "OM System"),
        ("om system", "OM System"),
        ("panasonic", "Panasonic"),
        ("leica", "Leica"),
        ("pentax", "Pentax"),
        ("ricoh", "Ricoh"),
        ("sigma", "Sigma"),
        ("tamron", "Tamron"),
        ("hasselblad", "Hasselblad"),
        ("samsung", "Samsung"),
        ("zeiss", "Zeiss"),
        ("samyang", "Samyang"),
        ("tokina", "Tokina"),
        ("viltrox", "Viltrox"),
    ] {
        if lower.contains(needle) {
            return canonical.to_string();
        }
    }
    trimmed.to_string()
}

fn infer_crop_factor(meta: &RawOpticalMeta, camera: Option<&Camera>) -> Option<f32> {
    if let Some(cam) = camera {
        if cam.crop_factor.is_finite() && cam.crop_factor > 0.0 {
            return Some(cam.crop_factor);
        }
    }
    if meta.focal_35mm.is_finite()
        && meta.focal_mm.is_finite()
        && meta.focal_35mm > 0.0
        && meta.focal_mm > 0.0
    {
        let ratio = meta.focal_35mm / meta.focal_mm;
        if (0.5..=10.0).contains(&ratio) {
            return Some(ratio);
        }
    }
    None
}

fn find_best_camera<'a>(db: &'a Database, make: &str, model: &str) -> Option<&'a Camera> {
    let model = model.trim();
    let make = make.trim();
    if model.is_empty() {
        return None;
    }
    let norm_make = normalize_maker(make);
    let mut maker_candidates: Vec<Option<&str>> = Vec::new();
    if !norm_make.is_empty() {
        maker_candidates.push(Some(norm_make.as_str()));
    }
    if !make.is_empty() && !make.eq_ignore_ascii_case(&norm_make) {
        maker_candidates.push(Some(make));
    }
    maker_candidates.push(None);

    let mut model_candidates: Vec<String> = vec![model.to_string()];
    if !norm_make.is_empty() {
        let lower_model = model.to_ascii_lowercase();
        let lower_make = norm_make.to_ascii_lowercase();
        if let Some(stripped) = lower_model.strip_prefix(&lower_make) {
            let trimmed = model[model.len() - stripped.len()..].trim();
            if !trimmed.is_empty() {
                model_candidates.push(trimmed.to_string());
            }
        } else {
            model_candidates.push(format!("{norm_make} {model}"));
        }
    }

    for &mc in &maker_candidates {
        for cand_model in &model_candidates {
            let hits = db.find_cameras(mc, cand_model);
            if let Some(best) = hits.first() {
                return Some(*best);
            }
        }
    }

    // Fallback: match against localized camera models (`<model lang="en">...`).
    let fc_model = FuzzyStrCmp::new(model, true);
    let mut best: Option<(i32, &Camera)> = None;
    for cam in &db.cameras {
        if !norm_make.is_empty() && !cam.maker.eq_ignore_ascii_case(&norm_make) {
            continue;
        }
        let mut score = fc_model.compare(&cam.model);
        for loc in cam.model_localized.values() {
            score = score.max(fc_model.compare(loc));
        }
        if score > 0 && best.map_or(true, |(b, _)| score > b) {
            best = Some((score, cam));
        }
    }
    best.map(|(_, c)| c)
}

/// Normalize EXIF lens model strings to improve Lensfun matching:
/// - Insert space between mount prefix and focal digits (`RF35mm` -> `RF 35mm`, `EF24-70mm` -> `EF 24-70mm`)
/// - Normalize `F2.8` / `F/2.8` -> `f/2.8` so `Lens::guess_parameters()` captures aperture
fn normalize_lens_query(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let bytes = trimmed.as_bytes();
    let mut spaced = String::with_capacity(trimmed.len() + 8);
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = trimmed[i..].chars().next().unwrap_or(' ');
        let ch_len = ch.len_utf8();
        spaced.push(ch);
        // Split known letter-to-digit boundary for mount prefixes like RF35mm / EF50mm / FE85mm / XF35mm / GF80mm / Z50mm.
        if ch.is_ascii_alphabetic() {
            let next_idx = i + ch_len;
            if next_idx < bytes.len() && bytes[next_idx].is_ascii_digit() {
                // Only insert space if we are right after a mount token (at start or after whitespace)
                // and NOT inside model codes like A078, G2, II, F2.8, E16, etc.
                let token_start = trimmed[..i]
                    .rfind(|c: char| c.is_ascii_whitespace())
                    .map(|p| p + 1)
                    .unwrap_or(0);
                let prefix = &trimmed[token_start..=i];
                let is_mount_prefix = matches!(
                    prefix.to_ascii_uppercase().as_str(),
                    "RF" | "EF" | "EF-S" | "EF-M" | "RF-S" | "FE" | "XF" | "GF" | "XC" | "DX" | "FX" | "AF" | "AF-S" | "AF-P"
                );
                if is_mount_prefix {
                    spaced.push(' ');
                }
            }
        }
        i += ch_len;
    }

    // Normalize whitespace and convert standalone `F2.8` / `F/2.8` tokens to `f/2.8`.
    let mut tokens: Vec<String> = Vec::new();
    for tok in spaced.split_whitespace() {
        let bytes = tok.as_bytes();
        if bytes.len() >= 2 && (bytes[0] == b'F' || bytes[0] == b'f') {
            if bytes[1].is_ascii_digit() {
                tokens.push(format!("f/{}", &tok[1..]));
                continue;
            }
            if bytes[1] == b'/' && bytes.len() >= 3 && bytes[2].is_ascii_digit() {
                tokens.push(format!("f/{}", &tok[2..]));
                continue;
            }
        }
        tokens.push(tok.to_string());
    }
    tokens.join(" ")
}

fn push_unique_query(out: &mut Vec<String>, s: String) {
    let t = s.trim().to_string();
    if !t.is_empty() && !out.iter().any(|existing| existing.eq_ignore_ascii_case(&t)) {
        out.push(t);
    }
}

fn build_lens_query_candidates(meta: &RawOpticalMeta) -> Vec<String> {
    let raw = meta.lens_model.trim();
    let nikon_id_name = if meta.camera_make.to_ascii_lowercase().contains("nikon") {
        crate::optical::nikon_lens_id::lookup_nikon_lens(meta.lens_id, meta.focal_mm)
    } else {
        None
    };
    let looks_numeric_or_hex = raw.is_empty()
        || raw.chars().all(|c| c.is_ascii_hexdigit() || c.is_ascii_whitespace() || c == '.');
    let primary_raw = if looks_numeric_or_hex {
        nikon_id_name.as_deref().unwrap_or(raw)
    } else {
        raw
    };
    if primary_raw.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();

    let norm = normalize_lens_query(primary_raw);
    let lens_maker = normalize_maker(&meta.lens_make);
    let cam_maker = normalize_maker(&meta.camera_make);

    push_unique_query(&mut out, primary_raw.to_string());
    push_unique_query(&mut out, norm.clone());
    if let Some(nikon_name) = &nikon_id_name {
        push_unique_query(&mut out, nikon_name.clone());
        push_unique_query(&mut out, normalize_lens_query(nikon_name));
    }

    // Prepend lens_make (or camera_make if lens_make is absent and model lacks maker).
    let norm_lower = norm.to_ascii_lowercase();
    if !lens_maker.is_empty() && !norm_lower.contains(&lens_maker.to_ascii_lowercase()) {
        push_unique_query(&mut out, format!("{lens_maker} {norm}"));
        push_unique_query(&mut out, format!("{lens_maker} {primary_raw}"));
    } else if !cam_maker.is_empty() && !norm_lower.contains(&cam_maker.to_ascii_lowercase()) {
        push_unique_query(&mut out, format!("{cam_maker} {norm}"));
        push_unique_query(&mut out, format!("{cam_maker} {primary_raw}"));
    }

    // Strip common trailing single-token mount suffixes (`E`, `FE`, `Z`, `RF`, `X`, `L`, `M`, `F`)
    // and Tamron/Sigma mount suffix forms like `A078 E` -> `A078`.
    let strip_mount_suffix = |s: &str| -> Option<String> {
        let parts: Vec<&str> = s.split_whitespace().collect();
        if parts.len() <= 2 {
            return None;
        }
        let last = parts.last()?.to_ascii_uppercase();
        if matches!(
            last.as_str(),
            "E" | "FE" | "Z" | "RF" | "EF" | "X" | "L" | "M" | "F" | "K" | "A" | "MFT" | "M43"
        ) {
            Some(parts[..parts.len() - 1].join(" "))
        } else {
            None
        }
    };

    let base_snapshot = out.clone();
    for cand in &base_snapshot {
        if let Some(stripped) = strip_mount_suffix(cand) {
            push_unique_query(&mut out, stripped.clone());
            // Also strip preceding Tamron/Sigma 4-char product code like `A078` or `C021` as a deeper fallback.
            let parts: Vec<&str> = stripped.split_whitespace().collect();
            if parts.len() > 2 {
                if let Some(last) = parts.last() {
                    let b = last.as_bytes();
                    if b.len() == 4
                        && b[0].is_ascii_alphabetic()
                        && b[1..].iter().all(|c| c.is_ascii_digit())
                    {
                        push_unique_query(&mut out, parts[..parts.len() - 1].join(" "));
                    }
                }
            }
        }
    }

    out
}

fn lens_has_any_calibration(lens: &Lens) -> bool {
    !lens.calib_distortion.is_empty()
        || !lens.calib_tca.is_empty()
        || !lens.calib_vignetting.is_empty()
}

fn lens_matches_mount(db: &Database, lens: &Lens, camera: Option<&Camera>) -> bool {
    let Some(cam) = camera else {
        return true;
    };
    if cam.mount.is_empty() || lens.mounts.is_empty() {
        return true;
    }
    if lens.mounts.iter().any(|m| m.eq_ignore_ascii_case(&cam.mount)) {
        return true;
    }
    if let Some(mount) = db.mounts.iter().find(|m| m.name.eq_ignore_ascii_case(&cam.mount)) {
        for compat in &mount.compat {
            if lens.mounts.iter().any(|m| m.eq_ignore_ascii_case(compat)) {
                return true;
            }
        }
    }
    false
}

fn lens_focal_compatible(lens: &Lens, focal_mm: f32) -> bool {
    if !focal_mm.is_finite() || focal_mm <= 0.0 {
        return true;
    }
    if lens.focal_min > 0.0 && focal_mm < lens.focal_min * 0.92 - 1.5 {
        return false;
    }
    let fmax = lens.focal_max.max(lens.focal_min);
    if fmax > 0.0 && focal_mm > fmax * 1.08 + 1.5 {
        return false;
    }
    true
}

/// Reject wrong fuzzy Lensfun matches whose focal range/prime type or zoom/aperture signature
/// contradicts the actual shot metadata or lens model string.
pub fn passes_shot_lens_check(lens: &Lens, meta: &RawOpticalMeta, queries: &[String]) -> bool {
    if !lens_focal_compatible(lens, meta.focal_mm) {
        return false;
    }
    let query_is_zoom = queries.iter().any(|q| {
        q.split(|c: char| !c.is_ascii_digit() && c != '-')
            .any(|tok| {
                tok.split_once('-').is_some_and(|(a, b)| {
                    a.parse::<f32>().is_ok() && b.parse::<f32>().is_ok()
                })
            })
    });
    let lens_is_prime = lens.focal_min > 0.0
        && (lens.focal_max <= 0.0 || (lens.focal_max - lens.focal_min).abs() < 1.0);
    if query_is_zoom && lens_is_prime {
        return false;
    }
    if meta.max_aperture.is_finite() && meta.max_aperture > 0.0 && lens.aperture_min > 0.0 {
        if meta.max_aperture + 0.8 < lens.aperture_min {
            // Shot wide-open faster than the candidate lens's brightest possible f-stop?
            return false;
        }
    }
    true
}

fn calibration_richness_bonus(lens: &Lens) -> i32 {
    let mut b = 0;
    if !lens.calib_distortion.is_empty() {
        b += 4;
    }
    if !lens.calib_tca.is_empty() {
        b += 2;
    }
    if !lens.calib_vignetting.is_empty() {
        b += 2;
    }
    b
}

fn match_override_lens<'a>(
    db: &'a Database,
    camera: Option<&'a Camera>,
    override_name: &str,
) -> Option<&'a Lens> {
    let query = override_name.trim();
    if query.is_empty() {
        return None;
    }

    // 1. Exact case-insensitive match on model, "maker model", or localized model.
    let mut exact_hits: Vec<(i32, &Lens)> = Vec::new();
    for lens in &db.lenses {
        let full = if lens.maker.is_empty()
            || lens
                .model
                .to_ascii_lowercase()
                .starts_with(&lens.maker.to_ascii_lowercase())
        {
            lens.model.clone()
        } else {
            format!("{} {}", lens.maker, lens.model)
        };
        let is_exact = lens.model.eq_ignore_ascii_case(query)
            || full.eq_ignore_ascii_case(query)
            || lens
                .model_localized
                .values()
                .any(|v| v.eq_ignore_ascii_case(query));
        if is_exact {
            let mut score = 100 + calibration_richness_bonus(lens);
            if lens_matches_mount(db, lens, camera) {
                score += 20;
            }
            exact_hits.push((score, lens));
        }
    }
    if let Some((_, best)) = exact_hits.into_iter().max_by_key(|(s, _)| *s) {
        return Some(best);
    }

    // 2. Lensfun native finder with camera, then without camera.
    let norm = normalize_lens_query(query);
    for cand in [query, norm.as_str()] {
        if cand.is_empty() {
            continue;
        }
        if let Some(best) = db.find_lenses(camera, cand).into_iter().find(|l| lens_has_any_calibration(l)) {
            return Some(best);
        }
        if let Some(best) = db.find_lenses(None, cand).into_iter().find(|l| lens_has_any_calibration(l)) {
            return Some(best);
        }
    }

    // 3. Loose fuzzy fallback across model + localized names.
    let fc = FuzzyStrCmp::new(&norm, false);
    let mut best: Option<(i32, &Lens)> = None;
    for lens in &db.lenses {
        if !lens_has_any_calibration(lens) {
            continue;
        }
        let mut s = fc.compare(&lens.model);
        for loc in lens.model_localized.values() {
            s = s.max(fc.compare(loc));
        }
        if s >= 50 {
            let total = s + if lens_matches_mount(db, lens, camera) { 15 } else { 0 } + calibration_richness_bonus(lens);
            if best.map_or(true, |(b, _)| total > b) {
                best = Some((total, lens));
            }
        }
    }
    best.map(|(_, l)| l)
}

/// Match camera & lens in the bundled/override Lensfun DB from `RawOpticalMeta`
/// (with optional manual `override_name`).
pub fn find_best_camera_and_lens(
    meta: &RawOpticalMeta,
    override_name: Option<&str>,
) -> Option<LensfunMatch<'static>> {
    let db = database();
    let camera = find_best_camera(db, &meta.camera_make, &meta.camera_model);
    let crop_factor = infer_crop_factor(meta, camera);

    if let Some(name) = override_name.map(str::trim).filter(|s| !s.is_empty()) {
        let lens = match_override_lens(db, camera, name)?;
        // For an explicit profile with no sensor data, use its native
        // calibration frame instead of assuming every lens is full-frame.
        let crop_factor = crop_factor.unwrap_or(lens.crop_factor);
        if !crop_factor.is_finite() || crop_factor <= 0.0 {
            return None;
        }
        return Some(LensfunMatch {
            camera,
            lens,
            crop_factor,
        });
    }

    let crop_factor = crop_factor.unwrap_or(1.0);
    let candidates = build_lens_query_candidates(meta);
    if candidates.is_empty() {
        return None;
    }

    // Stage 1: Lensfun native strict matcher with resolved camera (prefers highest score across normalized queries).
    let mut best_stage1: Option<(i32, &Lens)> = None;
    for (cand_idx, cand) in candidates.iter().enumerate() {
        let fc = FuzzyStrCmp::new(cand, false);
        for (rank, lens) in db.find_lenses(camera, cand).into_iter().take(8).enumerate() {
            if !lens_has_any_calibration(lens) || !passes_shot_lens_check(lens, meta, &candidates) {
                continue;
            }
            let exact_bonus = if lens.model.eq_ignore_ascii_case(cand) { 60 } else { 0 };
            let fuzzy = fc.compare(&lens.model);
            let score = exact_bonus
                + fuzzy
                + calibration_richness_bonus(lens)
                + (8 - rank as i32) * 2
                - (cand_idx as i32).min(6);
            if best_stage1.map_or(true, |(b, _)| score > b) {
                best_stage1 = Some((score, lens));
            }
        }
    }
    if let Some((_, lens)) = best_stage1 {
        return Some(LensfunMatch {
            camera,
            lens,
            crop_factor,
        });
    }

    // Stage 2: Search `model` and `model_localized` (which `db.find_lenses` does not scan)
    // while enforcing mount compatibility and focal compatibility.
    let mut best_stage2: Option<(i32, &Lens)> = None;
    for cand in &candidates {
        let fc_strict = FuzzyStrCmp::new(cand, true);
        let fc_loose = FuzzyStrCmp::new(cand, false);
        for lens in &db.lenses {
            if !lens_has_any_calibration(lens)
                || !lens_matches_mount(db, lens, camera)
                || !passes_shot_lens_check(lens, meta, &candidates)
            {
                continue;
            }
            let mut strict = fc_strict.compare(&lens.model);
            let mut loose = fc_loose.compare(&lens.model);
            for loc in lens.model_localized.values() {
                strict = strict.max(fc_strict.compare(loc));
                loose = loose.max(fc_loose.compare(loc));
            }
            let score = if strict > 0 {
                100 + strict + calibration_richness_bonus(lens)
            } else if loose >= 78 {
                loose + calibration_richness_bonus(lens)
            } else {
                continue;
            };
            if best_stage2.map_or(true, |(b, _)| score > b) {
                best_stage2 = Some((score, lens));
            }
        }
    }
    if let Some((_, lens)) = best_stage2 {
        return Some(LensfunMatch {
            camera,
            lens,
            crop_factor,
        });
    }

    // Stage 3: Adapted lens fallback (ignore camera mount if strict match is very strong).
    if camera.is_some() {
        let mut best_stage3: Option<(i32, &Lens)> = None;
        for cand in candidates.iter().take(4) {
            let fc = FuzzyStrCmp::new(cand, true);
            for lens in db.find_lenses(None, cand).into_iter().take(6) {
                if !lens_has_any_calibration(lens) || !passes_shot_lens_check(lens, meta, &candidates) {
                    continue;
                }
                let s = fc.compare(&lens.model);
                if s >= 85 && best_stage3.map_or(true, |(b, _)| s > b) {
                    best_stage3 = Some((s, lens));
                }
            }
        }
        if let Some((_, lens)) = best_stage3 {
            return Some(LensfunMatch {
                camera,
                lens,
                crop_factor,
            });
        }
    }

    None
}

/// Sample a matched Lensfun lens into 256-tap radial arrays using `lensfun::Modifier`.
pub fn sample_lensfun_profile(
    meta: &RawOpticalMeta,
    decoded_size: [u32; 2],
    override_name: Option<&str>,
) -> Option<LensfunSampledProfile> {
    let matched = find_best_camera_and_lens(meta, override_name)?;
    let lens = matched.lens;

    let focal = matched.focal_mm(meta.focal_mm)?;
    let distance = if meta.focus_distance_m.is_finite() && meta.focus_distance_m > 0.0 {
        meta.focus_distance_m
    } else {
        1000.0
    };

    let [dec_w, dec_h] = [decoded_size[0].max(1), decoded_size[1].max(1)];
    let [full_w_f, full_h_f] = meta.sensor_crop.effective_full_size([dec_w, dec_h]);
    let [crop_ox, crop_oy] = meta.sensor_crop.effective_crop_origin();
    let full_w = full_w_f.round().max(2.0) as u32;
    let full_h = full_h_f.round().max(2.0) as u32;

    // `reverse = false` is Lensfun's correction mode (backmap dst -> distorted src,
    // and multiply linear light by `1 / V(r)` to brighten dark corners).
    let mut modifier = Modifier::new(lens, focal, matched.crop_factor, full_w, full_h, false);
    let has_distortion = modifier.enable_distortion_correction(lens);
    let has_tca = modifier.enable_tca_correction(lens);
    // Neither the maximum aperture nor a nominal f-stop describes the shot.
    let has_vignette = meta.aperture.is_finite()
        && meta.aperture > 0.0
        && modifier.enable_vignetting_correction(lens, meta.aperture, distance);

    if !has_distortion && !has_tca && !has_vignette {
        return None;
    }

    // Mirror Modifier's exact optical center shift (if the calibration specifies non-zero center_x/y).
    let min_side = (full_w_f.min(full_h_f) - 1.0).max(0.0);
    let shift_x = min_side * 0.5 * lens.center_x as f64;
    let shift_y = min_side * 0.5 * lens.center_y as f64;
    let optical_center_px = [
        full_w_f * 0.5 + shift_x - crop_ox,
        full_h_f * 0.5 + shift_y - crop_oy,
    ];

    let half_diag_full = (full_w_f.hypot(full_h_f) * 0.5).max(1.0);
    let inv_r_px = 1.0 / half_diag_full;
    let max_corner_dist_px = [
        (0.0_f64, 0.0_f64),
        (dec_w as f64, 0.0_f64),
        (0.0_f64, dec_h as f64),
        (dec_w as f64, dec_h as f64),
    ]
    .into_iter()
    .map(|(x, y)| (x - optical_center_px[0]).hypot(y - optical_center_px[1]))
    .fold(1.0_f64, f64::max);
    let r_max = ((max_corner_dist_px * 1.02) * inv_r_px).max(1e-3);

    // Modifier's own center in its `(0..full_w-1, 0..full_h-1)` pixel coordinate frame.
    let cx_mod = (full_w - 1) as f64 * 0.5 + shift_x;
    let cy_mod = (full_h - 1) as f64 * 0.5 + shift_y;

    let mut distortion_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_r_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_b_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut vignette_gain = [1.0_f64; OPTICAL_LUT_TAPS];

    let denom = (OPTICAL_LUT_TAPS - 1) as f64;
    let r_max_px = r_max * half_diag_full;
    let eps_r_px = (r_max_px / denom * 1e-2).max(1e-2);
    let mut last_valid_vig = 1.0_f64;

    for i in 0..OPTICAL_LUT_TAPS {
        let r_px = (i as f64 / denom) * r_max_px;
        let probe_px = if i == 0 { eps_r_px } else { r_px };

        if has_distortion {
            if i == 0 {
                distortion_scale[0] = 1.0;
            } else {
                let x_in = (cx_mod + r_px) as f32;
                let dx_in = x_in as f64 - cx_mod;
                let mut coords = [0.0_f32; 2];
                if dx_in.abs() > 1e-9
                    && modifier.apply_geometry_distortion(x_in, cy_mod as f32, 1, 1, &mut coords)
                {
                    let dx_out = coords[0] as f64 - cx_mod;
                    let ratio = dx_out / dx_in;
                    if ratio.is_finite() && ratio > 0.05 {
                        distortion_scale[i] = ratio;
                    }
                }
            }
        }

        if has_tca {
            let mut coords = [0.0_f32; 6];
            if modifier.apply_subpixel_distortion(
                (cx_mod + probe_px) as f32,
                cy_mod as f32,
                1,
                1,
                &mut coords,
            ) {
                let dx_g = coords[2] as f64 - cx_mod;
                if dx_g.is_finite() && dx_g.abs() > 1e-9 {
                    let sr = (coords[0] as f64 - cx_mod) / dx_g;
                    let sb = (coords[4] as f64 - cx_mod) / dx_g;
                    if sr.is_finite() {
                        tca_r_scale[i] = sr.clamp(0.5, 2.0);
                    }
                    if sb.is_finite() {
                        tca_b_scale[i] = sb.clamp(0.5, 2.0);
                    }
                }
            }
        }

        if has_vignette {
            let mut px = [1.0_f32];
            if modifier.apply_color_modification_f32(
                &mut px,
                (cx_mod + r_px) as f32,
                cy_mod as f32,
                1,
                1,
                1,
            ) {
                let g = px[0] as f64;
                if g.is_finite() && g > 0.0 {
                    let clamped = g.clamp(0.25, 4.0);
                    vignette_gain[i] = clamped;
                    last_valid_vig = clamped;
                } else {
                    vignette_gain[i] = last_valid_vig;
                }
            }
        }
    }

    let camera_label = matched
        .camera
        .map(|c| {
            if c.model
                .to_ascii_lowercase()
                .starts_with(&c.maker.to_ascii_lowercase())
            {
                c.model.clone()
            } else {
                format!("{} {}", c.maker, c.model).trim().to_string()
            }
        })
        .unwrap_or_else(|| format!("{} {}", meta.camera_make, meta.camera_model).trim().to_string());

    let lens_label = lens.model.clone();
    let profile_name = if lens.maker.is_empty()
        || lens
            .model
            .to_ascii_lowercase()
            .starts_with(&lens.maker.to_ascii_lowercase())
    {
        lens.model.clone()
    } else {
        format!("{} {}", lens.maker, lens.model)
    };

    Some(LensfunSampledProfile {
        profile_name,
        camera_label,
        lens_label,
        optical_center_px,
        inv_r_px,
        r_max,
        has_distortion,
        has_tca,
        has_vignette,
        distortion_scale,
        tca_r_scale,
        tca_b_scale,
        vignette_gain,
    })
}

/// Search available calibrated Lensfun lenses for UI manual profile override.
pub fn search_lensfun_lenses(
    query: &str,
    camera_make: &str,
    camera_model: &str,
    limit: usize,
) -> Vec<String> {
    if limit == 0 {
        return Vec::new();
    }
    let db = database();
    let camera = find_best_camera(db, camera_make, camera_model);
    let q = query.trim();
    let q_lower = q.to_ascii_lowercase();
    let q_tokens: Vec<&str> = q_lower.split_whitespace().collect();
    let fc_strict = (!q.is_empty()).then(|| FuzzyStrCmp::new(q, true));
    let fc_loose = (!q.is_empty()).then(|| FuzzyStrCmp::new(q, false));

    let mut scored: Vec<(i32, &str)> = Vec::new();
    for lens in &db.lenses {
        if !lens_has_any_calibration(lens) || lens.model.is_empty() {
            continue;
        }
        let mount_ok = lens_matches_mount(db, lens, camera);
        if q.is_empty() {
            if camera.is_some() && !mount_ok {
                continue;
            }
            let base = if mount_ok { 50 } else { 10 } + calibration_richness_bonus(lens);
            scored.push((base, lens.model.as_str()));
            continue;
        }

        let model_lower = lens.model.to_ascii_lowercase();
        let combined_lower = format!(
            "{} {} {}",
            lens.maker.to_ascii_lowercase(),
            model_lower,
            lens.model_localized
                .values()
                .map(|s| s.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join(" ")
        );

        let mut score = 0i32;
        if model_lower == q_lower {
            score += 300;
        } else if model_lower.starts_with(&q_lower) {
            score += 180;
        } else if combined_lower.contains(&q_lower) {
            score += 120;
        }

        if !q_tokens.is_empty() && q_tokens.iter().all(|t| combined_lower.contains(t)) {
            score += 100;
        }

        if let Some(fc) = &fc_strict {
            let mut s = fc.compare(&lens.model);
            for loc in lens.model_localized.values() {
                s = s.max(fc.compare(loc));
            }
            score += s;
        }
        if score == 0 {
            if let Some(fc) = &fc_loose {
                let mut s = fc.compare(&lens.model);
                for loc in lens.model_localized.values() {
                    s = s.max(fc.compare(loc));
                }
                if s >= 45 {
                    score += s / 2;
                }
            }
        }

        if score > 0 {
            if camera.is_some() && mount_ok {
                score += 35;
            }
            score += calibration_richness_bonus(lens);
            scored.push((score, lens.model.as_str()));
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(limit.min(scored.len()));
    for (_, name) in scored {
        if seen.insert(name) {
            out.push(name.to_string());
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}
