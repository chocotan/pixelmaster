//! Preview, project preparation and export share the same SDK model roots and cache.
use crate::{
    beauty,
    i18n::{is_en, tr},
};
use anyhow::{ensure, Context, Result};
use pm_engine::{project::PhotoEntry, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL};
use pm_render_contract::{
    CustomMaskDocument, LOCAL_ADJUSTMENT_AI_RECORDS as RECORDS,
    LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS,
};
use pm_sdk::{
    all_stage_capabilities, AnalysisSummary, Backend, ModelCatalogSnapshot, PipelineCacheSlotKind,
    RetouchStageCapability, SdkConfig, Session,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

fn path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn exe_dir() -> Option<PathBuf> {
    env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

fn models_dir(exe: Option<&Path>) -> PathBuf {
    if let Some(dir) = path("PM_MODELS") {
        return dir;
    }
    // Packaged releases bundle models/ right next to pm-desktop; dev runs use the repo models/.
    if let Some(bundled) = exe.map(|dir| dir.join("models")).filter(|p| p.is_dir()) {
        return bundled;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn retouch_dir(models: &Path) -> Option<PathBuf> {
    // PM_RETOUCH_MODELS overrides the fixed <models>/retouch/ root. Never fall through a bad override.
    let dir = path("PM_RETOUCH_MODELS").unwrap_or_else(|| models.to_path_buf());
    dir.join("retouch").is_dir().then_some(dir)
}

fn bundled_ort_library(models: &Path) -> Option<PathBuf> {
    let lib_name = format!(
        "{}onnxruntime{}",
        env::consts::DLL_PREFIX,
        env::consts::DLL_SUFFIX
    );
    let path = models.join("onnxruntime-gpu/lib").join(lib_name);
    path.is_file().then_some(path)
}

pub(crate) fn cache_dir() -> Option<PathBuf> {
    path("PM_AI_CACHE_DIR")
        .or_else(|| SdkConfig::system_cache_root().map(|p| p.join("pixelmaster-native/ai")))
}

pub fn config(slot: PipelineCacheSlotKind) -> SdkConfig {
    let exe = exe_dir();
    let models = models_dir(exe.as_deref());
    let cache = cache_dir();
    let ort = path("ORT_DYLIB_PATH").or_else(|| bundled_ort_library(&models));
    let retouch = retouch_dir(&models);
    SdkConfig {
        models_dir: Some(models),
        retouch_models_dir: retouch,
        cache_dir: cache,
        ort_library: ort,
        backend: Backend::Auto,
        pipeline_cache_slot: Some(slot),
        ..Default::default()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Availability {
    Available,
    Missing,
    Unreviewed(String),
}

impl Availability {
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available)
    }
}

pub type BeautyAvailability = BTreeMap<&'static str, Availability>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiRemoveAvailability {
    pub lama: Availability,
    pub sam2: Availability,
    pub depth: Availability,
    pub person_detector: Availability,
}

impl AiRemoveAvailability {
    pub fn deep_ready(&self) -> bool {
        self.lama.is_available()
    }

    pub fn sam2_ready(&self) -> bool {
        self.sam2.is_available()
    }

    pub fn passerby_ready(&self) -> bool {
        self.person_detector.is_available() && self.sam2.is_available() && self.lama.is_available()
    }

    pub fn depth_ready(&self) -> bool {
        self.depth.is_available()
    }

    pub fn summary_warning(&self) -> Option<String> {
        let mut missing = Vec::new();
        let mut unreviewed = Vec::new();
        for (name, state) in [
            ("LaMa 深度消除", &self.lama),
            ("SAM 2 智能选物", &self.sam2),
            ("D-FINE-S 行人检测", &self.person_detector),
            ("Depth Anything 景深评分", &self.depth),
        ] {
            let display_name = tr(name);
            match state {
                Availability::Available => {}
                Availability::Missing => missing.push(display_name),
                Availability::Unreviewed(reason) => {
                    unreviewed.push(if is_en() {
                        format!("{display_name} ({reason})")
                    } else {
                        format!("{name}（{reason}）")
                    });
                }
            }
        }
        if missing.is_empty() && unreviewed.is_empty() {
            return None;
        }
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(if is_en() {
                format!("Missing models: {}", missing.join(", "))
            } else {
                format!("缺少模型：{}", missing.join("、"))
            });
        }
        if !unreviewed.is_empty() {
            parts.push(if is_en() {
                format!("Verification failed: {}", unreviewed.join("; "))
            } else {
                format!("校验未通过：{}", unreviewed.join("；"))
            });
        }
        if self.deep_ready() && self.sam2_ready() && self.person_detector.is_available() && !self.depth_ready()
        {
            parts.push(tr("AI 祛路人将自动降级为位置与尺寸评分").into());
        } else {
            parts.push(
                tr("请运行 scripts/fetch-release-models.py 或检查 PM_MODELS 目录；快速画笔消除仍可用")
                    .into(),
            );
        }
        Some(parts.join(if is_en() { ". " } else { "。" }))
    }
}

fn probe_runtime_model(
    catalog: &Result<ModelCatalogSnapshot>,
    dir: Option<&Path>,
    key: &str,
) -> Availability {
    match (catalog, dir) {
        (_, None) => Availability::Missing,
        (Err(error), _) => Availability::Unreviewed(format!("{error:#}")),
        (Ok(snapshot), Some(dir)) => match snapshot.verified_runtime_path(dir, key) {
            Ok(_) => Availability::Available,
            Err(error) => {
                if snapshot.runtime_path(dir, key).is_err() {
                    Availability::Missing
                } else {
                    Availability::Unreviewed(format!("{error:#}"))
                }
            }
        },
    }
}

/// Probe AI Object & Passerby Removal pretrained models on a worker thread (never in egui paint).
pub fn ai_remove_availability(dir: Option<&Path>) -> AiRemoveAvailability {
    let catalog = ModelCatalogSnapshot::capture_runtime();
    let lama = probe_runtime_model(&catalog, dir, "inpaint_lama");
    let sam2_enc = probe_runtime_model(&catalog, dir, "sam2_encoder");
    let sam2_dec = probe_runtime_model(&catalog, dir, "sam2_decoder");
    let sam2 = match (sam2_enc, sam2_dec) {
        (Availability::Available, Availability::Available) => Availability::Available,
        (Availability::Missing, _) | (_, Availability::Missing) => Availability::Missing,
        (Availability::Unreviewed(a), _) => Availability::Unreviewed(a),
        (_, Availability::Unreviewed(b)) => Availability::Unreviewed(b),
    };
    let depth = probe_runtime_model(&catalog, dir, "depth_anything_v2");
    let person_detector = probe_runtime_model(&catalog, dir, "person_detector");
    AiRemoveAvailability {
        lama,
        sam2,
        depth,
        person_detector,
    }
}

fn stage_capabilities() -> &'static BTreeMap<&'static str, RetouchStageCapability> {
    static CAPABILITIES: OnceLock<BTreeMap<&'static str, RetouchStageCapability>> = OnceLock::new();
    CAPABILITIES.get_or_init(|| {
        let mut map = BTreeMap::new();
        for cap in all_stage_capabilities() {
            map.entry(cap.preset_key)
                .and_modify(|existing: &mut RetouchStageCapability| {
                    existing.allow_gpu_fallback |= cap.allow_gpu_fallback;
                    existing.requires_face |= cap.requires_face;
                })
                .or_insert(cap);
        }
        map
    })
}

fn allows_gpu_fallback(effect: beauty::Effect) -> bool {
    stage_capabilities()
        .get(effect.key)
        .map_or(effect.fallback_gpu, |cap| cap.allow_gpu_fallback)
}

fn uses_gpu_fallback(
    snapshot: &ModelCatalogSnapshot,
    dir: Option<&Path>,
    effect: beauty::Effect,
) -> bool {
    if !allows_gpu_fallback(effect) || snapshot.has_retouch_release(effect.key) {
        return false;
    }
    !dir.is_some_and(|d| {
        d.join("retouch")
            .join(format!("{}.onnx", effect.key))
            .is_file()
    })
}

fn check_non_empty_file(path: &Path, rel: &str) -> Result<()> {
    let meta = fs::metadata(path).with_context(|| {
        if is_en() {
            format!("Failed to read model {rel}")
        } else {
            format!("无法读取模型 {rel}")
        }
    })?;
    ensure!(
        meta.is_file() && meta.len() > 0,
        "{}",
        if is_en() {
            format!("Model file is empty or not a regular file: {rel}")
        } else {
            format!("模型文件为空或不是普通文件：{rel}")
        }
    );
    Ok(())
}

fn verify_contained_rel_file(dir: &Path, rel: &str) -> Result<()> {
    let root = dir.canonicalize().with_context(|| {
        if is_en() {
            format!("Models folder unavailable: {}", dir.display())
        } else {
            format!("模型目录不可用 {}", dir.display())
        }
    })?;
    let candidate = root.join(rel);
    let actual = candidate.canonicalize().with_context(|| {
        if is_en() {
            format!("Missing model {rel}")
        } else {
            format!("缺少模型 {rel}")
        }
    })?;
    ensure!(
        actual.starts_with(&root),
        "{}",
        if is_en() {
            format!("Invalid retouch model path: {rel}")
        } else {
            format!("非法精修模型路径：{rel}")
        }
    );
    check_non_empty_file(&actual, rel)
}

fn verify_contained_retouch_file(dir: &Path, key: &str) -> Result<()> {
    let rel = format!("retouch/{key}.onnx");
    verify_contained_rel_file(dir, &rel)
}

fn verify(snapshot: &ModelCatalogSnapshot, dir: &Path, key: &str) -> Result<()> {
    let rel = format!("retouch/{key}.onnx");
    if matches!(key, "clothes_wrinkle_guide" | "clothes_wrinkle_repair") {
        return snapshot.clothes_pair_paths(dir).map(|_| ());
    }
    if matches!(key, "eye_bag" | "eye_aegyosal_seg") {
        return snapshot.verify_qyd_pair(dir);
    }
    if matches!(key, "hair_smooth_coarse" | "hair_smooth_detail") {
        return snapshot.verify_hair_smooth_head(dir, key);
    }
    if key == "jawline_enhance" {
        for role in ["jawline_front", "jawline_side", "jawline_side_hd"] {
            snapshot.verify_jawline_head(dir, role)?;
        }
        return verify_contained_rel_file(dir, "retouch/jawline_enhance.template.bin");
    }
    if matches!(key, "jawline_front" | "jawline_side" | "jawline_side_hd") {
        return snapshot.verify_jawline_head(dir, key);
    }
    if key == "eyelid_enhance" {
        for rel in [
            "retouch/eyelid_remover.onnx",
            "retouch/eyelid_generator.onnx",
            "retouch/eyelid_gen.template.bin",
        ] {
            verify_contained_rel_file(dir, rel)?;
        }
        return Ok(());
    }
    if key == "double_chin" {
        for rel in [
            "retouch/double_chin_fold.onnx",
            "retouch/double_chin_shadow.onnx",
            "retouch/double_chin.template.bin",
        ] {
            verify_contained_rel_file(dir, rel)?;
        }
        return Ok(());
    }
    if key == "neck_wrinkles" {
        for rel in [
            "retouch/neck_wrinkles_coarse.onnx",
            "retouch/neck_wrinkles_detail.onnx",
        ] {
            verify_contained_rel_file(dir, rel)?;
        }
        return Ok(());
    }
    if key == "face_neutral_gray" {
        for rel in [
            "retouch/face_neutral_gray_flat.onnx",
            "retouch/face_neutral_gray_stereo.onnx",
            "retouch/face_neutral_gray.template.bin",
        ] {
            verify_contained_rel_file(dir, rel)?;
        }
        return Ok(());
    }
    if key == "lip_wrinkles" {
        if let Ok(binding) = snapshot.verified_retouch_binding(dir, key) {
            check_non_empty_file(&binding.path, &rel)?;
        } else {
            verify_contained_retouch_file(dir, key)?;
        }
        return verify_contained_rel_file(dir, "retouch/lip_wrinkles.template.bin");
    }
    if let Ok(binding) = snapshot.verified_retouch_binding(dir, key) {
        return check_non_empty_file(&binding.path, &rel);
    }
    verify_contained_retouch_file(dir, key)
}

/// Probing retouch model files belongs on a worker, never in the egui paint loop.
pub fn beauty_availability(dir: Option<&Path>) -> BeautyAvailability {
    let catalog = ModelCatalogSnapshot::capture_runtime();
    let mut seen = BTreeSet::new();
    beauty::effects()
        .filter(|effect| seen.insert(effect.key))
        .map(|effect| {
            let key = effect.key;
            let state = match (&catalog, dir) {
                (Ok(snapshot), _) if uses_gpu_fallback(snapshot, dir, effect) => {
                    Availability::Available
                }
                (_, None) => Availability::Missing,
                (Err(error), _) => Availability::Unreviewed(format!("{error:#}")),
                (Ok(snapshot), Some(dir)) => match verify(snapshot, dir, key) {
                    Ok(()) => Availability::Available,
                    Err(_)
                        if dir
                            .join("retouch")
                            .join(format!("{key}.onnx"))
                            .try_exists()
                            .is_ok_and(|exists| !exists) =>
                    {
                        Availability::Missing
                    }
                    Err(error) => Availability::Unreviewed(format!("{error:#}")),
                },
            };
            (key, state)
        })
        .collect()
}

fn verify_fast_presence(snapshot: &ModelCatalogSnapshot, dir: &Path, key: &str) -> Result<()> {
    let rel = format!("retouch/{key}.onnx");
    if matches!(key, "clothes_wrinkle_guide" | "clothes_wrinkle_repair") {
        let [guide, repair] = snapshot.clothes_pair_paths(dir)?;
        check_non_empty_file(&guide, "clothes_wrinkle_guide")?;
        check_non_empty_file(&repair, "clothes_wrinkle_repair")?;
        return Ok(());
    }
    if matches!(key, "eye_bag" | "eye_aegyosal_seg") {
        let a = snapshot
            .verified_retouch_binding(dir, "eye_bag")
            .map_err(anyhow::Error::msg)?;
        let b = snapshot
            .verified_retouch_binding(dir, "eye_aegyosal_seg")
            .map_err(anyhow::Error::msg)?;
        check_non_empty_file(&a.path, "retouch/eye_bag.onnx")?;
        check_non_empty_file(&b.path, "retouch/eye_aegyosal_seg.onnx")?;
        return check_non_empty_file(
            &dir.join("retouch/eye_bag.template.bin"),
            "retouch/eye_bag.template.bin",
        );
    }
    if matches!(key, "hair_smooth_coarse" | "hair_smooth_detail") {
        let paths = snapshot.hair_smooth_paths(dir)?;
        check_non_empty_file(&paths[0], "hair_smooth_coarse")?;
        check_non_empty_file(&paths[1], "hair_smooth_detail")?;
        return Ok(());
    }
    if matches!(
        key,
        "jawline_enhance" | "jawline_front" | "jawline_side" | "jawline_side_hd"
    ) {
        let paths = snapshot.jawline_paths(dir)?;
        for path in paths {
            check_non_empty_file(&path, key)?;
        }
        if key == "jawline_enhance" {
            check_non_empty_file(
                &dir.join("retouch/jawline_enhance.template.bin"),
                "retouch/jawline_enhance.template.bin",
            )?;
        }
        return Ok(());
    }
    if key == "eyelid_enhance" {
        for sub in [
            "retouch/eyelid_remover.onnx",
            "retouch/eyelid_generator.onnx",
            "retouch/eyelid_gen.template.bin",
        ] {
            check_non_empty_file(&dir.join(sub), sub)?;
        }
        return Ok(());
    }
    if key == "double_chin" {
        for sub in [
            "retouch/double_chin_fold.onnx",
            "retouch/double_chin_shadow.onnx",
            "retouch/double_chin.template.bin",
        ] {
            check_non_empty_file(&dir.join(sub), sub)?;
        }
        return Ok(());
    }
    if key == "neck_wrinkles" {
        for sub in [
            "retouch/neck_wrinkles_coarse.onnx",
            "retouch/neck_wrinkles_detail.onnx",
        ] {
            check_non_empty_file(&dir.join(sub), sub)?;
        }
        return Ok(());
    }
    if key == "face_neutral_gray" {
        for sub in [
            "retouch/face_neutral_gray_flat.onnx",
            "retouch/face_neutral_gray_stereo.onnx",
            "retouch/face_neutral_gray.template.bin",
        ] {
            check_non_empty_file(&dir.join(sub), sub)?;
        }
        return Ok(());
    }
    if key == "lip_wrinkles" {
        if let Ok(binding) = snapshot.verified_retouch_binding(dir, key) {
            check_non_empty_file(&binding.path, &rel)?;
        } else {
            check_non_empty_file(&dir.join(&rel), &rel)?;
        }
        return check_non_empty_file(
            &dir.join("retouch/lip_wrinkles.template.bin"),
            "retouch/lip_wrinkles.template.bin",
        );
    }
    if let Ok(binding) = snapshot.verified_retouch_binding(dir, key) {
        return check_non_empty_file(&binding.path, &rel);
    }
    check_non_empty_file(&dir.join(&rel), &rel)
}

/// Validate active retouch models with fast file-presence checks before SDK parameter routing.
pub fn verify_beauty(
    catalog: &ModelCatalogSnapshot,
    dir: Option<&Path>,
    effects: impl IntoIterator<Item = beauty::Effect>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for effect in effects {
        if !seen.insert(effect.key) || uses_gpu_fallback(catalog, dir, effect) {
            continue;
        }
        let dir = dir.with_context(|| {
            if is_en() {
                format!(
                    "{} requires retouch/{}.onnx — check PM_RETOUCH_MODELS",
                    tr(effect.label),
                    effect.key
                )
            } else {
                format!(
                    "{}缺少模型 retouch/{}.onnx，请检查 PM_RETOUCH_MODELS",
                    effect.label, effect.key
                )
            }
        })?;
        verify_fast_presence(catalog, dir, effect.key).with_context(|| {
            if is_en() {
                format!("{} model unavailable ({})", tr(effect.label), effect.key)
            } else {
                format!("{}模型不可用（{}）", effect.label, effect.key)
            }
        })?;
    }
    Ok(())
}

// The last custom records can have curves and HSL without needing portrait inference.
pub fn required(photo: &PhotoEntry, doc: &CustomMaskDocument) -> bool {
    let p = &photo.params;
    beauty::is_active(p)
        || (p.color_match_strength > 0. && p.color_match_skin_protect > 0.
            && (p.color_match_stats.is_active() || photo.color_match_ref_path().is_some())
            && config(PipelineCacheSlotKind::Ui).has_base_analysis_models())
        || doc.requires_semantics()
        || doc.requires_recomputable_ai()
        || p.lt_adjustment_bank[..RECORDS * CONTROLS]
            .iter()
            .any(|v| *v != 0.)
        || p.lt_hsl_bank[..RECORDS * HSL].iter().any(|v| *v != 0.)
        || p.lt_curve_active[..RECORDS].iter().any(|v| *v != 0)
        || photo.local_curves.keys().any(|&i| (i as usize) < RECORDS)
}

/// Reopened documents and exports can render without the user visiting the local panel.
pub fn restore(
    session: &mut Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
    interest: Option<pm_sdk::CancellationToken>,
) -> Result<Option<AnalysisSummary>> {
    if session.analysis_snapshot().is_some() || !required(photo, doc) {
        return Ok(None);
    }
    if interest.is_some() && env::var_os("PM_DESKTOP_TRACE").is_some() {
        eprintln!(
            "[local-masks] request restore file={:?}",
            photo.path.file_name()
        );
    }
    let rec = crate::render::recipe(photo);
    let mut job = match session.prepare_render_analysis_job(&rec, false)? {
        Some(job) => job,
        None => session.prepare_local_masks(false)?,
    };
    if let Some(interest) = interest {
        job = job.with_interest(interest);
    }
    let outcome = Session::run_prepared_analysis(job).with_context(|| tr("恢复人像识别失败"))?;
    let summary = session.commit_prepared_analysis(outcome.clone())?;
    ensure!(summary.has_masks, "{}", tr("无法恢复此照片的语义蒙版"));
    // Persist off the render worker critical path (-250ms on uncached open).
    let _ = std::thread::Builder::new()
        .name("pm-analysis-persist".into())
        .spawn(move || outcome.persist());
    Ok(Some(summary))
}
