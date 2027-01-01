//! Model and companion identities, followed by the dependencies of an active recipe.
use super::file_identity::{fast_strong_stamp, StrongStamp};
use super::SessionCacheHub;
use anyhow::{Context, Result};
use pm_cache::FileStamp;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn validate_base_models(models: &Path) -> Result<()> {
    let catalog = crate::ModelCatalogSnapshot::capture()?;
    let _guard = catalog.enter();
    for kind in catalog.required_analysis_models(pm_ai::analyzer::AnalysisScope::Base) {
        kind.resolve_required_for_explicit_feature(models)
            .with_context(|| format!("局部识别模型缺失或校验失败：{}", kind.filename()))?;
    }
    Ok(())
}

pub(crate) fn external_weights_candidate(model_path: &Path) -> Option<PathBuf> {
    let fname = model_path.file_name()?.to_str()?;
    let data = model_path.with_file_name(format!("{fname}.data"));
    data.is_file().then_some(data)
}

/// Native stages that identify one active graph plus a second graph or
/// template. Preserve component order for both RAM stamps and disk digests.
fn native_stage_pair(
    dir: &Path,
    stage: crate::retouch::registry::StageId,
) -> Option<[PathBuf; 2]> {
    use crate::retouch::registry::StageId as S;
    match stage {
        S::FaceNeutralGrayFlat => pm_ai::skin_db::installed_files(dir, pm_ai::skin_db::Role::Flat768),
        S::FaceNeutralGrayStereo => pm_ai::skin_db::installed_files(dir, pm_ai::skin_db::Role::Stereo768),
        S::FaceDeoil => pm_ai::qyg_v21::installed_files(dir),
        S::NeckWrinkles => pm_ai::jw_v6::installed_files(dir),
        S::LipWrinkles => pm_ai::cw_v6::installed_files(dir),
        S::DoubleChin | S::DoubleChinShadow => {
            let [fold, shadow, template] = pm_ai::sxb_v2::installed_files(dir)?;
            let active = if stage == S::DoubleChin { fold } else { shadow };
            Some([active, template])
        }
        _ => None,
    }
}

/// Extra files consumed by otherwise single-graph stages. A template can
/// select a different model ABI even when the ONNX file itself is unchanged.
/// Resolve the same files for both RAM preview stamps and persistent keys.
fn retouch_producer_files(
    dir: &Path,
    preset: pm_ai::retouch_endpoint::RetouchPreset,
) -> (PathBuf, Vec<(&'static str, PathBuf)>) {
    use pm_ai::retouch_endpoint::RetouchPreset;

    if preset == RetouchPreset::FaceWrinkles {
        if let Some([model, template]) = pm_ai::wrinkles_323::installed_files(dir) {
            return (model, vec![("face_wrinkles_template", template)]);
        }
    }

    let model = pm_ai::model_paths::resolve_retouch_paths(dir, preset.key()).model;
    let mut companions = Vec::new();
    match preset {
        RetouchPreset::EyeDarkCircles => {
            if let Some(template) = pm_ai::model_paths::eye_dark_circles_template(&model) {
                companions.push(("eye_dark_circles_template", template));
            }
        }
        RetouchPreset::FaceTexturedSmooth => {
            // The adapter verifies the report and the 142 alignment points
            // before inference. Absent files must also change a previously valid key.
            companions.extend(
                pm_ai::model_paths::textured_companions(&model)
                    .into_iter()
                    .filter(|(_, path)| path.is_file()),
            );
        }
        _ => {}
    }
    (model, companions)
}

impl SessionCacheHub {
    /// Compute `(model_stamp_digest, external_weights_stamp_digest)` from canonical non-empty
    /// `FileStamp` metadata (zero file-body I/O), cached by file identity, length, mtime and
    /// ctime, without constructing an ONNX Runtime session.
    pub fn model_digests(&self, model_path: &Path) -> Result<([u8; 32], Option<[u8; 32]>)> {
        let fast_stamp = fast_strong_stamp(model_path)?;
        let ext_path = external_weights_candidate(model_path);
        let fast_ext_stamp = ext_path
            .as_deref()
            .map(fast_strong_stamp)
            .transpose()?;
        if let Some((cached_fast, cached_ext_fast, model_digest, ext_digest)) = self
            .fast_model_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_path)
            .cloned()
        {
            if cached_fast == fast_stamp && cached_ext_fast == fast_ext_stamp {
                return Ok((model_digest, ext_digest));
            }
        }

        let stamp = FileStamp::from_path(model_path)
            .with_context(|| format!("stat model file {}", model_path.display()))?;
        let key_path = stamp.canonical_path.clone();
        let ext_stamp = ext_path
            .as_deref()
            .map(|p| {
                FileStamp::from_path(p)
                    .with_context(|| format!("stat external model weights {}", p.display()))
            })
            .transpose()?;

        if let Some((cached_stamp, cached_ext_stamp, model_digest, ext_digest)) = self
            .model_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
            .cloned()
        {
            if cached_stamp == stamp && cached_ext_stamp == ext_stamp {
                let mut fast_guard = self
                    .fast_model_digests
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if fast_guard.len() >= 256 {
                    fast_guard.clear();
                }
                fast_guard.insert(
                    model_path.to_path_buf(),
                    (fast_stamp, fast_ext_stamp, model_digest, ext_digest),
                );
                return Ok((model_digest, ext_digest));
            }
        }

        let model_digest = stamp.digest();
        let ext_digest = ext_stamp.as_ref().map(FileStamp::digest);
        let mut guard = self.model_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(key_path, (stamp, ext_stamp, model_digest, ext_digest));
        let mut fast_guard = self
            .fast_model_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if fast_guard.len() >= 256 {
            fast_guard.clear();
        }
        fast_guard.insert(
            model_path.to_path_buf(),
            (fast_stamp, fast_ext_stamp, model_digest, ext_digest),
        );
        Ok((model_digest, ext_digest))
    }

    /// Fast metadata-only (`FileStamp`) model digest lookup; zero file-body I/O.
    pub(crate) fn model_digests_verified(&self, path: &Path) -> Option<([u8; 32], Option<[u8; 32]>)> {
        self.model_digests(path).ok()
    }

    fn modelset_digest_for_scope(
        &self,
        models_dir: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<[u8; 32]> {
        let key_path = fs::canonicalize(models_dir).ok()?;
        let raw_stamps = pm_ai::analysis_cache::modelset_file_stamps_for_scope(&key_path, scope)?;
        let stamps: Vec<Option<FileStamp>> = raw_stamps
            .iter()
            .map(|slot| match slot {
                None => Some(None),
                Some(stat) => FileStamp::from_path(Path::new(&stat.canonical_path))
                    .ok()
                    .map(Some),
            })
            .collect::<Option<Vec<_>>>()?;
        let binding = crate::ModelCatalogSnapshot::capture().ok()?.fingerprint(scope);
        let cache_key = (key_path.clone(), scope, binding);
        if let Some((cached_stamps, digest)) = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&cache_key)
        {
            if cached_stamps == &stamps {
                return Some(*digest);
            }
        }
        if scope == pm_ai::analyzer::AnalysisScope::Base {
            validate_base_models(&key_path).ok()?;
        }
        let digest = pm_ai::analysis_cache::modelset_key_for_scope(&key_path, scope)?;
        if pm_ai::analysis_cache::modelset_file_stamps_for_scope(&key_path, scope).as_ref()
            != Some(&raw_stamps)
        {
            return None;
        }
        let mut guard = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert(cache_key, (stamps, digest));
        Some(digest)
    }

    pub(crate) fn modelset_digest_verified_for_scope(
        &self,
        path: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<[u8; 32]> {
        self.modelset_digest_for_scope(path, scope)
    }

    pub fn modelset_digest_cached_for_scope(
        &self,
        models_dir: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<[u8; 32]> {
        self.modelset_digest_for_scope(models_dir, scope)
    }

    pub(crate) fn retouch_digests(&self, dir: &Path, preset: pm_ai::retouch_endpoint::RetouchPreset, hash_missing: bool)
        -> Result<Option<([u8; 32], Option<[u8; 32]>)>> {
        let read = |path: &Path| if hash_missing { self.model_digests(path).map(Some) }
            else { Ok(self.model_digests_verified(path)) };
        if preset == pm_ai::retouch_endpoint::RetouchPreset::EyeBag {
            let primary = pm_ai::model_paths::resolve_retouch_paths(dir, "eye_bag").model;
            let auxiliary = pm_ai::model_paths::resolve_retouch_paths(dir, "eye_aegyosal_seg").model;
            let Some(a) = read(&primary)? else { return Ok(None); };
            let Some(b) = read(&auxiliary)? else { return Ok(None); };
            let Some(t) = read(&primary.with_extension("template.bin"))? else { return Ok(None); };
            return Ok(Some((
                a.0,
                Some(crate::structured_hash::fast_digest_32("retouch-digest/eye_bag", 1, &(a.1, b, t))?),
            )));
        }
        if preset == pm_ai::retouch_endpoint::RetouchPreset::HairSmooth {
            let [m0, m1] = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.hair_smooth_paths(dir)?;
            return Ok(read(&m0)?.zip(read(&m1)?).map(|(a, b)| (a.0, Some(b.0))));
        }
        if preset == pm_ai::retouch_endpoint::RetouchPreset::JawlineEnhance {
            let roles = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.jawline_paths(dir)?;
            let mut identities = Vec::new();
            for path in roles.iter().chain(std::iter::once(&dir.join("retouch/jawline_enhance.template.bin"))) {
                let Some(identity) = read(path)? else { return Ok(None); };
                identities.push(identity);
            }
            return Ok(Some((
                crate::structured_hash::fast_digest_32("retouch-digest/jawline", 1, &identities)?,
                None,
            )));
        }
        if preset == pm_ai::retouch_endpoint::RetouchPreset::LipWrinkles {
            if let Some([model, template]) = pm_ai::cw_v6::installed_files(dir) {
                return Ok(read(&model)?.zip(read(&template)?).map(|(m, t)| (m.0, Some(t.0))));
            }
        }
        let (path, companions) = retouch_producer_files(dir, preset);
        let Some(primary) = read(&path)? else { return Ok(None); };
        if !companions.is_empty() {
            let mut inputs = Vec::with_capacity(companions.len());
            for (name, path) in companions {
                let Some(stamp) = read(&path)? else { return Ok(None) };
                inputs.push((name, stamp.0));
            }
            let dependencies = crate::structured_hash::fast_digest_32(
                "retouch-digest/companions",
                1,
                &(primary.1, inputs),
            )?;
            return Ok(Some((primary.0, Some(dependencies))));
        }
        if preset == pm_ai::retouch_endpoint::RetouchPreset::GlassesGlare {
            if let Some(gate) = pm_ai::retouch_endpoint::glasses::gate_path(&path)? {
                let Some(gate) = read(&gate)? else { return Ok(None); };
                let pair = crate::structured_hash::fast_digest_32(
                    "retouch-digest/glasses",
                    1,
                    &(primary.1, gate),
                )?;
                return Ok(Some((primary.0, Some(pair))));
            }
        }
        Ok(Some(primary))
    }

    pub(crate) fn retouch_stage_digests(
        &self,
        dir: &Path,
        stage_id: crate::retouch::registry::StageId,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
        hash_missing: bool,
    ) -> Result<Option<([u8; 32], Option<[u8; 32]>)>> {
        let read = |path: &Path| {
            if hash_missing {
                self.model_digests(path).map(Some)
            } else {
                Ok(self.model_digests_verified(path))
            }
        };
        use crate::retouch::registry::StageId as S;
        if let Some([model, companion]) = native_stage_pair(dir, stage_id) {
            return Ok(read(&model)?.zip(read(&companion)?).map(|(m, c)| (m.0, Some(c.0))));
        }
        if matches!(stage_id, S::FaceNeutralGrayFlat | S::FaceNeutralGrayStereo) {
            return Ok(None);
        }
        if stage_id == S::EyelidEnhance {
            if let Some([rem, gen_m, tpl]) = pm_ai::eyelid_v2::installed_files(dir) {
                let (Some(r), Some(g), Some(t)) = (read(&rem)?, read(&gen_m)?, read(&tpl)?) else {
                    return Ok(None);
                };
                let combined = crate::structured_hash::fast_digest_32(
                    "retouch-digest/eyelid_v2",
                    1,
                    &(r.0, g.0),
                )?;
                return Ok(Some((combined, Some(t.0))));
            }
        }
        if stage_id == crate::retouch::registry::StageId::ClothesWrinkle {
            let [guide, repair] = crate::ModelCatalogSnapshot::capture_runtime()?.clothes_pair_paths(dir)?;
            let (Some(g), Some(r)) = (read(&guide)?, read(&repair)?) else { return Ok(None) };
            return Ok(Some((g.0, Some(r.0))));
        }
        self.retouch_digests(dir, preset, hash_missing)
    }

    pub(crate) fn active_retouch_model_digests(&self, params: &pm_engine::AdjustParams, dir: Option<&Path>, hash_missing: bool)
        -> Result<Option<std::collections::BTreeMap<&'static str, ([u8; 32], Option<[u8; 32]>)>>> {
        let degrees = crate::retouch::released_degrees(params, dir);
        let mut models = std::collections::BTreeMap::new();
        for (degree, spec) in degrees.iter().zip(crate::retouch::STAGE_SPECS.iter()) {
            let key = match spec.id {
                crate::retouch::registry::StageId::FaceNeutralGrayFlat => "face_neutral_gray_flat",
                crate::retouch::registry::StageId::FaceNeutralGrayStereo => "face_neutral_gray_stereo",
                crate::retouch::registry::StageId::DoubleChinShadow => "double_chin_shadow",
                _ => spec.preset.key(),
            };
            if *degree == 0.0 || models.contains_key(key) { continue; }
            let Some(dir) = dir else { anyhow::bail!("active retouch model {} requires retouchModelsDir", key); };
            let digests = self.retouch_stage_digests(dir, spec.id, spec.preset, hash_missing)?;
            let Some(digests) = digests else { return Ok(None); };
            models.insert(key, digests);
        }
        Ok(Some(models))
    }

    /// Non-blocking model identity for ephemeral RAM preview keys using Unix strong file stat stamps
    /// without foreground SHA-256 hashing of multi-MB ONNX weights; invariant before/after verification.
    pub(crate) fn active_retouch_model_identity_fast(&self, params: &pm_engine::AdjustParams, dir: Option<&Path>)
        -> Result<Vec<(&'static str, (StrongStamp, Option<StrongStamp>))>> {
        let degrees = crate::retouch::released_degrees(params, dir);
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (degree, spec) in degrees.iter().zip(crate::retouch::STAGE_SPECS.iter()) {
            let key = match spec.id {
                crate::retouch::registry::StageId::FaceNeutralGrayFlat => "face_neutral_gray_flat",
                crate::retouch::registry::StageId::FaceNeutralGrayStereo => "face_neutral_gray_stereo",
                crate::retouch::registry::StageId::DoubleChinShadow => "double_chin_shadow",
                _ => spec.preset.key(),
            };
            if *degree == 0.0 || !seen.insert(key) { continue; }
            let Some(dir) = dir else { anyhow::bail!("active retouch model {} requires retouchModelsDir", key); };
            use crate::retouch::registry::StageId as S;
            if let Some([model, companion]) = native_stage_pair(dir, spec.id) {
                out.push((key, (fast_strong_stamp(&model)?, Some(fast_strong_stamp(&companion)?))));
                continue;
            }
            if matches!(spec.id, S::FaceNeutralGrayFlat | S::FaceNeutralGrayStereo) {
                anyhow::bail!("missing SkinDB V2 model or template for {key}");
            }
            if spec.id == S::EyelidEnhance {
                if let Some([rem, gen_m, tpl]) = pm_ai::eyelid_v2::installed_files(dir) {
                    let template = fast_strong_stamp(&tpl)?;
                    out.push(("eyelid_remover", (fast_strong_stamp(&rem)?, Some(template.clone()))));
                    out.push(("eyelid_generator", (fast_strong_stamp(&gen_m)?, Some(template))));
                    continue;
                }
            }
            if spec.id == crate::retouch::registry::StageId::ClothesWrinkle {
                let [guide, repair] = crate::ModelCatalogSnapshot::capture_runtime()?.clothes_pair_paths(dir)?;
                out.push(("clothes_wrinkle_guide", (fast_strong_stamp(&guide)?, Some(fast_strong_stamp(&repair)?))));
                continue;
            }
            if spec.preset == pm_ai::retouch_endpoint::RetouchPreset::EyeBag {
                let primary = pm_ai::model_paths::resolve_retouch_paths(dir, "eye_bag").model;
                let auxiliary = pm_ai::model_paths::resolve_retouch_paths(dir, "eye_aegyosal_seg").model;
                out.push(("eye_bag", (fast_strong_stamp(&primary)?, None)));
                out.push(("eye_aegyosal_seg", (fast_strong_stamp(&auxiliary)?, None)));
                out.push(("eye_bag_template", (fast_strong_stamp(&primary.with_extension("template.bin"))?, None)));
                continue;
            }
            if spec.preset == pm_ai::retouch_endpoint::RetouchPreset::HairSmooth {
                let [m0, m1] = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.hair_smooth_paths(dir)?;
                out.push((spec.preset.key(), (fast_strong_stamp(&m0)?, Some(fast_strong_stamp(&m1)?))));
                continue;
            }
            if spec.preset == pm_ai::retouch_endpoint::RetouchPreset::JawlineEnhance {
                let paths = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.jawline_paths(dir)?;
                for (key, path) in ["jawline_front", "jawline_side", "jawline_side_hd"].into_iter().zip(paths) {
                    out.push((key, (fast_strong_stamp(&path)?, None)));
                }
                out.push(("jawline_template", (fast_strong_stamp(&dir.join("retouch/jawline_enhance.template.bin"))?, None)));
                continue;
            }
            let (path, companions) = retouch_producer_files(dir, spec.preset);
            for (name, companion) in companions {
                out.push((name, (fast_strong_stamp(&companion)?, None)));
            }
            if spec.preset == pm_ai::retouch_endpoint::RetouchPreset::GlassesGlare {
                if let Some(gate) = pm_ai::retouch_endpoint::glasses::gate_path(&path)? {
                    let ext = external_weights_candidate(&gate).as_deref().map(fast_strong_stamp).transpose()?;
                    out.push(("glasses_gate", (fast_strong_stamp(&gate)?, ext)));
                }
            }
            let stamp = fast_strong_stamp(&path)
                .with_context(|| format!("active retouch model {}: {}", spec.preset.key(), path.display()))?;
            let ext = external_weights_candidate(&path).as_deref().map(fast_strong_stamp).transpose()?;
            out.push((spec.preset.key(), (stamp, ext)));
        }
        Ok(out)
    }

    pub(crate) fn effect_render_dependency_digest(&self, recipe: &crate::Recipe, config: &crate::SdkConfig, hash_missing: bool) -> Result<Option<[u8; 32]>> {
        let Some(models) = self.active_retouch_model_digests(&recipe.params, config.retouch_models_dir.as_deref(), hash_missing).ok().flatten()
            else { return Ok(None); };
        let dcp = match recipe.dcp_profile_path.as_deref() {
            Some(path) => match self.dcp_sha256(path) { Ok(sha) => Some(sha), Err(_) => return Ok(None) },
            None => None,
        };
        let lens_override = recipe
            .lens_profile_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let inputs = (models, dcp, lens_override);
        // Only active tables participate. A missing, unreadable or changing
        // resource is a cache miss, not permission to display previous pixels.
        let Ok(luts) = crate::lut_inputs::LutInputs::capture(recipe) else {
            return Ok(None);
        };
        let dependencies = if let Some(path) = recipe.color_match_ref_path.as_deref()
            .filter(|_| recipe.params.color_match_strength > 0.)
        {
            let Ok(reference) = self.source_sha256(path) else { return Ok(None) };
            let Some(model) = config.models_dir.as_deref()
                .map(|root| pm_ai::model_paths::resolve_model_file(root, "ai_color_match"))
                .and_then(|path| self.model_digests_verified(&path))
            else { return Ok(None) };
            serde_json::to_vec(&(inputs, reference, model))?
        } else {
            serde_json::to_vec(&inputs)?
        };
        let digest = pm_cache::sha256_bytes(&dependencies);
        if luts.is_empty() {
            return Ok(Some(digest));
        }
        Ok(Some(pm_cache::sha256_bytes(&serde_json::to_vec(&(digest, luts))?)))
    }
}
