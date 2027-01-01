//! Shared membership, preview and application of the selected groups.
use super::groups::{GroupCounts, SyncGroup};
use super::relight::{apply_relight_semantic_sync, RelightFaceAnchor};
use super::{EditPreset, LocalMaskSyncReport, MaskSyncMode, PhotoEntry, SyncGroups};
use anyhow::{Context, Result};
use pm_engine::project::{self, sync_local_masks, transfer::*};

/// Keys which must stay bound to the destination have no batch group.
/// Unrecognized keys are errors so future controls cannot silently leak into another group.
fn adjustment_group(key: &str) -> Result<Option<SyncGroup>> {
    use pm_engine::presets::PresetGroups as P;
    use SyncGroup::*;
    Ok(match key {
        "kelvin" | "temperature" | "tint" | "wbModelVersion" => Some(WhiteBalance),
        // Unlike distortion and framing, these corrections do not move pixels.
        "chromaticAberration" | "defringeAmount" => Some(Details),
        "portraitBlur" => None,
        _ => match P::for_adjustment(key) {
            Some(P::COLOR) => Some(Color),
            Some(P::TONE) => Some(Tone),
            Some(P::CURVES) => Some(Curves),
            Some(P::DETAIL | P::EFFECTS) => Some(Details),
            Some(P::LENS) => None,
            _ => anyhow::bail!("Unsupported sync adjustment '{key}'"),
        },
    })
}

// A local LUT's id and path travel together outside the portable preset.
fn capture_global(name: &str, source: &PhotoEntry, is_raw: bool) -> Result<EditPreset> {
    let mut params = source.params;
    if params.global_lut_id == pm_engine::cube_lut::CUSTOM_GLOBAL_LUT_ID as f32 {
        params.global_lut_id = 0.0;
    }
    Ok(EditPreset::capture(name.to_owned(), params, source.curves.clone())?.for_source(is_raw))
}

pub(super) fn measure_source_groups(source: &PhotoEntry, is_raw: bool) -> Result<GroupCounts> {
    let baseline = project::edit_baseline(is_raw);
    source.params.validate_clothes()?;
    let mut counts = GroupCounts::default();
    counts.modified[SyncGroup::Skin] = count_beauty_skin_diffs(&source.params, &baseline)
        + usize::from(source.params.clothes_differ(&baseline));
    counts.modified[SyncGroup::Makeup] = count_beauty_makeup_diffs(&source.params, &baseline);
    counts.modified[SyncGroup::Reshape] = count_beauty_reshape_diffs(&source.params, &baseline);
    let saved = capture_global("source", source, is_raw)?;
    let defaults = EditPreset::capture("base".into(), baseline, project::identity_curves())?;
    let mut has_match = source.color_match_ref_path().is_some();
    let mut has_lut =
        source.global_lut_path().is_some() || source.params.global_lut_id != baseline.global_lut_id;
    for (key, value) in &saved.adjustments {
        if defaults.adjustments.get(key) == Some(value) {
            continue;
        }
        let Some(group) = adjustment_group(key)? else {
            continue;
        };
        if key.starts_with("colorMatch") {
            has_match = true;
        } else if key.starts_with("globalLut") {
            has_lut = true;
        } else {
            counts.modified[group] += 1;
        }
    }
    counts.modified[SyncGroup::Color] += usize::from(has_match) + usize::from(has_lut);
    counts.modified[SyncGroup::Curves] += usize::from(source.curves != defaults.curves);
    counts.modified[SyncGroup::LocalMasks] = crate::masks::Masks::layer_count(source);
    if counts.modified[SyncGroup::LocalMasks] > 0 {
        let mut probe = PhotoEntry::new(source.path.clone());
        counts.masks = sync_local_masks(source, &mut probe, MaskSyncMode::Replace);
    }
    Ok(counts)
}

fn build_filtered_preset(
    name: &str,
    src: &PhotoEntry,
    src_is_raw: bool,
    groups: SyncGroups,
) -> Result<Option<EditPreset>> {
    if !groups.includes_global() {
        return Ok(None);
    }
    let mut preset = capture_global(name, src, src_is_raw)?;
    for (key, value) in std::mem::take(&mut preset.adjustments) {
        if adjustment_group(&key)?.is_some_and(|group| groups[group]) {
            preset.adjustments.insert(key, value);
        }
    }
    Ok(Some(preset))
}

pub(super) struct SyncPlan<'a> {
    src: &'a PhotoEntry,
    src_is_raw: bool,
    groups: SyncGroups,
    mask_mode: MaskSyncMode,
    preset: Option<EditPreset>,
}

impl<'a> SyncPlan<'a> {
    pub(super) fn new(
        src: &'a PhotoEntry,
        src_is_raw: bool,
        groups: SyncGroups,
        mask_mode: MaskSyncMode,
        name: &str,
    ) -> Result<Self> {
        if groups[SyncGroup::Skin] {
            src.params.validate_clothes()?;
        }
        if groups[SyncGroup::LocalMasks] {
            crate::masks::document(src)?;
        }
        if groups[SyncGroup::Color]
            && src.params.global_lut_id == pm_engine::cube_lut::CUSTOM_GLOBAL_LUT_ID as f32
        {
            anyhow::ensure!(
                src.global_lut_path().is_some(),
                "Custom LUT has no source file"
            );
        }
        let preset = build_filtered_preset(name, src, src_is_raw, groups)?;
        Ok(Self {
            src,
            src_is_raw,
            groups,
            mask_mode,
            preset,
        })
    }

    pub(super) fn stage(
        &self,
        photo: &mut PhotoEntry,
        dst_is_raw: bool,
        relight_anchors: Option<(RelightFaceAnchor, RelightFaceAnchor)>,
    ) -> Result<Option<LocalMaskSyncReport>> {
        let Self {
            src,
            src_is_raw,
            groups,
            mask_mode,
            ref preset,
        } = *self;
        let src_params = &src.params;
        let orig_kelvin = photo.params.kelvin;
        let orig_color_noise = photo.params.color_noise;
        if let Some(preset) = preset {
            let (params, curves) = preset
                .apply_for_transfer(photo.params, dst_is_raw)
                .with_context(|| photo.path.display().to_string())?;
            photo.params = params;
            if groups[SyncGroup::WhiteBalance] && src_is_raw != dst_is_raw {
                // Prevent RAW<->JPEG Kelvin mismatch when batch syncing across mixed formats.
                photo.params.kelvin = orig_kelvin;
            }
            if groups[SyncGroup::Color] {
                // Keep the destination's RAW profile.
                if photo.dcp_profile_path().is_some() {
                    photo.params.profile_id = 0.;
                }
                photo.params.global_lut_id = src_params.global_lut_id;
                photo.set_global_lut_path(src.global_lut_path());
                photo.set_color_match_ref_path(src.color_match_ref_path());
                photo.params.color_match_stats = src_params.color_match_stats;
            }
            if groups[SyncGroup::Details]
                && src_is_raw != dst_is_raw
                && src_params.color_noise == project::default_color_noise(src_is_raw)
            {
                // Each format owns its baseline. A RAW-only adjustment must
                // not also apply the RAW chroma default to a raster photo.
                photo.params.color_noise = orig_color_noise;
            }
            if groups[SyncGroup::Curves] {
                photo.curves = curves;
            }
        }
        let mask_report = if groups[SyncGroup::LocalMasks] {
            crate::masks::document(photo)?;
            let report = sync_local_masks(src, photo, mask_mode);
            crate::masks::document(photo)?;
            Some(report)
        } else {
            None
        };
        if groups[SyncGroup::Skin] {
            photo.params.copy_clothes_from(src_params)?;
            copy_beauty_skin(&mut photo.params, src_params);
            // An unanalyzed target must not inherit the source's face coordinates.
            photo.params.relight_anchor = None;
            if let Some((src_anchor, dst_anchor)) = relight_anchors {
                apply_relight_semantic_sync(
                    &mut photo.params,
                    src_anchor,
                    dst_anchor,
                    &src_params.crop,
                );
            }
        }
        if groups[SyncGroup::Makeup] {
            copy_beauty_makeup(&mut photo.params, src_params);
        }
        if groups[SyncGroup::Reshape] {
            copy_beauty_reshape(&mut photo.params, src_params);
        }

        Ok(mask_report)
    }
}
