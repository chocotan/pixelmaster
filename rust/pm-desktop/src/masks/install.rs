//! Bind project geometry to the current photo without persisting session-local plane IDs.
use super::{
    records, CustomMaskDocument, Geometry, PhotoEntry, RasterMaskOrigin, Session,
    SmartObjectPromptMeta,
};
use crate::i18n::tr;
use anyhow::{ensure, Context, Result};

struct Installed {
    requested: CustomMaskDocument,
    resolved: CustomMaskDocument,
    crop: pm_engine::crop::CropSettings,
    raster_revision: Option<u64>,
}

#[derive(Default)]
pub(crate) struct MaskInstallation(Option<Installed>);

impl MaskInstallation {
    pub(crate) fn current(
        &self,
        session: &Session,
        photo: &PhotoEntry,
        doc: &CustomMaskDocument,
    ) -> Result<bool> {
        let Some(installed) = &self.0 else {
            return Ok(false);
        };
        // Empty documents have a zero SDK digest independent of the crop.
        if &installed.requested != doc
            || (installed.crop != photo.params.crop
                && doc.slots.iter().any(|slot| !slot.is_empty()))
        {
            return Ok(false);
        }
        if let Some(revision) = installed.raster_revision {
            // A history entry can change a prompt without changing its serialized plane ID.
            return Ok(revision == session.custom_raster_revision()
                && rasters_resident(session, photo, &installed.resolved)?);
        }
        Ok(true)
    }

    pub(crate) fn install(
        &mut self,
        session: &mut Session,
        photo: &PhotoEntry,
        requested: CustomMaskDocument,
    ) -> Result<()> {
        // Never report the previous binding as current after a partial upload failure.
        self.0 = None;
        let resolved = apply(session, photo, &requested)?;
        let raster_revision = resolved
            .requires_raster_planes()
            .then(|| session.custom_raster_revision());
        self.0 = Some(Installed {
            requested,
            resolved,
            crop: photo.params.crop,
            raster_revision,
        });
        Ok(())
    }

    pub(crate) fn resolve_overlay(
        &mut self,
        session: &mut Session,
        photo: &PhotoEntry,
        doc: CustomMaskDocument,
    ) -> Result<&CustomMaskDocument> {
        if !self.current(session, photo, &doc)? {
            self.install(session, photo, doc)?;
        }
        self.0
            .as_ref()
            .map(|binding| &binding.resolved)
            .with_context(|| tr("应用局部蒙版失败"))
    }
}

/// A direct display pass may bind resident planes but must never run segmentation.
pub(crate) fn rasters_resident(
    session: &Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
) -> Result<bool> {
    for (slot_idx, slot) in doc.slots.iter().enumerate() {
        for comp in &slot.components {
            let Geometry::Raster {
                plane_id,
                semantic_origin,
                ..
            } = comp.geometry
            else {
                continue;
            };
            let matches = if semantic_origin == Some(RasterMaskOrigin::SmartObject) {
                let prompt = SmartObjectPromptMeta::read(photo, slot_idx)?;
                session.has_matching_smart_object_plane(
                    plane_id,
                    &prompt.pos_points,
                    &prompt.neg_points,
                    prompt.box_norm,
                )
            } else {
                session.has_custom_raster_plane_for(plane_id, semantic_origin)
            };
            if !matches {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(crate) fn apply(
    session: &mut Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
) -> Result<CustomMaskDocument> {
    // Submitting the empty document also clears the previous bank after delete or undo.
    let mut resolved = doc.clone();
    if resolved.requires_raster_planes() {
        for (slot_idx, slot) in resolved.slots.iter_mut().enumerate() {
            for comp in &mut slot.components {
                if let Geometry::Raster {
                    plane_id,
                    semantic_origin: Some(RasterMaskOrigin::SmartObject),
                    ..
                } = &mut comp.geometry
                {
                    let prompt = SmartObjectPromptMeta::read(photo, slot_idx)?;
                    if !session.has_matching_smart_object_plane(
                        *plane_id,
                        &prompt.pos_points,
                        &prompt.neg_points,
                        prompt.box_norm,
                    ) {
                        *plane_id = session
                            .resolve_smart_object_plane(
                                *plane_id,
                                &prompt.pos_points,
                                &prompt.neg_points,
                                prompt.box_norm,
                            )
                            .with_context(|| {
                                format!(
                                    "{} · {} · {}",
                                    records::location(photo, slot_idx),
                                    plane_id,
                                    tr("恢复 SAM 2 智能选区失败")
                                )
                            })?;
                    }
                }
            }
        }
        session
            .recompute_synced_custom_masks(&mut resolved)
            .with_context(|| tr("重算同步 AI 蒙版失败"))?;
        // Another component may have recycled a plane ID during restoration.
        ensure!(
            rasters_resident(session, photo, &resolved)?,
            "{}",
            tr("应用局部蒙版失败")
        );
    }
    let json = serde_json::to_string(&resolved)?;
    let crop = serde_json::to_string(&photo.params.crop)?;
    ensure!(
        session
            .apply_custom_masks(&json, Some(&crop))
            .with_context(|| tr("应用局部蒙版失败"))?,
        "{}",
        tr("未能应用局部蒙版")
    );
    Ok(resolved)
}
