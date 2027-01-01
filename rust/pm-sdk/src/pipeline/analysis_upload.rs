//! The backend accepts one sidecar at a time. Record successful writes so a
//! rejected analysis can restore just the resources it actually replaced.
use super::*;

/// The face setter also clears the HLF atlas and the skin texture bank.
/// Other setters are independent, including the two eye banks.
#[derive(Default)]
pub(crate) struct AnalysisWrites {
    semantic: bool,
    portrait: bool,
    hlf: bool,
    eyelight: bool,
    highlight: bool,
    patches: bool,
    skin: bool,
}

fn set_semantics(
    engine: &dyn RenderBackend,
    analysis: Option<&PhotoAnalysis>,
) -> anyhow::Result<()> {
    if let Some((a, bank)) = analysis.and_then(|a| a.local_tone_bank.as_deref().map(|b| (a, b))) {
        let layout = a.bank().context("invalid semantic bank")?.channels();
        engine.set_local_mask_bank(a.proxy_width, a.proxy_height, layout as u16, bank)
    } else {
        // Match the renderer's uninitialized, non-semantic mask bank.
        engine.set_local_mask_bank(1, 1, 20, &[0; 20])
    }
}

fn set_patches(engine: &dyn RenderBackend, analysis: Option<&PhotoAnalysis>) -> anyhow::Result<()> {
    let patches: Vec<_> = analysis
        .into_iter()
        .flat_map(|a| &a.retouch_patches)
        .map(|patch| (patch.source_rect, patch.rgba.as_slice()))
        .collect();
    engine.replace_automatic_inpaint_patches(&patches)
}

fn set_face(
    engine: &dyn RenderBackend,
    mask: Option<(u32, u32, Vec<u8>)>,
    target: ActiveFace,
    exclusion: Option<&[u8]>,
) -> anyhow::Result<()> {
    let active = target.as_recipe_value();
    if let Some((w, h, rgba)) = mask {
        engine.set_selected_face_mask_with_exclusion(w, h, &rgba, active, exclusion)
    } else {
        // A landmark-only analysis still needs a binding without skin coverage.
        engine.set_selected_face_mask_rgba(1, 1, &[0; 4], active)
    }
}

impl AnalysisWrites {
    pub(super) fn upload(
        &mut self,
        engine: &dyn RenderBackend,
        analysis: &PhotoAnalysis,
        previous: Option<&PhotoAnalysis>,
        target: ActiveFace,
        decoded: Option<&pm_engine::DecodedImage>,
        atlas: Option<&masks::HlfAtlas>,
        protection: PortraitProtection,
    ) -> anyhow::Result<()> {
        if analysis.local_tone_bank.is_some()
            || previous.is_some_and(|a| a.local_tone_bank.is_some())
        {
            set_semantics(engine, Some(analysis))?;
            self.semantic = true;
        }
        self.upload_portrait(
            engine,
            analysis,
            target,
            decoded,
            protection,
            previous.is_some(),
        )?;
        if let Some(atlas) = atlas {
            engine.set_hlf_data(atlas.width, atlas.height, &atlas.rgba, &atlas.regions, true)?;
            self.hlf = true;
        }
        if let Some(decoded) = decoded {
            let bank = masks::build_eye_highlight_bank(analysis, decoded);
            engine.set_eye_highlight_bank(bank.as_ref())?;
            self.highlight = true;
        }
        if !analysis.retouch_patches.is_empty()
            || previous.is_some_and(|a| !a.retouch_patches.is_empty())
        {
            set_patches(engine, Some(analysis))?;
            self.patches = true;
        }
        Ok(())
    }

    fn upload_portrait(
        &mut self,
        engine: &dyn RenderBackend,
        analysis: &PhotoAnalysis,
        target: ActiveFace,
        decoded: Option<&pm_engine::DecodedImage>,
        protection: PortraitProtection,
        clear_previous: bool,
    ) -> anyhow::Result<()> {
        let eyes = masks::build_eyelight_bank(analysis);
        let mask =
            masks::build_portrait_mask_rgba_protected(analysis, target, decoded, protection.makeup);
        if mask.is_some() || eyes.is_some() || clear_previous {
            let beard = protection.beard_field(analysis);
            set_face(
                engine,
                mask,
                target,
                (!beard.is_empty()).then_some(beard.as_slice()),
            )?;
            self.portrait = true;
            self.hlf = true;
            self.skin = true;
        }
        engine.set_eyelight_bank(eyes.as_ref())?;
        self.eyelight = true;
        Ok(())
    }

    pub(super) fn reject(self, session: &mut Session, error: anyhow::Error) -> anyhow::Error {
        session.sync.analysis_rollback = Some(self);
        match retry_analysis_rollback(session) {
            Ok(()) => error,
            Err(restore) => error.context(format!("analysis rollback pending: {restore:#}")),
        }
    }

    pub(super) fn clear_skin(&mut self, engine: &dyn RenderBackend) -> anyhow::Result<()> {
        engine.set_skin_texture_bank(None)?;
        self.skin = true;
        Ok(())
    }
}

/// Keep the accepted document, preview and selection unchanged on failure.
/// A retry resumes at the first failed restore before any fresh GPU work.
pub(crate) fn retry_analysis_rollback(session: &mut Session) -> anyhow::Result<()> {
    let Some(pending) = &mut session.sync.analysis_rollback else {
        return Ok(());
    };
    let engine = session
        .engine
        .as_deref()
        .context("renderer unavailable during analysis rollback")?;
    let old = session.doc.analysis.as_deref();
    let decoded = session.doc.decoded.as_deref();
    if pending.semantic {
        set_semantics(engine, old)?;
        pending.semantic = false;
    }
    let target = session.sync.last_active_face.unwrap_or_default();
    let protection = session.sync.last_face_protection.unwrap_or_default();
    if pending.portrait {
        let mask = old.and_then(|a| {
            masks::build_portrait_mask_rgba_protected(a, target, decoded, protection.makeup)
        });
        let beard = old.map(|a| protection.beard_field(a)).unwrap_or_default();
        set_face(
            engine,
            mask,
            target,
            (!beard.is_empty()).then_some(beard.as_slice()),
        )?;
        pending.portrait = false;
    }
    if pending.hlf {
        if let Some(atlas) =
            old.and_then(|a| masks::build_hlf_atlas(a, target, decoded, protection))
        {
            engine.set_hlf_data(atlas.width, atlas.height, &atlas.rgba, &atlas.regions, true)?;
        }
        pending.hlf = false;
    }
    if pending.eyelight {
        let eyes = old.and_then(masks::build_eyelight_bank);
        engine.set_eyelight_bank(eyes.as_ref())?;
        pending.eyelight = false;
    }
    if pending.highlight {
        let bank = old
            .zip(decoded)
            .and_then(|(a, d)| masks::build_eye_highlight_bank(a, d));
        engine.set_eye_highlight_bank(bank.as_ref())?;
        pending.highlight = false;
    }
    if pending.patches {
        set_patches(engine, old)?;
        pending.patches = false;
    }
    if pending.skin {
        if let Some(published) = &session.sync.skin_texture {
            engine.set_skin_texture_bank(Some(&published.bank))?;
        }
    }
    session.sync.analysis_rollback = None;
    Ok(())
}

/// Apply selection and protection as one logical binding. A failed setter
/// leaves its own old value intact. Earlier successful setters need rollback.
pub(crate) fn sync_portrait(
    session: &mut Session,
    analysis: &PhotoAnalysis,
    target: ActiveFace,
    protection: PortraitProtection,
) -> anyhow::Result<()> {
    if session.sync.last_active_face == Some(target)
        && session.sync.last_face_protection == Some(protection)
    {
        return Ok(());
    }
    let engine = session.engine.as_deref().context("renderer unavailable")?;
    let decoded = session.doc.decoded.as_deref();
    let mut writes = AnalysisWrites::default();
    let uploaded = pm_render_contract::span_timing::measure(
        "prepare.faceMask",
        "backend.prepare",
        || -> anyhow::Result<()> {
            writes.upload_portrait(engine, analysis, target, decoded, protection, false)?;
            if let Some(atlas) = masks::build_hlf_atlas(analysis, target, decoded, protection) {
                engine.set_hlf_data(
                    atlas.width,
                    atlas.height,
                    &atlas.rgba,
                    &atlas.regions,
                    true,
                )?;
            }
            Ok(())
        },
    );
    if let Err(error) = uploaded {
        return Err(writes.reject(session, error));
    }
    if writes.skin {
        session.sync.skin_texture = None;
    }
    session.sync.last_active_face = Some(target);
    session.sync.last_face_protection = Some(protection);
    Ok(())
}

#[cfg(all(test, feature = "wgpu-backend"))]
pub(crate) fn upload_selected_portrait(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    target: ActiveFace,
    decoded: Option<&pm_engine::DecodedImage>,
    makeup: bool,
) -> anyhow::Result<bool> {
    let mut writes = AnalysisWrites::default();
    let mut protection = PortraitProtection::default();
    protection.makeup = makeup;
    writes.upload_portrait(engine, analysis, target, decoded, protection, false)?;
    Ok(writes.portrait)
}
