//! Persisted smart selections identify their source and prompts, not a session's slot number.
use super::{
    summarize_alpha, LocalAiMaskResult, RasterMaskOrigin, RasterPlane, Sam2Point, Sam2Segmenter,
    Session,
};
use anyhow::{ensure, Result};
use pm_render_contract::MAX_CUSTOM_RASTER_PLANES;

fn prompt_digest(
    positive: &[[f32; 2]],
    negative: &[[f32; 2]],
    bounds: Option<[f32; 4]>,
) -> Result<[u8; 32]> {
    ensure!(
        !positive.is_empty() || !negative.is_empty() || bounds.is_some(),
        "smart selection requires point or box prompts"
    );
    ensure!(
        positive
            .iter()
            .chain(negative)
            .flatten()
            .chain(bounds.iter().flatten())
            .all(|v| (0.0..=1.0).contains(v)),
        "smart selection prompts must be normalized finite coordinates"
    );
    Ok(pm_cache::sha256_bytes(&serde_json::to_vec(&(
        positive, negative, bounds,
    ))?))
}

impl Session {
    fn smart_object_alpha(
        &mut self,
        positive: &[[f32; 2]],
        negative: &[[f32; 2]],
        bounds: Option<[f32; 4]>,
    ) -> Result<([u32; 2], Vec<u8>)> {
        // The native document and prompt digest group clicks by sign. Use
        // that same order for both first inference and reconstruction.
        let points: Vec<_> = [(true, positive), (false, negative)]
            .into_iter()
            .flat_map(|(positive, points)| {
                points
                    .iter()
                    .map(move |&[x, y]| Sam2Point { x, y, positive })
            })
            .collect();
        let guide = self.ensure_local_guide_rgb()?;
        let emb = self.ensure_local_sam2_embeddings(&guide)?;
        let models_dir = self.config.models()?.to_path_buf();
        let result = self
            .tools
            .local_ai_models
            .sam2(&models_dir)?
            .segment_with_guide(
                &emb,
                &guide,
                &points,
                bounds,
                Sam2Segmenter::DEFAULT_LOGIT_THRESH,
            )?;
        Ok(([guide.width(), guide.height()], result.mask.into_raw()))
    }

    /// Segment an interactive selection using the current photo's cached image embeddings.
    pub fn segment_local_object(
        &mut self,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
    ) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        let grouped = |positive| {
            points
                .iter()
                .filter(|p| p.positive == positive)
                .map(|p| [p.x, p.y])
                .collect::<Vec<_>>()
        };
        let (positive, negative) = (grouped(true), grouped(false));
        let prompt = prompt_digest(&positive, &negative, box_norm)?;
        let ([width, height], alpha) = self.smart_object_alpha(&positive, &negative, box_norm)?;
        let (coverage, bbox_norm) = summarize_alpha(width, height, &alpha);
        let origin = RasterMaskOrigin::SmartObject;
        let plane = RasterPlane::new(
            self.doc.source_version(),
            [width, height],
            alpha.clone(),
            Some(origin),
            Some(prompt),
        )?;
        let plane_id = self.register_mask_plane(plane, None)?;
        Ok(LocalAiMaskResult {
            plane_id,
            origin,
            width,
            height,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: true,
        })
    }

    /// A manually supplied raster without prompts never qualifies as an inferred selection.
    pub fn has_matching_smart_object_plane(
        &self,
        plane_id: u16,
        positive: &[[f32; 2]],
        negative: &[[f32; 2]],
        bounds: Option<[f32; 4]>,
    ) -> bool {
        let Ok(prompt) = prompt_digest(positive, negative, bounds) else {
            return false;
        };
        let Ok(state) = self.doc.local_ai.lock() else {
            return false;
        };
        state.get_plane(plane_id).is_some_and(|p| {
            p.origin == Some(RasterMaskOrigin::SmartObject)
                && p.source == self.doc.source_version()
                && p.prompt == Some(prompt)
        })
    }

    /// Resolve an archived address without overwriting a different selection sharing that address.
    /// Only the live render document should use the returned plane number.
    pub fn resolve_smart_object_plane(
        &mut self,
        requested: u16,
        positive: &[[f32; 2]],
        negative: &[[f32; 2]],
        bounds: Option<[f32; 4]>,
    ) -> Result<u16> {
        ensure!(
            usize::from(requested) < MAX_CUSTOM_RASTER_PLANES,
            "invalid raster plane {requested}"
        );
        let prompt = prompt_digest(positive, negative, bounds)?;
        let target = {
            let state = self
                .doc
                .local_ai
                .lock()
                .map_err(|_| anyhow::anyhow!("raster state poisoned"))?;
            if let Some(id) = state.smart_id(self.doc.source_version(), prompt) {
                return Ok(id);
            }
            state.get_plane(requested).is_none().then_some(requested)
        };
        self.rebuild_smart_object(target, positive, negative, bounds, prompt)
    }

    /// Explicit SDK restore requests retain the caller's exact plane address.
    pub fn restore_smart_object_plane(
        &mut self,
        plane_id: u16,
        pos_points: &[[f32; 2]],
        neg_points: &[[f32; 2]],
        box_xyxy: Option<[f32; 4]>,
    ) -> Result<()> {
        ensure!(
            usize::from(plane_id) < MAX_CUSTOM_RASTER_PLANES,
            "invalid raster plane {plane_id}"
        );
        let prompt = prompt_digest(pos_points, neg_points, box_xyxy)?;
        self.rebuild_smart_object(Some(plane_id), pos_points, neg_points, box_xyxy, prompt)?;
        Ok(())
    }

    fn rebuild_smart_object(
        &mut self,
        target: Option<u16>,
        positive: &[[f32; 2]],
        negative: &[[f32; 2]],
        bounds: Option<[f32; 4]>,
        prompt: [u8; 32],
    ) -> Result<u16> {
        let _lease = self.cancel.enter(None)?;
        let (size, alpha) = self.smart_object_alpha(positive, negative, bounds)?;
        let plane = RasterPlane::new(
            self.doc.source_version(),
            size,
            alpha,
            Some(RasterMaskOrigin::SmartObject),
            Some(prompt),
        )?;
        self.register_mask_plane(plane, target)
    }
}
