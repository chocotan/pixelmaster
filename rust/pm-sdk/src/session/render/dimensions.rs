//! Side-effect-free recipe output extent queries.

use crate::*;

#[path = "crop_preview.rs"]
mod crop_preview;

impl Session {
    /// Compute the canonical post-crop/orientation output canvas extent for `recipe`.
    pub fn output_size_for_recipe(&self, recipe: &Recipe, _neutral: bool) -> Result<(u32, u32)> {
        self.cancel.check()?;
        recipe.validate()?;
        if self.doc.path.is_none() {
            bail!("no photo loaded");
        }
        let engine = self.engine.as_ref().context("renderer unavailable")?;
        if let Some((width, height)) = engine.source_size() {
            return recipe
                .params
                .crop
                .frame(pm_engine::crop::SourceSize { width, height })
                .map_err(anyhow::Error::msg)
                .map(|frame| frame.native_size());
        }
        let extent_only = AdjustParams {
            crop: recipe.params.crop,
            rotate: recipe.params.rotate,
            zoom: recipe.params.zoom,
            ..AdjustParams::default()
        };
        engine.output_size(&extent_only)
    }
}
