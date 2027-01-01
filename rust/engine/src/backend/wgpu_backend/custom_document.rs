use super::WgpuBackend;
use crate::crop::{CropSettings, SourceSize};
use anyhow::{Context, Result};
use pm_render_contract::{AiTransform, CustomMaskDocument};

impl WgpuBackend {
    pub(super) fn publish_custom_document(
        &self,
        document: CustomMaskDocument,
        diagnostic_slot: Option<u8>,
        crop: Option<CropSettings>,
    ) -> Result<Option<Vec<u8>>> {
        let state = self.state()?;
        let source = state
            .source
            .context("custom document requires a loaded wgpu source")?;
        let diagnostic_transform = if let (Some(_), Some(crop)) = (diagnostic_slot, crop) {
            let frame = crop
                .frame(SourceSize {
                    width: source.width,
                    height: source.height,
                })
                .map_err(anyhow::Error::msg)?;
            let (width, height) = frame.fit(1024, 1024).map_err(anyhow::Error::msg)?;
            let [a, b, c, d, e, f] = frame.sampling_affine();
            Some(AiTransform {
                identity: self
                    .engine
                    .source_identity()
                    .context("no wgpu source identity")?
                    .1,
                output_width: width,
                output_height: height,
                source_from_output: [
                    a / width as f32,
                    b / height as f32,
                    c,
                    d / width as f32,
                    e / height as f32,
                    f,
                ],
            })
        } else {
            None
        };
        self.engine
            .set_custom_mask_document(document, diagnostic_slot, diagnostic_transform)
    }
}
