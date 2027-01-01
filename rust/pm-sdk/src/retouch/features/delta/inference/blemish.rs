//! Restore the RGB repair and three confidence planes to canvas coordinates.
//! The deployed model subtracts its internal mole estimate before exporting the masks.
use super::orientation::UprightRoi;
use super::*;

pub(super) fn predict(
    cache: &Cache,
    model: Option<&mut RetouchEndpointModel>,
    item: &PreparedRoi,
    edge: usize,
) -> Result<Prediction> {
    let model = model.context("retouch model missing for multihead stage")?;
    let ctx = cache
        .features
        .as_ref()
        .context("missing blemish geometry")?;
    let upright = UprightRoi::new(edge, ctx.crop_orientation)?;
    let mut prepared = {
        let input = upright.input(item.masked_input(StageId::FaceBlemish))?;
        let (rgb, skin, preserved) = input.planes();
        model.prepare_multihead_6ch(rgb, skin, preserved)?
    };
    if !upright.is_identity() {
        prepared.repair_rgb = upright.to_canvas(&prepared.repair_rgb);
        prepared.tri_masks = upright.to_canvas(&prepared.tri_masks);
    }
    let source = item.input.pixels();
    for (dst, src) in prepared.repair_rgb.iter_mut().zip(source) {
        *dst -= src;
    }
    Ok(Prediction::Blemish {
        delta: prepared.repair_rgb,
        masks: prepared.tri_masks,
    })
}
