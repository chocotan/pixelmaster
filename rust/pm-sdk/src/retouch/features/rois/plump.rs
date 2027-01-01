//! Per-person eligibility for the full-face plump endpoint. Visibility is
//! measured before dilation, feature protection and model-grid resampling.
use crate::masks::source_to_proxy;
use crate::retouch::features::{Context, Roi};
use pm_ai::anatomy::lm194;
use pm_render_contract::raster::{integer_contour, polygon_mask_8, PolygonMask};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

const MIN_VISIBLE_FRACTION: f32 = 0.20;
const SKIN_THRESHOLD: u8 = 127;

impl Context {
    pub(super) fn plump_rois(&self) -> &[Roi] {
        let candidates = self.protected_skin_rois();
        self.plump_heads.get_or_init(|| {
            candidates
                .iter()
                .copied()
                .filter(|roi| self.has_visible_plump_skin(roi.slot))
                .collect()
        })
    }

    /// Use the analysis grid for every viewport. A tile or skin-derived ROI
    /// can crop away the occluded part of a face and inflate the ratio.
    fn plump_outline(&self, slot: usize) -> Option<PolygonMask> {
        let a = &self.analysis;
        let lm = self.face_for_slot(slot)?.landmarks_194.as_deref()?;
        if lm.len() != lm194::TOTAL || !lm.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        const OUTLINE_POINTS: usize = lm194::OUTER_CONTOUR.end - lm194::OUTER_CONTOUR.start;
        let contour =
            integer_contour::<OUTLINE_POINTS>(lm[lm194::OUTER_CONTOUR].iter().map(|&[x, y]| {
                [
                    source_to_proxy(x, a.source_width, a.proxy_width),
                    source_to_proxy(y, a.source_height, a.proxy_height),
                ]
            }))?;
        polygon_mask_8(
            &contour,
            [a.proxy_width as usize, a.proxy_height as usize],
            0,
        )
    }

    fn has_visible_plump_skin(&self, slot: usize) -> bool {
        let Some(outline) = self.plump_outline(slot) else {
            return false;
        };
        let [left, top] = outline.origin;
        let mut area = 0usize;
        let mut visible = 0usize;
        for (dy, row) in outline.pixels.chunks_exact(outline.size[0]).enumerate() {
            let start = (top + dy) * self.analysis.proxy_width as usize + left;
            for (dx, &inside) in row.iter().enumerate() {
                if inside == 0 {
                    continue;
                }
                area += 1;
                visible +=
                    usize::from(owned_skin(self.slot_pixel(start + dx, slot)) > SKIN_THRESHOLD);
            }
        }
        area > 0 && visible as f32 / area as f32 >= MIN_VISIBLE_FRACTION
    }
}

// The semantic bank limits each plane to the person with min(), while
// AllSkin is the maximum. Sum the local skin candidates before weighting
// by person coverage. This byte never scales the output of the model.
fn owned_skin(pixel: &[u8]) -> u8 {
    let skin = pixel[Sem::FaceSkin as usize].saturating_add(pixel[Sem::BodySkin as usize]);
    let person = pixel[Sem::WholePerson as usize];
    ((u16::from(skin) * u16::from(person) + 127) / 255) as u8
}
