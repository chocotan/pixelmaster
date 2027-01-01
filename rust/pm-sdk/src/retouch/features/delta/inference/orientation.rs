//! Lossless orientation adapter for square model tensors.
use super::*;
use pm_render_contract::orientation::Orientation;

/// Identity orientations borrow the cached planes directly, including the
/// body model's separately sampled face reference.
pub(super) enum ModelInput<'a> {
    Borrowed(MaskedInput<'a>),
    Reoriented(SourceRgb, SourceMask, Option<SourceMask>),
}

impl ModelInput<'_> {
    pub(super) fn planes(&self) -> MaskedInput<'_> {
        match self {
            Self::Borrowed(input) => *input,
            Self::Reoriented(rgb, mask, preserved) => (rgb, mask, preserved.as_ref()),
        }
    }
}

/// Every plane shares one upright-to-canvas permutation. Generate indices
/// row by row rather than allocating an edge² table for each crop.
#[derive(Clone, Copy)]
pub(super) struct UprightRoi {
    edge: usize,
    orientation: Orientation,
}

impl UprightRoi {
    pub(super) fn new(edge: usize, crop: (u8, bool, bool)) -> Result<Self> {
        anyhow::ensure!(edge > 0, "empty portrait ROI");
        Ok(Self {
            edge,
            orientation: Orientation::new(crop),
        })
    }

    pub(super) fn is_identity(self) -> bool {
        self.orientation == Orientation::default()
    }

    fn indices(self) -> impl Iterator<Item = usize> {
        let edge = self.edge;
        (0..edge).flat_map(move |y| {
            (0..edge).map(move |x| self.orientation.canvas_index((edge, edge), x, y))
        })
    }

    pub(super) fn input(self, planes: MaskedInput<'_>) -> Result<ModelInput<'_>> {
        let (rgb, skin, preserved) = planes;
        let edge = self.edge;
        let square = |m: &SourceMask| m.width() == edge && m.height() == edge;
        anyhow::ensure!(
            rgb.width() == edge
                && rgb.height() == edge
                && square(skin)
                && preserved.is_none_or(square),
            "portrait inference requires square, aligned RGB and masks"
        );
        if self.is_identity() {
            return Ok(ModelInput::Borrowed(planes));
        }
        let mut pixels = Vec::with_capacity(rgb.pixels().len());
        let mut mask = Vec::with_capacity(edge * edge);
        let mut protection = preserved.map(|_| Vec::with_capacity(edge * edge));
        for i in self.indices() {
            pixels.extend_from_slice(&rgb.pixels()[3 * i..3 * i + 3]);
            mask.push(skin.pixels()[i]);
            if let (Some(dst), Some(src)) = (&mut protection, preserved) {
                dst.push(src.pixels()[i]);
            }
        }
        Ok(ModelInput::Reoriented(
            SourceRgb::new(edge, edge, pixels)?,
            SourceMask::new(edge, edge, mask)?,
            protection
                .map(|p| SourceMask::new(edge, edge, p))
                .transpose()?,
        ))
    }

    pub(super) fn to_canvas(self, triples: &[f32]) -> Vec<f32> {
        if self.is_identity() {
            return triples.to_vec();
        }
        let mut output = vec![0.0; triples.len()];
        for (i, rgb) in self.indices().zip(triples.chunks_exact(3)) {
            output[3 * i..3 * i + 3].copy_from_slice(rgb);
        }
        output
    }
}
