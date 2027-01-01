//! 90115 output protection in full-image coordinates. This is independent
//! of the contour strokes in the network's aligned fourth input channel.
use super::Face;
use crate::warp::kernel::Bilinear;
use pm_cache::SmallLru;
use pm_render_contract::raster::{
    integer_contour, polygon_mask_8, Border, BoxWindow, Morphology, SeparableKernel,
};
use std::sync::{Arc, Mutex, OnceLock};

const EDGE: usize = 512;
const RADIUS: usize = 4; // centred 9×9 rectangle and 9-tap feather
type Contour = [[i16; 2]; 45];

struct Candidate {
    center: [f32; 2],
    extent: f32,
    padding: f32,
    contour: Contour,
}

impl Candidate {
    fn new(face: &Face, scale: [f32; 2]) -> Option<Self> {
        let [x, y, right, bottom] = face.bbox;
        let (w, h) = (right - x, bottom - y);
        if !w.is_finite() || !h.is_finite() || w <= 0. || h <= 0. {
            return None;
        }
        let points = face.landmarks_194.as_deref()?.get(..165)?;
        // A collapsed contour falls back to instance protection for this owner.
        let contour: Contour = integer_contour(
            (159..165)
                .chain(109..148)
                .map(|i| [points[i][0] * scale[0], points[i][1] * scale[1]]),
        )?;
        Some(Self {
            center: [x + w * 0.5, (y + h * 0.5) + h * 0.25],
            extent: w.max(h * 0.5),
            padding: (f64::from(w) / 5.).trunc() as f32,
            contour,
        })
    }

    fn near(&self, other: &Self) -> bool {
        // Each face has its own truncated width allowance. A pair may
        // contribute just one contour, which alone cannot block any flow.
        let [dx, dy] = crate::warp::kernel::sub(self.center, other.center);
        (dx * dx + dy * dy).sqrt() < (self.extent + other.extent) * 0.5 + self.padding
    }
}

#[derive(Default)]
pub(super) struct Overlap {
    valid: Vec<bool>,
    keep: Option<Arc<[u8]>>,
}

impl Overlap {
    pub(super) fn prepare(faces: &[Face], source: [f32; 2]) -> Self {
        let scale = source.map(|n| EDGE as f32 / n);
        let candidates: Vec<_> = faces
            .iter()
            .map(|face| Candidate::new(face, scale))
            .collect();
        let mut contours = Vec::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let Some(face) = candidate else { continue };
            if candidates.iter().enumerate().any(|(j, other)| {
                i != j && other.as_ref().is_some_and(|neighbor| face.near(neighbor))
            }) {
                contours.push(face.contour);
            }
        }
        let valid = candidates.iter().map(Option::is_some).collect();
        let keep = (contours.len() > 1)
            .then(|| cached_keep(contours))
            .flatten();
        Self { valid, keep }
    }

    pub(super) fn valid(&self, index: usize) -> bool {
        self.valid.get(index).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn keep(&self, point: [f32; 2], source: [f32; 2]) -> f32 {
        let Some(mask) = &self.keep else { return 1. };
        // Evaluate the linear resize at the four native source taps needed
        // for this quarter-grid lookup, without allocating a full-size image.
        let [value] = Bilinear::clamped(source.map(|v| v as usize), point).gather(|x, y| {
            let cell = [
                (x as f32 + 0.5) * EDGE as f32 / source[0] - 0.5,
                (y as f32 + 0.5) * EDGE as f32 / source[1] - 0.5,
            ];
            let [byte] =
                Bilinear::clamped([EDGE; 2], cell).gather(|i, j| [f32::from(mask[j * EDGE + i])]);
            [byte.round()]
        });
        value * (1. / 255.)
    }
}

/// Cache only the projected geometry. Slider strength, owner identity and
/// the source dimensions used for lookups are not part of this 512² plane.
fn cached_keep(contours: Vec<Contour>) -> Option<Arc<[u8]>> {
    type Maps = SmallLru<Vec<Contour>, Option<Arc<[u8]>>>;
    static CACHE: OnceLock<Mutex<Maps>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Maps::new(4)));
    Maps::get_or_insert_with(cache, contours.clone(), || {
        // Rectangular dilation distributes over union. Two or more distinct
        // owners covering a cell give the same union of pairwise intersections.
        let mut counts = vec![0u8; EDGE * EDGE];
        for contour in &contours {
            accumulate(contour, &mut counts);
        }
        if !counts.iter().any(|&n| n >= 2) {
            return None;
        }
        let mut plane: Vec<f32> = counts
            .iter()
            .map(|&n| if n >= 2 { 0. } else { 255. })
            .collect();
        // Q8 coefficients of the 9-tap sigma-1 byte Gaussian, normalized
        // in powers of two so rounding occurs only after the second pass.
        let taps = [0., 1., 14., 62., 102., 62., 14., 1., 0.].map(|x| x / 256.);
        SeparableKernel::new(&taps, Border::Reflect101).apply(&mut plane, EDGE);
        Some(plane.into_iter().map(|v| v.round() as u8).collect())
    })
}

/// Keep each temporary mask local to its contour plus the dilation radius.
fn accumulate(contour: &Contour, counts: &mut [u8]) {
    let Some(mask) = polygon_mask_8(contour, [EDGE; 2], RADIUS) else {
        return;
    };
    let [left, top] = mask.origin;
    let [width, _] = mask.size;
    let expanded = BoxWindow::centered(RADIUS).extrema(Morphology::Dilate, &mask.pixels, mask.size);
    for (dy, row) in expanded.chunks_exact(width).enumerate() {
        let start = (top + dy) * EDGE + left;
        for (n, &value) in counts[start..start + width].iter_mut().zip(row) {
            *n = n.saturating_add(value);
        }
    }
}
