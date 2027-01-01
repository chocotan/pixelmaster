//! Classify each face once. Cache aligned samples and the unscaled, signed
//! residual so the edge correction can be evaluated at the output resolution.
use super::occlusion::GLASSES_SUPPORT;
use super::*;
use crate::retouch::dsp::{luma, smoothstep};
use crate::retouch::guards::edges::sunlit_cliff_keep;
use geometry::{Geometry, WIDTH};
use pm_ai::anatomy::lm194::{
    LEFT_EYE, LEFT_IRIS_RING, NOSE_BRIDGE_TOP, NOSE_TIP, RIGHT_EYE, RIGHT_IRIS_RING,
};
use pm_ai::body_parser::FineSemantic;
use pm_render_contract::semantics::LocalToneSemantic as Sem;

mod geometry;

struct Band {
    slot: usize,
    scale: f32,
    geo: Geometry,
    eyes: [[f64; 3]; 2],
    irises: [Option<Vec<[f64; 2]>>; 2],
    apertures: [Option<Vec<[f64; 2]>>; 2],
    nose_axis: [[f32; 2]; 2],
    source: Vec<f32>,
    delta: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Sample {
    source: [f32; 3],
    delta: [f32; 3],
    difference: f32,
}

impl Band {
    // Same landmarks and radius as pm_ai::derive_regions. Measure after
    // projection so a quarter turn on a non-square image keeps the radius.
    fn eye_core(lid: &[[f32; 2]]) -> [f64; 3] {
        let [cx, cy] =
            [0, 1].map(|c| lid.iter().map(|p| f64::from(p[c])).sum::<f64>() / lid.len() as f64);
        let r = lid
            .iter()
            .map(|p| (f64::from(p[0]) - cx).hypot(f64::from(p[1]) - cy))
            .fold(0., f64::max);
        [cx, cy, (r * 1.15).max(2.) * 0.62]
    }

    // The rectangular input extends below the lenses. In this region the
    // face mask also covers the nostrils, cheeks and upper lip. Keep large
    // glasses eligible wherever the parser identifies them.
    fn below_nose(&self, x: f64, y: f64) -> bool {
        let [[bx, by], [tx, ty]] = self.nose_axis;
        (x - f64::from(tx)) * f64::from(tx - bx) + (y - f64::from(ty)) * f64::from(ty - by) > 0.
    }

    fn sample(&self, x: f64, y: f64) -> Sample {
        let delta = self.geo.sample_delta(&self.delta, x, y);
        if delta == [0.; 3] {
            return Sample::default();
        }
        let src = self.geo.sample_delta(&self.source, x, y);
        // A linear warp of the mixed band equals the sum of the float
        // warps. Quantize the two colors separately for the edge map.
        let source = src.map(f32::round);
        let difference = (0..3)
            .map(|c| ((src[c] + delta[c]).round() - source[c]).abs())
            .sum();
        Sample {
            source,
            delta,
            difference,
        }
    }
}

impl Sample {
    fn correction(self, original: [f32; 3], weight: f32, amount: f32) -> [f32; 3] {
        std::array::from_fn(|c| (self.delta[c] + weight * (self.source[c] - original[c])) * amount)
    }
}

pub(in crate::retouch) struct Glasses {
    full: (u32, u32),
    bands: Vec<Band>,
}

// Check the destination, not the interpolated band, so cached taps cannot darken a
// pupil or erase a true achromatic white catchlight. Saturated green/purple AR glare
// over the iris MUST NOT be protected. Luminance is in byte units in both compositors.
fn protected(iris: bool, eye_core: bool, [r, g, b]: [f32; 3]) -> bool {
    let y = luma(r, g, b);
    let min_c = r.min(g).min(b);
    let max_c = r.max(g).max(b);
    let achromatic = (max_c - min_c) <= 24.0;
    let neutral_catchlight = iris && min_c >= 180.0 && achromatic;
    // The larger eye-center fallback includes lens glare outside the iris.
    // Require achromatic dark pixels so tinted green/purple AR glare over pupils is still removed.
    let chromatic_glare = g - r.max(b) > 24. || b - r.max(g) > 24.;
    (iris && y < 65. && !chromatic_glare)
        || ((eye_core || iris) && y < 0.34 * 255.0 && achromatic)
        || neutral_catchlight
}

// A narrow rim produces a large local contrast but little coherent RGB
// change. Protect that detail before upsampling; actual lens reflections
// remain eligible where their signal dominates the underlying edge.
fn protect_rims(source: &[u8], delta: &mut [f32]) {
    let n = source.len() / 3;
    let mut contrast = vec![0u16; n];
    let mut signal = vec![0f32; n];
    let mut histogram = [0usize; 766];
    let cross = |i| [i - WIDTH, i - 1, i, i + 1, i + WIDTH];
    let interior = (WIDTH + 1..n - WIDTH - 1).filter(|i| (1..WIDTH - 1).contains(&(i % WIDTH)));
    for i in interior.clone() {
        let taps = cross(i);
        for c in 0..3 {
            let colors = taps.map(|j| source[j * 3 + c]);
            contrast[i] += u16::from(colors.iter().max().unwrap() - colors.iter().min().unwrap());
            signal[i] += delta[3 * i + c].abs();
        }
        histogram[contrast[i] as usize] += 1;
    }
    // Use the upper decile of local contrast in this face. A fixed cutoff
    // would miss fine rims on low-contrast photographs.
    let mut remain = histogram.iter().sum::<usize>() * 9 / 10;
    let edge = histogram
        .iter()
        .position(|&count| {
            remain = remain.saturating_sub(count);
            remain == 0
        })
        .unwrap_or(765)
        .max(1) as f32;
    for i in interior {
        let taps = cross(i);
        let gradient = taps.iter().map(|&j| contrast[j]).max().unwrap() as f32;
        let amount = taps.iter().map(|&j| signal[j]).fold(0f32, f32::max);
        let preserve = smoothstep(0.5 * edge, edge, gradient);
        // Contrast and edit are sums over three byte channels. Keep the
        // transition at least as wide as the weak signal interval.
        let keep = 1. - preserve * (1. - sunlit_cliff_keep(gradient, amount, amount.max(3. * 3.)));
        for d in &mut delta[3 * i..3 * i + 3] {
            *d *= keep;
        }
    }
}

impl Glasses {
    pub(in crate::retouch) fn detect(
        model: &mut RetouchEndpointModel,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let mut bands = Vec::new();
        let gated = model.has_glasses_gate()?;
        // strip_landmarks projects positions, preserving the source landmark order.
        let mirrored = ctx.orientation().mirrored();
        for (slot, &id) in ctx.slot_faces.iter().take(ctx.slot_count()).enumerate() {
            cancel.check()?;
            let scale = ctx.face_stage_scale(id, StageId::GlassesGlare);
            if !ctx.face_selected(id) || scale <= 1e-4 {
                continue;
            }
            let Some(points) = ctx.strip_landmarks(id, full)? else {
                continue;
            };
            if gated {
                let Some(face) = geometry::gate(&points, full, mirrored, &mut fetch)? else {
                    continue;
                };
                cancel.check()?;
                let state = model.infer_glasses_gate(&face)?;
                pm_ai::portrait_trace::event(
                    "glasses_gate",
                    || serde_json::json!({"face": id, "state": state, "skip_repair": state != "CLEAR"}),
                );
                if state != "CLEAR" {
                    continue;
                }
            }
            let Some(geo) = Geometry::new(&points, full, mirrored) else {
                continue;
            };
            cancel.check()?;
            let (source, valid) = geo.band(&mut fetch)?;
            cancel.check()?;
            let mut delta = model.infer_glasses_band(&source)?;
            for (pixel, keep) in delta.chunks_exact_mut(3).zip(valid) {
                if !keep {
                    pixel.fill(0.0);
                }
            }
            protect_rims(&source, &mut delta);
            pm_ai::portrait_trace::event(
                "glasses_band",
                || serde_json::json!({"face": id, "gated": gated, "roi": geo.rect, "scale": scale}),
            );
            bands.push(Band {
                slot,
                scale,
                geo,
                eyes: [LEFT_EYE, RIGHT_EYE].map(|lid| Band::eye_core(&points[lid])),
                irises: [LEFT_IRIS_RING, RIGHT_IRIS_RING]
                    .map(|ring| rois::convex_hull_2d(&points[ring])),
                apertures: [LEFT_EYE, RIGHT_EYE].map(|lid| rois::convex_hull_2d(&points[lid])),
                nose_axis: [points[NOSE_BRIDGE_TOP], points[NOSE_TIP]],
                source: source.into_iter().map(f32::from).collect(),
                delta,
            });
        }
        Ok(Self { full, bands })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.bands
            .iter()
            .map(|b| (4 * (b.source.len() + b.delta.len())) as u64)
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active = 0;
        let mut max = 0.0f32;
        for b in &self.bands {
            for p in b.delta.chunks_exact(3) {
                let d = p[0].abs().max(p[1].abs()).max(p[2].abs());
                active += usize::from(d >= 1.0);
                max = max.max(d);
            }
        }
        (self.bands.len(), active, max.round() as u8)
    }

    pub(in crate::retouch) fn active(cache: Option<&Cache>, degree: f32) -> bool {
        degree > 0.0
            && matches!(
                cache
                    .and_then(|c| c.stages[StageId::GlassesGlare.index()].as_ref())
                    .map(|s| &s.data),
                Some(StageData::Glasses(_))
            )
    }

    fn project(
        &self,
        ctx: &Context,
        degree: f32,
        canvas: [u32; 2],
        [ox, oy, w, h]: [u32; 4],
        cancel: &CancellationToken,
        mut add: impl FnMut(usize, Sample, f32, f32, bool, bool),
    ) -> Result<()> {
        let sx = self.full.0 as f64 / canvas[0] as f64;
        let sy = self.full.1 as f64 / canvas[1] as f64;
        let mx = ctx.canvas.0 as f64 / canvas[0] as f64;
        let my = ctx.canvas.1 as f64 / canvas[1] as f64;
        for band in &self.bands {
            let [l, t, r, b] = band.geo.rect;
            let amount = degree / 100.0 * band.scale;
            let left = ox.max((l as f64 / sx).floor() as u32);
            let right = (ox + w).min((r as f64 / sx).ceil() as u32);
            let top = oy.max((t as f64 / sy).floor() as u32);
            let bottom = (oy + h).min((b as f64 / sy).ceil() as u32);
            if right <= left || bottom <= top {
                continue;
            }
            // A one-pixel halo outside the requested rectangle keeps tiled
            // exports and region previews on the same 3x3 ellipse as a frame.
            let row_len = (right - left) as usize + 2;
            let row = |y: u32, buf: &mut [Sample]| {
                let py = (y.min(canvas[1] - 1) as f64 + 0.5) * sy - 0.5;
                for (i, sample) in buf.iter_mut().enumerate() {
                    let x = (left + i as u32).saturating_sub(1).min(canvas[0] - 1);
                    *sample = band.sample((x as f64 + 0.5) * sx - 0.5, py);
                }
            };
            let mut rows = [(); 3].map(|_| vec![Sample::default(); row_len]);
            row(top.saturating_sub(1), &mut rows[0]);
            row(top, &mut rows[1]);
            for y in top..bottom {
                cancel.check()?;
                row(y + 1, &mut rows[2]);
                let py = (y as f64 + 0.5) * sy - 0.5;
                let gy = (y as f64 + 0.5) * my - 0.5;
                for x in left..right {
                    let px = (x as f64 + 0.5) * sx - 0.5;
                    let j = (x - left) as usize + 1;
                    let sample = rows[1][j];
                    if sample.delta == [0.0; 3] {
                        continue;
                    }
                    let gx = (x as f64 + 0.5) * mx - 0.5;
                    let point = ctx.semantic_point(gx, gy);
                    if point.mask(band.slot, Sem::Background.as_usize()) >= 0.5
                        || ((point.mask(band.slot, Sem::AllFace.as_usize()) <= 0.1
                            || band.below_nose(px, py)
                            || point.mask(band.slot, Sem::Hair.as_usize()) >= 0.5)
                            && point.fine_mask(band.slot, FineSemantic::EyeGlasses) <= GLASSES_SUPPORT)
                    {
                        continue;
                    }
                    // The iris ring continues behind the upper lid. Only its
                    // visible part can carry a real catchlight. A studio
                    // reflection above the lashes is still on the lens.
                    let iris = (point.mask(band.slot, Sem::Iris.as_usize()) > 0.10
                        || band
                            .irises
                            .iter()
                            .flatten()
                            .any(|ring| rois::point_in_convex_polygon([px, py], ring)))
                        && (band.apertures.iter().all(Option::is_none)
                            || band
                                .apertures
                                .iter()
                                .flatten()
                                .any(|lid| rois::point_in_convex_polygon([px, py], lid)));
                    let eye_core = band
                        .eyes
                        .iter()
                        .any(|&[ex, ey, er]| (px - ex).powi(2) + (py - ey).powi(2) <= er.powi(2));
                    let mut lo = sample.difference;
                    let mut hi = lo;
                    for tap in [rows[0][j], rows[1][j - 1], rows[1][j + 1], rows[2][j]] {
                        lo = lo.min(tap.difference);
                        hi = hi.max(tap.difference);
                    }
                    let edge = 1. - (-0.02 * (hi - lo)).exp();
                    let weight = if edge < 0.2 || !band.geo.interior(px, py) {
                        0.
                    } else if edge > 0.3 {
                        1.
                    } else {
                        edge
                    };
                    add(
                        ((y - oy) * w + x - ox) as usize,
                        sample,
                        weight,
                        amount,
                        iris,
                        eye_core,
                    );
                }
                rows.rotate_left(1);
            }
        }
        Ok(())
    }

    pub(in crate::retouch) fn project_rgb(
        &self,
        ctx: Option<&Context>,
        degree: f32,
        rgb: &mut [f32],
        width: usize,
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        let ctx = ctx.context("missing glasses semantic context")?;
        anyhow::ensure!(
            width > 0 && rgb.len() % (width * 3) == 0,
            "invalid glasses projection extent"
        );
        let height = rgb.len() / 3 / width;
        self.project(
            ctx,
            degree,
            [ctx.canvas.0, ctx.canvas.1],
            [origin[0], origin[1], width as u32, height as u32],
            cancel,
            |i, sample, weight, amount, iris, eye_core| {
                let pixel = &mut rgb[i * 3..i * 3 + 3];
                let original = [0, 1, 2].map(|c| pixel[c] * 255.0);
                if !protected(iris, eye_core, original) {
                    let d = sample.correction(original, weight, amount);
                    for c in 0..3 {
                        pixel[c] = (pixel[c] + d[c] / 255.0).clamp(0.0, 1.0);
                    }
                }
            },
        )
    }

    pub(in crate::retouch) fn project_frame(
        cache: &Cache,
        degree: f32,
        output: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        let Some(StageData::Glasses(data)) = cache.stages[StageId::GlassesGlare.index()]
            .as_ref()
            .map(|s| &s.data)
        else {
            bail!("missing native glasses material");
        };
        let ctx = cache
            .features
            .as_ref()
            .context("missing glasses semantic context")?;
        data.project(
            ctx,
            degree,
            canvas,
            [origin[0], origin[1], output.width, output.height],
            cancel,
            |i, sample, weight, amount, iris, eye_core| {
                let pixel = &mut output.rgba[i * 4..i * 4 + 3];
                let original = [0, 1, 2].map(|c| pixel[c] as f32);
                if !protected(iris, eye_core, original) {
                    let d = sample.correction(original, weight, amount);
                    for c in 0..3 {
                        pixel[c] = (pixel[c] as f32 + d[c]).round_ties_even() as u8;
                    }
                }
            },
        )
    }
}
