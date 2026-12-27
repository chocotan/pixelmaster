//! Classify each face once and retain only its valid, unscaled RGB band residual.
use super::*;
use crate::retouch::dsp::luma;
use geometry::Geometry;
use pm_ai::anatomy::lm194::{LEFT_IRIS_RING, RIGHT_IRIS_RING};
use pm_ai::body_parser::FineSemantic;
use pm_render_contract::semantics::LocalToneSemantic as Sem;

mod geometry;

struct Band {
    slot: usize,
    scale: f32,
    geo: Geometry,
    eyes: Vec<[f64; 3]>,
    irises: [Option<Vec<[f64; 2]>>; 2],
    delta: Vec<f32>,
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
    ((iris || eye_core) && y < 0.22 * 255.0 && achromatic) || neutral_catchlight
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
                let Some(face) = geometry::gate(&points, full, &mut fetch)? else {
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
            let Some(geo) = Geometry::new(&points, full) else {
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
            pm_ai::portrait_trace::event(
                "glasses_band",
                || serde_json::json!({"face": id, "gated": gated, "roi": geo.rect, "scale": scale}),
            );
            bands.push(Band {
                slot,
                scale,
                geo,
                eyes: ctx.eye_centers_in_output(slot),
                irises: [LEFT_IRIS_RING, RIGHT_IRIS_RING]
                    .map(|ring| rois::convex_hull_2d(&points[ring])),
                delta,
            });
        }
        Ok(Self { full, bands })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.bands.iter().map(|b| (4 * b.delta.len()) as u64).sum()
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
        mut add: impl FnMut(usize, [f32; 3], bool, bool),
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
            for y in top..bottom {
                cancel.check()?;
                let py = (y as f64 + 0.5) * sy - 0.5;
                let gy = (y as f64 + 0.5) * my - 0.5;
                for x in left..right {
                    let px = (x as f64 + 0.5) * sx - 0.5;
                    let d = band.geo.sample_delta(&band.delta, px, py);
                    if d == [0.0; 3] {
                        continue;
                    }
                    let gx = (x as f64 + 0.5) * mx - 0.5;
                    let point = ctx.semantic_point(gx, gy);
                    if point.mask(band.slot, Sem::Background.as_usize()) >= 0.5
                        || (point.mask(band.slot, Sem::AllFace.as_usize()) <= 0.1
                            && point.fine_mask(band.slot, FineSemantic::EyeGlasses) <= 0.1)
                    {
                        continue;
                    }
                    let iris = point.mask(band.slot, Sem::Iris.as_usize()) > 0.10
                        || band
                            .irises
                            .iter()
                            .flatten()
                            .any(|ring| rois::point_in_convex_polygon([px, py], ring));
                    let eye_core = band.eyes.iter().any(|&[ex, ey, er]| {
                        (gx - ex).powi(2) + (gy - ey).powi(2) <= (er * 0.62).powi(2)
                    });
                    add(
                        ((y - oy) * w + x - ox) as usize,
                        d.map(|v| v * amount),
                        iris,
                        eye_core,
                    );
                }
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
            |i, d, iris, eye_core| {
                let pixel = &mut rgb[i * 3..i * 3 + 3];
                if !protected(iris, eye_core, [0, 1, 2].map(|c| pixel[c] * 255.0)) {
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
            |i, d, iris, eye_core| {
                let pixel = &mut output.rgba[i * 4..i * 4 + 3];
                if !protected(iris, eye_core, [0, 1, 2].map(|c| pixel[c] as f32)) {
                    for c in 0..3 {
                        pixel[c] = (pixel[c] as f32 + d[c]).round() as u8;
                    }
                }
            },
        )
    }
}
