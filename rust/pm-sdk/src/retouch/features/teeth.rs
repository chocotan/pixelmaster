//! Horizontal teeth strips stay in model coordinates until final composition.
use super::*;
use geometry::Geometry;
use pm_render_contract::semantics::LocalToneSemantic as Sem;

mod geometry;

struct Strip {
    slot: usize,
    geo: Geometry,
    scale: f32,
    // Only the first stage needs to retain its input for a later edge edit.
    source: Vec<u8>,
    delta: Vec<f32>,
}

pub(in crate::retouch) struct Teeth {
    full: (u32, u32),
    strips: Vec<Strip>,
}

// None protects the pixel. Some(0) can be inside the mouth but does not
// establish that the person has any visible teeth.
fn support(ctx: &Context, slot: usize, full: (u32, u32), x: f64, y: f64) -> Option<f32> {
    if !(0.0..full.0 as f64).contains(&x) || !(0.0..full.1 as f64).contains(&y) {
        return None;
    }
    let p = ctx.semantic_point(
        (x + 0.5) * ctx.canvas.0 as f64 / full.0 as f64 - 0.5,
        (y + 0.5) * ctx.canvas.1 as f64 / full.1 as f64 - 0.5,
    );
    // Mouth includes both lips. Use the partitioned interior, not the aggregate.
    let teeth = p.mask(slot, Sem::Teeth.as_usize());
    let interior = teeth + p.mask(slot, Sem::OralCavity.as_usize());
    (interior >= 0.5
        && (0..ctx.slot_count()).all(|owner| {
            [
                Sem::Lips,
                Sem::FaceSkin,
                Sem::Eyes,
                Sem::Brows,
                Sem::Background,
            ]
            .into_iter()
            .all(|s| p.mask(owner, s.as_usize()) < 0.5)
        }))
    .then_some(teeth)
}

// One uncertain proxy texel can produce dozens of samples in a magnified
// strip. Count the supported area in the parser's grid, retaining thin teeth
// without requiring an eroded core or a minimum bounding-box width.
fn proxy_pixel_area(ctx: &Context, full: (u32, u32), geo: &Geometry) -> f64 {
    let (cx, cy) = (geo.width / 2, geo.height / 2);
    let at = |x, y| {
        let (u, v) = geo.source(x, y);
        ctx.geometry.output_to_source_boundary([
            (u + 0.5) / f64::from(full.0),
            (v + 0.5) / f64::from(full.1),
        ])
    };
    let [x, y] = at(cx, cy);
    let [u, v] = at(cx + 1, cy);
    let [p, q] = at(cx, cy + 1);
    let a = &ctx.analysis;
    ((u - x) * (q - y) - (v - y) * (p - x)).abs()
        * (f64::from(a.proxy_width) / f64::from(a.source_width))
        * (f64::from(a.proxy_height) / f64::from(a.source_height))
}

impl Teeth {
    pub(in crate::retouch) fn detect(
        model: &mut RetouchEndpointModel,
        ctx: &Context,
        full: (u32, u32),
        stage: StageId,
        prior: Option<(&Self, f32)>,
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let mut strips = Vec::new();
        for (slot, &id) in ctx.slot_faces.iter().take(ctx.slot_count()).enumerate() {
            cancel.check()?;
            let scale = ctx.face_stage_scale(id, stage);
            if !ctx.face_selected(id) || scale <= 1e-4 {
                continue;
            }
            let Some(points) = ctx.strip_landmarks(id, full)? else {
                continue;
            };
            let Some(geo) = Geometry::new(&points, full, &ctx.geometry) else {
                continue;
            };
            let previous = prior.and_then(|(data, degree)| {
                data.strips
                    .iter()
                    .find(|s| s.slot == slot)
                    .map(|s| (s, degree))
            });
            if prior.is_some() && previous.is_none() {
                // A gated parent did not prepare a source strip for this face.
                continue;
            }
            let mut keep = Vec::with_capacity(geo.width * geo.height);
            let mut tooth_samples = 0u32;
            for y in 0..geo.height {
                if y % 32 == 0 {
                    cancel.check()?;
                }
                for x in 0..geo.width {
                    let (sx, sy) = geo.source(x, y);
                    let tooth = support(ctx, slot, full, sx, sy);
                    tooth_samples += u32::from(tooth.is_some_and(|v| v >= 0.5));
                    keep.push(tooth.is_some());
                }
            }
            let tooth_area = f64::from(tooth_samples) * proxy_pixel_area(ctx, full, &geo);
            if !tooth_area.is_finite() || tooth_area < 1.0 {
                pm_ai::portrait_trace::event("teeth_strip_skip", || {
                    serde_json::json!({"face":id, "preset":stage.spec().preset.key(),
                        "reason":"no_visible_teeth", "teeth_proxy_px":tooth_area})
                });
                continue;
            }
            let source = if let Some((first, degree)) = previous {
                anyhow::ensure!(
                    (first.geo.width, first.geo.height) == (geo.width, geo.height)
                        && first.geo.rect == geo.rect,
                    "inconsistent teeth strip geometry"
                );
                let amount = degree / 100.0 * first.scale;
                first
                    .source
                    .iter()
                    .zip(&first.delta)
                    .map(|(&v, &d)| (v as f32 + amount * d).trunc().clamp(0., 255.) as u8)
                    .collect()
            } else {
                geo.strip(&mut fetch)?
            };
            cancel.check()?;
            let mut delta = model.infer_teeth_strip(&source, geo.width, geo.height)?;
            for (pixel, apply) in delta.chunks_exact_mut(3).zip(keep) {
                if !apply {
                    pixel.fill(0.0);
                }
            }
            pm_ai::portrait_trace::event("teeth_strip", || {
                serde_json::json!({
                    "face":id, "preset":stage.spec().preset.key(), "chained":previous.is_some(),
                    "strip_wh":[geo.width,geo.height], "roi":geo.rect, "teeth_proxy_px":tooth_area,
                })
            });
            strips.push(Strip {
                slot,
                geo,
                scale,
                delta,
                source: if stage == StageId::TeethBlemish {
                    source
                } else {
                    Vec::new()
                },
            });
        }
        Ok(Self { full, strips })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.strips
            .iter()
            .map(|s| (s.source.len() + 4 * s.delta.len()) as u64)
            .sum()
    }

    pub(in crate::retouch) fn prior<'a>(
        cache: &'a Cache,
        strengths: &[f32; COUNT],
    ) -> Option<(&'a Self, f32)> {
        let i = StageId::TeethBlemish.index();
        match &cache.stages[i].as_ref()?.data {
            StageData::Teeth(data) if strengths[i] > 0.0 => Some((data, strengths[i])),
            _ => None,
        }
    }

    pub(in crate::retouch) fn active(
        cache: Option<&Cache>,
        strengths: &[f32; COUNT],
    ) -> Vec<usize> {
        [StageId::TeethBlemish.index(), StageId::TeethEdge.index()]
            .into_iter()
            .filter(|&i| {
                strengths[i] > 0.0
                    && matches!(
                        cache.and_then(|c| c.stages[i].as_ref()).map(|s| &s.data),
                        Some(StageData::Teeth(_))
                    )
            })
            .collect()
    }

    fn project(
        &self,
        ctx: &Context,
        degree: f32,
        canvas: [u32; 2],
        [ox, oy, w, h]: [u32; 4],
        mut add: impl FnMut(usize, [f32; 3]),
    ) {
        let sx = self.full.0 as f64 / canvas[0] as f64;
        let sy = self.full.1 as f64 / canvas[1] as f64;
        for strip in &self.strips {
            let [l, t, r, b] = strip.geo.rect;
            let amount = degree / 100.0 * strip.scale;
            let left = ox.max((l as f64 / sx).floor() as u32);
            let right = (ox + w).min((r as f64 / sx).ceil() as u32);
            let top = oy.max((t as f64 / sy).floor() as u32);
            let bottom = (oy + h).min((b as f64 / sy).ceil() as u32);
            for y in top..bottom {
                let py = (y as f64 + 0.5) * sy - 0.5;
                for x in left..right {
                    let px = (x as f64 + 0.5) * sx - 0.5;
                    // Bilinear taps can straddle the semantic boundary. Veto again at destination.
                    if support(ctx, strip.slot, self.full, px, py).is_none() {
                        continue;
                    }
                    let d = strip.geo.sample_delta(&strip.delta, px, py);
                    add(((y - oy) * w + x - ox) as usize, d.map(|v| v * amount));
                }
            }
        }
    }

    pub(in crate::retouch) fn project_rgb(
        &self,
        ctx: Option<&Context>,
        degree: f32,
        rgb: &mut [f32],
        width: usize,
        origin: [u32; 2],
    ) -> Result<()> {
        let ctx = ctx.context("missing teeth semantic context")?;
        anyhow::ensure!(
            width > 0 && rgb.len() % (width * 3) == 0,
            "invalid teeth projection extent"
        );
        let height = rgb.len() / 3 / width;
        self.project(
            ctx,
            degree,
            [ctx.canvas.0, ctx.canvas.1],
            [origin[0], origin[1], width as u32, height as u32],
            |i, d| {
                for c in 0..3 {
                    rgb[i * 3 + c] = (rgb[i * 3 + c] + d[c] / 255.).clamp(0., 1.);
                }
            },
        );
        Ok(())
    }

    pub(in crate::retouch) fn project_frame(
        cache: &Cache,
        stages: &[usize],
        strengths: &[f32; COUNT],
        output: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        if stages.is_empty() {
            return Ok(());
        }
        let ctx = cache
            .features
            .as_ref()
            .context("missing teeth semantic context")?;
        let mut changes = vec![[0.0; 3]; output.width as usize];
        for y in 0..output.height {
            cancel.check()?;
            let mut span = output.width as usize..0;
            for &i in stages {
                let Some(StageData::Teeth(data)) = cache.stages[i].as_ref().map(|s| &s.data) else {
                    bail!("missing native teeth material");
                };
                data.project(
                    ctx,
                    strengths[i],
                    canvas,
                    [origin[0], origin[1] + y, output.width, 1],
                    |x, d| {
                        span.start = span.start.min(x);
                        span.end = span.end.max(x + 1);
                        for c in 0..3 {
                            changes[x][c] += d[c];
                        }
                    },
                );
            }
            for x in span {
                let j = (y as usize * output.width as usize + x) * 4;
                for c in 0..3 {
                    output.rgba[j + c] = (output.rgba[j + c] as f32 + changes[x][c]).round() as u8;
                }
                changes[x] = [0.0; 3];
            }
        }
        Ok(())
    }
}
