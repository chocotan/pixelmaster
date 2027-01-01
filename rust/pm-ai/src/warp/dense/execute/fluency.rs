//! 90115 is one backward displacement stage shared by all selected faces.
//! The model already smooths the 512² vectors. Keep the raw analysis immutable.
mod overlap;
use super::{Face, FaceFrame, PhotoAnalysis, SemanticWarpGuard};
use crate::body_parser::LocalToneSemantic;
use crate::face_flow::FaceFlowField;
use overlap::Overlap;
use pm_render_contract::semantics::Bank;
use std::borrow::Cow;

struct Projection<'a> {
    index: usize,
    flow: Cow<'a, FaceFlowField>,
    bounds: [f32; 4],
    face_width: f32,
    other_slots: Vec<usize>,
}

pub(super) struct Fluency<'a> {
    faces: Vec<Projection<'a>>,
    strength: f32,
    guard: Option<&'a SemanticWarpGuard>,
    guard_scale: [f32; 2],
    source: [f32; 2],
    grid: [f32; 2],
    bank: Option<Bank<'a>>,
    proxy: [usize; 2],
    overlap: Overlap,
}

impl<'a> Fluency<'a> {
    pub(super) fn new(
        analysis: &'a PhotoAnalysis,
        active: Option<usize>,
        face_fluency: f32,
        guard: Option<&'a SemanticWarpGuard>,
        guard_scale: [f32; 2],
    ) -> Self {
        let strength = (face_fluency / 100.0).clamp(0.0, 1.0);
        let source = [analysis.source_width as f32, analysis.source_height as f32];
        let grid = [analysis.source_width, analysis.source_height].map(|v| (v / 4).max(1) as f32);
        let mut faces = Vec::new();
        // A face excluded by the recipe can still occlude an edited face.
        // Build the shared overlap from detections before filtering writers.
        let overlap = if strength > 0.
            && analysis.context.faces.len() > 1
            && analysis
                .face_smooth_flows
                .iter()
                .flatten()
                .any(|f| f.width >= 512)
        {
            Overlap::prepare(&analysis.context.faces, source)
        } else {
            Overlap::default()
        };
        let bank =
            if strength > 0. && (analysis.context.faces.len() > 1 || analysis.person_count > 1) {
                analysis.bank()
            } else {
                None
            };
        if strength > 0. {
            let owners = analysis.slot_faces();
            for (index, (face, flow)) in analysis
                .context
                .faces
                .iter()
                .zip(&analysis.face_smooth_flows)
                .enumerate()
            {
                let Some(flow) = flow.as_ref().filter(|_| active.is_none_or(|i| i == index)) else {
                    continue;
                };
                let flow = if flow.width >= 512 {
                    Cow::Borrowed(flow)
                } else {
                    Cow::Owned(flow.smoothed_residual_field())
                };
                // Body-only slots and missing/degenerate contours still need
                // the original conservative instance coverage.
                let other_slots = (0..bank.map_or(0, Bank::slots))
                    .filter(|&s| {
                        owners[s] != index as i32
                            && (owners[s] >= 0 || s < analysis.person_count as usize)
                            && !(overlap.valid(index)
                                && usize::try_from(owners[s]).is_ok_and(|i| overlap.valid(i)))
                    })
                    .collect();
                faces.push(Projection {
                    index,
                    bounds: flow.source_bounds(),
                    flow,
                    face_width: FaceFrame::from_face(face).map_or(source[0] * 0.28, |f| f.bw),
                    other_slots,
                });
            }
        }
        Self {
            faces,
            strength,
            guard,
            guard_scale,
            source,
            grid,
            bank,
            overlap,
            proxy: [
                analysis.proxy_width as usize,
                analysis.proxy_height as usize,
            ],
        }
    }

    pub(super) fn active(&self) -> bool {
        self.strength > 0.
    }

    pub(super) fn owns(&self, index: usize) -> bool {
        self.faces.iter().any(|p| p.index == index)
    }

    pub(super) fn bounds(&self) -> impl Iterator<Item = [f32; 4]> + '_ {
        self.faces.iter().map(|p| p.bounds)
    }

    #[inline]
    fn neighbor_keep(&self, p: &Projection, x: f32, y: f32) -> f32 {
        if !self.overlap.valid(p.index) {
            return self.instance_keep(p, x, y);
        }
        let geometric = self.overlap.keep([x, y], self.source);
        if p.other_slots.is_empty() {
            return geometric;
        }
        geometric.min(self.instance_keep(p, x, y))
    }

    #[inline]
    fn instance_keep(&self, p: &Projection, x: f32, y: f32) -> f32 {
        let Some(bank) = self.bank else { return 1. };
        let [pw, ph] = self.proxy;
        let u = ((x + 0.5) * pw as f32 / self.source[0] - 0.5).clamp(0.0, (pw - 1) as f32);
        let v = ((y + 0.5) * ph as f32 / self.source[1] - 0.5).clamp(0.0, (ph - 1) as f32);
        let (x0, y0) = (u as usize, v as usize);
        let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
        // Interpolate the keep mask, so an adjacent person's edge is not
        // quantized to the coarser analysis proxy's pixel grid.
        let at = |i: usize, j: usize| {
            let cover = p
                .other_slots
                .iter()
                .map(|&s| bank.slot(j * pw + i, s)[LocalToneSemantic::WholePerson as usize])
                .max()
                .unwrap_or(0);
            (255 - cover) as f32 / 255.
        };
        let (tx, ty) = (u - x0 as f32, v - y0 as f32);
        let top = at(x0, y0) * (1. - tx) + at(x1, y0) * tx;
        let bot = at(x0, y1) * (1. - tx) + at(x1, y1) * tx;
        top + (bot - top) * ty
    }

    /// Preserve our soft displacement limit and the source/destination locks
    /// for occluders. The 512² network reads these once at unit strength.
    #[inline]
    fn protected(&self, p: &Projection, x: f32, y: f32, amount: f32) -> (f32, f32) {
        let (mut dx, mut dy) = p.flow.sample_smooth_displacement(x, y, amount);
        let magnitude = dx.hypot(dy);
        if magnitude == 0.0 {
            return (0.0, 0.0);
        }
        let cap = (0.080 * p.face_width).max(3.5);
        let knee = 0.65 * cap;
        if magnitude > knee {
            let span = cap - knee;
            let scale = (knee + span * ((magnitude - knee) / span).tanh()) / magnitude;
            dx *= scale;
            dy *= scale;
        }
        if let Some(g) = self.guard {
            let [sx, sy] = self.guard_scale;
            let u = (x + 0.5) * sx - 0.5;
            let v = (y + 0.5) * sy - 0.5;
            let native = p.flow.width >= 512;
            let dst = if native {
                g.fluency_512_at(u, v)
            } else {
                g.cheek_zone_at(u, v)
            };
            if dst == 0.0 {
                return (0.0, 0.0);
            }
            let src_x = (x + dx * dst + 0.5) * sx - 0.5;
            let src_y = (y + dy * dst + 0.5) * sy - 0.5;
            let src = if native {
                g.fluency_512_src_keep_at(src_x, src_y)
            } else {
                g.cheek_src_keep_at(src_x, src_y)
            };
            dx *= dst * src;
            dy *= dst * src;
        }
        (dx, dy)
    }

    /// Read the native quarter-resolution shift map lazily. Each component's
    /// grid/source conversion cancels the renderer's source/grid conversion,
    /// including when either dimension has a remainder after division by four.
    /// A fused affine lookup at each texel centre avoids a full-size temporary.
    #[inline]
    fn projected(&self, p: &Projection, x: f32, y: f32) -> (f32, f32) {
        if p.flow.width < 512 {
            return self.protected(p, x, y, self.strength);
        }
        let [w, h] = self.grid;
        let step_x = self.source[0] / w;
        let step_y = self.source[1] / h;
        let u = ((x + 0.5) / step_x - 0.5).clamp(0., w - 1.);
        let v = ((y + 0.5) / step_y - 0.5).clamp(0., h - 1.);
        let (x0, y0) = (u.floor(), v.floor());
        let tap = |i: f32, j: f32| {
            let (i, j) = (i.min(w - 1.), j.min(h - 1.));
            let px = (i + 0.5) * step_x - 0.5;
            let py = (j + 0.5) * step_y - 0.5;
            // A fixed protected field keeps the slider linear even beside an
            // occluder. The protection must not migrate with slider position.
            let (dx, dy) = self.protected(p, px, py, 1.);
            if dx == 0. && dy == 0. {
                return (0., 0.);
            }
            let k = self.neighbor_keep(p, px, py) * self.strength;
            // Clamp the displaced texel, then express it as a delta again.
            (
                (dx * k).clamp(-i * step_x, (w - 1. - i) * step_x),
                (dy * k).clamp(-j * step_y, (h - 1. - j) * step_y),
            )
        };
        let mix =
            |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        let top = mix(tap(x0, y0), tap(x0 + 1., y0), u - x0);
        let bot = mix(tap(x0, y0 + 1.), tap(x0 + 1., y0 + 1.), u - x0);
        mix(top, bot, v - y0)
    }

    #[inline]
    pub(super) fn sample(&self, x: f32, y: f32) -> (f32, f32) {
        let mut total = (0., 0.);
        // Pull the earlier map back through the later one on overlap:
        // f(q) + previous(q + f(q)). Disjoint regions remain independent.
        for p in self.faces.iter().rev() {
            let [l, t, r, b] = p.bounds;
            let (u, v) = (x + total.0, y + total.1);
            if u >= l && u <= r && v >= t && v <= b {
                let (dx, dy) = self.projected(p, u, v);
                total.0 += dx;
                total.1 += dy;
            }
        }
        total
    }

    /// Invert q + D(q) = p on the same protected stage used for rendering.
    /// Retain the best round trip near steep occluder boundaries, where a
    /// fixed number of iterations can alternate between two poor candidates.
    pub(super) fn forward(&self, face: &Face) -> Face {
        let mut out = face.clone();
        for point in out
            .landmarks
            .iter_mut()
            .chain(out.landmarks_194.iter_mut().flatten())
        {
            let [x, y] = *point;
            if x < 0. || y < 0. || x > self.source[0] - 1. || y > self.source[1] - 1. {
                continue;
            }
            let mut q = [x, y];
            let mut best = f32::INFINITY;
            for _ in 0..8 {
                let (dx, dy) = self.sample(q[0], q[1]);
                let error = [q[0] + dx - x, q[1] + dy - y];
                let cost = error[0] * error[0] + error[1] * error[1];
                if cost < best {
                    *point = q;
                    best = cost;
                    if cost < 1e-6 {
                        break;
                    }
                    q = [x - dx, y - dy];
                } else {
                    q = [(q[0] + point[0]) * 0.5, (q[1] + point[1]) * 0.5];
                }
            }
        }
        out
    }
}
