//! Hair Smooth. Decode both tanh heads to bytes before any resampling.
use super::{
    hair_bounds::{hair_bounds, hair_span, protect_occlusion, union},
    resize::resize_u8,
    *,
};
use anyhow::ensure;
use pm_ai::hair_smooth::{infer_in, infer_with_byte_zero_in};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

const M0: usize = 448;
const M1: usize = 384;
const INV: f32 = f32::from_bits(0x3b808081);
const MID_INV: f32 = f32::from_bits(0x3b808080);

// Both heads and all byte resizes must see the original strand direction.
// The native patch is rectangular, unlike the square endpoint crop.
#[derive(Clone, Copy, Default, PartialEq)]
struct Orientation {
    transpose: bool,
    reverse_x: bool,
    reverse_y: bool,
}

impl Orientation {
    fn new((turns, flip_h, flip_v): (u8, bool, bool)) -> Self {
        Self {
            transpose: turns % 2 != 0,
            reverse_x: flip_h ^ matches!(turns, 1 | 2),
            reverse_y: flip_v ^ matches!(turns, 2 | 3),
        }
    }

    fn axes<T>(self, x: T, y: T) -> (T, T) {
        if self.transpose {
            (y, x)
        } else {
            (x, y)
        }
    }

    fn canvas_uv(self, u: f64, v: f64) -> (f64, f64) {
        let (x, y) = self.axes(u, v);
        (
            if self.reverse_x { 1. - x } else { x },
            if self.reverse_y { 1. - y } else { y },
        )
    }

    // Canvas index -> upright index, in the same half-open rectangle.
    fn upright_index(self, i: usize, w: usize, h: usize) -> usize {
        if self == Self::default() {
            return i;
        }
        let (x, y) = (i % w, i / w);
        let x = if self.reverse_x { w - 1 - x } else { x };
        let y = if self.reverse_y { h - 1 - y } else { y };
        if self.transpose {
            x * h + y
        } else {
            y * w + x
        }
    }

    fn upright_rgb(self, rgb: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
        if self == Self::default() {
            return rgb;
        }
        let mut out = vec![0; rgb.len()];
        for (i, p) in rgb.chunks_exact(3).enumerate() {
            let j = 3 * self.upright_index(i, w, h);
            out[j..j + 3].copy_from_slice(p);
        }
        out
    }
}

struct UpsampledBuffers {
    rgba: Vec<u8>,
    guide: Vec<u8>,
    detail: Vec<u8>,
}

struct Patch {
    rect: [u32; 4],
    src: Vec<u8>,
    rgba: Vec<u8>,
    guide: Vec<u8>,
    detail: Vec<u8>,
    detail_zero: f32,
    support: Vec<u8>,
    upsampled: Option<UpsampledBuffers>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct HairSmooth {
    patches: Vec<Patch>,
    full: (u32, u32),
    orientation: Orientation,
    applied: Option<f32>,
}

fn rgbg(rgb: &[u8], guide: &[u8]) -> Vec<f32> {
    let mut input = vec![0.; 4 * guide.len()];
    for (c, plane) in input.chunks_exact_mut(guide.len()).enumerate() {
        for (i, value) in plane.iter_mut().enumerate() {
            let byte = if c == 3 { guide[i] } else { rgb[3 * i + c] };
            *value = (byte as f32 - 127.5) * (2. / 255.);
        }
    }
    input
}

fn decode(v: f32) -> u8 {
    ((v + 1.) * 127.5).round_ties_even() as u8
}

// Keep the soft guide and contour crop separate from the final write mask.
// A detached foreground object such as a microphone may be labeled as hair.
fn protect_detached(guide: &[u8], owned: &mut [u8], w: usize, h: usize, [l, t, r, b]: [usize; 4]) {
    let mut seen = vec![false; w * h];
    let mut components = Vec::new();
    let mut pixels = Vec::new();
    let mut stack = Vec::new();
    for i in 0..guide.len() {
        if seen[i] || guide[i] <= 50 {
            continue;
        }
        let start = pixels.len();
        let mut linked = 0;
        stack.push(i);
        seen[i] = true;
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            pixels.push(p);
            let height = b - t;
            if (l..r).contains(&x)
                && (t.saturating_sub(height / 4)..t + 3 * height / 4).contains(&y)
            {
                linked += 1;
            }
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for k in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let q = j * w + k;
                    if !seen[q] && guide[q] > 50 {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
        }
        let count = pixels.len() - start;
        components.push((start..pixels.len(), linked >= count.min(60)));
    }
    let anchored = components
        .iter()
        .any(|(ids, linked)| *linked && ids.len() >= 2000);
    if anchored {
        for (ids, linked) in components {
            if !linked {
                for &p in &pixels[ids] {
                    owned[p] = 0;
                }
            }
        }
    }
}

impl HairSmooth {
    pub(in crate::retouch) fn detect(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let a = &ctx.analysis;
        let (gw, gh) = (a.proxy_width as usize, a.proxy_height as usize);
        let bank = a.bank().context("Hair Smooth requires person analysis")?;
        let orientation = Orientation::new(ctx.crop_orientation);
        // Mapping a native-scale rotated crop back to the proxy one pixel
        // at a time can shift the guide after rounding origin and extent.
        let direct = ctx.geometry.is_identity()
            || (!ctx.warp_active
                && orientation.axes(full.0, full.1) == (a.source_width, a.source_height)
                && [(0., 0.), (1., 0.), (0., 1.)].into_iter().all(|(u, v)| {
                    let (x, y) = orientation.canvas_uv(u, v);
                    ctx.geometry.output_to_source_boundary([x, y])
                        == [
                            u * f64::from(a.source_width),
                            v * f64::from(a.source_height),
                        ]
                }));
        let mut patches = Vec::new();
        for slot in 0..ctx.slot_count() {
            let id = ctx.slot_faces[slot];
            if !ctx.face_selected(id) {
                continue;
            }
            cancel.check()?;
            let mut mask = vec![0; gw * gh];
            let mut owned = vec![0; gw * gh];
            for (p, g) in mask.iter_mut().enumerate() {
                let px = ctx.slot_pixel(p, slot);
                *g = px[Sem::Hair as usize] & px[Sem::WholePerson as usize];
                if *g >= 204
                    && px[Sem::AllSkin as usize] < 128
                    && px[Sem::Clothes as usize] < 128
                    && !a
                        .hat_mask
                        .as_ref()
                        .is_some_and(|hat| hat.get(p).is_some_and(|&v| v >= 128))
                {
                    owned[p] = 255;
                }
            }
            if !owned.contains(&255) {
                continue;
            }
            let (sx, sy) = (
                gw as f32 / a.source_width as f32,
                gh as f32 / a.source_height as f32,
            );
            let face = a
                .context
                .faces
                .get(id as usize)
                .filter(|_| {
                    ctx.slot_faces[..ctx.slot_count()]
                        .iter()
                        .filter(|&&v| v == id)
                        .count()
                        == 1
                })
                .map(|face| {
                    let [x, y, r, b] = face.bbox;
                    let (l, t) = ((x * sx) as usize, (y * sy) as usize);
                    [
                        l,
                        t,
                        l + ((r - x) * sx) as usize,
                        t + ((b - y) * sy) as usize,
                    ]
                });
            let Some(hair) = hair_bounds(&mask, gw, gh) else {
                continue;
            };
            if let Some(f) = face {
                protect_detached(&mask, &mut owned, gw, gh, f);
                protect_occlusion(bank, &mut owned, gw, f);
            }
            let [l, t, r, b] = face.map_or(hair, |f| union(hair, f));
            let pad = ((r - l) as f32 * 0.2) as usize;
            let Some((x, nw, l, mw)) = hair_span(l, r, pad, gw, a.source_width) else {
                continue;
            };
            let Some((y, nh, t, mh)) = hair_span(t, b, pad, gh, a.source_height) else {
                continue;
            };
            let native = [x as u32, y as u32, (x + nw) as u32, (y + nh) as u32];
            let Some(norm) = ctx.geometry.project_source_rect(native.map(f64::from))? else {
                continue;
            };
            let rect = std::array::from_fn(|i| {
                let n = if i % 2 == 0 { full.0 } else { full.1 };
                (norm[i] * n as f64).round().clamp(0., n as f64) as u32
            });
            let [x, y, x1, y1] = rect;
            let (cw, ch) = (x1.saturating_sub(x) as usize, y1.saturating_sub(y) as usize);
            let (w, h) = orientation.axes(cw, ch);
            if w < 3 || h < 3 {
                continue;
            }
            let crop = |data: &[u8]| {
                let mut out = vec![0; mw * mh];
                for (j, row) in out.chunks_exact_mut(mw).enumerate() {
                    if direct {
                        let offset = (t + j) * gw + l;
                        row.copy_from_slice(&data[offset..offset + mw]);
                    } else {
                        for (i, v) in row.iter_mut().enumerate() {
                            let (u, z) = orientation.canvas_uv(
                                (i as f64 + 0.5) / mw as f64,
                                (j as f64 + 0.5) / mh as f64,
                            );
                            let src = ctx.geometry.output_to_source_boundary([
                                (x as f64 + u * cw as f64) / full.0 as f64,
                                (y as f64 + z * ch as f64) / full.1 as f64,
                            ]);
                            *v = data[((src[1] * sy as f64) as usize).min(gh - 1) * gw
                                + ((src[0] * sx as f64) as usize).min(gw - 1)];
                        }
                    }
                }
                out
            };
            let guide = resize_u8::<1>(&crop(&mask), mw, mh, M0, M0);
            // Reserve two proxy pixels for bilinear mask edges and preview area footprints.
            let protected = crate::masks::hlf::erode_rect_5x5(&crop(&owned), mw, mh);
            let support = resize_u8::<1>(&protected, mw, mh, w, h);
            if !support.contains(&255) {
                continue;
            }
            let src = fetch(rect)?;
            ensure!(src.len() == w * h * 3, "invalid native Hair Smooth crop");
            let src = orientation.upright_rgb(src, cw, ch);
            let mut mid = if w > 2 * M0 || h > 2 * M0 {
                resize_u8::<3>(&resize_u8::<3>(&src, w, h, 672, 672), 672, 672, M0, M0)
            } else {
                resize_u8::<3>(&src, w, h, M0, M0)
            };
            let head = infer_in(dir, 0, &rgbg(&mid, &guide))?;
            let mut rgba = vec![0; 4 * M0 * M0];
            for (i, pixel) in rgba.chunks_exact_mut(4).enumerate() {
                for c in 0..4 {
                    pixel[c] = decode(head[c * M0 * M0 + i]);
                }
                let alpha = pixel[3] as f32 * MID_INV;
                for c in 0..3 {
                    let v = mid[3 * i + c] as f32;
                    mid[3 * i + c] =
                        (v + (pixel[c] as f32 * alpha - v * alpha)).round_ties_even() as u8;
                }
            }
            cancel.check()?;
            let input = rgbg(
                &resize_u8::<3>(&mid, M0, M0, M1, M1),
                &resize_u8::<1>(&guide, M0, M0, M1, M1),
            );
            let (raw, detail_zero) = infer_with_byte_zero_in(dir, 1, &input)?;
            let detail = raw[..M1 * M1]
                .iter()
                .map(|&v| {
                    if detail_zero == 127.5 {
                        decode(v)
                    } else {
                        (v * 127.5 + detail_zero).round_ties_even() as u8
                    }
                })
                .collect();
            pm_ai::portrait_trace::event(
                "hair_smooth_heads",
                || serde_json::json!({"slot":slot,"rect":rect,"full":full,"m0":[4,M0,M0],"m1":[2,M1,M1]}),
            );
            patches.push(Patch {
                rect,
                src,
                rgba,
                guide,
                detail,
                detail_zero,
                support,
                upsampled: None,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            patches,
            full,
            orientation,
            applied: None,
        })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.patches
            .iter()
            .map(|p| {
                let up = p
                    .upsampled
                    .as_ref()
                    .map_or(0, |u| u.rgba.len() + u.guide.len() + u.detail.len());
                (p.src.len()
                    + p.rgba.len()
                    + p.guide.len()
                    + p.detail.len()
                    + p.support.len()
                    + up
                    + 2 * p.delta.len()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!((0.0..=100.).contains(&degree), "invalid Hair Smooth degree");
        if self.applied == Some(degree) {
            return Ok(());
        }
        self.applied = None;
        let strength = degree / 100.;
        let orientation = self.orientation;
        for p in &mut self.patches {
            cancel.check()?;
            let [l, t, r, b] = p.rect;
            let (cw, ch) = ((r - l) as usize, (b - t) as usize);
            let (w, h) = orientation.axes(cw, ch);
            let up = p.upsampled.get_or_insert_with(|| UpsampledBuffers {
                rgba: resize_u8::<4>(&p.rgba, M0, M0, w, h),
                guide: resize_u8::<1>(&p.guide, M0, M0, w, h),
                detail: resize_u8::<1>(&p.detail, M1, M1, w, h),
            });
            let rgba = up.rgba.as_slice();
            let g = up.guide.as_slice();
            let d = up.detail.as_slice();
            p.delta.resize(p.src.len(), 0);
            p.delta
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(canvas, out)| {
                    let i = orientation.upright_index(canvas, cw, ch);
                    if p.support[i] != 255 || g[i] == 0 || strength == 0. {
                        out.fill(0);
                        return;
                    }
                    let m = g[i] as f32 * INV;
                    // The single Smooth slider controls S. RemoveFrizzy defaults to F=1.
                    let alpha = rgba[4 * i + 3] as f32 * INV * m;
                    let detail = (d[i] as f32 - p.detail_zero) * 4. * (m * strength * 0.8);
                    for c in 0..3 {
                        let before = p.src[3 * i + c];
                        let base = before as f32 * (1. - alpha) + rgba[4 * i + c] as f32 * alpha;
                        out[c] = (base + detail).round_ties_even() as u8 as i16 - before as i16;
                    }
                });
        }
        self.applied = Some(degree);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing Hair Smooth material");
        super::project_native(
            self.full,
            self.patches.iter().map(|p| (p.rect, p.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }
    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }
    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing Hair Smooth material");
        super::project_native_rgb_f32(
            self.full,
            self.patches.iter().map(|p| (p.rect, p.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
