//! Opt-in, full-frame SXB diagnostics. Only accepts source-bound reviewed front-face inputs.
use super::dsp::bilinear;
use crate::*;
use anyhow::ensure;
use pm_ai::retouch_endpoint::sxb::{Heads, Model, Role};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const BASE: [usize; 2] = [768, 512];
const HD: [usize; 2] = [1152, 768];
const SHADOW: [usize; 2] = [576, 384];
type Rgb = [f32; 3];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    path: PathBuf,
    sha256: String,
}

impl Asset {
    fn model(&self, dir: &Path, role: Role) -> Result<Model> {
        Model::load(role, &dir.join(&self.path), &self.sha256)
    }

    fn plane(&self, dir: &Path, len: usize) -> Result<Vec<u8>> {
        let bytes = std::fs::read(dir.join(&self.path))?;
        ensure!(
            bytes.len() == len && format!("{:x}", Sha256::digest(&bytes)) == self.sha256,
            "invalid SXB protection plane {}",
            self.path.display()
        );
        Ok(bytes)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    Base,
    Full,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    stage: Stage,
    source_sha256: String,
    size: [u32; 2],
    base: Asset,
    hd: Option<Asset>,
    shadow: Option<Asset>,
    faces: Vec<Face>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Face {
    geometry: Geometry,
    // Native, row-major ROI planes, already aligned with the oriented SDK source.
    allow: Asset,
    protected: Asset,
    fp14: Option<Asset>,
}

#[derive(Deserialize)]
struct Geometry {
    age_estimate: f32,
    q: f32,
    flip: bool,
    roi: [u32; 4],
    affine: [[f64; 3]; 2],
    ear_bounds: [usize; 2],
}

impl Session {
    /// For the local `render` example only. Does not redirect ordinary model pins or viewports.
    pub fn select_sxb_candidate_for_preview_and_export(&mut self, path: PathBuf) -> Result<()> {
        ensure!(
            path.is_file(),
            "missing SXB candidate manifest {}",
            path.display()
        );
        self.sxb_candidate = Some(path);
        Ok(())
    }

    pub(crate) fn render_sxb_candidate(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
    ) -> Result<Frame> {
        let p = &recipe.params;
        let mut isolated = Recipe {
            version: recipe.version,
            ..Recipe::default()
        };
        isolated.params.retouch_double_chin = p.retouch_double_chin;
        isolated.params.retouch_double_chin_fold = p.retouch_double_chin_fold;
        isolated.params.retouch_double_chin_shadow = p.retouch_double_chin_shadow;
        ensure!(
            serde_json::to_value(&isolated)? == serde_json::to_value(recipe)?,
            "SXB candidate requires an isolated SXB recipe"
        );
        let values = [p.retouch_double_chin, p.retouch_double_chin_fold, p.retouch_double_chin_shadow];
        ensure!(
            values.iter().all(|v| (0.0..=100.0).contains(v)),
            "invalid SXB control"
        );
        let [m, d, y] = values.map(|v| v / 100.0);
        let (r, s) = (m * d, m * y);
        let native = super::native_params(params, self.config.retouch_models_dir.as_deref());
        let hp = backend_params(self, &native);
        let mut frame = run_with_renderer_retry(self, &hp, |engine| {
            let (w, h) = engine.output_size(&hp)?;
            if pm_render_contract::RenderExtent::preview(w, h).is_ok() {
                super::render_full_base(engine, &hp)
            } else {
                pm_render_contract::RenderExtent::source(w, h)?;
                super::render::render_base_region(engine, 0, 0, w, h, &hp)
            }
        })?;
        if r == 0.0 && s == 0.0 {
            return Ok(frame);
        }
        let path = self
            .sxb_candidate
            .as_ref()
            .context("missing SXB manifest")?;
        let dir = path.parent().context("invalid SXB manifest path")?;
        let spec: Candidate = serde_json::from_slice(&std::fs::read(path)?)?;
        let sha = self
            .doc
            .source_sha256
            .context("missing SXB source identity")?;
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("SXB candidate requires source analysis")?;
        ensure!(
            spec.source_sha256 == format!("{:x}", sha2::digest::Output::<Sha256>::from(sha))
                && spec.size == [frame.width, frame.height]
                && spec.size == [analysis.source_width, analysis.source_height],
            "SXB candidate source or oriented geometry mismatch"
        );
        let detected = analysis.context.faces.len();
        ensure!(
            spec.faces.len() == 1 && detected == 1,
            "SXB diagnostic requires one reviewed face and one SDK face, got {} and {detected}",
            spec.faces.len()
        );
        let full = matches!(spec.stage, Stage::Full);
        ensure!(
            full || s == 0.0,
            "base-only SXB diagnostic cannot apply shadow"
        );
        self.cancel.check()?;
        // An analysis restored from cache does not bind the renderer to CUDA.
        let engine = self.engine.as_ref().context("missing SXB renderer")?;
        pm_ai::session::configure_render_device(engine.backend_identity())?;
        let patch = spec.faces[0].prepare(&frame, dir, &spec, full, s)?;
        eprintln!(
            "[sxb] source={} faces=1 r={r} s={s} full={full}",
            spec.source_sha256
        );
        for pass in [0, 1] {
            if (pass == 0 && r == 0.0) || (pass == 1 && s == 0.0) {
                continue;
            }
            for &(offset, a, b, c, allow) in &patch {
                for k in 0..3 {
                    let delta = if pass == 0 {
                        r * a[k]
                    } else {
                        (s / 0.3).min(1.0) * b[k] + s * c[k]
                    };
                    let encoded = (80.0 + delta).round_ties_even().clamp(0.0, 255.0) as i32;
                    let alpha = allow as i32;
                    let diff = (encoded * alpha + (255 - alpha) * 80) / 255 - 80;
                    let pixel = &mut frame.rgba[offset + k];
                    *pixel = (*pixel as i32 + diff).clamp(0, 255) as u8;
                }
            }
        }
        Ok(frame)
    }
}

fn byte(x: f32) -> u8 {
    x.round_ties_even().clamp(0.0, 255.0) as u8
}

fn resize<const C: usize>(
    src: &[[f32; C]],
    [w, h]: [usize; 2],
    [dw, dh]: [usize; 2],
) -> Vec<[f32; C]> {
    (0..dw * dh)
        .map(|i| {
            let x = (i % dw) as f64 + 0.5;
            let y = (i / dw) as f64 + 0.5;
            std::array::from_fn(|k| {
                bilinear(
                    x * w as f64 / dw as f64 - 0.5,
                    y * h as f64 / dh as f64 - 0.5,
                    w,
                    h,
                    |x, y| src[y * w + x][k],
                )
            })
        })
        .collect()
}

// Keep the original soft values in the largest 8-connected component only.
fn keep_largest(m: &mut [f32]) {
    let [w, h] = BASE;
    let mut active: Vec<_> = m.iter().map(|&x| byte(255.0 * x) > 8).collect();
    let mut best = Vec::new();
    let mut queue = Vec::new();
    for start in 0..m.len() {
        if !active[start] {
            continue;
        }
        active[start] = false;
        queue.clear();
        queue.push(start);
        let mut pos = 0;
        while pos < queue.len() {
            let (x, y) = (queue[pos] % w, queue[pos] / w);
            pos += 1;
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if std::mem::take(&mut active[j * w + i]) {
                        queue.push(j * w + i);
                    }
                }
            }
        }
        if queue.len() > best.len() {
            std::mem::swap(&mut best, &mut queue);
        }
    }
    for index in best {
        active[index] = true;
    }
    for (x, keep) in m.iter_mut().zip(active) {
        if !keep {
            *x = 0.0;
        }
    }
}

fn split(
    heads: Heads,
    input: &[[u8; 3]],
    base: bool,
) -> Result<([Vec<f32>; 2], Vec<Rgb>, Vec<Rgb>)> {
    let mut masks = heads.masks.context("missing SXB crease masks")?;
    if base {
        keep_largest(&mut masks[0]);
    }
    let branch = |mask: &[f32]| {
        heads
            .rgb
            .iter()
            .zip(input)
            .zip(mask)
            .map(|((p, i), m)| std::array::from_fn(|k| (p[k] - i[k] as f32) * m))
            .collect::<Vec<Rgb>>()
    };
    let (a, b) = (branch(&masks[0]), branch(&masks[1]));
    Ok((masks, a, b))
}

fn clean(src: &[[u8; 3]], a: &[Rgb], b: &[Rgb]) -> Vec<[u8; 3]> {
    src.iter()
        .zip(a)
        .zip(b)
        .map(|((p, a), b)| std::array::from_fn(|k| byte(p[k] as f32 + a[k] + b[k])))
        .collect()
}

fn components(
    dir: &Path,
    spec: &Candidate,
    canvas: Vec<Rgb>,
    hd: bool,
    shadow: bool,
) -> Result<[Vec<Rgb>; 3]> {
    let hi: Vec<_> = canvas.iter().map(|p| p.map(byte)).collect();
    let lo: Vec<_> = resize(&canvas, HD, BASE)
        .into_iter()
        .map(|p| p.map(byte))
        .collect();
    let base = spec.base.model(dir, Role::Base)?.infer(&lo, None)?;
    let (masks, a, b) = split(base, &lo, true)?;
    let mut net = clean(&lo, &a, &b);
    let (mut a, mut b) = (resize(&a, BASE, HD), resize(&b, BASE, HD));
    if hd {
        let input = clean(&hi, &a, &b);
        let up = masks.map(|m| resize(m.as_chunks::<1>().0, BASE, HD).into_flattened());
        let heads = spec
            .hd
            .as_ref()
            .context("missing required SXB HD graph")?
            .model(dir, Role::Hd)?
            .infer(&input, Some(up))?;
        let (_, da, db) = split(heads, &input, false)?;
        let mut incr = da;
        for i in 0..incr.len() {
            for k in 0..3 {
                a[i][k] += incr[i][k];
                b[i][k] += db[i][k];
                incr[i][k] += db[i][k];
            }
        }
        for (p, d) in net.iter_mut().zip(resize(&incr, HD, BASE)) {
            for k in 0..3 {
                p[k] = byte(p[k] as f32 + d[k]);
            }
        }
    }
    let c = if shadow {
        let pixels: Vec<_> = net.into_iter().map(|p| p.map(f32::from)).collect();
        let input: Vec<_> = resize(&pixels, BASE, SHADOW)
            .into_iter()
            .map(|p| p.map(byte))
            .collect();
        let raw = spec
            .shadow
            .as_ref()
            .context("missing SXB clean shadow graph")?
            .model(dir, Role::Shadow)?
            .infer(&input, None)?;
        let mut c = resize(&raw.rgb, SHADOW, HD);
        for p in &mut c {
            for v in p {
                *v *= 1.44;
            }
        }
        c
    } else {
        vec![[0.0; 3]; a.len()]
    };
    ensure!(
        a.iter()
            .chain(&b)
            .chain(&c)
            .flatten()
            .all(|v| v.is_finite()),
        "non-finite SXB component"
    );
    Ok([a, b, c])
}

// Hold native pixel offsets and each unscaled component through the two ordered writes.
type Patch = Vec<(usize, Rgb, Rgb, Rgb, u8)>;

impl Face {
    fn prepare(
        &self,
        frame: &Frame,
        dir: &Path,
        spec: &Candidate,
        full: bool,
        s: f32,
    ) -> Result<Patch> {
        let shadow = s > 0.0;
        let g = &self.geometry;
        ensure!(
            g.age_estimate.is_finite() && g.age_estimate >= 3.0,
            "missing or unsupported child route"
        );
        ensure!(
            !g.flip && f64::from(g.q) >= 0.33 && g.q <= 3.0,
            "unsupported profile route"
        );
        let [x, y, w, h] = g.roi;
        ensure!(
            w > 0
                && h > 0
                && w <= frame.width
                && h <= frame.height
                && x <= frame.width - w
                && y <= frame.height - h,
            "invalid SXB ROI"
        );
        let [l, r] = g.ear_bounds;
        ensure!(l <= 192 && (1344..=1536).contains(&r), "invalid ear crop");
        let [[a, b, c], [d, e, f]] = g.affine;
        let det = a * e - b * d;
        ensure!(
            g.affine.iter().flatten().all(|v| v.is_finite()) && det.is_finite() && det > 0.0,
            "invalid SXB affine"
        );
        let area = w as usize * h as usize;
        let allow = self.allow.plane(dir, area)?;
        let deny = self.protected.plane(dir, area)?;
        let fp14 = if shadow {
            Some(
                self.fp14
                    .as_ref()
                    .context("missing SXB FP14 plane")?
                    .plane(dir, area)?,
            )
        } else {
            None
        };
        let width = r - l;
        let native =
            |u: usize, v: usize| 4 * ((y as usize + v) * frame.width as usize + x as usize + u);
        let mut crop = Vec::with_capacity(width * 768);
        for j in 768..1536 {
            for i in l..r {
                let (u, v) = (i as f64 - c, j as f64 - f);
                let (sx, sy) = ((e * u - b * v) / det, (a * v - d * u) / det);
                let p = if sx >= 0.0 && sx < w as f64 && sy >= 0.0 && sy < h as f64 {
                    std::array::from_fn(|k| {
                        byte(bilinear(sx, sy, w as usize, h as usize, |x, y| {
                            frame.rgba[native(x, y) + k] as f32
                        })) as f32
                    })
                } else {
                    [0.0; 3]
                };
                crop.push(p);
            }
        }
        let hd = full
            && spec.faces.len() < 4
            && f64::from(w.max(h) as f32 / frame.width.min(frame.height) as f32) >= 0.30;
        let canvas = resize(&crop, [width, 768], HD)
            .into_iter()
            .map(|p| p.map(|v| byte(v) as f32))
            .collect();
        let [a_grid, b_grid, c_grid] = components(dir, spec, canvas, hd, shadow)?.map(|grid| {
            let mut dense = resize(&grid, HD, [width, 768]);
            for p in &mut dense {
                for v in p {
                    let q = (*v + 80.5).trunc().clamp(0.0, 255.0) - 80.0;
                    *v = if q.abs() == 1.0 { 0.0 } else { q };
                }
            }
            dense
        });
        let mut patch = Vec::new();
        let mut occluded = 0;
        let mut touched = 0;
        for i in 0..area {
            let (u, v) = (i % w as usize, i / w as usize);
            let (sx, sy) = (
                a * u as f64 + b * v as f64 + c - l as f64,
                d * u as f64 + e * v as f64 + f - 768.0,
            );
            if sx < 0.0 || sx >= width as f64 || sy < 0.0 || sy >= 768.0 {
                continue;
            }
            let sample = |grid: &[Rgb]| -> Rgb {
                std::array::from_fn(|k| {
                    bilinear(sx, sy, width, 768, |x, y| grid[y * width + x][k]).round_ties_even()
                })
            };
            let (aa, bb, cc) = (sample(&a_grid), sample(&b_grid), sample(&c_grid));
            if let Some(mask) = &fp14 {
                if (0..3).any(|k| ((s / 0.3).min(1.0) * bb[k] + s * cc[k]).round_ties_even() != 0.0)
                {
                    touched += 1;
                    if mask[i] >= 101 {
                        occluded += 1;
                    }
                }
            }
            let off = native(u, v);
            if allow[i] != 0
                && deny[i] == 0
                && frame.rgba[off + 3] == 255
                && (aa != [0.0; 3] || bb != [0.0; 3] || cc != [0.0; 3])
            {
                patch.push((off, aa, bb, cc, allow[i]));
            }
        }
        if touched > 0 && occluded * 2 >= touched {
            for (_, _, b, c, _) in &mut patch {
                *b = [0.0; 3];
                *c = [0.0; 3];
            }
        }
        eprintln!(
            "[sxb] roi={:?} hd={hd} pixels={} fp14={occluded}/{touched}",
            g.roi,
            patch.len()
        );
        Ok(patch)
    }
}
