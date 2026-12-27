//! Clean30 uses a box prior and independent owner probabilities, without v5 task logits.
use super::{BodyParser, FineSemantic, LocalToneSemantic as Sem, LOCAL_TONE_SEMANTICS, OUTPUT_HW};
use crate::session::SessionRunExt;
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ort::value::{TensorElementType, TensorRef, ValueType};

const H: usize = OUTPUT_HW[0] as usize;
const W: usize = OUTPUT_HW[1] as usize;
const N: usize = H * W;

pub(super) fn validate(session: &ort::session::Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 2,
        "Clean30 requires one input and two outputs"
    );
    for (port, name, channels) in [
        (&session.inputs()[0], "rgb_prior", 4),
        (&session.outputs()[0], "semantic_logits", 30),
        (&session.outputs()[1], "owner", 1),
    ] {
        ensure!(
            port.name() == name
                && matches!(port.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32 && shape.len() == 4 && matches!(shape[0], -1 | 1)
                && shape[1..] == [channels, H as i64, W as i64]),
            "invalid Clean30 {name} contract"
        );
    }
    Ok(())
}

pub struct CleanCrop {
    pub rect: [u32; 4],
    pub origin: [f64; 2],
    pub step: f64,
    pub classes: Vec<u8>,
    pub owner: Vec<f32>,
}

impl BodyParser {
    pub fn is_clean(&self) -> bool {
        self.calibration.is_none()
    }

    pub fn parse_clean_crop(&mut self, img: &RgbImage, bbox: [f32; 4]) -> Result<CleanCrop> {
        ensure!(self.is_clean(), "Clean30 crop requires rgb_prior");
        let [l, t, r, b] = bbox.map(f64::from);
        let (iw, ih) = (img.width() as f64, img.height() as f64);
        ensure!(
            0. <= l && l < r && r <= iw && 0. <= t && t < b && b <= ih,
            "invalid Clean30 prior"
        );
        let step = 1.30 * ((r - l) / W as f64).max((b - t) / H as f64);
        let x0 = (l + r - W as f64 * step) / 2.;
        let y0 = (t + b - H as f64 * step) / 2.;
        let rect = [
            x0.max(0.).floor() as u32,
            y0.max(0.).floor() as u32,
            (x0 + W as f64 * step).min(iw).ceil() as u32,
            (y0 + H as f64 * step).min(ih).ceil() as u32,
        ];
        // OpenCV 5 remaps float coordinates directly, with a constant black border.
        let tap = |v: f64| {
            let q = v as f32 - 0.5;
            (q.floor() as i32, q - q.floor())
        };
        let mut input = vec![0f32; 4 * N];
        for y in 0..H {
            let v = y0 + (y as f64 + 0.5) * step;
            let (iy, dy) = tap(v);
            for x in 0..W {
                let u = x0 + (x as f64 + 0.5) * step;
                let (ix, dx) = tap(u);
                let i = y * W + x;
                let at = |x: i32, y: i32, c: usize| {
                    img.get_pixel_checked(x as u32, y as u32)
                        .map_or(0., |p| f32::from(p[c]))
                };
                for c in 0..3 {
                    let row = |j| {
                        let left = at(ix, j, c);
                        (at(ix + 1, j, c) - left).mul_add(dx, left)
                    };
                    let top = row(iy);
                    let rgb = (row(iy + 1) - top).mul_add(dy, top);
                    input[c * N + i] = rgb.round_ties_even() / 255.;
                }
                input[3 * N + i] = u8::from((l..r).contains(&u) && (t..b).contains(&v)) as f32;
            }
        }
        let value = TensorRef::from_array_view(([1, 4, H, W], input.as_slice()))?;
        self.session.run_shrunk(
            ort::inputs!["rgb_prior" => value],
            |e| anyhow::anyhow!("Clean30 run: {e:?}"),
            |out| {
                let (s, z) = out
                    .get("semantic_logits")
                    .context("missing Clean30 logits")?
                    .try_extract_tensor::<f32>()?;
                let (o, owner) = out
                    .get("owner")
                    .context("missing Clean30 owner")?
                    .try_extract_tensor::<f32>()?;
                ensure!(
                    s[..] == [1, 30, H as i64, W as i64] && o[..] == [1, 1, H as i64, W as i64],
                    "Clean30 output dimensions changed"
                );
                ensure!(
                    z.iter().all(|v| v.is_finite())
                        && owner.iter().all(|v| (0.0..=1.0).contains(v)),
                    "invalid Clean30 output"
                );
                let mut classes = vec![0u8; N];
                for (c, plane) in z.chunks_exact(N).enumerate().skip(1) {
                    for (i, &v) in plane.iter().enumerate() {
                        if v > z[classes[i] as usize * N + i] {
                            classes[i] = c as u8;
                        }
                    }
                }
                Ok(CleanCrop {
                    rect,
                    origin: [x0, y0],
                    step,
                    classes,
                    owner: owner.to_vec(),
                })
            },
        )
    }
}

pub(super) fn winners(crops: &[Option<CleanCrop>], width: u32, pixels: usize) -> Vec<u8> {
    if crops.iter().flatten().count() <= 1 {
        return Vec::new();
    }
    let mut slots = vec![u8::MAX; pixels];
    let mut scores = vec![0f32; pixels];
    for (slot, crop) in crops.iter().enumerate() {
        let Some(c) = crop else { continue };
        let [l, t, r, b] = c.rect;
        for y in t..b {
            for x in l..r {
                let coverage: f32 = c.taps(x, y).into_iter().map(|(_, p)| p).sum();
                let p = (y * width + x) as usize;
                if coverage > scores[p] {
                    slots[p] = slot as u8;
                    scores[p] = coverage;
                }
            }
        }
    }
    slots
}

impl CleanCrop {
    pub fn owned_classes(mut self) -> Vec<u8> {
        for (id, p) in self.classes.iter_mut().zip(self.owner) {
            if p < 0.5 {
                *id = 0;
            }
        }
        self.classes
    }

    // Interpolate accepted coverage at pixel centers, never the numeric class IDs.
    fn taps(&self, x: u32, y: u32) -> [(u8, f32); 4] {
        let axis = |p: u32, origin: f64| {
            let q = (p as f64 + 0.5 - origin) / self.step - 0.5;
            (q.floor() as i32, (q - q.floor()) as f32)
        };
        let (u, tx) = axis(x, self.origin[0]);
        let (v, ty) = axis(y, self.origin[1]);
        let tap = |u: i32, v: i32, weight: f32| {
            if u as usize >= W || v as usize >= H {
                return (0, 0.);
            }
            let i = v as usize * W + u as usize;
            if self.classes[i] == 0 || self.owner[i] < 0.5 {
                return (0, 0.);
            }
            (self.classes[i], self.owner[i] * weight)
        };
        [
            tap(u, v, (1. - tx) * (1. - ty)),
            tap(u + 1, v, tx * (1. - ty)),
            tap(u, v + 1, (1. - tx) * ty),
            tap(u + 1, v + 1, tx * ty),
        ]
    }

    pub(super) fn sample(
        &self,
        x: u32,
        y: u32,
        fine: &mut [f32; FineSemantic::COUNT],
    ) -> [f32; LOCAL_TONE_SEMANTICS] {
        let mut values = [0.; LOCAL_TONE_SEMANTICS];
        let [l, t, r, b] = self.rect;
        if x < l || x >= r || y < t || y >= b {
            return values;
        }
        for (class, p) in self.taps(x, y) {
            values[Sem::WholePerson as usize] += p;
            match class {
                10 | 14..=17 => values[Sem::BodySkin as usize] += p,
                1 | 3 | 5..=9 | 11 | 12 | 18..=21 => values[Sem::Clothes as usize] += p,
                2 => values[Sem::Hair as usize] += p,
                28 => {
                    values[Sem::Lips as usize] += p;
                    values[Sem::Mouth as usize] += p;
                }
                29 => {
                    values[Sem::Teeth as usize] += p;
                    values[Sem::Mouth as usize] += p;
                }
                _ => (),
            }
            match class {
                4 => fine[FineSemantic::EyeGlasses as usize] += p,
                5..=7 => fine[FineSemantic::UpperCloth as usize] += p,
                9 | 12 | 20 => fine[FineSemantic::LowerCloth as usize] += p,
                10 => fine[FineSemantic::Torso as usize] += p,
                18 => fine[FineSemantic::LeftShoe as usize] += p,
                19 => fine[FineSemantic::RightShoe as usize] += p,
                _ => (),
            }
        }
        values
    }
}
