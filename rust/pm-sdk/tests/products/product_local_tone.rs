//! Render the adjustment banks written by pm-desktop/src/masks/{adjustments,pro_grading}.rs.
//! The two halves have identical colours and detail. Only the left is selected.
use crate::qa;

use anyhow::{ensure, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::{point_color::PointColor, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL};
use pm_render_contract::{
    CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry, CustomMaskOperation,
    LOCAL_ADJUSTMENT_AI_RECORDS as ROW, LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS,
};
use pm_sdk::{
    ExportOptions, LocalBlendMode, LocalPointColor, LocalProGradingRecord, PreviewOptions, Recipe,
    Session,
};
use serde_json::json;
use std::path::Path;

const KEY: u8 = ROW as u8;
const TILE: u32 = 24;
const W: u32 = TILE * 18;
const H: u32 = TILE * 5;
const OUTSIDE: u32 = (W * 54).div_ceil(100); // Fully outside the linear gradient.
type Patch = (u32, u32);
type RgbMean = [f32; 3];

// Same display sRGB targets as the six quick-add swatches.
const SWATCHES: [(&str, &str, RgbMean); 6] = [
    ("sky", "天空蓝", [0.34, 0.62, 0.90]),
    ("foliage", "绿植", [0.28, 0.62, 0.30]),
    ("skin", "暖肤", [0.85, 0.66, 0.56]),
    ("red", "红调", [0.80, 0.25, 0.26]),
    ("gold", "金黄", [0.88, 0.72, 0.28]),
    ("cyan", "冷青", [0.24, 0.64, 0.68]),
];

fn chart() -> RgbImage {
    let sky = LocalPointColor::from_srgb(SWATCHES[0].2);
    let offsets = [
        (0., 0., 0.),
        (0., 0., 0.28),
        (0., -0.046, 0.),
        (-0.11, 0., 0.),
    ]
    .map(|(l, c, h)| {
        PointColor::oklab_lch_to_srgb8(sky.lum + l, sky.chroma + c, sky.hue.to_radians() + h)
    });
    RgbImage::from_fn(W, H, |x, y| {
        let x = x % (W / 2);
        let col = (x / TILE) as usize;
        let sign = |period| {
            if (x / period + y / period) % 2 == 0 {
                -1i16
            } else {
                1
            }
        };
        let noise = ((x * 73 + y * 151 + x * y * 13) % 33) as i16 - 16;
        let weave = sign(3) * 24;
        let grey = 128 + sign(1) * 15;
        Rgb(match (y / TILE, col) {
            (_, 8) => [128; 3],
            (0, _) => [[16, 48, 80, 112, 140, 170, 204, 234][col]; 3],
            // Moderately saturated patches near the eight display HSL sector centres.
            (1, _) => [
                [174, 84, 84],
                [174, 129, 84],
                [174, 166, 84],
                [122, 174, 84],
                [84, 174, 144],
                [84, 99, 174],
                [137, 84, 174],
                [174, 84, 129],
            ][col],
            (2, 0..6) => SWATCHES[col].2.map(|v| (255. * v).round() as u8),
            (3, 0..4) => offsets[col],
            (4, 0) => [(128 + sign(4) * 18) as u8; 3],
            (4, 1) => [(128 + sign(2) * 4) as u8; 3],
            (4, 2) => [(128 + noise) as u8; 3],
            (4, 3) => [(128 + noise) as u8, 128, (128 - noise) as u8],
            (4, 4) => [(grey + weave) as u8, grey as u8, (grey - weave) as u8],
            (4, 5) => [grey as u8; 3],
            _ => [128; 3],
        })
    })
}

// Use a patch interior to avoid boundaries and the unselected transition strip.
fn pixels((col, row): Patch) -> impl Iterator<Item = Patch> {
    (6..18).flat_map(move |y| (6..18).map(move |x| (col * TILE + x, row * TILE + y)))
}
fn mean(frame: &RgbaImage, patch: Patch) -> RgbMean {
    let mut sum = [0.; 3];
    for xy in pixels(patch) {
        for c in 0..3 {
            sum[c] += frame[xy][c] as f32;
        }
    }
    sum.map(|v| v / 144.)
}
fn luma([r, g, b]: RgbMean) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}
fn chroma([r, g, b]: RgbMean) -> f32 {
    r.max(g).max(b) - r.min(g).min(b)
}
fn hue([r, g, b]: RgbMean) -> f32 {
    let d = chroma([r, g, b]).max(1e-6);
    let sector = if r >= g && r >= b {
        (g - b) / d
    } else if g >= b {
        2. + (b - r) / d
    } else {
        4. + (r - g) / d
    };
    sector * 60.
}
fn angle(v: f32) -> f32 {
    (v + 180.).rem_euclid(360.) - 180.
}
fn lch(rgb: RgbMean) -> LocalPointColor {
    LocalPointColor::from_srgb(rgb.map(|v| v / 255.))
}
fn deviation(frame: &RgbaImage, col: u32, color: bool) -> f32 {
    let mean = mean(frame, (col, 4));
    let signal = |p: RgbMean| if color { p[0] - p[2] } else { luma(p) };
    let variance = pixels((col, 4))
        .map(|xy| {
            let rgb = std::array::from_fn(|c| frame[xy][c] as f32);
            (signal(rgb) - signal(mean)).powi(2)
        })
        .sum::<f32>()
        / 144.;
    variance.sqrt()
}
fn peak(a: &RgbaImage, b: &RgbaImage, coords: impl Iterator<Item = Patch>) -> u8 {
    coords
        .flat_map(|xy| (0..4).map(move |c| a[xy][c].abs_diff(b[xy][c])))
        .max()
        .unwrap()
}

struct Chart<'a> {
    out: &'a Path,
    session: Session,
    base: RgbaImage,
}

impl Chart<'_> {
    fn renders<const N: usize>(
        &mut self,
        id: &str,
        name: &str,
        levels: [f32; N],
        edit: impl Fn(&mut Recipe, f32),
    ) -> Result<[RgbaImage; N]> {
        let mut frames = Vec::new();
        let mut outside = Vec::new();
        let mut alpha = 0;
        for value in levels {
            let mut recipe = Recipe::default();
            edit(&mut recipe, value);
            let frame = qa::preview(&mut self.session, &recipe, W)?;
            ensure!(
                frame.dimensions() == (W, H),
                "unexpected local preview size"
            );
            outside.push(peak(
                &self.base,
                &frame,
                (0..H).flat_map(|y| (OUTSIDE..W).map(move |x| (x, y))),
            ));
            alpha += frame
                .pixels()
                .zip(self.base.pixels())
                .filter(|(a, b)| a[3] != b[3])
                .count();
            frames.push(frame);
        }
        let strong = frames.last().unwrap();
        strong.save(self.out.join(format!("{id}.png")))?;
        RgbImage::from_fn(W, H, |x, y| {
            Rgb(std::array::from_fn(|c| {
                self.base[(x, y)][c]
                    .abs_diff(strong[(x, y)][c])
                    .saturating_mul(8)
            }))
        })
        .save(self.out.join(format!("{id}_diff8.png")))?;
        qa::record(
            self.out,
            &format!("local_tone.{id}.protection"),
            &format!("局部{name} · 蒙版外和透明度"),
            outside.iter().all(|&p| p == 0) && alpha == 0,
            json!({"levels":levels.as_slice(),"outside_x_min":OUTSIDE,"outside_max_u8":outside,
                   "alpha_changed_pixels":alpha,"diff8":format!("{id}_diff8.png")}),
        )?;
        Ok(frames.try_into().unwrap())
    }

    // Each response is defined with increasing slider direction positive.
    fn signed(&self, id: &str, name: &str, responses: [f32; 3], min: f32) -> Result<()> {
        let [negative, mid, strong] = responses;
        qa::record(
            self.out,
            &format!("local_tone.{id}.response"),
            &format!("局部{name} · 方向和强度"),
            negative <= -min && mid > 0. && strong >= min && strong - mid >= min * 0.1,
            json!({"delta":responses,"min_endpoint":min,"min_positive_step":min*0.1,
                "image":format!("{id}.png")}),
        )
    }
    fn excluded(&self, id: &str, name: &str, frames: &[RgbaImage], patch: Patch) -> Result<()> {
        let changes: Vec<_> = frames
            .iter()
            .map(|frame| peak(&self.base, frame, pixels(patch)))
            .collect();
        qa::record(
            self.out,
            &format!("local_tone.{id}.other_color"),
            &format!("局部{name} · 非目标色"),
            changes.iter().all(|&d| d <= 1),
            json!({"patch":patch,"peak_u8":changes,"max_allowed_u8":1}),
        )
    }
    fn reset(&mut self, id: &str, name: &str) -> Result<()> {
        let reset = qa::preview(&mut self.session, &Recipe::default(), W)?;
        let changed = self
            .base
            .pixels()
            .zip(reset.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            self.out,
            &format!("local_tone.{id}.reset"),
            &format!("重置局部{name}"),
            reset == self.base,
            json!({"changed_pixels":changed,"size":reset.dimensions()}),
        )
    }
    fn tone(&mut self) -> Result<()> {
        let controls = [
            ("exposure", "曝光", 12.),
            ("contrast", "对比度", 8.),
            ("brightness", "亮度", 15.),
            ("highlights", "高光", 5.),
            ("shadows", "阴影", 3.),
            ("whites", "白场", 5.),
            ("blacks", "黑场", 3.),
            ("texture", "纹理", 1.),
            ("clarity", "清晰度", 1.),
            ("dehaze", "去朦胧", 3.),
            ("vibrance", "鲜艳度", 5.),
            ("saturation", "饱和度", 5.),
            ("temperature", "色温", 5.),
            ("tint", "色调", 5.),
        ];
        for (index, (id, name, min)) in controls.into_iter().enumerate() {
            let levels = if index == 0 {
                [-1., 0.4, 1.]
            } else {
                [-70., 30., 70.]
            };
            let frames = self.renders(id, name, levels, |r, v| {
                r.params.lt_adjustment_bank[ROW * CONTROLS + index] = v
            })?;
            let signal = |frame: &RgbaImage| {
                let gray = |col| luma(mean(frame, (col, 0)));
                let [r, g, b] = mean(frame, (4, 0));
                match index {
                    1 => gray(6) - gray(1),
                    3 | 5 => gray(5),
                    4 | 6 => gray(1),
                    7 => deviation(frame, 5, false),
                    8 => deviation(frame, 0, false),
                    9 => -gray(3),
                    10 | 11 => chroma(mean(frame, (0, 1))),
                    12 => r - b,
                    13 => (r + b) / 2. - g,
                    _ => gray(3),
                }
            };
            self.signed(
                id,
                name,
                frames.each_ref().map(|f| signal(f) - signal(&self.base)),
                min,
            )?;
            if (3..=6).contains(&index) {
                // The opposite end can move slightly, but the selected end must dominate.
                let other = if index == 3 || index == 5 { 0 } else { 7 };
                let other_delta = frames
                    .each_ref()
                    .map(|f| luma(mean(f, (other, 0))) - luma(mean(&self.base, (other, 0))));
                qa::record(
                    self.out,
                    &format!("local_tone.{id}.range"),
                    &format!("局部{name} · 影调范围"),
                    [0, 2].iter().all(|&j| {
                        other_delta[j].abs() * 2. < (signal(&frames[j]) - signal(&self.base)).abs()
                    }),
                    json!({"opposite_patch":[other,0],"opposite_delta_u8":other_delta,"max_relative_exclusive":0.5}),
                )?;
            } else if (7..=8).contains(&index) || (10..=11).contains(&index) {
                let flat = frames
                    .each_ref()
                    .map(|f| peak(&self.base, f, pixels((4, 0))));
                qa::record(
                    self.out,
                    &format!("local_tone.{id}.flat"),
                    &format!("局部{name} · 纯灰保护"),
                    flat.iter().all(|&delta| delta <= 1),
                    json!({"flat_max_u8":flat,"max_allowed_u8":1}),
                )?;
            }
        }
        self.reset("basic", "影调和颜色")
    }
    fn hsl(&mut self) -> Result<()> {
        let sectors = [
            ("red", "红色"),
            ("orange", "橙色"),
            ("yellow", "黄色"),
            ("green", "绿色"),
            ("aqua", "青色"),
            ("blue", "蓝色"),
            ("purple", "紫色"),
            ("magenta", "洋红色"),
        ];
        for (i, (sector, label)) in sectors.into_iter().enumerate() {
            let patch = (i as u32, 1);
            let src = mean(&self.base, patch);
            for (axis, (key, axis_label)) in [
                ("hue", "色相"),
                ("saturation", "饱和度"),
                ("luminance", "明亮度"),
            ]
            .into_iter()
            .enumerate()
            {
                let id = format!("hsl.{sector}.{key}");
                let name = format!("HSL {label}{axis_label}");
                let frames = self.renders(&id, &name, [-70., 30., 70.], |r, v| {
                    r.params.lt_hsl_bank[ROW * HSL + i * 3 + axis] = v
                })?;
                let shifts = frames.each_ref().map(|f| {
                    let after = mean(f, patch);
                    match axis {
                        0 => angle(hue(after) - hue(src)),
                        1 => chroma(after) - chroma(src),
                        _ => luma(after) - luma(src),
                    }
                });
                self.signed(&id, &name, shifts, 6.)?;
                self.excluded(&id, &name, &frames, ((i as u32 + 4) % 8, 1))?;
            }
        }
        self.reset("hsl", "HSL")
    }
    fn curves(&mut self) -> Result<()> {
        for (i, label) in ["RGB", "R", "G", "B"].into_iter().enumerate() {
            let id = format!("curve.{}", label.to_lowercase());
            let name = format!("{label} 曲线");
            let frames = self.renders(&id, &name, [0.28, 0.59, 0.72], |r, v| {
                let mut bank = r.curves.clone();
                bank[i].insert(1, (0.5, v));
                r.params.lt_curve_active[ROW] = 1;
                r.local_curves.insert(KEY, bank);
            })?;
            let src = mean(&self.base, (4, 0));
            let changes = frames.each_ref().map(|f| {
                let rgb = mean(f, (4, 0));
                [rgb[0] - src[0], rgb[1] - src[1], rgb[2] - src[2]]
            });
            let mut ok = true;
            for c in 0..3 {
                let [lo, mid, hi] = changes.map(|d| d[c]);
                ok &= if i == 0 || i == c + 1 {
                    lo < -25. && mid > 8. && hi > mid + 12.
                } else {
                    [lo, mid, hi].iter().all(|d| d.abs() <= 1.)
                };
            }
            qa::record(
                self.out,
                &format!("local_tone.{id}.response"),
                &format!("局部{name} · 方向、强度和通道隔离"),
                ok,
                json!({"delta_rgb_u8":changes,"max_other_channel_u8":1}),
            )?;
        }
        self.reset("curve", "曲线")
    }
}

fn pro(r: &mut Recipe) -> &mut LocalProGradingRecord {
    r.local_pro_grading.entry(KEY).or_default()
}

impl Chart<'_> {
    fn points(&mut self) -> Result<()> {
        for (i, (key, label, rgb)) in SWATCHES.into_iter().enumerate() {
            let id = format!("point.{key}");
            let name = format!("点颜色 {label}明度");
            let frames = self.renders(&id, &name, [-60., 25., 60.], |r, v| {
                pro(r).point_colors.push(LocalPointColor {
                    lum_shift: v,
                    ..LocalPointColor::from_srgb(rgb)
                });
            })?;
            let lum = |f: &RgbaImage| lch(mean(f, (i as u32, 2))).lum;
            self.signed(
                &id,
                &name,
                frames.each_ref().map(|f| lum(f) - lum(&self.base)),
                0.07,
            )?;
            self.excluded(
                &id,
                &name,
                &frames,
                [(3, 2), (0, 2), (0, 2), (0, 2), (0, 2), (3, 2)][i],
            )?;
        }
        let sky = LocalPointColor::from_srgb(SWATCHES[0].2);
        for (axis, id, name, min) in [
            (0, "point.hue", "点颜色 色相偏移", 8.),
            (1, "point.saturation", "点颜色 饱和度偏移", 0.015),
            (2, "point.uniformity", "点颜色 色彩均匀度", 0.2),
        ] {
            let frames = self.renders(id, name, [-60., 25., 60.], |r, v| {
                let mut p = sky;
                match axis {
                    0 => p.hue_shift = v,
                    1 => p.sat_shift = v,
                    _ => p.set_uniformity(v),
                }
                pro(r).point_colors.push(p);
            })?;
            let signal = |f: &RgbaImage| {
                let target = lch(mean(f, (0, 3)));
                match axis {
                    0 => angle(target.hue - sky.hue),
                    _ => target.chroma,
                }
            };
            if axis == 2 {
                frames[0].save(self.out.join("point.uniformity_negative.png"))?;
                let spans = |f: &RgbaImage| {
                    let anchor = lch(mean(f, (0, 3)));
                    [
                        angle(anchor.hue - lch(mean(f, (1, 3))).hue).abs(),
                        (anchor.chroma - lch(mean(f, (2, 3))).chroma).abs(),
                        (anchor.lum - lch(mean(f, (3, 3))).lum).abs(),
                    ]
                };
                let original = spans(&self.base);
                let [low, mid, high] = frames.each_ref().map(spans);
                qa::record(
                    self.out,
                    "local_tone.point.uniformity.response",
                    "局部点颜色 色彩均匀度增加时邻近颜色应收敛",
                    (0..3).all(|i| {
                        low[i] > original[i] * (1. + min)
                            && mid[i] < original[i]
                            && high[i] < mid[i] * 0.9
                    }),
                    json!({"span_axes":["hue_degrees","chroma","lightness"],"neutral":original,
                        "minus60":low,"plus25":mid,"plus60":high,
                        "negative":"point.uniformity_negative.png","positive":"point.uniformity.png"}),
                )?;
            } else {
                self.signed(
                    id,
                    name,
                    frames.each_ref().map(|f| signal(f) - signal(&self.base)),
                    min,
                )?;
            }
            self.excluded(id, name, &frames, (3, 2))?;
        }
        for (i, (id, name)) in [
            ("point.range", "选区总范围"),
            ("point.hue_range", "色相容差"),
            ("point.sat_range", "饱和度容差"),
            ("point.lum_range", "明度容差"),
        ]
        .into_iter()
        .enumerate()
        {
            // Only one coordinate differs from the swatch in each adjacent patch.
            let frames = self.renders(id, name, [5., 95.], |r, v| {
                let mut pt = LocalPointColor {
                    lum_shift: -60.,
                    ..sky
                };
                match i {
                    0 => pt.range = v,
                    1 => pt.hue_range = v,
                    2 => pt.sat_range = v,
                    _ => pt.lum_range = v,
                }
                pro(r).point_colors.push(pt);
            })?;
            let drops = |col| {
                frames
                    .each_ref()
                    .map(|f| lch(mean(&self.base, (col, 3))).lum - lch(mean(f, (col, 3))).lum)
            };
            let center = drops(0);
            let neighbor = drops(i.max(1) as u32);
            qa::record(
                self.out,
                &format!("local_tone.{id}.response"),
                &format!("局部点颜色 {name} · 容差内外"),
                center.iter().all(|&d| d > 0.07) && neighbor[0].abs() < 0.01 && neighbor[1] > 0.07,
                json!({"center_l_drop":center,"neighbor_l_drop":neighbor,"neighbor_patch":[i.max(1),3]}),
            )?;
            self.excluded(id, name, &frames, (3, 2))?;
        }
        let [combined] = self.renders(
            "point.four",
            "点颜色 同时设置四个色板",
            [50.],
            |r, v| {
                for (i, (_, _, rgb)) in SWATCHES[..4].iter().enumerate() {
                    pro(r).point_colors.push(LocalPointColor {
                        lum_shift: if i % 2 == 0 { -v } else { v },
                        range: 25.,
                        ..LocalPointColor::from_srgb(*rgb)
                    });
                }
            },
        )?;
        let shifts = [0, 1, 2, 3]
            .map(|i| lch(mean(&combined, (i, 2))).lum - lch(mean(&self.base, (i, 2))).lum);
        qa::record(
            self.out,
            "local_tone.point.four.response",
            "局部点颜色 四组独立调节",
            shifts
                .iter()
                .enumerate()
                .all(|(i, &v)| if i % 2 == 0 { v < -0.07 } else { v > 0.07 }),
            json!({"delta_l":shifts}),
        )?;
        self.reset("point", "点颜色")
    }

    fn detail(&mut self) -> Result<()> {
        for (index, (id, name, levels, col)) in [
            ("sharpness", "锐化", [30., 85.], 0),
            ("sharpness_radius", "锐化半径", [0.5, 3.], 0),
            ("sharpness_masking", "锐化蒙版", [0., 100.], 1),
            ("denoise_luma", "明度降噪", [35., 90.], 2),
            ("denoise_chroma", "色彩降噪", [35., 90.], 3),
            ("moire", "去摩尔纹", [40., 95.], 4),
        ]
        .into_iter()
        .enumerate()
        {
            let frames = self.renders(id, name, levels, |r, v| {
                let d = &mut pro(r).detail;
                match index {
                    0 => d.sharpness = v,
                    1 => {
                        d.sharpness = 75.;
                        d.sharpness_radius = v;
                    }
                    2 => {
                        d.sharpness = 75.;
                        d.sharpness_masking = v;
                    }
                    3 => d.denoise_luma = v,
                    4 => d.denoise_chroma = v,
                    _ => d.moire = v,
                }
            })?;
            let ratio = |patch, chroma| {
                frames
                    .each_ref()
                    .map(|f| deviation(f, patch, chroma) / deviation(&self.base, patch, chroma))
            };
            let [a, b] = ratio(col, index >= 4);
            let keep = match index {
                2 => ratio(0, false),
                4 | 5 => ratio(col, false),
                _ => ratio(3, true), // Colour noise should survive luminance-only adjustments.
            };
            let preserved = keep.iter().all(|v| (0.75..=1.25).contains(v));
            let ok = match index {
                0 | 1 => a > 1.05 && b > a + 0.10 && preserved,
                2 => a > 1.25 && b < a - 0.15 && keep[1] > 1.15,
                _ => a < 0.95 && b < a - 0.10 && b < 0.65 && preserved,
            };
            qa::record(
                self.out,
                &format!("local_tone.{id}.response"),
                &format!("局部{name} · 细节幅度"),
                ok,
                json!({"patch":[col,4],"std_ratio":[a,b],"retained_detail_ratio":keep}),
            )?;
        }
        self.reset("detail", "细节")
    }
}

fn set_lut(recipe: &mut Recipe, path: &str, strength: f32) {
    let lut = &mut pro(recipe).lut_3d;
    lut.path = Some(path.to_owned());
    lut.strength = strength;
}

impl Chart<'_> {
    fn luts(&mut self) -> Result<()> {
        for preset in pm_engine::cube_lut::BUILTIN_LOCAL_LUT_PRESETS {
            let key = preset.id.strip_prefix("builtin:").unwrap();
            let id = format!("lut.{key}");
            let label = format!("3D LUT {}", preset.label_zh);
            let frames =
                self.renders(&id, &label, [0., 0.4, 1.], |r, v| set_lut(r, preset.id, v))?;
            let grade = |f: &RgbaImage| {
                let warm = |patch| {
                    let [r, _, b] = mean(f, patch);
                    r - b
                };
                match key {
                    "golden_hour" => warm((5, 0)),
                    "teal_orange" => warm((6, 0)) - warm((1, 0)),
                    "cool_sky" => -warm((0, 2)),
                    "rich_foliage" => {
                        let [r, g, b] = mean(f, (1, 2));
                        g - (r + b) / 2.
                    }
                    "film_matte" => luma(mean(f, (0, 0))) - luma(mean(f, (7, 0))),
                    "warm_food" => warm((3, 2)),
                    _ => 0.,
                }
            };
            let shifts = frames.each_ref().map(|f| grade(f) - grade(&self.base));
            let exact = frames[0] == self.base;
            qa::record(
                self.out,
                &format!("local_tone.{id}.response"),
                &format!("局部{label} · 零强度、色调与插值"),
                exact
                    && shifts[2] >= 6.
                    && shifts[1] >= 2.
                    && (shifts[1] - 0.4 * shifts[2]).abs() < 3.,
                json!({"zero_is_neutral":exact,"delta_u8":shifts,"min_full":6}),
            )?;
        }
        // Two encodings of the same red/blue permutation. No external LUT assets.
        let cube = self.out.join("swap.cube");
        let hald = self.out.join("swap_hald.png");
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for i in 0..8 {
            text.push_str(&format!("{} {} {}\n", i / 4, i / 2 % 2, i % 2));
        }
        std::fs::write(&cube, text)?;
        RgbImage::from_fn(64, 64, |x, y| {
            let i = x + 64 * y;
            Rgb([i / 256, i / 16 % 16, i % 16].map(|v| (v * 17) as u8))
        })
        .save(&hald)?;
        for (id, name, path) in [
            ("lut.cube", "自定义 .cube", &cube),
            ("lut.hald", "HaldCLUT PNG", &hald),
        ] {
            let frames = self.renders(id, name, [0.5, 1.], |r, v| {
                set_lut(r, &path.to_string_lossy(), v)
            })?;
            let errors = [0, 1].map(|index| {
                let t = [0.5, 1.][index];
                let f = &frames[index];
                (0..8)
                    .map(|i| {
                        let src = mean(&self.base, (i, 1));
                        let dst = mean(f, (i, 1));
                        (0..3)
                            .map(|c| (dst[c] - ((1. - t) * src[c] + t * src[2 - c])).abs())
                            .fold(0., f32::max)
                    })
                    .fold(0., f32::max)
            });
            qa::record(
                self.out,
                &format!("local_tone.{id}.response"),
                &format!("局部{name} · 红蓝交换和插值"),
                errors.iter().all(|&e| e <= 1.),
                json!({"max_channel_error_u8":errors,"max_allowed_u8":1}),
            )?;
        }
        self.reset("lut", "3D LUT")?;

        for (mode, id, label) in [
            (LocalBlendMode::Normal, "normal", "正常"),
            (LocalBlendMode::Luminosity, "luminosity", "明度"),
            (LocalBlendMode::Color, "color", "颜色"),
            (LocalBlendMode::SoftLight, "soft_light", "柔光"),
            (LocalBlendMode::Multiply, "multiply", "正片叠底"),
            (LocalBlendMode::Screen, "screen", "滤色"),
        ] {
            let key = format!("blend.{id}");
            let [frame] = self.renders(&key, label, [1.], |r, v| {
                set_lut(r, &cube.to_string_lossy(), v);
                pro(r).blend_mode = mode;
            })?;
            let src = mean(&self.base, (0, 1));
            let dst = mean(&frame, (0, 1));
            let swapped = [src[2], src[1], src[0]];
            let expected = match mode {
                LocalBlendMode::Luminosity | LocalBlendMode::Color => {
                    let (light, color) = if mode == LocalBlendMode::Luminosity {
                        (lch(swapped), lch(src))
                    } else {
                        (lch(src), lch(swapped))
                    };
                    PointColor::oklab_lch_to_srgb8(light.lum, color.chroma, color.hue.to_radians())
                        .map(f32::from)
                }
                _ => std::array::from_fn(|c| {
                    let a = src[c] / 255.;
                    let b = swapped[c] / 255.;
                    255. * match mode {
                        LocalBlendMode::SoftLight => a * a + 2. * a * b * (1. - a),
                        LocalBlendMode::Multiply => a * b,
                        LocalBlendMode::Screen => a + b - a * b,
                        _ => b,
                    }
                }),
            };
            qa::record(
                self.out,
                &format!("local_tone.{key}.response"),
                &format!("局部混合模式 {label}"),
                (0..3).all(|c| (expected[c] - dst[c]).abs() <= 2.),
                json!({"source_rgb":src,"expected_rgb":expected,"actual_rgb":dst,"max_allowed_u8":2}),
            )?;
        }
        self.reset("blend", "混合模式")
    }
}

impl Chart<'_> {
    fn combined(&mut self) -> Result<()> {
        let mut r = Recipe::default();
        r.params.lt_adjustment_bank[ROW * CONTROLS] = 0.5;
        r.params.lt_hsl_bank[ROW * HSL + 1] = -60.;
        let mut bank = r.curves.clone();
        bank[1].insert(1, (0.5, 0.58));
        r.local_curves.insert(KEY, bank);
        r.params.lt_curve_active[ROW] = 1;
        set_lut(&mut r, "builtin:golden_hour", 0.75);
        pro(&mut r).detail.sharpness = 60.;
        pro(&mut r).point_colors.push(LocalPointColor {
            lum_shift: -50.,
            ..LocalPointColor::from_srgb(SWATCHES[0].2)
        });
        let [render] = self.renders(
            "combined",
            "影调、HSL、曲线与高级调色叠加",
            [1.],
            |recipe, _| *recipe = r.clone(),
        )?;
        // Remove just one adjustment at a time. All other controls should remain effective.
        for (key, label, patch) in [
            ("exposure", "曝光", (4, 0)),
            ("hsl", "红色饱和度", (0, 1)),
            ("curve", "红色曲线", (4, 0)),
            ("lut", "暖阳金调", (4, 0)),
            ("detail", "锐化", (0, 4)),
            ("point", "点颜色", (0, 2)),
        ] {
            let mut reduced = r.clone();
            match key {
                "exposure" => reduced.params.lt_adjustment_bank[ROW * CONTROLS] = 0.,
                "hsl" => reduced.params.lt_hsl_bank[ROW * HSL + 1] = 0.,
                "curve" => {
                    reduced.local_curves.clear();
                    reduced.params.lt_curve_active[ROW] = 0;
                }
                "lut" => pro(&mut reduced).lut_3d = Default::default(),
                "detail" => pro(&mut reduced).detail = Default::default(),
                _ => pro(&mut reduced).point_colors.clear(),
            }
            let without = qa::preview(&mut self.session, &reduced, W)?;
            let signal = |f: &RgbaImage| {
                let rgb = mean(f, patch);
                match key {
                    "exposure" => luma(rgb),
                    "hsl" => -chroma(rgb),
                    "curve" => rgb[0],
                    "lut" => rgb[0] - rgb[2],
                    "detail" => deviation(f, 0, false),
                    _ => -luma(rgb),
                }
            };
            let delta = signal(&render) - signal(&without);
            qa::record(
                self.out,
                &format!("local_tone.combined.{key}"),
                &format!("局部叠加中单独清除{label}"),
                delta > 2.,
                json!({"patch":patch,"delta":delta,"min_exclusive":2}),
            )?;
        }
        let original = self.session.render_preview(
            &r,
            PreviewOptions {
                max_width: W,
                max_height: W,
                neutral_compare: true,
            },
        )?;
        qa::record(
            self.out,
            "local_tone.combined.neutral",
            "局部叠加按住对比恢复原片",
            (original.width, original.height) == (W, H) && original.rgba == *self.base.as_raw(),
            json!({"size":[original.width,original.height]}),
        )?;
        let replay = qa::preview(&mut self.session, &r, W)?;
        qa::record(
            self.out,
            "local_tone.combined.replay",
            "局部叠加释放对比恢复调整",
            replay == render,
            json!({"size":replay.dimensions()}),
        )?;
        let exported = self.session.export(
            &r,
            ExportOptions {
                path: self.out.join("combined_export.png"),
                format: "png".into(),
                ..Default::default()
            },
        )?;
        let decoded = image::open(exported.out_path)?.to_rgba8();
        ensure!(decoded.dimensions() == (W, H), "unexpected PNG size");
        let error = peak(
            &render,
            &decoded,
            (0..H).flat_map(|y| (0..W).map(move |x| (x, y))),
        );
        let outside = peak(
            &self.base,
            &decoded,
            (0..H).flat_map(|y| (OUTSIDE..W).map(move |x| (x, y))),
        );
        qa::record(
            self.out,
            "local_tone.combined.export",
            "局部叠加 PNG 导出与预览、保护区一致",
            error <= 1 && outside == 0,
            json!({"max_error_u8":error,"max_allowed_u8":1,"outside_max_u8":outside}),
        )?;
        self.reset("combined", "叠加调整")
    }
}

#[test]
#[ignore = "requires wgpu"]
fn local_tone() -> Result<()> {
    qa::run("local_tone", |out| {
        let input = out.join("chart.png");
        chart().save(&input)?;
        let mut session = qa::session(&input)?;
        let mut masks = CustomMaskDocument::default();
        masks.slots[0].components.push(CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Linear {
                start: [0.46, 0.5],
                end: [0.54, 0.5],
                feather: 0.,
                density: 1.,
            },
        });
        let crop = serde_json::to_string(&Recipe::default().params.crop)?;
        ensure!(
            session.apply_custom_masks(&serde_json::to_string(&masks)?, Some(&crop))?,
            "mask rejected"
        );
        let base = qa::preview(&mut session, &Recipe::default(), W)?;
        ensure!(base.dimensions() == (W, H), "unexpected chart size");
        base.save(out.join("base.png"))?;
        let mut test = Chart { out, session, base };
        test.tone()?;
        test.hsl()?;
        test.curves()?;
        test.points()?;
        test.detail()?;
        test.luts()?;
        test.combined()?;
        Ok(())
    })
}
