//! Direction, strength and isolation of desktop global color controls in SDK previews.
use crate::qa;
use anyhow::{ensure, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::point_color::PointColor;
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

type Pixel = [u8; 3];
type Samples = [Pixel; 40];
const CELL: u32 = 32;
const WIDTH: u32 = 8 * CELL;
const HEIGHT: u32 = 5 * CELL;
const CHIPS: Samples = [
    // HSL. ProPhoto hue centers 0, 30, 55, 95, 160, 230, 275, 330°, encoded as sRGB.
    [215, 135, 146],
    [205, 162, 142],
    [196, 181, 139],
    [151, 189, 139],
    [93, 192, 171],
    [125, 155, 189],
    [180, 140, 189],
    [211, 135, 169],
    // Black and white mixer. Eight OkLCh hue centers, L=.64 C=.10.
    [193, 116, 104],
    [188, 122, 80],
    [144, 145, 68],
    [103, 156, 99],
    [40, 159, 159],
    [109, 139, 201],
    [143, 128, 195],
    [183, 115, 155],
    // Neutral ramp with distinct shadows, midtones and highlights.
    [8; 3],
    [46; 3],
    [64; 3],
    [99; 3],
    [137; 3],
    [158; 3],
    [190; 3],
    [245; 3],
    // Point color. Center L=.60 C=.10 h=349°, feather H/C/L, inner H/C/L, opposite.
    [172, 102, 138],
    [178, 102, 119],
    [194, 81, 143],
    [232, 157, 193],
    [176, 102, 128],
    [184, 93, 140],
    [202, 129, 165],
    [52, 147, 118],
    // Calibration primaries and secondaries. Equal lower channels isolate hue rotation.
    [170, 115, 115],
    [115, 170, 115],
    [115, 115, 170],
    [170, 170, 115],
    [115, 170, 170],
    [170, 115, 170],
    [0; 3],
    [255; 3],
];
const SECTORS: [(&str, &str); 8] = [
    ("red", "红"),
    ("orange", "橙"),
    ("yellow", "黄"),
    ("green", "绿"),
    ("aqua", "青"),
    ("blue", "蓝"),
    ("purple", "紫"),
    ("magenta", "洋红"),
];
const AXES: [(&str, &str); 3] = [
    ("hue", "色相"),
    ("saturation", "饱和度"),
    ("luminance", "明度"),
];
const SIGNED: [f32; 4] = [-80., -40., 40., 80.];

fn center(index: usize) -> (u32, u32) {
    (
        (index as u32 % 8) * CELL + CELL / 2,
        (index as u32 / 8) * CELL + CELL / 2,
    )
}
fn samples(frame: &RgbaImage) -> Samples {
    std::array::from_fn(|i| {
        let (x, y) = center(i);
        let [r, g, b, _] = frame.get_pixel(x, y).0;
        [r, g, b]
    })
}
// Measurements below use the middle pixel of a flat patch. Verify that every
// pixel in its 16×16 interior agrees, excluding the borders between colors.
fn max_interior_error(frame: &RgbaImage) -> u8 {
    let mut error = 0;
    for (i, sample) in samples(frame).into_iter().enumerate() {
        let (x, y) = center(i);
        for row in y - 8..y + 8 {
            for col in x - 8..x + 8 {
                let [r, g, b, _] = frame.get_pixel(col, row).0;
                error = error.max(peak(sample, [r, g, b]));
            }
        }
    }
    error
}
fn peak(a: Pixel, b: Pixel) -> u8 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(y))
        .max()
        .unwrap()
}
fn guard(a: &Samples, b: &Samples, indices: impl Iterator<Item = usize>) -> u8 {
    indices.map(|i| peak(a[i], b[i])).max().unwrap()
}
fn spread(rgb: Pixel) -> f32 {
    f32::from(rgb.iter().max().unwrap() - rgb.iter().min().unwrap())
}
fn mean(rgb: Pixel) -> f32 {
    rgb.into_iter().map(f32::from).sum::<f32>() / 3.
}
fn hue(rgb: Pixel) -> f32 {
    let [r, g, b] = rgb.map(f32::from);
    let d = spread(rgb);
    if d == 0. {
        return 0.;
    }
    let sector = if r >= g.max(b) {
        (g - b) / d
    } else if g >= b {
        2. + (b - r) / d
    } else {
        4. + (r - g) / d
    };
    sector * 60.
}
fn signed_angle(a: f32, b: f32) -> f32 {
    (a - b + 180.).rem_euclid(360.) - 180.
}
fn delta(a: Pixel, b: Pixel, axis: usize) -> f32 {
    match axis {
        0 => signed_angle(hue(a), hue(b)),
        1 => spread(a) - spread(b),
        _ => mean(a) - mean(b),
    }
}
fn increasing([a, b, c, d]: [f32; 4], min_step: f32) -> bool {
    a + min_step <= b && b <= -min_step && c >= min_step && c + min_step <= d
}

struct Card<'a> {
    out: &'a Path,
    session: Session,
    base: RgbaImage,
    renders: usize,
    min_alpha: u8,
    interior_error: u8,
}
impl Card<'_> {
    fn render(&mut self, recipe: &Recipe) -> Result<RgbaImage> {
        let frame = qa::preview(&mut self.session, recipe, WIDTH)?;
        ensure!(
            frame.dimensions() == (WIDTH, HEIGHT),
            "unexpected color chart size {:?}",
            frame.dimensions()
        );
        self.renders += 1;
        self.interior_error = self.interior_error.max(max_interior_error(&frame));
        self.min_alpha = self
            .min_alpha
            .min(frame.pixels().map(|p| p[3]).min().unwrap());
        Ok(frame)
    }
    fn series<const N: usize>(
        &mut self,
        values: [f32; N],
        recipe: impl Fn(f32) -> Recipe,
    ) -> Result<[Samples; N]> {
        let mut result = [[[0; 3]; 40]; N];
        for (i, v) in values.into_iter().enumerate() {
            result[i] = samples(&self.render(&recipe(v))?);
        }
        Ok(result)
    }
    fn evidence(&mut self, id: &str, recipe: &Recipe) -> Result<()> {
        let frame = self.render(recipe)?;
        frame.save(self.out.join(format!("{id}.png")))?;
        RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            let (a, b) = (frame.get_pixel(x, y), self.base.get_pixel(x, y));
            Rgb(std::array::from_fn(|c| {
                a[c].abs_diff(b[c]).saturating_mul(8)
            }))
        })
        .save(self.out.join(format!("{id}_diff_x8.png")))?;
        Ok(())
    }
    fn reset(&mut self, id: &str, label: &str) -> Result<()> {
        let reset = self.render(&Recipe::default())?;
        let n = reset
            .pixels()
            .zip(self.base.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(self.out, id, label, n == 0, json!({"changed_pixels":n}))
    }
}

fn mixer(card: &mut Card) -> Result<()> {
    let baseline = samples(&card.base);
    let bw_recipe = || {
        let mut r = Recipe::default();
        r.params.bw_enabled = 1.;
        r
    };
    let bw = card.render(&bw_recipe())?;
    bw.save(card.out.join("monochrome.png"))?;
    let mono = samples(&bw);
    let tint = bw
        .pixels()
        .map(|p| spread([p[0], p[1], p[2]]))
        .fold(0., f32::max);
    let grays = guard(&mono, &baseline, 16..24);
    qa::record(
        card.out,
        "bw.enabled",
        "黑白混合去色并保留灰阶",
        tint <= 1. && grays <= 1 && mean(mono[22]) - mean(mono[17]) > 130.,
        json!({"channel_spread_max":tint,"gray_peak":grays}),
    )?;
    for (i, (sector, color)) in SECTORS.into_iter().enumerate() {
        for (axis, (key, label)) in AXES.into_iter().enumerate() {
            let recipe = |v| {
                let mut r = Recipe::default();
                r.params.hsl[i][axis] = v;
                r
            };
            let frames = card.series(SIGNED, recipe)?;
            let shifts = frames.map(|s| delta(s[i], baseline[i], axis));
            // Adjacent sectors legitimately share a feather. All more distant centers are protected.
            let outside = frames.map(|s| {
                guard(
                    &s,
                    &baseline,
                    (0..8)
                        .filter(|&j| (2..=6).contains(&i.abs_diff(j)))
                        .chain(16..24),
                )
            });
            let ok = increasing(shifts, 2.) && outside.iter().all(|&x| x <= 2);
            let id = format!("hsl.{sector}.{key}");
            if !ok || i == 0 {
                card.evidence(&id, &recipe(80.))?;
            }
            qa::record(
                card.out,
                &id,
                &format!("HSL {color}色{label}双向响应与远色保护"),
                ok,
                json!({
                    "values":SIGNED,"delta":shifts,"off_target_peak":outside,"base":baseline[i],"rgb":frames.map(|s|s[i])
                }),
            )?;
        }
        let frames = card.series(SIGNED, |v| {
            let mut r = bw_recipe();
            r.params.bw_mix[i] = v;
            r
        })?;
        let shifts = frames.map(|s| mean(s[8 + i]) - mean(mono[8 + i]));
        let outside =
            frames.map(|s| guard(&s, &mono, (8..16).filter(|&j| j != 8 + i).chain(16..24)));
        let tint = frames.map(|s| s.into_iter().map(spread).fold(0., f32::max));
        qa::record(
            card.out,
            &format!("bw.{sector}"),
            &format!("黑白混合{color}色明度与其他色段保护"),
            increasing(shifts, 4.)
                && outside.iter().all(|&x| x <= 2)
                && tint.iter().all(|&x| x <= 1.),
            json!({"values":SIGNED,"luma_delta":shifts,"off_target_peak":outside,"channel_spread_max":tint}),
        )?;
    }
    let mut hsl = Recipe::default();
    hsl.params.hsl[0][1] = 60.;
    let reference = card.render(&hsl)?;
    for channel in &mut hsl.params.hsl {
        channel[0] = 50.;
    }
    let stacked = card.render(&hsl)?;
    for channel in &mut hsl.params.hsl {
        channel[0] = 0.;
    }
    let reset = card.render(&hsl)?;
    qa::record(
        card.out,
        "hsl.reset_axis",
        "整轴清除色相保留红色饱和度",
        reset == reference && reset != stacked && reset != card.base,
        json!({"red_saturation":60,"red_rgb":samples(&reset)[0]}),
    )?;
    card.reset("mixer.reset", "混色器复位后全帧恢复")
}

fn calibration(card: &mut Card) -> Result<()> {
    let base = samples(&card.base);
    let mut classic = [[0; 3]; 3];
    for (version, mode) in [(0, "经典显示域"), (1, "线性三原色")] {
        let mut identity = Recipe::default();
        identity.params.calibration_version = version;
        let neutral = card.render(&identity)?;
        qa::record(
            card.out,
            &format!("calibration.{version}.neutral"),
            &format!("{mode}零值保持原图"),
            neutral == card.base,
            json!({"version":version}),
        )?;
        for (i, (color, name)) in [("red", "红"), ("green", "绿"), ("blue", "蓝")]
            .into_iter()
            .enumerate()
        {
            for (axis, (key, label)) in AXES.into_iter().take(2).enumerate() {
                let recipe = |v| {
                    let mut r = identity.clone();
                    let p = &mut r.params;
                    *[
                        &mut p.calib_rh,
                        &mut p.calib_rs,
                        &mut p.calib_gh,
                        &mut p.calib_gs,
                        &mut p.calib_bh,
                        &mut p.calib_bs,
                    ][i * 2 + axis] = v;
                    r
                };
                let frames = card.series(SIGNED, recipe)?;
                let shifts = frames.map(|s| delta(s[32 + i], base[32 + i], axis));
                let grays = frames.map(|s| guard(&s, &base, (16..24).chain(38..40)));
                let id = format!("calibration.{version}.{color}.{key}");
                let ok = increasing(shifts, 1.) && grays.iter().all(|&x| x <= 1);
                if !ok || i == 0 {
                    card.evidence(&id, &recipe(80.))?;
                }
                qa::record(
                    card.out,
                    &id,
                    &format!("{mode}{name}原色{label}方向、强度与中性轴"),
                    ok,
                    json!({
                        "values":SIGNED,"delta":shifts,"gray_peak":grays,"rgb":frames.map(|s|s[32+i]),"base":base[32+i]
                    }),
                )?;
                if axis == 1 {
                    if version == 0 {
                        classic[i] = frames[3][32 + i];
                    } else {
                        let current = frames[3][32 + i];
                        qa::record(
                            card.out,
                            &format!("calibration.mode.{color}"),
                            &format!("{name}原色饱和度切换校准域"),
                            peak(classic[i], current) >= 3,
                            json!({"saturation":80,"classic":classic[i],"linear":current}),
                        )?;
                    }
                }
            }
        }
    }
    card.reset("calibration.reset", "校准复位后全帧恢复")
}

fn grading(card: &mut Card) -> Result<()> {
    let base = samples(&card.base);
    let groups = [
        ("shadows", "暗部", 17, &[22, 23][..]),
        ("midtones", "中灰", 19, &[16, 23][..]),
        ("highlights", "亮部", 21, &[16, 17][..]),
        ("offset", "偏移", 19, &[][..]),
    ];
    for (band, (name, label, target, protected)) in groups.into_iter().enumerate() {
        let recipe = |h, s, l| {
            let mut r = Recipe::default();
            r.params.color_grading[band] = [h, s, l];
            r
        };
        let light = card.series(SIGNED, |l| recipe(0., 0., l))?;
        let shifts = light.map(|s| mean(s[target]) - mean(base[target]));
        // Offset applies to the whole tone range. Only the three tonal wheels have
        // a protected opposite end. Check coverage at both ends for offset instead.
        let check_tones = |frame: &Samples| {
            if band == 3 {
                None
            } else {
                Some(guard(frame, &base, protected.iter().copied()))
            }
        };
        let outside = light.map(|s| check_tones(&s));
        let gray = light.map(|s| s[16..24].iter().copied().map(spread).fold(0., f32::max));
        qa::record(
            card.out,
            &format!("grading.{name}.luminance"),
            &format!("{label}明度双向变化与中性保护"),
            increasing(shifts, 3.)
                && outside.iter().flatten().all(|&x| x <= 1)
                && gray.iter().all(|&x| x <= 1.),
            json!({"values":SIGNED,"luma_delta":shifts,"off_target_peak":outside,"gray_chroma_max":gray}),
        )?;
        if band == 3 {
            let ends = [17, 21].map(|i| light.map(|s| mean(s[i]) - mean(base[i])));
            qa::record(
                card.out,
                "grading.offset.range",
                "偏移明度同时覆盖暗部与亮部",
                ends.iter().all(|&v| increasing(v, 3.)),
                json!({"values":SIGNED,"mean_delta":ends}),
            )?;
        }
        let mut target_rgb = [[0; 3]; 3];
        for (c, (primary, color)) in [("red", "红"), ("green", "绿"), ("blue", "蓝")]
            .into_iter()
            .enumerate()
        {
            let angle = c as f32 * 120.;
            let frames = card.series([0., 40., 80.], |s| recipe(angle, s, 0.))?;
            let rgb = frames.map(|s| s[target]);
            target_rgb[c] = rgb[2];
            let dominant =
                rgb.map(|p| f32::from(p[c]) - f32::from(p[(c + 1) % 3].max(p[(c + 2) % 3])));
            let outside = frames.map(|s| check_tones(&s));
            let prior = guard(&frames[0], &base, 0..40);
            let ends = [17, 21].map(|i| spread(frames[2][i]));
            qa::record(
                card.out,
                &format!("grading.{name}.{primary}"),
                &format!("{label}色轮{color}向、饱和度与其他明度保护"),
                prior == 0
                    && dominant[1] >= 3.
                    && dominant[2] >= dominant[1] + 2.
                    && outside.iter().flatten().all(|&x| x <= 1)
                    && (band != 3 || ends.iter().all(|&x| x >= 10.)),
                json!({"hue":angle,"saturation":[0,40,80],"rgb":rgb,"dominant_lead":dominant,"off_target_peak":outside,"zero_sat_peak":prior,"shadow_highlight_spread":ends}),
            )?;
        }
        let wrapped = card.render(&recipe(360., 80., 0.))?;
        let zero = card.render(&recipe(0., 80., 0.))?;
        qa::record(
            card.out,
            &format!("grading.{name}.wrap"),
            &format!("{label}色轮首尾同色"),
            zero == wrapped,
            json!({"hue":[0,360],"rgb":target_rgb}),
        )?;
        let with_light = card.render(&recipe(120., 70., 40.))?;
        let reset = card.render(&recipe(0., 0., 40.))?;
        qa::record(
            card.out,
            &format!("grading.{name}.reset_hs"),
            &format!("{label}清除色相和饱和度后保留明度"),
            with_light != reset && samples(&reset) == light[2] && reset != card.base,
            json!({"luminance":40,"rgb":samples(&reset)[target]}),
        )?;
        card.evidence(&format!("grading.{name}"), &recipe(240., 80., 0.))?;
    }
    let balance = card.series([-80., -40., 0., 40., 80.], |v| {
        let mut r = Recipe::default();
        r.params.color_grading[0] = [240., 80., 0.];
        r.params.color_grading[2] = [0., 80., 0.];
        r.params.grading_balance = v;
        r
    })?;
    let warm = balance.map(|s| f32::from(s[19][0]) - f32::from(s[19][2]));
    qa::record(
        card.out,
        "grading.balance",
        "平衡从蓝色暗部向红色亮部移动",
        warm[0] < -8. && warm[4] > 8. && warm.windows(2).all(|p| p[1] - p[0] >= 3.),
        json!({"values":[-80,-40,0,40,80],"red_minus_blue":warm}),
    )?;
    let blend = card.series([0., 50., 100.], |v| {
        let mut r = Recipe::default();
        r.params.color_grading[1] = [0., 90., 0.];
        r.params.grading_blending = v;
        r
    })?;
    let shoulders = [18, 20].map(|i| blend.map(|s| spread(s[i])));
    let mids = blend.map(|s| spread(s[19]));
    qa::record(
        card.out,
        "grading.blending",
        "加大混合向中灰两侧延展并保持中心",
        shoulders
            .iter()
            .all(|a| a[0] + 3. <= a[1] && a[1] + 3. <= a[2])
            && mids[0] >= 10.
            && (mids[0] - mids[2]).abs() <= 1.,
        json!({"values":[0,50,100],"shoulders":shoulders,"midtones":mids}),
    )?;
    card.reset("grading.reset", "分级复位后全帧恢复")
}

fn pick(card: &mut Card, i: usize, r: &Recipe) -> Result<PointColor> {
    let (x, y) = center(i);
    let p = card.session.pick_point_color(
        f64::from(x) / f64::from(WIDTH - 1),
        f64::from(y) / f64::from(HEIGHT - 1),
        r,
    )?;
    ensure!(
        p.len() >= 3,
        "point color returned fewer than three components"
    );
    Ok(PointColor {
        hue: p[0] as f32,
        chroma: p[1] as f32,
        lum: p[2] as f32,
        ..Default::default()
    })
}
fn single(p: PointColor) -> Recipe {
    let mut r = Recipe::default();
    r.params.point_colors[0] = p;
    r.params.point_count = 1.;
    r
}
fn point_colors(card: &mut Card) -> Result<()> {
    let base = samples(&card.base);
    let center = pick(card, 24, &Recipe::default())?;
    let mut colored = single(PointColor {
        lum_shift: 70.,
        ..center
    });
    colored.params.color_grading[3] = [120., 80., 0.];
    let picked_again = pick(card, 24, &colored)?;
    qa::record(
        card.out,
        "point.pick",
        "吸管读取应用点颜色与分级前的色样",
        peak(center.source_srgb8(), base[24]) <= 1
            && center == picked_again
            && signed_angle(center.hue, 349.).abs() < 2.,
        json!({"sample":center,"rgb":base[24],"after_adjustments":picked_again}),
    )?;
    for (axis, (key, label)) in AXES.into_iter().enumerate() {
        let recipe = |v| {
            let mut p = center;
            *[&mut p.hue_shift, &mut p.sat_shift, &mut p.lum_shift][axis] = v;
            single(p)
        };
        let frames = card.series(SIGNED, recipe)?;
        let shifts = frames.map(|s| delta(s[24], base[24], axis));
        let outside = frames.map(|s| guard(&s, &base, (16..24).chain([31])));
        let swatch = SIGNED.map(|v| recipe(v).params.point_colors[0].shifted_srgb8());
        let error: [u8; 4] = std::array::from_fn(|i| peak(frames[i][24], swatch[i]));
        let id = format!("point.{key}");
        qa::record(
            card.out,
            &id,
            &format!("点颜色{label}偏移方向、色样一致与选区保护"),
            increasing(shifts, 2.)
                && outside.iter().all(|&x| x <= 1)
                && error.iter().all(|&x| x <= 2),
            json!({"values":SIGNED,"delta":shifts,"rgb":frames.map(|s|s[24]),"swatches":swatch,"swatch_error":error,"off_target_peak":outside}),
        )?;
        card.evidence(&id, &recipe(80.))?;
    }
    let uniformity = |v| {
        let mut point = center;
        point.set_uniformity(v);
        single(point)
    };
    let frames = card.series(SIGNED, uniformity)?;
    // The desktop control is labelled 色彩均匀度 / Color Uniformity. Increasing it
    // should reduce differences to the sampled color on each fully selected axis.
    let distances = [28, 29, 30].map(|i| frames.map(|s| peak(s[i], s[24])));
    let outside = frames.map(|s| guard(&s, &base, (16..24).chain([24, 31])));
    qa::record(
        card.out,
        "point.uniformity",
        "增大色彩均匀度时相邻色应向取样色收敛",
        distances.iter().all(|a| a.windows(2).all(|w| w[0] > w[1])),
        json!({"values":SIGNED,"hue_chroma_lightness_rgb_distance":distances,"base":([28,29,30].map(|i|peak(base[i],base[24])))}),
    )?;
    qa::record(
        card.out,
        "point.uniformity_protection",
        "色彩均匀度保护中心色、灰阶与对色",
        outside.iter().all(|&x| x <= 1),
        json!({"values":SIGNED,"off_target_peak":outside}),
    )?;
    card.evidence("point.uniformity_negative", &uniformity(-80.))?;
    card.evidence("point.uniformity_positive", &uniformity(80.))?;
    // Serialized projects and external SDK callers retain signed variance. A
    // pre-existing positive variance must still spread colors after reopening.
    let legacy: PointColor = serde_json::from_value(json!({
        "hue":center.hue,"chroma":center.chroma,"lum":center.lum,"variance":80.
    }))?;
    let legacy_frame = card.render(&single(legacy))?;
    let reedited = uniformity(legacy.uniformity());
    let stored = serde_json::to_value(reedited.params.point_colors[0])?;
    let reedited_frame = card.render(&reedited)?;
    let old_distance = peak(samples(&legacy_frame)[30], samples(&legacy_frame)[24]);
    qa::record(
        card.out,
        "point.legacy_variance",
        "旧配方正方差保留原有发散效果与存储符号",
        legacy.uniformity() == -80.
            && stored["variance"] == 80.
            && old_distance > peak(base[30], base[24])
            && legacy_frame == reedited_frame,
        json!({"stored_variance":stored["variance"],"displayed_uniformity":legacy.uniformity(),"distance":old_distance,"same_pixels":legacy_frame==reedited_frame}),
    )?;
    for (axis, (name, label)) in [
        ("range", "选区总范围"),
        ("hue_range", "色相容差"),
        ("sat_range", "饱和度容差"),
        ("lum_range", "明度容差"),
    ]
    .into_iter()
    .enumerate()
    {
        let frames = card.series([0., 50., 100.], |v| {
            let mut p = PointColor {
                lum_shift: -60.,
                ..center
            };
            *[
                &mut p.range,
                &mut p.hue_range,
                &mut p.sat_range,
                &mut p.lum_range,
            ][axis] = v;
            single(p)
        })?;
        let response = [25, 26, 27].map(|i| frames.map(|s| mean(base[i]) - mean(s[i])));
        let affected = response.iter().enumerate().all(|(i, a)| {
            if axis == 0 || axis == i + 1 {
                a[0].abs() <= 1. && a[1] >= 3. && a[2] >= a[1] + 3.
            } else {
                (a[2] - a[0]).abs() <= 1. && (a[1] - a[0]).abs() <= 1.
            }
        });
        let core = frames.map(|s| mean(base[24]) - mean(s[24]));
        let outside = frames.map(|s| guard(&s, &base, (16..24).chain([31])));
        qa::record(
            card.out,
            &format!("point.{name}"),
            &format!("{label}只扩展指定选区并保持中心强度"),
            affected
                && core.iter().all(|v| *v >= 15. && (*v - core[0]).abs() <= 1.)
                && outside.iter().all(|&x| x <= 1),
            json!({"values":[0,50,100],"hue_chroma_lightness_mean_drop":response,"center_mean_drop":core,"off_target_peak":outside}),
        )?;
    }
    let mut bw = single(PointColor {
        lum_shift: 70.,
        ..center
    });
    bw.params.bw_enabled = 1.;
    let with_point = card.render(&bw)?;
    bw.params.point_count = 0.;
    let without_point = card.render(&bw)?;
    qa::record(
        card.out,
        "point.bw",
        "黑白模式旁路点颜色",
        with_point == without_point && with_point != card.base,
        json!({"selected":samples(&with_point)[24],"bypassed":samples(&without_point)[24]}),
    )?;
    let mut multi = Recipe::default();
    for i in 0..8 {
        let point = pick(card, 8 + i, &multi)?;
        multi.params.point_colors[i] = PointColor {
            range: 20.,
            lum_shift: if i % 2 == 0 { 35. } else { -35. },
            ..point
        };
        multi.params.point_count += 1.;
    }
    let all = samples(&card.render(&multi)?);
    let directions: Vec<_> = (8..16).map(|i| mean(all[i]) - mean(base[i])).collect();
    qa::record(
        card.out,
        "point.eight",
        "八个独立色样交替提亮与压暗",
        directions
            .iter()
            .enumerate()
            .all(|(i, &v)| if i % 2 == 0 { v >= 10. } else { v <= -10. }),
        json!({"mean_delta":directions}),
    )?;
    multi.params.point_colors.copy_within(4..8, 3);
    multi.params.point_colors[7] = Default::default();
    multi.params.point_count = 7.;
    let after = samples(&card.render(&multi)?);
    let retained = guard(&after, &all, (8..16).filter(|&i| i != 11));
    qa::record(
        card.out,
        "point.delete",
        "删除第四个色样后保留其余七个",
        retained <= 1 && peak(after[11], base[11]) <= 1,
        json!({"retained_peak":retained,"deleted_rgb":after[11],"baseline":base[11]}),
    )?;
    let neutral = card.render(&single(center))?;
    qa::record(
        card.out,
        "point.reset",
        "保留取样色并清零偏移恢复全帧",
        neutral == card.base,
        json!({"count":1}),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires wgpu"]
fn color() -> Result<()> {
    qa::run("color", |out| {
        let input = out.join("chart.png");
        RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            Rgb(CHIPS[(y / CELL * 8 + x / CELL) as usize])
        })
        .save(&input)?;
        let mut session = qa::session(&input)?;
        let base = qa::preview(&mut session, &Recipe::default(), WIDTH)?;
        ensure!(
            base.dimensions() == (WIDTH, HEIGHT),
            "unexpected neutral chart size"
        );
        base.save(out.join("neutral.png"))?;
        let baseline_error = guard(&samples(&base), &CHIPS, 0..40);
        qa::record(
            out,
            "chart.neutral",
            "默认预览保留色卡原色",
            baseline_error <= 1,
            json!({"peak":baseline_error,"size":[WIDTH,HEIGHT]}),
        )?;
        let mut card = Card {
            out,
            session,
            interior_error: max_interior_error(&base),
            min_alpha: base.pixels().map(|p| p[3]).min().unwrap(),
            base,
            renders: 1,
        };
        mixer(&mut card)?;
        point_colors(&mut card)?;
        grading(&mut card)?;
        calibration(&mut card)?;
        qa::record(
            out,
            "chart.interiors",
            "每个色块中心与各自内部像素一致",
            card.interior_error <= 1,
            json!({"max_channel_error":card.interior_error,"pixels_per_patch":256,"patches":40,"renders":card.renders}),
        )?;
        qa::record(
            out,
            "chart.alpha",
            "全部调色保持不透明度",
            card.min_alpha == 255,
            json!({"min_alpha":card.min_alpha,"renders":card.renders}),
        )
    })
}
