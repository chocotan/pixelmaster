//! Confirm physical motion on independently located clothing and anatomical features.
//! Measurements use settled image pixels. The live deformation grid is checked separately.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};
use pm_engine::presets::{EditPreset, PresetGroups};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

#[derive(Deserialize)]
struct Photo {
    photo: String,
    sha256: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    field: String,
    label: String,
    axis_note: String,
    points: Vec<(i32, i32, f32, f32)>,
    protected: [u32; 4],
    signed: bool,
}

fn luminance(im: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(im.width(), im.height(), |x, y| {
        let [r, g, b, _] = im.get_pixel(x, y).0.map(u16::from);
        Luma([((r + 2 * g + b) / 4) as u8])
    })
}

#[derive(serde::Serialize)]
struct Motion {
    center: [i32; 2],
    delta: [i32; 2],
    residual_ratio: f64,
    contrast: u8,
}

fn motion(
    before: &GrayImage,
    after: &GrayImage,
    x: i32,
    y: i32,
    extent: [i32; 2],
) -> Result<Motion> {
    const R: i32 = 8;
    let (w, h) = (before.width() as i32, before.height() as i32);
    ensure!(
        (R..w - R).contains(&x) && (R..h - R).contains(&y),
        "invalid measurement center"
    );
    let row = |i: i32, j: i32| {
        let start = (j * w + i - R) as usize;
        start..start + (2 * R + 1) as usize
    };
    let mut tile = Vec::new();
    for j in y - R..=y + R {
        tile.extend_from_slice(&before.as_raw()[row(x, j)]);
    }
    let cost = |i: i32, j: i32, limit: u32| {
        let mut total = 0;
        for (line, src) in tile.chunks_exact((2 * R + 1) as usize).enumerate() {
            let dst = &after.as_raw()[row(i, j - R + line as i32)];
            total += src
                .iter()
                .zip(dst)
                .map(|(a, b)| u32::from(a.abs_diff(*b)))
                .sum::<u32>();
            if total >= limit {
                break;
            }
        }
        total
    };
    let at_rest = cost(x, y, u32::MAX);
    let mut best = at_rest;
    let mut delta = [0, 0];
    for j in (y - extent[1]).max(R)..(y + extent[1] + 1).min(h - R) {
        for i in (x - extent[0]).max(R)..(x + extent[0] + 1).min(w - R) {
            let error = cost(i, j, best);
            if error < best {
                best = error;
                delta = [i - x, j - y];
            }
        }
    }
    Ok(Motion {
        center: [x, y],
        delta,
        residual_ratio: best as f64 / at_rest.max(1) as f64,
        contrast: tile.iter().max().unwrap() - tile.iter().min().unwrap(),
    })
}

fn patch(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage, points: &[Motion]) -> Result<String> {
    let x0 = (points.iter().map(|p| p.center[0]).min().unwrap() - 65).max(0) as u32;
    let y0 = (points.iter().map(|p| p.center[1]).min().unwrap() - 65).max(0) as u32;
    let w = (points.iter().map(|p| p.center[0]).max().unwrap() as u32 + 65).min(a.width()) - x0;
    let h = (points.iter().map(|p| p.center[1]).max().unwrap() as u32 + 65).min(a.height()) - y0;
    let image = RgbImage::from_fn(w * 3, h, |x, y| {
        let (i, j) = (x0 + x % w, y0 + y);
        let (p, q) = (a.get_pixel(i, j), b.get_pixel(i, j));
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => p[c],
            1 => q[c],
            _ => p[c].abs_diff(q[c]).saturating_mul(8),
        }))
    });
    let name = format!("{id}-x8.png");
    image.save(out.join(&name))?;
    Ok(name)
}

fn recipe(field: &str, amount: i32) -> Result<Recipe> {
    let r: Recipe = serde_json::from_value(json!({"version":2,"params":{(field):amount}}))?;
    r.validate()?;
    Ok(r)
}

fn preset_round_trip(out: &Path) -> Result<()> {
    let base = Recipe::default();
    let mut full = base.params;
    full.thigh = -100.;
    full.calf = -100.;
    full.slim_neck = -100.;
    let preset = EditPreset::capture_modular(
        "Body".into(),
        None,
        full,
        base.curves.clone(),
        PresetGroups::BODY_CLOTHES,
    )?;
    for amount in [0., 50., 100., 150.] {
        let (p, _) = preset.apply_with_strength(base.params, &base.curves, false, amount)?;
        let actual = [p.thigh, p.calf, p.slim_neck];
        qa::record(
            out,
            &format!("preset.{amount}"),
            "大腿、小腿和瘦脖子负档按预设强度插值",
            actual == [-amount.min(100.); 3],
            json!({"amount":amount,"actual":actual}),
        )?;
    }
    Ok(())
}

fn safety(s: &Session, r: &Recipe) -> Result<f32> {
    let (w, h, data) = s
        .compute_warp_grid(&Recipe::default().params, &r.params, 256, 256)?
        .context("live mesh missing")?;
    let mut min = f32::INFINITY;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = ((y * w + x) * 2) as usize;
            let j = i + 2 * w as usize;
            for (row, col) in [(i, i), (i, i + 2), (j, i), (j, i + 2)] {
                let dx = |c: usize| (data[row + 2 + c] - data[row + c]) * w as f32;
                let dy = |c: usize| (data[col + 2 * w as usize + c] - data[col + c]) * h as f32;
                let det = (1. + dx(0)) * (1. + dy(1)) - dx(1) * dy(0);
                ensure!(det.is_finite(), "non-finite grid");
                min = min.min(det);
            }
        }
    }
    Ok(min)
}

struct Sample<'a> {
    name: &'a str,
    out: &'a Path,
    off: &'a RgbaImage,
    gray: &'a GrayImage,
}

impl Sample<'_> {
    // Dropping masking strength until everything is still would also pass a
    // simple protection check. A torso edit must actually transport the prop.
    fn carried_object(
        &self,
        id: &str,
        on: &RgbaImage,
        gray: &GrayImage,
        amount: i32,
    ) -> Result<()> {
        let centers = match self.name {
            "DSC01881" => [
                (389, 500),
                (396, 570),
                (425, 606),
                (578, 613),
                (381, 809),
                (397, 792),
            ],
            "DSC04124" => [
                (397, 501),
                (408, 517),
                (413, 579),
                (408, 695),
                (545, 590),
                (370, 590),
            ],
            _ => return Ok(()),
        };
        let extent = if amount != 0 { [10, 94] } else { [24, 24] };
        let points = centers
            .into_iter()
            .map(|(x, y)| motion(self.gray, gray, x, y, extent))
            .collect::<Result<Vec<_>>>()?;
        let [dx, dy] = points[0].delta;
        let ok = points.iter().all(|m| {
            let [x, y] = m.delta;
            m.contrast >= 20
                && if amount == 0 {
                    x.abs() <= 1 && y.abs() <= 1
                } else {
                    m.residual_ratio < 0.85
                        && y * amount.signum() < -4
                        && x.abs_diff(dx) <= 2
                        && y.abs_diff(dy) <= 2
                }
        });
        let board = patch(self.out, &format!("{id}.prop"), self.off, on, &points)?;
        qa::record(
            self.out,
            &format!("{id}.prop"),
            if amount == 0 {
                "话筒网头、握柄及手卡端点保持原位"
            } else {
                "话筒和手卡跟随上身平移且内部相对位移不超过 2 px"
            },
            ok,
            json!({"board":board,"points":points}),
        )
    }

    fn forearm(&self, id: &str, on: &RgbaImage) -> Result<()> {
        // Red-blue contrast separates skin from the blue stage and shirt.
        let edges = |im: &RgbaImage, y| -> Result<[u32; 2]> {
            let outside = |&x: &u32| {
                let [r, _, b, _] = im.get_pixel(x, y).0;
                i16::from(r) - i16::from(b) < 10
            };
            let l = (400..=441)
                .rev()
                .find(outside)
                .context("missing left forearm edge")?
                + 1;
            let r = (441..485)
                .find(outside)
                .context("missing right forearm edge")?
                - 1;
            ensure!(l < 441 && r > 441, "invalid forearm span at row {y}");
            Ok([l, r])
        };
        let mut max_drift = 0;
        let mut spans = vec![];
        for y in 535..=560 {
            let (old, new) = (edges(self.off, y)?, edges(on, y)?);
            max_drift = max_drift
                .max(old[0].abs_diff(new[0]))
                .max(old[1].abs_diff(new[1]));
            spans.push((y, old, new));
        }
        qa::record(
            self.out,
            &format!("{id}.forearm"),
            "瘦腰不拉宽交叠前臂",
            max_drift <= 2,
            json!({"max_drift":max_drift,"rows":spans}),
        )
    }

    fn seam(&self, id: &str, b: &GrayImage) -> Result<()> {
        let edges = |im: &GrayImage| {
            (445..=458)
                .map(|y| (434..=452).min_by_key(|&x| im.get_pixel(x, y)[0]).unwrap())
                .collect::<Vec<_>>()
        };
        let (before, after) = (edges(self.gray), edges(b));
        let drift: Vec<_> = before
            .iter()
            .zip(&after)
            .map(|(&l, &r)| l.abs_diff(r))
            .collect();
        qa::record(
            self.out,
            &format!("{id}.led"),
            "肩膀旁 LED 屏竖缝保持笔直",
            drift.iter().all(|&v| v <= 1),
            json!({"before":before,"after":after,"drift":drift}),
        )
    }

    fn waistband(&self, id: &str, on: &GrayImage, amount: i32) -> Result<()> {
        // x=560 straddles a moving waistband and stationary LED lettering.
        // Match a five-pixel strip extending inwards, so a single blinking
        // LED column cannot win against the actual skin-to-cloth edge.
        let edge = |im: &GrayImage, x| {
            (596..=636)
                .map(|y| {
                    let contrast = (x..x + 5)
                        .map(|i| {
                            i32::from(im.get_pixel(i, y - 2)[0])
                                - i32::from(im.get_pixel(i, y + 2)[0])
                        })
                        .sum::<i32>()
                        / 5;
                    (contrast, y as i32)
                })
                .max()
                .unwrap()
        };
        let mut edges = Vec::new();
        let mut ok = true;
        for x in (560..=588).step_by(2) {
            let ((ca, ya), (cb, yb)) = (edge(self.gray, x), edge(on, x));
            ok &= ca.min(cb) >= 30 && (ya - yb) * amount.signum() >= 3;
            edges.push((x, ya, yb, ca, cb));
        }
        qa::record(
            self.out,
            &format!("{id}.seam"),
            "裙腰接缝的 15 个取样位置均沿正确方向移动",
            ok,
            json!({"edges":edges}),
        )
    }

    fn backdrop(&self, id: &str, on: &RgbaImage, amount: i32) -> Result<()> {
        let line = |im: &RgbaImage, x: u32| {
            (280..400).find(|&y| {
                (x - 2..=x + 2)
                    .filter(|&u| im.get_pixel(u, y)[0] > 165)
                    .count()
                    >= 3
            })
        };
        let mut drift = 0;
        let mut count = 0;
        for x in (292u32..474).step_by(2) {
            // Subject hair can cross the seam only during upward motion.
            if amount > 0 && x.abs_diff(382) <= 42 {
                continue;
            }
            let before = line(self.off, x).context("missing source seam")?;
            drift = drift.max(before.abs_diff(line(on, x).unwrap_or(0)));
            count += 1;
        }
        let mut white = 0;
        let mut blue = 0;
        for x in 337..429 {
            for y in 305..341 {
                white += usize::from(on.get_pixel(x, y)[0] > 165);
            }
            for y in 358..389 {
                let [r, _, b, _] = on.get_pixel(x, y).0;
                blue += usize::from(b >= 75 && i16::from(b) - i16::from(r) > 45);
            }
        }
        let board = format!("{id}.seam.png");
        image::imageops::crop_imm(on, 240, 275, 292, 175)
            .to_image()
            .save(self.out.join(&board))?;
        qa::record(
            self.out,
            &format!("{id}.backdrop"),
            "头顶屏幕接缝对齐，浅色墙面与蓝屏不串色",
            drift <= 1 && white == 0 && blue == 0,
            json!({"visible_columns":count,"max_drift":drift,"white_above":white,"blue_below":blue,"board":board}),
        )
    }

    fn neighbours(&self, on: &RgbaImage, b: &GrayImage, field: &str, value: i32) -> Result<()> {
        let id = format!("{}.{field}.{value}", self.name);
        let torso = matches!(field, "upperBodyLen" | "waistLen");
        if self.name == "DSC02636" && torso {
            self.backdrop(&id, on, value)?;
        }
        if self.name == "DSC08394" && torso && value < 0 {
            let hair = motion(self.gray, b, 486, 255, [12, 48])?;
            // The white hair loop originally touches the bottom of the
            // screen. Inspect the exposed blue wall up to the moved loop.
            let mut leak = 0;
            let bottom = 233 + hair.delta[1].clamp(0, 45) as u32;
            for y in 240..bottom {
                for x in 455..524 {
                    leak += usize::from(on.get_pixel(x, y)[0] > 156);
                }
            }
            let board = patch(
                self.out,
                &format!("{id}.wall"),
                self.off,
                on,
                std::slice::from_ref(&hair),
            )?;
            qa::record(
                self.out,
                &format!("{id}.wall"),
                "浅色发饰下移，新露出的蓝墙不带白色屏幕残片",
                hair.contrast >= 20
                    && hair.delta[1] >= 20
                    && hair.residual_ratio < 0.6
                    && leak == 0,
                json!({"loop":hair,"white":leak,"bottom":bottom,"board":board}),
            )?;
        }
        if matches!(self.name, "DSC01881" | "DSC04124") {
            self.carried_object(&id, on, b, if torso { value } else { 0 })?;
        }
        if self.name == "DSC08247" {
            if matches!(field, "shoulderWidth" | "rightShoulder" | "slimArm") || torso {
                self.seam(&id, b)?;
            }
            if field == "slimWaist" {
                self.forearm(&id, on)?;
            }
            if field == "waistLen" {
                self.waistband(&id, b, value)?;
            }
        }
        Ok(())
    }
}

fn observe(s: &mut Session, sample: &Sample<'_>, c: &Case, value: i32) -> Result<()> {
    let Sample {
        name,
        out,
        off,
        gray: a,
    } = *sample;
    let id = format!("{name}.{}.{value}", c.field);
    let r = recipe(&c.field, value)?;
    let on = qa::preview(s, &r, 1200)?;
    ensure!(
        on.dimensions() == off.dimensions(),
        "preview changed extent"
    );
    let b = luminance(&on);
    let mut points = vec![];
    let mut moved = true;
    for &(x, y, ux, uy) in &c.points {
        let m = motion(a, &b, x, y, [40; 2])?;
        let [dx, dy] = m.delta;
        let progress = (dx as f32 * ux + dy as f32 * uy) * value.signum() as f32;
        moved &= m.contrast >= 20
            && progress > 0.
            && m.residual_ratio < 0.90
            && dx.abs() < 40
            && dy.abs() < 40;
        points.push(m);
    }
    ensure!(!points.is_empty());
    let board = patch(out, &id, off, &on, &points)?;
    qa::record(
        out,
        &format!("{id}.motion"),
        &format!("{} · {}", c.label, c.axis_note),
        moved,
        json!({"board":board,"points":points}),
    )?;
    let [x0, y0, x1, y1] = c.protected;
    ensure!(x1 <= on.width() && y1 <= on.height() && x1 > x0 && y1 > y0);
    let mut peak = 0u8;
    for y in y0..y1 {
        for x in x0..x1 {
            for ch in 0..3 {
                peak = peak.max(on.get_pixel(x, y)[ch].abs_diff(off.get_pixel(x, y)[ch]));
            }
        }
    }
    let alpha = off
        .pixels()
        .zip(on.pixels())
        .filter(|(p, q)| p[3] != q[3])
        .count();
    qa::record(
        out,
        &format!("{id}.protected"),
        "固定保护区与不透明度",
        peak < 3 && alpha == 0,
        json!({"rectangle":c.protected,"peak":peak,"alpha":alpha}),
    )?;
    let min = safety(s, &r)?;
    qa::record(
        out,
        &format!("{id}.grid"),
        "拖动网格无折叠",
        min > 0.,
        json!({"min_det":min}),
    )?;
    sample.neighbours(&on, &b, &c.field, value)
}

fn mixed_export(s: &mut Session, out: &Path, path: &Path) -> Result<()> {
    let mut mixed = recipe("upperBodyLen", -65)?;
    mixed.params.shoulder_width = 45.;
    mixed.params.face_slim = 50.;
    let (w, h) = image::image_dimensions(path)?;
    let live = qa::preview(s, &mixed, w.max(h))?;
    let file = out.join("mixed-native.png");
    s.export(
        &mixed,
        ExportOptions {
            format: "png".into(),
            path: file.clone(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let saved = image::open(file)?.into_rgba8();
    let changed = saved
        .pixels()
        .zip(live.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        "mixed.export",
        "上半身长、肩宽与瘦脸组合的原尺寸预览及 PNG 完全一致",
        live.dimensions() == (w, h) && saved == live,
        json!({"preview":live.dimensions(),"export":saved.dimensions(),"mismatch":changed}),
    )
}

#[test]
#[ignore = "requires six local photos, CPU ORT and wgpu"]
fn local_shape() -> Result<()> {
    qa::run("local_shape", |out| {
        let photos: Vec<Photo> =
            serde_json::from_str(include_str!("../acceptance/body_points.json"))?;
        let mut fields = BTreeSet::new();
        preset_round_trip(out)?;
        let mut session = None;
        for photo in photos {
            let name = &photo.photo;
            let path = qa::photo(&format!("{name}.jpg"))?;
            ensure!(
                format!("{:x}", Sha256::digest(std::fs::read(&path)?)) == photo.sha256,
                "changed input {name}"
            );
            if let Some(s) = &mut session {
                Session::open(s, &path)?;
            } else {
                session = Some(qa::session(&path)?);
            }
            let s = session.as_mut().unwrap();
            s.analyze(false)?;
            let off = qa::preview(s, &Recipe::default(), 1200)?;
            let a = luminance(&off);
            let sample = Sample {
                name,
                out,
                off: &off,
                gray: &a,
            };
            for c in &photo.cases {
                fields.insert(c.field.clone());
                if c.signed {
                    observe(s, &sample, c, -100)?;
                }
                observe(s, &sample, c, 100)?;
            }
            let extra: &[(&str, bool)] = match name.as_str() {
                "DSC01881" | "DSC04124" => &[
                    ("upperBodyLen", true),
                    ("waistLen", true),
                    ("littleHead", true),
                    ("chestLift", false),
                    ("chestEnlarge", true),
                ],
                "DSC08247" => &[("rightShoulder", false), ("slimWaist", false)],
                "DSC08394" => &[("upperBodyLen", true), ("waistLen", true)],
                _ => &[],
            };
            for &(field, signed) in extra {
                for &value in if signed { &[-100, 100][..] } else { &[100][..] } {
                    let on = qa::preview(s, &recipe(field, value)?, 1200)?;
                    ensure!(on.dimensions() == off.dimensions());
                    sample.neighbours(&on, &luminance(&on), field, value)?;
                }
            }
            if name == "DSC01881" {
                mixed_export(s, out, &path)?;
            }
            if name == "DSC06401" {
                let on = qa::preview(s, &recipe("bodyHeight", 100)?, 1200)?;
                qa::record(
                    out,
                    "height.partial",
                    "没有可见脚踝的半身照不把手腕当作鞋底",
                    on == off,
                    json!({"sample":name}),
                )?;
            }
            let reset = qa::preview(s, &Recipe::default(), 1200)?;
            qa::record(
                out,
                &format!("{name}.reset"),
                "清零后逐像素恢复",
                reset == off,
                Value::Null,
            )?;
        }
        ensure!(fields.len() == 16, "missing local body contracts");
        Ok(())
    })
}
