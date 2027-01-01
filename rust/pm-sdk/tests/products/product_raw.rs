//! Camera-specific controls on the desktop RAW defaults, through the public SDK.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::{
    project::PhotoEntry,
    sony_sr2::{self, CreativeLookIlluminant, SonyLookCode},
};
use pm_sdk::{Backend, LoadedPhotoInfo, Recipe, SdkConfig, Session};
use serde::Serialize;
use serde_json::json;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const EDGE: u32 = 640;

// A self-contained DNG Camera Profile for this fixture. ForwardMatrix1 has D50 row
// sums and BaselineExposureOffset is +3/4 stop, giving an independent sign oracle.
fn write_dcp(out: &Path) -> Result<PathBuf> {
    let folder = out.join("profile");
    fs::create_dir(&folder)?;
    let path = folder.join("bright.dcp");
    let mut bytes = b"IIRC".to_vec();
    bytes.extend(8u32.to_le_bytes());
    let model = b"SONY ILCE-7CM2\0";
    let name = b"RAW QA\0";
    let tags = [
        (0xC614u16, 2u16, model.len() as u32, model.to_vec()),
        (0xC65A, 3, 1, 21u16.to_le_bytes().to_vec()),
        (0xC6F8, 2, name.len() as u32, name.to_vec()),
        (
            0xC714,
            10,
            9,
            [6000, 2750, 892, 1900, 7500, 600, 350, 1150, 6752]
                .into_iter()
                .flat_map(|v: i32| [v, 10000].into_iter().flat_map(i32::to_le_bytes))
                .collect(),
        ),
        (
            0xC7A5,
            10,
            1,
            [3i32, 4].into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
    ];
    bytes.extend((tags.len() as u16).to_le_bytes());
    let start = 14 + 12 * tags.len();
    let mut tail = vec![];
    for (tag, ty, n, mut data) in tags {
        bytes.extend(tag.to_le_bytes());
        bytes.extend(ty.to_le_bytes());
        bytes.extend(n.to_le_bytes());
        if data.len() <= 4 {
            data.resize(4, 0);
            bytes.extend(data);
        } else {
            bytes.extend(((start + tail.len()) as u32).to_le_bytes());
            tail.extend(data);
            if tail.len() % 2 == 1 {
                tail.push(0);
            }
        }
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(tail);
    fs::write(&path, bytes)?;
    Ok(path)
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Color {
    warmth: f64,
    magenta: f64,
    chroma: f64,
    luma: f64,
    alpha_errors: usize,
}

fn color(frame: &RgbaImage) -> Color {
    let mut sum = [0i64; 3];
    let mut chroma = 0u64;
    let mut alpha_errors = 0;
    for &[r, g, b, a] in frame.as_raw().as_chunks::<4>().0 {
        sum[0] += i64::from(r);
        sum[1] += i64::from(g);
        sum[2] += i64::from(b);
        chroma += u64::from(r.max(g).max(b) - r.min(g).min(b));
        alpha_errors += usize::from(a != 255);
    }
    let n = f64::from(frame.width() * frame.height());
    let [r, g, b] = sum.map(|s| s as f64 / n);
    Color {
        warmth: r - b,
        magenta: (r + b) * 0.5 - g,
        chroma: chroma as f64 / n,
        luma: 0.299 * r + 0.587 * g + 0.114 * b,
        alpha_errors,
    }
}

fn diff(a: &RgbaImage, b: &RgbaImage) -> f64 {
    if a.dimensions() != b.dimensions() {
        return f64::INFINITY;
    }
    let sum: u64 = a
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_raw().as_chunks::<4>().0)
        .map(|(p, q)| {
            u64::from(p[0].abs_diff(q[0]))
                + u64::from(p[1].abs_diff(q[1]))
                + u64::from(p[2].abs_diff(q[2]))
        })
        .sum();
    sum as f64 / (f64::from(a.width() * a.height()) * 3.)
}

fn peak(a: &RgbaImage, b: &RgbaImage) -> u8 {
    a.as_raw()
        .iter()
        .zip(b.as_raw())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn save_pair(out: &Path, id: &str, base: &RgbaImage, frame: &RgbaImage) -> Result<()> {
    ensure!(
        base.dimensions() == frame.dimensions(),
        "geometry changed in {id}"
    );
    frame.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(base.width(), base.height(), |x, y| {
        let a = base.get_pixel(x, y);
        let b = frame.get_pixel(x, y);
        Rgb(std::array::from_fn(|c| {
            a[c].abs_diff(b[c]).saturating_mul(8)
        }))
    })
    .save(out.join(format!("{id}.diff8.png")))?;
    Ok(())
}

// A flat patch of sky and the eyes/mouth are positioned from the original framing,
// independently of the denoised pixels. Use the same sensor-scale regions at all strengths.
fn region(s: &mut Session, r: &Recipe, x: u32, y: u32, n: u32) -> Result<RgbaImage> {
    let f = s.render_region(r, x, y, n, n, false)?;
    ensure!(
        (f.origin_x, f.origin_y, f.pixel_width, f.pixel_height) == (x, y, n, n),
        "RAW ROI shifted"
    );
    RgbaImage::from_raw(n, n, f.rgba).context("invalid RAW ROI")
}

fn luma(img: &RgbaImage, x: u32, y: u32) -> f64 {
    let p = img.get_pixel(x, y);
    (77. * f64::from(p[0]) + 150. * f64::from(p[1]) + 29. * f64::from(p[2])) / 256.
}

fn noise(img: &RgbaImage) -> f64 {
    let mut total = 0.;
    for y in 1..img.height() - 1 {
        for x in 1..img.width() - 1 {
            let avg = (luma(img, x - 1, y)
                + luma(img, x + 1, y)
                + luma(img, x, y - 1)
                + luma(img, x, y + 1))
                * 0.25;
            total += (luma(img, x, y) - avg).abs();
        }
    }
    total / f64::from((img.width() - 2) * (img.height() - 2))
}

// Measure only structures selected by the unedited frame. A blurred or spatially
// shifted face can reduce noise while failing the independent strong-edge check.
fn edge_fidelity(base: &RgbaImage, edited: &RgbaImage) -> (usize, f64, f64) {
    let (mut count, mut aa, mut ab, mut bb) = (0, 0., 0., 0.);
    for y in (4..base.height() - 4).step_by(2) {
        for x in (4..base.width() - 4).step_by(2) {
            for (dx, dy) in [(4, 0), (0, 4)] {
                let slope = |img| luma(img, x + dx, y + dy) - luma(img, x - dx, y - dy);
                let a = slope(base);
                if a.abs() < 25. {
                    continue;
                }
                let b = slope(edited);
                aa += a * a;
                ab += a * b;
                bb += b * b;
                count += 1;
            }
        }
    }
    (count, ab / (aa * bb).sqrt(), (bb / aa).sqrt())
}

struct Photo<'a> {
    out: &'a Path,
    id: &'static str,
    info: LoadedPhotoInfo,
    recipe: Recipe,
    base: RgbaImage,
}

impl<'a> Photo<'a> {
    fn open(s: &mut Session, out: &'a Path, id: &'static str, path: &Path) -> Result<Self> {
        let info = s.open_for_preview(path)?;
        let recipe = Recipe {
            params: PhotoEntry::new(path.into()).params,
            ..Recipe::default()
        };
        let base = qa::preview(s, &recipe, EDGE)?;
        base.save(out.join(format!("{id}.base.png")))?;
        let c = color(&base);
        let wb_ok = info.as_shot_wb.as_deref().is_some_and(|v| {
            v.len() == 2 && (1500.0..=25000.0).contains(&v[0]) && v[1].is_finite()
        });
        qa::record(
            out,
            &format!("{id}.source"),
            "RAW 解码、拍摄白平衡与桌面初始值",
            info.is_raw
                && wb_ok
                && info.height > 6000
                && info.width > 4000
                && recipe.params.color_noise == 25.
                && c.alpha_errors == 0
                && c.chroma > 3.
                && (25.0..230.0).contains(&c.luma),
            json!({"camera":info.camera_model, "source":info.source_sha256, "iso":info.iso, "size":[info.width,info.height], "preview":base.dimensions(),"color":c, "wb":info.as_shot_wb,"rawNoise":recipe.params.color_noise,"looks":info.sony_sr2,"backend":s.capabilities().renderer_identity}),
        )?;
        Ok(Self {
            out,
            id,
            info,
            recipe,
            base,
        })
    }

    fn render(&self, s: &mut Session, edit: impl FnOnce(&mut Recipe)) -> Result<RgbaImage> {
        let mut r = self.recipe.clone();
        edit(&mut r);
        let img = qa::preview(s, &r, EDGE)?;
        ensure!(
            img.dimensions() == self.base.dimensions(),
            "RAW geometry changed"
        );
        Ok(img)
    }

    fn reset(&self, s: &mut Session, control: &str) -> Result<()> {
        let img = self.render(s, |_| {})?;
        qa::record(
            self.out,
            &format!("{}.{}.reset", self.id, control),
            "清除调整后逐像素恢复原始预览",
            img == self.base,
            json!({"mae":diff(&self.base,&img),"peak":peak(&self.base,&img)}),
        )
    }

    fn wb(&self, s: &mut Session) -> Result<()> {
        let mut classic = None;
        for model in [0, 1] {
            let key = if model == 0 { "classic" } else { "ohno" };
            let mut frames = Vec::new();
            for (k, t) in [
                (3000., 0.),
                (5500., 0.),
                (9500., 0.),
                (5500., -55.),
                (5500., 55.),
            ] {
                frames.push(self.render(s, |r| {
                    r.params.kelvin = k;
                    r.params.tint = t;
                    r.params.wb_model_version = model;
                })?);
            }
            let v = frames.iter().map(color).collect::<Vec<_>>();
            let edges = frames
                .iter()
                .map(|frame| edge_fidelity(&self.base, frame))
                .collect::<Vec<_>>();
            qa::record(
                self.out,
                &format!("{}.wb.{key}.structure", self.id),
                "大幅白平衡调整保持原始强边缘位置与方向",
                edges
                    .iter()
                    .all(|&(n, cos, gain)| n > 500 && cos > 0.7 && (0.4..1.8).contains(&gain)),
                json!({"count_cos_gain":edges}),
            )?;
            qa::record(
                self.out,
                &format!("{}.wb.{key}.kelvin", self.id),
                "绝对色温从冷到暖，红蓝差逐档增加",
                v[1].warmth > v[0].warmth + 5.
                    && v[2].warmth > v[1].warmth + 5.
                    && v.iter().all(|c| c.alpha_errors == 0),
                json!({"kelvin":[3000,5500,9500],"color":&v[..3]}),
            )?;
            qa::record(
                self.out,
                &format!("{}.wb.{key}.tint", self.id),
                "固定色温下，色调从绿向洋红变化",
                v[1].magenta > v[3].magenta + 2. && v[4].magenta > v[1].magenta + 2.,
                json!({"kelvin":5500,"tint":[-55,0,55],"color":[v[3],v[1],v[4]]}),
            )?;
            if let Some(ref before) = classic {
                let change = diff(before, &frames[4]);
                qa::record(
                    self.out,
                    &format!("{}.wb.model", self.id),
                    "同一色温和色调切换经典与 CIE Ohno 算法",
                    change > 0.1,
                    json!({"mae":change, "kelvin":5500,"tint":55}),
                )?;
            } else {
                save_pair(
                    self.out,
                    &format!("{}.wb.cool", self.id),
                    &self.base,
                    &frames[0],
                )?;
                save_pair(
                    self.out,
                    &format!("{}.wb.warm", self.id),
                    &self.base,
                    &frames[2],
                )?;
                classic = Some(frames.swap_remove(4));
            }
        }
        if let Some([k, t]) = self.info.as_shot_wb.as_deref() {
            let shot = self.render(s, |r| {
                r.params.kelvin = *k as f32;
                r.params.tint = *t as f32;
            })?;
            qa::record(
                self.out,
                &format!("{}.wb.as_shot", self.id),
                "拍摄原样与显式机身色温、色调一致",
                shot == self.base,
                json!({"kelvin":k,"tint":t,"mae":diff(&shot,&self.base)}),
            )?;
            let delta = if *t < 0. { 25. } else { -25. };
            let offset = self.render(s, |r| r.params.tint = delta)?;
            let manual = self.render(s, |r| {
                r.params.kelvin = *k as f32;
                r.params.tint = (*t as f32 + delta).clamp(-100., 100.);
            })?;
            qa::record(
                self.out,
                &format!("{}.wb.offset", self.id),
                "按拍摄色温调色调时保留机身原始偏移",
                offset == manual && diff(&offset, &self.base) > 1.,
                json!({"offset":delta,"manual_mae":diff(&offset,&manual),"change":diff(&offset,&self.base)}),
            )?;
        }
        let mut measurements = vec![];
        let mut day = None;
        let mut tungsten = None;
        let mut shade = None;
        for preset in &self.info.wb_presets {
            let frame = self.render(s, |r| {
                r.params.kelvin = preset.kelvin.clamp(2000., 12500.);
                r.params.tint = preset.tint.clamp(-100., 100.);
            })?;
            let c = color(&frame);
            measurements.push(json!({"preset":preset.name,"kelvin":preset.kelvin,"tint":preset.tint,"color":c,"mae":diff(&self.base,&frame)}));
            match preset.name.as_str() {
                "Daylight" => day = Some(c.warmth),
                "Tungsten" => tungsten = Some(c.warmth),
                "Shade" => shade = Some(c.warmth),
                _ => {}
            }
        }
        let order = matches!((tungsten,day,shade),(Some(t),Some(d),Some(h)) if t+5.<d && d+1.<h);
        qa::record(
            self.out,
            &format!("{}.wb.presets", self.id),
            "机身白平衡预设从钨丝灯、日光到阴影依次变暖",
            order,
            json!({"presets":measurements, "warmth":[tungsten,day,shade]}),
        )?;
        self.reset(s, "wb")
    }

    fn profiles(&self, s: &mut Session) -> Result<()> {
        // Check preset identity against equivalent manual slider edits on the same RAW.
        for (id, label) in [
            (1, "中性"),
            (2, "鲜艳"),
            (3, "风景"),
            (4, "人像"),
            (5, "单色"),
        ] {
            let full = self.render(s, |r| r.params.profile_id = id as f32)?;
            let manual = self.render(s, |r| {
                let p = &mut r.params;
                match id {
                    1 => {
                        p.contrast = -18.;
                        p.saturation = -10.;
                        p.highlights = -10.;
                        p.shadows = 8.;
                    }
                    2 => {
                        p.contrast = 16.;
                        p.saturation = 14.;
                        p.vibrance = 14.;
                        p.blacks = -6.;
                    }
                    3 => {
                        p.contrast = 10.;
                        p.vibrance = 10.;
                        p.hsl[3][1] = 14.;
                        p.hsl[4][1] = 10.;
                        p.hsl[5][1] = 14.;
                        p.hsl[5][2] = -6.;
                        p.clarity = 6.;
                    }
                    4 => {
                        p.contrast = -6.;
                        p.hsl[1][1] = -8.;
                        p.hsl[1][2] = 6.;
                        p.hsl[0][1] = -5.;
                        p.texture = -6.;
                    }
                    5 => {
                        p.bw_enabled = 1.;
                        p.contrast = 8.;
                    }
                    _ => unreachable!(),
                }
            })?;
            let d = diff(&self.base, &full);
            let c = color(&full);
            let baseline = color(&self.base);
            let correct = match id {
                // Contrast and shadow offsets move luma too. Normalize chroma so
                // lifted dark pixels do not masquerade as increased saturation.
                1 => c.chroma / c.luma < baseline.chroma / baseline.luma,
                2 => c.chroma / c.luma > baseline.chroma / baseline.luma,
                5 => c.chroma < 1.,
                _ => true,
            };
            let key = format!("{}.profile.{id}", self.id);
            qa::record(
                self.out,
                &key,
                &format!("内置{label}配置与对应手调效果一致"),
                d > 0.15 && diff(&manual, &full) < 0.05 && c.alpha_errors == 0 && correct,
                json!({"id":id,"mae":d,"vs_manual":diff(&manual,&full),"color":c}),
            )?;
            save_pair(self.out, &key, &self.base, &full)?;
            if id == 2 || id == 5 {
                let mut curve = vec![];
                for amount in [0., 50., 100., 200.] {
                    let img = self.render(s, |r| {
                        r.params.profile_id = id as f32;
                        r.params.profile_amount = amount;
                    })?;
                    curve.push(diff(&self.base, &img));
                }
                qa::record(
                    self.out,
                    &format!("{key}.amount"),
                    &format!("{label}配置归零无残留，半量与满量可区分"),
                    curve[0] == 0.
                        && curve[1] > 0.1
                        && curve[1] < curve[2]
                        && curve[2] == d
                        && curve[3] > curve[2],
                    json!({"amount":[0,50,100,200],"mae":curve}),
                )?;
            }
        }
        self.reset(s, "profile")
    }

    fn looks(&self, s: &mut Session, native: bool) -> Result<()> {
        let mut prior = Vec::new();
        let kind = if native { "机身" } else { "跨机" };
        for code in SonyLookCode::ALL {
            if matches!(code, SonyLookCode::Fl2 | SonyLookCode::Fl3) {
                continue;
            }
            let look = |s: &mut Session, strength: f32| {
                self.render(s, |r| {
                    r.params.creative_look_id = code.id() as f32;
                    r.params.creative_look_strength = strength;
                })
            };
            let full = look(s, 100.)?;
            let c = color(&full);
            let baseline = color(&self.base);
            let semantic = match code {
                SonyLookCode::Bw => c.chroma < 2.,
                SonyLookCode::Se => c.warmth > 2. && c.chroma > 2.,
                SonyLookCode::St => (c.luma - baseline.luma).abs() < 18.,
                _ => c.chroma > 3.,
            };
            let key = format!("{}.look.{}", self.id, code.code().to_ascii_lowercase());
            let active = diff(&self.base, &full);
            let nearest = prior
                .iter()
                .map(|img| diff(img, &full))
                .fold(active, f64::min);
            let (n, cos, gain) = edge_fidelity(&self.base, &full);
            qa::record(
                self.out,
                &key,
                &format!("{kind}外观 {} 生效并区别于其他外观", code.label_zh()),
                semantic
                    && nearest > 0.05
                    && active > 0.15
                    && c.alpha_errors == 0
                    && (c.luma - baseline.luma).abs() < 45.
                    && n > 500
                    && cos > 0.8
                    && (0.4..1.8).contains(&gain),
                json!({"id":code.id(),"mae":active,"nearest":nearest,"color":c,"edges":n,"cos":cos,"gain":gain}),
            )?;
            save_pair(self.out, &key, &self.base, &full)?;
            if code == SonyLookCode::Vv2 {
                let zero = look(s, 0.)?;
                let half = look(s, 50.)?;
                let ratio = diff(&self.base, &half) / active;
                let replay = look(s, 100.)?;
                qa::record(
                    self.out,
                    &format!("{key}.strength"),
                    "外观零强度精确旁路，半量在两端之间，满量复现",
                    zero == self.base
                        && (0.25..0.8).contains(&ratio)
                        && diff(&half, &full) < active
                        && replay == full,
                    json!({"zero":diff(&zero,&self.base),"ratio":ratio,"mae_to_full":diff(&half,&full),"replay":diff(&replay,&full)}),
                )?;
            }
            prior.push(full);
        }
        let illum = |s: &mut Session, k: f32, mode: CreativeLookIlluminant| {
            self.render(s, |r| {
                r.params.creative_look_id = SonyLookCode::Fl.id() as f32;
                r.params.creative_look_illuminant = mode.as_f32();
                r.params.kelvin = k;
            })
        };
        for (k, expected, other) in [
            (
                2600.,
                CreativeLookIlluminant::Warm,
                CreativeLookIlluminant::Daylight,
            ),
            (
                11000.,
                CreativeLookIlluminant::Daylight,
                CreativeLookIlluminant::Warm,
            ),
        ] {
            let auto = illum(s, k, CreativeLookIlluminant::Auto)?;
            let anchor = illum(s, k, expected)?;
            let opposite = illum(s, k, other)?;
            let fluorescent = illum(s, k, CreativeLookIlluminant::Fluorescent)?;
            let delta = diff(&anchor, &opposite);
            let tube = diff(&anchor, &fluorescent).min(diff(&opposite, &fluorescent));
            qa::record(
                self.out,
                &format!("{}.look.illuminant.{k}", self.id),
                &format!(
                    "FL 自动光源在 {k} K 对齐{}，与其他光源可区分",
                    expected.label_zh()
                ),
                diff(&auto, &anchor) < 0.01 && delta > 0.03 && tube > 0.03,
                json!({"kelvin":k,"auto_vs_anchor":diff(&auto,&anchor),"day_vs_warm":delta,"fluorescent_nearest":tube}),
            )?;
        }
        self.reset(s, "look")
    }

    fn dcp(&self, s: &mut Session) -> Result<()> {
        let file = write_dcp(self.out)?;
        let dirs = [self.out.join("profile")];
        let catalog = pm_engine::dcp::scan_dcp_directories(
            &dirs,
            &self.info.camera_make,
            &self.info.camera_model,
        );
        let other = pm_engine::dcp::scan_dcp_directories(&dirs, "Canon", "Canon EOS R5m2");
        qa::record(
            self.out,
            "sony.dcp.match",
            "识别同机型 DCP，跨机型标记不匹配",
            catalog.len() == 1 && catalog[0].matched && other.len() == 1 && !other[0].matched,
            json!({"camera":self.info.camera_model,"matched":catalog.first().map(|p|p.matched),"other":other.first().map(|p|p.matched)}),
        )?;
        let mut curve = vec![];
        let mut selected = true;
        let mut zero = None;
        for amount in [100., 50., 0., 200.] {
            let frame = self.render(s, |r| {
                r.dcp_profile_path = Some(file.clone());
                r.params.profile_amount = amount;
            })?;
            selected &= s.selected_dcp_profile().as_ref() == Some(&file);
            if amount == 0. {
                zero = Some(peak(&self.base, &frame));
                save_pair(self.out, "sony.dcp.zero", &self.base, &frame)?;
            }
            curve.push((
                diff(&self.base, &frame),
                color(&frame).luma - color(&self.base).luma,
            ));
            if amount == 100. {
                save_pair(self.out, "sony.dcp", &self.base, &frame)?;
            }
        }
        qa::record(
            self.out,
            "sony.dcp.amount",
            "正曝光偏移 DCP 的数量、提亮方向和归零旁路",
            selected
                && curve[2].0 == 0.
                && curve[1].1 > 1.
                && curve[1].1 < curve[0].1
                && curve[0].1 < curve[3].1,
            json!({"selected":selected,"amount":[100,50,0,200],"mae_and_luma_shift":curve,"zero_peak":zero}),
        )?;
        self.reset(s, "dcp")?;
        let mut custom = self.recipe.clone();
        custom.curves[0] = vec![(0., 0.), (0.5, 0.75), (1., 1.)];
        let curved = qa::preview(s, &custom, EDGE)?;
        custom.dcp_profile_path = Some(file.clone());
        let combined = qa::preview(s, &custom, EDGE)?;
        custom.dcp_profile_path = None;
        let restored = qa::preview(s, &custom, EDGE)?;
        qa::record(
            self.out,
            "sony.dcp.keep_curve",
            "载入及清除相机配置后保留已调整曲线",
            diff(&self.base, &curved) > 1. && diff(&curved, &combined) > 1. && restored == curved,
            json!({"curve_mae":diff(&self.base,&curved),"profile_mae":diff(&curved,&combined),
                "reset_mae":diff(&curved,&restored),"reset_peak":peak(&curved,&restored)}),
        )?;
        save_pair(self.out, "sony.dcp.keep_curve", &curved, &restored)?;
        curved.save(self.out.join("sony.dcp.curved.png"))?;
        let broken = self.out.join("profile/truncated.dcp");
        fs::write(&broken, b"IIRC")?;
        let error = self
            .render(s, |r| r.dcp_profile_path = Some(broken))
            .err()
            .map(|e| format!("{e:#}"));
        let restored = self.render(s, |_| {})?;
        qa::record(
            self.out,
            "sony.dcp.invalid",
            "损坏的 DCP 显式报错，恢复后无残留",
            error.as_deref().is_some_and(|e| e.contains("DCP"))
                && s.selected_dcp_profile().is_none()
                && self.base == restored,
            json!({"error":error,"mae":diff(&self.base,&restored)}),
        )
    }

    fn denoise(&self, s: &mut Session) -> Result<()> {
        qa::record(
            self.out,
            &format!("{}.denoise.ready", self.id),
            "Bayer 原生降噪可用",
            self.info.raw_denoise_ready,
            json!({"reason":self.info.raw_denoise_unavailable_reason}),
        )?;
        if !self.info.raw_denoise_ready {
            return Ok(());
        }
        let x = self.info.width * 43 / 100 - 512;
        let y = self.info.height * 30 / 100 - 512;
        let sx = self.info.width * 42 / 100 - 128;
        let sy = self.info.height * 8 / 100 - 128;
        let face = region(s, &self.recipe, x, y, 1024)?;
        let sky = region(s, &self.recipe, sx, sy, 256)?;
        face.save(self.out.join("sony.face.0.png"))?;
        sky.save(self.out.join("sony.sky.0.png"))?;
        let mut levels = vec![noise(&sky)];
        let mut changes = vec![];
        for amount in [50., 100.] {
            let mut r = self.recipe.clone();
            r.params.ai_denoise_amount = amount;
            let detail = region(s, &r, x, y, 1024)?;
            let flat = region(s, &r, sx, sy, 256)?;
            let raw = s.revision_snapshot()?.and_then(|p| p.sdk.raw);
            let (edges, cos, gain) = edge_fidelity(&face, &detail);
            let c = color(&detail);
            let orig = color(&face);
            let drift = (c.luma - orig.luma)
                .abs()
                .max((c.warmth - orig.warmth).abs())
                .max((c.magenta - orig.magenta).abs());
            qa::record(
                self.out,
                &format!("sony.denoise.{amount}.protect"),
                "原生降噪保留眼唇边缘、色彩与亮度",
                edges >= 1000
                    && cos >= 0.95
                    && (0.85..1.15).contains(&gain)
                    && drift < 3.
                    && c.alpha_errors == 0,
                json!({"amount":amount,"roi":[x,y,1024,1024],"edges":edges,"cos":cos,"gain":gain,"drift":drift,
                    "before":orig,"after":c}),
            )?;
            qa::record(
                self.out,
                &format!("sony.denoise.{amount}.model"),
                "原生降噪结果绑定真实模型和所选强度",
                raw.as_ref()
                    .is_some_and(|m| m.amount == amount / 100. && m.weights_sha256 != [0; 32]),
                json!({"recipe":amount,"amount":raw.as_ref().map(|m|m.amount),
                    "weights":raw.as_ref().map(|m|m.weights_sha256),"session":raw.as_ref().map(|m|m.model_session)}),
            )?;
            save_pair(self.out, &format!("sony.face.{amount}"), &face, &detail)?;
            save_pair(self.out, &format!("sony.sky.{amount}"), &sky, &flat)?;
            levels.push(noise(&flat));
            changes.push(diff(&face, &detail));
        }
        qa::record(
            self.out,
            "sony.denoise.effect",
            "提高原生降噪强度，平坦天空区域亮度高频依次下降",
            levels[0] > 0.25
                && levels[0] > levels[1]
                && levels[1] > levels[2]
                && levels[2] < levels[0] * 0.85
                && changes[0] > 0.05
                && changes[1] > changes[0],
            json!({"roi":[sx,sy,256,256],"amount":[0,50,100],"luma_noise":levels,"face_mae":changes}),
        )?;
        let restored = region(s, &self.recipe, x, y, 1024)?;
        let restored_sky = region(s, &self.recipe, sx, sy, 256)?;
        qa::record(
            self.out,
            "sony.denoise.reset",
            "原生降噪清零恢复原始像素",
            restored == face && restored_sky == sky,
            json!({"face_mae":diff(&face,&restored),"sky_mae":diff(&sky,&restored_sky)}),
        )
    }
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn raw() -> Result<()> {
    qa::run("raw", |out| {
        let dir = env::var_os("PM_QA_RAW_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                let path = PathBuf::from(env::var_os("PM_QA_IMAGES_DIR")?);
                Some(path.parent()?.parent()?.to_owned())
            })
            .context("set PM_QA_RAW_DIR to example-arw")?;
        // This executable has one case. Isolate its library before initializing any SDK workers.
        let looks = out.join("looks");
        env::set_var("PIXELMASTER_CAMERA_LOOKS_DIR", &looks);
        ensure!(
            sony_sr2::camera_looks_dir() == looks && !looks.exists(),
            "expected a fresh private look library"
        );
        let mut config = SdkConfig::from_environment()?;
        config.backend = Backend::Cpu;
        let mut session = Session::new(config)?;
        let s = &mut session;
        let arw = dir.join("DSC08947.ARW");
        let sony = Photo::open(s, out, "sony", &arw)?;
        sony.wb(s)?;
        sony.profiles(s)?;
        sony.looks(s, true)?;
        sony.dcp(s)?;
        if let Err(e) = sony.denoise(s) {
            qa::record(
                out,
                "sony.denoise.execute",
                "原生降噪实际执行",
                false,
                json!({"error":format!("{e:#}")}),
            )?;
        }
        let canon = Photo::open(s, out, "canon", &dir.join("383A0158.CR3"))?;
        // On this rotated 45 MP shot, an incomplete GPU CFA conversion used to
        // split the picture at approximately 75% width. Compare full-height
        // column means so local edges and foreground colours cannot dominate.
        let w = canon.base.width();
        let magenta = |x| {
            let sum: i64 = (0..canon.base.height())
                .map(|y| {
                    let [r, g, b, _] = canon.base[(x, y)].0;
                    i64::from(r) + i64::from(b) - 2 * i64::from(g)
                })
                .sum();
            sum as f64 / (2. * f64::from(canon.base.height()))
        };
        let jump = (w * 7 / 10..w * 8 / 10)
            .map(|x| (magenta(x + 4) - magenta(x - 4)).abs())
            .fold(0., f64::max);
        let cast = color(&canon.base).magenta;
        qa::record(
            out,
            "canon.sensor_continuity",
            "佳能高像素原片无整幅紫绿分界与严重偏色",
            jump < 12. && cast.abs() < 30.,
            json!({"magenta_jump_8px":jump,"magenta_mean":cast,"x_fraction":[0.7,0.8],
                   "max_jump":12,"max_abs_mean":30}),
        )?;
        canon.wb(s)?;
        let donor = sony_sr2::import_donor_arw(&arw)?;
        let available = sony_sr2::available_donor_looks();
        let native = sony.info.sony_sr2.as_ref();
        qa::record(
            out,
            "sony.look.library",
            "识别索尼拍摄外观与十款机身外观，佳能仅用隔离导入库",
            native.is_some_and(|m| {
                m.shot_look.as_deref() == Some("VV2") && m.native_looks.len() == 10
            }) && canon.info.sony_sr2.is_none()
                && donor.looks.len() == 10
                && available.len() == 10,
            json!({"native":native,"canon":canon.info.sony_sr2,"imported":donor}),
        )?;
        canon.looks(s, false)?;
        let removed = sony_sr2::remove_donor_camera(&donor.id)?;
        let none = sony_sr2::available_donor_looks().is_empty();
        let off = canon.render(s, |r| {
            r.params.creative_look_id = SonyLookCode::Vv2.id() as f32
        })?;
        qa::record(
            out,
            "canon.look.remove",
            "移除跨机外观库后不沿用缓存效果",
            removed && none && off == canon.base,
            json!({"removed":removed,"empty":none,"mae":diff(&off,&canon.base)}),
        )?;
        let raster = qa::chart(out)?;
        let info = s.open_for_preview(&raster)?;
        let orig = qa::preview(s, &Recipe::default(), EDGE)?;
        let mut request = Recipe::default();
        request.params.ai_denoise_amount = 50.;
        let error = qa::preview(s, &request, EDGE)
            .err()
            .map(|e| format!("{e:#}"));
        let reset = qa::preview(s, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "raster.denoise.reject",
            "非 RAW 禁用原生降噪并明确拒绝，失败后原图不变",
            !info.raw_denoise_ready
                && error.as_deref().is_some_and(|e| e.contains("RAW"))
                && orig == reset,
            json!({"ready":info.raw_denoise_ready,"error":error,"reset_mae":diff(&orig,&reset)}),
        )?;
        Ok(())
    })
}
