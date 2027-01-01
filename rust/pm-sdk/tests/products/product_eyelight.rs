//! Real S6 catchlights. Measure complete output frames, including untouched pixels.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::AdjustParams;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Point = [f64; 2];

#[derive(Clone, Copy)]
struct Iris {
    center: Point,
    radius: f64,
}

#[derive(Default)]
struct Response {
    energy: [u64; 2],
    peak: [u8; 2],
    center: [Point; 2],
    side_pixels: [u32; 2],
    spill: u32,
    spill_peak: u8,
    alpha: u32,
}

fn render(s: &mut Session, params: AdjustParams) -> Result<RgbaImage> {
    qa::preview(
        s,
        &Recipe {
            params,
            ..Default::default()
        },
        EDGE,
    )
}

fn irises(s: &Session, image: &RgbaImage) -> Result<[Iris; 2]> {
    let a = s.analysis_snapshot().context("未生成实拍人脸分析")?;
    ensure!(
        a.context.faces.len() == 1,
        "需要单人锚点，实际检出 {} 张人脸",
        a.context.faces.len()
    );
    let p = a.context.faces[0]
        .landmarks_194
        .as_deref()
        .filter(|v| v.len() == 194)
        .context("无原生 194 点虹膜轮廓")?;
    let scale = [
        image.width() as f64 / a.source_width as f64,
        image.height() as f64 / a.source_height as f64,
    ];
    let project = |i: usize| [0, 1].map(|d| (f64::from(p[i][d]) + 0.5) * scale[d] - 0.5);
    let eyes = [35, 53].map(|id| {
        let center = project(id);
        let radius = (id - 8..id)
            .map(project)
            .map(|[x, y]| (x - center[0]).hypot(y - center[1]))
            .fold(0., f64::max);
        Iris { center, radius }
    });
    ensure!(
        eyes.iter()
            .all(|e| e.radius > 4. && e.radius < f64::from(image.width()) / 16.),
        "无法定位可测量的虹膜范围"
    );
    Ok(eyes)
}

fn measure(base: &RgbaImage, on: &RgbaImage, eyes: &[Iris; 2]) -> Result<Response> {
    ensure!(base.dimensions() == on.dimensions(), "画幅改变");
    let mut r = Response::default();
    for (i, (a, b)) in base
        .as_raw()
        .chunks_exact(4)
        .zip(on.as_raw().chunks_exact(4))
        .enumerate()
    {
        if a == b {
            continue;
        }
        r.alpha += u32::from(a[3] != b[3]);
        let d = [0, 1, 2].map(|c| a[c].abs_diff(b[c]));
        let peak = *d.iter().max().unwrap();
        let x = (i % base.width() as usize) as f64;
        let y = (i / base.width() as usize) as f64;
        // Use the farthest native iris landmark, with one pixel for spline and sample rounding.
        if let Some(side) = eyes
            .iter()
            .position(|eye| (x - eye.center[0]).hypot(y - eye.center[1]) <= eye.radius + 1.)
        {
            let weight = d.map(u64::from).iter().sum::<u64>();
            r.energy[side] += weight;
            r.side_pixels[side] += 1;
            r.peak[side] = r.peak[side].max(peak);
            r.center[side][0] += weight as f64 * (x - eyes[side].center[0]);
            r.center[side][1] += weight as f64 * (y - eyes[side].center[1]);
        } else {
            r.spill += 1;
            r.spill_peak = r.spill_peak.max(peak);
        }
    }
    for i in 0..2 {
        r.center[i] = r.center[i].map(|v| v / r.energy[i].max(1) as f64);
    }
    Ok(r)
}

fn board(out: &Path, id: &str, base: &RgbaImage, on: &RgbaImage, eyes: &[Iris; 2]) -> Result<()> {
    let x0 = (eyes[0].center[0] as u32).saturating_sub(42);
    let y0 = (eyes[0].center[1].min(eyes[1].center[1]) as u32).saturating_sub(34);
    let w = (eyes[1].center[0] as u32 + 42).min(base.width()) - x0;
    let h = (eyes[0].center[1].max(eyes[1].center[1]) as u32 + 34).min(base.height()) - y0;
    RgbImage::from_fn(w * 3, h, |x, y| {
        let pt = (x0 + x % w, y0 + y);
        Rgb(std::array::from_fn(|c| match x / w {
            0 => base[pt][c],
            1 => on[pt][c],
            _ => base[pt][c].abs_diff(on[pt][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_x8.png")))?;
    Ok(())
}

fn record(
    out: &Path,
    id: &str,
    label: &str,
    response: &Response,
    active: [bool; 2],
    extra: bool,
) -> Result<()> {
    let r = response;
    let ok = extra
        && r.spill == 0
        && r.alpha == 0
        && (0..2).all(|i| {
            if active[i] {
                r.side_pixels[i] >= 3 && r.peak[i] >= 8
            } else {
                r.energy[i] == 0
            }
        });
    let board = active.contains(&true).then(|| format!("{id}_x8.png"));
    qa::record(
        out,
        id,
        label,
        ok,
        json!({"energy":r.energy,"pixels":r.side_pixels,"peak":r.peak,
        "center_relative_px":r.center,"active":active,"outside_changed":r.spill,"outside_peak":r.spill_peak,
        "alpha_changes":r.alpha,"response_ok":extra,"board":board}),
    )
}

fn export(s: &mut Session, out: &Path, id: &str, params: AdjustParams) -> Result<RgbaImage> {
    let path = out.join(format!("{id}.png"));
    s.export(
        &Recipe {
            params,
            ..Default::default()
        },
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    Ok(image::open(path)?.to_rgba8())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyelight() -> Result<()> {
    qa::run("eyelight", |out| {
        let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
        let gpu = s.probe_backend()?;
        eprintln!(
            "eyelight renderer={} device={}",
            gpu.backend, gpu.device_name
        );
        let neutral = AdjustParams::default();
        let base = render(&mut s, neutral)?;
        let p = AdjustParams {
            eyelight_preset: 1.,
            eyelight_amount: 70.,
            ..neutral
        };
        let first = render(&mut s, p)?;
        let eyes = irises(&s, &base)?;
        let initial = measure(&base, &first, &eyes)?;
        let mut patterns = Vec::new();
        for card in 1..=12 {
            let id = format!("card{card:02}");
            let on = render(
                &mut s,
                AdjustParams {
                    eyelight_preset: card as f32,
                    ..p
                },
            )?;
            let r = measure(&base, &on, &eyes)?;
            board(out, &id, &base, &on, &eyes)?;
            let crop = image::imageops::crop_imm(&on, 399, 353, 210, 84).to_image();
            record(
                out,
                &id,
                "通用及棚内预设产生独立光形",
                &r,
                [true; 2],
                !patterns.contains(&crop) && (card != 1 || first == on),
            )?;
            patterns.push(crop);
        }
        // Public recipe fields, including the old 0/100 mirror representation.
        for (id, change, active) in [
            ("off", json!({"eyelightPreset":0}), [false; 2]),
            ("master_off", json!({"eyelightAmount":0}), [false; 2]),
            (
                "sides_off",
                json!({"eyelightLeft":0,"eyelightRight":0}),
                [false; 2],
            ),
            ("threshold", json!({"eyelightAmount":1}), [false; 2]),
            ("left", json!({"eyelightRight":0}), [true, false]),
            ("right", json!({"eyelightLeft":0}), [false, true]),
            ("half", json!({"eyelightAmount":35}), [true; 2]),
            ("full", json!({"eyelightAmount":100}), [true; 2]),
            ("x_plus", json!({"eyelightOffsetX":22}), [true; 2]),
            ("x_minus", json!({"eyelightOffsetX":-22}), [true; 2]),
            ("y_plus", json!({"eyelightOffsetY":15}), [true; 2]),
            ("y_minus", json!({"eyelightOffsetY":-15}), [true; 2]),
            ("rotate", json!({"eyelightRotation":90}), [true; 2]),
            ("rotate_back", json!({"eyelightRotation":-90}), [true; 2]),
            ("flip", json!({"eyelightFlip":1}), [true; 2]),
            ("flip_legacy", json!({"eyelightFlip":100}), [true; 2]),
            (
                "combined",
                json!({"eyelightRotation":90,"eyelightFlip":1,"eyelightOffsetX":-15}),
                [true; 2],
            ),
        ] {
            let mut fields = json!({"eyelightPreset":1,"eyelightAmount":70});
            fields
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            let params = serde_json::from_value(fields)?;
            let on = render(&mut s, params)?;
            let r = measure(&base, &on, &eyes)?;
            let valid = (0..2).all(|i| {
                let [x, y] = r.center[i];
                let [u, v] = initial.center[i];
                let gain = r.energy[i] as f64 / initial.energy[i].max(1) as f64;
                match id {
                    "left" | "right" => !active[i] || r.energy[i] == initial.energy[i],
                    "half" => (0.4..0.6).contains(&gain),
                    "full" => (1.25..1.6).contains(&gain),
                    "x_plus" => x > u + 1.,
                    "x_minus" => x < u - 1.,
                    "y_plus" => y < v - 0.5,
                    "y_minus" => y > v + 0.5,
                    "rotate" => x < 0. && y > 0.,
                    "combined" => x > 0. && y > 0.,
                    "rotate_back" | "flip" | "flip_legacy" => x > 0. && y < 0.,
                    _ => true,
                }
            });
            if active != [false; 2] {
                board(out, id, &base, &on, &eyes)?;
            }
            record(
                out,
                id,
                "双侧增益、独立开关、位移方向与物理角度",
                &r,
                active,
                valid,
            )?;
        }
        let reset = render(&mut s, neutral)?;
        qa::record(
            out,
            "reset",
            "撤销回到原始输出",
            reset == base,
            json!({"size":base.dimensions()}),
        )?;
        let exported_off = export(&mut s, out, "export_off", neutral)?;
        let exported_on = export(&mut s, out, "export_on", p)?;
        let native = irises(&s, &exported_off)?;
        let result = measure(&exported_off, &exported_on, &native)?;
        let scale = f64::from(base.height()) / f64::from(exported_off.height());
        board(out, "export", &exported_off, &exported_on, &native)?;
        record(
            out,
            "export",
            "原尺寸 PNG 导出保留双眼光点位置",
            &result,
            [true; 2],
            (0..2).all(|i| {
                (0..2).all(|d| (initial.center[i][d] - scale * result.center[i][d]).abs() <= 1.)
            }),
        )?;
        // The native SDK region must agree with the same crop of a separately encoded file.
        let x = native[0].center[0] as u32 - 64;
        let y = native[0].center[1] as u32 - 64;
        let w = native[1].center[0] as u32 + 64 - x;
        let patch = s.render_region(
            &Recipe {
                params: p,
                ..Default::default()
            },
            x,
            y,
            w,
            144,
            false,
        )?;
        let reference = image::imageops::crop_imm(&exported_on, x, y, w, 144).to_image();
        let peak = patch
            .rgba
            .iter()
            .zip(reference.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        qa::record(
            out,
            "region",
            "原尺寸局部预览与导出对位",
            patch.rgba.len() == reference.as_raw().len() && peak <= 1,
            json!({"native":exported_on.dimensions(),"rect":[x,y,w,144],"max_abs_u8":peak}),
        )?;
        drop(s);
        for (photo, id, expected, angle) in [
            ("DSC00393.jpg", "turned", [true, true], 0.),
            ("DSC05368.jpg", "wink", [false, true], 90.),
        ] {
            let mut scene = qa::session(&qa::photo(photo)?)?;
            let base = render(&mut scene, neutral)?;
            let on = render(
                &mut scene,
                AdjustParams {
                    eyelight_rotation: angle,
                    ..p
                },
            )?;
            let eyes = irises(&scene, &base)?;
            board(out, id, &base, &on, &eyes)?;
            record(
                out,
                id,
                "低头及单眼闭合时保护眼睑，保留睁眼光点",
                &measure(&base, &on, &eyes)?,
                expected,
                true,
            )?;
        }
        Ok(())
    })
}
