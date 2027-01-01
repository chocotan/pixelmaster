//! Exercise the committed composition recipe on generated charts. Pixel expectations use
//! independent image operations and measured edges, never the renderer's affine or backmap.
use crate::qa;

use anyhow::{Context, Result};
use image::{imageops as ops, Rgb, RgbImage, RgbaImage};
use pm_engine::{
    auto_geometry::{estimate_perspective, solve_guided_upright, GuidedLine},
    crop::{
        drag_crop, CropAspect as Aspect, CropHandle as Handle, CropRect, CropSettings, SourceSize,
    },
};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const CHART: SourceSize = SourceSize {
    width: 768,
    height: 512,
};
const CARD: SourceSize = SourceSize {
    width: 480,
    height: 320,
};

fn recipe(crop: CropSettings) -> Recipe {
    let mut r = Recipe::default();
    r.params.crop = crop;
    r
}

fn fitted(crop: CropSettings, size: SourceSize) -> Result<CropSettings> {
    crop.constrained(size).map_err(anyhow::Error::msg)
}

fn compare(
    out: &Path,
    id: &str,
    label: &str,
    got: &RgbaImage,
    expected: &RgbaImage,
    tolerance: f64,
) -> Result<()> {
    let mut total = 0u64;
    let mut peak = 0;
    for (a, b) in got.as_raw().iter().zip(expected.as_raw()) {
        let d = a.abs_diff(*b);
        total += u64::from(d);
        peak = peak.max(d);
    }
    let mae = total as f64 / expected.as_raw().len() as f64;
    let ok = got.dimensions() == expected.dimensions()
        && mae <= tolerance
        && got.pixels().all(|p| p[3] == 255);
    if !ok {
        got.save(out.join(format!("{id}_actual.png")))?;
        expected.save(out.join(format!("{id}_expected.png")))?;
        if got.dimensions() == expected.dimensions() {
            RgbImage::from_fn(got.width(), got.height(), |x, y| {
                Rgb(std::array::from_fn(|c| {
                    got[(x, y)][c]
                        .abs_diff(expected[(x, y)][c])
                        .saturating_mul(8)
                }))
            })
            .save(out.join(format!("{id}_diff_x8.png")))?;
        }
    }
    qa::record(
        out,
        id,
        label,
        ok,
        json!({
            "size":got.dimensions(), "expected_size":expected.dimensions(),
            "rgba_mae":mae, "rgba_peak":peak, "max_mae":tolerance
        }),
    )
}

fn ratios(out: &Path, session: &mut Session, base: &RgbaImage) -> Result<()> {
    let custom = |width, height| Aspect::Custom { width, height };
    // Spell out the desktop presets, including print presets with equivalent ratios.
    for (id, label, aspect, ratio) in [
        ("original", "原图", Aspect::Original, 1.5),
        ("square", "1:1", Aspect::Square, 1.),
        ("2x3", "2:3", custom(2., 3.), 2. / 3.),
        ("3x2", "3:2", Aspect::ThreeTwo, 1.5),
        ("3x4", "3:4", custom(3., 4.), 0.75),
        ("4x3", "4:3", Aspect::FourThree, 4. / 3.),
        ("4x5", "4:5", Aspect::FourFive, 0.8),
        ("5x7", "5:7", Aspect::FiveSeven, 5. / 7.),
        ("9x16", "9:16", custom(9., 16.), 9. / 16.),
        ("16x9", "16:9", Aspect::SixteenNine, 16. / 9.),
        ("16x10", "16:10", Aspect::SixteenTen, 1.6),
        ("id_1", "1寸证件照", custom(25., 35.), 25. / 35.),
        ("id_2_small", "小2寸证件照", custom(33., 48.), 33. / 48.),
        ("id_2", "2寸证件照", custom(35., 49.), 35. / 49.),
        ("print_5", "5寸冲印", custom(3.5, 5.), 0.7),
        ("print_6", "6寸冲印", custom(4., 6.), 4. / 6.),
        ("print_7", "7寸冲印", custom(5., 7.), 5. / 7.),
        ("custom", "自定义比例", custom(8.3, 6.2), 8.3 / 6.2),
        (
            "swap",
            "横竖互换",
            Aspect::FourFive
                .swapped(CHART, 0)
                .map_err(anyhow::Error::msg)?,
            1.25,
        ),
    ] {
        let crop = fitted(
            CropSettings {
                aspect,
                ..Default::default()
            },
            CHART,
        )?;
        let got = qa::preview(session, &recipe(crop), 0)?;
        let width = (512.0_f64 * ratio).min(768.);
        let height = (768.0_f64 / ratio).min(512.);
        let (w, h) = (width.round() as u32, height.round() as u32);
        let expected = ops::crop_imm(base, (768 - w) / 2, (512 - h) / 2, w, h).to_image();
        // A fractional crop boundary can be half a pixel from the integer reference.
        let aligned = ((width / 2.).round() * 2. - width).abs() < 1e-6
            && ((height / 2.).round() * 2. - height).abs() < 1e-6;
        compare(
            out,
            &format!("aspect.{id}"),
            &format!("裁剪比例 {label}"),
            &got,
            &expected,
            if aligned { 0. } else { 1.5 },
        )?;
    }
    Ok(())
}

fn framing(out: &Path, session: &mut Session, base: &RgbaImage) -> Result<()> {
    let free = CropSettings {
        rect: CropRect {
            x: 0.125,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        },
        ..Default::default()
    };
    let selected = ops::crop_imm(base, 96, 128, 384, 256).to_image();
    let got = qa::preview(session, &recipe(free), 0)?;
    got.save(out.join("free.png"))?;
    compare(
        out,
        "crop.free",
        "自由裁剪保留偏心选区",
        &got,
        &selected,
        0.,
    )?;
    for (id, name, handle, [x, y, w, h]) in [
        ("nw", "左上", Handle::NorthWest, [48, 160, 432, 224]),
        ("n", "上", Handle::North, [96, 160, 384, 224]),
        ("ne", "右上", Handle::NorthEast, [96, 160, 336, 224]),
        ("e", "右", Handle::East, [96, 128, 336, 256]),
        ("se", "右下", Handle::SouthEast, [96, 128, 336, 288]),
        ("s", "下", Handle::South, [96, 128, 384, 288]),
        ("sw", "左下", Handle::SouthWest, [48, 128, 432, 288]),
        ("w", "左", Handle::West, [48, 128, 432, 256]),
        ("move", "移动至右下边界", Handle::Move, [384, 256, 384, 256]),
    ] {
        let delta = if handle == Handle::Move {
            [1., 1.]
        } else {
            [-1. / 16., 1. / 16.]
        };
        let changed = drag_crop(free, handle, delta, CHART).map_err(anyhow::Error::msg)?;
        let got = qa::preview(session, &recipe(changed), 0)?;
        compare(
            out,
            &format!("crop.{id}"),
            &format!("选框拖动 {name}"),
            &got,
            &ops::crop_imm(base, x, y, w, h).to_image(),
            0.,
        )?;
    }
    let locked = CropSettings {
        aspect: Aspect::ThreeTwo,
        ..free
    };
    let turn = |cw| locked.rotate_quarter(cw, CHART).map_err(anyhow::Error::msg);
    let cw = turn(true)?;
    for (id, label, crop, expected) in [
        ("cw", "顺时针 90°", cw, ops::rotate90(&selected)),
        ("ccw", "逆时针 90°", turn(false)?, ops::rotate270(&selected)),
        (
            "half",
            "旋转 180°",
            cw.rotate_quarter(true, CHART).map_err(anyhow::Error::msg)?,
            ops::rotate180(&selected),
        ),
        (
            "flip_h",
            "水平翻转",
            CropSettings {
                flip_h: true,
                ..locked
            },
            ops::flip_horizontal(&selected),
        ),
        (
            "flip_v",
            "垂直翻转",
            CropSettings {
                flip_v: true,
                ..locked
            },
            ops::flip_vertical(&selected),
        ),
        (
            "cw_h",
            "顺时针后按画面左右翻转",
            CropSettings { flip_h: true, ..cw },
            ops::flip_horizontal(&ops::rotate90(&selected)),
        ),
    ] {
        let r = recipe(crop);
        let got = qa::preview(session, &r, 0)?;
        got.save(out.join(format!("{id}.png")))?;
        compare(
            out,
            &format!("orientation.{id}"),
            label,
            &got,
            &expected,
            0.,
        )?;
    }
    let mut r = recipe(CropSettings { flip_h: true, ..cw });
    let before = session.render_preview(
        &r,
        PreviewOptions {
            neutral_compare: true,
            ..Default::default()
        },
    )?;
    let expected = ops::flip_horizontal(&ops::rotate90(&selected));
    let cropped_path = out.join("native_crop_export.png");
    session.export(
        &r,
        ExportOptions {
            path: cropped_path.clone(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    compare(
        out,
        "crop.native_export",
        "原生裁剪翻转导出不损失细节",
        &image::open(cropped_path)?.to_rgba8(),
        &expected,
        0.,
    )?;
    qa::record(
        out,
        "crop.before",
        "前后对比保留构图",
        before.rgba == *expected.as_raw() && (before.width, before.height) == expected.dimensions(),
        json!({"size":[before.width,before.height],"expected":expected.dimensions()}),
    )?;
    let full = session.render_crop_preview(&r, 512, 768, false)?;
    let canvas = ops::flip_horizontal(&ops::rotate90(base));
    qa::record(
        out,
        "crop.draft",
        "裁剪草稿可见完整旋转图像",
        full.pixels == *canvas.as_raw() && (full.width, full.height) == canvas.dimensions(),
        json!({"size":[full.width,full.height],"expected":canvas.dimensions()}),
    )?;
    r.params.keystone_h = -33.;
    r.params.keystone_v = 26.;
    r.params.distortion = 38.;
    let preview = qa::preview(session, &r, 0)?;
    preview.save(out.join("combined.png"))?;
    let path = out.join("export.png");
    session.export(
        &r,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    compare(
        out,
        "combined.export",
        "裁剪旋转与镜头校正预览和导出一致",
        &image::open(path)?.to_rgba8(),
        &preview,
        0.,
    )?;
    let region = session.render_region(&r, 29, 97, 190, 222, false)?;
    let tile = ops::crop_imm(&preview, 29, 97, 190, 222).to_image();
    qa::record(
        out,
        "combined.region",
        "组合构图局部放大定位",
        region.rgba == *tile.as_raw(),
        json!({"origin":[29,97],"size":[190,222]}),
    )?;
    // In a desktop draft the lens operates on the full image before straightening.
    // A centered, integer-aligned box avoids both size rounding and exposed corners.
    for (degrees, turn) in [(18, 0), (40, 0), (-45, 1), (45, 3)] {
        let mut edit = recipe(CropSettings {
            rect: CropRect {
                x: 0.25,
                ..free.rect
            },
            straighten: degrees as f64,
            quarter_turns: turn,
            ..free
        });
        edit.params.keystone_v = 40.;
        let (w, h) = if turn == 0 {
            (CHART.width, CHART.height)
        } else {
            (CHART.height, CHART.width)
        };
        let canvas = session.render_crop_preview(&edit, w, h, false)?;
        let draft = RgbaImage::from_raw(canvas.width, canvas.height, canvas.pixels)
            .context("invalid crop canvas")?;
        let visible = ops::crop_imm(&draft, w / 4, h / 4, w / 2, h / 2).to_image();
        let committed = qa::preview(session, &edit, 0)?;
        if degrees == 40 {
            committed.save(out.join("draft_40_committed.png"))?;
            visible.save(out.join("draft_40_visible.png"))?;
        }
        compare(
            out,
            &format!("combined.draft_{degrees}"),
            &format!("垂直透视与 {degrees}° 拉直确认前后对齐"),
            &committed,
            &visible,
            1.5,
        )?;
    }
    for (id, label, bad) in [
        (
            "outside",
            "拒绝超边界裁剪",
            CropSettings {
                rect: CropRect {
                    x: 0.9,
                    ..free.rect
                },
                ..free
            },
        ),
        (
            "aspect",
            "拒绝不匹配的比例",
            CropSettings {
                aspect: Aspect::Square,
                ..free
            },
        ),
        (
            "angle",
            "拒绝越界角度",
            CropSettings {
                straighten: 46.,
                ..free
            },
        ),
        (
            "corners",
            "拒绝旋转后的空白角",
            CropSettings {
                straighten: 10.,
                ..Default::default()
            },
        ),
    ] {
        let err = qa::preview(session, &recipe(bad), 0).err();
        qa::record(
            out,
            &format!("reject.{id}"),
            label,
            err.is_some(),
            json!({"error":err.map(|e|format!("{e:#}"))}),
        )?;
    }
    compare(
        out,
        "crop.reset",
        "取消构图后原图逐像素恢复",
        &qa::preview(session, &Recipe::default(), 0)?,
        base,
        0.,
    )
}

fn card(
    out: &Path,
    session: &mut Session,
    name: &str,
    bright: impl Fn(f64, f64) -> bool,
) -> Result<RgbaImage> {
    let path = out.join(format!("{name}.png"));
    RgbImage::from_fn(CARD.width, CARD.height, |x, y| {
        let u = (x as f64 + 0.5) / 240. - 1.;
        let v = (y as f64 + 0.5) / 160. - 1.;
        Rgb([if bright(u, v) { 224 } else { 32 }; 3])
    })
    .save(&path)?;
    session.open(path)?;
    qa::preview(session, &Recipe::default(), 0)
}

// Fit the centerline of a bright band only where both edges are visible. At 45°
// even a column near the middle can have one edge clipped by the crop.
fn tilt(im: &RgbaImage) -> Option<f64> {
    let mut n = 0.;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0.);
    for x in 0..im.width() {
        let mut ys = (0..im.height()).filter(|&y| im[(x, y)][0] > 128);
        let (Some(top), Some(bottom)) = (ys.next(), ys.next_back()) else {
            continue;
        };
        if top == 0 || bottom + 1 == im.height() {
            continue;
        }
        let x = x as f64;
        let y = (top + bottom) as f64 / 2.;
        n += 1.;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    (n >= 16.).then(|| (n * sxy - sx * sy).atan2(n * sxx - sx * sx).to_degrees())
}

fn straighten(out: &Path, session: &mut Session) -> Result<()> {
    let base = card(out, session, "incline", |x, y| {
        (y - 0.1875 * x).abs() < 0.24
    })?;
    let level = session.auto_straighten(&Recipe::default())?;
    let manual = CropSettings::default()
        .straighten_line([0.1, 0.305], [0.9, 0.455], CARD)
        .map_err(anyhow::Error::msg)?;
    let guides = [0.305, 0.545].map(|y| GuidedLine::from_uv_auto([0.1, y], [0.9, y + 0.15], 1.5));
    let guided = solve_guided_upright(&guides, 1.5).context("two parallel guides")?;
    let original = 0.125_f64.atan().to_degrees();
    for (id, label, angle, target) in [
        ("positive", "正角度顺时针", 45., original + 45.),
        ("negative", "负角度逆时针", -45., original - 45.),
        ("ruler", "画线拉直", manual.straighten, 0.),
        ("level", "AI 水平校正", level, 0.),
        ("guides", "平行引导线拉直", guided.straighten, 0.),
    ] {
        let crop = fitted(
            CropSettings {
                straighten: angle,
                aspect: Aspect::Original,
                ..Default::default()
            },
            CARD,
        )?;
        let mut r = recipe(crop);
        if id == "guides" {
            r.params.keystone_v = guided.keystone_v as f32;
            r.params.keystone_h = guided.keystone_h as f32;
        }
        let got = qa::preview(session, &r, 0)?;
        got.save(out.join(format!("tilt_{id}.png")))?;
        let measured = tilt(&got);
        // For a centered 3:2 frame the rotated height is the limiting dimension.
        let (s, c) = angle.abs().to_radians().sin_cos();
        let scale = 1. / (c + 1.5 * s);
        let size = ((480. * scale).round() as u32, (320. * scale).round() as u32);
        qa::record(
            out,
            &format!("straighten.{id}"),
            label,
            measured.is_some_and(|a| (a - target).abs() < 1.)
                && got.dimensions() == size
                && got.pixels().all(|p| p[3] == 255),
            json!({"before_degrees":tilt(&base),"applied_degrees":angle,"target_degrees":target,"measured_degrees":measured,
            "size":got.dimensions(),"expected_size":size,"keystone":[r.params.keystone_v,r.params.keystone_h]}),
        )?;
    }
    let restored = qa::preview(session, &Recipe::default(), 0)?;
    compare(
        out,
        "straighten.reset",
        "清除引导线恢复原倾角",
        &restored,
        &base,
        0.,
    )
}

// Five cross-sections of a light rectangle in screen axes. Perspective changes the
// difference between opposite spans; radial distortion changes their curvature.
fn spans(im: &RgbaImage) -> [i32; 5] {
    let (w, h) = im.dimensions();
    let width = |y| (0..w).filter(|&x| im[(x, y)][0] > 128).count() as i32;
    let height = |x| (0..h).filter(|&y| im[(x, y)][0] > 128).count() as i32;
    [
        width(h / 3),
        width(h - 1 - h / 3),
        height(w / 3),
        height(w - 1 - w / 3),
        width(h / 2),
    ]
}

fn protected(im: &RgbaImage, base: &RgbaImage) -> bool {
    let (w, h) = im.dimensions();
    // These three patches remain in the source even at the signed endpoints.
    // Extreme keystone settings can move the outermost columns beyond the source.
    [w / 7, w / 2, w - 1 - w / 7].into_iter().all(|cx| {
        (cx - 3..=cx + 3).all(|x| (h / 2 - 3..=h / 2 + 3).all(|y| im[(x, y)] == base[(x, y)]))
    })
}

fn lens(out: &Path, session: &mut Session) -> Result<()> {
    let base = card(out, session, "rectangle", |x, y| {
        x.abs() < 0.46 && y.abs() < 0.56
    })?;
    for (kind, label) in [
        ("vertical", "垂直透视"),
        ("horizontal", "水平透视"),
        ("radial", "镜头畸变"),
    ] {
        for sign in [-1, 1] {
            let mut prior = 0;
            for strength in [50, 100] {
                let value = sign * strength;
                let mut r = Recipe::default();
                match kind {
                    "vertical" => r.params.keystone_v = value as f32,
                    "horizontal" => r.params.keystone_h = value as f32,
                    _ => r.params.distortion = value as f32,
                }
                let got = qa::preview(session, &r, 0)?;
                let id = format!("lens.{kind}.{value}");
                got.save(out.join(format!("{id}.png")))?;
                let [top, bottom, left, right, mid] = spans(&got);
                let (effect, cross_axis) = match kind {
                    "vertical" => (top - bottom, (left - right).abs()),
                    "horizontal" => (left - right, (top - bottom).abs()),
                    _ => (
                        (top + bottom) / 2 - mid,
                        (left - right).abs().max((top - bottom).abs()),
                    ),
                };
                let keep = got.dimensions() == base.dimensions() && protected(&got, &base);
                qa::record(
                    out,
                    &id,
                    &format!("{label} {value} 方向与保护"),
                    effect * sign > prior && cross_axis <= 1 && keep,
                    json!({"before_spans":spans(&base),"spans":[top,bottom,left,right,mid],
                        "effect_px":effect,"prior_magnitude_px":prior,"other_axis_px":cross_axis,"protected":keep}),
                )?;
                prior = effect.abs();
            }
        }
    }
    for (id, crop, reference) in [
        (
            "cw",
            CropSettings {
                quarter_turns: 1,
                ..Default::default()
            },
            ops::rotate90(&base),
        ),
        (
            "flip_v",
            CropSettings {
                flip_v: true,
                ..Default::default()
            },
            ops::flip_vertical(&base),
        ),
    ] {
        let mut r = recipe(crop);
        r.params.keystone_v = 60.;
        let got = qa::preview(session, &r, 0)?;
        let [top, bottom, left, right, _] = spans(&got);
        qa::record(
            out,
            &format!("lens.screen_axis.{id}"),
            "旋转翻转后垂直透视仍按画面轴生效",
            got.dimensions() == reference.dimensions()
                && top - bottom > 12
                && (left - right).abs() <= 1,
            json!({"before_spans":spans(&reference),"spans":spans(&got)}),
        )?;
    }
    compare(
        out,
        "lens.reset",
        "透视与畸变清零后逐像素恢复",
        &qa::preview(session, &Recipe::default(), 0)?,
        &base,
        0.,
    )
}

fn perspective(out: &Path, session: &mut Session) -> Result<()> {
    // Opposite sides converge in different directions, forcing both axes to be solved.
    let base = card(out, session, "perspective", |x, y| {
        x.abs() < 0.46 * (1. + 0.14 * y) && y.abs() < 0.56 * (1. - 0.12 * x)
    })?;
    let [t, b, l, r, _] = spans(&base);
    let guides = [
        GuidedLine::from_uv_auto([0.28288, 0.3], [0.25712, 0.7], 1.5),
        GuidedLine::from_uv_auto([0.71712, 0.3], [0.74288, 0.7], 1.5),
        GuidedLine::from_uv_auto([0.35, 0.20992], [0.65, 0.23008], 1.5),
        GuidedLine::from_uv_auto([0.35, 0.79008], [0.65, 0.76992], 1.5),
    ];
    for (id, label, n) in [
        ("vertical", "竖向校正", 0),
        ("horizontal", "横向校正", 0),
        ("auto", "AI 智能透视", 0),
        ("guided_2", "两条竖向引导线", 2),
        ("guided_3", "三条引导线", 3),
        ("guided_4", "四条引导线", 4),
    ] {
        let estimate = if n > 0 {
            solve_guided_upright(&guides[..n], 1.5).context("guides not solved")?
        } else {
            // Desktop Auto::run consumes a 512px-capped preview. Auto::poll only applies
            // the requested axis for single-axis actions.
            let proxy = qa::preview(session, &Recipe::default(), 512)?;
            estimate_perspective(&proxy, proxy.width(), proxy.height(), id)?
        };
        let vertical = id != "horizontal";
        let horizontal = id != "vertical" && n != 2;
        let mut edit = Recipe::default();
        if vertical {
            edit.params.keystone_v = estimate.keystone_v as f32;
        }
        if id != "vertical" {
            edit.params.keystone_h = estimate.keystone_h as f32;
        }
        if id == "auto" || n > 0 {
            edit.params.crop = fitted(
                CropSettings {
                    straighten: estimate.straighten,
                    aspect: Aspect::Original,
                    ..Default::default()
                },
                CARD,
            )?;
        }
        let got = qa::preview(session, &edit, 0)?;
        got.save(out.join(format!("perspective_{id}.png")))?;
        let [top, bottom, left, right, _] = spans(&got);
        let improved = |before: i32, after: i32, axis: bool| {
            if axis {
                after.abs() * 2 < before.abs()
            } else {
                after.abs() <= before.abs() + 2
            }
        };
        qa::record(
            out,
            &format!("perspective.{id}"),
            label,
            top.min(bottom) > 120
                && left.min(right) > 90
                && improved(t - b, top - bottom, vertical)
                && improved(l - r, left - right, horizontal),
            json!({"before_spans":spans(&base),"spans":spans(&got),"estimate":estimate,
                "vertical_px":[t-b,top-bottom],"horizontal_px":[l-r,left-right]}),
        )?;
    }
    compare(
        out,
        "perspective.reset",
        "清除引导线与校正后恢复透视原图",
        &qa::preview(session, &Recipe::default(), 0)?,
        &base,
        0.,
    )?;
    let flat = card(out, session, "flat", |_, _| false)?;
    let r = Recipe::default();
    let level = session.auto_straighten(&r).err();
    let auto = session.auto_perspective(&r, "auto").err();
    let unchanged = qa::preview(session, &r, 0)? == flat;
    qa::record(
        out,
        "perspective.flat",
        "无结构线时拒绝自动校正并保留原图",
        level.is_some() && auto.is_some() && unchanged,
        json!({"level":level.map(|e|e.to_string()),"auto":auto.map(|e|e.to_string()),"unchanged":unchanged}),
    )
}

// Wider than the resident 5120px source proxy. Alternating single pixels cannot
// survive an accidental 2x mip reduction, even when the crop itself is tiny.
fn native_detail(out: &Path, session: &mut Session) -> Result<()> {
    let path = out.join("detail.png");
    let chart = RgbImage::from_fn(6144, 512, |x, y| {
        Rgb([
            if x % 2 == 0 { 42 } else { 215 },
            if y % 2 == 0 { 165 } else { 52 },
            (x / 32) as u8,
        ])
    });
    chart.save(&path)?;
    session.open(path)?;
    let crop = CropSettings {
        rect: CropRect {
            x: 0.5625,
            y: 0.25,
            width: 0.0625,
            height: 0.5,
        },
        ..Default::default()
    };
    let r = recipe(crop);
    let got = qa::preview(session, &r, 0)?;
    let expected =
        image::DynamicImage::ImageRgb8(ops::crop_imm(&chart, 3456, 128, 384, 256).to_image())
            .into_rgba8();
    compare(
        out,
        "crop.large",
        "超出常驻缩略图尺寸的原生裁剪保留单像素细节",
        &got,
        &expected,
        0.,
    )?;
    let region = session.render_region(&r, 47, 79, 218, 130, false)?;
    qa::record(
        out,
        "crop.large_region",
        "大图裁剪局部放大不降采样",
        region.rgba
            == *ops::crop_imm(&expected, 47, 79, 218, 130)
                .to_image()
                .as_raw(),
        json!({"source":chart.dimensions(),"origin":[47,79],"size":[region.pixel_width,region.pixel_height]}),
    )
}

#[test]
#[ignore = "requires wgpu"]
fn composition() -> Result<()> {
    qa::run("composition", |out| {
        let chart = qa::chart(out)?;
        let mut session = qa::session(&chart)?;
        let base = qa::preview(&mut session, &Recipe::default(), 0)?;
        base.save(out.join("base.png"))?;
        compare(
            out,
            "chart.source",
            "无编辑色卡保留方向与网格",
            &base,
            &image::open(chart)?.to_rgba8(),
            2.,
        )?;
        ratios(out, &mut session, &base)?;
        framing(out, &mut session, &base)?;
        straighten(out, &mut session)?;
        lens(out, &mut session)?;
        perspective(out, &mut session)?;
        native_detail(out, &mut session)
    })
}
