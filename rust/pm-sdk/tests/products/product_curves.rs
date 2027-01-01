//! Full global curve stack, using the same point banks and percentage splits as the editor.
use crate::qa;

use anyhow::{ensure, Result};
use image::{Rgba, RgbaImage as Image};
use pm_engine::presets::xmp::{load_xmp_preset, parse_xmp_preset_bytes};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, Session};
use serde_json::json;
use std::{fs, path::Path};

const W: u32 = 512;
const H: u32 = 144;

// Independently encoded -8..+2 EV steps around 18% gray, a full 8-bit wedge,
// separate primary ramps, unequal channel values, and an alpha ramp.
fn chart() -> Image {
    Image::from_fn(W, H, |x, y| {
        let v = (x / 2) as u8;
        let rgb = match y / 24 {
            0 => {
                let ev = (x * 11 / W) as i32 - 8;
                let linear = 0.18 * 2f64.powi(ev);
                let code = if linear <= 0.0031308 {
                    12.92 * linear
                } else {
                    1.055 * linear.powf(1. / 2.4) - 0.055
                };
                [(255. * code).round() as u8; 3]
            }
            1 => [v; 3],
            2 => [v, 70, 180],
            3 => [185, v, 75],
            4 => [50, 155, v],
            _ => [v, 255 - v, v.wrapping_add(80)],
        };
        Rgba([rgb[0], rgb[1], rgb[2], if y < 120 { 255 } else { v }])
    })
}

fn wedge(frame: &Image, code: u8) -> [u8; 3] {
    let [r, g, b, _] = frame[(2 * u32::from(code), 36)].0;
    [r, g, b]
}

fn peak(a: &Image, b: &Image) -> [u8; 4] {
    std::array::from_fn(|c| {
        a.pixels()
            .zip(b.pixels())
            .map(|(x, y)| x[c].abs_diff(y[c]))
            .max()
            .unwrap()
    })
}

fn render(session: &mut Session, recipe: &Recipe) -> Result<Image> {
    let frame = qa::preview(session, recipe, W)?;
    ensure!(
        frame.dimensions() == (W, H),
        "unexpected curve preview dimensions"
    );
    Ok(frame)
}

fn xmp(out: &Path, session: &mut Session, r: &Recipe, edited: &Image) -> Result<()> {
    let path = out.join("curves.xmp");
    fs::write(
        &path,
        r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
 crs:ParametricShadows="55" crs:ParametricDarks="-20" crs:ParametricLights="22" crs:ParametricHighlights="-45"
 crs:ParametricShadowSplit="20" crs:ParametricMidtoneSplit="45" crs:ParametricHighlightSplit="80">
 <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 32</rdf:li><rdf:li>255, 192</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
 <crs:ToneCurvePV2012Red><rdf:Seq><rdf:li>0, 60</rdf:li><rdf:li>255, 250</rdf:li></rdf:Seq></crs:ToneCurvePV2012Red>
 <crs:ToneCurvePV2012Green><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>255, 170</rdf:li></rdf:Seq></crs:ToneCurvePV2012Green>
 <crs:ToneCurvePV2012Blue><rdf:Seq><rdf:li>0, 225</rdf:li><rdf:li>255, 40</rdf:li></rdf:Seq></crs:ToneCurvePV2012Blue>
</rdf:Description></rdf:RDF>"#,
    )?;
    // Evict the immediately preceding manual render so the XMP recipe
    // actually traverses the curve stack even when identical.
    render(session, &Recipe::default())?;
    let result = load_xmp_preset(&path).and_then(|imported| {
        let mut recipe = Recipe::default();
        (recipe.params, recipe.curves) =
            imported
                .preset
                .apply_with_strength(recipe.params, &recipe.curves, false, 100.)?;
        let frame = render(session, &recipe)?;
        frame.save(out.join("xmp.png"))?;
        Ok((recipe, frame))
    });
    match result {
        Ok((recipe, frame)) => qa::record(
            out,
            "curves.xmp",
            "XMP 分界百分数和四条点曲线与手设配方一致",
            recipe.curves == r.curves
                && recipe.params.parametric_regions == r.params.parametric_regions
                && recipe.params.parametric_splits == r.params.parametric_splits
                && *edited == frame,
            json!({"splits":recipe.params.parametric_splits,"rgba_peak_u8":peak(edited,&frame),"board":"xmp.png"}),
        )?,
        Err(e) => qa::record(
            out,
            "curves.xmp",
            "XMP 分界百分数和四条点曲线与手设配方一致",
            false,
            json!({"reason":format!("{e:#}"),"fixture":"curves.xmp"}),
        )?,
    }

    let split_recipe = |[a, b, c]: [u8; 3]| -> Result<Recipe> {
        let xml = format!(
            r#"<rdf:Description xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ParametricDarks="60"
            crs:ParametricShadowSplit="{a}" crs:ParametricMidtoneSplit="{b}" crs:ParametricHighlightSplit="{c}"/>"#
        );
        let mut recipe = Recipe::default();
        let preset = parse_xmp_preset_bytes(xml.as_bytes(), "splits")?.preset;
        (recipe.params, recipe.curves) = preset.apply(recipe.params)?;
        Ok(recipe)
    };
    let mut preserved = Vec::new();
    for splits in [[10, 11, 12], [88, 89, 90]] {
        let narrow = split_recipe(splits)?;
        let mut direct = Recipe::default();
        direct.params.parametric_regions[1] = 60.;
        direct.params.parametric_splits = splits.map(f32::from);
        let frame = render(session, &narrow)?;
        let mut manual = direct.clone();
        manual.params.apply_curve = 0.;
        let original = render(session, &manual)?;
        preserved.push(
            narrow.params.parametric_splits == direct.params.parametric_splits
                && frame != original
                && frame == render(session, &direct)?,
        );
    }
    let invalid = [[9, 45, 75], [25, 50, 91], [25, 25, 75], [25, 80, 75]];
    let rejected = invalid.map(|splits| split_recipe(splits).is_err());
    qa::record(
        out,
        "curves.xmp.bounds",
        "XMP 窄分界保留，越界、重复或倒序拒绝",
        preserved.iter().all(|&ok| ok) && rejected.iter().all(|&ok| ok),
        json!({"valid":[[10,11,12],[88,89,90]],"preserved":preserved,"invalid":invalid,"rejected":rejected}),
    )
}

fn combined(out: &Path, session: &mut Session, base: &Image) -> Result<()> {
    let mut r = Recipe::default();
    r.params.parametric_regions = [55., -20., 22., -45.];
    r.params.parametric_splits = [20., 45., 80.];
    let param = render(session, &r)?;
    // These affine maps do not commute. Applying R/G/B before the master,
    // or putting the parametric curve last, changes the expected ordinates.
    let maps = [[32., 192.], [60., 250.], [0., 170.], [225., 40.]];
    r.curves = maps.map(|[lo, hi]| vec![(0., lo / 255.), (1., hi / 255.)]);
    let edited = render(session, &r)?;
    edited.save(out.join("combined.png"))?;
    let affine = |[lo, hi]: [f32; 2], x: f32| lo + (hi - lo) * x / 255.;
    let expected = Image::from_fn(W, H, |x, y| {
        let mut px = param[(x, y)];
        for c in 0..3 {
            px[c] = affine(maps[c + 1], affine(maps[0], px[c] as f32)).round() as u8;
        }
        px
    });
    let errors = peak(&expected, &edited);
    qa::record(
        out,
        "curves.order",
        "参数曲线、RGB 主曲线、分通道曲线依次生效",
        errors[..3].iter().all(|&e| e <= 1) && errors[3] == 0 && param != *base,
        json!({"rgba_peak_u8":errors,"maps":maps,"board":"combined.png"}),
    )?;

    xmp(out, session, &r, &edited)?;
    let file = out.join("recipe.json");
    fs::write(&file, serde_json::to_vec_pretty(&r)?)?;
    let mut replay = Recipe::from_file(&file)?;
    let same = replay.curves == r.curves
        && replay.params.parametric_regions == r.params.parametric_regions
        && replay.params.parametric_splits == r.params.parametric_splits
        && replay.params.apply_curve == r.params.apply_curve;
    replay.params.apply_curve = 0.;
    let bypass = render(session, &replay)?;
    replay.params.apply_curve = 1.;
    let restored = render(session, &replay)?;
    qa::record(
        out,
        "curves.bypass",
        "配方文件读回、应用曲线关和开",
        same && bypass == *base && restored == edited,
        json!({"same_settings":same,"off_peak_u8":peak(base,&bypass),"on_peak_u8":peak(&edited,&restored)}),
    )?;
    let neutral = session.render_preview(
        &replay,
        PreviewOptions {
            max_width: W,
            max_height: W,
            neutral_compare: true,
        },
    )?;
    let resumed = render(session, &replay)?;
    qa::record(
        out,
        "curves.compare",
        "按住对比恢复原片，松开后重现全部曲线",
        (neutral.width, neutral.height) == base.dimensions()
            && neutral.rgba == *base.as_raw()
            && resumed == edited,
        json!({"neutral_exact":neutral.rgba == *base.as_raw(),"replay_peak_u8":peak(&edited,&resumed)}),
    )?;
    let export = session.export(
        &replay,
        ExportOptions {
            path: out.join("export.png"),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    let decoded = image::open(export.out_path)?.into_rgba8();
    ensure!(
        decoded.dimensions() == edited.dimensions(),
        "unexpected PNG dimensions"
    );
    let error = peak(&edited, &decoded);
    qa::record(
        out,
        "curves.export",
        "曲线预览与实际 PNG 导出一致",
        error[..3].iter().all(|&e| e <= 1) && error[3] == 0,
        json!({"rgba_peak_u8":error,"size":decoded.dimensions(),"board":"export.png"}),
    )?;
    let reset = render(session, &Recipe::default())?;
    qa::record(
        out,
        "curves.reset",
        "全组重置后逐像素恢复原图",
        reset == *base,
        json!({"rgba_peak_u8":peak(base,&reset)}),
    )
}

// Boards use full width to retain every tone. Each pair of rows contains the
// render and its absolute difference from neutral at 4x, top to bottom by level.
fn sweep(
    out: &Path,
    session: &mut Session,
    base: &Image,
    id: &str,
    levels: &[i16],
    edit: impl Fn(&mut Recipe, i16),
) -> Result<Vec<Image>> {
    let mut board = Image::new(W, H * 2 * levels.len() as u32);
    let mut frames = Vec::new();
    let mut monotone = true;
    let mut alpha = 0;
    for (index, &level) in levels.iter().enumerate() {
        let mut recipe = Recipe::default();
        edit(&mut recipe, level);
        let frame = render(session, &recipe)?;
        for code in 1..=255 {
            let prev = wedge(&frame, code - 1);
            let now = wedge(&frame, code);
            monotone &= (0..3).all(|c| now[c] >= prev[c]);
        }
        let dy = 2 * H * index as u32;
        for (x, y, px) in frame.enumerate_pixels() {
            let src = base[(x, y)];
            alpha = alpha.max(px[3].abs_diff(src[3]));
            board[(x, y + dy)] = *px;
            board[(x, y + dy + H)] = Rgba(std::array::from_fn(|c| {
                if c == 3 {
                    255
                } else {
                    px[c].abs_diff(src[c]).saturating_mul(4)
                }
            }));
        }
        frames.push(frame);
    }
    board.save(out.join(format!("{id}.png")))?;
    let reset = render(session, &Recipe::default())?;
    let zero_exact = levels
        .iter()
        .position(|&v| v == 0)
        .map(|i| frames[i] == *base);
    qa::record(
        out,
        &format!("curves.{id}.guard"),
        "灰阶单调、透明度不变、重置还原",
        alpha == 0 && monotone && reset == *base && zero_exact.unwrap_or(true),
        json!({"levels":levels,"monotone":monotone,"zero_exact":zero_exact,"alpha_peak_u8":alpha,
            "reset_peak_u8":peak(base,&reset),"board":format!("{id}.png")}),
    )?;
    Ok(frames)
}

fn points(out: &Path, session: &mut Session, base: &Image) -> Result<()> {
    let shifts = [-56, -24, 0, 24, 56];
    for (channel, label) in ["RGB", "R", "G", "B"].into_iter().enumerate() {
        let id = format!("point.{}", label.to_lowercase());
        let frames = sweep(out, session, base, &id, &shifts, |r, d| {
            r.curves[channel].insert(1, (0.5, 0.5 + d as f32 / 255.));
        })?;
        let mut errors = Vec::new();
        let mut center = Vec::new();
        for (frame, shift) in frames.iter().zip(shifts) {
            // For these symmetric knots the central tangent is exactly 1.
            // Subtracting the diagonal reduces each Hermite half to t+t²−t³.
            let mut expected = base.clone();
            for px in expected.pixels_mut() {
                for c in 0..3 {
                    if channel == 0 || channel == c + 1 {
                        let v = px[c] as f32;
                        let t = v.min(255. - v) / 127.5;
                        px[c] = (v + shift as f32 * (t + t * t - t * t * t)).round() as u8;
                    }
                }
            }
            errors.push(peak(&expected, frame));
            center.push(wedge(frame, 128));
        }
        qa::record(
            out,
            &format!("curves.{id}.response"),
            &format!("{label} 中点移动、全色阶及其他通道"),
            errors.iter().all(|e| {
                e.iter().enumerate().all(|(c, &v)| {
                    let target = c < 3 && (channel == 0 || c + 1 == channel);
                    v <= u8::from(target)
                })
            }),
            json!({"shift_u8":shifts,"output_at_128":center,"peak_rgba_error_u8":errors,"board":format!("{id}.png")}),
        )?;
    }
    Ok(())
}

fn parametric(out: &Path, session: &mut Session, base: &Image) -> Result<()> {
    // Independent reference deltas at four display gray levels. Evaluate the
    // two cubic Bezier passes in f64 (control ordinates 0,m0/3,1-m1/3,1),
    // without a sampled LUT. Zero, opposite half and endpoints must stay put.
    let codes = [48, 96, 160, 208];
    let levels = [-100, -40, 0, 40, 100];
    for (index, (key, name, expected)) in [
        (
            "shadows",
            "阴影",
            [
                [-33, -9, 0, 0],
                [-13, -3, 0, 0],
                [0; 4],
                [10, 3, 0, 0],
                [30, 9, 0, 0],
            ],
        ),
        (
            "darks",
            "暗调",
            [
                [-47, -61, -34, -10],
                [-23, -23, -13, -4],
                [0; 4],
                [14, 18, 11, 3],
                [36, 55, 35, 10],
            ],
        ),
        (
            "lights",
            "亮调",
            [
                [-5, -28, -56, -50],
                [-2, -9, -20, -19],
                [0; 4],
                [2, 11, 28, 27],
                [5, 31, 71, 46],
            ],
        ),
        (
            "highlights",
            "高光",
            [
                [0, 0, -12, -36],
                [0, 0, -4, -12],
                [0; 4],
                [0, 0, 5, 15],
                [0, 0, 13, 36],
            ],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("region.{key}");
        let frames = sweep(out, session, base, &id, &levels, |r, v| {
            r.params.parametric_regions[index] = v as f32
        })?;
        let actual: Vec<_> = frames
            .iter()
            .map(|f| codes.map(|x| i16::from(wedge(f, x)[0]) - i16::from(x)))
            .collect();
        let close = actual
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .all(|(&a, &e)| a.abs_diff(e) <= 1);
        let protected = frames.iter().all(|f| {
            (0..=255).all(|x| {
                let [r, g, b] = wedge(f, x);
                let fixed =
                    x == 0 || x == 255 || (index == 0 && x >= 128) || (index == 3 && x < 128);
                r == g && g == b && (!fixed || [r, g, b] == wedge(base, x))
            })
        });
        qa::record(
            out,
            &format!("curves.{id}.response"),
            &format!("参数曲线{name} · 方向、幅度、保护区和中性灰"),
            close && protected,
            json!({"input":codes,"levels":levels,"actual_delta_u8":actual,"expected_delta_u8":expected,
                "protected":protected,"board":format!("{id}.png")}),
        )?;
    }
    for (index, (name, axis, levels, code, expected)) in [
        ("阴影", 0, [10, 25, 42], 80, [2, 11, 19]),
        ("中间调", 1, [33, 50, 67], 144, [14, 27, 36]),
        ("高光", 3, [58, 75, 90], 160, [34, 9, 3]),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("split.{index}");
        let frames = sweep(out, session, base, &id, &levels, |r, v| {
            r.params.parametric_regions[axis] = 70.;
            r.params.parametric_splits[index] = v as f32;
        })?;
        let actual: Vec<_> = frames
            .iter()
            .map(|f| i16::from(wedge(f, code)[0]) - i16::from(code))
            .collect();
        qa::record(
            out,
            &format!("curves.{id}.response"),
            &format!("参数曲线{name}分界点 · 独立移动"),
            actual
                .iter()
                .zip(expected)
                .all(|(&a, e)| a.abs_diff(e) <= 1),
            json!({"input":code,"percent":levels,"actual_delta_u8":actual,"expected_delta_u8":expected,"board":format!("{id}.png")}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires wgpu"]
fn curves() -> Result<()> {
    qa::run("curves", |out| {
        let path = out.join("chart.png");
        let input = chart();
        input.save(&path)?;
        let mut session = qa::session(&path)?;
        let base = render(&mut session, &Recipe::default())?;
        base.save(out.join("neutral.png"))?;
        let error = peak(&input, &base);
        qa::record(
            out,
            "curves.neutral",
            "中性曝光阶梯、逐通道色阶与透明度",
            error[..3].iter().all(|&e| e <= 1) && error[3] == 0,
            json!({"rgba_peak_u8":error,"renderer":session.capabilities().renderer_identity,"board":"neutral.png"}),
        )?;
        points(out, &mut session, &base)?;
        parametric(out, &mut session, &base)?;
        combined(out, &mut session, &base)
    })
}
