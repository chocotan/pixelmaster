//! Real SDK previews of the six skin-material cells and their shared preset controls.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::{
    semantics::{FineSemantic, LocalToneSemantic},
    SkinTexturePreset,
};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

#[derive(Default)]
struct Delta {
    pixels: usize,
    visible: usize,
    sum: u64,
    peak: u8,
    brighter: usize,
    darker: usize,
    outside: usize,
    alpha: usize,
    protected: Vec<usize>,
}

fn measure(base: &RgbaImage, on: &RgbaImage, face: Rect, locks: &[Rect]) -> Result<Delta> {
    ensure!(base.dimensions() == on.dimensions(), "肤质预览尺寸变化");
    let mut d = Delta {
        protected: vec![0; locks.len()],
        ..Default::default()
    };
    for (i, (a, b)) in base.pixels().zip(on.pixels()).enumerate() {
        if a == b {
            continue;
        }
        d.alpha += usize::from(a[3] != b[3]);
        let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
        let rgb = [0, 1, 2].map(|c| b[c] as i32 - a[c] as i32);
        let peak = *rgb.map(i32::unsigned_abs).iter().max().unwrap() as u8;
        let dy = 299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2];
        d.pixels += 1;
        d.visible += usize::from(peak >= 3);
        d.sum += rgb
            .map(|c| c.unsigned_abs() as u64)
            .into_iter()
            .sum::<u64>();
        d.peak = d.peak.max(peak);
        d.brighter += usize::from(dy > 0);
        d.darker += usize::from(dy < 0);
        d.outside += usize::from(!qa::contains(face, x, y));
        for (k, &rect) in locks.iter().enumerate() {
            d.protected[k] += usize::from(qa::contains(rect, x, y));
        }
    }
    Ok(d)
}

fn scene(out: &Path, name: &str, face: Rect, locks: &[Rect], sweep: bool) -> Result<()> {
    let input = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&input)?;
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    ensure!(base.dimensions() == (1000, 1500), "{name} 非预期的预览尺寸");
    let [l, t, r, b] = face;
    let mut cases = Vec::new();
    if sweep {
        cases.extend([
            ("gloss40", "光泽度 +40", [40., 0., 0.], None),
            ("gloss100", "光泽度 +100", [100., 0., 0.], None),
            ("matte40", "光泽度 −40", [-40., 0., 0.], None),
            ("matte100", "光泽度 −100", [-100., 0., 0.], None),
            ("detail40", "纹理度 +40", [0., 40., 0.], None),
            ("detail100", "纹理度 +100", [0., 100., 0.], None),
            ("soft40", "纹理度 −40", [0., -40., 0.], None),
            ("soft100", "纹理度 −100", [0., -100., 0.], None),
            ("clarity40", "清晰度 40", [0., 0., 40.], None),
            ("clarity100", "清晰度 100", [0., 0., 100.], None),
            ("bypass1", "纹理度 +1 不超过混合门槛", [0., 1., 0.], None),
            ("bypass2", "纹理度 −2 不超过混合门槛", [0., -2., 0.], None),
            (
                "matte",
                "哑光",
                [-40., 30., 20.],
                Some(SkinTexturePreset::Matte),
            ),
            (
                "satin",
                "缎面",
                [20., 20., 5.],
                Some(SkinTexturePreset::Satin),
            ),
            (
                "dewy",
                "水光",
                [60., -30., 10.],
                Some(SkinTexturePreset::Dewy),
            ),
        ]);
    }
    cases.extend([
        ("mixed", "全正向联动", [100., 100., 100.], None),
        ("off", "预设归零", [0.; 3], Some(SkinTexturePreset::Off)),
    ]);
    let mut prior = 0;
    let mut recipe = Recipe::default();
    recipe.params.active_face = -1.;
    for (key, label, levels, preset) in cases {
        if let Some(p) = preset {
            recipe.params.apply_skin_texture_preset(p);
        } else {
            [
                recipe.params.skin_glow,
                recipe.params.skin_texture,
                recipe.params.skin_clarity,
            ] = levels;
        }
        let v = recipe.params.selected_skin_texture();
        let active = [v.gloss, v.texture, v.clarity];
        let on = qa::preview(&mut s, &recipe, 1500)?;
        let d = measure(&base, &on, face, locks)?;
        if key == "mixed" {
            let analysis = s.analysis_snapshot().context("未取得肤质人脸分析")?;
            let bank = analysis.bank().context("未取得肤质语义掩码")?;
            // RGB diagnostic for attribution only. Pass/fail uses the fixed photo windows.
            RgbImage::from_fn(r - l, b - t, |x, y| {
                let px = ((x + l) as f32 + 0.5) * analysis.proxy_width as f32 / base.width() as f32;
                let py =
                    ((y + t) as f32 + 0.5) * analysis.proxy_height as f32 / base.height() as f32;
                let mut channels = [0u8; 3];
                for slot in 0..bank.slots() {
                    let mask = bank.slot(
                        py as usize * analysis.proxy_width as usize + px as usize,
                        slot,
                    );
                    channels[0] = channels[0].max(mask[LocalToneSemantic::Eyes as usize]);
                    channels[1] = channels[1].max(mask[LocalToneSemantic::FaceSkin as usize]);
                    if let Some(fine) = &analysis.fine_masks[slot] {
                        channels[2] = channels[2].max(fine.sample(
                            px as u32,
                            py as u32,
                            FineSemantic::EyeGlasses,
                        ));
                    }
                }
                Rgb(channels)
            })
            .save(out.join(format!("{name}-eye-skin-glasses.png")))?;
        }
        let effect = if key == "off" || key.starts_with("bypass") {
            d.pixels == 0
        } else {
            d.visible > 0 && (!key.ends_with("100") || d.sum > prior)
        };
        let direction = (!key.starts_with("gloss") || d.darker == 0)
            && (!key.starts_with("matte") || preset.is_some() || d.brighter == 0);
        let file = format!("{name}-{key}.png");
        qa::comparison_x8(face, &base, &[&on]).save(out.join(&file))?;
        qa::record(
            out,
            &format!("{name}.{key}"),
            label,
            effect
                && direction
                && levels == active
                && d.outside == 0
                && d.alpha == 0
                && d.protected.iter().all(|&n| n == 0),
            json!({"gloss_texture_clarity":active,"face":face,"locks":locks,"protected_pixels":d.protected,"changed":d.pixels,
                "changed_ge3":d.visible,"rgb_abs_sum":d.sum,"peak":d.peak,"brighter":d.brighter,"darker":d.darker,
                "outside":d.outside,"alpha":d.alpha,"board":file,"difference_gain":8}),
        )?;
        prior = d.sum;
    }
    if sweep {
        // A per-face zero must take precedence over all three global amounts.
        let mut scoped = Recipe::default();
        scoped.params.active_face = -1.;
        scoped
            .params
            .apply_skin_texture_preset(SkinTexturePreset::Satin);
        scoped.params.active_face = 0.;
        scoped
            .params
            .apply_skin_texture_preset(SkinTexturePreset::Off);
        let muted = qa::preview(&mut s, &scoped, 1500)?;
        qa::record(
            out,
            &format!("{name}.face_zero"),
            "单人显式关闭覆盖全局缎面",
            scoped.params.skin_texture_values().preset() == Some(SkinTexturePreset::Satin)
                && scoped.params.selected_skin_texture().preset() == Some(SkinTexturePreset::Off)
                && muted == base,
            json!({"changed":measure(&base,&muted,face,locks)?.pixels}),
        )?;
        let (w, h) = image::image_dimensions(input)?;
        let neutral = qa::preview(&mut s, &Recipe::default(), w.max(h))?;
        recipe
            .params
            .apply_skin_texture_preset(SkinTexturePreset::Satin);
        let preview = qa::preview(&mut s, &recipe, w.max(h))?;
        let path = out.join(format!("{name}-satin-export.png"));
        s.export(
            &recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(path)?.into_rgba8();
        let full_face = [
            l * w / 1000,
            t * h / 1500,
            (r * w).div_ceil(1000),
            (b * h).div_ceil(1500),
        ];
        let full = measure(&neutral, &export, full_face, &[])?;
        let mismatch = preview
            .pixels()
            .zip(export.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            &format!("{name}.export"),
            "缎面原尺寸预览与 PNG 导出一致",
            full.visible > 0
                && full.outside == 0
                && full.alpha == 0
                && preview.dimensions() == (w, h)
                && preview == export,
            json!({"changed":full.pixels,"changed_ge3":full.visible,"outside":full.outside,"alpha":full.alpha,
                   "mismatch":mismatch,"preview":preview.dimensions(),"export":export.dimensions()}),
        )?;
    }
    Ok(())
}

// Export before the first preview. A preview would install the analysis
// material and hide a missing cold-start dependency.
fn cold_satin_export(out: &Path) -> Result<(bool, serde_json::Value)> {
    let source = qa::photo("DSC07526.jpg")?;
    let mut sdk = qa::session(&source)?;
    let analysis_on_open = sdk.analysis_snapshot().is_some();
    let mut recipe = Recipe::default();
    recipe.params.active_face = -1.;
    recipe
        .params
        .apply_skin_texture_preset(SkinTexturePreset::Satin);
    let export = |sdk: &mut pm_sdk::Session, recipe: &Recipe, name: &str| -> Result<RgbaImage> {
        let path = out.join(format!("DSC07526-{name}.png"));
        sdk.export_with_max_edge(
            recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
            Some(800),
        )?;
        Ok(image::open(path)?.into_rgba8())
    };
    let cold = export(&mut sdk, &recipe, "satin-cold")?;
    let warm = export(&mut sdk, &recipe, "satin-warm")?;
    let neutral = export(&mut sdk, &Recipe::default(), "satin-neutral")?;
    drop(sdk);
    // A separate session must compute its own preview, not reuse the export frame.
    let mut preview_session = qa::session(&source)?;
    let base = qa::preview(&mut preview_session, &Recipe::default(), 800)?;
    let preview = qa::preview(&mut preview_session, &recipe, 800)?;
    let face = [205, 186, 339, 353];
    let d = measure(&base, &cold, face, &[])?;
    ensure!(
        base.dimensions() == (533, 800),
        "unexpected preview size for DSC07526"
    );
    let board = "DSC07526-satin-cold-x8.png";
    qa::comparison_x8(face, &base, &[&cold]).save(out.join(board))?;
    let preview_equal = cold == preview;
    let repeat_equal = cold == warm;
    let neutral_equal = neutral == base;
    Ok((
        preview_equal
            && repeat_equal
            && neutral_equal
            && d.visible > 0
            && d.outside == 0
            && d.alpha == 0,
        json!({"face":face,"changed":d.pixels,"changed_ge3":d.visible,
            "peak":d.peak,"outside":d.outside,"alpha":d.alpha,"board":board,
            "difference_gain":8,"preview_equal":preview_equal,"repeat_equal":repeat_equal,
            "neutral_equal":neutral_equal,"analysis_on_open":analysis_on_open}),
    ))
}

#[test]
#[ignore = "requires local models and wgpu"]
fn skintexture() -> Result<()> {
    qa::run("skintexture", |out| {
        let (ok, metrics) = cold_satin_export(out)
            .unwrap_or_else(|error| (false, json!({"reason":format!("{error:#}")})));
        qa::record(
            out,
            "DSC07526.cold_satin_export",
            "首次限边导出缎面肤质和同尺寸预览一致",
            ok,
            metrics,
        )?;
        // Fixed preview coordinates independent of the masks under test.
        // Eyes, brow, mouth, microphone, hair.
        scene(
            out,
            "DSC01881",
            [320, 215, 670, 650],
            &[
                [425, 385, 457, 395],
                [544, 390, 573, 402],
                [415, 343, 441, 347],
                [463, 520, 521, 545],
                [455, 638, 528, 678],
                [417, 160, 558, 196],
            ],
            true,
        )?;
        // Eyes, lip, hair and the previously misidentified red headpiece.
        scene(
            out,
            "DSC08829",
            [348, 398, 637, 716],
            &[
                [405, 492, 429, 503],
                [525, 481, 548, 490],
                [471, 614, 502, 625],
                [440, 321, 536, 413],
                [669, 264, 723, 317],
            ],
            false,
        )?;
        // Eyes, lips, hair pin, frame at the nose bridge and lower left rim.
        scene(
            out,
            "DSC06729",
            [370, 427, 683, 785],
            &[
                [451, 574, 471, 583],
                [566, 561, 586, 570],
                [510, 685, 540, 691],
                [352, 510, 389, 517],
                [515, 565, 524, 568],
                [426, 650, 435, 653],
                [434, 654, 438, 656],
            ],
            false,
        )
    })
}
