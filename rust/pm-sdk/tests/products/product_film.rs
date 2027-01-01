//! Global film simulation, user LUTs and the desktop's "export .cube" path.
//! Exercise S7 through a real SDK Session. No photographs or model weights needed.
use crate::qa;
use anyhow::{ensure, Result};
use image::{Rgb, RgbImage, Rgba, RgbaImage as Image};
use pm_engine::cube_lut::{
    global_film_catalog, CubeLut3D, LutInputColorSpace as Space, CUSTOM_GLOBAL_LUT_ID,
};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, Session};
use serde_json::json;
use std::{collections::BTreeSet, fs, path::Path};

const W: u32 = 256;
const H: u32 = 128;

fn chart() -> Image {
    // All gray levels, an alpha ramp, then many hues spanning all six tetrahedra.
    Image::from_fn(W, H, |x, y| {
        let v = x as u8;
        if y < 16 {
            Rgba([v, v, v, if y < 8 { v } else { 255 }])
        } else {
            let i = x / 16 + (y / 16 - 1) * 16;
            if i < 8 {
                // Cube vertices are exact knots after sRGB baking, even for
                // nonlinear transforms and gamut mapping.
                return Rgba([
                    ((i & 1) * 255) as u8,
                    ((i >> 1 & 1) * 255) as u8,
                    ((i >> 2) * 255) as u8,
                    255,
                ]);
            }
            Rgba([
                (i * 73 + 47) as u8,
                (i * 37 + 90) as u8,
                (i * 149 + 27) as u8,
                255,
            ])
        }
    })
}

fn recipe(id: u32, path: Option<&Path>, space: Space) -> Recipe {
    let mut r = Recipe {
        global_lut_path: path.map(Path::to_owned),
        ..Recipe::default()
    };
    r.params.global_lut_id = id as f32;
    r.params.global_lut_color_space = space.as_f32();
    r
}

fn preview(session: &mut Session, recipe: &Recipe) -> Result<Image> {
    let image = qa::preview(session, recipe, W)?;
    ensure!(image.dimensions() == (W, H), "film preview size changed");
    Ok(image)
}

fn rgb(p: &Rgba<u8>) -> [u8; 3] {
    [p[0], p[1], p[2]]
}

fn error(a: &Image, b: &Image) -> (f64, u8) {
    let mut sum = 0u64;
    let mut peak = 0;
    for (a, b) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            let d = a[c].abs_diff(b[c]);
            sum += u64::from(d);
            peak = peak.max(d);
        }
    }
    (sum as f64 / f64::from(W * H * 3), peak)
}

fn map_rgb(src: &Image, f: impl Fn([u8; 3]) -> [u8; 3]) -> Image {
    Image::from_fn(W, H, |x, y| {
        let p = src.get_pixel(x, y);
        let [r, g, b] = f(rgb(p));
        Rgba([r, g, b, p[3]])
    })
}

fn evidence(out: &Path, id: &str, a: &Image, b: &Image) -> Result<()> {
    b.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(W, H, |x, y| {
        let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
        Rgb([0, 1, 2].map(|c| p[c].abs_diff(q[c]).saturating_mul(8)))
    })
    .save(out.join(format!("{id}_diff_x8.png")))?;
    Ok(())
}

struct Bench<'a> {
    out: &'a Path,
    base: Image,
    session: Session,
}

impl Bench<'_> {
    // The CPU reference evaluates the published LUT, independently of GPU upload,
    // cache invalidation, shader interpolation, and the strength uniform.
    fn check(
        &mut self,
        id: &str,
        name: &str,
        mut r: Recipe,
        expected: &Image,
        bw: Option<bool>,
    ) -> Result<Image> {
        let full = preview(&mut self.session, &r)?;
        r.params.global_lut_strength = 50.;
        let half = preview(&mut self.session, &r)?;
        r.params.global_lut_strength = 0.;
        let zero = preview(&mut self.session, &r)?;
        let (mean, peak) = error(&full, expected);
        if peak > 4 || mean >= 0.5 {
            evidence(self.out, &format!("{id}_reference"), &full, expected)?;
        }
        let (full_delta, _) = error(&full, &self.base);
        let (half_delta, _) = error(&half, &self.base);
        let mut midpoint_error = 0;
        let mut alpha_error = 0;
        let mut gray_spread = 0;
        let mut color_spread = 0;
        for (x, y, p) in full.enumerate_pixels() {
            let a = self.base.get_pixel(x, y);
            let b = half.get_pixel(x, y);
            for c in 0..3 {
                let target = ((u16::from(a[c]) + u16::from(p[c])) / 2) as u8;
                midpoint_error = midpoint_error.max(b[c].abs_diff(target));
            }
            alpha_error = alpha_error
                .max(a[3].abs_diff(p[3]))
                .max(a[3].abs_diff(b[3]));
            let span = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if y < 16 {
                gray_spread = gray_spread.max(span);
            }
            color_spread = color_spread.max(span);
        }
        let film_color_ok = match bw {
            Some(true) => color_spread <= 1,
            Some(false) => gray_spread <= 1 && color_spread > 32,
            None => true, // A user transform can deliberately color the gray axis.
        };
        qa::record(
            self.out,
            id,
            name,
            mean < 0.5
                && peak <= 4
                && full_delta > 1.
                && (half_delta / full_delta - 0.5).abs() < 0.05
                && midpoint_error <= 1
                && alpha_error == 0
                && zero == self.base
                && film_color_ok,
            json!({"expected_mae":mean, "expected_max":peak, "full_mae":full_delta, "half_mae":half_delta,
                   "midpoint_max":midpoint_error, "alpha_max":alpha_error, "zero_exact":zero == self.base,
                   "gray_chroma_max":gray_spread, "chroma_max":color_spread,"bw":bw}),
        )?;
        evidence(self.out, id, &self.base, &full)?;
        Ok(full)
    }

    fn bake(&mut self, id: &str, name: &str, lut: &CubeLut3D, mut source: Recipe) -> Result<()> {
        self.bake_at(id, name, lut, &mut source, 40.)
    }

    fn bake_at(
        &mut self,
        id: &str,
        name: &str,
        lut: &CubeLut3D,
        source: &mut Recipe,
        percent: f32,
    ) -> Result<()> {
        // Match adjust/film.rs: bake the selected intensity into the exported
        // table, then load it as an external sRGB LUT at 100%.
        source.params.global_lut_strength = percent;
        let original = preview(&mut self.session, source)?;
        let space = Space::from_f32(source.params.global_lut_color_space);
        let baked = lut.baked_for_export(space, percent / 100., Some(name))?;
        let path = self.out.join(format!("{id}.cube"));
        fs::write(&path, baked.to_cube_string_with_comments(&[]))?;
        let imported = preview(
            &mut self.session,
            &recipe(CUSTOM_GLOBAL_LUT_ID, Some(&path), Space::Srgb),
        )?;
        let (mean, peak) = error(&original, &imported);
        let mut vertex_peak = 0;
        for i in 0..8 {
            let p = original.get_pixel(i * 16 + 8, 24);
            let q = imported.get_pixel(i * 16 + 8, 24);
            for c in 0..3 {
                vertex_peak = vertex_peak.max(p[c].abs_diff(q[c]));
            }
        }
        evidence(self.out, id, &original, &imported)?;
        original.save(self.out.join(format!("{id}_before.png")))?;
        qa::record(
            self.out,
            id,
            name,
            mean < 0.25 && vertex_peak <= 1 && peak <= 2 && (percent > 0. || self.base == imported),
            json!({"export_edge":baked.size,"mae":mean,"max":peak,"vertex_max":vertex_peak,"source_strength":percent,"import_strength":100}),
        )
    }

    fn png(&mut self, id: &str, name: &str, r: &Recipe) -> Result<()> {
        let expected = preview(&mut self.session, r)?;
        let path = self.out.join(format!("{id}.png"));
        self.session.export(
            r,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                ..Default::default()
            },
        )?;
        let file = image::open(path)?.into_rgba8();
        ensure!(file.dimensions() == (W, H), "unexpected PNG export size");
        let (mean, peak) = error(&expected, &file);
        let alpha_ok = file
            .pixels()
            .zip(expected.pixels())
            .all(|(p, q)| p[3] == q[3]);
        qa::record(
            self.out,
            id,
            name,
            mean < 0.25 && peak <= 2 && alpha_ok,
            json!({"mae":mean,"max":peak,"alpha_exact":alpha_ok}),
        )
    }
}

fn reference(base: &Image, lut: &CubeLut3D, space: Space) -> Image {
    map_rgb(base, |p| {
        lut.apply_srgb(p.map(|v| f32::from(v) / 255.), space)
            .map(|v| (v * 255.).round() as u8)
    })
}

#[test]
#[ignore = "requires wgpu"]
fn film() -> Result<()> {
    qa::run("film", |out| {
        let input = out.join("chart.png");
        let chart = chart();
        chart.save(&input)?;
        let mut session = qa::session(&input)?;
        let base = preview(&mut session, &Recipe::default())?;
        let (_, peak) = error(&base, &chart);
        let alpha_ok = base.pixels().zip(chart.pixels()).all(|(p, q)| p[3] == q[3]);
        qa::record(
            out,
            "film.source",
            "色卡原色和透明度渐变",
            peak <= 1 && alpha_ok,
            json!({"max":peak,"alpha_exact":alpha_ok}),
        )?;
        base.save(out.join("base.png"))?;
        let mut bench = Bench { out, base, session };

        let catalog = global_film_catalog()?;
        let mut seen = BTreeSet::new();
        for entry in &catalog.entries {
            let lut = catalog.load_by_id(entry.id)?;
            let expected = reference(&bench.base, &lut, Space::Srgb);
            // A prior custom LUT's input space must not bleed into a film preset.
            let r = recipe(entry.id, None, Space::ArriLogC3);
            let full = bench.check(
                &format!("film.builtin.{}", entry.slug),
                &format!("{} 强度、色彩与透明度", entry.name_zh),
                r,
                &expected,
                Some(entry.is_bw),
            )?;
            seen.insert(full.into_raw());
        }
        let ids: BTreeSet<_> = catalog.entries.iter().map(|m| m.id).collect();
        qa::record(
            out,
            "film.catalog",
            "31 款内置胶片逐款生效且结果互异",
            ids == (1..=31).collect() && seen.len() == 31,
            json!({"ids":ids,"distinct":seen.len()}),
        )?;
        bench.bake(
            "film.bake.builtin",
            "内置胶片导出后按原强度复现",
            &*catalog.load_by_id(1)?,
            recipe(1, None, Space::Srgb),
        )?;
        bench.png(
            "film.png.builtin",
            "胶片模拟 PNG 与实时预览一致",
            &recipe(1, None, Space::Srgb),
        )?;

        // Hand-authored red-fastest .cube: red rises, blue falls, green stays fixed.
        let cube = out.join("warm.cube");
        let warm = "LUT_3D_SIZE 2\n0.25 0 0\n1 0 0\n0.25 1 0\n1 1 0\n0.25 0 0.5\n1 0 0.5\n0.25 1 0.5\n1 1 0.5\n";
        fs::write(&cube, warm)?;
        let lut = CubeLut3D::from_file(&cube)?;
        let mut spaces = BTreeSet::new();
        for space in Space::ALL {
            let r = recipe(CUSTOM_GLOBAL_LUT_ID, Some(&cube), space);
            let expected = if space == Space::Srgb {
                map_rgb(&bench.base, |[r, g, b]| {
                    [((255. + 3. * f32::from(r)) / 4.).round() as u8, g, b / 2]
                })
            } else {
                reference(&bench.base, &lut, space)
            };
            let full = bench.check(
                &format!("film.cube.{}", space.as_u32()),
                &format!("外部 LUT {} 色彩方向与强度", space.label_zh()),
                r,
                &expected,
                None,
            )?;
            spaces.insert(full.into_raw());
        }
        qa::record(
            out,
            "film.spaces",
            "五种输入空间产生不同映射",
            spaces.len() == 5,
            json!({"distinct":spaces.len()}),
        )?;
        bench.bake(
            "film.bake.linear",
            "线性空间 LUT 烘焙为 sRGB 后复现",
            &lut,
            recipe(CUSTOM_GLOBAL_LUT_ID, Some(&cube), Space::Linear),
        )?;
        bench.bake(
            "film.bake.prophoto",
            "ProPhoto 超色域颜色烘焙后保留原强度",
            &lut,
            recipe(CUSTOM_GLOBAL_LUT_ID, Some(&cube), Space::ProPhotoRgb),
        )?;
        bench.png(
            "film.png.prophoto",
            "ProPhoto LUT 的 PNG 与实时预览一致",
            &recipe(CUSTOM_GLOBAL_LUT_ID, Some(&cube), Space::ProPhotoRgb),
        )?;

        let hald = out.join("swap.png");
        RgbImage::from_fn(64, 64, |x, y| {
            let i = x + 64 * y;
            Rgb([i / 256, (i / 16) % 16, i % 16].map(|v| (17 * v) as u8))
        })
        .save(&hald)?;
        let swap = map_rgb(&bench.base, |[r, g, b]| [b, g, r]);
        let mut r = recipe(CUSTOM_GLOBAL_LUT_ID, Some(&hald), Space::Srgb);
        bench.check(
            "film.hald",
            "HaldCLUT 红蓝互换并保护绿色、灰轴、透明度",
            r.clone(),
            &swap,
            None,
        )?;
        let active = preview(&mut bench.session, &r)?;
        let neutral = bench.session.render_preview(
            &r,
            PreviewOptions {
                max_width: W,
                max_height: H,
                neutral_compare: true,
            },
        )?;
        let restored = preview(&mut bench.session, &r)?;
        r.params.global_lut_id = 0.;
        let off = preview(&mut bench.session, &r)?;
        qa::record(
            out,
            "film.bypass",
            "原片对比、恢复与保留路径时关闭 LUT",
            neutral.rgba == *bench.base.as_raw() && restored == active && off == bench.base,
            json!({"neutral_exact":neutral.rgba==*bench.base.as_raw(),"restore_exact":restored==active,"off_exact":off==bench.base}),
        )?;

        let identity = out.join("identity16.png");
        image::ImageBuffer::from_fn(64, 64, |x, y| {
            let i = x + 64 * y;
            Rgb([i % 16, (i / 16) % 16, i / 256].map(|v| (4369 * v) as u16))
        })
        .save(&identity)?;
        let unchanged = preview(
            &mut bench.session,
            &recipe(CUSTOM_GLOBAL_LUT_ID, Some(&identity), Space::Srgb),
        )?;
        qa::record(
            out,
            "film.hald16",
            "切换到 16 位恒等 HaldCLUT 后原图逐像素不变",
            unchanged == bench.base,
            json!({"max":error(&unchanged,&bench.base).1,"rgba_exact":unchanged==bench.base}),
        )?;

        let domain = out.join("domain.cube");
        fs::write(
            &domain,
            format!("DOMAIN_MIN 0.125 0 0\nDOMAIN_MAX 0.875 1 1\n{warm}"),
        )?;
        let mut r = recipe(CUSTOM_GLOBAL_LUT_ID, Some(&domain), Space::Srgb);
        let expected = map_rgb(&bench.base, |[r, g, b]| {
            let red = ((f32::from(r) / 255. - 0.125) / 0.75).clamp(0., 1.);
            [((0.25 + 0.75 * red) * 255.).round() as u8, g, b / 2]
        });
        bench.check(
            "film.cube.domain",
            "自定义输入范围仅重映射指定通道",
            r.clone(),
            &expected,
            None,
        )?;
        let domain_lut = CubeLut3D::from_file(&domain)?;
        bench.bake(
            "film.bake.domain",
            "带输入范围的 LUT 烘焙后保留原强度",
            &domain_lut,
            r.clone(),
        )?;
        bench.bake_at(
            "film.bake.domain.zero",
            "限定输入范围的零强度导出仍为恒等表",
            &domain_lut,
            &mut r,
            0.,
        )?;
        bench.bake_at(
            "film.bake.domain.full",
            "限定输入范围的满强度导出匹配预览",
            &domain_lut,
            &mut r,
            100.,
        )?;

        // S7 clamps after interpolating .cube entries, before blending with
        // the input color. Clipping each vertex before interpolation is different.
        let signed = out.join("contrast.cube");
        fs::write(&signed,"LUT_3D_SIZE 2\n-0.5 0 0\n1.5 0 0\n-0.5 1 0\n1.5 1 0\n-0.5 0 1\n1.5 0 1\n-0.5 1 1\n1.5 1 1\n")?;
        let extended = CubeLut3D::from_file(&signed)?;
        let mut r = recipe(CUSTOM_GLOBAL_LUT_ID, Some(&signed), Space::Srgb);
        let expected = map_rgb(&bench.base, |[r, g, b]| {
            [
                ((f32::from(r) * 2. - 127.5).clamp(0., 255.)).round() as u8,
                g,
                b,
            ]
        });
        bench.check(
            "film.cube.extended",
            "外部 LUT 先插值再限制输出范围",
            r.clone(),
            &expected,
            None,
        )?;
        bench.bake_at(
            "film.bake.extended",
            "含超范围表项的部分强度导出匹配预览",
            &extended,
            &mut r,
            40.,
        )?;
        bench.bake_at(
            "film.bake.extended.full",
            "含超范围表项的满强度导出匹配预览",
            &extended,
            &mut r,
            100.,
        )?;

        let invalid = out.join("truncated.cube");
        fs::write(&invalid, "LUT_3D_SIZE 2\n0 0 0\n")?;
        let bad = recipe(CUSTOM_GLOBAL_LUT_ID, Some(&invalid), Space::Srgb);
        let import_rejected = CubeLut3D::from_file(&invalid).is_err();
        let render_rejected = preview(&mut bench.session, &bad).is_err();
        let recovered = preview(&mut bench.session, &Recipe::default())? == bench.base;
        qa::record(
            out,
            "film.invalid",
            "拒绝残缺 LUT 且原片可恢复",
            import_rejected && render_rejected && recovered,
            json!({"import_rejected":import_rejected,"render_rejected":render_rejected,"recovered":recovered}),
        )?;
        Ok(())
    })
}
