//! Reference color matching through the same recipe fields as the desktop picker.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::color_match::{srgb_to_lab_d65, ColorMatchStats};
use pm_sdk::{PreviewOptions, Recipe, SdkConfig, Session};
use serde::Serialize;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 960;
type BoxPx = [u32; 4];
const NIGHT_CHEEK: BoxPx = [244, 299, 258, 316];
const NIGHT_ARM: BoxPx = [263, 610, 286, 636];

#[derive(Default, Serialize)]
struct Delta {
    dl: f64,
    db: f64,
    abs_l: f64,
    norm_ab: f64,
    rgb_mae: f64,
}

// Use the original u8 preview pairs, never the magnified evidence images.
fn delta(a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: BoxPx) -> Delta {
    let lab = |p: &image::Rgba<u8>| srgb_to_lab_d65([0, 1, 2].map(|i| f32::from(p[i]) / 255.));
    let mut m = Delta::default();
    for y in y0..y1 {
        for x in x0..x1 {
            let (p, q) = (&a[(x, y)], &b[(x, y)]);
            let [l, u, v] = lab(p);
            let [ll, uu, vv] = lab(q);
            m.dl += f64::from(ll - l);
            m.db += f64::from(vv - v);
            m.abs_l += f64::from((ll - l).abs());
            m.norm_ab += f64::from((uu - u).hypot(vv - v));
            for c in 0..3 {
                m.rgb_mae += f64::from(p[c].abs_diff(q[c]));
            }
        }
    }
    let n = f64::from((x1 - x0) * (y1 - y0));
    m.dl /= n;
    m.db /= n;
    m.abs_l /= n;
    m.norm_ab /= n;
    m.rgb_mae /= n * 3.;
    m
}

fn pick(path: &Path) -> Result<Recipe> {
    let mut recipe = Recipe::default();
    recipe.params.color_match_stats = ColorMatchStats::from_image_file(path)?;
    recipe.color_match_ref_path = Some(path.to_owned());
    recipe.params.color_match_strength = 75.;
    Ok(recipe)
}

fn render(s: &mut Session, recipe: &Recipe) -> Result<RgbaImage> {
    let frame = qa::preview(s, recipe, EDGE)?;
    ensure!(
        frame.height() == EDGE && frame.width().abs_diff(640) <= 1,
        "unexpected portrait geometry"
    );
    Ok(frame)
}

// Change only the bytes behind one reference path, including a byte-identical
// copy of the source. Never write into the private fixture directory.
fn reference_cache(out: &Path) -> Result<()> {
    let path = out.join("DSC07526-base.png");
    let reference = out.join("DSC07526-reference.png");
    let slot = out.join("current.png");
    let mut s = qa::session(&path)?;
    let mut edits = Recipe::default();
    edits.params.exposure = -0.5;
    let base = render(&mut s, &edits)?;
    std::fs::copy(&reference, &slot)?;
    let mut recipe = pick(&slot)?;
    recipe.params.exposure = edits.params.exposure;
    recipe.params.color_match_skin_protect = 0.;
    let prior = render(&mut s, &recipe)?;
    let area = [0, 0, base.width(), base.height()];
    let effect = delta(&base, &prior, area);
    qa::record(
        out,
        "cache.active",
        "已有曝光调整上叠加暖色追色",
        effect.db > 1. && effect.rgb_mae > 3.,
        json!({"effect":effect}),
    )?;

    s.prebake_target_photo(&path, &recipe, 7, [0; 32], false)?;
    let cache = s.background_cache_handle();
    let lookup = || cache.load_effect_pyramid_preview(&path, &recipe, [0; 32], 7, 512, false);
    let warm = lookup()?.is_some();

    // Keep the original non-neutral statistics. A stale LUT or the statistics
    // fallback must not override identity when the new reference is the source.
    std::fs::copy(&path, &slot)?;
    let stale = lookup()?.is_some();
    qa::record(
        out,
        "cache.prebake",
        "参考内容改变后不复用旧的预烘焙缩略图",
        warm && !stale,
        json!({"before_hit":warm,"after_hit":stale}),
    )?;
    identical(
        out,
        "cache.alias",
        "同路径改用源图副本，仅保留已有曝光",
        &base,
        &render(&mut s, &recipe)?,
    )?;
    recipe.params.color_match_strength = 100.;
    identical(
        out,
        "cache.identity",
        "同源缓存命中后改变强度仍零漂移",
        &base,
        &render(&mut s, &recipe)?,
    )?;
    recipe.params.color_match_strength = 75.;
    std::fs::copy(reference, &slot)?;
    identical(
        out,
        "cache.restore",
        "同路径恢复参考内容，逐像素复现",
        &prior,
        &render(&mut s, &recipe)?,
    )
}

fn evidence(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    b.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(a.width(), a.height(), |x, y| {
        Rgb([0, 1, 2].map(|i| a[(x, y)][i].abs_diff(b[(x, y)][i]).saturating_mul(8)))
    })
    .save(out.join(format!("{id}-diff-x8.png")))?;
    Ok(())
}

fn identical(out: &Path, id: &str, title: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    let mut peak = 0;
    let mut changed = 0;
    for (p, q) in a.pixels().zip(b.pixels()) {
        changed += usize::from(p != q);
        for c in 0..4 {
            peak = peak.max(p[c].abs_diff(q[c]));
        }
    }
    if changed > 0 {
        evidence(out, id, a, b)?;
    }
    qa::record(
        out,
        id,
        title,
        a == b,
        json!({"changed_pixels":changed, "peak_u8":peak}),
    )
}

fn sliders(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    recipe: &Recipe,
) -> Result<()> {
    let area = [0, 0, base.width(), base.height()];
    let before = s.render_preview(
        recipe,
        PreviewOptions {
            max_width: EDGE,
            max_height: EDGE,
            neutral_compare: true,
        },
    )?;
    identical(
        out,
        "compare",
        "追色中查看原图无残留",
        base,
        &RgbaImage::from_raw(before.width, before.height, before.rgba)
            .context("invalid comparison")?,
    )?;
    let mut step = recipe.clone();
    step.params.color_match_strength = 0.;
    identical(
        out,
        "strength.off",
        "保留参考图时强度归零",
        base,
        &render(s, &step)?,
    )?;
    let mut ramp = Vec::new();
    for value in [25., 50., 75.] {
        step.params.color_match_strength = value;
        ramp.push(delta(base, &render(s, &step)?, area));
    }
    let effect = delta(base, full, area);
    qa::record(
        out,
        "strength.ramp",
        "追色强度逐档增强，明暗和冷暖方向不变",
        effect.rgb_mae >= 3.
            && ramp.iter().enumerate().all(|(i, m)| {
                (m.rgb_mae / effect.rgb_mae - (i + 1) as f64 / 4.).abs() < 0.1
                    && m.dl * effect.dl > 0.
                    && m.db * effect.db > 0.
            }),
        json!({"strength_25_50_75":ramp, "strength_100":effect}),
    )?;

    for (id, title, tone) in [
        ("tone", "仅迁移影调，色度稳定", true),
        ("color", "仅迁移色彩，亮度稳定", false),
    ] {
        let mut steps = Vec::new();
        let mut isolated = recipe.clone();
        for scale in [100., 200.] {
            isolated.params.color_match_tone = if tone { scale } else { 0. };
            isolated.params.color_match_color = if tone { 0. } else { scale };
            let on = render(s, &isolated)?;
            if scale == 100. {
                evidence(out, id, base, &on)?;
            }
            steps.push(delta(base, &on, area));
        }
        let (one, two) = (&steps[0], &steps[1]);
        let ok = if tone {
            one.dl < -1. && two.dl < 1.5 * one.dl && one.norm_ab < 0.6 && two.norm_ab < 0.8
        } else {
            one.db > 1. && two.db > 1.5 * one.db && one.abs_l < 0.25 && two.abs_l < 0.25
        };
        qa::record(out, id, title, ok, json!({"scale_100_200":steps}))?;
    }
    Ok(())
}

fn protection(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    recipe: &Recipe,
    regions: [BoxPx; 3],
    name: &str,
) -> Result<()> {
    let mut protected = recipe.clone();
    protected.params.color_match_skin_protect = 65.;
    let default = render(s, &protected)?;
    protected.params.color_match_skin_protect = 100.;
    let max = render(s, &protected)?;
    evidence(out, &format!("{name}-protect"), full, &max)?;
    for ((id, title), area) in [
        ("cheek", "面颊肤色保护"),
        ("arm", "前臂肤色保护"),
        ("background", "背景保留追色效果"),
    ]
    .into_iter()
    .zip(regions)
    {
        let before = delta(base, full, area);
        let mid = delta(base, &default, area);
        let after = delta(base, &max, area);
        let shift = delta(full, &max, area);
        let ok = before.norm_ab >= 1.
            && if id == "background" {
                shift.rgb_mae <= 0.5 && after.norm_ab >= before.norm_ab * 0.95
            } else {
                mid.norm_ab < 0.6 * before.norm_ab
                    && after.norm_ab <= mid.norm_ab + 0.1
                    && after.norm_ab < 0.4 * before.norm_ab
            };
        qa::record(
            out,
            &format!("{name}.protect.{id}"),
            title,
            ok,
            json!({"xyxy":area, "off":before, "protect65":mid, "protect100":after, "off_to_100":shift}),
        )?;
    }
    Ok(())
}

fn portrait(out: &Path, name: &str, warm: bool, regions: [BoxPx; 3]) -> Result<()> {
    let path = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&path)?;
    let analysis = s.analyze(false)?;
    let base = render(&mut s, &Recipe::default())?;
    base.save(out.join(format!("{name}-base.png")))?;
    qa::record(
        out,
        &format!("{name}.analysis"),
        "实拍单人肖像与掩码就绪",
        analysis.faces_count == 1 && analysis.has_masks,
        json!({"source":name,"analysis":analysis,"preview":base.dimensions(),"backend":s.probe_backend()?}),
    )?;
    let area = [0, 0, base.width(), base.height()];

    // Paired grades preserve content. Different subjects can have different Lab
    // means even when shot using exactly the same white balance and exposure.
    let mut target = base.clone();
    let bias = if warm { [0, -25, -54] } else { [0, 25, 54] };
    for pixel in target.pixels_mut() {
        for c in 0..3 {
            pixel[c] = (i32::from(pixel[c]) + bias[c]).clamp(0, 255) as u8;
        }
    }
    let reference = out.join(format!("{name}-reference.png"));
    target.save(&reference)?;
    let mut recipe = pick(&reference)?;
    let picked = render(&mut s, &recipe)?;
    let pick_delta = delta(&base, &picked, area);
    let desired = delta(&base, &target, area);
    let toward = |m: &Delta| {
        (m.dl - desired.dl).abs() < desired.dl.abs() - 0.5
            && (m.db - desired.db).abs() < desired.db.abs() - 0.5
    };
    qa::record(
        out,
        &format!("{name}.pick"),
        "选图默认强度 75、肤色保护 65，影调与冷暖趋向参考",
        recipe.params.color_match_stats.is_active()
            && recipe.params.color_match_skin_protect == 65.
            && toward(&pick_delta),
        json!({"target_bias_rgb":bias, "target":desired,"picked":pick_delta}),
    )?;

    recipe.params.color_match_strength = 100.;
    recipe.params.color_match_skin_protect = 0.;
    let full = render(&mut s, &recipe)?;
    evidence(out, &format!("{name}-full"), &base, &full)?;
    let got = delta(&base, &full, area);
    let mut ai = recipe.clone();
    ai.params.color_match_stats = ColorMatchStats::default();
    let ai_only = render(&mut s, &ai)?;
    qa::record(
        out,
        &format!("{name}.ai"),
        "有路径的 AI 追色生效且优先于统计回退",
        full == ai_only && toward(&got) && got.rgb_mae >= 3.,
        json!({"path_only_equal":full==ai_only, "full":got, "target":desired}),
    )?;
    protection(out, &mut s, &base, &full, &recipe, regions, name)?;
    if warm {
        sliders(out, &mut s, &base, &full, &recipe)?;
    }

    let mut missing = recipe.clone();
    missing.color_match_ref_path = Some(out.join("missing.png"));
    let fallback = render(&mut s, &missing)?;
    missing.color_match_ref_path = None;
    let stats = render(&mut s, &missing)?;
    let fallback_delta = delta(&base, &fallback, area);
    qa::record(
        out,
        &format!("{name}.fallback"),
        "参考文件丢失时按保存的 Lab 统计继续追色",
        fallback == stats && toward(&fallback_delta) && fallback != full,
        json!({"equal_stats_only":fallback==stats,"effect":fallback_delta,"diff_vs_ai":delta(&full,&fallback,area)}),
    )?;

    let other = if warm { "DSC08947.jpg" } else { "DSC07526.jpg" };
    let alternate = pick(&qa::photo(other)?)?;
    let swapped = render(&mut s, &alternate)?;
    let change = delta(&picked, &swapped, area);
    let actual = delta(&base, &swapped, area);
    qa::record(
        out,
        &format!("{name}.switch"),
        "换用另一张实拍参考图后重新追色",
        change.rgb_mae >= 1. && actual.rgb_mae >= 1.,
        json!({"reference":other,"change":change,"vs_base":actual}),
    )?;
    identical(
        out,
        &format!("{name}.replay"),
        "切回原参考图逐像素复现",
        &picked,
        &render(&mut s, &pick(&reference)?)?,
    )?;
    let mut same = pick(&path)?;
    same.params.color_match_strength = 100.;
    same.params.color_match_skin_protect = 0.;
    identical(
        out,
        &format!("{name}.self"),
        "原图作自身参考，输出零漂移",
        &base,
        &render(&mut s, &same)?,
    )?;
    identical(
        out,
        &format!("{name}.reset"),
        "清除追色后原图逐像素复原",
        &base,
        &render(&mut s, &Recipe::default())?,
    )
}

// Exercise the desktop's shared-device path. The worker's render_preview alone
// cannot reveal a missing skin mask on the directly submitted display texture.
#[cfg(feature = "wgpu-backend")]
fn display(out: &Path) -> Result<()> {
    use pm_render_contract::RenderExtent;
    use std::{
        future::Future,
        task::{Poll, Waker},
    };
    use wgpu::{BufferUsages, TextureUsages};

    let input = out.join("DSC08947-base.png");
    let mut recipe = pick(&out.join("DSC08947-reference.png"))?;
    recipe.params.color_match_strength = 100.;
    recipe.params.color_match_skin_protect = 100.;
    let index = std::env::var("PM_GPU_INDEX")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    let adapter = adapters.get(index).context("display adapter unavailable")?;
    let limits = adapter.limits();
    let desc = wgpu::DeviceDescriptor {
        label: Some("Color match display"),
        required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            ..wgpu::Limits::default().using_resolution(limits)
        },
        memory_hints: wgpu::MemoryHints::Performance,
    };
    // Native wgpu-core 24 creates the device synchronously.
    let request = std::pin::pin!(adapter.request_device(&desc, None));
    let Poll::Ready(device) = request.poll(&mut std::task::Context::from_waker(Waker::noop()))
    else {
        anyhow::bail!("unexpected asynchronous display device");
    };
    let (device, queue) = device?;
    let mut s = Session::for_display(
        SdkConfig::from_environment()?,
        adapter,
        index,
        device.clone(),
        queue.clone(),
    )?;
    // Opening through the desktop does not imply that another portrait tool
    // has already prepared masks. The standalone effect must work on first use.
    s.open_for_preview(&input)?;
    let cold = render(&mut s, &recipe)?;
    let detected = s.analysis_snapshot().is_some();
    let info = s.analyze(false)?;
    let protected = render(&mut s, &recipe)?;
    let first = [NIGHT_CHEEK, NIGHT_ARM].map(|r| delta(&protected, &cold, r));
    qa::record(
        out,
        "display.cold",
        "首次单独使用追色与完成分析后的肤色保护一致",
        detected && first.iter().all(|m| m.rgb_mae <= 0.5),
        json!({"analysis_installed":detected,"cheek_arm":first}),
    )?;
    if cold != protected {
        evidence(out, "display.cold", &protected, &cold)?;
    }
    let (width, height) = protected.dimensions();
    let area = [0, 0, width, height];
    let regions = [NIGHT_CHEEK, NIGHT_ARM, area];
    protected.save(out.join("display-preview.png"))?;
    let canvas = RenderExtent::source(width, height)?;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Desktop RGBA"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    });
    let pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(pitch) * u64::from(height),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut plain = recipe.clone();
    plain.params.color_match_skin_protect = 0.;
    let mut retouched = plain.clone();
    retouched.params.retouch_blemish = 65.;
    retouched.params.exposure = 0.25;
    let mut same = retouched.clone();
    same.color_match_ref_path = Some(input.clone());
    for (id, label, look) in [
        ("display.off", "关闭保护时桌面直出与预览一致", &plain),
        (
            "display.on",
            "开启保护时桌面直出和预览的脸、前臂、全图一致",
            &recipe,
        ),
        (
            "display.retouch",
            "精修叠加追色时桌面直出与预览一致",
            &retouched,
        ),
        (
            "display.retouch.self",
            "精修叠加自参考时桌面直出与预览一致",
            &same,
        ),
    ] {
        let preview = render(&mut s, look)?;
        if !s.try_render_display(look, &target, None, false, canvas)? {
            qa::record(
                out,
                id,
                label,
                false,
                json!({"direct_texture":"unavailable"}),
            )?;
            continue;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let rgba = slice
            .get_mapped_range()
            .chunks_exact(pitch as usize)
            .flat_map(|row| row[..width as usize * 4].iter().copied())
            .collect();
        readback.unmap();
        let direct = RgbaImage::from_raw(width, height, rgba).context("invalid GPU readback")?;
        evidence(out, id, &preview, &direct)?;
        let metrics = regions.map(|r| delta(&preview, &direct, r));
        qa::record(
            out,
            id,
            label,
            info.has_masks && info.faces_count == 1 && metrics.iter().all(|m| m.rgb_mae <= 0.5),
            json!({"analysis":info,"cheek_arm_full":metrics,"image":format!("{id}.png"),"diff":format!("{id}-diff-x8.png")}),
        )?;
    }

    // Retouch L3 must follow reference content even if the serialized
    // recipe and fallback stats have not changed.
    let slot = out.join("retouch-reference.png");
    std::fs::copy(out.join("DSC08947-reference.png"), &slot)?;
    retouched.color_match_ref_path = Some(slot.clone());
    let cold = render(&mut s, &retouched)?;
    std::fs::copy(out.join("DSC07526-reference.png"), &slot)?;
    let changed = render(&mut s, &retouched)?;
    let alternate = delta(&cold, &changed, area);
    qa::record(
        out,
        "cache.retouch",
        "精修叠加追色时同位置更换参考内容立即更新",
        alternate.rgb_mae > 1.,
        json!({"difference":alternate}),
    )?;
    std::fs::copy(out.join("DSC08947-reference.png"), &slot)?;
    identical(
        out,
        "cache.retouch.restore",
        "精修叠加追色时同位置恢复参考内容逐像素复现",
        &cold,
        &render(&mut s, &retouched)?,
    )?;

    let file = out.join("export.png");
    s.export(
        &recipe,
        pm_sdk::ExportOptions {
            path: file.clone(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    let exported = image::open(&file)?.into_rgba8();
    ensure!(
        exported.dimensions() == protected.dimensions(),
        "export dimensions changed"
    );
    let metrics = regions.map(|r| delta(&protected, &exported, r));
    qa::record(
        out,
        "export",
        "开启肤色保护的 PNG 导出与同尺寸预览一致",
        metrics.iter().all(|m| m.rgb_mae <= 0.5),
        json!({"cheek_arm_full":metrics}),
    )?;
    Ok(())
}

fn missing_model(out: &Path) -> Result<()> {
    // Do not move or rename production weights to exercise the fallback.
    let mut s = Session::new(SdkConfig::default())?;
    s.open(out.join("DSC07526-base.png"))?;
    let mut recipe = pick(&out.join("DSC07526-reference.png"))?;
    let base = render(&mut s, &Recipe::default())?;
    let missing = render(&mut s, &recipe)?;
    recipe.color_match_ref_path = None;
    let stats = render(&mut s, &recipe)?;
    let effect = delta(&base, &missing, [0, 0, base.width(), base.height()]);
    qa::record(
        out,
        "fallback.model",
        "未配置模型时保留统计追色的方向与效果",
        missing == stats && effect.dl < -1. && effect.db > 1.,
        json!({"equal_stats_only":missing==stats, "effect":effect}),
    )
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn product_match() -> Result<()> {
    qa::run("match", |out| {
        // Fixed cheek, forearm and background rectangles, independent of segmentation.
        portrait(
            out,
            "DSC07526",
            true,
            [
                [335, 330, 355, 350],
                [248, 528, 272, 570],
                [45, 70, 160, 165],
            ],
        )?;
        portrait(
            out,
            "DSC08947",
            false,
            [NIGHT_CHEEK, NIGHT_ARM, [406, 65, 551, 145]],
        )?;
        reference_cache(out)?;
        missing_model(out)?;
        #[cfg(feature = "wgpu-backend")]
        display(out)?;
        Ok(())
    })
}
