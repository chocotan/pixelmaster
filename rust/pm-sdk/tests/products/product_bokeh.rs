//! Real-photo acceptance for the desktop lens controls and the SDK-only portrait blur.
//! Independent hand-picked regions on uncropped 960px previews, in output pixels.
use crate::qa;
use anyhow::{ensure, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::RenderExtent;
use pm_sdk::{ExportOptions, Recipe, RenderFidelity, Session, ViewportJob};
use serde::Serialize;
use serde_json::json;
use std::{
    path::Path,
    sync::{mpsc, Arc},
    time::Duration,
};

const EDGE: u32 = 960;
type Rect = [u32; 4]; // left, top, right, bottom (exclusive)

struct Scene {
    id: &'static str,
    size: (u32, u32),
    background: Rect,
    face: Rect,
    detail: Rect,
    detail_name: &'static str,
    sleeve: Rect,
    backdrop: Rect,
    faces: u32,
}

const OPERA: Scene = Scene {
    id: "DSC01046",
    size: (639, 960),
    background: [15, 10, 201, 140], // wood lattice
    face: [317, 253, 401, 344],
    detail: [305, 101, 376, 208],
    detail_name: "头饰",
    sleeve: [496, 540, 540, 720],
    backdrop: [115, 10, 201, 125],
    faces: 1,
};
const DUO: Scene = Scene {
    id: "DSC03041",
    size: (960, 640),
    background: [15, 27, 207, 220], // printed schedule
    face: [308, 134, 373, 211],
    detail: [505, 166, 575, 236],
    detail_name: "右侧人物五官",
    sleeve: [690, 347, 741, 405],
    backdrop: [627, 107, 667, 214],
    faces: 2,
};

#[derive(Serialize)]
struct Measurement {
    rect: Rect,
    mae: f64,
    peak: u8,
    contrast_before: f64,
    contrast_after: f64,
}

// A 4px finite difference captures actual loss of fine detail independently of
// the renderer and its mask. An exposure shift alone cannot count as defocus.
fn measure(a: &RgbaImage, b: &RgbaImage, rect: Rect) -> Measurement {
    let [l, t, r, d] = rect;
    let mut total = 0u64;
    let mut peak = 0;
    let mut contrast = [0u64; 2];
    for y in t..d - 4 {
        for x in l..r - 4 {
            for c in 0..3 {
                let delta = a[(x, y)][c].abs_diff(b[(x, y)][c]);
                total += u64::from(delta);
                peak = peak.max(delta);
                for (i, frame) in [a, b].into_iter().enumerate() {
                    let v = frame[(x, y)][c];
                    contrast[i] += u64::from(v.abs_diff(frame[(x + 4, y)][c]))
                        + u64::from(v.abs_diff(frame[(x, y + 4)][c]));
                }
            }
        }
    }
    let count = f64::from((r - l - 4) * (d - t - 4) * 3);
    Measurement {
        rect,
        mae: total as f64 / count,
        peak,
        contrast_before: contrast[0] as f64 / (2. * count),
        contrast_after: contrast[1] as f64 / (2. * count),
    }
}

impl Measurement {
    fn blurred(&self) -> bool {
        self.contrast_before > 2.
            && self.contrast_after < 0.8 * self.contrast_before
            && self.mae > 2.
    }
    fn sharp(&self) -> bool {
        self.contrast_before > 2.
            && self.mae < 0.5
            && self.contrast_after >= 0.95 * self.contrast_before
    }
}

fn evidence(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    ensure!(a.dimensions() == b.dimensions(), "mismatched frames: {id}");
    b.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(a.width(), a.height(), |x, y| {
        Rgb(std::array::from_fn(|c| {
            a[(x, y)][c].abs_diff(b[(x, y)][c]).saturating_mul(8)
        }))
    })
    .save(out.join(format!("{id}_diff_x8.png")))?;
    Ok(())
}

fn lens(amount: f32, focus: f32, range: f32, catseye: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.lens_blur_amount = amount;
    r.params.lens_blur_focus = focus;
    r.params.lens_blur_range = range;
    r.params.lens_blur_catseye = catseye;
    r
}

fn depth(s: &Session, [l, t, r, b]: Rect, (w, h): (u32, u32), recipe: &Recipe) -> Result<f32> {
    let sample = s.pick_lens_blur_depth(
        f64::from(l + r) / f64::from(2 * w),
        f64::from(t + b) / f64::from(2 * h),
        recipe,
    )?;
    Ok((sample * 100.).round() / 100.)
}

// Measure an isolated light in the upper-left corner along the radial and
// tangential axes. Colour changes alone must not pass the aperture check.
fn spot(frame: &RgbaImage) -> [f64; 2] {
    let mut total = 0.;
    let mut moment = [0.; 2];
    let black = f64::from(frame[(32, 32)][1]).powi(2);
    for y in 40..89 {
        for x in 40..89 {
            let intensity = (f64::from(frame[(x, y)][1]).powi(2) - black).max(0.);
            total += intensity;
            moment[0] += intensity * (f64::from(x + y) - 128.).powi(2);
            moment[1] += intensity * (f64::from(x) - f64::from(y)).powi(2);
        }
    }
    moment.map(|m| (m / (2. * total.max(1.))).sqrt())
}

fn aperture(out: &Path) -> Result<()> {
    let path = out.join("lights.png");
    RgbImage::from_fn(768, 768, |x, y| {
        let lit = [64, 384]
            .iter()
            .any(|&v| x.abs_diff(v) <= 3 && y.abs_diff(v) <= 3);
        Rgb([if lit { 255 } else { 12 }; 3])
    })
    .save(&path)?;
    let mut session = qa::session(&path)?;
    let (tx, rx) = mpsc::channel();
    session.set_depth_ready_wakeup(Some(Arc::new(move || {
        let _ = tx.send(());
    })));
    session.sample_lens_blur_depth(0., 0.);
    let ready = rx.recv_timeout(Duration::from_secs(30)).is_ok();
    let d = session.sample_lens_blur_depth(64. / 768., 64. / 768.);
    let focus = if d < 0.5 { 1. } else { 0. };
    let circular = qa::preview(&mut session, &lens(100., focus, 0.05, 0.), EDGE)?;
    let cat = qa::preview(&mut session, &lens(100., focus, 0.05, 100.), EDGE)?;
    circular.save(out.join("circular.png"))?;
    evidence(out, "catseye", &circular, &cat)?;
    let [r0, t0] = spot(&circular);
    let [r1, t1] = spot(&cat);
    let center = measure(&circular, &cat, [369, 369, 399, 399]);
    qa::record(
        out,
        "catseye.shape",
        "画角散景径向收窄，切向保留更多，中心光斑不变",
        ready
            && r0 > 4.
            && t0 > 4.
            && r1 < 0.85 * r0
            && t1 / t0 > r1 / r0 + 0.12
            && center.peak == 0,
        json!({"ready":ready,"depth":d,"focus":focus,"radial_rms_px":[r0,r1],"tangential_rms_px":[t0,t1],"center":center}),
    )
}

// The lattice immediately above the headpiece contains no blue decoration.
// Sharp cobalt beads below this strip must not be sampled into the backdrop.
fn halo(out: &Path, base: &RgbaImage, portrait: &RgbaImage, distant: &RgbaImage) -> Result<()> {
    let blue = |frame: &RgbaImage| {
        let mut count = 0;
        let mut peak = 0;
        for y in 57..66 {
            for x in 300..365 {
                let p = frame[(x, y)];
                let excess = p[2].saturating_sub(p[0]);
                count += usize::from(excess > 10);
                peak = peak.max(excess);
            }
        }
        (count, peak)
    };
    let original = blue(base);
    let near = blue(portrait);
    let far = blue(distant);
    qa::record(
        out,
        "DSC01046.halo",
        "人脸合焦时头饰蓝色不向背景扩散，切回远景无污染",
        original.0 <= 5 && near.0 <= 5 && far.0 <= 5,
        json!({"rect":[300,57,365,66],"pixels":585,"max_blue_pixels":5,
               "blue_minus_red_gt10_count_and_peak":{"base":original,"near":near,"far":far}}),
    )
}

fn check_scene(out: &Path, scene: &Scene) -> Result<()> {
    let id = scene.id;
    let input = qa::photo(&format!("{id}.jpg"))?;
    let mut s = qa::session(&input)?;
    let analysis = s.analyze(false)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.dimensions() == scene.size,
        "unexpected {id} dimensions"
    );
    base.save(out.join(format!("{id}_base.png")))?;
    qa::record(
        out,
        &format!("{id}.analysis"),
        "实拍人脸与人体掩码可用",
        analysis.has_masks && analysis.faces_count == scene.faces,
        json!({"file":id,"size":scene.size,"faces":analysis.faces_count,"masks":analysis.has_masks,"warnings":analysis.warnings}),
    )?;

    // Previews initially use a geometric surrogate. Wait for the SDK's real
    // depth-ready notification before scoring the controls or the point picker.
    let (tx, rx) = mpsc::channel();
    s.set_depth_ready_wakeup(Some(Arc::new(move || {
        let _ = tx.send(());
    })));
    let recipe = lens(100., 0.5, 0.2, 0.);
    let scale = f64::from(EDGE) / f64::from(analysis.source_width.max(analysis.source_height));
    let target = (
        (f64::from(analysis.source_width) * scale).round() as u32,
        (f64::from(analysis.source_height) * scale).round() as u32,
    );
    // A bounded preview floors the short edge (639 on DSC01046), while
    // delivery rounds to 640. Render that exact canvas independently so the
    // comparison includes native-resolution bokeh without another resize.
    let native = RenderExtent::source(analysis.source_width, analysis.source_height)?;
    let output = RenderExtent::preview(target.0, target.1)?;
    let delivery_preview = |s: &mut Session| -> Result<RgbaImage> {
        let job = ViewportJob::for_full_canvas(native, output, RenderFidelity::ExactSettled);
        let frame = s.render_viewport(&recipe, job, None)?;
        ensure!(
            (frame.width, frame.height) == target,
            "unexpected viewport size"
        );
        RgbaImage::from_raw(frame.width, frame.height, frame.pixels)
            .ok_or_else(|| anyhow::anyhow!("invalid delivery viewport"))
    };
    let first = delivery_preview(&mut s)?;
    let ready = rx.recv_timeout(Duration::from_secs(30)).is_ok();
    s.set_depth_ready_wakeup(None);
    qa::record(
        out,
        &format!("{id}.depth"),
        "深度模型就绪",
        ready,
        json!({"ready":ready}),
    )?;
    if !ready {
        return Ok(());
    }

    let expected = delivery_preview(&mut s)?;
    let full = qa::preview(&mut s, &recipe, EDGE)?;
    evidence(out, &format!("{id}_auto"), &base, &full)?;
    evidence(out, &format!("{id}_first"), &expected, &first)?;
    let face = depth(&s, scene.face, scene.size, &recipe)?;
    let far = depth(&s, scene.background, scene.size, &recipe)?;
    qa::record(
        out,
        &format!("{id}.pick"),
        "人脸对焦深度高于远景",
        face <= 1. && far >= 0. && face - far > 0.25,
        json!({"near":face,"far":far,"face":scene.face,"background":scene.background}),
    )?;

    for (mode, label) in [("lens", "镜头虚化"), ("portrait", "SDK 人像虚化")] {
        let render = |s: &mut Session, amount: f32| {
            let mut r = Recipe::default();
            if mode == "lens" {
                r.params.lens_blur_amount = amount;
            } else {
                r.params.portrait_blur = amount;
            }
            qa::preview(s, &r, EDGE)
        };
        let weak = render(&mut s, 20.)?;
        let strong = render(&mut s, 100.)?;
        if mode == "portrait" {
            evidence(out, &format!("{id}_portrait"), &base, &strong)?;
        }
        // The printed letters on the LED backdrop are superimposed on a
        // subpixel grid. Average its dots before measuring letter detail.
        let text = |frame: &RgbaImage| {
            if scene.faces == 2 {
                image::imageops::blur(frame, 2.)
            } else {
                frame.clone()
            }
        };
        let reference = text(&base);
        let low = measure(&reference, &text(&weak), scene.background);
        let high = measure(&reference, &text(&strong), scene.background);
        qa::record(
            out,
            &format!("{id}.{mode}.amount"),
            &format!("{label} 0、20、100 档背景纹理递减"),
            high.blurred()
                && low.mae > 0.3
                && low.contrast_after < low.contrast_before
                && high.mae > 1.15 * low.mae
                && high.contrast_after < low.contrast_after,
            json!({"amount20":low,"amount100":high,"measure_text_sigma_px":if scene.faces==2 {2.}else{0.}}),
        )?;
        for (area, name, rect) in [
            ("face", "主脸五官", scene.face),
            ("detail", scene.detail_name, scene.detail),
        ] {
            let a = measure(&base, &weak, rect);
            let b = measure(&base, &strong, rect);
            qa::record(
                out,
                &format!("{id}.{mode}.{area}"),
                &format!("{label}保护{name}"),
                a.sharp() && b.sharp(),
                json!({"amount20":a,"amount100":b}),
            )?;
        }
        let reset = render(&mut s, 0.)?;
        qa::record(
            out,
            &format!("{id}.{mode}.reset"),
            &format!("{label}归零恢复整帧"),
            base == reset && strong.pixels().all(|p| p[3] == 255),
            json!({"identical":base==reset,"opaque":strong.pixels().all(|p|p[3]==255)}),
        )?;
    }

    let near = qa::preview(&mut s, &lens(35., face, 0.2, 0.), EDGE)?;
    let distant = qa::preview(&mut s, &lens(35., far, 0.2, 0.), EDGE)?;
    evidence(out, &format!("{id}_far"), &base, &distant)?;
    if id == OPERA.id {
        halo(out, &base, &full, &distant)?;
    }
    let a = measure(&base, &near, scene.face);
    let b = measure(&base, &near, scene.background);
    let c = measure(&base, &distant, scene.face);
    let d = measure(&base, &distant, scene.background);
    qa::record(
        out,
        &format!("{id}.focus"),
        "按画面对焦点切换清晰区域",
        a.sharp() && b.blurred() && c.blurred() && d.sharp(),
        json!({"amount":35,"near_focus":{"face":a,"background":b},"far_focus":{"face":c,"background":d}}),
    )?;

    // A plane just behind the face remains sharp only with the wider range.
    let focus = face - 0.18;
    let narrow = qa::preview(&mut s, &lens(100., focus, 0.05, 0.), EDGE)?;
    let wide = qa::preview(&mut s, &lens(100., focus, 0.50, 0.), EDGE)?;
    let n = measure(&base, &narrow, scene.face);
    let w = measure(&base, &wide, scene.face);
    qa::record(
        out,
        &format!("{id}.range"),
        "景深范围扩大后焦平面附近恢复清晰",
        n.blurred() && w.sharp(),
        json!({"focus":focus,"narrow":n,"wide":w}),
    )?;

    let cat = qa::preview(&mut s, &lens(100., 0.5, 0.2, 100.), EDGE)?;
    evidence(out, &format!("{id}_catseye"), &full, &cat)?;
    let edge = measure(&full, &cat, scene.background);
    let protected = measure(&base, &cat, scene.face);
    qa::record(
        out,
        &format!("{id}.catseye"),
        "猫眼口径蚀改变画角散景并保护脸部",
        edge.mae > 0.5 && protected.sharp(),
        json!({"corner":edge,"face":protected}),
    )?;

    let off = qa::preview(&mut s, &lens(0., far, 0.05, 100.), EDGE)?;
    qa::record(
        out,
        &format!("{id}.off"),
        "关闭虚化时非默认焦点、景深、猫眼不改变图像",
        off == base,
        json!({"identical":off==base}),
    )?;

    let flip = |s: &mut Session, mut r: Recipe| {
        r.params.crop.flip_v = true;
        Ok::<_, anyhow::Error>(image::imageops::flip_vertical(&qa::preview(s, &r, EDGE)?))
    };
    let flipped_base = flip(&mut s, Recipe::default())?;
    let flipped = flip(&mut s, recipe.clone())?;
    let mut mirror = recipe.clone();
    mirror.params.crop.flip_v = true;
    let map_rect = |[l, t, r, b]: Rect| [l, scene.size.1 - b, r, scene.size.1 - t];
    let source_bg = depth(&s, scene.backdrop, scene.size, &recipe)?;
    let source_fg = depth(&s, scene.sleeve, scene.size, &recipe)?;
    let mirror_bg = depth(&s, map_rect(scene.backdrop), scene.size, &mirror)?;
    let mirror_fg = depth(&s, map_rect(scene.sleeve), scene.size, &mirror)?;
    qa::record(
        out,
        &format!("{id}.flip_pick"),
        "垂直翻转后对焦拾取仍落在原物体",
        source_fg - source_bg > 0.25 && source_fg == mirror_fg && source_bg == mirror_bg,
        json!({"near_far":[source_fg,source_bg],"flipped_near_far":[mirror_fg,mirror_bg]}),
    )?;
    let f = measure(&flipped_base, &flipped, scene.face);
    let bg = measure(&flipped_base, &flipped, scene.backdrop);
    let sleeve = measure(&flipped_base, &flipped, scene.sleeve);
    let original_sleeve = measure(&base, &full, scene.sleeve);
    let original_bg = measure(&base, &full, scene.backdrop);
    evidence(
        out,
        &format!("{id}_flip_v_unflipped"),
        &flipped_base,
        &flipped,
    )?;
    qa::record(
        out,
        &format!("{id}.flip_v"),
        "垂直翻转后焦点跟随人脸和袖口，远景仍虚化",
        original_sleeve.sharp()
            && original_bg.blurred()
            && f.sharp()
            && sleeve.sharp()
            && bg.blurred(),
        json!({"face":f,"background":bg,"sleeve":sleeve,"original_sleeve":original_sleeve,"original_background":original_bg}),
    )?;

    drop(s);
    // A new export session must not publish the temporary depth surrogate.
    let mut export = qa::session(&input)?;
    export.analyze(false)?;
    let path = out.join(format!("{id}_export.png"));
    export.export_with_max_edge(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
        Some(EDGE),
    )?;
    let png = image::open(path)?.into_rgba8();
    ensure!(png.dimensions() == target, "unexpected delivery size");
    evidence(out, &format!("{id}_delivery"), &expected, &png)?;
    let f = measure(&expected, &png, scene.face);
    let bg = measure(&expected, &png, scene.background);
    qa::record(
        out,
        &format!("{id}.export"),
        "新会话按长边导出与稳定预览一致",
        png == expected,
        json!({"max_edge":EDGE,"size":target,"matches_initial_preview":png==first,"face":f,"background":bg}),
    )?;
    let repeated = out.join(format!("{id}_repeat.png"));
    export.export_with_max_edge(
        &recipe,
        ExportOptions {
            path: repeated.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
        Some(EDGE),
    )?;
    let again = image::open(repeated)?.into_rgba8();
    qa::record(
        out,
        &format!("{id}.repeat"),
        "同一会话重复导出逐像素一致",
        again == png && again == expected,
        json!({"identical":again==png,"matches_preview":again==expected}),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn product_bokeh() -> Result<()> {
    qa::run("bokeh", |out| {
        check_scene(out, &OPERA)?;
        check_scene(out, &DUO)?;
        aperture(out)
    })
}
