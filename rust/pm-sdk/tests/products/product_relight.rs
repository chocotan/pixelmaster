//! Desktop Beauty > 3D 人像打光. Measure rendered pixels, independently of
//! inferred semantic masks. Coordinates are half-open on 1000 x 1500 previews.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_engine::{apply_relight_preset, AdjustParams, RelightSlot};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::{
    path::Path,
    sync::{mpsc, Arc},
    time::Duration,
};

const EDGE: u32 = 1500;
type Rect = [u32; 4];
const FACE: Rect = [382, 320, 607, 551];
const LEFT: Rect = [384, 423, 450, 475];
const RIGHT: Rect = [545, 426, 605, 475];
// The upper forehead faces up. The brow ridge below it turns down towards
// the eye socket and is kept separate for origin-light/detail measurements.
const FOREHEAD: Rect = [470, 261, 550, 290];
const BROW: Rect = [450, 282, 552, 331];
const CHIN: Rect = [470, 568, 525, 592];
const EYES: [Rect; 2] = [[410, 382, 453, 398], [540, 389, 577, 405]];
const LIP: Rect = [466, 541, 524, 552];
const BG: Rect = [790, 501, 949, 655];
const CHEST: Rect = [292, 1100, 651, 1300];

fn render(s: &mut Session, p: AdjustParams) -> Result<RgbaImage> {
    let image = qa::preview(
        s,
        &Recipe {
            params: p,
            ..Default::default()
        },
        EDGE,
    )?;
    ensure!(
        image.dimensions() == (1000, EDGE),
        "unexpected dimensions {:?}",
        image.dimensions()
    );
    Ok(image)
}

fn rgb(img: &RgbaImage, [x0, y0, x1, y1]: Rect) -> [f64; 3] {
    let mut sum = [0.; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let px = img[(x, y)];
            for c in 0..3 {
                sum[c] += f64::from(px[c]);
            }
        }
    }
    sum.map(|n| n / f64::from((x1 - x0) * (y1 - y0)))
}

fn luma(img: &RgbaImage, rect: Rect) -> f64 {
    let [r, g, b] = rgb(img, rect);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn delta(img: &RgbaImage, base: &RgbaImage, rect: Rect) -> f64 {
    luma(img, rect) - luma(base, rect)
}

fn mae(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> f64 {
    let mut total = 0u64;
    for y in t..bottom {
        for x in l..r {
            for c in 0..3 {
                total += u64::from(a[(x, y)][c].abs_diff(b[(x, y)][c]));
            }
        }
    }
    total as f64 / f64::from(3 * (r - l) * (bottom - t))
}

fn board(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    img: &RgbaImage,
    [l, t, r, b]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(3 * w, b - t, |x, y| {
        let pt = (x % w + l, y + t);
        Rgb(std::array::from_fn(|c| match x / w {
            0 => base[pt][c],
            1 => img[pt][c],
            _ => base[pt][c].abs_diff(img[pt][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

fn same(out: &Path, id: &str, label: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    let n = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
    qa::record(
        out,
        id,
        label,
        a == b,
        json!({"changed_pixels":n,"size":a.dimensions()}),
    )
}

fn point() -> AdjustParams {
    let mut p = AdjustParams {
        relight_enabled: true,
        relight_amount: 100.,
        relight_ambient: 100.,
        relight_ao: 0.,
        relight_delight: 0.,
        ..Default::default()
    };
    p.relight_lights[0] = RelightSlot {
        enabled: true,
        kind: 1,
        azimuth: 0.,
        elevation: 0.,
        intensity: 80.,
        shadow: 0.,
        ..Default::default()
    };
    p
}

// The first frame uses an analytic depth substitute. Only take measurements
// after the SDK has actually installed the ONNX depth for this document.
fn prepare(out: &Path, s: &mut Session, key: &str, faces: u32) -> Result<RgbaImage> {
    let base = render(s, AdjustParams::default())?;
    let (tx, rx) = mpsc::channel();
    s.set_depth_ready_wakeup(Some(Arc::new(move || {
        let _ = tx.send(());
    })));
    let cold = render(s, point())?;
    let ready = rx.recv_timeout(Duration::from_secs(45)).is_ok();
    s.set_depth_ready_wakeup(None);
    let (_, summary, analysis) = s
        .installed_analysis_snapshot()
        .context("missing automatic analysis")?;
    let anchor = summary.active_relight_anchor;
    let landmarks = analysis
        .context
        .faces
        .iter()
        .map(|f| f.landmarks_194.as_ref().map_or(0, |p| p.len()))
        .collect::<Vec<_>>();
    qa::record(
        out,
        &format!("{key}.analysis"),
        "启用打光自动识别人脸、锚点与材质",
        summary.faces_count == faces
            && summary.has_masks
            && anchor.is_some()
            && landmarks.iter().all(|&n| n >= 142),
        json!({"faces":summary.faces_count,"masks":summary.has_masks,"anchor":anchor,"landmarks":landmarks,"source":[summary.source_width,summary.source_height]}),
    )?;
    qa::record(
        out,
        &format!("{key}.depth"),
        "深度模型完成并通知刷新",
        ready,
        json!({"timeout_s":45}),
    )?;
    ensure!(ready, "depth not ready, remaining checks unverified");
    let settled = render(s, point())?;
    let diff = mae(&cold, &settled, [200, 220, 800, 620]);
    qa::record(
        out,
        &format!("{key}.refresh"),
        "深度就绪后更新占位明暗",
        diff > 0.25,
        json!({"cold_to_ready_mae":diff}),
    )?;
    let off = render(s, AdjustParams::default())?;
    same(out, &format!("{key}.off"), "关闭后逐像素复原", &base, &off)?;
    let again = render(s, point())?;
    same(
        out,
        &format!("{key}.reenter"),
        "重新启用与深度就绪帧一致",
        &settled,
        &again,
    )?;
    base.save(out.join(format!("{key}_base.png")))?;
    Ok(base)
}

fn directions(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    for (id, label, regions, angles) in [
        (
            "azimuth",
            "横向转灯后左右脸颊分别受光",
            [LEFT, RIGHT],
            [[-65., 0.], [65., 0.]],
        ),
        (
            "elevation",
            "垂直转灯后额头和下巴分别受光",
            [FOREHEAD, CHIN],
            [[0., 65.], [0., -65.]],
        ),
    ] {
        let mut frames = Vec::new();
        for [az, el] in angles {
            let mut p = point();
            p.relight_lights[0].azimuth = az;
            p.relight_lights[0].elevation = el;
            frames.push(render(s, p)?);
        }
        let [a, b] = regions;
        let da = delta(&frames[0], &frames[1], a);
        let db = delta(&frames[1], &frames[0], b);
        let own = [delta(&frames[0], base, a), delta(&frames[1], base, b)];
        qa::record(
            out,
            id,
            label,
            da > 3. && db > 3. && own.iter().all(|&x| x > 3.),
            json!({"regions":regions,"angles":angles,"own_minus_opposite":[da,db],"own_minus_base":own,"brow_delta":delta(&frames[0],&frames[1],BROW)}),
        )?;
        for (i, img) in frames.iter().enumerate() {
            board(out, &format!("{id}_{i}"), base, img, [295, 163, 702, 660])?;
        }
    }
    Ok(())
}

fn protection(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    // The shader limits darkening at eyes and lips. Lighting still affects
    // these features, so measure retained brightness against bare skin.
    let mut p = point();
    p.relight_lights[0].enabled = false;
    p.relight_ambient = 20.;
    let dark = render(s, p)?;
    let retention = |r| luma(&dark, r) / luma(base, r);
    let skin = (retention(LEFT) + retention(RIGHT)) * 0.5;
    for (id, label, r) in [
        ("protect.eye_left", "左眼限暗", EYES[0]),
        ("protect.eye_right", "右眼限暗", EYES[1]),
        ("protect.lip", "下唇限暗", LIP),
    ] {
        let keep = retention(r);
        qa::record(
            out,
            id,
            label,
            skin < 0.75 && keep > skin + 0.08,
            json!({"region":r,"luma_retained":keep,"skin_retained":skin}),
        )?;
    }
    board(out, "protected", base, &dark, [308, 224, 688, 621])?;
    p = point();
    let on = render(s, p)?;
    p.relight_bg_dim = 100.;
    let dim = render(s, p)?;
    let face = mae(&dim, &on, FACE);
    let bg = delta(&on, &dim, BG);
    qa::record(
        out,
        "background",
        "背景压暗保留人物脸部",
        bg > 5. && face < 0.5,
        json!({"background_luma_drop":bg,"face_mae":face,"background":BG,"face":FACE}),
    )?;
    board(out, "background", &on, &dim, [370, 278, 964, 672])?;
    Ok(())
}

fn pair(out: &Path, s: &mut Session) -> Result<()> {
    s.open(qa::photo("383A0158.jpg")?)?;
    let base = prepare(out, s, "pair", 2)?;
    let a = s.analysis_snapshot().context("pair analysis")?;
    let boxes = [[264, 412, 337, 471], [591, 389, 671, 451]];
    for (index, label) in ["点光优先照亮左侧人物", "点光优先照亮右侧人物"]
        .iter()
        .enumerate()
    {
        let face = a
            .context
            .faces
            .iter()
            .position(|f| ((f.bbox[0] + f.bbox[2]) > a.source_width as f32) == (index == 1))
            .context("expected separated faces")?;
        let mut p = point();
        p.active_face = face as f32;
        let img = render(s, p)?;
        let own = delta(&img, &base, boxes[index]);
        let other = delta(&img, &base, boxes[1 - index]);
        qa::record(
            out,
            &format!("pair.select.{index}"),
            label,
            own > 8. && own > other.abs() * 2.,
            json!({"face":face,"target_luma_gain":own,"other_luma_gain":other,"boxes":boxes}),
        )?;
        // With no ambient or background dimming adjustment, aim a narrow
        // spotlight only at the selected face and check the other subject.
        p.relight_lights[0].kind = 2;
        p.relight_lights[0].distance = 0.35;
        p.relight_lights[0].cone_angle = 15.;
        p.relight_lights[0].softness = 20.;
        let spot = render(s, p)?;
        p.relight_lights[0].enabled = false;
        let off = render(s, p)?;
        let own = delta(&spot, &off, boxes[index]);
        let other = mae(&spot, &off, boxes[1 - index]);
        qa::record(
            out,
            &format!("pair.spot.{index}"),
            "窄聚光落在指定人脸且避开另一人",
            own > 8. && other < 0.5,
            json!({"face":face,"target_luma_gain":own,"other_mae":other,"boxes":boxes}),
        )?;
        board(
            out,
            &format!("spot_{index}"),
            &off,
            &spot,
            [105, 236, 853, 572],
        )?;
        board(
            out,
            &format!("pair_{index}"),
            &base,
            &img,
            [105, 236, 853, 572],
        )?;
    }
    Ok(())
}

fn levels(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let p = point();
    let lit = render(s, p)?;
    let mut v = p;
    v.relight_enabled = false;
    same(
        out,
        "master",
        "主开关关闭后忽略灯光与材质",
        base,
        &render(s, v)?,
    )?;
    v = p;
    v.relight_amount = 0.;
    same(
        out,
        "amount.zero",
        "总强度为零逐像素旁路",
        base,
        &render(s, v)?,
    )?;
    v.relight_amount = 50.;
    let half = render(s, v)?;
    let gain = delta(&lit, base, FACE);
    let mid = delta(&half, base, FACE);
    qa::record(
        out,
        "amount",
        "总强度递增带动面部提亮",
        mid > 3. && gain > mid + 3.,
        json!({"face_gain_50":mid,"face_gain_100":gain}),
    )?;
    v = p;
    v.relight_lights[0].intensity = 0.;
    let zero = render(s, v)?;
    v = p;
    v.relight_lights[0].enabled = false;
    same(
        out,
        "power.zero",
        "单灯亮度归零等价于关闭该灯",
        &zero,
        &render(s, v)?,
    )?;
    let mut series = vec![];
    for power in [0., 40., 80., 160.] {
        v = p;
        v.relight_lights[0].intensity = power;
        series.push(delta(&render(s, v)?, &zero, FACE));
    }
    qa::record(
        out,
        "power",
        "点光四档亮度递增",
        series.windows(2).all(|a| a[1] > a[0] + 3.),
        json!({"intensity":[0,40,80,160],"face_gain":series}),
    )?;
    for (i, label) in ["主光", "辅光", "轮廓", "氛围"].iter().enumerate() {
        v = p;
        v.relight_lights[0].enabled = false;
        v.relight_lights[i] = p.relight_lights[0];
        v.relight_active_slot = ((i + 1) % 4) as u8;
        same(
            out,
            &format!("slot.{i}"),
            &format!("{label}槽独立生效，切换编辑槽不影响成像"),
            &lit,
            &render(s, v)?,
        )?;
    }
    v = p;
    v.relight_lights = [RelightSlot {
        intensity: 20.,
        ..p.relight_lights[0]
    }; 4];
    let multiple = render(s, v)?;
    let error = mae(&lit, &multiple, FACE);
    qa::record(
        out,
        "additive",
        "四盏同向灯能量叠加等效单灯",
        gain > 5. && error < 0.1,
        json!({"powers":[20,20,20,20],"reference":80,"face_mae":error}),
    )?;
    v = AdjustParams::default();
    v.exposure = -0.4;
    let edited = render(s, v)?;
    apply_relight_preset(&mut v, 6);
    let active = render(s, v)?;
    v.reset_relight();
    let reset = render(s, v)?;
    qa::record(
        out,
        "reset",
        "重置布光保留已有曝光",
        edited != *base
            && active != edited
            && reset == edited
            && !v.is_relight_active()
            && v.relight_preset == 0,
        json!({"exposure":v.exposure,"reset_mae":mae(&reset,&edited,FACE)}),
    )?;
    Ok(())
}

fn color(out: &Path, s: &mut Session) -> Result<()> {
    let mut p = point();
    p.relight_lights[0].intensity = 50.;
    p.relight_ambient = 70.;
    let mut rgb_at = |k, h, sat| -> Result<[f64; 3]> {
        p.relight_lights[0].kelvin = k;
        p.relight_lights[0].color_hue = h;
        p.relight_lights[0].color_sat = sat;
        Ok(rgb(&render(s, p)?, FACE))
    };
    let warm = rgb_at(2500., 0., 0.)?;
    let cool = rgb_at(9500., 0., 0.)?;
    qa::record(
        out,
        "kelvin",
        "提高色温由暖转冷",
        warm[0] > cool[0] + 4. && cool[2] > warm[2] + 4.,
        json!({"warm":warm,"cool":cool}),
    )?;
    let neutral = rgb_at(5500., 0., 0.)?;
    let mut gains = Vec::new();
    // Compare the six actual gel chips against identical unfiltered illumination.
    for (h, label) in [
        (32, "暖金"),
        (348, "珊瑚粉"),
        (325, "玫红"),
        (215, "电光蓝"),
        (185, "赛博青"),
        (275, "紫罗兰"),
    ] {
        let values = rgb_at(5500., h as f32, 65.)?;
        let [r, g, b] = std::array::from_fn(|i| values[i] - neutral[i]);
        let ok = match h {
            32 => r > b + 4. && g > b + 2.,
            348 | 325 => r > g + 4. && b > g,
            215 => b > r + 4. && b > g + 2.,
            185 => b > r + 4. && g > r + 4.,
            _ => b > g + 4. && r > g,
        };
        qa::record(
            out,
            &format!("gel.{h}"),
            &format!("彩片 · {label}"),
            ok,
            json!({"hue":h,"sat":65,"rgb_delta":[r,g,b]}),
        )?;
        gains.push([r, g, b]);
    }
    let cyan = rgb_at(5500., 185., 100.)?;
    let full = (cyan[2] - neutral[2]) - (cyan[0] - neutral[0]);
    let mid = gains[4][2] - gains[4][0];
    qa::record(
        out,
        "saturation",
        "浓度增强使青色偏移递增",
        mid > 4. && full > mid + 3.,
        json!({"blue_minus_red_gain":[0.,mid,full]}),
    )?;
    qa::record(
        out,
        "hue",
        "相近粉色与蓝色彩片有可辨色相差",
        gains[2][2] > gains[1][2] + 2. && gains[4][1] > gains[3][1] + 2.,
        json!({"rgb_gains":gains}),
    )?;
    Ok(())
}

fn surface(out: &Path, s: &mut Session) -> Result<()> {
    let mut p = point();
    p.relight_lights[0].azimuth = 65.;
    let reference = render(s, p)?;
    let mut v = p;
    v.relight_lights[0].shadow = 100.;
    let shadow = render(s, v)?;
    let person = [336, 180, 672, 720];
    let shadow_loss = delta(&reference, &shadow, person);
    qa::record(
        out,
        "shadow",
        "加强阴影降低遮挡处亮度",
        shadow_loss > 0.1 && mae(&reference, &shadow, BG) < 0.05,
        json!({"luma_drop":shadow_loss,"region":person}),
    )?;
    board(out, "shadow", &reference, &shadow, person)?;
    v = p;
    v.relight_ao = 100.;
    let ao = render(s, v)?;
    let loss = delta(&reference, &ao, person);
    qa::record(
        out,
        "ao",
        "立体遮蔽压低人物明度且背景稳定",
        loss > 0.2 && mae(&reference, &ao, BG) < 0.05,
        json!({"luma_drop":loss,"region":person}),
    )?;
    v = p;
    v.relight_sss = 0.;
    let off = render(s, v)?;
    v.relight_sss = 100.;
    let on = render(s, v)?;
    let skin = mae(&off, &on, FACE);
    let shirt = mae(&off, &on, CHEST);
    qa::record(
        out,
        "sss",
        "皮肤透光改变面部明暗且避开衣物",
        skin > 0.5 && shirt < 0.2,
        json!({"skin_mae":skin,"shirt_mae":shirt}),
    )?;
    v = p;
    v.relight_normal_strength = 0.;
    let flat = render(s, v)?;
    v.relight_normal_strength = 200.;
    let strong = render(s, v)?;
    let contrast = delta(&strong, &flat, RIGHT) - delta(&strong, &flat, LEFT);
    qa::record(
        out,
        "normals",
        "立体起伏度增强侧光下的明暗对比",
        contrast > 3.,
        json!({"right_minus_left_gain":contrast}),
    )?;
    v = p;
    v.relight_ambient = 45.;
    let low = render(s, v)?;
    let lift = delta(&reference, &low, FACE);
    qa::record(
        out,
        "ambient",
        "环境基底提高面部亮度",
        lift > 5.,
        json!({"face_gain":lift}),
    )?;
    v = p;
    v.relight_delight = 100.;
    let softened = render(s, v)?;
    let dark = delta(&softened, &reference, [393, 513, 428, 543]);
    let highlight = delta(&softened, &reference, BROW);
    qa::record(
        out,
        "delight",
        "原光弱化减小明暗反差",
        dark > highlight + 2. && highlight < 0.,
        json!({"shaded_gain":dark,"highlight_gain":highlight}),
    )?;
    Ok(())
}

fn lights(out: &Path, s: &mut Session) -> Result<()> {
    let mut p = point();
    let direct = render(s, p)?;
    p.relight_lights[0].distance = 2.8;
    let far = render(s, p)?;
    p.relight_lights[0].distance = 0.55;
    let near = render(s, p)?;
    let fall = delta(&near, &far, FACE);
    qa::record(
        out,
        "distance",
        "点光源靠近后提亮人脸",
        fall > 4.,
        json!({"distance":[0.55,2.8],"gain":fall}),
    )?;

    p.relight_lights[0].kind = 2;
    p.relight_lights[0].cone_angle = 15.;
    let narrow = render(s, p)?;
    p.relight_lights[0].cone_angle = 110.;
    let wide = render(s, p)?;
    let chest = delta(&wide, &narrow, CHEST);
    let face = mae(&wide, &narrow, RIGHT);
    qa::record(
        out,
        "spot.cone",
        "聚光张角放宽，中心保持且衣服受光",
        chest > 3. && face < chest * 0.3,
        json!({"shirt_gain":chest,"face_mae":face}),
    )?;
    board(out, "cone", &narrow, &wide, [260, 210, 746, 1320])?;
    p.relight_lights[0].cone_angle = 28.;
    p.relight_lights[0].softness = 0.;
    let hard = render(s, p)?;
    p.relight_lights[0].softness = 100.;
    let soft = render(s, p)?;
    let edge = delta(&hard, &soft, [340, 676, 620, 924]);
    qa::record(
        out,
        "spot.softness",
        "边缘柔和使聚光边缘逐渐衰减",
        edge > 2. && mae(&hard, &soft, RIGHT) < 1.,
        json!({"edge_drop":edge,"center_mae":mae(&hard,&soft,RIGHT)}),
    )?;

    p = point();
    p.relight_lights[0].kind = 3;
    p.relight_lights[0].softness = 100.;
    let box_light = render(s, p)?;
    let detail = mae(&direct, &box_light, FACE);
    qa::record(
        out,
        "softbox",
        "同位置柔光灯改变面部高光而背景不变",
        detail > 0.1 && mae(&direct, &box_light, BG) < 0.1,
        json!({"face_mae":detail,"bg_mae":mae(&direct,&box_light,BG)}),
    )?;

    p.relight_lights[0].kind = 4;
    p.relight_lights[0].azimuth = 140.;
    p.relight_lights[0].intensity = 160.;
    let rim = render(s, p)?;
    p.relight_lights[0].enabled = false;
    let off = render(s, p)?;
    let margin = [605, 195, 685, 560];
    let contour = delta(&rim, &off, margin);
    let center = delta(&rim, &off, BROW);
    let bg = mae(&rim, &off, BG);
    qa::record(
        out,
        "rim",
        "后侧轮廓光集中在轮廓并避开背景",
        contour > 0.5 && contour > center * 2. && bg < 0.1,
        json!({"edge_gain":contour,"center_gain":center,"bg_mae":bg,"edge":margin}),
    )?;
    board(out, "rim", &off, &rim, [283, 100, 730, 664])?;
    Ok(())
}

// A real highlight can brighten hair. A long abrupt boundary in previously
// flat black pixels is a visible halo. Count columns, not total pixels, so
// individual flyaways or isolated JPEG ringing cannot fail the check.
fn silhouette(out: &Path, id: u8, label: &str, base: &RgbaImage, img: &RgbaImage) -> Result<()> {
    let rect = [406, 100, 528, 174];
    let [l, t, r, b] = rect;
    let mut columns = 0;
    let mut peak = 0;
    let mut jumps = 0;
    for x in l..r {
        let mut has_jump = false;
        for y in t + 1..b {
            let prev = base[(x, y - 1)];
            let next = base[(x, y)];
            if (0..3).any(|c| prev[c].max(next[c]) > 16 || prev[c].abs_diff(next[c]) > 4) {
                continue;
            }
            let step = (0..3)
                .map(|c| img[(x, y - 1)][c].abs_diff(img[(x, y)][c]))
                .max()
                .unwrap();
            peak = peak.max(step);
            if step >= 24 {
                jumps += 1;
                has_jump = true;
            }
        }
        columns += u32::from(has_jump);
    }
    qa::record(
        out,
        &format!("protect.halo.{id}"),
        &format!("{label} · 暗色发顶无新增硬亮边"),
        columns * 4 < r - l,
        json!({"rect":rect,"column_count":r-l,"columns_with_jump":columns,"jumps":jumps,"max_step":peak,
        "source_max":16,"source_max_step":4,"step_threshold":24,"column_fraction_limit":0.25,"board":format!("preset_{id}_x8.png")}),
    )
}

fn presets(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let names = [
        "伦勃朗光",
        "蝴蝶光",
        "双侧轮廓",
        "眼神补光",
        "落日暖金",
        "赛博双色",
    ];
    for (idx, label) in names.iter().enumerate() {
        let id = idx as u8 + 1;
        let mut p = AdjustParams::default();
        apply_relight_preset(&mut p, id);
        let image = render(s, p)?;
        let [left, right, eye1, eye2, bg] =
            [LEFT, RIGHT, EYES[0], EYES[1], BG].map(|r| delta(&image, base, r));
        let tint = |area| {
            let [r1, g1, b1] = rgb(&image, area);
            let [r0, g0, b0] = rgb(base, area);
            [r1 - r0, g1 - g0, b1 - b0]
        };
        let [lr, lg, _] = tint(LEFT);
        let [rr, rg, rb] = tint(RIGHT);
        let mut rim_gains = None;
        let ok = match id {
            1 => right > left + 2. && bg < 0.,
            2 => left > 3. && right > 3. && delta(&image, base, BROW) > 3.,
            3 => {
                let mut fill = p;
                fill.relight_lights[1].enabled = false;
                fill.relight_lights[2].enabled = false;
                let no_rim = render(s, fill)?;
                let edges =
                    [[303, 200, 381, 517], [605, 195, 685, 560]].map(|r| delta(&image, &no_rim, r));
                rim_gains = Some(edges);
                bg < 0. && edges.into_iter().all(|v| v > 0.5)
            }
            4 => eye1 > 3. && eye2 > 3.,
            5 => rr > rb + 5. && rr > rg + 2.,
            _ => lr > lg + 3. && rg > rr + 3. && rb > rr + 3.,
        };
        qa::record(
            out,
            &format!("preset.{id}"),
            label,
            ok && p.relight_preset == id && p.is_relight_active(),
            json!({"cheek_gain":[left,right],"eyes_gain":[eye1,eye2],"background_gain":bg,
                "left_rgb_delta":tint(LEFT),"right_rgb_delta":tint(RIGHT),"rim_gains":rim_gains}),
        )?;
        silhouette(out, id, label, base, &image)?;
        board(
            out,
            &format!("preset_{id}"),
            base,
            &image,
            [252, 90, 754, 713],
        )?;
    }
    Ok(())
}

fn paths(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    use pm_render_contract::RenderExtent;
    use pm_sdk::{RenderFidelity, ViewportJob};
    let mut recipe = Recipe::default();
    apply_relight_preset(&mut recipe.params, 6);
    let image = render(s, recipe.params)?;
    let source = s.analysis_snapshot().context("front analysis")?;
    let native = RenderExtent::source(source.source_width, source.source_height)?;
    let output = RenderExtent::preview(base.width(), base.height())?;
    let reference = [LEFT, RIGHT].map(|r| rgb(&image, r));
    let evaluate = |id: &str, label: &str, img: &RgbaImage| -> Result<()> {
        ensure!(
            img.dimensions() == base.dimensions(),
            "unexpected output dimensions"
        );
        let colors = [LEFT, RIGHT].map(|r| rgb(img, r));
        let error = reference
            .iter()
            .flatten()
            .zip(colors.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        let gain = mae(img, base, FACE);
        qa::record(
            out,
            id,
            label,
            error < 4. && gain > 5.,
            json!({"max_cheek_channel_error":error,"face_mae_vs_off":gain,"measured_rgb":colors,"preview_rgb":reference}),
        )
    };
    for (id, label, fidelity) in [
        (
            "viewport.drag",
            "交互视口保留双色灯位",
            RenderFidelity::InteractiveApprox,
        ),
        (
            "viewport.settled",
            "落定视口保留双色灯位",
            RenderFidelity::ExactSettled,
        ),
    ] {
        let job = ViewportJob::for_full_canvas(native, output, fidelity);
        let frame = s.render_viewport(&recipe, job, None)?;
        let img =
            RgbaImage::from_raw(frame.width, frame.height, frame.pixels).context("viewport")?;
        evaluate(id, label, &img)?;
    }
    // Native source coordinates, independent of preview resampling.
    let (x, y, w, h) = (
        native.width / 3,
        native.height / 6,
        native.width / 3,
        native.height / 3,
    );
    let f = s.render_region(&recipe, x, y, w, h, false)?;
    let patch = RgbaImage::from_raw(f.pixel_width, f.pixel_height, f.rgba).context("region")?;
    ensure!(patch.dimensions() == (w, h), "unexpected region");
    let scale = f64::from(native.height) / f64::from(EDGE);
    let colors = [LEFT, RIGHT].map(|r| {
        let local =
            std::array::from_fn(|i| (f64::from(r[i]) * scale).round() as u32 - [x, y, x, y][i]);
        rgb(&patch, local)
    });
    let error = reference
        .iter()
        .flatten()
        .zip(colors.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    qa::record(
        out,
        "region",
        "局部放大使用全图灯位",
        error < 4.,
        json!({"max_cheek_channel_error":error,"measured_rgb":colors,"preview_rgb":reference}),
    )?;
    let file = out.join("export.png");
    s.export_with_max_edge(
        &recipe,
        ExportOptions {
            path: file.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
        Some(EDGE),
    )?;
    let png = image::open(file)?.to_rgba8();
    evaluate("export", "实际导出保留双色灯位与色调", &png)?;
    board(out, "preview_export", &image, &png, [270, 95, 725, 660])?;
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn relight() -> Result<()> {
    qa::run("relight", |out| {
        let mut session = qa::session(&qa::photo("DSC01881.jpg")?)?;
        let backend = session.probe_backend()?;
        eprintln!(
            "relight renderer={} device={}",
            backend.backend, backend.device_name
        );
        let base = prepare(out, &mut session, "front", 1)?;
        directions(out, &mut session, &base)?;
        protection(out, &mut session, &base)?;
        levels(out, &mut session, &base)?;
        color(out, &mut session)?;
        lights(out, &mut session)?;
        surface(out, &mut session)?;
        presets(out, &mut session, &base)?;
        if let Err(error) = paths(out, &mut session, &base) {
            qa::record(
                out,
                "path_error",
                "视口或导出未完成",
                false,
                json!({"error":format!("{error:#}")}),
            )?;
        }
        pair(out, &mut session)?;
        Ok(())
    })
}
