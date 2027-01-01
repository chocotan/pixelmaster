//! Independent display-pixel windows on the neutral 1500 px previews.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, MakeupFaceOverride, MakeupPresetsV2, Recipe, Session};
use serde_json::{json, Value};
use std::path::Path;

const EDGE: u32 = 1500;
type BoxPx = [u32; 4];
const FACE: BoxPx = [330, 310, 665, 599];
const CHEEKS: [BoxPx; 2] = [[386, 425, 439, 473], [551, 425, 600, 479]];
const IRISES: [BoxPx; 2] = [[428, 377, 454, 399], [545, 383, 571, 406]];
const LIPS: [BoxPx; 2] = [[476, 515, 510, 519], [477, 546, 511, 557]];
const MOUTH: BoxPx = [433, 501, 551, 577];
const GUARDS: [BoxPx; 11] = [
    [478, 539, 511, 542], // enamel
    [487, 530, 502, 533], // mouth cavity
    [422, 390, 427, 393],
    [541, 397, 545, 400], // sclera
    [440, 388, 443, 391],
    [557, 394, 560, 397], // pupil centers
    [475, 333, 522, 358], // forehead
    [314, 434, 329, 456], // hair
    [480, 615, 507, 644], // microphone
    [334, 430, 343, 466],
    [649, 436, 657, 465], // ears
];

fn recipe(params: Value) -> Result<Recipe> {
    let mut fields = json!({"catalogVersion":2});
    fields
        .as_object_mut()
        .unwrap()
        .extend(params.as_object().unwrap().clone());
    let mut r = Recipe::default();
    r.params.makeup_presets = Some(serde_json::from_value::<MakeupPresetsV2>(fields)?);
    Ok(r)
}

fn render(session: &mut Session, fields: Value) -> Result<RgbaImage> {
    qa::preview(session, &recipe(fields)?, EDGE)
}

fn inside([l, t, r, b]: BoxPx, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

#[derive(Default)]
struct Stats {
    hits: [u32; 2],
    energy: [u64; 2],
    protected: Vec<u32>,
    outside: u32,
    alpha: u32,
    changed: u32,
    peak: u8,
}

impl Stats {
    fn detail(&self) -> Value {
        json!({"changed":self.changed,"target_ge3":self.hits,"rgb_abs_sum":self.energy,
            "protected_changes":self.protected,"outside":self.outside,"alpha":self.alpha,"peak":self.peak})
    }
    fn clean(&self) -> bool {
        self.protected.iter().all(|&v| v == 0) && self.outside == 0 && self.alpha == 0
    }
}

fn measure(
    base: &RgbaImage,
    on: &RgbaImage,
    targets: [BoxPx; 2],
    allowed: &[BoxPx],
    guards: &[BoxPx],
) -> Result<Stats> {
    ensure!(base.dimensions() == on.dimensions(), "framing changed");
    let mut s = Stats {
        protected: vec![0; guards.len()],
        ..Default::default()
    };
    for (i, (p, q)) in base
        .as_raw()
        .chunks_exact(4)
        .zip(on.as_raw().chunks_exact(4))
        .enumerate()
    {
        if p == q {
            continue;
        }
        let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
        let d = [0, 1, 2].map(|c| p[c].abs_diff(q[c]));
        let peak = *d.iter().max().unwrap();
        s.changed += 1;
        s.peak = s.peak.max(peak);
        s.alpha += u32::from(p[3] != q[3]);
        s.outside += u32::from(!allowed.iter().any(|&r| inside(r, x, y)));
        for (index, &r) in guards.iter().enumerate() {
            s.protected[index] += u32::from(inside(r, x, y));
        }
        for (index, &r) in targets.iter().enumerate() {
            if inside(r, x, y) {
                s.hits[index] += u32::from(peak >= 3);
                s.energy[index] += d.into_iter().map(u64::from).sum::<u64>();
            }
        }
    }
    Ok(s)
}

fn board(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    [l, t, r, b]: BoxPx,
) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(w * 3, b - t, |x, y| {
        let pt = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[pt][c],
            1 => on[pt][c],
            _ => base[pt][c].abs_diff(on[pt][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

fn catalogue(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for (kind, keys, targets, allowed, crop) in [
        (
            "blush",
            &[10, 8, 5, 6, 3, 7, 9][..],
            CHEEKS,
            &[FACE][..],
            FACE,
        ),
        (
            "contact",
            &[1, 3, 2, 5, 6, 7, 8, 4][..],
            IRISES,
            &IRISES[..],
            [405, 370, 591, 414],
        ),
        (
            "lip",
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13][..],
            LIPS,
            &[MOUTH][..],
            MOUTH,
        ),
        (
            "theme",
            &[1, 2, 4, 13, 6, 12, 24][..],
            CHEEKS,
            &[FACE][..],
            FACE,
        ),
    ] {
        for &key in keys {
            let finishes = if kind == "lip" { 0..5 } else { 0..1 };
            for finish in finishes {
                let mut fields = if kind == "lip" {
                    json!({"lip":{"shade":key,"degree":100,"finish":finish}})
                } else {
                    json!({(kind):{"id":key,"degree":100}})
                };
                let on = render(s, fields.clone())?;
                let stats = measure(base, &on, targets, allowed, &GUARDS)?;
                let [l, t, r, b] = crop;
                let image = image::imageops::crop_imm(&on, l, t, r - l, b - t)
                    .to_image()
                    .into_raw();
                let unique = seen.insert(image);
                let mut ok = unique && stats.clean() && stats.hits.into_iter().all(|n| n >= 5);
                let mut detail = stats.detail();
                detail["params"] = fields.clone();
                detail["unique"] = json!(unique);
                if kind == "theme" {
                    for (child, boxes) in [("contact", IRISES), ("lip", LIPS)] {
                        let child_stats = measure(base, &on, boxes, allowed, &GUARDS)?;
                        detail[child] = json!(child_stats.hits);
                        ok &= child_stats.hits.into_iter().all(|n| n >= 5);
                    }
                } else if kind == "lip" && finish == 0 {
                    let cap =
                        [65, 80, 100, 100, 85, 75, 75, 75, 90, 78, 65, 90, 85][key as usize - 1];
                    fields["lip"]["degree"] = json!(cap);
                    let cap_equal = cap == 100 || render(s, fields)? == on;
                    detail["matte_cap"] = json!([cap as u32, u32::from(cap_equal)]);
                    ok &= cap_equal;
                }
                let name = format!("{kind}_{key:02}_{finish}");
                board(out, &name, base, &on, crop)?;
                qa::record(
                    out,
                    &name,
                    "各预设独立试色、质地、哑光上限与保护区",
                    ok,
                    detail,
                )?;
            }
        }
    }
    Ok(())
}

fn inheritance(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    for (kind, child, replacement) in [
        (
            "contact",
            json!({"id":1,"degree":28}),
            json!({"id":6,"degree":83}),
        ),
        (
            "blush",
            json!({"id":10,"degree":35}),
            json!({"id":5,"degree":83}),
        ),
        (
            "lip",
            json!({"shade":10,"degree":48}),
            json!({"shade":5,"degree":83}),
        ),
    ] {
        let mut fields =
            json!({"theme":{"id":1,"degree":100},"blush":null,"lip":null,"contact":null});
        let off = render(s, fields.clone())? == *base;
        fields.as_object_mut().unwrap().remove(kind);
        let inherited = render(s, fields.clone())?;
        let single = inherited == render(s, json!({(kind):child}))? && inherited != *base;
        fields[kind] = replacement.clone();
        let replaced = render(s, fields.clone())?;
        let only_once =
            replaced == render(s, json!({(kind):replacement}))? && replaced != inherited;
        fields[kind]["degree"] = json!(0);
        let zero = render(s, fields.clone())? == *base;
        fields[kind]["degree"] = json!(1);
        let cutoff = render(s, fields)? == *base;
        qa::record(
            out,
            &format!("{kind}_inheritance"),
            "继承、关闭、单项覆盖、零值、百分之一截止",
            off && single && only_once && zero && cutoff,
            json!({"off":off,"inherit":single,"replace_once":only_once,"zero":zero,"cutoff":cutoff}),
        )?;
    }
    Ok(())
}

fn response(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    for (kind, targets) in [
        ("blush", CHEEKS),
        ("contact", IRISES),
        ("lip", LIPS),
        ("theme", CHEEKS),
    ] {
        let mut ramp = Vec::new();
        let mut clean = true;
        for level in [0, 25, 50, 100] {
            let fields = match kind {
                "lip" => json!({"lip":{"shade":5,"degree":level}}),
                "blush" => json!({"blush":{"id":10,"degree":level}}),
                "contact" => json!({"contact":{"id":6,"degree":level}}),
                _ => json!({"theme":{"id":1,"degree":level}}),
            };
            let on = render(s, fields)?;
            let d = measure(base, &on, targets, &[FACE], &GUARDS)?;
            clean &= d.clean() && (level != 0 || d.changed == 0);
            ramp.push(d.energy);
        }
        let proportional = (0..2).all(|i| {
            ramp[3][i] > 0
                && [1, 2].into_iter().all(|n| {
                    let gain = ramp[n][i] as f64 / ramp[3][i] as f64;
                    (gain - n as f64 * 0.25).abs() < 0.03
                })
        });
        qa::record(
            out,
            &format!("{kind}_ramp"),
            "零值、四分之一、半档和满档幅度",
            clean && proportional,
            json!({"rgb_abs_sums":ramp,"clean":clean,"proportional":proportional}),
        )?;
    }
    Ok(())
}

fn blend_modes(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let mut results = std::collections::HashSet::new();
    for key in (10..=23).chain([54]) {
        // This swatch exercises both branches of blend functions split at 0.5.
        let fields = |key: i32| json!({"blush":{"id":7,"degree":100,"filterType":key}});
        let on = render(s, fields(key))?;
        let stats = measure(base, &on, CHEEKS, &[FACE], &GUARDS)?;
        let alias = key == 54 || render(s, fields(key + 30))? == on;
        let name = format!("blend_{key}");
        let unique = results.insert(
            image::imageops::crop_imm(&on, 330, 310, 335, 289)
                .to_image()
                .into_raw(),
        );
        board(out, &name, base, &on, FACE)?;
        qa::record(
            out,
            &name,
            "混合模式、别名与全帧保护",
            stats.clean() && unique && alias && stats.peak >= 3,
            json!({"swatch":7,"alias":alias,"unique":unique,"frame":stats.detail()}),
        )?;
    }
    Ok(())
}

fn faces(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC05368.jpg")?)?;
    let neutral = Recipe::default();
    let base = qa::preview(&mut s, &neutral, EDGE)?;
    let lens = render(&mut s, json!({"contact":{"id":6,"degree":100}}))?;
    let eyes = [[426, 457, 476, 488], [503, 437, 532, 467]];
    let wink = measure(&base, &lens, eyes, &eyes[1..], &eyes[..1])?;
    board(out, "wink", &base, &lens, [405, 415, 556, 510])?;
    qa::record(
        out,
        "wink",
        "闭眼侧不着色且睁眼侧有效",
        wink.clean() && wink.hits[1] >= 5,
        wink.detail(),
    )?;
    drop(s);
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &neutral, EDGE)?;
    let mut selected = recipe(json!({"theme":{"id":4,"degree":100}}))?;
    selected.params.active_face = 0.;
    let target = qa::preview(&mut s, &selected, EDGE)?;
    let snap = s.gingiva_snapshot()?;
    ensure!(snap.face_ids().len() == 2, "expected two faces");
    let analysis = s
        .analysis_snapshot()
        .context("missing two-person analysis")?;
    let left = analysis.context.faces[0].bbox[0] < analysis.context.faces[1].bbox[0];
    let boxes = [[216, 347, 368, 534], [550, 320, 713, 525]];
    let owner = usize::from(!left);
    let earrings = [[229, 458, 240, 476], [696, 420, 706, 433]];
    let changes = measure(&base, &target, boxes, &[boxes[owner]], &earrings)?;
    let mut per_face = Recipe::default();
    per_face.makeup_face_overrides.push(MakeupFaceOverride {
        face_id: snap.face_ids()[0],
        makeup_presets: selected.params.makeup_presets.unwrap(),
    });
    let same = qa::preview(&mut s, &per_face, EDGE)? == target;
    board(out, "pair", &base, &target, [202, 302, 720, 543])?;
    qa::record(
        out,
        "pair",
        "双人选脸与按脸覆盖一致，另一人保持原样",
        same && changes.clean() && changes.hits[owner] >= 5,
        json!({"left_selected":left,"same":same,"earrings":earrings,"frame":changes.detail()}),
    )?;
    Ok(())
}

fn native(out: &Path, s: &mut Session, reference: &RgbaImage, theme: &Recipe) -> Result<()> {
    let mut export = |recipe: &Recipe, stem: &str| -> Result<RgbaImage> {
        let path = out.join(format!("{stem}.png"));
        s.export(
            recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        Ok(image::open(path)?.to_rgba8())
    };
    let off = export(&Recipe::default(), "native_off")?;
    let on = export(theme, "native_on")?;
    ensure!(
        off.dimensions() == on.dimensions(),
        "native framing changed"
    );
    let scale = on.height() as f32 / reference.height() as f32;
    let rect = |[l, t, r, b]: BoxPx| [l, t, r, b].map(|v| (v as f32 * scale).round() as u32);
    let [l, t, r, b] = rect(FACE);
    let delta = measure(
        &off,
        &on,
        CHEEKS.map(rect),
        &[rect(FACE)],
        &GUARDS.map(rect),
    )?;
    let mut targets = Vec::new();
    for eyes in [IRISES, LIPS, CHEEKS] {
        targets.push(measure(&off, &on, eyes.map(rect), &[rect(FACE)], &[])?.hits);
    }
    let patch = s.render_region(theme, l, t, r - l, b - t, false)?;
    let file = image::imageops::crop_imm(&on, l, t, r - l, b - t).to_image();
    let max = patch
        .rgba
        .iter()
        .zip(file.as_raw())
        .map(|(p, q)| p.abs_diff(*q))
        .max()
        .unwrap_or(255);
    board(out, "native", &off, &on, [l, t, r, b])?;
    qa::record(
        out,
        "native",
        "原生 PNG、局部预览和保护区",
        patch.rgba.len() == file.as_raw().len()
            && max <= 1
            && delta.clean()
            && targets.iter().flatten().all(|&v| v >= 5),
        json!({"size":on.dimensions(),"target_ge3":targets,"guard_change":delta.protected,"outside":delta.outside,
            "alpha":delta.alpha,"region_max_abs":max,"rect":[l,t,r,b]}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn makeupcolors() -> Result<()> {
    qa::run("makeupcolors", |out| {
        let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        ensure!(
            base.dimensions() == (1000, EDGE),
            "unexpected fixture dimensions"
        );
        let cold = render(&mut s, json!({"contact":{"id":6,"degree":100}}))?;
        let gpu = s.probe_backend()?;
        let has_analysis = s.analysis_snapshot().is_some();
        qa::record(
            out,
            "cold",
            "首次选择美瞳触发人脸分析",
            has_analysis && cold != base,
            json!({"analysis":has_analysis,"visible":cold!=base,"device":gpu.device_name,
                "guard_order":"teeth oral sclera_L sclera_R pupil_L pupil_R forehead hair microphone ear_L ear_R","guards":GUARDS}),
        )?;
        ensure!(
            has_analysis,
            "standalone makeup failed to request face analysis"
        );
        catalogue(out, &mut s, &base)?;
        inheritance(out, &mut s, &base)?;
        response(out, &mut s, &base)?;
        blend_modes(out, &mut s, &base)?;
        let theme = recipe(json!({"theme":{"id":1,"degree":100}}))?;
        native(out, &mut s, &base, &theme)?;
        qa::record(
            out,
            "reset",
            "复位恢复整图",
            qa::preview(&mut s, &Recipe::default(), EDGE)? == base,
            json!({}),
        )?;
        drop(s);
        faces(out)
    })
}
