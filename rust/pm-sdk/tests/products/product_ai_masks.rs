//! Local-mask product checks on fixed private photos. These exercise the SDK,
//! not the separate training/model acceptance criteria.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};
use pm_render_contract::{
    CustomMaskComponent as Component, CustomMaskDocument as Document, CustomMaskGeometry as Shape,
    CustomMaskOperation as Op, RasterMaskOrigin as Origin, LOCAL_ADJUSTMENT_AI_RECORDS,
    LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_ADJUSTMENT_VALUE_COUNT,
};
use pm_sdk::{LocalAiMaskResult, OverlayFrame, Recipe, Sam2Point, SceneClass, Session};
use serde_json::json;
use std::path::{Path, PathBuf};

const EDGE: u32 = 1024;
// Manually marked on the oriented 1024-long-edge originals, independent of the model.
// Rectangles are half-open [x0, y0, x1, y1].
type Rect = [u32; 4];

fn fixture(name: &str) -> Result<PathBuf> {
    if !name.contains('/') {
        return qa::photo(name);
    }
    let root = qa::suites();
    let path = root.join(name);
    ensure!(path.is_file(), "missing fixture {name}");
    Ok(path)
}

fn recipe(record: usize) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.lt_adjustment_bank[record * LOCAL_ADJUSTMENT_VALUE_COUNT] = -1.;
    recipe
}

fn document(geometry: Shape) -> Document {
    let mut doc = Document::default();
    doc.slots[0].components.push(Component {
        operation: Op::Add,
        geometry,
    });
    doc.slots[0].refresh_semantic_intact();
    doc
}

fn apply(session: &mut Session, doc: &mut Document) -> Result<String> {
    if doc.requires_raster_planes() {
        session.recompute_synced_custom_masks(doc)?;
    }
    let json = serde_json::to_string(doc)?;
    let crop = serde_json::to_string(&Recipe::default().params.crop)?;
    ensure!(
        session.apply_custom_masks(&json, Some(&crop))?,
        "mask rejected"
    );
    Ok(json)
}

fn alpha(frame: OverlayFrame) -> Result<GrayImage> {
    let rgba =
        RgbaImage::from_raw(frame.width, frame.height, frame.rgba).context("invalid overlay")?;
    Ok(GrayImage::from_fn(frame.width, frame.height, |x, y| {
        Luma([rgba[(x, y)][3]])
    }))
}

struct Shot<'a> {
    out: &'a Path,
    source: &'a str,
    session: Session,
    base: RgbaImage,
}

impl<'a> Shot<'a> {
    fn open(out: &'a Path, source: &'a str) -> Result<Self> {
        let path = fixture(source)?;
        let mut session = qa::session(&path)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        ensure!(
            base.width().max(base.height()) == EDGE,
            "fixture extent {source}"
        );
        base.save(out.join(format!(
            "{}-base.png",
            path.file_stem().unwrap().to_string_lossy()
        )))?;
        Ok(Self {
            out,
            source,
            session,
            base,
        })
    }

    fn measure(
        &self,
        id: &str,
        label: &str,
        on: &RgbaImage,
        mask: &GrayImage,
        targets: &[Rect],
        protect: Rect,
    ) -> Result<()> {
        let base = &self.base;
        ensure!(base.dimensions() == on.dimensions() && mask.width() > 0 && mask.height() > 0);
        mask.save(self.out.join(format!("{id}-alpha.png")))?;
        on.save(self.out.join(format!("{id}.png")))?;
        RgbImage::from_fn(on.width(), on.height(), |x, y| {
            Rgb(std::array::from_fn(|c| {
                base[(x, y)][c].abs_diff(on[(x, y)][c]).saturating_mul(4)
            }))
        })
        .save(self.out.join(format!("{id}-diff4.png")))?;
        let mut evidence = vec![];
        let mut ok = !targets.is_empty();
        for (i, &rect) in targets.iter().chain([&protect]).enumerate() {
            let [x0, y0, x1, y1] = rect;
            ensure!(
                x0 < x1 && y0 < y1 && x1 <= on.width() && y1 <= on.height(),
                "invalid ROI {id} {rect:?}"
            );
            let n = f64::from((x1 - x0) * (y1 - y0));
            let (mut drop, mut sum_alpha, mut hit, mut peak) = (0i64, 0u64, 0, 0u8);
            for y in y0..y1 {
                for x in x0..x1 {
                    let mx = ((2 * x + 1) * mask.width()) / (2 * on.width());
                    let my = ((2 * y + 1) * mask.height()) / (2 * on.height());
                    sum_alpha += u64::from(mask[(mx, my)][0]);
                    let mut delta = 0;
                    for c in 0..3 {
                        delta += i64::from(base[(x, y)][c]) - i64::from(on[(x, y)][c]);
                        peak = peak.max(base[(x, y)][c].abs_diff(on[(x, y)][c]));
                    }
                    drop += delta;
                    hit += usize::from(delta >= 9);
                }
            }
            let mean_alpha = sum_alpha as f64 / (n * 140.);
            let mean_drop = drop as f64 / (n * 3.);
            let frac = hit as f64 / n;
            let selected = i < targets.len();
            ok &= if selected {
                mean_alpha >= 0.30 && mean_drop >= 2. && frac >= 0.40
            } else {
                mean_alpha <= 0.03 && mean_drop.abs() <= 1. && peak <= 4
            };
            evidence.push(json!({"target":selected,"rect":rect,"alpha":mean_alpha,"drop":mean_drop,"darkened":frac,"peak":peak}));
        }
        qa::record(
            self.out,
            id,
            label,
            ok,
            json!({"source":self.source,"dimensions":on.dimensions(),
            "overlay":mask.dimensions(),"regions":evidence}),
        )
    }

    fn semantic(
        &mut self,
        id: &str,
        label: &str,
        person: u8,
        part: u8,
        targets: &[Rect],
        protect: Rect,
    ) -> Result<()> {
        let row = usize::from(person) * LOCAL_ADJUSTMENT_SEMANTICS + usize::from(part);
        let rec = recipe(row);
        let on = qa::preview(&mut self.session, &rec, EDGE)?;
        let overlay = self
            .session
            .local_overlay_for_params(
                u32::from(person),
                u32::from(part),
                &rec.params,
                Some(&fixture(self.source)?),
            )?
            .context("missing person overlay")?;
        self.measure(id, label, &on, &alpha(overlay)?, targets, protect)
    }

    fn custom(
        &mut self,
        id: &str,
        label: &str,
        doc: &mut Document,
        targets: &[Rect],
        protect: Rect,
    ) -> Result<(RgbaImage, GrayImage)> {
        let json = apply(&mut self.session, doc)?;
        let rec = recipe(LOCAL_ADJUSTMENT_AI_RECORDS);
        let on = qa::preview(&mut self.session, &rec, EDGE)?;
        let mask = alpha(
            self.session
                .custom_mask_overlay_for_params(
                    &json,
                    0,
                    &rec.params,
                    Some(&fixture(self.source)?),
                )?
                .context("missing custom overlay")?,
        )?;
        self.measure(id, label, &on, &mask, targets, protect)?;
        Ok((on, mask))
    }

    fn raster(
        &mut self,
        id: &str,
        label: &str,
        res: &LocalAiMaskResult,
        origin: Origin,
        targets: &[Rect],
        protect: Rect,
    ) -> Result<RgbaImage> {
        let mut doc = document(Shape::Raster {
            plane_id: res.plane_id,
            feather: 0.,
            density: 1.,
            semantic_origin: Some(res.origin),
        });
        let live = alpha(
            self.session
                .local_ai_mask_overlay(res.plane_id, &Recipe::default().params)?
                .context("missing live preview")?,
        )?;
        let (on, persisted) = self.custom(id, label, &mut doc, targets, protect)?;
        let delta = live
            .as_raw()
            .iter()
            .zip(persisted.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        qa::record(
            self.out,
            &format!("{id}.overlay"),
            &format!("{label}实时叠加与图层一致"),
            origin == res.origin && live.dimensions() == persisted.dimensions() && delta <= 1,
            json!({"expected":origin,"origin":res.origin,"coverage":res.coverage,"max_alpha_error":delta,
                "person":res.used_person_semantics,"depth_sam":res.used_depth_sam2}),
        )?;
        Ok(on)
    }

    fn reset(&mut self, id: &str) -> Result<()> {
        apply(&mut self.session, &mut Document::default())?;
        let empty = qa::preview(
            &mut self.session,
            &recipe(LOCAL_ADJUSTMENT_AI_RECORDS),
            EDGE,
        )?;
        qa::record(
            self.out,
            id,
            "清除 AI 图层后恢复原图",
            empty == self.base,
            json!({"source":self.source,"exact_rgba":empty==self.base}),
        )
    }
}

fn people(out: &Path) -> Result<()> {
    let mut s = Shot::open(out, "383A0158.jpg")?;
    let subject = s.session.compute_subject_mask()?;
    let bg = s.session.compute_background_mask()?;
    let left = [175, 272, 228, 327];
    let right = [401, 258, 455, 312];
    let wall = [325, 95, 452, 175];
    s.raster(
        "subject",
        "一键主体覆盖两人",
        &subject,
        Origin::Subject,
        &[left, right],
        wall,
    )?;
    s.raster(
        "background",
        "背景排除人物",
        &bg,
        Origin::Background,
        &[wall],
        right,
    )?;
    let complement = subject
        .alpha
        .iter()
        .zip(&bg.alpha)
        .all(|(&a, &b)| b == 255 - a);
    qa::record(
        out,
        "complement",
        "人像主体与背景逐像素互补",
        subject.used_person_semantics
            && !subject.used_depth_sam2
            && subject.alpha.len() == bg.alpha.len()
            && complement,
        json!({"complement":complement,"pixels":subject.alpha.len(),"person":subject.used_person_semantics}),
    )?;
    s.reset("subject.clear")?;
    let (_, summary, snap) = s
        .session
        .installed_analysis_snapshot()
        .context("missing portrait analysis")?;
    qa::record(
        out,
        "two_people",
        "两个人物槽位",
        summary.faces_count == 2
            && summary.has_masks
            && matches!(summary.slot_faces.as_slice(), [0, 1, ..] | [1, 0, ..]),
        json!({"faces":summary.faces_count,"slots":summary.slot_faces}),
    )?;
    for (idx, face) in summary.slot_faces.iter().take(2).enumerate() {
        let face = snap
            .context
            .faces
            .get(*face as usize)
            .context("missing mapped face")?;
        let left_slot = face.bbox[0] + face.bbox[2] < summary.source_width as f32;
        let (target, protect) = if left_slot {
            (left, right)
        } else {
            (right, left)
        };
        s.semantic(
            &format!("person_{}", idx + 1),
            &format!("人物 {} 独立蒙版", idx + 1),
            idx as u8 + 2,
            0,
            &[target],
            protect,
        )?;
    }
    let mut doc = document(Shape::Semantic {
        mask: 0,
        semantic: 0,
    });
    doc.slots[0].components.push(Component {
        operation: Op::Subtract,
        geometry: Shape::Brush {
            points: vec![[0.295, 0.294]],
            radius: 0.09,
            feather: 0.,
            density: 1.,
        },
    });
    doc.slots[0].refresh_semantic_intact();
    s.custom(
        "refine",
        "语义蒙版转图层后画笔擦除",
        &mut doc,
        &[right],
        left,
    )?;
    s.reset("refine.clear")?;
    Ok(())
}

fn parts(out: &Path) -> Result<()> {
    let mut shot = Shot::open(out, "DSC01881.jpg")?;
    let job = shot.session.prepare_local_masks(false)?;
    let analysis = shot
        .session
        .commit_prepared_analysis(Session::run_prepared_analysis(job)?)?;
    qa::record(
        out,
        "portrait",
        "单人语义分析",
        analysis.faces_count == 1 && analysis.has_masks,
        json!({"faces":analysis.faces_count,"proxy":[analysis.proxy_width,analysis.proxy_height]}),
    )?;
    let cheek = [271, 288, 306, 317];
    let arm = [128, 741, 185, 813];
    let clothes = [260, 890, 402, 975];
    let curtain = [32, 360, 144, 465];
    let iris = [296, 262, 308, 271];
    let lip = [320, 373, 353, 381];
    let neck = [276, 414, 295, 430];
    for (part, id, label, target, protect) in [
        (0, "person", "所有人", arm, curtain),
        (1, "clothes", "所有衣服", clothes, cheek),
        (2, "skin", "所有皮肤", arm, clothes),
        (3, "face_skin", "面部皮肤", cheek, arm),
        (4, "body_skin", "身体皮肤", arm, cheek),
        (5, "hair", "头发", [285, 114, 357, 146], cheek),
        (6, "brows", "眉毛", [283, 231, 316, 238], cheek),
        (7, "eyes", "眼睛", iris, cheek),
        (8, "lips", "嘴唇", lip, cheek),
        (10, "mouth", "唇齿", lip, cheek),
        (12, "face", "面部", cheek, arm),
        (13, "neck", "颈部皮肤", neck, cheek),
        (14, "oral", "口腔", [318, 359, 353, 365], cheek),
        (15, "sclera", "眼白", [287, 264, 293, 269], cheek),
        (16, "iris", "眼瞳", iris, cheek),
    ] {
        shot.semantic(id, label, 0, part, &[target], protect)?;
    }
    shot.semantic(
        "semantic_background",
        "人物语义背景",
        1,
        0,
        &[curtain],
        cheek,
    )?;
    // Skin connected to the lower face crop must not turn the hand around the
    // microphone into a neck adjustment. It must still respond as body skin.
    let hand = [285, 519, 335, 550];
    shot.semantic("neck_hand", "颈部保护握麦的手", 0, 13, &[neck], hand)?;
    shot.semantic("hand_skin", "手部仍响应身体皮肤调整", 0, 4, &[hand], cheek)?;
    drop(shot);
    let mut teeth = Shot::open(out, "DSC07510.jpg")?;
    let job = teeth.session.prepare_local_masks(false)?;
    teeth
        .session
        .commit_prepared_analysis(Session::run_prepared_analysis(job)?)?;
    teeth.semantic(
        "teeth",
        "牙齿",
        0,
        9,
        &[[370, 386, 394, 392]],
        [325, 339, 352, 367],
    )?;
    teeth.semantic(
        "neck_wrist",
        "托腮时颈部保护手腕",
        0,
        13,
        &[[309, 417, 324, 440]],
        [359, 505, 389, 570],
    )
}

const DOG: &str = "scene_pet_seg_50/images/scene_pet_seg_02.png";
const CAT: &str = "scene_pet_seg_50/images/scene_pet_seg_31.png";
const BEACH: &str = "ai_color_match_50/images/ai_color_match_04.png";
const CUP: &str = "bokeh_passerby_50/images/eval_bp_0050.jpg";
const BENCH: &str = "bokeh_passerby_50/images/eval_bp_0049.jpg";
const STREET: &str = "bokeh_passerby_50/images/eval_bp_0035.jpg";
const CITY: &str = "bokeh_passerby_50/images/eval_bp_0038.jpg";
const DOG_CORE: Rect = [566, 386, 689, 520];
const WOMAN: Rect = [353, 170, 445, 249];

// A replaced image can invalidate every hand-marked rectangle without changing its filename.
fn verify_fixtures(out: &Path) -> Result<()> {
    let mut invalid = vec![];
    for (name, expected) in [
        (
            "383A0158.jpg",
            "807a9f181191a35a883070cc1298cb0229cea7c08922fa6b7d106604a57b8fbd",
        ),
        (
            "DSC01881.jpg",
            "0a44e3b824a703caeccf45928672bdfd43e04aa02ec8410ee44a4b2d1d3c4020",
        ),
        (
            "DSC07510.jpg",
            "9274c10156f1f73ef8a8a30ba7a22a11c91eb898e0d6c02967cbe984dc60f820",
        ),
        (
            "DSC05649.jpg",
            "1fbaf740289dfdd973a3bd299a61c1e46dba554c3fffdc714d96a29e74300cc5",
        ),
        (
            DOG,
            "b5f2b547a7ebef3cab532ee3067ee28ec58b372b5d64e9ba9b94c6ef3a985069",
        ),
        (
            CAT,
            "aa51e9352db9758596953e185e4d3a0106536fa735f8e9e126669cd77514f49a",
        ),
        (
            BEACH,
            "4a50cb0f0abb8ad512d46d141512f1624fee4d9db537966379437fff6fd291d2",
        ),
        (
            CUP,
            "4ed975c3a48279ca3c71c462232c394e36abe0c3607a1b10e19f3c44903b9d97",
        ),
        (
            BENCH,
            "3d198d8c34e7ed6f885473ec0c29ca8bfbbfc5e9eeea03a70b4928c61e0da685",
        ),
        (
            STREET,
            "08a91e9e3f25aad236f88627de53be0e2959d5b47063cce019d22e03757d0523",
        ),
        (
            CITY,
            "ae0e5ed9dfd5c4427009bc95d0464187cb95819a0d58a42397d8bef582383c82",
        ),
    ] {
        let actual = fixture(name)
            .and_then(|path| pm_cache::stream_file_sha256(&path))
            .map(|bytes| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .unwrap_or_else(|err| format!("{err:#}"));
        if actual != expected {
            invalid.push(json!({"source":name,"expected":expected,"actual":actual}));
        }
    }
    qa::record(
        out,
        "fixtures",
        "核对原图与标注版本",
        invalid.is_empty(),
        json!({"invalid":invalid}),
    )?;
    ensure!(
        invalid.is_empty(),
        "missing or changed AI mask fixtures: {invalid:?}"
    );
    Ok(())
}

fn scenes(out: &Path) -> Result<()> {
    use SceneClass::*;
    let mut current: Option<Shot> = None;
    for (file, class, target, protect) in [
        (DOG, Vegetation, [819, 340, 974, 531], WOMAN),
        (DOG, Dog, DOG_CORE, WOMAN),
        (CAT, Cat, [683, 369, 746, 460], [393, 120, 489, 222]),
        (CAT, InteriorWall, [770, 42, 954, 192], [393, 120, 489, 222]),
        (BEACH, Water, [52, 422, 243, 515], [437, 180, 560, 350]),
        (
            BEACH,
            GroundFloor,
            [919, 656, 998, 784],
            [437, 180, 560, 350],
        ),
        (
            STREET,
            RoadPavement,
            [641, 554, 848, 755],
            [278, 305, 361, 394],
        ),
        (
            CITY,
            Architecture,
            [581, 402, 660, 545],
            [272, 490, 368, 590],
        ),
        (
            "DSC05649.jpg",
            Vehicle,
            [53, 589, 171, 721],
            [343, 342, 392, 388],
        ),
        (
            CUP,
            FoodTabletop,
            [285, 704, 390, 784],
            [470, 192, 615, 444],
        ),
    ] {
        if current.as_ref().is_none_or(|s| s.source != file) {
            current = Some(Shot::open(out, file)?);
        }
        let s = current.as_mut().unwrap();
        let result = s.session.compute_scene_pet_mask(&[class])?;
        s.raster(
            class.key(),
            class.label_zh(),
            &result,
            Origin::SceneClasses(1 << class.as_usize()),
            &[target],
            protect,
        )?;
        if class == Water {
            let sky = s.session.compute_sky_mask()?;
            s.raster(
                "sky",
                "天空",
                &sky,
                Origin::Sky,
                &[[70, 50, 239, 250]],
                protect,
            )?;
        }
        if class == FoodTabletop {
            // The old area-only fallback also selected the shop window behind the cup.
            let obj = s.session.compute_subject_mask()?;
            let window = [312, 192, 615, 518];
            s.raster(
                "object",
                "无人物主体",
                &obj,
                Origin::Subject,
                &[target],
                window,
            )?;
            qa::record(
                out,
                "object.route",
                "无人物场景使用深度和点选模型",
                obj.used_depth_sam2 && !obj.used_person_semantics,
                json!({"depth_sam":obj.used_depth_sam2,"person":obj.used_person_semantics}),
            )?;
            let bg = s.session.compute_background_mask()?;
            s.raster(
                "object.background",
                "静物背景覆盖后窗并保护杯身",
                &bg,
                Origin::Background,
                &[window],
                [310, 719, 365, 766],
            )?;
            let mut synced = document(Shape::Raster {
                plane_id: obj.plane_id,
                feather: 0.,
                density: 1.,
                semantic_origin: Some(Origin::Subject),
            });
            let mut bench = Shot::open(out, BENCH)?;
            // Resolve the source's subject slot on another photo, without carrying over its pixels.
            let recomputed = bench.session.recompute_synced_custom_masks(&mut synced)?;
            qa::record(
                out,
                "object.sync",
                "跨照片同步时重算主体",
                recomputed == [Origin::Subject],
                json!({"origins":recomputed,"from":CUP,"to":BENCH}),
            )?;
            bench.custom(
                "object.bench",
                "前景靠背与远处树干分离",
                &mut synced,
                &[[620, 725, 685, 771]],
                [625, 178, 763, 554],
            )?;
        }
    }
    Ok(())
}

fn smart(out: &Path) -> Result<()> {
    let mut s = Shot::open(out, DOG)?;
    let points = [
        Sam2Point {
            x: 0.612,
            y: 0.55,
            positive: true,
        },
        Sam2Point {
            x: 0.39,
            y: 0.31,
            positive: false,
        },
    ];
    let obj = s.session.segment_local_object(&points, None)?;
    let original = s.raster(
        "click",
        "点选狗并排除人物",
        &obj,
        Origin::SmartObject,
        &[DOG_CORE],
        WOMAN,
    )?;
    let boxed = s
        .session
        .segment_local_object(&[], Some([0.49, 0.24, 0.84, 0.99]))?;
    s.raster(
        "box",
        "框选狗并保护人物",
        &boxed,
        Origin::SmartObject,
        &[DOG_CORE],
        WOMAN,
    )?;
    let plane = obj.plane_id;
    s.session.open(fixture(CAT)?)?;
    qa::record(
        out,
        "switch",
        "切换照片清除旧栅格",
        !s.session.has_custom_raster_plane(plane),
        json!({"plane":plane}),
    )?;
    s.session.open(fixture(DOG)?)?;
    s.session
        .restore_smart_object_plane(plane, &[[0.612, 0.55]], &[[0.39, 0.31]], None)?;
    let mut doc = document(Shape::Raster {
        plane_id: plane,
        feather: 0.,
        density: 1.,
        semantic_origin: Some(Origin::SmartObject),
    });
    let (restored, _) = s.custom(
        "restore",
        "切回原图按正负点恢复选区",
        &mut doc,
        &[DOG_CORE],
        WOMAN,
    )?;
    qa::record(
        out,
        "restore.exact",
        "点选恢复后逐像素一致",
        restored == original,
        json!({"exact_rgba":restored==original}),
    )?;
    s.reset("smart.clear")
}

#[test]
#[ignore = "requires private fixtures, models and wgpu"]
fn ai_masks() -> Result<()> {
    qa::run("ai_masks", |out| {
        verify_fixtures(out)?;
        people(out)?;
        parts(out)?;
        scenes(out)?;
        smart(out)
    })
}
