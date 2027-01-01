//! Exercise the typed requests sent by pm-desktop's AI removal panel and render worker.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use pm_sdk::{
    AiRemoveEngine as Engine, AiRemoveOutcome, AiRemoveRequest as Request, AiRemoveResult,
    AiRemoveWorker, CancellationToken, ExportOptions, MaskTarget as Target, Recipe, Sam2Point,
    SdkCancellation, Session, SubjectProtectMode as Protect,
};
use serde_json::{json, Value};
use std::path::Path;

// Landmarks were annotated on 800 x 1200 views of the original photographs, independently
// of the detection results. The smaller selection overlays use the same normalized positions.
type Point = [u32; 2];
type Rect = [u32; 4];
const APPLE: Point = [537, 1111];
const BEAR: Point = [627, 1020];
const FACE: Point = [356, 289];
const ORANGE: Point = [49, 555];
const HERO: Point = [379, 353];
const NEIGHBOR: Point = [125, 519];
const APPLE_RECT: Rect = [508, 1083, 568, 1140];
const SHIRT_RECT: Rect = [22, 508, 75, 591];
const FIELD: Rect = [0, 0, 800, 1200];
const APPLE_WITH_MARGIN: Rect = [477, 1051, 597, 1171];

fn uv([x, y]: Point) -> [f32; 2] {
    [x as f32 / 800., y as f32 / 1200.]
}

struct Scene {
    session: Session,
    worker: AiRemoveWorker,
    recipe: Recipe,
    planned_rois: Vec<[f32; 4]>,
}

impl Scene {
    fn open(filename: &str) -> Result<Self> {
        let session = qa::session(&qa::photo(filename)?)?;
        Ok(Self {
            session,
            worker: AiRemoveWorker::new(),
            recipe: Recipe::default(),
            planned_rois: Vec::new(),
        })
    }

    fn preview(&mut self) -> Result<RgbaImage> {
        let image = qa::preview(&mut self.session, &self.recipe, 1200)?;
        ensure!(
            image.dimensions() == (800, 1200),
            "unexpected dimensions {:?}",
            image.dimensions()
        );
        Ok(image)
    }

    fn export(&mut self, out: &Path, name: &str) -> Result<RgbaImage> {
        let path = out.join(format!("{name}.png"));
        self.session.export_with_max_edge(
            &self.recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
            Some(1200),
        )?;
        let image = image::open(path)?.into_rgba8();
        ensure!(
            image.dimensions() == (800, 1200),
            "unexpected export dimensions {:?}",
            image.dimensions()
        );
        Ok(image)
    }

    // Follow render/ai_remove.rs::run_one, including planning HD crops before prepare.
    fn execute(&mut self, request: Request) -> Result<AiRemoveOutcome> {
        self.planned_rois = if request.needs_hd_rois().is_some() {
            let (w, h) = self
                .session
                .ai_remove_mask_dimensions_for_recipe(&self.recipe)?;
            let protect = match &request {
                Request::EraseObject {
                    subject_protect,
                    outer_edge_optimize,
                    ..
                } => self.session.ai_remove_protect_mask_for_recipe(
                    &self.recipe,
                    w,
                    h,
                    *subject_protect,
                    *outer_edge_optimize,
                ),
                _ => None,
            };
            self.worker
                .plan_hd_rois_for_request(&request, w, h, protect.as_ref())
        } else {
            Vec::new()
        };
        let prepared = self.session.prepare_ai_remove(
            &self.recipe,
            request,
            self.worker.cached_rgb_key(),
            &self.planned_rois,
        )?;
        self.worker.execute(prepared, &CancellationToken::default())
    }

    fn apply(&mut self, request: Request) -> Result<AiRemoveResult> {
        if request.is_fast_session_only() {
            return self
                .session
                .execute_ai_remove_session_only(&self.recipe, &request);
        }
        let outcome = self.execute(request)?;
        ensure!(outcome.patches_to_commit.is_some(), "no patches to commit");
        self.session.commit_ai_remove(outcome)
    }

    fn history(&mut self, action: &str) -> Result<Value> {
        Ok(serde_json::from_str(
            &self
                .session
                .repair_command(&json!({"action":action}).to_string())?,
        )?)
    }
}

fn brush(target: Target, point: Point, radius: u32, add: bool, ids: &[usize]) -> Request {
    Request::BrushMaskStroke {
        target,
        points: vec![uv(point)],
        radius: radius as f32 / 800.,
        add,
        candidate_ids: ids.to_vec(),
        dilate_px: if target == Target::Object { 12 } else { 14 },
        subject_protect: Protect::None,
        outer_edge_optimize: true,
    }
}

fn preview_mask(target: Target, ids: &[usize], dilate_px: u32, scope: Protect) -> Request {
    Request::PreviewMask {
        target,
        candidate_ids: ids.to_vec(),
        dilate_px,
        subject_protect: scope,
        outer_edge_optimize: true,
    }
}

fn erase(engine: Engine, subject_protect: Protect, outer_edge_optimize: bool) -> Request {
    Request::EraseObject {
        engine,
        dilate_px: 12,
        feather_px: Some(8),
        subject_protect,
        outer_edge_optimize,
    }
}

fn overlay(outcome: &AiRemoveOutcome) -> Result<RgbaImage> {
    let frame = outcome
        .overlay
        .as_ref()
        .context("missing selection overlay")?;
    RgbaImage::from_raw(frame.width, frame.height, frame.rgba.clone())
        .context("invalid selection overlay")
}

// In both panels red means selected, green means protected. Do not bind the test to
// a particular theme color, contour alpha or downsample factor.
fn mark(image: &RgbaImage, [x, y]: Point) -> i8 {
    let p = image.get_pixel(x * image.width() / 800, y * image.height() / 1200);
    if p[3] == 0 {
        0
    } else if p[0] > p[1] {
        1
    } else {
        -1
    }
}

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> usize {
    (t..d)
        .map(|y| {
            (l..r)
                .filter(|&x| a.get_pixel(x, y) != b.get_pixel(x, y))
                .count()
        })
        .sum()
}

fn save_effect(out: &Path, name: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    b.save(out.join(format!("{name}.png")))?;
    let diff = RgbImage::from_fn(a.width(), a.height(), |x, y| {
        let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
        Rgb(std::array::from_fn(|i| {
            p[i].abs_diff(q[i]).saturating_mul(8)
        }))
    });
    diff.save(out.join(format!("{name}-diff-x8.png")))?;
    Ok(())
}

// The apple and orange T-shirt are conspicuously warm. The wall behind the
// orange shirt has a blue horizontal stripe visible at the left of the photo.
// Require disappearance of the original color AND a plausible fill, so a black hole,
// a slight edit, or unrelated changes elsewhere cannot count as removal.
fn removal(
    out: &Path,
    id: &str,
    label: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    rect: Rect,
) -> Result<()> {
    let [l, t, r, d] = rect;
    let warm = |p: &Rgba<u8>| p[0].saturating_sub(p[1]) > 35 && p[0].saturating_sub(p[2]) > 50;
    let (mut original, mut residual, mut neutral, mut stripe) = (0, 0, 0, 0);
    for y in t..d {
        let wall = a.get_pixel(0, y);
        for x in l..r {
            let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
            original += i32::from(warm(p));
            residual += i32::from(warm(q));
            if warm(p) && q[1] > 70 && q[1] < 248 {
                if q[0].abs_diff(q[2]) < 40 {
                    neutral += 1;
                } else if rect == SHIRT_RECT
                    && wall[2].saturating_sub(wall[0]) >= 40
                    && q[2] >= q[1]
                    && q[1] >= q[0]
                    && q[1].abs_diff(wall[1]) < 32
                    && q[2].abs_diff(wall[2]) < 32
                    && q[0] >= wall[0].saturating_sub(16)
                {
                    stripe += 1;
                }
            }
        }
    }
    qa::record(
        out,
        id,
        label,
        original >= 500 && residual * 10 <= original && (neutral + stripe) * 10 >= original * 7,
        json!({"roi_xyxy":rect,"warm_before":original,"warm_after":residual,"neutral_fill":neutral,
               "stripe_fill":stripe,"max_residual_fraction":0.1,"min_background_fraction":0.7}),
    )
}

fn object_brush(out: &Path, scene: &mut Scene, base: &RgbaImage) -> Result<()> {
    let add = brush(Target::Object, APPLE, 33, true, &[]);
    let both = brush(Target::Object, BEAR, 23, true, &[]);
    let subtract = brush(Target::Object, BEAR, 26, false, &[]);
    let first = overlay(&scene.execute(add.clone())?)?;
    let expanded = overlay(&scene.execute(both.clone())?)?;
    let selected = overlay(&scene.execute(subtract.clone())?)?;
    selected.save(out.join("object-brush.png"))?;
    qa::record(
        out,
        "object_brush",
        "涂抹苹果并从选区擦除玩偶",
        mark(&expanded, BEAR) == 1
            && mark(&selected, APPLE) == 1
            && mark(&selected, BEAR) == 0
            && selected == first,
        json!({"apple":APPLE,"bear":BEAR,"bear_before":mark(&expanded,BEAR),"bear_after":mark(&selected,BEAR)}),
    )?;
    let tight = overlay(&scene.execute(preview_mask(Target::Object, &[], 0, Protect::None))?)?;
    let area = |image: &RgbaImage| image.pixels().filter(|p| p[3] > 0).count();
    qa::record(
        out,
        "object_dilate",
        "边缘扩展增加选区面积",
        area(&selected) > area(&tight) && mark(&tight, APPLE) == 1,
        json!({"zero_px":area(&tight),"twelve_px":area(&selected)}),
    )?;
    let invert = Request::InvertMask {
        target: Target::Object,
        candidate_ids: vec![],
        dilate_px: 12,
        subject_protect: Protect::None,
        outer_edge_optimize: true,
    };
    let inverse = overlay(&scene.execute(invert.clone())?)?;
    let again = overlay(&scene.execute(invert)?)?;
    qa::record(
        out,
        "object_invert",
        "反选交换内外区域且二次反选复原",
        mark(&inverse, APPLE) == 0 && mark(&inverse, BEAR) == 1 && again == selected,
        json!({"apple":mark(&inverse,APPLE),"bear":mark(&inverse,BEAR),"roundtrip":again==selected}),
    )?;

    // Desktop mask history clears and replays edits before a patch is committed.
    scene.execute(Request::ClearMask {
        target: Target::Object,
    })?;
    let empty = scene.execute(preview_mask(Target::Object, &[], 12, Protect::None))?;
    scene.execute(add)?;
    let undo = overlay(&scene.execute(both)?)?;
    let redo = overlay(&scene.execute(subtract)?)?;
    qa::record(
        out,
        "object_mask_history",
        "清空选区、撤销和重做涂抹不改底图",
        !empty.has_mask
            && empty.overlay.is_none()
            && undo == expanded
            && redo == selected
            && scene.preview()? == *base,
        json!({"empty":!empty.has_mask,"undo":undo==expanded,"redo":redo==selected}),
    )?;
    let fast = erase(Engine::Fast, Protect::None, true);
    let intent = scene.session.prepare_ai_remove(
        &scene.recipe,
        fast.clone(),
        scene.worker.cached_rgb_key(),
        &[],
    )?;
    let token = CancellationToken::default();
    token.cancel();
    let error = scene.worker.execute(intent, &token).err();
    let state = scene.history("status")?;
    qa::record(
        out,
        "object_cancel",
        "取消未执行的消除不写历史",
        error.as_ref().is_some_and(|e| e.is::<SdkCancellation>())
            && state["count"] == 0
            && scene.preview()? == *base,
        json!({"error":error.map(|e| e.to_string()),"history":state}),
    )?;

    let applied = scene.apply(fast)?;
    let edited = scene.preview()?;
    save_effect(out, "object-fast", base, &edited)?;
    removal(
        out,
        "object_fast",
        "快速消除红苹果",
        base,
        &edited,
        APPLE_RECT,
    )?;
    let outside = changed(base, &edited, FIELD) - changed(base, &edited, APPLE_WITH_MARGIN);
    qa::record(
        out,
        "object_fast_protect",
        "快速消除只影响苹果附近且保留玩偶和人物",
        outside == 0,
        json!({"outside_changed":outside,"allowed_xyxy":APPLE_WITH_MARGIN}),
    )?;
    let undo_status = scene.history("undo")?;
    let undone = scene.preview()?;
    let redo_status = scene.history("redo")?;
    let redone = scene.preview()?;
    qa::record(
        out,
        "object_history",
        "撤销和重做消除逐像素还原",
        applied.ai_patch_count == 1
            && applied.repair_changed
            && undo_status["applied"] == true
            && undo_status["count"] == 0
            && redo_status["applied"] == true
            && redo_status["count"] == 1
            && undone == *base
            && redone == edited
            && edited != *base,
        json!({"undo":undo_status,"redo":redo_status,"undo_match":undone==*base,"redo_match":redone==edited}),
    )?;
    let stroke = |restore, opacity| Request::EraseBackStroke {
        points: vec![uv(APPLE)],
        radius: 0.09,
        feather: 0.,
        opacity,
        restore,
    };
    scene.apply(stroke(false, 0.5))?;
    let half = scene.preview()?;
    let erased = scene.apply(stroke(false, 1.))?;
    let back = scene.preview()?;
    let restored = scene.apply(stroke(true, 1.))?;
    let resumed = scene.preview()?;
    let at = |img: &RgbaImage| img.get_pixel(APPLE[0], APPLE[1])[1];
    let midpoint = ((at(base) as i32 + at(&edited) as i32) / 2 - at(&half) as i32).abs();
    qa::record(
        out,
        "object_erase_back",
        "擦回强度、擦回原图与反向恢复",
        midpoint <= 2
            && at(&edited).abs_diff(at(base)) > 40
            && back == *base
            && resumed == edited
            && erased.repair_changed
            && restored.repair_changed,
        json!({"green_before_half_after":[at(base),at(&half),at(&edited)],"back":back==*base,"restore":resumed==edited}),
    )?;
    scene.apply(Request::ClearAiPatches)?;
    let cleared = scene.preview()?;
    scene.session.restore_manual_tools(
        scene.recipe.params.crop,
        None,
        applied.exported_repair_state.as_deref(),
    )?;
    let reloaded = scene.preview()?;
    qa::record(
        out,
        "object_reload",
        "清空 AI 消除并从已保存工具状态复现",
        cleared == *base && reloaded == edited && edited != *base,
        json!({"cleared":cleared==*base,"reloaded":reloaded==edited}),
    )?;
    // Reframe after restore. A patch drawn at the original UV would now miss the apple.
    scene.recipe.params.crop.flip_h = true;
    let mirrored = scene.preview()?;
    scene.apply(Request::ClearAllRepair)?;
    let mirrored_base = scene.preview()?;
    mirrored_base.save(out.join("object-mirror-before.png"))?;
    save_effect(out, "object-mirror", &mirrored_base, &mirrored)?;
    removal(
        out,
        "object_reproject",
        "水平翻转后消除补丁仍对准苹果",
        &mirrored_base,
        &mirrored,
        [232, 1083, 292, 1140],
    )?;
    let outside = changed(&mirrored_base, &mirrored, FIELD)
        - changed(&mirrored_base, &mirrored, [203, 1051, 323, 1171]);
    qa::record(
        out,
        "object_reproject_protect",
        "水平翻转后原位置和其他区域未误改",
        outside == 0,
        json!({"outside_changed":outside,"allowed_xyxy":[203,1051,323,1171]}),
    )?;
    scene.recipe.params.crop.flip_h = false;
    scene.execute(brush(Target::Object, APPLE, 33, true, &[]))?;
    scene.apply(Request::EraseObject {
        engine: Engine::Fast,
        dilate_px: 12,
        feather_px: Some(0),
        subject_protect: Protect::None,
        outer_edge_optimize: true,
    })?;
    let sharp = scene.preview()?;
    let sharp_area = changed(base, &sharp, APPLE_WITH_MARGIN);
    let soft_area = changed(base, &edited, APPLE_WITH_MARGIN);
    let core_delta = changed(&sharp, &edited, [522, 1098, 552, 1124]);
    save_effect(out, "object-no-feather", base, &sharp)?;
    scene.apply(Request::ClearAiPatches)?;
    qa::record(
        out,
        "object_feather",
        "增加过渡羽化向外扩展边缘并保持苹果中心",
        sharp_area > 0 && soft_area > sharp_area && core_delta == 0,
        json!({"zero_px":sharp_area,"eight_px":soft_area,"core_changed":core_delta}),
    )
}

fn edge_probe(out: &Path, scene: &mut Scene, base: &RgbaImage) -> Result<()> {
    // Cross the face, hat edge and wall in a single stroke. Keep the same request
    // and recipe on both sides so a background-only stroke cannot hide a dead switch.
    let (w, h) = scene
        .session
        .ai_remove_mask_dimensions_for_recipe(&scene.recipe)?;
    let mask = |outer| {
        scene
            .session
            .ai_remove_protect_mask_for_recipe(&scene.recipe, w, h, Protect::Subject, outer)
            .context("missing subject protection")
    };
    let (m0, m1) = (mask(false)?, mask(true)?);
    m0.save(out.join("edge-false-mask.png"))?;
    m1.save(out.join("edge-true-mask.png"))?;
    let mut render = |name: &str, scope, outer| -> Result<RgbaImage> {
        scene.execute(Request::BrushMaskStroke {
            target: Target::Object,
            points: vec![uv(FACE), uv([474, 289])],
            radius: 0.03,
            add: true,
            candidate_ids: vec![],
            dilate_px: 12,
            subject_protect: scope,
            outer_edge_optimize: outer,
        })?;
        scene.apply(erase(Engine::Fast, scope, outer))?;
        let image = scene.preview()?;
        save_effect(out, name, base, &image)?;
        scene.apply(Request::ClearAiPatches)?;
        Ok(image)
    };
    let raw = render("edge-unprotected", Protect::None, true)?;
    let p0 = render("edge-false", Protect::Subject, false)?;
    let p1 = render("edge-true", Protect::Subject, true)?;
    let mask_delta = m0.pixels().zip(m1.pixels()).filter(|(a, b)| a != b).count();
    let boundary = m0.pixels().filter(|p| p[0] > 0 && p[0] < 255).count();
    let response = changed(&p0, &p1, [300, 225, 540, 350]);
    let raw_face = changed(base, &raw, [344, 279, 368, 299]);
    let face = changed(base, &p1, [344, 279, 368, 299]);
    let wall = changed(base, &p1, [453, 279, 483, 299]);
    qa::record(
        out,
        "object_subject",
        "跨过脸部和帽沿的画笔保留人物并修改背景",
        raw_face > 400 && face == 0 && wall > 50,
        json!({"unprotected_face_changed":raw_face,"face_changed":face,"background_changed":wall}),
    )?;
    qa::record(
        out,
        "object_outer_edge",
        "外缘微调保护开关在主体边界产生响应",
        boundary > 0 && response > 0,
        json!({"boundary_pixels":boundary,"mask_changed":mask_delta,"output_roi_changed":response,
               "stroke_xy":[FACE,[474,289]],"images":["edge-false.png","edge-true.png"]}),
    )
}

fn object_smart(out: &Path, scene: &mut Scene, base: &RgbaImage) -> Result<()> {
    // A separate stamp establishes that clearing AI patches preserves manual repair.
    scene.session.repair_command(
        &json!({"action":"addStroke","stroke":{
        "mode":"stamp","points":[uv([118,165])],"sourceOffset":[0.31,0.25],
        "radius":0.025,"feather":0.2,"opacity":1.0}})
        .to_string(),
    )?;
    let stamped = scene.preview()?;
    stamped.save(out.join("object-stamp.png"))?;
    let export_base = scene.export(out, "object-export-before")?;
    let point = |p, positive| {
        let [x, y] = uv(p);
        Sam2Point { x, y, positive }
    };
    let apple = Request::SegmentObject {
        points: vec![point(APPLE, true), point(BEAR, false)],
        box_norm: None,
        dilate_px: 12,
        subject_protect: Protect::None,
        outer_edge_optimize: true,
        additive: false,
    };
    let picked = scene.execute(apple.clone())?;
    let single = overlay(&picked)?;
    single.save(out.join("object-select.png"))?;
    let multiple = overlay(&scene.execute(Request::SegmentObject {
        points: vec![],
        box_norm: Some([0.6825, 0.778, 0.886, 0.92]),
        dilate_px: 12,
        subject_protect: Protect::None,
        outer_edge_optimize: true,
        additive: true,
    })?)?;
    multiple.save(out.join("object-additive.png"))?;
    qa::record(
        out,
        "object_smart_select",
        "智能点选苹果、排除玩偶并框选累加",
        picked.has_mask
            && mark(&single, APPLE) == 1
            && mark(&single, BEAR) == 0
            && mark(&multiple, APPLE) == 1
            && mark(&multiple, BEAR) == 1
            && mark(&multiple, FACE) == 0,
        json!({"iou":picked.object_iou,"apple":mark(&single,APPLE),"bear":mark(&single,BEAR),
               "both":[mark(&multiple,APPLE),mark(&multiple,BEAR)]}),
    )?;
    scene.execute(Request::ClearMask {
        target: Target::Object,
    })?;
    scene.execute(apple)?;
    let raw = overlay(&scene.execute(brush(Target::Object, FACE, 18, true, &[]))?)?;
    let related = overlay(&scene.execute(preview_mask(
        Target::Object,
        &[],
        12,
        Protect::SubjectRelated,
    ))?)?;
    related.save(out.join("object-protected.png"))?;
    // The small apple must use the high-resolution source described in
    // docs/technical/smart-removal-and-healing.md §2.2. Check the returned patch
    // density, since planning a crop alone does not mean that it was consumed.
    let deep = scene.execute(erase(Engine::Deep, Protect::SubjectRelated, true))?;
    let [x, y] = uv(APPLE);
    let covers = |[l, t, r, b]: [f32; 4]| (l..=r).contains(&x) && (t..=b).contains(&y);
    let (mw, mh) = scene
        .session
        .ai_remove_mask_dimensions_for_recipe(&scene.recipe)?;
    let patch = deep
        .patches_to_commit
        .iter()
        .flatten()
        .find(|p| covers(p.rect_norm));
    let density = patch.map(|p| {
        let [l, t, r, b] = p.rect_norm;
        [
            p.width as f32 / ((r - l) * mw as f32),
            p.height as f32 / ((b - t) * mh as f32),
        ]
    });
    qa::record(
        out,
        "object_hd_roi",
        "小杂物深度消除补丁使用比参考图更高的采样密度",
        scene.planned_rois.iter().copied().any(covers)
            && density.is_some_and(|[x, y]| x > 1.01 && y > 1.01),
        json!({"reference_px":[mw,mh],"planned":scene.planned_rois,"patch":patch.map(|p|(p.rect_norm,p.width,p.height)),"density":density}),
    )?;
    let result = scene.session.commit_ai_remove(deep)?;
    let image = scene.preview()?;
    save_effect(out, "object-deep", &stamped, &image)?;
    removal(
        out,
        "object_deep",
        "智能选物与深度消除红苹果",
        &stamped,
        &image,
        APPLE_RECT,
    )?;
    let outside = changed(&stamped, &image, FIELD) - changed(&stamped, &image, APPLE_WITH_MARGIN);
    qa::record(
        out,
        "object_deep_protect",
        "主体及关联区保护覆盖误涂的脸部且保留玩偶和图章",
        mark(&raw, FACE) == 1
            && mark(&related, FACE) == -1
            && mark(&related, APPLE) == 1
            && outside == 0
            && result.repair_changed
            && result.repair_count == 2
            && result.ai_patch_count == 1,
        json!({"face_before":mark(&raw,FACE),"face_after":mark(&related,FACE),"outside_changed":outside,
               "patches":result.ai_patch_count,"repairs":result.repair_count}),
    )?;
    let exported = scene.export(out, "object-export-after")?;
    removal(
        out,
        "object_export",
        "导出 PNG 同样消除红苹果",
        &export_base,
        &exported,
        APPLE_RECT,
    )?;
    let untouched = changed(&export_base, &exported, [0, 0, 800, 1040]);
    qa::record(
        out,
        "object_export_protect",
        "导出保留主体及上方背景",
        untouched == 0,
        json!({"outside_changed":untouched,"roi_xyxy":[0,0,800,1040]}),
    )?;
    let status = scene.apply(Request::ClearAiPatches)?;
    let retained = scene.preview()?;
    let all = scene.apply(Request::ClearAllRepair)?;
    let reset = scene.preview()?;
    qa::record(
        out,
        "object_clear",
        "仅清空 AI 保留原图章，清空全部修复还原底图",
        status.repair_count == 1
            && status.ai_patch_count == 0
            && retained == stamped
            && stamped != *base
            && all.repair_count == 0
            && reset == *base,
        json!({"retained_stamp":retained==stamped,"after_clear_ai":status.repair_count,"after_clear_all":all.repair_count,"reset":reset==*base}),
    )
}

fn object(out: &Path) -> Result<()> {
    let mut scene = Scene::open("DSC07861.jpg")?;
    let base = scene.preview()?;
    base.save(out.join("object-original.png"))?;
    object_brush(out, &mut scene, &base)?;
    scene.session.analyze(false)?;
    let analyzed = scene.preview()?;
    edge_probe(out, &mut scene, &analyzed)?;
    object_smart(out, &mut scene, &analyzed)
}

fn erase_people(ids: &[usize]) -> Request {
    Request::ErasePassersby {
        candidate_ids: ids.to_vec(),
        dilate_px: 14,
        feather_px: Some(8),
    }
}

fn passerby_manual(out: &Path, scene: &mut Scene, base: &RgbaImage) -> Result<()> {
    // The brush is available before detection. Leave a small protected island of
    // dark shorts inside the brush, narrower than the 14 px expansion on each side.
    let add = Request::BrushMaskStroke {
        target: Target::Passerby,
        points: vec![uv([44, 500]), uv([49, 641])],
        radius: 0.045,
        add: true,
        candidate_ids: vec![],
        dilate_px: 14,
        subject_protect: Protect::None,
        outer_edge_optimize: true,
    };
    let protect = brush(Target::Passerby, [48, 606], 8, false, &[]);
    let selected = scene.execute(add.clone())?;
    let painted = overlay(&scene.execute(protect.clone())?)?;
    painted.save(out.join("passerby-manual-mask.png"))?;
    let inverse = overlay(&scene.execute(Request::InvertMask {
        target: Target::Passerby,
        candidate_ids: vec![],
        dilate_px: 14,
        subject_protect: Protect::None,
        outer_edge_optimize: true,
    })?)?;
    scene.execute(Request::ClearMask {
        target: Target::Passerby,
    })?;
    let empty = scene.execute(preview_mask(Target::Passerby, &[], 14, Protect::None))?;
    qa::record(
        out,
        "passerby_manual_mask",
        "识别前手绘路人选区、反选和清空",
        selected.has_mask
            && mark(&painted, ORANGE) == 1
            && mark(&painted, [48, 606]) == -1
            && mark(&inverse, ORANGE) == -1
            && mark(&inverse, HERO) == 1
            && !empty.has_mask
            && empty.overlay.is_none(),
        json!({"drawn":selected.has_mask,"inverted_target":mark(&inverse,ORANGE),"empty":!empty.has_mask}),
    )?;
    scene.execute(add)?;
    scene.execute(protect)?;
    scene.apply(erase_people(&[]))?;
    let image = scene.preview()?;
    save_effect(out, "passerby-manual", base, &image)?;
    removal(
        out,
        "passerby_manual_erase",
        "不经识别手绘祛除橙衣路人",
        base,
        &image,
        SHIRT_RECT,
    )?;
    let island = changed(base, &image, [45, 603, 51, 609]);
    let surrounding = changed(base, &image, [37, 617, 56, 628]);
    let far = changed(base, &image, [160, 0, 800, 1200]);
    qa::record(
        out,
        "passerby_manual_protect",
        "保护橡皮阻止边缘扩展侵入手涂保留区",
        island == 0 && surrounding > 100 && far == 0,
        json!({"island_changed":island,"adjacent_changed":surrounding,"outside_changed":far}),
    )?;
    scene.apply(Request::ClearAiPatches)?;
    Ok(())
}

fn passerby(out: &Path) -> Result<()> {
    let mut scene = Scene::open("DSC08001.jpg")?;
    let manual_base = scene.preview()?;
    manual_base.save(out.join("passerby-manual-before.png"))?;
    passerby_manual(out, &mut scene, &manual_base)?;
    scene.session.analyze(false)?;
    let base = scene.preview()?;
    base.save(out.join("passerby-original.png"))?;
    let detected = scene.execute(Request::DetectPassersby { dilate_px: 14 })?;
    let people = detected
        .candidates
        .as_deref()
        .context("missing detection result")?;
    let initial = overlay(&detected)?;
    initial.save(out.join("passerby-auto.png"))?;
    std::fs::write(
        out.join("passerby-candidates.json"),
        serde_json::to_vec_pretty(people)?,
    )?;
    // Match desktop hit-testing on the annotated orange shirt, not a model-assigned ID.
    let map = scene
        .worker
        .take_passerby_hit_map()
        .context("missing person hit map")?;
    let hit = |point| {
        let id = pm_sdk::PasserbyHitMap::pick(Some(&map), people, uv(point))?;
        people.iter().find(|candidate| candidate.id == id)
    };
    let target = hit(ORANGE);
    let main = hit(HERO);
    let auto: Vec<_> = people
        .iter()
        .filter(|p| p.is_passerby)
        .map(|p| p.id)
        .collect();
    qa::record(
        out,
        "passerby_detect",
        "识别橙衣路人并自动保护前景主角",
        detected.has_mask
            && target.is_some_and(|p| p.is_passerby)
            && main.is_some_and(|p| !p.is_passerby)
            && mark(&initial, ORANGE) == 1
            && mark(&initial, HERO) == -1,
        json!({"orange":target,"hero":main,"auto_selected":auto,"depth_used":detected.depth_used}),
    )?;
    let ids = [target.context("orange passerby not detected")?.id];
    let choice =
        overlay(&scene.execute(preview_mask(Target::Passerby, &ids, 14, Protect::None))?)?;
    let clear = scene.execute(preview_mask(Target::Passerby, &[], 14, Protect::None))?;
    let deselected = overlay(&clear)?;
    qa::record(
        out,
        "passerby_pick",
        "点选与取消点选只改变指定路人",
        !clear.has_mask
            && mark(&deselected, ORANGE) == -1
            && mark(&choice, ORANGE) == 1
            && mark(&choice, HERO) == -1
            && mark(&choice, NEIGHBOR) == -1,
        json!({"selected":ids,"orange":mark(&choice,ORANGE),"neighbor":mark(&choice,NEIGHBOR),
               "after_deselect":mark(&deselected,ORANGE)}),
    )?;
    let added = overlay(&scene.execute(brush(Target::Passerby, NEIGHBOR, 16, true, &ids))?)?;
    let protected = overlay(&scene.execute(brush(Target::Passerby, NEIGHBOR, 19, false, &ids))?)?;
    protected.save(out.join("passerby-picked.png"))?;
    qa::record(
        out,
        "passerby_brush",
        "路人添加画笔与保护画笔覆盖同一位置",
        mark(&added, NEIGHBOR) == 1
            && mark(&protected, NEIGHBOR) == -1
            && mark(&protected, ORANGE) == 1,
        json!({"neighbor":NEIGHBOR,"after_add":mark(&added,NEIGHBOR),"after_protect":mark(&protected,NEIGHBOR)}),
    )?;
    scene.execute(Request::ClearMask {
        target: Target::Passerby,
    })?;
    let unpainted =
        overlay(&scene.execute(preview_mask(Target::Passerby, &ids, 14, Protect::None))?)?;
    qa::record(
        out,
        "passerby_clear_brush",
        "清空路人手涂后保留识别结果",
        unpainted == choice,
        json!({"selection_restored":unpainted==choice}),
    )?;
    scene.execute(brush(Target::Passerby, NEIGHBOR, 16, true, &ids))?;
    scene.execute(brush(Target::Passerby, NEIGHBOR, 19, false, &ids))?;
    let result = scene.apply(erase_people(&ids))?;
    let image = scene.preview()?;
    save_effect(out, "passerby-result", &base, &image)?;
    removal(
        out,
        "passerby_erase",
        "祛除选中的橙衣路人",
        &base,
        &image,
        SHIRT_RECT,
    )?;
    let person = changed(&base, &image, [295, 270, 451, 619]);
    let neighbor = changed(&base, &image, [110, 503, 141, 541]);
    let far = changed(&base, &image, [160, 0, 800, 1200]);
    qa::record(
        out,
        "passerby_protect",
        "保护主角、未选黑衣路人与远处背景",
        person == 0 && neighbor == 0 && far == 0,
        json!({"hero_changed":person,"neighbor_changed":neighbor,"outside_changed":far}),
    )?;
    let undo = scene.history("undo")?;
    let original = scene.preview()?;
    let redo = scene.history("redo")?;
    let repeated = scene.preview()?;
    scene.apply(Request::ClearAiPatches)?;
    let cleared = scene.preview()?;
    qa::record(
        out,
        "passerby_history",
        "祛路人撤销、重做和清空逐像素还原",
        result.repair_changed
            && result.ai_patch_count == 1
            && original == base
            && repeated == image
            && image != base
            && cleared == base
            && undo["applied"] == true
            && redo["applied"] == true,
        json!({"undo":undo,"redo":redo,"restored":original==base,"repeated":repeated==image,"cleared":cleared==base}),
    )?;
    let scan = scene.execute(Request::DetectPassersby { dilate_px: 14 })?;
    let selected: Vec<_> = scan
        .candidates
        .as_deref()
        .context("missing rescan result")?
        .iter()
        .filter(|p| p.is_passerby)
        .map(|p| p.id)
        .collect();
    scene.apply(erase_people(&selected))?;
    let erased = scene.preview()?;
    save_effect(out, "passerby-all", &base, &erased)?;
    removal(
        out,
        "passerby_auto_erase",
        "按智能识别结果批量祛除左侧橙衣路人",
        &base,
        &erased,
        SHIRT_RECT,
    )?;
    // The right-hand bystander's black trousers provide an independent second anchor.
    let trousers = |img: &RgbaImage| {
        (590..651)
            .map(|y| (714..751).filter(|&x| img.get_pixel(x, y)[1] < 60).count())
            .sum::<usize>()
    };
    let before = trousers(&base);
    let after = trousers(&erased);
    let hero_delta = changed(&base, &erased, [322, 290, 429, 600]);
    qa::record(
        out,
        "passerby_auto_multiple",
        "批量祛除右侧黑裤路人并保留主角面部及上身",
        selected.len() >= 2 && before > 1500 && after * 5 < before && hero_delta == 0,
        json!({"selected":selected,"dark_before":before,"dark_after":after,"hero_changed":hero_delta}),
    )
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn ai_remove() -> Result<()> {
    qa::run("ai_remove", |out| {
        // Keep independent evidence for both panels if one model or fixture is unavailable.
        for (id, label, run) in [
            (
                "object_error",
                "去杂物未完成",
                object as fn(&Path) -> Result<()>,
            ),
            ("passerby_error", "祛路人未完成", passerby),
        ] {
            if let Err(error) = run(out) {
                eprintln!("{id}: {error:#}");
                qa::record(out, id, label, false, json!({"error":format!("{error:#}")}))?;
            }
        }
        Ok(())
    })
}
