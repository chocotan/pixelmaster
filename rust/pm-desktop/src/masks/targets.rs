use super::{
    adjustments, custom_record,
    edit::{limit_text, Edit},
    name,
    widgets::*,
    CustomMaskDocument, Geometry, Masks, Operation, PendingAiMaskKind, RasterMaskOrigin,
    SubjectSelection, Tool, AI_RECORDS, BACKGROUND, SEMANTICS,
};
use crate::{
    i18n::{is_en, tr, tr_str},
    render::LocalAiMaskRequest,
};
use egui::{vec2, Align2, FontId, Rect, TextureHandle, Ui, UiBuilder};
use pm_engine::project::PhotoEntry;
use pm_sdk::AnalysisSummary;

// Display order is independent of the SDK semantic channel order.
const PARTS: &[(usize, &str, &str)] = &[
    (0, "所有人", "整个人"),
    (2, "所有皮肤", "皮肤"),
    (12, "所有面部", "面部"),
    (3, "所有面部皮肤", "面部皮肤"),
    (13, "所有颈部", "颈部皮肤"),
    (4, "所有身体", "身体皮肤"),
    (6, "所有眉毛", "眉毛"),
    (7, "所有眼睛", "眼睛"),
    (15, "所有眼白", "眼白"),
    (16, "所有眼瞳", "眼瞳"),
    (10, "所有唇齿", "唇齿"),
    (8, "所有嘴唇", "嘴唇"),
    (9, "所有牙齿", "牙齿"),
    (14, "所有口腔", "口腔"),
    (5, "所有头发", "头发"),
    (1, "所有衣服", "衣服"),
];

const RANGES: [(&str, &str, f32, f32); 3] = [
    ("暗部", "暗部区域", 0., 0.32),
    ("中灰", "中灰区域", 0.25, 0.72),
    ("亮部", "亮部区域", 0.65, 1.),
];

const SCENE_PET_PILLS: [(pm_sdk::SceneClass, &str); 10] = [
    (pm_sdk::SceneClass::Vegetation, "植被"),
    (pm_sdk::SceneClass::Architecture, "建筑"),
    (pm_sdk::SceneClass::Water, "水体"),
    (pm_sdk::SceneClass::GroundFloor, "地面"),
    (pm_sdk::SceneClass::RoadPavement, "道路"),
    (pm_sdk::SceneClass::InteriorWall, "墙面"),
    (pm_sdk::SceneClass::Vehicle, "车辆"),
    (pm_sdk::SceneClass::FoodTabletop, "美食"),
    (pm_sdk::SceneClass::Cat, "猫"),
    (pm_sdk::SceneClass::Dog, "狗"),
];

pub(super) fn scene_class_short_zh(cls: pm_sdk::SceneClass) -> &'static str {
    match cls {
        pm_sdk::SceneClass::Sky => "天空",
        pm_sdk::SceneClass::Vegetation => "植被",
        pm_sdk::SceneClass::Architecture => "建筑",
        pm_sdk::SceneClass::Water => "水体",
        pm_sdk::SceneClass::GroundFloor => "地面",
        pm_sdk::SceneClass::RoadPavement => "道路",
        pm_sdk::SceneClass::InteriorWall => "墙面",
        pm_sdk::SceneClass::Vehicle => "车辆",
        pm_sdk::SceneClass::FoodTabletop => "美食",
        pm_sdk::SceneClass::Cat => "猫",
        pm_sdk::SceneClass::Dog => "狗",
        pm_sdk::SceneClass::Background => "背景",
    }
}

pub(super) fn raster_origin_label(origin: Option<RasterMaskOrigin>) -> &'static str {
    match origin {
        Some(RasterMaskOrigin::Subject) => "一键主体",
        Some(RasterMaskOrigin::Background) => "背景 (AI)",
        Some(RasterMaskOrigin::Sky) => "天空 (AI)",
        Some(RasterMaskOrigin::SceneClasses(_)) => "场景与宠物 (AI)",
        Some(RasterMaskOrigin::SmartObject) => "智能选区",
        None => "栅格蒙版",
    }
}

pub(super) fn title(photo: &PhotoEntry, record: usize) -> String {
    if record >= AI_RECORDS {
        return name(photo, record - AI_RECORDS).into();
    }
    semantic_title(record / SEMANTICS, record % SEMANTICS)
}

pub(super) fn semantic_title(mask: usize, semantic: usize) -> String {
    if mask == 1 {
        return "背景".into();
    }
    let part = PARTS.iter().find(|p| p.0 == semantic);
    if mask == 0 {
        part.map_or_else(|| format!("所有人 · 部位 {semantic}"), |p| p.1.into())
    } else {
        let label = part.map(|p| p.2).filter(|s| !s.is_empty());
        let person = mask - 1;
        match label {
            Some(label) => format!("人物 {person} · {label}"),
            None if semantic == 2 => format!("人物 {person} · 皮肤"),
            None => format!("人物 {person} · 部位 {semantic}"),
        }
    }
}

pub(super) fn semantic_geometry(record: usize) -> Geometry {
    // The background adjustment is record 17, but its custom component samples channel 11.
    Geometry::Semantic {
        mask: (record / SEMANTICS) as u8,
        semantic: if record == BACKGROUND {
            11
        } else {
            (record % SEMANTICS) as u8
        },
    }
}

pub(super) enum Analysis {
    Idle,
    Queued(bool),
    Running(pm_sdk::CancellationToken),
    Ready(AnalysisSummary, [Option<TextureHandle>; 4]),
    Failed(String),
}

impl Analysis {
    pub(super) fn available(&self, record: usize) -> bool {
        let Self::Ready(summary, _) = self else {
            return false;
        };
        match record / SEMANTICS {
            0 => summary.faces_count > 0 || summary.poses_count > 0,
            1 => record == BACKGROUND,
            mask => mask - 1 <= summary.faces_count.min(4) as usize,
        }
    }

    pub(super) fn request(&mut self) {
        if matches!(self, Self::Idle) {
            *self = Self::Queued(false);
        }
    }
}

fn find_raster_slot(
    photo: &PhotoEntry,
    active: &[usize],
    doc: &CustomMaskDocument,
    origin: RasterMaskOrigin,
    fallback_name: &str,
) -> Option<usize> {
    active.iter().copied().find(|&i| {
        doc.slots[i].components.iter().any(|c| {
            matches!(
                c.geometry,
                Geometry::Raster {
                    semantic_origin: Some(o),
                    ..
                } if o == origin
            )
        }) || name(photo, i) == fallback_name
    })
}

impl Masks {
    /// Install the current analysis's slot-ordered JPEGs once, never during painting.
    pub fn set_person_previews(&mut self, ctx: &egui::Context, previews: &[Option<Vec<u8>>; 4]) {
        let Analysis::Ready(_, textures) = &mut self.analysis else {
            return;
        };
        *textures = previews.each_ref().map(|preview| {
            let bytes = preview.as_deref()?;
            let mut reader = image::ImageReader::with_format(
                std::io::Cursor::new(bytes),
                image::ImageFormat::Jpeg,
            );
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(64);
            limits.max_image_height = Some(64);
            reader.limits(limits);
            let rgb = reader.decode().ok()?.into_rgb8();
            let size = [rgb.width() as usize, rgb.height() as usize];
            Some(ctx.load_texture(
                "mask-person",
                egui::ColorImage::from_rgb(size, &rgb),
                egui::TextureOptions::LINEAR,
            ))
        });
    }

    pub(super) fn ai_select_panel(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        doc: &mut CustomMaskDocument,
        free: bool,
        worker: &crate::render::Worker,
        edit: &mut Option<Edit>,
    ) -> bool {
        let palette = Palette::get(ui.ctx());
        let busy = self.ai_mask_busy() == Some(PendingAiMaskKind::SmartObject);

        let header = row(ui, 28.);
        label(ui, header, "AI 智能点选", 11., palette.secondary);
        self.overlay_button(ui, header);
        ui.add_space(6.);

        // Instruction & live selection status card.
        let mut changed = false;
        egui::Frame::NONE
            .inner_margin(10)
            .corner_radius(8)
            .fill(palette.inset)
            .stroke((1., palette.line))
            .show(ui, |ui| {
                hint(ui, "左键点选对象 · 右键 / Alt 点选排除 · 拖动框选目标");
                ui.add_space(8.);
                let status_row = row(ui, 20.);
                if busy {
                    ui.put(
                        Rect::from_center_size(
                            status_row.left_center() + vec2(7., 0.),
                            vec2(12., 12.),
                        ),
                        egui::Spinner::new().size(11.),
                    );
                    label(
                        ui,
                        status_row.with_min_x(status_row.left() + 18.),
                        "正在智能识别选区…",
                        11.,
                        palette.accent,
                    );
                } else if self.smart_select.plane_id.is_some() {
                    let pos_n = self.smart_select.points.iter().filter(|p| p.positive).count();
                    let neg_n = self.smart_select.points.len() - pos_n;
                    let pct = (self.smart_select.coverage * 100.0).clamp(0.0, 100.0);
                    let summary = if is_en() {
                        if self.smart_select.box_norm.is_some() {
                            format!("Box + {pos_n}+ / {neg_n}− pts · {pct:.1}% area")
                        } else {
                            format!("{pos_n}+ / {neg_n}− pts · {pct:.1}% area")
                        }
                    } else if self.smart_select.box_norm.is_some() {
                        format!("框选 + {pos_n} 正 / {neg_n} 负点 · 覆盖 {pct:.1}%")
                    } else {
                        format!("已选 {pos_n} 正 / {neg_n} 负点 · 覆盖 {pct:.1}%")
                    };
                    label(ui, status_row, &summary, 11., palette.text);
                } else if !free && self.smart_select.slot.is_none() {
                    label(ui, status_row, &limit_text(), 11., palette.warning);
                } else {
                    label(
                        ui,
                        status_row,
                        "在画布上点击或框选任意物体",
                        11.,
                        caption(palette),
                    );
                }

                ui.add_space(8.);
                let actions = row(ui, 28.);
                let has_prompts =
                    !self.smart_select.points.is_empty() || self.smart_select.box_norm.is_some();
                let has_any = has_prompts || self.smart_select.plane_id.is_some();

                let mut undo_ui = ui.new_child(UiBuilder::new().max_rect(cell(actions, 0, 2)));
                if !has_prompts || busy {
                    undo_ui.disable();
                }
                if button(
                    &mut undo_ui,
                    cell(actions, 0, 2),
                    "undo-2",
                    "撤销一点",
                    Button::Plain,
                )
                .on_hover_text(tr("撤销最近添加的点击或框选提示"))
                .clicked()
                {
                    if self.smart_select.points.pop().is_none() {
                        self.smart_select.box_norm = None;
                    }
                    if !self.smart_select.points.is_empty() || self.smart_select.box_norm.is_some()
                    {
                        self.request_ai_mask(
                            photo,
                            worker,
                            PendingAiMaskKind::SmartObject,
                            LocalAiMaskRequest::SmartObject {
                                points: self.smart_select.points.clone(),
                                box_norm: self.smart_select.box_norm,
                            },
                        );
                    } else if let Some(slot) = self.smart_select.slot.take() {
                        self.smart_select.reset_all();
                        *edit = Some(Edit::Remove(custom_record(slot)));
                    } else {
                        self.smart_select.clear_prompts();
                    }
                }

                let mut reset_ui = ui.new_child(UiBuilder::new().max_rect(cell(actions, 1, 2)));
                if !has_any || busy {
                    reset_ui.disable();
                }
                if button(
                    &mut reset_ui,
                    cell(actions, 1, 2),
                    "rotate-ccw",
                    "重置选区",
                    Button::Plain,
                )
                .on_hover_text(tr("清空当前 AI 选区点位与蒙版"))
                .clicked()
                {
                    let slot = self.smart_select.slot.take();
                    self.smart_select.reset_all();
                    if let Some(slot) = slot {
                        *edit = Some(Edit::Remove(custom_record(slot)));
                    }
                }

                ui.add_space(8.);
                line(ui);
                ui.add_space(6.);

                let mut mask_param_changed = false;
                if crate::adjust::switch(ui, "反相蒙版", &mut self.smart_select.invert, None) {
                    mask_param_changed = true;
                }
                ui.add_space(6.);
                if percent(ui, "羽化", &mut self.smart_select.feather, 0., 0.) {
                    mask_param_changed = true;
                }
                ui.add_space(4.);
                if percent(ui, "密度", &mut self.smart_select.density, 1., 100.) {
                    mask_param_changed = true;
                }

                if mask_param_changed {
                    if let Some(slot) = self.smart_select.slot {
                        doc.slots[slot].invert = self.smart_select.invert;
                        for comp in &mut doc.slots[slot].components {
                            if let Geometry::Raster {
                                feather,
                                density,
                                semantic_origin: Some(RasterMaskOrigin::SmartObject),
                                ..
                            } = &mut comp.geometry
                            {
                                *feather = self.smart_select.feather;
                                *density = self.smart_select.density;
                            }
                        }
                        *edit = Some(Edit::Save(slot));
                        changed = true;
                    }
                }

                if let Some(slot) = self.smart_select.slot {
                    ui.add_space(8.);
                    let refine_row = row(ui, 27.);
                    if button(
                        ui,
                        cell(refine_row, 0, 3),
                        "brush",
                        "+ 画笔补充",
                        Button::Plain,
                    )
                    .on_hover_text(tr("使用画笔继续补充当前 AI 选区"))
                    .clicked()
                    {
                        *edit = Some(Edit::RefineSlot {
                            slot,
                            operation: Operation::Add,
                            tool: Tool::Brush,
                        });
                    }
                    if button(
                        ui,
                        cell(refine_row, 1, 3),
                        "eraser",
                        "- 画笔擦除",
                        Button::Plain,
                    )
                    .on_hover_text(tr("使用画笔擦除当前 AI 选区溢出边缘"))
                    .clicked()
                    {
                        *edit = Some(Edit::RefineSlot {
                            slot,
                            operation: Operation::Subtract,
                            tool: Tool::Brush,
                        });
                    }
                    let mut new_ui =
                        ui.new_child(UiBuilder::new().max_rect(cell(refine_row, 2, 3)));
                    if !free || busy {
                        new_ui.disable();
                    }
                    if button(
                        &mut new_ui,
                        cell(refine_row, 2, 3),
                        "plus",
                        "新建选区",
                        Button::New,
                    )
                    .on_hover_text(tr("保留当前选区并创建新的 AI 选区图层"))
                    .on_disabled_hover_text(limit_text())
                    .clicked()
                    {
                        self.smart_select.reset_all();
                    }
                }
            });
        changed
    }

    pub(super) fn subjects_panel(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        active: &[usize],
        doc: &CustomMaskDocument,
        free: bool,
        worker: &crate::render::Worker,
        edit: &mut Option<Edit>,
    ) {
        self.analysis_status(ui, false);
        ui.add_space(6.);
        let palette = Palette::get(ui.ctx());
        let header = row(ui, 28.);
        label(ui, header, "通用主体与场景", 11., palette.secondary);
        self.overlay_button(ui, header);
        ui.add_space(6.);

        let busy_kind = self.ai_mask_busy();
        let subject_slot = find_raster_slot(photo, active, doc, RasterMaskOrigin::Subject, "一键主体");
        let bg_slot = find_raster_slot(photo, active, doc, RasterMaskOrigin::Background, "背景 (AI)");
        let sky_slot = find_raster_slot(photo, active, doc, RasterMaskOrigin::Sky, "天空 (AI)");

        // Row 1: Universal AI Subject / Smart Background / Guided-Filter AI Sky.
        let r1 = row(ui, 34.);
        let cards: [(&str, &str, &str, Option<usize>, PendingAiMaskKind, LocalAiMaskRequest); 3] = [
            (
                "sparkles",
                "一键主体",
                "自动识别主体（人像、宠物、静物、商品与建筑通用）",
                subject_slot,
                PendingAiMaskKind::Subject,
                LocalAiMaskRequest::Subject,
            ),
            (
                "image",
                if is_en() { "Background" } else { "背景 (AI)" },
                "智能识别主体外背景（非人像照片自动按 1 − 主体生成）",
                bg_slot,
                PendingAiMaskKind::Background,
                LocalAiMaskRequest::Background,
            ),
            (
                "sun-medium",
                "天空 (AI)",
                "智能识别天空并沿树梢、建筑与发丝引导滤波精修",
                sky_slot,
                PendingAiMaskKind::Sky,
                LocalAiMaskRequest::Sky,
            ),
        ];

        for (idx, (glyph, text, tip, existing, kind, req)) in cards.into_iter().enumerate() {
            let rect = cell(r1, idx, 3);
            let mut child = ui.new_child(UiBuilder::new().max_rect(rect));
            let disabled = busy_kind.is_some() || (!free && existing.is_none());
            if disabled {
                child.disable();
            }
            let selected = existing.is_some()
                && self.subject_sel == SubjectSelection::Slot(existing.unwrap());
            let style = if selected {
                Button::Selected
            } else {
                Button::Layer
            };
            let resp = button(&mut child, rect, glyph, text, style)
                .on_hover_text(tr(tip))
                .on_disabled_hover_text(if busy_kind.is_some() {
                    tr("正在计算 AI 蒙版，请稍候").into()
                } else {
                    limit_text()
                });
            if existing.is_some_and(|i| adjustments::has_adjustments(photo, custom_record(i))) {
                ui.painter().circle_filled(
                    rect.right_top() + vec2(-5., 5.),
                    2.2,
                    palette.accent,
                );
            }
            if resp.hovered() && self.can_preview_hover(ui) {
                if let Some(i) = existing {
                    self.preview = Some(custom_record(i));
                }
            }
            if resp.clicked() {
                self.subject_note = None;
                if let Some(i) = existing {
                    self.subject_sel = SubjectSelection::Slot(i);
                    self.selected = Some(i);
                    self.refresh_overlay_state(photo);
                } else {
                    self.request_ai_mask(photo, worker, kind, req);
                }
            }
        }

        // Row 2: Luminance range shortcuts (Shadows / Midtones / Highlights).
        ui.add_space(4.);
        let r2 = row(ui, 28.);
        for (idx, (short_label, slot_name, lower, upper)) in RANGES.into_iter().enumerate() {
            let existing = active.iter().copied().find(|&i| name(photo, i) == slot_name);
            let rect = cell(r2, idx, 3);
            let mut child = ui.new_child(UiBuilder::new().max_rect(rect));
            if !free && existing.is_none() {
                child.disable();
            }
            let selected = existing.is_some()
                && self.subject_sel == SubjectSelection::Slot(existing.unwrap());
            let style = if selected {
                Button::Selected
            } else {
                Button::Layer
            };
            let resp = button(&mut child, rect, "", short_label, style)
                .on_hover_text(tr(slot_name))
                .on_disabled_hover_text(limit_text());
            if existing.is_some_and(|i| adjustments::has_adjustments(photo, custom_record(i))) {
                ui.painter().circle_filled(
                    rect.right_top() + vec2(-5., 5.),
                    2.2,
                    palette.accent,
                );
            }
            if resp.hovered() && self.can_preview_hover(ui) {
                self.preview = existing.map(custom_record);
            }
            if resp.clicked() {
                self.subject_note = None;
                self.tool = Tool::None;
                if let Some(i) = existing {
                    self.subject_sel = SubjectSelection::Slot(i);
                    self.selected = Some(i);
                    self.refresh_overlay_state(photo);
                } else {
                    *edit = Some(Edit::Region(
                        slot_name,
                        Geometry::LuminanceRange {
                            lower,
                            upper,
                            feather: 0.35,
                            density: 1.,
                        },
                    ));
                }
            }
        }

        if let Some(kind) = busy_kind {
            ui.add_space(6.);
            let status_row = row(ui, 22.);
            ui.put(
                Rect::from_center_size(
                    status_row.left_center() + vec2(7., 0.),
                    vec2(12., 12.),
                ),
                egui::Spinner::new().size(11.),
            );
            let msg = match kind {
                PendingAiMaskKind::Subject => "正在计算一键主体蒙版…",
                PendingAiMaskKind::Background => "正在计算背景 (AI) 蒙版…",
                PendingAiMaskKind::Sky => "正在计算天空 (AI) 蒙版…",
                PendingAiMaskKind::SmartObject => "正在计算 AI 选区蒙版…",
                PendingAiMaskKind::ScenePet(_) => "正在计算场景与宠物蒙版…",
            };
            label(
                ui,
                status_row.with_min_x(status_row.left() + 18.),
                msg,
                11.,
                palette.accent,
            );
        } else if let Some(note) = &self.subject_note {
            ui.add_space(6.);
            hint(ui, note);
        }

        // Scene & Pet AI semantic quick masks (12-class lightweight scene_pet_seg.onnx + Guided Filter).
        ui.add_space(8.);
        let sp_hdr = row(ui, 18.);
        label(ui, sp_hdr, "场景与宠物 (AI)", 10.5, palette.secondary);
        ui.add_space(4.);
        let mut sp_row = row(ui, 24.);
        let mut sp_x = sp_row.left();
        for &(cls, short_zh) in &SCENE_PET_PILLS {
            let slot_name = format!("{short_zh} (AI)");
            let existing = active.iter().copied().find(|&i| name(photo, i) == slot_name);
            let width = button_text(ui, short_zh).size().x + 18.;
            if sp_x + width > sp_row.right() {
                ui.add_space(4.);
                sp_row = row(ui, 24.);
                sp_x = sp_row.left();
            }
            let rect = sp_row.with_min_x(sp_x).with_max_x(sp_x + width);
            let mut child = ui.new_child(UiBuilder::new().max_rect(rect));
            let disabled = busy_kind.is_some() || (!free && existing.is_none());
            if disabled {
                child.disable();
            }
            let selected = existing.is_some()
                && self.subject_sel == SubjectSelection::Slot(existing.unwrap());
            let style = if selected {
                Button::Selected
            } else {
                Button::Layer
            };
            let resp = button(&mut child, rect, "", short_zh, style)
                .on_hover_text(tr_str(&slot_name).into_owned())
                .on_disabled_hover_text(if busy_kind.is_some() {
                    tr("正在计算 AI 蒙版，请稍候").into()
                } else {
                    limit_text()
                });
            if existing.is_some_and(|i| adjustments::has_adjustments(photo, custom_record(i))) {
                ui.painter().circle_filled(
                    rect.right_top() + vec2(-5., 5.),
                    2.2,
                    palette.accent,
                );
            }
            if resp.hovered() && self.can_preview_hover(ui) {
                if let Some(i) = existing {
                    self.preview = Some(custom_record(i));
                }
            }
            if resp.clicked() {
                self.subject_note = None;
                if let Some(i) = existing {
                    self.subject_sel = SubjectSelection::Slot(i);
                    self.selected = Some(i);
                    self.refresh_overlay_state(photo);
                } else {
                    self.request_ai_mask(
                        photo,
                        worker,
                        PendingAiMaskKind::ScenePet(cls),
                        LocalAiMaskRequest::ScenePet { classes: vec![cls] },
                    );
                }
            }
            sp_x += width + 4.;
        }

        // Person section: circular avatars (`所有人` / `人物 1..4`) + 16 semantic parts when persons detected.
        let person_summary = match &self.analysis {
            Analysis::Ready(summary, _)
                if summary.faces_count > 0 || summary.poses_count > 0 =>
            {
                Some(summary.faces_count.min(4) as usize)
            }
            _ => None,
        };

        if let Some(count) = person_summary {
            ui.add_space(10.);
            line(ui);
            ui.add_space(8.);
            let p_header = row(ui, 20.);
            label(ui, p_header, "人物与部位", 11., palette.secondary);
            ui.add_space(6.);

            let portraits: [Option<egui::TextureId>; 4] =
                std::array::from_fn(|i| self.person_preview(i));
            let people = row(ui, 56.);
            let semantic = self.person_record % SEMANTICS;
            let active_person_mask = match self.subject_sel {
                SubjectSelection::Semantic(r) if r != BACKGROUND => Some(r / SEMANTICS),
                _ => None,
            };
            for person in 0..=count {
                let mask = if person == 0 { 0 } else { person + 1 };
                let r = cell(people, person, count + 1);
                let portrait = person.checked_sub(1).and_then(|i| portraits[i]);
                let resp = person_button(ui, r, person, portrait, active_person_mask == Some(mask));
                self.semantic_action(ui, resp, mask * SEMANTICS + semantic, photo);
            }
            ui.add_space(8.);
            let mask = self.person_record / SEMANTICS;
            let mut r = row(ui, 26.);
            let mut x = r.left();
            for &(id, all, single) in PARTS {
                let text = if mask == 0 { all } else { single };
                if text.is_empty() {
                    continue;
                }
                let width = button_text(ui, text).size().x + 20.;
                if x + width > r.right() {
                    ui.add_space(4.);
                    r = row(ui, 26.);
                    x = r.left();
                }
                let record = mask * SEMANTICS + id;
                let rect = r.with_min_x(x).with_max_x(x + width);
                self.semantic_button(ui, rect, text, record, photo);
                x += width + 4.;
            }
        } else if matches!(&self.analysis, Analysis::Ready(..)) {
            ui.add_space(8.);
            hint(
                ui,
                "未检测到人物 · 可直接使用上方「一键主体」「背景 (AI)」「天空 (AI)」或切换「AI 选区」点选任意物体",
            );
        }

        // Refinement bar for whichever mask is currently active under Subjects.
        match self.subject_sel {
            SubjectSelection::Semantic(record) => {
                self.ai_refine_bar(ui, record, free, edit);
            }
            SubjectSelection::Slot(slot) => {
                self.slot_refine_bar(ui, slot, &doc.slots[slot], edit);
            }
        }
    }

    pub(super) fn semantic_tool(&mut self, ui: &mut Ui) -> Option<Geometry> {
        const TARGETS: [&str; 6] = ["所有人", "背景", "人物 1", "人物 2", "人物 3", "人物 4"];
        self.analysis_status(ui, true);
        ui.add_space(6.);
        let r = row(ui, 28.);
        let mut target = ui.new_child(UiBuilder::new().max_rect(cell(r, 0, 2)));
        target.spacing_mut().interact_size.y = r.height();
        egui::ComboBox::from_id_salt("语义目标")
            .width(target.available_width())
            .show_index(&mut target, &mut self.semantic_mask, TARGETS.len(), |i| {
                tr(TARGETS[i])
            })
            .on_hover_text(tr("语义目标"));
        let background = self.semantic_mask == 1;
        let mut part = ui.new_child(UiBuilder::new().max_rect(cell(r, 1, 2)));
        part.spacing_mut().interact_size.y = r.height();
        if background {
            part.disable();
        }
        let selected = PARTS
            .iter()
            .find(|p| p.0 == self.semantic_part)
            .map_or("", |p| p.1);
        egui::ComboBox::from_id_salt("语义区域")
            .width(part.available_width())
            .selected_text(tr(if background { "整体背景" } else { selected }))
            .show_ui(&mut part, |ui| {
                for &(id, label, _) in PARTS {
                    ui.selectable_value(&mut self.semantic_part, id, tr(label));
                }
            })
            .response
            .on_hover_text(tr("语义区域"));
        let record = if background {
            BACKGROUND
        } else {
            self.semantic_mask * SEMANTICS + self.semantic_part
        };
        ui.add_space(6.);
        let r = row(ui, 28.);
        let mut add = ui.new_child(UiBuilder::new().max_rect(r));
        if !self.analysis.available(record) {
            add.disable();
        }
        button(&mut add, r, "sparkles", "叠加 AI 语义组件", Button::Solid)
            .on_disabled_hover_text(tr("所选目标暂无可用的语义蒙版"))
            .clicked()
            .then(|| semantic_geometry(record))
    }

    fn analysis_status(&mut self, ui: &mut Ui, show_people_count: bool) {
        self.analysis.request();
        let r = row(ui, 28.);
        let palette = Palette::get(ui.ctx());
        let status = r.with_max_x(r.right() - 78.);
        let retry = match &self.analysis {
            Analysis::Ready(summary, _) => {
                let text = match summary.faces_count {
                    0 if show_people_count => tr("未识别到人脸").into(),
                    0 => tr("通用主体与场景蒙版已就绪").into(),
                    n @ 1..=4 => {
                        if is_en() {
                            format!("{n} person(s) detected")
                        } else {
                            format!("已识别 {n} 位人物")
                        }
                    }
                    n => {
                        if is_en() {
                            format!("{n} people detected (top 4)")
                        } else {
                            format!("已识别 {n} 位人物，显示前 4 位")
                        }
                    }
                };
                label(ui, status, &text, 11., palette.secondary);
                "重识别"
            }
            Analysis::Failed(message) => {
                let is_vram = message.contains("physical free")
                    || message.contains("DegradeToCpu")
                    || message.to_ascii_lowercase().contains("out of memory");
                let summary = if is_vram {
                    "显存不足，识别未完成"
                } else {
                    "人物与背景识别失败"
                };
                label(ui, status, summary, 11., ui.visuals().error_fg_color);
                let tip = if is_vram {
                    let base = crate::i18n::tr(
                        "当前可用 GPU 显存低于安全预留水位，请关闭其他占用显存的程序后点击「重试」",
                    );
                    if message.is_empty() {
                        base.to_owned()
                    } else {
                        format!("{base}\n{message}")
                    }
                } else {
                    message.clone()
                };
                if !tip.is_empty() {
                    ui.interact(status, ui.id().with("analysis-error"), egui::Sense::hover())
                        .on_hover_text(tip);
                }
                "重试"
            }
            _ => {
                label(ui, r, "正在识别人物与场景…", 11., palette.secondary);
                return;
            }
        };
        if button(ui, end(r, 72.), "refresh-cw", retry, Button::New).clicked() {
            self.analysis = Analysis::Queued(true);
        }
    }

    /// 1-click pro refinement bar on any active AI semantic mask:
    /// converts the AI mask into an editable Custom Mask slot while preserving all adjustments!
    fn ai_refine_bar(&mut self, ui: &mut Ui, record: usize, free: bool, edit: &mut Option<Edit>) {
        if !self.analysis.available(record) {
            return;
        }
        ui.add_space(8.);
        let r = row(ui, 27.);
        let mut child = ui.new_child(UiBuilder::new().max_rect(r));
        if !free {
            child.disable();
        }
        for (idx, (glyph, text, tip, op, tool, invert)) in [
            (
                "brush",
                "+ 画笔补充",
                "转为组合蒙版并用画笔补充选区",
                Operation::Add,
                Tool::Brush,
                false,
            ),
            (
                "eraser",
                "- 画笔擦除",
                "转为组合蒙版并用画笔擦除溢出边缘",
                Operation::Subtract,
                Tool::Brush,
                false,
            ),
            (
                "contrast",
                "反相蒙版",
                "反相当前 AI 蒙版范围",
                Operation::Add,
                Tool::None,
                true,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if button(&mut child, cell(r, idx, 3), glyph, text, Button::Plain)
                .on_hover_text(tr(tip))
                .on_disabled_hover_text(limit_text())
                .clicked()
            {
                *edit = Some(Edit::ConvertAndEdit {
                    record,
                    operation: op,
                    tool,
                    invert,
                });
            }
        }
    }

    /// Direct refinement bar for a Raster / Range slot active inside Subjects tab.
    fn slot_refine_bar(
        &mut self,
        ui: &mut Ui,
        slot: usize,
        layer: &super::CustomMaskSlot,
        edit: &mut Option<Edit>,
    ) {
        ui.add_space(8.);
        let r = row(ui, 27.);
        if button(ui, cell(r, 0, 3), "brush", "+ 画笔补充", Button::Plain)
            .on_hover_text(tr("用画笔补充当前蒙版选区"))
            .clicked()
        {
            *edit = Some(Edit::RefineSlot {
                slot,
                operation: Operation::Add,
                tool: Tool::Brush,
            });
        }
        if button(ui, cell(r, 1, 3), "eraser", "- 画笔擦除", Button::Plain)
            .on_hover_text(tr("用画笔擦除当前蒙版溢出边缘"))
            .clicked()
        {
            *edit = Some(Edit::RefineSlot {
                slot,
                operation: Operation::Subtract,
                tool: Tool::Brush,
            });
        }
        let invert_label = if layer.invert { "取消反相" } else { "反相蒙版" };
        let invert_style = if layer.invert {
            Button::Selected
        } else {
            Button::Plain
        };
        if button(ui, cell(r, 2, 3), "contrast", invert_label, invert_style)
            .on_hover_text(tr("反相当前蒙版范围"))
            .clicked()
        {
            *edit = Some(Edit::ToggleSlotInvert(slot));
        }
    }

    fn semantic_button(
        &mut self,
        ui: &mut Ui,
        r: Rect,
        text: &str,
        record: usize,
        photo: &PhotoEntry,
    ) {
        let style = if self.active_record() == Some(record) {
            Button::Selected
        } else {
            Button::Layer
        };
        let resp = button(ui, r, "", text, style);
        self.semantic_action(ui, resp, record, photo);
    }

    fn semantic_action(
        &mut self,
        ui: &Ui,
        resp: egui::Response,
        record: usize,
        photo: &PhotoEntry,
    ) {
        if adjustments::has_adjustments(photo, record) {
            ui.painter().circle_filled(
                resp.rect.right_top() + vec2(-5., 5.),
                2.2,
                Palette::get(ui.ctx()).accent,
            );
        }
        let hovered = resp.hovered() && self.can_preview_hover(ui);
        if resp.clicked() {
            self.select_record(record);
        }
        if hovered {
            self.preview = Some(record);
        }
    }
}

fn person_button(
    ui: &mut Ui,
    r: Rect,
    person: usize,
    portrait: Option<egui::TextureId>,
    selected: bool,
) -> egui::Response {
    let palette = Palette::get(ui.ctx());
    let text = if person == 0 {
        tr("所有人").into()
    } else if is_en() {
        format!("Person {person}")
    } else {
        format!("人物 {person}")
    };
    let style = if selected {
        Button::Selected
    } else {
        Button::Layer
    };
    let resp = button(ui, r, "", "", style);
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), &text)
    });
    let color = if selected {
        palette.accent
    } else if resp.hovered() || resp.has_focus() {
        palette.text
    } else {
        palette.secondary
    };
    let center = r.center_top() + vec2(0., 20.);
    let avatar = Rect::from_center_size(center, vec2(28., 28.));
    if let Some(id) = portrait {
        egui::Image::new((id, avatar.size()))
            .corner_radius(14)
            .paint_at(ui, avatar);
    } else {
        ui.painter().circle_filled(center, 14., palette.panel);
        let offsets: &[f32] = if person == 0 { &[-5., 5.] } else { &[0.] };
        for &x in offsets {
            ui.painter()
                .circle_stroke(center + vec2(x, -3.), 2.5, (1.4, color));
            let shoulders = Rect::from_center_size(center + vec2(x, 4.), vec2(8., 5.));
            ui.painter().rect_filled(shoulders, 2, color);
        }
    }
    ui.painter().circle_stroke(
        center,
        14.,
        (
            1.,
            if selected {
                palette.accent
            } else {
                palette.strong
            },
        ),
    );
    ui.painter().text(
        r.center_bottom() - vec2(0., 12.),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(10.),
        color,
    );
    resp
}
