use super::{
    adjustments, custom_record,
    edit::{limit_text, Edit},
    name,
    widgets::*,
    Geometry, Masks, Operation, Tool, AI_RECORDS, BACKGROUND, SEMANTICS,
};
use crate::i18n::{is_en, tr};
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

const RANGES: [(&str, f32, f32); 3] = [
    ("暗部区域", 0., 0.32),
    ("中灰区域", 0.25, 0.72),
    ("亮部区域", 0.65, 1.),
];

pub(super) fn is_range(title: &str) -> bool {
    RANGES.iter().any(|&(label, _, _)| label == title)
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
            0 => true,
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
                    0 => tr("背景与区域蒙版已就绪").into(),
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
                label(
                    ui,
                    status,
                    "人物与背景识别失败",
                    11.,
                    ui.visuals().error_fg_color,
                );
                if !message.is_empty() {
                    ui.interact(status, ui.id().with("analysis-error"), egui::Sense::hover())
                        .on_hover_text(message.as_str());
                }
                "重试"
            }
            _ => {
                label(ui, r, "正在识别人物与背景…", 11., palette.secondary);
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

    pub(super) fn people(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        free: bool,
        edit: &mut Option<Edit>,
    ) {
        self.analysis_status(ui, true);
        let Analysis::Ready(summary, _) = &self.analysis else {
            return;
        };
        let count = summary.faces_count.min(4) as usize;
        let portraits: [Option<egui::TextureId>; 4] =
            std::array::from_fn(|i| self.person_preview(i));
        ui.add_space(6.);
        let people = row(ui, 56.);
        let semantic = self.subject % SEMANTICS;
        for person in 0..=count {
            let mask = if person == 0 { 0 } else { person + 1 };
            let r = cell(people, person, count + 1);
            let portrait = person.checked_sub(1).and_then(|i| portraits[i]);
            let resp = person_button(ui, r, person, portrait, self.subject / SEMANTICS == mask);
            self.semantic_action(ui, resp, mask * SEMANTICS + semantic, photo);
        }
        ui.add_space(8.);
        if !self.analysis.available(self.subject) {
            let person_idx = self.subject / SEMANTICS - 1;
            hint(
                ui,
                &if is_en() {
                    format!("Person {person_idx} not detected")
                } else {
                    format!("当前未识别到人物 {person_idx}")
                },
            );
            return;
        }
        let header = row(ui, 28.);
        label(
            ui,
            header,
            "选择部位",
            11.,
            Palette::get(ui.ctx()).secondary,
        );
        self.overlay_button(ui, header);
        ui.add_space(6.);
        let mask = self.subject / SEMANTICS;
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
        self.ai_refine_bar(ui, self.subject, free, edit);
    }

    pub(super) fn regions(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        active: &[usize],
        free: bool,
        edit: &mut Option<Edit>,
    ) {
        self.analysis_status(ui, false);
        ui.add_space(6.);
        let header = row(ui, 28.);
        label(
            ui,
            header,
            "选择区域",
            11.,
            Palette::get(ui.ctx()).secondary,
        );
        self.overlay_button(ui, header);
        ui.add_space(6.);
        let r1 = row(ui, 34.);
        let bg = cell(r1, 0, 2);
        let mut bg_child = ui.new_child(UiBuilder::new().max_rect(bg));
        if !self.analysis.available(BACKGROUND) {
            bg_child.disable();
        }
        self.semantic_button(&mut bg_child, bg, "背景 (AI)", BACKGROUND, photo);

        let sky_rect = cell(r1, 1, 2);
        let existing_sky = active.iter().copied().find(|&i| name(photo, i) == "天空区域");
        let mut sky_child = ui.new_child(UiBuilder::new().max_rect(sky_rect));
        if !free && existing_sky.is_none() {
            sky_child.disable();
        }
        let sky_resp = button(
            &mut sky_child,
            sky_rect,
            "sparkles",
            "天空区域",
            if existing_sky.is_some() && existing_sky == self.selected {
                Button::Selected
            } else {
                Button::Layer
            },
        )
        .on_hover_text(tr("一键创建可调节地平线渐变的天空蒙版（含人像时自动避开人物）"))
        .on_disabled_hover_text(limit_text());
        if existing_sky.is_some_and(|i| adjustments::has_adjustments(photo, custom_record(i))) {
            ui.painter().circle_filled(
                sky_rect.right_top() + vec2(-5., 5.),
                2.2,
                Palette::get(ui.ctx()).accent,
            );
        }
        if sky_resp.hovered() && self.can_preview_hover(ui) {
            self.preview = existing_sky.map(custom_record);
        }
        if sky_resp.clicked() {
            if let Some(i) = existing_sky {
                self.select_record(custom_record(i));
            } else {
                let exclude_people = matches!(
                    &self.analysis,
                    Analysis::Ready(s, _) if s.faces_count > 0 || s.poses_count > 0
                );
                *edit = Some(Edit::Sky { exclude_people });
            }
        }

        ui.add_space(4.);
        let r2 = row(ui, 34.);
        for (idx, (title, lower, upper)) in RANGES.into_iter().enumerate() {
            let existing = active.iter().copied().find(|&i| name(photo, i) == title);
            let rect = cell(r2, idx, 3);
            let mut child = ui.new_child(UiBuilder::new().max_rect(rect));
            if !free && existing.is_none() {
                child.disable();
            }
            let style = if existing.is_some() && existing == self.range {
                Button::Selected
            } else {
                Button::Layer
            };
            let resp = button(&mut child, rect, "", title, style);
            if existing.is_some_and(|i| adjustments::has_adjustments(photo, custom_record(i))) {
                ui.painter().circle_filled(
                    rect.right_top() + vec2(-5., 5.),
                    2.2,
                    Palette::get(ui.ctx()).accent,
                );
            }
            let hovered = resp.hovered() && self.can_preview_hover(ui);
            if resp.clicked() {
                self.tool = Tool::None;
                if let Some(i) = existing {
                    self.range = Some(i);
                    self.select(Some(i));
                } else {
                    *edit = Some(Edit::Region(
                        title,
                        Geometry::LuminanceRange {
                            lower,
                            upper,
                            feather: 0.35,
                            density: 1.,
                        },
                    ));
                }
            }
            if hovered {
                self.preview = existing.map(custom_record);
            }
        }
        if self.range.is_none() {
            self.ai_refine_bar(ui, BACKGROUND, free, edit);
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
