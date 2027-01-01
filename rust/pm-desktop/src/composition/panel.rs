use super::{Action, Auto, Composition, Guide};
use crate::{
    adjust::slider,
    layout::INSET,
    library::widgets::{icon, target, text, truncate, Palette},
    style,
    widgets::{button, line, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui, UiBuilder};
use pm_engine::crop::{CropAspect, CropRect, CropSettings};

#[derive(Clone, PartialEq)]
struct Draft {
    crop: CropSettings,
    unrotated: CropRect,
    custom_subcrop: bool,
    lens: [f32; 3],
    guided_lines: Vec<pm_engine::auto_geometry::GuidedLine>,
}

pub(super) struct PanelState {
    open: [bool; 4],
    ratio: [String; 2],
    history: Vec<Draft>,
    cursor: usize,
    dragging: bool,
    pub(super) geometry_dragging: bool,
    pub(super) editing_ratio: bool,
}

impl Default for PanelState {
    fn default() -> Self {
        Self {
            open: [true, true, true, false],
            ratio: Default::default(),
            history: Vec::new(),
            cursor: 0,
            dragging: false,
            geometry_dragging: false,
            editing_ratio: false,
        }
    }
}

const fn custom(width: f64, height: f64) -> CropAspect {
    CropAspect::Custom { width, height }
}

const ASPECTS: [(&str, CropAspect); 12] = [
    ("原图", CropAspect::Original),
    ("自由", CropAspect::Free),
    ("1:1", CropAspect::Square),
    ("2:3", custom(2., 3.)),
    ("3:2", CropAspect::ThreeTwo),
    ("3:4", custom(3., 4.)),
    ("4:3", CropAspect::FourThree),
    ("4:5", CropAspect::FourFive),
    ("5:7", CropAspect::FiveSeven),
    ("9:16", custom(9., 16.)),
    ("16:9", CropAspect::SixteenNine),
    ("16:10", CropAspect::SixteenTen),
];

const PRINTS: [(&str, CropAspect); 6] = [
    ("1寸证件照 (25×35mm)", custom(25., 35.)),
    ("小2寸证件照 (33×48mm)", custom(33., 48.)),
    ("2寸证件照 (35×49mm)", custom(35., 49.)),
    ("5寸冲印 (3.5×5)", custom(3.5, 5.)),
    ("6寸冲印 (4×6)", custom(4., 6.)),
    ("7寸冲印 (5×7)", custom(5., 7.)),
];

fn row(ui: &mut Ui, height: f32) -> Rect {
    ui.allocate_space(vec2(ui.available_width(), height)).1
}

fn cells<const N: usize>(r: Rect, gap: f32) -> [Rect; N] {
    let step = (r.width() + gap) / N as f32;
    std::array::from_fn(|i| {
        r.with_min_x(r.left() + (i as f32 * step).round())
            .with_max_x(r.left() + ((i + 1) as f32 * step).round() - gap)
    })
}

fn choice(ui: &mut Ui, r: Rect, icon: &str, label: &str, hint: &str, active: bool) -> bool {
    let resp = if icon.is_empty() {
        let p = Palette::get(ui.ctx());
        let resp = p.option_pill(ui, r, label, active, true);
        if hint.is_empty() {
            resp
        } else {
            resp.on_hover_text(crate::i18n::tr_str(hint).as_ref())
        }
    } else {
        button(
            ui,
            r,
            icon,
            label,
            hint,
            if active { Look::Active } else { Look::Box },
        )
    };
    resp.clicked()
}

fn section(
    ui: &mut Ui,
    title: &str,
    open: &mut bool,
    reset: bool,
    body: impl FnOnce(&mut Ui),
) -> bool {
    ui.push_id(title, |ui| {
        let p = Palette::get(ui.ctx());
        let r = row(ui, 36.);
        let clear =
            Rect::from_center_size(r.right_center() - vec2(INSET + 11., 0.), vec2(22., 22.));
        let toggle = if reset { r.with_max_x(clear.left()) } else { r };
        let header = target(ui, toggle, title, true);
        if header.clicked() {
            *open = !*open;
        }
        if header.hovered() || header.has_focus() {
            ui.painter().rect_filled(r, 0, p.raised);
        }
        let arrow = if *open {
            "chevron-down"
        } else {
            "chevron-right"
        };
        icon(
            ui,
            r.left_center() + vec2(INSET + 7., 0.),
            arrow,
            14.,
            p.subtle,
        );
        ui.painter().text(
            r.left_center() + vec2(INSET + 22., 0.),
            Align2::LEFT_CENTER,
            crate::i18n::tr_str(title).as_ref(),
            style::medium_font(ui.ctx(), 13.5),
            p.text,
        );
        let reset_tip = if crate::i18n::is_en() {
            format!("Reset {}", crate::i18n::tr_str(title))
        } else {
            format!("重置{title}")
        };
        let clicked = reset
            && p.icon_button(ui, clear, "rotate-ccw", &reset_tip)
                .clicked();
        if *open {
            egui::Frame::NONE
                .inner_margin(egui::Margin {
                    top: 4,
                    ..egui::Margin::symmetric(INSET as i8, 12)
                })
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = vec2(4., 4.);
                    body(ui);
                });
        }
        let divider = row(ui, 1.).shrink2(vec2(INSET, 0.));
        ui.painter().rect_filled(divider, 0, p.line_subtle);
        clicked
    })
    .inner
}

impl Composition {
    pub fn changed(&self, params: &pm_engine::AdjustParams) -> bool {
        let mut crop = params.crop;
        if crop == CropSettings::default() {
            crop.aspect = CropAspect::Original;
        }
        self.params.crop != crop
            || self.params.keystone_v != params.keystone_v
            || self.params.keystone_h != params.keystone_h
            || self.params.distortion != params.distortion
    }

    // The pointer may be dragging a canvas handle or a slider. Store one step per gesture.
    pub fn track_draft(&mut self, ctx: &egui::Context) {
        let (down, pressed, escape) = ctx.input(|i| {
            (
                i.pointer.primary_down(),
                i.pointer.primary_pressed(),
                i.key_pressed(egui::Key::Escape),
            )
        });
        if down && escape {
            ctx.stop_dragging();
        }
        if !down {
            self.panel.geometry_dragging = false;
        }
        self.panel.dragging = down;
        if down && !pressed && !self.panel.history.is_empty() {
            return;
        }
        let draft = Draft {
            crop: self.params.crop,
            unrotated: self.unrotated_rect,
            custom_subcrop: self.custom_subcrop,
            // Undo writes slider values back into the recipe. Store screen axes;
            // lens() would apply the turn and flips again on the next preview.
            lens: [
                self.params.keystone_v,
                self.params.keystone_h,
                self.params.distortion,
            ],
            guided_lines: self.guided_lines.clone(),
        };
        let state = &mut self.panel;
        if state.history.get(state.cursor) != Some(&draft) {
            state.history.truncate(state.cursor + 1);
            state.history.push(draft);
            if state.history.len() > 200 {
                state.history.remove(0);
            }
            state.cursor = state.history.len() - 1;
        }
    }

    fn restore_draft(&mut self) {
        if let Some(draft) = self.panel.history.get(self.panel.cursor) {
            self.params.crop = draft.crop;
            self.unrotated_rect = draft.unrotated;
            self.custom_subcrop = draft.custom_subcrop;
            [
                self.params.keystone_v,
                self.params.keystone_h,
                self.params.distortion,
            ] = draft.lens;
            self.guided_lines.clone_from(&draft.guided_lines);
            self.error = None;
        }
        self.ruler = false;
        self.guided_mode = !self.guided_lines.is_empty();
        self.panel.geometry_dragging = false;
        self.overlay = Default::default();
    }

    pub fn cancel_transient(&mut self) -> bool {
        if self.pending.take().is_some() {
            return true;
        }
        if self.panel.dragging || self.ruler {
            self.restore_draft();
            return true;
        }
        false
    }

    pub fn history_available(&self) -> (bool, bool) {
        (
            self.panel.cursor > 0,
            self.panel.cursor + 1 < self.panel.history.len(),
        )
    }

    pub fn edit_history(&mut self, undo: bool, redo: bool) {
        if undo && self.history_available().0 {
            self.panel.cursor -= 1;
        } else if redo && self.history_available().1 {
            self.panel.cursor += 1;
        } else if !undo && !redo {
            self.reset();
            return;
        } else {
            return;
        }
        self.restore_draft();
    }

    pub fn panel(&mut self, ui: &mut Ui, footer_height: f32) -> Option<Action> {
        let p = Palette::get(ui.ctx());
        let busy = self.busy();
        let r = ui.available_rect_before_wrap();
        let footer = r.with_min_y(r.bottom() - footer_height);
        let mut head = r.with_max_y(r.top() + 42.);
        ui.painter().rect_filled(r, 0, p.panel);
        line(ui, r.left_top(), r.left_bottom());
        ui.painter().text(
            head.left_center() + vec2(INSET, 0.),
            Align2::LEFT_CENTER,
            crate::i18n::tr("构图调整"),
            style::medium_font(ui.ctx(), 14.5),
            p.text,
        );
        let close =
            Rect::from_center_size(head.right_center() - vec2(INSET + 13., 0.), vec2(28., 28.));
        if button(
            ui,
            close,
            "x",
            "",
            "关闭构图，有改动时选择应用或放弃",
            if busy { Look::Off } else { Look::Flat },
        )
        .clicked()
        {
            return Some(Action::Cancel);
        }
        if let Some(error) = &self.error {
            let note = r
                .with_min_y(head.bottom())
                .with_max_y(head.bottom() + 22.)
                .shrink2(vec2(12., 0.));
            truncate(ui, note, error, FontId::proportional(11.), p.danger);
            ui.interact(note, ui.id().with("crop-error"), egui::Sense::hover())
                .on_hover_text(error.as_str());
            head.max.y = note.bottom();
        }
        line(ui, head.left_bottom(), head.right_bottom());

        let mut action = None;
        let middle = r.with_min_y(head.bottom() + 1.).with_max_y(footer.top());
        let mut scroll = ui.new_child(UiBuilder::new().id_salt("composition").max_rect(middle));
        scroll.set_clip_rect(ui.clip_rect().intersect(middle));
        egui::ScrollArea::vertical().show(&mut scroll, |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
            if busy {
                ui.disable();
            }
            let mut open = self.panel.open;
            let crop_modified = self.custom_subcrop
                || !matches!(
                    self.params.crop.aspect,
                    CropAspect::Original | CropAspect::Free
                );
            let rot_modified = self.params.crop.quarter_turns != 0
                || self.params.crop.flip_h
                || self.params.crop.flip_v
                || self.params.crop.straighten.abs() > 1e-4;
            let persp_modified = self.params.keystone_v.abs() > 1e-4
                || self.params.keystone_h.abs() > 1e-4
                || self.params.distortion.abs() > 1e-4;
            if section(ui, "裁剪比例", &mut open[0], crop_modified, |ui| {
                self.crop_controls(ui, p)
            }) {
                self.reset_crop_box();
            }
            if section(ui, "旋转与翻转", &mut open[1], rot_modified, |ui| {
                if self.rotation_controls(ui) {
                    action = Some(Action::Auto(Auto::Level));
                }
            }) {
                self.reset_rotation();
            }
            if section(ui, "透视与畸变矫正", &mut open[2], persp_modified, |ui| {
                if let Some(mode) = self.perspective_controls(ui) {
                    action = Some(Action::Auto(mode));
                }
            }) {
                self.params.keystone_v = 0.;
                self.params.keystone_h = 0.;
                self.params.distortion = 0.;
            }
            section(ui, "构图辅助线", &mut open[3], false, |ui| {
                let guides = [
                    ("三分线", Guide::Thirds),
                    ("网格", Guide::Grid),
                    ("对角线", Guide::Diagonal),
                    ("黄金比", Guide::Golden),
                    ("关闭", Guide::None),
                ];
                for group in guides.chunks(3) {
                    let rects = cells::<3>(row(ui, 28.), 4.);
                    for (&(label, guide), rect) in group.iter().zip(rects) {
                        let icon = if guide == Guide::None { "" } else { "grid-3x3" };
                        if choice(
                            ui,
                            rect,
                            icon,
                            label,
                            "按 O 循环切换构图辅助线",
                            self.guide == guide,
                        ) {
                            self.guide = guide;
                        }
                    }
                }
            });
            self.panel.open = open;
        });

        action
    }

    fn crop_controls(&mut self, ui: &mut Ui, p: Palette) {
        let current = self.params.crop.aspect;
        for group in ASPECTS.chunks(4) {
            let rects = cells::<4>(row(ui, 28.), 4.);
            for (&(label, aspect), rect) in group.iter().zip(rects) {
                if choice(ui, rect, "", label, "", aspect_matches(current, aspect)) {
                    self.aspect(aspect);
                }
            }
        }
        ui.add_space(6.);
        let selected = PRINTS
            .iter()
            .find(|(_, a)| current == *a)
            .or_else(|| {
                // Highlight print sizes only when not already matched by a primary grid preset.
                (!ASPECTS.iter().any(|(_, a)| aspect_matches(current, *a)))
                    .then(|| PRINTS.iter().find(|(_, a)| aspect_matches(current, *a)))
                    .flatten()
            });
        ui.spacing_mut().interact_size.y = 28.;
        ui.visuals_mut().widgets.inactive.weak_bg_fill = p.stage;
        let print_label = crate::i18n::tr(selected.map_or("证件照 / 冲印尺寸预设…", |s| s.0));
        let combo = egui::ComboBox::from_id_salt("print")
            .width(ui.available_width())
            .selected_text(print_label)
            .show_ui(ui, |ui| {
                for (label, aspect) in PRINTS {
                    if ui
                        .selectable_label(
                            selected.is_some_and(|s| s.0 == label),
                            crate::i18n::tr(label),
                        )
                        .clicked()
                        && !self.busy()
                    {
                        self.aspect(aspect);
                    }
                }
            });
        combo.response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::ComboBox, !self.busy(), print_label)
        });

        ui.add_space(6.);
        let size = self
            .params
            .crop
            .frame(self.source)
            .ok()
            .map(|f| f.native_size());
        let caption = row(ui, 16.);
        text(ui, caption.left_center(), "自定义比例", 11., p.subtle);
        let output = size.map_or_else(
            || crate::i18n::tr("输出: --").into(),
            |(w, h)| {
                if crate::i18n::is_en() {
                    format!("Output: {w} × {h} px")
                } else {
                    format!("输出: {w} × {h} px")
                }
            },
        );
        ui.painter().text(
            caption.right_center(),
            Align2::RIGHT_CENTER,
            output,
            FontId::monospace(11.),
            p.secondary,
        );

        let r = row(ui, 28.);
        let swap = r.with_min_x(r.right() - 28.);
        let fields = r.with_max_x(swap.left() - 6.);
        text(ui, fields.center() - vec2(2., 0.), ":", 12., p.subtle);
        let rects = cells::<2>(fields.shrink2(vec2(0., 1.)), 16.);
        let hints = ["宽比", "高比"];
        let ids = hints.map(|hint| ui.make_persistent_id(hint));
        let values = match self.params.crop.aspect {
            CropAspect::Original | CropAspect::Free => {
                original_ratio_fields(self.source, self.params.crop.quarter_turns)
            }
            CropAspect::Square => ["1".into(), "1".into()],
            CropAspect::FourThree => ["4".into(), "3".into()],
            CropAspect::FourFive => ["4".into(), "5".into()],
            CropAspect::EightFiveEleven => ["8.5".into(), "11".into()],
            CropAspect::FiveSeven => ["5".into(), "7".into()],
            CropAspect::ThreeTwo => ["3".into(), "2".into()],
            CropAspect::SixteenNine => ["16".into(), "9".into()],
            CropAspect::SixteenTen => ["16".into(), "10".into()],
            CropAspect::Custom { width, height } => {
                [format_ratio_1dp(width), format_ratio_1dp(height)]
            }
        };
        // Moving between the two fields keeps a single draft, without refitting twice.
        if !ui.memory(|m| {
            ids.iter()
                .any(|&id| m.has_focus(id) || m.had_focus_last_frame(id))
        }) {
            self.panel.ratio.clone_from(&values);
        }
        let mut lost = false;
        for i in 0..2 {
            let resp = p.input(
                ui,
                rects[i],
                ids[i],
                &mut self.panel.ratio[i],
                hints[i],
                true,
            );
            self.panel.ratio[i].retain(|c| c.is_ascii_digit() || c == '.');
            lost |= resp.lost_focus();
        }
        let has_ratio_focus = ui.memory(|m| ids.iter().any(|&id| m.has_focus(id)));
        self.panel.editing_ratio = has_ratio_focus;
        if lost
            && ui.is_enabled()
            && self.panel.ratio != values
            && !has_ratio_focus
            && !ui.input(|i| i.key_pressed(egui::Key::Escape))
        {
            if let Some(aspect) = parse_ratio(&self.panel.ratio, size) {
                self.aspect(super::canonical_aspect(aspect));
            }
        }
        if button(
            ui,
            swap,
            "arrow-left-right",
            "",
            "横竖比例互换 (快捷键 X)",
            Look::Box,
        )
        .clicked()
        {
            self.swap();
        }
    }

    fn rotation_controls(&mut self, ui: &mut Ui) -> bool {
        ui.spacing_mut().item_spacing.y = 10.;
        let [level, ruler] = cells::<2>(row(ui, 28.), 6.);
        let auto = button(ui, level, "scan", "AI 水平校正", "", Look::Box).clicked();
        let label = if self.ruler {
            "拉线中…"
        } else {
            "画线拉直"
        };
        if choice(
            ui,
            ruler,
            "ruler",
            label,
            "沿地平线或竖直边画线拉直",
            self.ruler,
        ) {
            self.ruler = !self.ruler;
        }
        let [left, right, h, v] = cells::<4>(row(ui, 32.), 6.);
        if button(ui, left, "rotate-ccw", "", "逆时针旋转 90°", Look::Box).clicked() {
            self.rotate(false);
        }
        if button(ui, right, "rotate-cw", "", "顺时针旋转 90°", Look::Box).clicked() {
            self.rotate(true);
        }
        let crop = &mut self.params.crop;
        if choice(ui, h, "flip-horizontal-2", "", "水平翻转", crop.flip_h) {
            crop.flip_h = !crop.flip_h;
        }
        if choice(ui, v, "flip-vertical-2", "", "垂直翻转", crop.flip_v) {
            crop.flip_v = !crop.flip_v;
        }
        let mut degrees = crop.straighten as f32;
        if slider(ui, "自由角度 (°)", &mut degrees, -45.0..=45.0, 0., 2) {
            self.angle(degrees as f64);
            if ui.input(|i| i.pointer.primary_down()) {
                self.panel.geometry_dragging = true;
            }
        }
        auto
    }

    fn perspective_controls(&mut self, ui: &mut Ui) -> Option<Auto> {
        ui.spacing_mut().item_spacing.y = 8.;
        let rects = cells::<3>(row(ui, 28.), 4.);
        let mut auto = None;
        for (rect, (icon, label, hint, mode)) in rects.into_iter().zip([
            ("sparkles", "AI 智能", "平衡水平与竖向透视", Auto::Both),
            (
                "move-vertical",
                "竖向校正",
                "校正建筑竖向透视",
                Auto::Vertical,
            ),
            (
                "move-horizontal",
                "横向校正",
                "校正横向倾斜与透视",
                Auto::Horizontal,
            ),
        ]) {
            if button(ui, rect, icon, label, hint, Look::Box).clicked() {
                auto = Some(mode);
            }
        }
        let [guided_btn, clear_btn] = cells::<2>(row(ui, 28.), 6.);
        let guided_label = if self.guided_mode {
            "绘制引导线…"
        } else {
            "引导线垂直"
        };
        if choice(
            ui,
            guided_btn,
            "pen-line",
            guided_label,
            "在画面沿建筑竖边或地平线绘制 2–4 条引导线，自动求解透视矫正",
            self.guided_mode,
        ) {
            self.guided_mode = !self.guided_mode;
            if self.guided_mode {
                self.ruler = false;
                // Begin from unwarped reference so guide line UVs match source geometry 1:1.
                if self.guided_lines.is_empty() {
                    self.params.keystone_v = 0.;
                    self.params.keystone_h = 0.;
                    self.angle(0.);
                }
            }
        }
        let has_guides = !self.guided_lines.is_empty();
        if button(
            ui,
            clear_btn,
            "rotate-ccw",
            "清除引导线",
            "清除已绘制的 Guided Upright 引导线",
            if has_guides { Look::Box } else { Look::Off },
        )
        .clicked()
            && has_guides
        {
            self.guided_lines.clear();
            self.guided_mode = false;
            self.params.keystone_v = 0.;
            self.params.keystone_h = 0.;
            self.angle(0.);
        }
        if has_guides || self.guided_mode {
            let note_r = row(ui, 18.);
            let msg = if crate::i18n::is_en() {
                format!("Guides: {} / 4 (draw >= 2 lines on image)", self.guided_lines.len())
            } else {
                format!("已绘制 {} / 4 条引导线（至少 2 条自动求解）", self.guided_lines.len())
            };
            truncate(
                ui,
                note_r,
                &msg,
                FontId::proportional(11.),
                Palette::get(ui.ctx()).subtle,
            );
        }
        let mut changed = false;
        for (label, value) in [
            ("垂直透视", &mut self.params.keystone_v),
            ("水平透视", &mut self.params.keystone_h),
            ("镜头畸变", &mut self.params.distortion),
        ] {
            changed |= slider(ui, label, value, -100.0..=100.0, 0., 0);
        }
        if changed && ui.input(|i| i.pointer.primary_down()) {
            self.panel.geometry_dragging = true;
        }
        auto
    }
}

fn fixed_ratio(aspect: CropAspect) -> Option<f64> {
    match aspect {
        CropAspect::Free | CropAspect::Original => None,
        CropAspect::Square => Some(1.0),
        CropAspect::FourThree => Some(4.0 / 3.0),
        CropAspect::FourFive => Some(4.0 / 5.0),
        CropAspect::EightFiveEleven => Some(8.5 / 11.0),
        CropAspect::FiveSeven => Some(5.0 / 7.0),
        CropAspect::ThreeTwo => Some(3.0 / 2.0),
        CropAspect::SixteenNine => Some(16.0 / 9.0),
        CropAspect::SixteenTen => Some(16.0 / 10.0),
        CropAspect::Custom { width, height }
            if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 =>
        {
            Some(width / height)
        }
        CropAspect::Custom { .. } => None,
    }
}

fn aspect_matches(current: CropAspect, preset: CropAspect) -> bool {
    if current == preset {
        return true;
    }
    match (fixed_ratio(current), fixed_ratio(preset)) {
        (Some(a), Some(b)) => ((a / b) - 1.0).abs() <= 1e-4,
        _ => false,
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn format_ratio_1dp(v: f64) -> String {
    let rounded = (v * 10.0).round() / 10.0;
    if (rounded - rounded.round()).abs() < 1e-6 {
        format!("{:.0}", rounded.round())
    } else {
        format!("{rounded:.1}")
    }
}

fn original_ratio_fields(source: pm_engine::crop::SourceSize, quarter_turns: u8) -> [String; 2] {
    let (w, h) = if quarter_turns.is_multiple_of(2) {
        (source.width, source.height)
    } else {
        (source.height, source.width)
    };
    let g = gcd(w, h).max(1);
    let (rw, rh) = (w / g, h / g);
    if rw <= 20 && rh <= 20 {
        [rw.to_string(), rh.to_string()]
    } else if w >= h {
        [format_ratio_1dp(w as f64 / h.max(1) as f64), "1".into()]
    } else {
        ["1".into(), format_ratio_1dp(h as f64 / w.max(1) as f64)]
    }
}

fn parse_ratio([w, h]: &[String; 2], size: Option<(u32, u32)>) -> Option<CropAspect> {
    let parse = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.);
    let round = |v: f64| (v * 100.).round() / 100.;
    let ratio = size.map(|(w, h)| w as f64 / h as f64);
    let (mut w, mut h) = match (w.trim(), h.trim()) {
        ("", h) => {
            let h = parse(h)?;
            (round(h * ratio?).max(1.), h)
        }
        (w, "") => {
            let w = parse(w)?;
            (w, round(w / ratio?).max(1.))
        }
        (w, h) => (parse(w)?, parse(h)?),
    };
    if w.max(h) > 1000. {
        let scale = 1000. / w.max(h);
        w = round(w * scale).max(0.1);
        h = round(h * scale).max(0.1);
    }
    Some(custom(w, h))
}
