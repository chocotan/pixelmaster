use super::{document::validate_name, widgets::*, Command, Edit, Library};
use egui::{self, vec2, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, StrokeKind, Ui};

fn empty(ui: &Ui, r: Rect, p: Palette) {
    ui.painter().rect_filled(r, 12, p.inset);
    let mut path = Vec::new();
    egui::epaint::tessellator::path::rounded_rectangle(&mut path, r.shrink(0.5), 12.0.into());
    path.push(path[0]);
    ui.painter()
        .extend(egui::Shape::dashed_line(&path, (1., p.line), 3., 3.));
    let top = r.center_top();
    icon(ui, top + vec2(0., 85.), "folder-plus", 40., p.muted);
    ui.painter().text(
        top + vec2(0., 127.),
        Align2::CENTER_CENTER,
        "还没有项目",
        FontId::proportional(14.),
        p.secondary,
    );
    ui.painter().text(
        top + vec2(0., 157.),
        Align2::CENTER_CENTER,
        "点击上方「新建项目」或「导入图片」开始",
        FontId::proportional(12.),
        p.muted,
    );
}

impl Library {
    pub(super) fn grid(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        origin: Pos2,
        width: f32,
        view: Rect,
        command: &mut Option<Command>,
    ) -> f32 {
        if self.items.is_empty() {
            empty(ui, rect(origin, 0., 0., width, 230.), p);
            return 230.;
        }
        if self.creating.is_none()
            && !ui.memory(|m| m.any_popup_open())
            && ui.input(|i| i.key_pressed(Key::Escape))
        {
            self.edit = None;
        }
        let screen = ui.ctx().screen_rect().width();
        let cols = if screen >= 1280. {
            4
        } else if screen >= 1024. {
            3
        } else if screen >= 640. {
            2
        } else {
            1
        };
        let rows = self.items.len().div_ceil(cols);
        let w = (width + 16.) / cols as f32 - 16.;
        let h = (w - 2.) * 10. / 16. + 52.;
        let pitch = h + 16.;
        let top = origin.y - ui.min_rect().top();
        let start =
            (((view.top() - top) / pitch).floor().max(0.) as usize * cols).min(self.items.len());
        let end = (((view.bottom() - top) / pitch).ceil() as usize * cols).min(self.items.len());
        self.covers.trim(&self.items[start..end]);
        for index in start..end {
            let item = &self.items[index];
            let card = rect(
                origin,
                (index % cols) as f32 * (w + 16.),
                (index / cols) as f32 * pitch,
                w,
                h,
            );
            let mut child = ui.new_child(egui::UiBuilder::new().id_salt(&item.path).max_rect(card));
            let ui = &mut child;
            let hot = ui.rect_contains_pointer(card);
            let name = item.path.file_stem().unwrap_or_default().to_string_lossy();
            ui.painter().rect_filled(card, 12, p.panel);
            let cover = rect(card.min, 1., 1., w - 2., h - 52.);
            let open = target(ui, cover, &format!("打开项目 {name}"), true);
            if open.clicked() {
                *command = Some(Command::Open(item.path.clone()));
            }
            let corners = CornerRadius {
                nw: 11,
                ne: 11,
                sw: 0,
                se: 0,
            };
            let photo = item.photos.as_ref().ok().and_then(|s| s.cover.as_deref());
            match photo.and_then(|path| self.covers.get(ui.ctx(), path)) {
                Some(Ok(texture)) => {
                    let zoom = 1.
                        + 0.02
                            * crate::widgets::animate_bool(
                                ui.ctx(),
                                open.id.with("zoom"),
                                hot,
                                0.2,
                            );
                    let ratio = cover.size() / texture.size_vec2();
                    let uv = Rect::from_center_size(
                        egui::pos2(0.5, 0.5),
                        ratio / (ratio.max_elem() * zoom),
                    );
                    ui.painter().add(
                        egui::epaint::RectShape::filled(cover, corners, Color32::WHITE)
                            .with_texture(texture.id(), uv),
                    );
                }
                result => {
                    ui.painter().rect_filled(cover, corners, p.base);
                    icon(
                        ui,
                        cover.center() - vec2(0., 11.),
                        "image",
                        32.,
                        p.muted.gamma_multiply(0.6),
                    );
                    let label = match (&item.photos, result) {
                        (Err(e), _) => {
                            open.on_hover_text(e);
                            "无法读取项目"
                        }
                        (_, Some(Err(e))) => {
                            open.on_hover_text(e);
                            "无法读取封面"
                        }
                        _ => "暂无照片",
                    };
                    ui.painter().text(
                        cover.center() + vec2(0., 19.),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(12.),
                        p.muted,
                    );
                }
            }
            if let Ok(photos) = &item.photos {
                let count = ui.painter().layout_no_wrap(
                    format!("{} 张", photos.count),
                    FontId::monospace(12.),
                    Color32::WHITE,
                );
                let width = count.size().x + 18.;
                let pill = rect(cover.right_top(), -10. - width, 10., width, 21.);
                ui.painter().rect(
                    pill,
                    11,
                    Color32::from_black_alpha(166),
                    (1., Color32::from_white_alpha(51)),
                    StrokeKind::Inside,
                );
                ui.painter()
                    .galley(pill.center() - count.size() * 0.5, count, Color32::WHITE);
            }
            let border = if hot {
                p.line.lerp_to_gamma(p.accent, 0.65)
            } else {
                p.line
            };
            ui.painter()
                .rect_stroke(card, 12, (1., border), StrokeKind::Inside);
            let bar = rect(card.left_bottom(), 13., -39., w - 26., 26.);
            if let Some(action) = footer(ui, p, bar, hot, item, &name, &mut self.edit) {
                *command = Some(action);
            }
        }
        rows as f32 * pitch - 16.
    }
}

fn footer(
    ui: &mut Ui,
    p: Palette,
    r: Rect,
    hot: bool,
    item: &super::list::Item,
    name: &str,
    edit: &mut Option<Edit>,
) -> Option<Command> {
    let path = item.path.as_path();
    let id = ui.id().with("rename");
    match edit {
        Some(Edit::Rename(active, value)) if active == path => {
            let field = rect(r.min, 0., -1., r.width() - 56., 28.);
            let input = p.input(ui, field, id, value, "", false);
            let confirm =
                p.icon_button(ui, rect(r.right_top(), -50., 2., 22., 22.), "check", "确认");
            let cancel = p.icon_button(ui, rect(r.right_top(), -22., 2., 22., 22.), "x", "取消");
            let submit = confirm.clicked()
                || (input.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)));
            if cancel.clicked() {
                *edit = None;
            } else if let Err(error) = validate_name(value) {
                input.on_hover_text(error.to_string());
                confirm.on_hover_text(error.to_string());
                if submit {
                    ui.memory_mut(|m| m.request_focus(id));
                }
            } else if submit {
                return Some(Command::Rename(
                    path.to_owned(),
                    value.trim().to_owned(),
                    item.stamp,
                ));
            }
        }
        Some(Edit::Delete(active)) if active == path => {
            text(ui, r.left_center(), "确认删除项目？", 13., p.danger);
            let delete_rect = rect(r.right_top(), -80., 2., 38., 22.);
            let delete = target(ui, delete_rect, "确认删除项目", true);
            let hover = crate::widgets::animate_bool(
                ui.ctx(),
                delete.id.with("hover"),
                delete.hovered(),
                0.1,
            );
            ui.painter().rect_filled(
                delete_rect,
                4,
                p.danger.lerp_to_gamma(p.danger.gamma_multiply(0.85), hover),
            );
            ui.painter().text(
                delete_rect.center(),
                Align2::CENTER_CENTER,
                "删除",
                FontId::proportional(12.),
                p.on_accent,
            );
            let delete =
                delete.on_hover_text("将永久删除工程文件及其中的编辑记录，原始照片不会被删除。");
            if delete.clicked() {
                return Some(Command::Delete(path.to_owned(), item.stamp));
            }
            if p.button(
                ui,
                rect(r.right_top(), -38., 2., 38., 22.),
                "取消",
                false,
                4,
                true,
            )
            .clicked()
            {
                *edit = None;
            }
        }
        _ => {
            let title = rect(r.min, 0., 0., r.width() - 64., r.height());
            truncate(
                ui,
                title,
                name,
                FontId::proportional(13.),
                if hot { p.accent } else { p.text },
            );
            if target(ui, title, name, true)
                .on_hover_text(path.display().to_string())
                .clicked()
            {
                return Some(Command::Open(path.to_owned()));
            }
            if p.icon_button(
                ui,
                rect(r.right_top(), -56., 0., 26., 26.),
                "pencil",
                "重命名项目",
            )
            .clicked()
            {
                *edit = Some(Edit::Rename(path.to_owned(), name.to_owned()));
                ui.memory_mut(|m| m.request_focus(id));
            }
            if p.icon_button(
                ui,
                rect(r.right_top(), -26., 0., 26., 26.),
                "trash-2",
                "删除项目",
            )
            .clicked()
            {
                *edit = Some(Edit::Delete(path.to_owned()));
            }
        }
    }
    None
}
