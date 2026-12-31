use super::{document::validate_name, widgets::*, Command, Edit, LayoutMode, Library};
use crate::{
    i18n::{is_en, tr},
    style,
};
use egui::{
    self, vec2, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Stroke, StrokeKind, Ui,
};
use std::time::UNIX_EPOCH;

fn empty(ui: &Ui, r: Rect, p: Palette, searching: bool) -> bool {
    ui.painter().rect_filled(r, 12, p.inset);
    let mut path = Vec::new();
    egui::epaint::tessellator::path::rounded_rectangle(&mut path, r.shrink(0.5), 12.0.into());
    path.push(path[0]);
    ui.painter()
        .extend(egui::Shape::dashed_line(&path, (1., p.line), 3., 3.));
    let top = r.center_top();
    icon(
        ui,
        top + vec2(0., 76.),
        if searching { "search" } else { "folder-plus" },
        38.,
        p.muted,
    );
    ui.painter().text(
        top + vec2(0., 118.),
        Align2::CENTER_CENTER,
        tr(if searching {
            "未找到匹配的项目"
        } else {
            "还没有项目"
        }),
        FontId::proportional(14.),
        p.secondary,
    );
    ui.painter().text(
        top + vec2(0., 146.),
        Align2::CENTER_CENTER,
        tr(if searching {
            "暂无匹配项目"
        } else {
            "拖入照片或文件夹即可开始"
        }),
        FontId::proportional(12.),
        p.muted,
    );
    if searching {
        return p
            .button(
                ui,
                Rect::from_center_size(
                    top + vec2(0., 184.),
                    vec2(if is_en() { 112. } else { 96. }, 30.),
                ),
                "清除搜索",
                false,
                6,
                true,
            )
            .clicked();
    }
    false
}

fn format_modified(time: std::time::SystemTime) -> String {
    let secs = time.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let mut day = secs / 86400;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let mut year = 1970u64;
    loop {
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let days = if leap { 366 } else { 365 };
        if day < days {
            let mut month = 1u64;
            let feb = if leap { 29 } else { 28 };
            for count in [31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
                if day < count {
                    break;
                }
                day -= count;
                month += 1;
            }
            return format!(
                "{year:04}-{month:02}-{:02} {hour:02}:{minute:02}",
                day + 1
            );
        }
        day -= days;
        year += 1;
    }
}

impl Library {
    pub(super) fn render_projects(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        origin: Pos2,
        width: f32,
        view: Rect,
        visible_indices: &[usize],
        command: &mut Option<Command>,
    ) -> f32 {
        let searching = !self.search.trim().is_empty();
        if visible_indices.is_empty() {
            if empty(ui, rect(origin, 0., 0., width, 230.), p, searching) {
                self.search.clear();
            }
            return 230.;
        }
        if self.creating.is_none()
            && !ui.memory(|m| m.any_popup_open())
            && ui.input(|i| i.key_pressed(Key::Escape))
        {
            self.edit = None;
        }
        match self.layout {
            LayoutMode::Grid => self.grid(ui, p, origin, width, view, visible_indices, command),
            LayoutMode::List => self.list_view(ui, p, origin, width, view, visible_indices, command),
        }
    }

    fn grid(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        origin: Pos2,
        width: f32,
        view: Rect,
        visible_indices: &[usize],
        command: &mut Option<Command>,
    ) -> f32 {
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
        let rows = visible_indices.len().div_ceil(cols);
        let w = (width + 16.) / cols as f32 - 16.;
        let h = (w - 2.) * 10. / 16. + 52.;
        let pitch = h + 16.;
        let top = origin.y - ui.min_rect().top();
        let start = (((view.top() - top) / pitch).floor().max(0.) as usize * cols)
            .min(visible_indices.len());
        let end = (((view.bottom() - top) / pitch).ceil() as usize * cols)
            .min(visible_indices.len());
        let visible_refs: Vec<&super::list::Item> = visible_indices[start..end]
            .iter()
            .map(|&idx| &self.items[idx])
            .collect();
        self.covers.trim(&visible_refs);

        for (slot, &idx) in visible_indices[start..end].iter().enumerate() {
            let pos = start + slot;
            let item = &self.items[idx];
            let card = rect(
                origin,
                (pos % cols) as f32 * (w + 16.),
                (pos / cols) as f32 * pitch,
                w,
                h,
            );
            let mut child = ui.new_child(egui::UiBuilder::new().id_salt(&item.path).max_rect(card));
            let ui = &mut child;
            let hot = ui.rect_contains_pointer(card);
            let name = item.title.as_str();
            let readable = item.photos.is_ok();
            let card_stroke = if hot && readable {
                Stroke::new(1.0_f32, p.selected_border)
            } else if p.light {
                Stroke::new(1.0_f32, p.line_subtle)
            } else {
                Stroke::NONE
            };
            ui.painter()
                .rect(card, style::R_MD, p.panel, card_stroke, StrokeKind::Inside);
            let cover_inset = if p.light || (hot && readable) { 1. } else { 0. };
            let cover = rect(
                card.min,
                cover_inset,
                cover_inset,
                w - cover_inset * 2.,
                h - 52. - cover_inset,
            );
            let open = target(
                ui,
                cover,
                &if is_en() {
                    format!("Open project {name}")
                } else {
                    format!("打开项目 {name}")
                },
                readable,
            );
            if readable && open.clicked() {
                *command = Some(Command::Open(item.path.clone()));
            }
            let cover_r = style::R_MD.saturating_sub(cover_inset as u8);
            let corners = CornerRadius {
                nw: cover_r,
                ne: cover_r,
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
                    ui.painter().rect_filled(cover, corners, p.gallery_well);
                    let (glyph, label, color) = match (&item.photos, result) {
                        (Err(e), _) => {
                            open.on_hover_text(if is_en() {
                                format!("Project file is damaged or unreadable: {e}")
                            } else {
                                format!("工程文件已损坏或无法读取：{e}")
                            });
                            ("circle-alert", "无法读取项目", p.danger)
                        }
                        (_, Some(Err(e))) => {
                            open.on_hover_text(e);
                            if item.cover_missing {
                                ("image-off", "原片未连接", p.warning)
                            } else {
                                ("image-off", "无法读取封面", p.muted)
                            }
                        }
                        (Ok(photos), None) if photos.count == 0 => {
                            ("image", "暂无照片", p.muted)
                        }
                        (Ok(_), None) if item.cover_missing => {
                            if let Some(dir) = item.cover_folder.as_deref() {
                                open.on_hover_text(if is_en() {
                                    format!(
                                        "Source folder unreachable: {} (click the link icon below to relink)",
                                        dir.display()
                                    )
                                } else {
                                    format!(
                                        "原片目录不可访问：{}（可点击下方链接图标重新定位）",
                                        dir.display()
                                    )
                                });
                            }
                            ("image-off", "原片未连接", p.warning)
                        }
                        _ => ("loader-circle", "正在读取封面…", p.subtle),
                    };
                    icon(
                        ui,
                        cover.center() - vec2(0., 11.),
                        glyph,
                        30.,
                        color.gamma_multiply(0.78),
                    );
                    ui.painter().text(
                        cover.center() + vec2(0., 19.),
                        Align2::CENTER_CENTER,
                        tr(label),
                        FontId::proportional(12.),
                        color,
                    );
                }
            }
            if item.has_autosave {
                let badge = ui.painter().layout_no_wrap(
                    tr("可恢复").into(),
                    FontId::proportional(11.),
                    p.on_accent,
                );
                let bw = badge.size().x + 14.;
                let pill = rect(cover.left_top(), 10., 10., bw, 21.);
                ui.painter().rect_filled(pill, 11, p.warning);
                ui.painter()
                    .galley(pill.center() - badge.size() * 0.5, badge, p.on_accent);
                ui.interact(pill, ui.id().with("autosave-badge"), egui::Sense::hover())
                    .on_hover_text(tr(
                        "检测到上次异常退出前的自动恢复备份，打开项目将自动恢复未保存的编辑。",
                    ));
            }
            if let Ok(photos) = &item.photos {
                let count = ui.painter().layout_no_wrap(
                    if is_en() {
                        format!("{} photos", photos.count)
                    } else {
                        format!("{} 张", photos.count)
                    },
                    FontId::monospace(12.),
                    Color32::WHITE,
                );
                let width = count.size().x + 16.;
                let pill = rect(cover.right_top(), -10. - width, 10., width, 21.);
                ui.painter().rect_filled(
                    pill,
                    style::R_XS,
                    Color32::from_rgba_unmultiplied(16, 16, 20, 192),
                );
                ui.painter()
                    .galley(pill.center() - count.size() * 0.5, count, Color32::WHITE);
            }
            let bar = rect(card.left_bottom(), 13., -39., w - 26., 26.);
            if let Some(action) = footer(ui, p, bar, hot, item, name, readable, &mut self.edit) {
                *command = Some(action);
            }
        }
        rows as f32 * pitch - 16.
    }

    fn list_view(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        origin: Pos2,
        width: f32,
        view: Rect,
        visible_indices: &[usize],
        command: &mut Option<Command>,
    ) -> f32 {
        let row_h = 56.;
        let pitch = row_h + 8.;
        let top = origin.y - ui.min_rect().top();
        let start = (((view.top() - top) / pitch).floor().max(0.) as usize)
            .min(visible_indices.len());
        let end = (((view.bottom() - top) / pitch).ceil() as usize).min(visible_indices.len());
        let visible_refs: Vec<&super::list::Item> = visible_indices[start..end]
            .iter()
            .map(|&idx| &self.items[idx])
            .collect();
        self.covers.trim(&visible_refs);

        for (slot, &idx) in visible_indices[start..end].iter().enumerate() {
            let pos = start + slot;
            let item = &self.items[idx];
            let row = rect(origin, 0., pos as f32 * pitch, width, row_h);
            let mut child = ui.new_child(egui::UiBuilder::new().id_salt(&item.path).max_rect(row));
            let ui = &mut child;
            let hot = ui.rect_contains_pointer(row);
            let readable = item.photos.is_ok();
            let name = item.title.as_str();

            let stroke = if hot && readable {
                Stroke::new(1.0_f32, p.selected_border)
            } else if p.light {
                Stroke::new(1.0_f32, p.line_subtle)
            } else {
                Stroke::NONE
            };
            ui.painter()
                .rect(row, style::R_MD, p.panel, stroke, StrokeKind::Inside);

            let thumb = rect(row.min, 8., 8., 64., 40.);
            let photo = item.photos.as_ref().ok().and_then(|s| s.cover.as_deref());
            match photo.and_then(|path| self.covers.get(ui.ctx(), path)) {
                Some(Ok(texture)) => {
                    let ratio = thumb.size() / texture.size_vec2();
                    let uv = Rect::from_center_size(egui::pos2(0.5, 0.5), ratio / ratio.max_elem());
                    ui.painter().add(
                        egui::epaint::RectShape::filled(thumb, style::R_SM, Color32::WHITE)
                            .with_texture(texture.id(), uv),
                    );
                }
                _ => {
                    ui.painter().rect_filled(thumb, style::R_SM, p.gallery_well);
                    let (glyph, color) = if !readable {
                        ("circle-alert", p.danger)
                    } else if item.cover_missing {
                        ("image-off", p.warning)
                    } else {
                        ("image", p.muted)
                    };
                    icon(ui, thumb.center(), glyph, 18., color);
                }
            }

            let actions_w = if item.missing_folder.is_some() { 96. } else { 66. };
            let meta_w = 210.;
            let editing_this = matches!(
                &self.edit,
                Some(Edit::Rename(active, _) | Edit::Delete(active)) if active == &item.path
            );
            if editing_this {
                let bar = rect(row.min, 84., 15., width - 98., 26.);
                if let Some(action) = footer(ui, p, bar, hot, item, name, readable, &mut self.edit)
                {
                    *command = Some(action);
                }
            } else {
                let title_w = (width - 84. - meta_w - actions_w - 24.).max(120.);
                let click_rect = rect(row.min, 8., 4., 76. + title_w, row_h - 8.);
                let open = target(
                    ui,
                    click_rect,
                    &if is_en() {
                        format!("Open project {name}")
                    } else {
                        format!("打开项目 {name}")
                    },
                    readable,
                );
                if readable && open.clicked() {
                    *command = Some(Command::Open(item.path.clone()));
                }
                let title_rect = rect(row.min, 84., 10., title_w, 18.);
                truncate(
                    ui,
                    title_rect,
                    name,
                    style::medium_font(ui.ctx(), 14.),
                    if !readable {
                        p.danger
                    } else if hot {
                        p.accent
                    } else {
                        p.text
                    },
                );
                let sub = if let Err(e) = &item.photos {
                    if is_en() {
                        format!("Damaged project: {e}")
                    } else {
                        format!("工程损坏：{e}")
                    }
                } else if item.cover_missing {
                    let folder = item
                        .cover_folder
                        .as_deref()
                        .map(|d| d.display().to_string())
                        .unwrap_or_default();
                    if is_en() {
                        format!("Originals offline · {folder}")
                    } else {
                        format!("原片未连接 · {folder}")
                    }
                } else if let Some(dir) = item.cover_folder.as_deref() {
                    dir.display().to_string()
                } else {
                    tr("暂无照片").into()
                };
                truncate(
                    ui,
                    rect(row.min, 84., 31., title_w, 16.),
                    &sub,
                    FontId::proportional(11.5),
                    if !readable {
                        p.danger
                    } else if item.cover_missing {
                        p.warning
                    } else {
                        p.muted
                    },
                );
                if let Ok(photos) = &item.photos {
                    let count_x = width - actions_w - meta_w - 8.;
                    let count_text = if is_en() {
                        if item.has_autosave {
                            format!("{} photos · Recoverable", photos.count)
                        } else {
                            format!("{} photos", photos.count)
                        }
                    } else if item.has_autosave {
                        format!("{} 张 · 可恢复", photos.count)
                    } else {
                        format!("{} 张", photos.count)
                    };
                    text(
                        ui,
                        row.min + vec2(count_x, 20.),
                        &count_text,
                        12.,
                        if item.has_autosave { p.warning } else { p.secondary },
                    );
                    text(
                        ui,
                        row.min + vec2(count_x, 38.),
                        &format_modified(item.stamp.modified),
                        11.,
                        p.muted,
                    );
                }
                let bar = rect(row.right_top(), -actions_w - 12., 15., actions_w, 26.);
                if let Some(action) = row_action_buttons(ui, p, bar, item, &mut self.edit) {
                    *command = Some(action);
                }
            }
        }
        visible_indices.len() as f32 * pitch - 8.
    }
}

fn row_action_buttons(
    ui: &mut Ui,
    p: Palette,
    r: Rect,
    item: &super::list::Item,
    edit: &mut Option<Edit>,
) -> Option<Command> {
    let path = item.path.as_path();
    let id = ui.id().with("rename");
    if item.missing_folder.is_some()
        && p.icon_button(
            ui,
            rect(r.right_top(), -86., 0., 26., 26.),
            "link-2",
            "定位缺失原片目录",
        )
        .clicked()
    {
        return Some(Command::Relink(
            path.to_owned(),
            item.missing_folder.clone(),
            item.stamp,
        ));
    }
    if p.icon_button(
        ui,
        rect(r.right_top(), -56., 0., 26., 26.),
        "pencil",
        "重命名项目",
    )
    .clicked()
    {
        *edit = Some(Edit::Rename(path.to_owned(), item.title.clone()));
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
    None
}

fn footer(
    ui: &mut Ui,
    p: Palette,
    r: Rect,
    hot: bool,
    item: &super::list::Item,
    name: &str,
    readable: bool,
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
            let enter = ui.input(|i| i.key_pressed(Key::Enter));
            let submit = confirm.clicked() || ((input.has_focus() || input.lost_focus()) && enter);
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
            let del_w = if is_en() { 48. } else { 38. };
            let can_w = if is_en() { 50. } else { 38. };
            let delete_rect = rect(r.right_top(), -(del_w + can_w + 4.), 2., del_w, 22.);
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
                tr("删除"),
                FontId::proportional(12.),
                p.on_accent,
            );
            let delete = delete.on_hover_text(tr(
                "将永久删除工程文件及其中的编辑记录，原始照片不会被删除。",
            ));
            if delete.clicked() {
                return Some(Command::Delete(path.to_owned(), item.stamp));
            }
            if p.button(
                ui,
                rect(r.right_top(), -can_w, 2., can_w, 22.),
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
            let buttons_w = if item.missing_folder.is_some() { 94. } else { 64. };
            let title = rect(r.min, 0., 0., (r.width() - buttons_w).max(24.), r.height());
            truncate(
                ui,
                title,
                name,
                style::medium_font(ui.ctx(), 14.),
                if !readable {
                    p.danger
                } else if hot {
                    p.accent
                } else {
                    p.text
                },
            );
            let tooltip = if let Some(dir) = item.cover_folder.as_deref() {
                if is_en() {
                    format!("{}\nSource folder: {}", path.display(), dir.display())
                } else {
                    format!("{}\n素材目录：{}", path.display(), dir.display())
                }
            } else {
                path.display().to_string()
            };
            if target(ui, title, name, readable)
                .on_hover_text(tooltip)
                .clicked()
                && readable
            {
                return Some(Command::Open(path.to_owned()));
            }
            return row_action_buttons(ui, p, r, item, edit);
        }
    }
    None
}
