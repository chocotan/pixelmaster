use super::{Action, Document, Filmstrip, Filter, Flag, Sort};
use crate::{
    canvas::Canvas,
    i18n::{is_en, tr, tr_str},
    icons::paint,
    library::widgets::{target, text, Palette},
    style,
    widgets::{at, line},
};
use egui::{self, vec2, AboveOrBelow, Align2, FontId, Rect, Response, StrokeKind, Ui};

pub(super) fn import(folder: bool) -> Option<Action> {
    Some(if folder {
        Action::PickFolder
    } else {
        Action::PickFiles
    })
}

pub(super) fn menu(
    ui: &mut Ui,
    p: Palette,
    mut anchor: Response,
    side: AboveOrBelow,
    labels: &[&str],
    current: Option<&str>,
) -> Option<usize> {
    let id = anchor.id.with("menu");
    if anchor.clicked() {
        ui.memory_mut(|m| m.toggle_popup(id));
    }
    if !ui.memory(|m| m.is_popup_open(id)) {
        return None;
    }
    let importing = current.is_none();
    if importing {
        ui.painter()
            .rect_stroke(anchor.rect, style::R_XS, (1., p.accent), StrokeKind::Inside);
    }
    let below = matches!(side, AboveOrBelow::Below);
    let width = if importing {
        if is_en() { 164. } else { 144. }
    } else if below {
        anchor.rect.width().max(if is_en() { 132. } else { 0. })
    } else if is_en() {
        118.
    } else {
        96.
    };
    anchor.rect = anchor.rect.expand2(vec2(0., 4.));
    p.popup(ui);
    ui.style_mut().visuals.menu_corner_radius =
        egui::CornerRadius::same(if importing { style::R_MD } else { style::R_XS });
    egui::popup::popup_above_or_below_widget(
        ui,
        id,
        &anchor,
        side,
        egui::popup::PopupCloseBehavior::CloseOnClick,
        |ui| {
            let h = if importing { 32. } else { 24.5 };
            ui.set_width(width - 2.);
            ui.set_min_height(h * labels.len() as f32);
            let mut result = None;
            for (i, &label) in labels.iter().enumerate() {
                let row = at(ui.min_rect(), 0., i as f32 * h, width - 2., h);
                let response = target(ui, row, label, true);
                if response.hovered() {
                    ui.painter().rect_filled(row, 0, p.hover);
                }
                if importing {
                    let (name, color) = if i == 0 {
                        ("image-plus", p.accent)
                    } else {
                        ("folder-open", p.gold)
                    };
                    paint(ui.painter(), at(row, 12., 9., 14., 14.), name, color);
                }
                let color = if current == Some(label) {
                    p.accent
                } else {
                    p.text
                };
                let x = if importing { 34. } else { 10. };
                text(
                    ui,
                    row.left_center() + vec2(x, 0.),
                    label,
                    if importing { 12. } else { 11. },
                    color,
                );
                if response.clicked() {
                    result = Some(i);
                }
            }
            result
        },
    )
    .flatten()
}

fn pill(ui: &Ui, p: Palette, r: Rect, icon: &str, label: &str) -> Response {
    let title = match icon {
        "filter" => "筛选照片",
        "arrow-up-down" => "排序方式",
        _ => label,
    };
    let response = target(ui, r, title, true);
    if response.hovered() {
        ui.painter().rect_filled(r, style::R_XS, p.hover);
    }
    if icon == "plus" {
        paint(
            ui.painter(),
            Rect::from_center_size(r.center(), vec2(15., 15.)),
            icon,
            p.text,
        );
        response.on_hover_text(tr_str(label).as_ref())
    } else {
        paint(ui.painter(), at(r, 6., 5., 14., 14.), icon, p.secondary);
        text(ui, r.left_center() + vec2(24., 0.), label, 12., p.secondary);
        if icon == "filter" {
            paint(
                ui.painter(),
                at(r, r.width() - 16., 6., 12., 12.),
                "chevron-down",
                p.subtle,
            );
        }
        response
    }
}

impl Filmstrip {
    pub(super) fn stars(
        &mut self,
        ui: &Ui,
        p: Palette,
        doc: &mut Document,
        index: usize,
        r: Rect,
        apply_multi: bool,
    ) -> Option<Action> {
        let len = doc.project.photos.len();
        let enabled = index < len;
        let rating = doc.rating(index);
        let multi_count = if apply_multi && self.selected.len() > 1 {
            self.selected.len()
        } else {
            1
        };
        let step = ((r.width() - 18.) / 4.).clamp(16., 20.);
        let top_off = (r.height() - 18.) * 0.5;
        let mut action = None;
        for star in 1..=5 {
            let b = at(r, (star - 1) as f32 * step, top_off, 18., 18.);
            let label = if multi_count > 1 {
                if is_en() {
                    format!("Rate {multi_count} selected photo(s) {star} star(s)")
                } else {
                    format!("为已选 {multi_count} 张评分 {star} 星")
                }
            } else if is_en() {
                format!("Rate {star} star(s)")
            } else {
                format!("评分 {star} 星")
            };
            let hit = target(ui, b, &label, enabled).on_hover_text(label);
            let size = if enabled && hit.hovered() { 15.4 } else { 14. };
            let color = if star <= rating {
                // The shared Lucide sprite only contains the outline.
                let point = |i: i32| {
                    let a = i as f32 * std::f32::consts::PI / 5.;
                    let radius = if i % 2 == 0 { 0.42 } else { 0.225 };
                    b.center() + vec2(a.sin(), -a.cos()) * (size * radius)
                };
                for i in (0..10).step_by(2) {
                    ui.painter().add(egui::Shape::convex_polygon(
                        vec![b.center(), point(i - 1), point(i), point(i + 1)],
                        p.gold,
                        egui::Stroke::NONE,
                    ));
                }
                p.gold
            } else if enabled {
                p.muted
            } else {
                p.muted.gamma_multiply(0.3)
            };
            paint(
                ui.painter(),
                Rect::from_center_size(b.center(), vec2(size, size)),
                "star",
                color,
            );
            if enabled && hit.clicked() {
                if apply_multi && self.selected.len() > 1 {
                    let targets = self.action_targets(index, len);
                    let next = if targets.iter().all(|&i| doc.rating(i) == star) {
                        0
                    } else {
                        star
                    };
                    let changed = self.set_rating_many(doc, &targets, next);
                    if changed > 0 {
                        ui.ctx().request_repaint();
                        action = Some(Action::ChangedNotice(if next == 0 {
                            if is_en() {
                                format!("Cleared ratings on {changed} photo(s)")
                            } else {
                                format!("已清除 {changed} 张照片的评分")
                            }
                        } else if is_en() {
                            format!("Rated {changed} photo(s) {next} star(s)")
                        } else {
                            format!("已将 {changed} 张照片评为 {next} 星")
                        }));
                    }
                } else {
                    let next = if rating == star { 0 } else { star };
                    if self.set_rating_many(doc, &[index], next) > 0 {
                        ui.ctx().request_repaint();
                        action = Some(Action::Changed);
                    }
                }
            }
        }
        action
    }

    pub(super) fn toolbar(
        &mut self,
        ui: &mut Ui,
        area: Rect,
        p: Palette,
        doc: &mut Document,
        active: usize,
        canvas: &mut Canvas,
    ) -> Option<Action> {
        let mut action = None;
        let y = (area.height() - 24.) * 0.5;

        // Right End: [适应] [1:1] [XX%▾] [🔒] | [◫分屏] [👁原图] | [▾]
        let collapse = at(area, area.width() - 34., y, 24., 24.);
        let (glyph, title) = if self.collapsed {
            ("chevron-up", "展开底部缩略图栏")
        } else {
            ("chevron-down", "收起底部缩略图栏")
        };
        if p.icon_button(ui, collapse, glyph, title).clicked() {
            self.collapsed = !self.collapsed;
            ui.ctx().request_repaint();
        }
        toolbar_divider(ui, area, y, collapse.left() - 5.);

        let compare_w = if is_en() { 126. } else { 114. };
        let compare_rect = Rect::from_min_size(
            egui::pos2(collapse.left() - 10. - compare_w, area.top() + y),
            vec2(compare_w, 24.),
        );
        toolbar_divider(ui, area, y, compare_rect.left() - 5.);

        let zoom_w = 170.;
        let zoom_rect = Rect::from_min_size(
            egui::pos2(compare_rect.left() - 10. - zoom_w, area.top() + y),
            vec2(zoom_w, 24.),
        );
        ui.add_enabled_ui(canvas.size.is_some(), |ui| {
            canvas.zoom_controls(ui, zoom_rect);
            canvas.compare_controls(ui, compare_rect);
        });

        let max_left_x = zoom_rect.left() - 10.;

        // Left / Center-Left: Unified Culling & Filmstrip Flow
        let plus = pill(
            ui,
            p,
            at(area, 10., y, 26., 24.),
            "plus",
            "添加图片或文件夹",
        );
        if let Some(i) = menu(
            ui,
            p,
            plus,
            AboveOrBelow::Above,
            &["导入图片", "导入文件夹"],
            None,
        ) {
            action = import(i == 1);
        }

        let char_w = if is_en() { 7.2 } else { 12. };
        let filter = self.view.filter.label();
        let filter_rect = at(
            area,
            40.,
            y,
            44. + filter.chars().count() as f32 * char_w,
            24.,
        );
        let response = pill(ui, p, filter_rect, "filter", filter);
        if self.is_filtered() {
            ui.painter()
                .rect_stroke(filter_rect, style::R_XS, (1., p.accent), StrokeKind::Inside);
        }
        if let Some(i) = menu(
            ui,
            p,
            response,
            AboveOrBelow::Above,
            &Filter::ALL.map(Filter::label),
            Some(filter),
        ) {
            self.view.filter = Filter::ALL[i];
            self.reveal = true;
        }

        let sort = self.view.sort.label();
        let sort_rect = at(
            filter_rect,
            filter_rect.width() + 4.,
            0.,
            32. + sort.chars().count() as f32 * char_w,
            24.,
        );
        let response = pill(ui, p, sort_rect, "arrow-up-down", sort);
        if let Some(i) = menu(
            ui,
            p,
            response,
            AboveOrBelow::Above,
            &Sort::ALL.map(Sort::label),
            Some(sort),
        ) {
            self.view.sort = Sort::ALL[i];
            self.reveal = true;
        }

        let hidden = self.hidden_selected(doc);
        let selected = self.selected.len();
        let total = doc.project.photos.len();
        let full_count = if is_en() {
            if hidden > 0 {
                format!("{selected} selected ({hidden} hidden) / {total}")
            } else if selected > 1 {
                format!("{selected} / {total} selected")
            } else {
                format!("{total} photos")
            }
        } else if hidden > 0 {
            format!("已选 {selected} 张，含 {hidden} 张已隐藏 / 共 {total} 张")
        } else if selected > 1 {
            format!("已选 {selected} / 共 {total} 张")
        } else {
            format!("共 {total} 张")
        };
        let compact = if is_en() {
            if hidden > 0 {
                format!("{selected}·{hidden}h")
            } else if selected > 1 {
                format!("{selected}/{total}")
            } else {
                format!("{total}")
            }
        } else if hidden > 0 {
            format!("{selected}·隐{hidden}")
        } else if selected > 1 {
            format!("{selected}/{total}")
        } else {
            format!("{total} 张")
        };
        let pill_font = FontId::proportional(11.5);
        let pill_text_w = ui
            .painter()
            .layout_no_wrap(compact.clone(), pill_font.clone(), p.subtle)
            .size()
            .x
            .ceil();
        let count_rect = Rect::from_min_size(
            egui::pos2(sort_rect.right() + 6., area.top() + y + 2.),
            vec2(pill_text_w + 14., 20.),
        );
        let highlighted = hidden > 0 || selected > 1;
        ui.painter().rect_filled(
            count_rect,
            10,
            if highlighted { p.chip_selected_bg } else { p.chip_bg },
        );
        ui.painter().text(
            count_rect.center(),
            Align2::CENTER_CENTER,
            &compact,
            pill_font,
            if highlighted { p.accent } else { p.subtle },
        );
        ui.interact(count_rect, ui.id().with("已选统计"), egui::Sense::hover())
            .on_hover_text(full_count);

        let mut left = count_rect.right();
        let search_w = ((max_left_x - left) * 0.16).clamp(84., 116.);
        if total > 1 && left + 6. + search_w <= max_left_x {
            let search_rect = at(area, left - area.left() + 6., y, search_w, 24.);
            let resp = p.input(
                ui,
                search_rect,
                ui.id().with("strip-search"),
                &mut self.view.search,
                "搜索文件名…",
                false,
            );
            if resp.changed() {
                self.reveal = true;
            }
            left = search_rect.right();
        }

        let stars_w = 90.;
        let flag_w = if is_en() { 44. } else { 36. };
        let flag_step = flag_w + 2.;
        let group_w = flag_step * 3. - 2.;
        let has_photo = doc.project.photos.get(active).is_some();

        if has_photo && left + 13. + stars_w + 6. + group_w <= max_left_x {
            toolbar_divider(ui, area, y, left + 6.);
            let stars_rect = Rect::from_min_size(
                egui::pos2(left + 13., area.top() + y),
                vec2(stars_w, 24.),
            );
            left = stars_rect.right();

            let group_rect = Rect::from_min_size(
                egui::pos2(left + 6., area.top() + y),
                vec2(group_w, 24.),
            );
            left = group_rect.right();

            let flag = Flag::get(doc, active);
            let multi_count = self.selected.len();
            for (i, f) in Flag::ALL.into_iter().enumerate() {
                let r = at(group_rect, i as f32 * flag_step, 0., flag_w, 24.);
                let tip = if multi_count > 1 {
                    if is_en() {
                        format!("Mark {multi_count} selected photo(s) as {}", f.label())
                    } else {
                        format!("将已选 {multi_count} 张标记为「{}」", f.label())
                    }
                } else if is_en() {
                    format!("Mark as {}", f.label())
                } else {
                    format!("标记为「{}」", f.label())
                };
                let hit = target(ui, r, f.label(), true).on_hover_text(tip);
                let is_active = flag == f;
                let color = if is_active {
                    let fill = if p.light { p.raised } else { p.selected };
                    ui.painter().rect_filled(r, style::R_XS, fill);
                    if p.light {
                        ui.painter().rect_stroke(
                            r,
                            style::R_XS,
                            (1., p.line_subtle),
                            StrokeKind::Inside,
                        );
                    }
                    f.color(p)
                } else if hit.hovered() {
                    ui.painter().rect_filled(r, style::R_XS, p.hover);
                    p.text
                } else {
                    p.secondary
                };
                ui.painter().text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    f.label(),
                    if is_active {
                        style::medium_font(ui.ctx(), if is_en() { 11. } else { 12. })
                    } else {
                        FontId::proportional(if is_en() { 11. } else { 12. })
                    },
                    color,
                );
                if hit.clicked() {
                    if multi_count > 1 {
                        let targets = self.action_targets(active, total);
                        let changed = self.set_flag_many(doc, &targets, f);
                        if changed > 0 {
                            action = Some(Action::ChangedNotice(if is_en() {
                                format!("Marked {changed} photo(s) as {}", f.label())
                            } else {
                                format!("已将 {changed} 张照片标记为「{}」", f.label())
                            }));
                            ui.ctx().request_repaint();
                        }
                    } else {
                        action = self.set_flag(doc, active, f).or(action);
                        ui.ctx().request_repaint();
                    }
                }
            }
            action = self.stars(ui, p, doc, active, stars_rect, true).or(action);
        }

        let auto_w = if is_en() { 72. } else { 60. };
        if total > 1 && left + 6. + auto_w <= max_left_x {
            let auto_rect = at(area, left - area.left() + 6., y, auto_w, 24.);
            let resp = target(ui, auto_rect, tr("自动推进"), true).on_hover_text(tr(
                "评星 (1-5) 或标旗 (P/X/U) 后自动跳转到下一张照片",
            ));
            if self.auto_advance {
                ui.painter()
                    .rect_filled(auto_rect, style::R_XS, p.chip_selected_bg);
                ui.painter().rect_stroke(
                    auto_rect,
                    style::R_XS,
                    (1., p.chip_selected_border),
                    StrokeKind::Inside,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(auto_rect, style::R_XS, p.hover);
            }
            ui.painter().text(
                auto_rect.center(),
                Align2::CENTER_CENTER,
                if is_en() { "Auto" } else { "自动下张" },
                FontId::proportional(11.5),
                if self.auto_advance { p.accent } else { p.secondary },
            );
            if resp.clicked() {
                self.auto_advance = !self.auto_advance;
            }
            left = auto_rect.right();
        }

        let cull_w = if is_en() { 72. } else { 68. };
        if total > 1 && left + 4. + cull_w <= max_left_x {
            let cull_rect = at(area, left - area.left() + 4., y, cull_w, 24.);
            let active_cull = self.culling.is_running() || self.culling.has_results();
            let resp = pill(ui, p, cull_rect, "sparkles", tr("AI 选片"));
            if active_cull {
                ui.painter().rect_stroke(
                    cull_rect,
                    style::R_XS,
                    (1., p.accent),
                    StrokeKind::Inside,
                );
            }
            if resp.clicked() {
                action = Some(Action::AiCull);
            }
            left = cull_rect.right();
        }

        let stack_w = if is_en() { 54. } else { 62. };
        if self.view.has_companion_pairs() && left + 4. + stack_w <= max_left_x {
            let stack_rect = at(area, left - area.left() + 4., y, stack_w, 24.);
            let resp = target(ui, stack_rect, tr("折叠 RAW+JPG"), true).on_hover_text(tr(
                "合并同目录同名 RAW 与伴生 JPEG（点击切换显示全部）",
            ));
            if self.view.stack_raw_jpeg {
                ui.painter()
                    .rect_filled(stack_rect, style::R_XS, p.chip_selected_bg);
            } else if resp.hovered() {
                ui.painter().rect_filled(stack_rect, style::R_XS, p.hover);
            }
            ui.painter().text(
                stack_rect.center(),
                Align2::CENTER_CENTER,
                if is_en() { "RAW+J" } else { "折叠R+J" },
                FontId::proportional(11.),
                if self.view.stack_raw_jpeg { p.accent } else { p.secondary },
            );
            if resp.clicked() {
                self.view.stack_raw_jpeg = !self.view.stack_raw_jpeg;
                self.reveal = true;
            }
            left = stack_rect.right();
        }

        if selected > 1 {
            let sync_w = if is_en() { 58. } else { 54. };
            if left + 6. + sync_w <= max_left_x {
                let sync = at(area, left - area.left() + 6., y, sync_w, 24.);
                if pill(ui, p, sync, "copy-check", "同步")
                    .on_hover_text(tr("批量同步当前照片参数  Ctrl + Shift + S"))
                    .clicked()
                {
                    action = Some(Action::Sync);
                }
                left = sync.right();
            }
            let exp_w = if is_en() { 56. } else { 48. };
            if left + 4. + exp_w <= max_left_x {
                let exp_rect = at(area, left - area.left() + 4., y, exp_w, 24.);
                let resp = target(ui, exp_rect, "导出", true).on_hover_text(if is_en() {
                    format!("Export {selected} selected photo(s)  Ctrl + E")
                } else {
                    format!("导出已选 {selected} 张照片  Ctrl + E")
                });
                ui.painter().rect_filled(
                    exp_rect,
                    style::R_XS,
                    if resp.hovered() {
                        p.hover
                    } else {
                        p.chip_selected_bg
                    },
                );
                ui.painter().text(
                    exp_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("导出"),
                    style::medium_font(ui.ctx(), 11.5),
                    p.accent,
                );
                if resp.clicked() {
                    action = Some(Action::Export);
                }
            }
        }

        action
    }
}

fn toolbar_divider(ui: &Ui, area: Rect, y: f32, x: f32) {
    line(
        ui,
        egui::pos2(x, area.top() + y + 4.),
        egui::pos2(x, area.top() + y + 20.),
    );
}
