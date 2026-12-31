use super::{Action, Document, Filmstrip, Filter, Flag, Sort};
use crate::{
    i18n::{is_en, tr, tr_str},
    icons::paint,
    library::widgets::{target, text, truncate, Palette},
    widgets::at,
};
use egui::{self, pos2, vec2, AboveOrBelow, Align2, FontId, Rect, Response, StrokeKind, Ui};
use pm_render_contract::RenderExtent;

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
            .rect_stroke(anchor.rect, 4, (1., p.accent), StrokeKind::Inside);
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
        egui::CornerRadius::same(if importing { 8 } else { 4 });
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
        ui.painter().rect_filled(r, 5, p.hover);
    }
    if icon == "plus" {
        paint(ui.painter(), at(r, 6., 4., 16., 16.), icon, p.text);
        response.on_hover_text(tr_str(label).as_ref())
    } else {
        paint(ui.painter(), at(r, 7., 5., 14., 14.), icon, p.secondary);
        text(ui, r.left_center() + vec2(26., 0.), label, 13., p.secondary);
        if icon == "filter" {
            paint(
                ui.painter(),
                at(r, r.width() - 17., 6., 12., 12.),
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
        let mut action = None;
        for star in 1..=5 {
            let b = at(r, (star - 1) as f32 * 20., 0., 18., 18.);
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
        size: Option<RenderExtent>,
    ) -> Option<Action> {
        let mut action = None;
        let y = (area.height() - 24.) * 0.5;
        let plus = pill(
            ui,
            p,
            at(area, 12., y, 28., 24.),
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

        let char_w = if is_en() { 7.5 } else { 13. };
        let filter = self.view.filter.label();
        let filter_rect = at(
            area,
            46.,
            y,
            50. + filter.chars().count() as f32 * char_w,
            24.,
        );
        let response = pill(ui, p, filter_rect, "filter", filter);
        if self.is_filtered() {
            ui.painter()
                .rect_stroke(filter_rect, 5, (1., p.accent), StrokeKind::Inside);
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
            filter_rect.width() + 6.,
            0.,
            36. + sort.chars().count() as f32 * char_w,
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
                format!("{selected} sel · {hidden} hid")
            } else if selected > 1 {
                format!("{selected}/{total}")
            } else {
                format!("{total}")
            }
        } else if hidden > 0 {
            format!("已选 {selected} · 隐藏 {hidden}")
        } else if selected > 1 {
            format!("已选 {selected}/{total}")
        } else {
            format!("{total} 张")
        };
        let label = if area.width() < 900. {
            &compact
        } else {
            &full_count
        };
        let count_rect = text(
            ui,
            sort_rect.right_center() + vec2(10., 0.),
            label,
            12.,
            if hidden > 0 || selected > 1 {
                p.accent
            } else {
                p.subtle
            },
        );
        ui.interact(count_rect, ui.id().with("已选统计"), egui::Sense::hover())
            .on_hover_text(full_count);
        let mut left = count_rect.right();
        if total > 1 && area.width() >= 920. {
            let search_w = 104.;
            let search_rect = at(area, left - area.left() + 8., y, search_w, 24.);
            let resp = ui.put(
                search_rect,
                egui::TextEdit::singleline(&mut self.view.search)
                    .hint_text(tr("搜索文件名…"))
                    .desired_width(search_w - 8.),
            );
            if resp.changed() {
                self.reveal = true;
            }
            left = search_rect.right();
        }
        if total > 1 && area.width() >= 1060. {
            let auto_w = if is_en() { 88. } else { 78. };
            let auto_rect = at(area, left - area.left() + 6., y, auto_w, 24.);
            let resp = target(ui, auto_rect, tr("自动推进"), true).on_hover_text(tr(
                "评星 (1-5) 或标旗 (P/X/U) 后自动跳转到下一张照片",
            ));
            if self.auto_advance {
                ui.painter().rect_filled(auto_rect, 5, p.selected);
            } else if resp.hovered() {
                ui.painter().rect_filled(auto_rect, 5, p.hover);
            }
            ui.painter().text(
                auto_rect.center(),
                Align2::CENTER_CENTER,
                tr("自动下张"),
                FontId::proportional(11.5),
                if self.auto_advance { p.accent } else { p.secondary },
            );
            if resp.clicked() {
                self.auto_advance = !self.auto_advance;
            }
            left = auto_rect.right();
        }
        if total > 1 && area.width() >= 1180. {
            let cull_w = if is_en() { 68. } else { 66. };
            let cull_rect = at(area, left - area.left() + 6., y, cull_w, 24.);
            let active_cull = self.culling.is_running() || self.culling.has_results();
            let resp = pill(ui, p, cull_rect, "sparkles", tr("AI 选片"));
            if active_cull {
                ui.painter().rect_stroke(cull_rect, 5, (1., p.accent), StrokeKind::Inside);
            }
            if resp.clicked() {
                action = Some(Action::AiCull);
            }
            left = cull_rect.right();
        }
        if total > 1 && area.width() >= 860. {
            let wide = area.width() >= 1100.;
            let w = if is_en() {
                if wide { 114. } else { 66. }
            } else if wide {
                90.
            } else {
                62.
            };
            let sync = at(area, left - area.left() + 8., y, w, 24.);
            if pill(
                ui,
                p,
                sync,
                "copy-check",
                if wide { "同步配置" } else { "同步" },
            )
            .on_hover_text(tr("批量同步当前照片参数  Ctrl + Shift + S"))
            .clicked()
            {
                action = Some(Action::Sync);
            }
            left = sync.right();
        }
        if selected > 1 && area.width() >= 1020. {
            let exp_w = if is_en() { 58. } else { 52. };
            let exp_rect = at(area, left - area.left() + 6., y, exp_w, 24.);
            let resp = target(ui, exp_rect, "导出", true).on_hover_text(if is_en() {
                format!("Export {selected} selected photo(s)  Ctrl + E")
            } else {
                format!("导出已选 {selected} 张照片  Ctrl + E")
            });
            ui.painter().rect_filled(
                exp_rect,
                5,
                if resp.hovered() { p.hover } else { p.selected },
            );
            ui.painter().text(
                exp_rect.center(),
                Align2::CENTER_CENTER,
                tr("导出"),
                FontId::proportional(12.),
                p.accent,
            );
            if resp.clicked() {
                action = Some(Action::Export);
            }
            left = exp_rect.right();
        }
        let collapse = at(area, area.width() - 36., y, 24., 24.);
        let (glyph, title) = if self.collapsed {
            ("chevron-up", "展开底部缩略图栏")
        } else {
            ("chevron-down", "收起底部缩略图栏")
        };
        let toggle = p.icon_button(ui, collapse, glyph, title);
        if toggle.clicked() {
            self.collapsed = !self.collapsed;
            ui.ctx().request_repaint();
        }

        let flag_w = if is_en() { 58. } else { 44. };
        let flag_step = flag_w + 2.;
        let group_w = flag_step * 3.;
        let group = at(collapse, -(group_w + 9.), -2., group_w, 28.);
        let stars = at(group, -120., 5., 98., 18.);
        if let Some(photo) = doc.project.photos.get(active) {
            let room = (stars.left() - left - 32.).max(0.);
            if room >= 100. {
                let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
                let info = if let Some(s) = size.filter(|_| room >= 240.) {
                    let mut info = format!("{}×{}", s.width, s.height);
                    if let Some(iso) = photo
                        .path
                        .to_str()
                        .and_then(|k| doc.project.meta.get(k))
                        .and_then(|m| m.get("iso"))
                    {
                        if let Some(value) = iso.as_str().filter(|s| !s.is_empty()) {
                            info.push_str(&format!(" · ISO {value}"));
                        } else if let Some(value) = iso.as_u64().filter(|&v| v > 0) {
                            info.push_str(&format!(" · ISO {value}"));
                        }
                    }
                    info
                } else {
                    String::new()
                };
                let font = FontId::proportional(13.);
                let info_width = (info.chars().count() as f32 * 7.5 + 14.).min(room * 0.5);
                let file_width = ui
                    .painter()
                    .layout_no_wrap(name.to_string(), font.clone(), p.text)
                    .size()
                    .x
                    .ceil()
                    .min(room - info_width);
                let start = (area.center().x - (file_width + info_width) / 2.)
                    .clamp(left + 16., stars.left() - 15. - file_width - info_width);
                let file = Rect::from_min_size(pos2(start, area.top() + y), vec2(file_width, 24.));
                truncate(ui, file, &name, font, p.text);
                ui.interact(file, ui.id().with("file"), egui::Sense::hover())
                    .on_hover_text(name.as_ref());
                if !info.is_empty() {
                    truncate(
                        ui,
                        at(file, file.width() + 14., 0., info_width - 14., 24.),
                        &info,
                        FontId::proportional(12.),
                        p.subtle,
                    );
                }
            }
            let flag = Flag::get(doc, active);
            let multi_count = self.selected.len();
            for (i, f) in Flag::ALL.into_iter().enumerate() {
                let r = at(group, i as f32 * flag_step, 0., flag_w, 28.);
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
                let color = if flag == f {
                    ui.painter().rect_filled(
                        r,
                        4,
                        if p.light { p.inset } else { p.raised },
                    );
                    f.color(p)
                } else if hit.hovered() {
                    p.text
                } else {
                    p.muted
                };
                ui.painter().text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    f.label(),
                    FontId::proportional(if is_en() { 11.5 } else { 13. }),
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
        }
        self.stars(ui, p, doc, active, stars, true).or(action)
    }
}
