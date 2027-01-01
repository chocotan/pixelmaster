//! Card hit targets, popup actions and swatch rendering.
use super::{is_en, tr, tr_str, CardAction, EditPreset, PresetEntry};
use crate::{
    icons,
    library::widgets::{truncate, Palette},
    style,
    widgets::editing_text,
};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, FontId, Rect, Sense, Stroke, StrokeKind,
    Ui,
};

pub(super) fn render_preset_card(
    ui: &mut Ui,
    p: Palette,
    entry: &PresetEntry,
    active: bool,
    favorite: bool,
    thumb: Option<egui::load::SizedTexture>,
    selected_count: usize,
) -> (bool, Option<CardAction>) {
    let id = entry.id();
    let preset = entry.preset();
    let width = ui.available_width();
    let height = if entry.is_builtin() { 40. } else { 48. };
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());

    // Reserve right-hand non-overlapping action hitboxes (Favorite star + More menu).
    let more_rect = Rect::from_min_size(
        pos2(rect.right() - 26., rect.center().y - 11.),
        vec2(22., 22.),
    );
    let fav_rect = Rect::from_min_size(
        pos2(more_rect.left() - 24., rect.center().y - 11.),
        vec2(22., 22.),
    );
    let main_rect = rect.with_max_x(fav_rect.left() - 4.);

    let main_resp = ui
        .interact(
            main_rect,
            ui.id().with(("preset-card", &id)),
            Sense::click(),
        )
        .on_hover_cursor(CursorIcon::PointingHand);
    main_resp.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            active,
            tr_str(&preset.name).as_ref(),
        )
    });
    let card_hovered = ui.rect_contains_pointer(rect);

    let bg = if active {
        p.chip_selected_bg
    } else if card_hovered {
        p.hover
    } else {
        p.chip_bg
    };
    let border = if active {
        Stroke::new(1.0_f32, p.chip_selected_border)
    } else if p.light {
        Stroke::new(
            1.0_f32,
            if card_hovered {
                p.strong
            } else {
                p.line_subtle
            },
        )
    } else {
        Stroke::NONE
    };
    ui.painter()
        .rect(rect, style::R_MD, bg, border, StrokeKind::Inside);

    // Visual preview swatch on the left (46x32).
    let swatch_rect = Rect::from_min_size(
        pos2(rect.left() + 8., rect.center().y - 16.),
        vec2(46., 32.),
    );
    paint_preset_swatch(ui, p, swatch_rect, entry, thumb);

    paint_card_text(
        ui,
        p,
        rect,
        entry,
        active,
        swatch_rect.right(),
        fav_rect.left(),
    );

    let mut action = None;
    if main_resp.clicked() {
        action = Some(CardAction::Apply {
            id: id.clone(),
            preset: preset.clone(),
        });
    }

    // Push per-card ID scope so `p.icon_button` (and popup IDs) never collide across cards.
    ui.push_id(&id, |ui| {
        // Favorite toggle button (always visible if favorited or hovered).
        let favorite_label = if favorite { tr("取消收藏") } else { tr("收藏预设") };
        let fav_resp = ui
            .interact(fav_rect, ui.id().with("preset-fav"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(favorite_label);
        fav_resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), favorite_label)
        });
        if favorite || card_hovered || fav_resp.hovered() {
            let star_color = if favorite {
                p.gold
            } else if fav_resp.hovered() {
                p.text
            } else {
                p.muted
            };
            icons::paint(ui.painter(), fav_rect.shrink(4.), "star", star_color);
        }
        if fav_resp.clicked() {
            action = Some(CardAction::ToggleFavorite(entry.clone()));
        }

        // Overflow / Context menu (`⋯` button OR right-click anywhere on the card).
        let more_resp = p.icon_button(ui, more_rect, "ellipsis", "更多预设操作");
        let menu_id = ui.id().with("preset-menu");
        if more_resp.clicked() || main_resp.secondary_clicked() {
            ui.memory_mut(|m| m.toggle_popup(menu_id));
        }
        egui::popup::popup_below_widget(
            ui,
            menu_id,
            &more_resp,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| {
                card_menu(ui, p, entry, &id, selected_count, &mut action);
            },
        );

        // Trigger live hover preview only when hovering main card body (not while interacting with menus/buttons).
        let hover_preview = main_resp.hovered()
            && !fav_resp.hovered()
            && !more_resp.hovered()
            && !editing_text(ui.ctx());
        (hover_preview, action)
    })
    .inner
}

fn card_menu(
    ui: &mut Ui,
    p: Palette,
    entry: &PresetEntry,
    id: &str,
    selected_count: usize,
    action: &mut Option<CardAction>,
) {
    let preset = entry.preset();
    ui.set_min_width(184.);
    if ui.button(tr("应用预设")).clicked() {
        *action = Some(CardAction::Apply {
            id: id.to_owned(),
            preset: preset.clone(),
        });
    }
    if selected_count > 1 && ui.button(tr("应用到已选照片")).clicked() {
        *action = Some(CardAction::BatchApply {
            preset: preset.clone(),
        });
    }
    ui.separator();
    match entry {
        PresetEntry::User { path, preset } => {
            if ui.button(tr("用当前照片更新此预设")).clicked() {
                *action = Some(CardAction::UpdateWithCurrent(path.clone(), preset.clone()));
            }
            if ui.button(tr("重命名 / 修改分类…")).clicked() {
                *action = Some(CardAction::Rename(path.clone(), preset.clone()));
            }
            if ui.button(tr("导出 .pmpreset…")).clicked() {
                *action = Some(CardAction::Export(preset.clone()));
            }
            ui.separator();
            if ui
                .button(egui::RichText::new(tr("删除预设…")).color(p.danger))
                .clicked()
            {
                *action = Some(CardAction::Delete(path.clone()));
            }
        }
        PresetEntry::Builtin(b) => {
            if ui.button(tr("另存为自定义预设")).clicked() {
                *action = Some(CardAction::DuplicateBuiltin(b));
            }
            if ui.button(tr("导出 .pmpreset…")).clicked() {
                *action = Some(CardAction::Export(b.preset.clone()));
            }
        }
    }
}

fn paint_card_text(
    ui: &Ui,
    p: Palette,
    rect: Rect,
    entry: &PresetEntry,
    active: bool,
    swatch_right: f32,
    favorite_left: f32,
) {
    let preset = entry.preset();
    let text_left = swatch_right + 9.;
    let text_right = favorite_left - 4.;
    if entry.is_builtin() {
        let name_rect = rect.with_min_x(text_left).with_max_x(text_right);
        truncate(
            ui,
            name_rect,
            tr_str(&preset.name).as_ref(),
            FontId::proportional(12.5),
            if active { p.accent } else { p.text },
        );
        return;
    }
    let tag = if preset.has_color() && preset.has_beauty() {
        (tr("全能"), p.accent)
    } else if preset.has_beauty() {
        (tr("美颜"), p.success)
    } else {
        (tr("调色"), p.secondary)
    };
    let tag_w = if is_en() { 44. } else { 28. };
    let name_rect = Rect::from_min_max(
        pos2(text_left, rect.top() + 7.),
        pos2((text_right - tag_w - 4.).max(text_left), rect.top() + 24.),
    );
    truncate(
        ui,
        name_rect,
        tr_str(&preset.name).as_ref(),
        FontId::proportional(12.5),
        if active { p.accent } else { p.text },
    );

    let badge_rect =
        Rect::from_min_size(pos2(text_right - tag_w, rect.top() + 8.), vec2(tag_w, 15.));
    ui.painter().rect(
        badge_rect,
        3,
        p.raised,
        Stroke::new(0.75_f32, tag.1.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );
    ui.painter().text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        tag.0,
        FontId::proportional(9.5),
        tag.1,
    );

    let sub_rect = Rect::from_min_max(
        pos2(text_left, rect.top() + 25.),
        pos2(text_right, rect.bottom() - 6.),
    );
    truncate(
        ui,
        sub_rect,
        &entry.summary(),
        FontId::proportional(10.5),
        p.subtle,
    );
}

fn paint_preset_swatch(
    ui: &Ui,
    p: Palette,
    rect: Rect,
    entry: &PresetEntry,
    thumb: Option<egui::load::SizedTexture>,
) {
    let painter = ui.painter();
    let swatch_stroke = if p.light {
        Stroke::new(1.0_f32, p.line_subtle)
    } else {
        Stroke::NONE
    };
    painter.rect(
        rect,
        style::R_XS,
        p.stage,
        swatch_stroke,
        StrokeKind::Inside,
    );

    let preset = entry.preset();
    if preset.has_color() {
        if let Some(tex) = thumb {
            let tint = color_preview_tint(preset);
            let inner = rect.shrink(1.);
            let scale = (inner.size() / tex.size).max_elem();
            let src_uv = if scale > 0. {
                let drawn = tex.size * scale;
                let pad_x = ((drawn.x - inner.width()) / (2. * drawn.x)).clamp(0., 0.45);
                let pad_y = ((drawn.y - inner.height()) / (2. * drawn.y)).clamp(0., 0.45);
                Rect::from_min_max(pos2(pad_x, pad_y), pos2(1. - pad_x, 1. - pad_y))
            } else {
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.))
            };
            painter.add(
                egui::epaint::RectShape::filled(inner, CornerRadius::same(3), tint)
                    .with_texture(tex.id, src_uv),
            );
            // B&W desaturation veil when bwEnabled == 1.
            let is_bw = preset
                .adjustments
                .get("bwEnabled")
                .and_then(serde_json::Value::as_f64)
                .is_some_and(|v| v > 0.5);
            if is_bw {
                painter.rect_filled(inner, 3, Color32::from_rgba_unmultiplied(28, 28, 30, 128));
                painter.text(
                    inner.right_bottom() - vec2(4., 3.),
                    Align2::RIGHT_BOTTOM,
                    "BW",
                    FontId::monospace(8.5),
                    Color32::from_white_alpha(220),
                );
            }
            return;
        }
    }

    // Fallback or pure-Beauty swatch: calibrated 3-tone studio harmony dots.
    let colors = match entry {
        PresetEntry::Builtin(b) => b.swatch_rgb,
        PresetEntry::User { preset, .. } => derive_user_swatch(preset),
    };
    let y = rect.center().y;
    for (i, [r, g, b]) in colors.into_iter().enumerate() {
        let cx = rect.left() + 11. + i as f32 * 12.;
        painter.circle_filled(pos2(cx, y), 5., Color32::from_rgb(r, g, b));
        painter.circle_stroke(
            pos2(cx, y),
            5.,
            Stroke::new(0.75_f32, Color32::from_white_alpha(70)),
        );
    }
}

fn color_preview_tint(preset: &EditPreset) -> Color32 {
    let get = |k: &str| {
        preset
            .adjustments
            .get(k)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0) as f32
    };
    let ev = get("exposure").clamp(-1.5, 1.5);
    let temp = get("temperature").clamp(-50.0, 50.0) / 100.0;
    let tint = get("tint").clamp(-50.0, 50.0) / 100.0;
    let gain = (1.0 + ev * 0.22).clamp(0.72, 1.15);
    let r = (255.0 * (gain * (1.0 + temp * 0.28 + tint * 0.12)).clamp(0.65, 1.0)) as u8;
    let g = (255.0 * (gain * (1.0 - tint * 0.14)).clamp(0.65, 1.0)) as u8;
    let b = (255.0 * (gain * (1.0 - temp * 0.30 + tint * 0.10)).clamp(0.65, 1.0)) as u8;
    Color32::from_rgb(r, g, b)
}

fn derive_user_swatch(preset: &EditPreset) -> [[u8; 3]; 3] {
    if preset.has_beauty() && !preset.has_color() {
        [[246, 214, 200], [224, 174, 158], [182, 136, 126]]
    } else if preset.has_beauty() {
        [[242, 212, 194], [206, 176, 132], [116, 142, 166]]
    } else {
        let tint = color_preview_tint(preset);
        [
            [tint.r(), tint.g(), tint.b()],
            [
                tint.r().saturating_sub(42),
                tint.g().saturating_sub(42),
                tint.b().saturating_sub(36),
            ],
            [
                tint.r().saturating_sub(96),
                tint.g().saturating_sub(96),
                tint.b().saturating_sub(88),
            ],
        ]
    }
}
