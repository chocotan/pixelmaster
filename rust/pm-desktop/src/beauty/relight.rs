//! 3D Portrait Relighting inspector section, interactive hemisphere light ball, and canvas 2.5D gizmo.
use crate::{
    adjust,
    i18n::{is_en, tr},
    library::widgets::Palette,
    style,
};
use egui::{
    pos2, vec2, Align2, Color32, CursorIcon, FontId, Id, Pos2, Rect, Sense, Shape, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};
use pm_engine::{
    apply_relight_preset,
    crop::{CropFrame, SourceSize},
    relight_light_linear_rgb, AdjustParams, RelightSlot,
};
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::Path,
    time::Instant,
};

const GIZMO_VISIBLE_ID: &str = "pm-relight-gizmo";
const GIZMO_CAPTURE_ID: &str = "pm-relight-gizmo-capture";
const GIZMO_DRAG_ID: &str = "pm-relight-gizmo-drag";
const SPHERE_TEX_ID: &str = "pm-relight-sphere-tex";
const SPHERE_HASH_ID: &str = "pm-relight-sphere-hash";
const SPHERE_SIZE: f32 = 144.0;
const SPHERE_TEX_PX: usize = 128;
const MIN_HANDLE_SEPARATION_PX: f32 = 29.0;

const PRESETS: [(u8, &str); 6] = [
    (1, "伦勃朗光"),
    (2, "蝴蝶光"),
    (3, "双侧轮廓"),
    (4, "眼神补光"),
    (5, "落日暖金"),
    (6, "赛博双色"),
];

fn slot_labels() -> &'static [&'static str; 4] {
    if is_en() {
        &["Key", "Fill", "Rim", "Ambient"]
    } else {
        &["主光", "辅光", "轮廓", "氛围"]
    }
}

fn kind_labels() -> &'static [&'static str; 4] {
    if is_en() {
        &["Point", "Spot", "Softbox", "Rim"]
    } else {
        &["点光", "聚光", "柔光", "轮廓"]
    }
}

const HUE_TRACK_COLORS: [u32; 7] = [
    0xDC7A7A, 0xDCB47A, 0x9ED07A, 0x7AD0C6, 0x7A9AD8, 0xBE7AD8, 0xDC7A7A,
];

const QUICK_COLOR_CHIPS: [(&str, f32, u32); 6] = [
    ("暖金", 32.0, 0xF2A65A),
    ("珊瑚粉", 348.0, 0xEF6B88),
    ("玫红", 325.0, 0xE558B2),
    ("电光蓝", 215.0, 0x4B8DF8),
    ("赛博青", 185.0, 0x3ED4E0),
    ("紫罗兰", 275.0, 0xA66BF5),
];

pub(crate) const SEARCH_KEYWORDS: &[&str] = &[
    "3d",
    "打光",
    "人像打光",
    "伦勃朗",
    "蝴蝶光",
    "轮廓光",
    "补光",
    "赛博",
    "落日",
    "relight",
    "lighting",
    "rembrandt",
    "butterfly",
    "rim",
    "catchlight",
    "golden",
    "hour",
    "cyber",
    "色温",
    "彩光",
    "阴影",
    "柔光",
    "点光",
    "聚光",
    "透光",
    "sss",
    "起伏",
    "遮蔽",
    "ao",
    "背景压暗",
    "原光弱化",
    "环境基底",
    "总强度",
    "亮度",
    "距离",
    "kelvin",
    "ambient",
    "shadow",
    "softness",
    "intensity",
    "distance",
];

#[derive(Clone, Copy)]
enum CanvasDrag {
    LightDir {
        slot: usize,
        back_hemisphere: bool,
    },
    LightDist {
        slot: usize,
    },
}

pub(crate) fn gizmo_visible(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(Id::new(GIZMO_VISIBLE_ID)).unwrap_or(true))
}

pub(crate) fn toggle_gizmo(ctx: &egui::Context) {
    let next = !gizmo_visible(ctx);
    ctx.data_mut(|d| d.insert_temp(Id::new(GIZMO_VISIBLE_ID), next));
}

pub(crate) fn is_gizmo_capturing_pointer(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(Id::new(GIZMO_CAPTURE_ID)).unwrap_or(false))
}

pub(crate) fn clear_gizmo_capture(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(Id::new(GIZMO_CAPTURE_ID), false));
}

pub(crate) fn badge_count(p: &AdjustParams) -> usize {
    if p.is_relight_active() {
        p.relight_lights
            .iter()
            .filter(|l| l.enabled && l.intensity > 1e-3)
            .count()
            .max(1)
    } else if p.relight_enabled {
        1
    } else {
        0
    }
}

fn auto_enable_relight(p: &mut AdjustParams, set_amount: bool) {
    p.relight_enabled = true;
    if set_amount && p.relight_amount <= 1e-3 {
        p.relight_amount = 100.0;
    }
    if !p.relight_lights.iter().any(|l| l.enabled) {
        let active = (p.relight_active_slot as usize).min(3);
        p.relight_lights[active].enabled = true;
        if p.relight_lights[active].intensity <= 1e-3 {
            p.relight_lights[active].intensity = 100.0;
        }
    }
}

pub(super) fn render_section(
    ui: &mut Ui,
    photo_path: &Path,
    p: &mut AdjustParams,
    comparing: bool,
) -> Option<&'static str> {
    let mut changed = None;
    let count = badge_count(p);
    let reset = adjust::section_with_bypass_params(
        ui,
        photo_path,
        p,
        "3D 人像打光",
        false,
        count,
        AdjustParams::reset_relight,
        |ui, p| {
            changed = render_body(ui, p, comparing);
        },
    );
    if reset && (count != 0 || p.is_relight_active() || p.relight_enabled) && !comparing {
        p.reset_relight();
        changed = Some("3D 人像打光");
    }
    changed
}

pub(super) fn render_body(
    ui: &mut Ui,
    p: &mut AdjustParams,
    comparing: bool,
) -> Option<&'static str> {
    let mut changed = None;
    let palette = Palette::get(ui.ctx());

    ui.push_id("relight-3d-body", |ui| {
        // 1. Top bar: Master enable switch + [画布控光 (H)] toggle pill
        let top_rect = ui.allocate_space(vec2(ui.available_width(), 30.)).1;
        let pill_w = if is_en() { 112. } else { 96. };
        let switch_rect =
            top_rect.with_max_x((top_rect.right() - pill_w - 8.).max(top_rect.left() + 80.));
        let pill_rect = Rect::from_min_size(
            pos2(top_rect.right() - pill_w, top_rect.center().y - 12.),
            vec2(pill_w, 24.),
        );
        let mut sw_ui = ui.new_child(egui::UiBuilder::new().max_rect(switch_rect));
        if comparing {
            sw_ui.disable();
        }
        let mut master = p.relight_enabled;
        if adjust::switch(&mut sw_ui, "启用 3D 打光", &mut master, None) && !comparing {
            p.relight_enabled = master;
            if master {
                auto_enable_relight(p, true);
            }
            changed = Some("启用 3D 打光");
        }

        let gizmo_on = gizmo_visible(ui.ctx());
        let gizmo_resp = palette
            .option_pill(
                ui,
                pill_rect,
                "画布控光 (H)",
                gizmo_on && p.is_relight_active(),
                p.is_relight_active() && !comparing,
            )
            .on_hover_text(tr("在画面上显示或隐藏 2.5D 灯光控制手柄 (快捷键 H)"));
        if gizmo_resp.clicked() && p.is_relight_active() && !comparing {
            toggle_gizmo(ui.ctx());
        }

        ui.add_space(6.);

        // 2. 6 Studio Presets (3x2 grid of p.option_pill)
        let preset_hdr = ui.allocate_space(vec2(ui.available_width(), 18.)).1;
        ui.painter().text(
            preset_hdr.left_center(),
            Align2::LEFT_CENTER,
            tr("布光预设"),
            FontId::proportional(11.),
            palette.subtle,
        );
        ui.add_space(3.);
        let gap = 4.0;
        let cell_w = ((ui.available_width() - gap * 2.0) / 3.0).max(24.0);
        for row in PRESETS.chunks(3) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(gap, 0.);
                for &(id, label) in row {
                    let rect = ui.allocate_space(vec2(cell_w, 25.)).1;
                    let selected = p.relight_enabled && p.relight_preset == id;
                    if palette
                        .option_pill(ui, rect, label, selected, !comparing)
                        .clicked()
                        && !comparing
                    {
                        apply_relight_preset(p, id);
                        changed = Some(label);
                    }
                }
            });
            ui.add_space(4.);
        }

        ui.add_space(4.);
        adjust::divider(ui, 0.);
        ui.add_space(6.);

        // Keep light sphere, sliders, and quick-color controls interactive whenever !comparing (zero dead-click).
        ui.add_enabled_ui(!comparing, |ui| {
            // 3. 4 Light Layer Slots (4-tab selector + active colored dots + per-slot enable switch)
            let mut active_slot = (p.relight_active_slot as usize).min(3);
            let seg_rect = ui.allocate_space(vec2(ui.available_width(), 28.)).1;
            if palette.segmented(
                ui,
                seg_rect,
                ui.id().with("relight-slot-tabs"),
                slot_labels(),
                &mut active_slot,
            ) {
                p.relight_active_slot = active_slot as u8;
            }
            let inner = seg_rect.shrink(2.0);
            let seg_w = inner.width() / 4.0;
            for (i, slot) in p.relight_lights.iter().enumerate() {
                let right = if i == 3 {
                    inner.right()
                } else {
                    inner.left() + (i + 1) as f32 * seg_w
                };
                let dot_pos = pos2(right - 7.0, inner.top() + 7.0);
                if slot.enabled && slot.intensity > 1e-3 {
                    let c = light_swatch_color32(slot);
                    ui.painter().circle(
                        dot_pos,
                        3.2,
                        c,
                        Stroke::new(0.75_f32, palette.line_subtle),
                    );
                } else {
                    ui.painter()
                        .circle_stroke(dot_pos, 2.5, Stroke::new(1.0_f32, palette.muted));
                }
            }

            ui.add_space(4.);
            {
                let mut slot_enabled = p.relight_lights[active_slot].enabled;
                if adjust::switch(ui, "启用当前灯", &mut slot_enabled, None) {
                    p.relight_lights[active_slot].enabled = slot_enabled;
                    if slot_enabled {
                        if p.relight_lights[active_slot].intensity <= 1e-3 {
                            p.relight_lights[active_slot].intensity = 100.0;
                        }
                        auto_enable_relight(p, true);
                    }
                    changed = Some("启用当前灯");
                }
            }

            ui.add_space(4.);

            // 4. Interactive 3D Hemisphere Light Ball (144x144px inside p.inset R_MD well)
            if render_light_ball(ui, palette, p, active_slot, !comparing) {
                changed = Some("3D 打光位置");
            }

            ui.add_space(6.);

            // 5. Active Light Controls
            let active_slot = (p.relight_active_slot as usize).min(3);
            let defaults = AdjustParams::default().relight_lights[active_slot];

            let type_hdr = ui.allocate_space(vec2(ui.available_width(), 18.)).1;
            ui.painter().text(
                type_hdr.left_center(),
                Align2::LEFT_CENTER,
                tr("灯光类型"),
                FontId::proportional(12.),
                palette.secondary,
            );
            ui.add_space(2.);
            let kind_rect = ui.allocate_space(vec2(ui.available_width(), 26.)).1;
            let mut kind_idx = (p.relight_lights[active_slot].kind.clamp(1, 4) - 1) as usize;
            if palette.segmented(
                ui,
                kind_rect,
                ui.id().with("relight-light-kind"),
                kind_labels(),
                &mut kind_idx,
            ) {
                p.relight_lights[active_slot].kind = (kind_idx + 1) as u8;
                p.relight_lights[active_slot].enabled = true;
                if p.relight_lights[active_slot].intensity <= 1e-3 {
                    p.relight_lights[active_slot].intensity = 100.0;
                }
                auto_enable_relight(p, true);
                changed = Some("灯光类型");
            }
            ui.add_space(4.);

            let kelvin_colors: &[u32] = if palette.light {
                &[0xD49448, 0xB8BDC7, 0x7A9ED6, 0x5B82C4]
            } else {
                &[0x9A6B28, 0x6E6E77, 0x4E6894, 0x2E4C80]
            };

            ui.push_id(("relight-slot-sliders", active_slot), |ui| {
                let mut slot = p.relight_lights[active_slot];
                let mut slot_edited = false;
                if adjust::beauty_slider(
                    ui,
                    "亮度",
                    &mut slot.intensity,
                    0.0..=200.0,
                    defaults.intensity,
                    comparing,
                    None,
                ) {
                    if slot.intensity > 1e-3 {
                        slot.enabled = true;
                        p.relight_lights[active_slot] = slot;
                        auto_enable_relight(p, true);
                    } else {
                        p.relight_lights[active_slot] = slot;
                    }
                    changed = Some("亮度");
                }
                if adjust::slider(
                    ui,
                    "距离",
                    &mut slot.distance,
                    0.3..=3.0,
                    defaults.distance,
                    2,
                ) {
                    slot_edited = true;
                    changed = Some("距离");
                }
                if adjust::beauty_slider_colored(
                    ui,
                    "色温",
                    &mut slot.kelvin,
                    2000.0..=10000.0,
                    defaults.kelvin,
                    kelvin_colors,
                    comparing,
                    None,
                ) {
                    slot_edited = true;
                    changed = Some("色温");
                }
                if adjust::beauty_slider(
                    ui,
                    "彩光浓度",
                    &mut slot.color_sat,
                    0.0..=100.0,
                    defaults.color_sat,
                    comparing,
                    None,
                ) {
                    slot_edited = true;
                    changed = Some("彩光浓度");
                }
                if adjust::beauty_slider_colored(
                    ui,
                    "彩光色相",
                    &mut slot.color_hue,
                    0.0..=360.0,
                    defaults.color_hue,
                    &HUE_TRACK_COLORS,
                    comparing,
                    None,
                ) {
                    slot_edited = true;
                    changed = Some("彩光色相");
                }

                // 6 quick color chips
                ui.add_space(2.);
                let chip_gap = 4.0;
                let chip_w = ((ui.available_width() - chip_gap * 5.0) / 6.0).max(20.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = vec2(chip_gap, 0.);
                    for &(name, hue, hex) in &QUICK_COLOR_CHIPS {
                        let rect = ui.allocate_space(vec2(chip_w, 20.)).1;
                        let selected = slot.color_sat > 5.0
                            && angular_diff_deg(slot.color_hue, hue) < 12.0;
                        let resp = ui
                            .interact(rect, ui.id().with(("quick-gel", name)), Sense::click())
                            .on_hover_cursor(CursorIcon::PointingHand)
                            .on_hover_text(tr(name));
                        let fill = if selected {
                            palette.chip_selected_bg
                        } else if resp.hovered() {
                            palette.hover
                        } else {
                            palette.chip_bg
                        };
                        let stroke = if selected {
                            Stroke::new(1.2_f32, palette.chip_selected_border)
                        } else if palette.light {
                            Stroke::new(1.0_f32, palette.line_subtle)
                        } else {
                            Stroke::NONE
                        };
                        ui.painter()
                            .rect(rect, style::R_XS, fill, stroke, StrokeKind::Inside);
                        let swatch = hex_color(hex);
                        let dot_r = if selected { 6.2 } else { 5.2 };
                        ui.painter().circle(
                            rect.center(),
                            dot_r,
                            swatch,
                            Stroke::new(
                                1.0_f32,
                                if selected {
                                    Color32::WHITE
                                } else {
                                    palette.line_subtle
                                },
                            ),
                        );
                        if resp.clicked() {
                            slot.color_hue = hue;
                            if slot.color_sat < 10.0 {
                                slot.color_sat = 65.0;
                            }
                            slot_edited = true;
                            changed = Some("彩光色相");
                        }
                    }
                });
                ui.add_space(4.);

                if adjust::beauty_slider(
                    ui,
                    "阴影强度",
                    &mut slot.shadow,
                    0.0..=100.0,
                    defaults.shadow,
                    comparing,
                    None,
                ) {
                    slot_edited = true;
                    changed = Some("阴影强度");
                }
                if adjust::beauty_slider(
                    ui,
                    "边缘柔和",
                    &mut slot.softness,
                    0.0..=100.0,
                    defaults.softness,
                    comparing,
                    None,
                ) {
                    slot_edited = true;
                    changed = Some("边缘柔和");
                }
                if slot.kind == 2
                    && adjust::beauty_slider(
                        ui,
                        "聚光张角",
                        &mut slot.cone_angle,
                        15.0..=120.0,
                        defaults.cone_angle,
                        comparing,
                        None,
                    )
                {
                    slot_edited = true;
                    changed = Some("聚光张角");
                }

                if slot_edited {
                    slot.enabled = true;
                    if slot.intensity <= 1e-3 {
                        slot.intensity = 100.0;
                    }
                    p.relight_lights[active_slot] = slot;
                    auto_enable_relight(p, true);
                }
            });

            ui.add_space(6.);
            adjust::divider(ui, 0.);
            ui.add_space(6.);

            // 6. Global Controls
            let global_hdr = ui.allocate_space(vec2(ui.available_width(), 18.)).1;
            ui.painter().text(
                global_hdr.left_center(),
                Align2::LEFT_CENTER,
                tr("全局控光"),
                FontId::proportional(11.),
                palette.subtle,
            );
            ui.add_space(2.);

            if adjust::beauty_slider(
                ui,
                "总强度",
                &mut p.relight_amount,
                0.0..=100.0,
                100.0,
                comparing,
                None,
            ) {
                if p.relight_amount > 1e-3 {
                    auto_enable_relight(p, false);
                }
                changed = Some("总强度");
            }
            if adjust::beauty_slider(
                ui,
                "原光弱化",
                &mut p.relight_delight,
                0.0..=100.0,
                25.0,
                comparing,
                None,
            ) {
                auto_enable_relight(p, true);
                changed = Some("原光弱化");
            }
            if adjust::beauty_slider(
                ui,
                "环境基底",
                &mut p.relight_ambient,
                0.0..=200.0,
                85.0,
                comparing,
                None,
            ) {
                auto_enable_relight(p, true);
                changed = Some("环境基底");
            }
            if adjust::beauty_slider(
                ui,
                "背景压暗",
                &mut p.relight_bg_dim,
                0.0..=100.0,
                0.0,
                comparing,
                None,
            ) {
                auto_enable_relight(p, true);
                changed = Some("背景压暗");
            }

            if adjust::disclosure(ui, "材质与立体细节", false) {
                ui.indent("relight-surface-details", |ui| {
                    if adjust::beauty_slider(
                        ui,
                        "皮肤透光 SSS",
                        &mut p.relight_sss,
                        0.0..=100.0,
                        65.0,
                        comparing,
                        None,
                    ) {
                        auto_enable_relight(p, true);
                        changed = Some("皮肤透光 SSS");
                    }
                    if adjust::beauty_slider(
                        ui,
                        "立体起伏度",
                        &mut p.relight_normal_strength,
                        0.0..=200.0,
                        100.0,
                        comparing,
                        None,
                    ) {
                        auto_enable_relight(p, true);
                        changed = Some("立体起伏度");
                    }
                    if adjust::beauty_slider(
                        ui,
                        "立体遮蔽 AO",
                        &mut p.relight_ao,
                        0.0..=100.0,
                        35.0,
                        comparing,
                        None,
                    ) {
                        auto_enable_relight(p, true);
                        changed = Some("立体遮蔽 AO");
                    }
                });
            }
        });
    });

    changed
}

fn render_light_ball(
    ui: &mut Ui,
    palette: Palette,
    p: &mut AdjustParams,
    active_slot: usize,
    enabled: bool,
) -> bool {
    let mut changed = false;
    let well_h = SPHERE_SIZE + 26.0;
    let well_rect = ui.allocate_space(vec2(ui.available_width(), well_h)).1;
    let well_stroke = if palette.light {
        Stroke::new(1.0_f32, palette.line_subtle)
    } else {
        Stroke::NONE
    };
    ui.painter()
        .rect(well_rect, style::R_MD, palette.inset, well_stroke, StrokeKind::Inside);

    let sphere_center = pos2(well_rect.center().x, well_rect.top() + 8.0 + SPHERE_SIZE * 0.5);
    let sphere_radius = SPHERE_SIZE * 0.5;
    let sphere_rect = Rect::from_center_size(sphere_center, Vec2::splat(SPHERE_SIZE));

    // Analytical Phong/SSS preview sphere texture (cached unless lighting or theme changes)
    let tex_id = ensure_sphere_texture(ui.ctx(), palette, p);
    ui.painter().image(
        tex_id,
        sphere_rect,
        Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
        if enabled {
            Color32::WHITE
        } else {
            Color32::from_white_alpha(128)
        },
    );

    // Subtle rim & coordinate crosshairs on the ball
    let guide_color = if palette.light {
        Color32::from_black_alpha(38)
    } else {
        Color32::from_white_alpha(34)
    };
    let rim_color = if palette.light {
        palette.strong
    } else {
        palette.line_subtle
    };
    ui.painter()
        .circle_stroke(sphere_center, sphere_radius, Stroke::new(1.0_f32, rim_color));
    ui.painter().hline(
        (sphere_center.x - sphere_radius + 4.)..=(sphere_center.x + sphere_radius - 4.),
        sphere_center.y,
        Stroke::new(0.75_f32, guide_color),
    );
    ui.painter().vline(
        sphere_center.x,
        (sphere_center.y - sphere_radius + 4.)..=(sphere_center.y + sphere_radius - 4.),
        Stroke::new(0.75_f32, guide_color),
    );

    let ball_id = ui.id().with("relight-sphere-ball");
    let resp = ui
        .interact(
            sphere_rect,
            ball_id,
            if enabled {
                Sense::click_and_drag()
            } else {
                Sense::hover()
            },
        )
        .on_hover_cursor(if enabled {
            CursorIcon::Grab
        } else {
            CursorIcon::Default
        })
        .on_hover_text(tr("拖动光球调整照射方向，点击编号切换灯光，双击重置位置"));

    // Compute projected marker positions for all enabled lights
    let mut marker_positions = [None; 4];
    for (i, slot) in p.relight_lights.iter().enumerate() {
        if !slot.enabled || slot.intensity <= 1e-3 {
            continue;
        }
        let dir = angles_to_dir(slot.azimuth, slot.elevation);
        let mpos = pos2(
            sphere_center.x + dir[0] * (sphere_radius - 8.0),
            sphere_center.y - dir[1] * (sphere_radius - 8.0),
        );
        marker_positions[i] = Some((mpos, dir[2] < 0.0));
    }

    // Handle pointer interaction (click marker to switch slot, double-click to reset with coalesced Undo, Shoemake drag)
    if enabled {
        let prev_pt_id = ball_id.with("prev-pt");
        let back_drag_id = ball_id.with("back-drag");
        if resp.double_clicked() {
            let cur_slot = (p.relight_active_slot as usize).min(3);
            let def = AdjustParams::default().relight_lights[cur_slot];
            p.relight_lights[cur_slot].azimuth = def.azimuth;
            p.relight_lights[cur_slot].elevation = def.elevation;
            p.relight_lights[cur_slot].distance = def.distance;
            let now = Instant::now();
            ui.data_mut(|d| {
                d.insert_temp(Id::new("parameter-change"), now);
                d.remove::<Instant>(Id::new("slider-defer-commit"));
            });
            changed = true;
        } else if resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if let Some(hit) = hit_sphere_marker(&marker_positions, pos, active_slot) {
                    p.relight_active_slot = hit as u8;
                }
                let cur_slot = (p.relight_active_slot as usize).min(3);
                let back = angles_to_dir(
                    p.relight_lights[cur_slot].azimuth,
                    p.relight_lights[cur_slot].elevation,
                )[2] < 0.0;
                ui.ctx().data_mut(|d| {
                    d.insert_temp(prev_pt_id, pos);
                    d.insert_temp(back_drag_id, back);
                });
            }
        } else if resp.dragged() {
            if let Some(curr) = resp.interact_pointer_pos() {
                let prev = ui
                    .ctx()
                    .data(|d| d.get_temp::<Pos2>(prev_pt_id))
                    .unwrap_or(curr);
                let back_drag = ui
                    .ctx()
                    .data(|d| d.get_temp::<bool>(back_drag_id))
                    .unwrap_or(false);
                if curr.distance(prev) > 0.05 {
                    let v0 = shoemake_trackball_vec(prev, sphere_center, sphere_radius, back_drag);
                    let v1 = shoemake_trackball_vec(curr, sphere_center, sphere_radius, back_drag);
                    let cur_slot = (p.relight_active_slot as usize).min(3);
                    let dir = angles_to_dir(
                        p.relight_lights[cur_slot].azimuth,
                        p.relight_lights[cur_slot].elevation,
                    );
                    let rotated = rotate_vec_between(dir, v0, v1, 1.55);
                    let (az, el) = dir_to_angles(rotated);
                    p.relight_lights[cur_slot].azimuth = az;
                    p.relight_lights[cur_slot].elevation = el;
                    p.relight_lights[cur_slot].enabled = true;
                    if p.relight_lights[cur_slot].intensity <= 1e-3 {
                        p.relight_lights[cur_slot].intensity = 100.0;
                    }
                    auto_enable_relight(p, true);
                    let now = Instant::now();
                    ui.data_mut(|d| {
                        d.insert_temp(Id::new("parameter-change"), now);
                        d.remove::<Instant>(Id::new("slider-defer-commit"));
                    });
                    changed = true;
                }
                ui.ctx().data_mut(|d| d.insert_temp(prev_pt_id, curr));
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            }
        } else if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if let Some(hit) = hit_sphere_marker(&marker_positions, pos, active_slot) {
                    p.relight_active_slot = hit as u8;
                } else {
                    let nx = ((pos.x - sphere_center.x) / (sphere_radius - 8.0)).clamp(-1.0, 1.0);
                    let ny = (-(pos.y - sphere_center.y) / (sphere_radius - 8.0)).clamp(-1.0, 1.0);
                    let r2 = nx * nx + ny * ny;
                    let (vx, vy, vz) = if r2 <= 1.0 {
                        (nx, ny, (1.0 - r2).sqrt())
                    } else {
                        let r = r2.sqrt();
                        (nx / r, ny / r, 0.0)
                    };
                    let (az, el) = dir_to_angles([vx, vy, vz]);
                    p.relight_lights[active_slot].azimuth = az;
                    p.relight_lights[active_slot].elevation = el;
                    p.relight_lights[active_slot].enabled = true;
                    if p.relight_lights[active_slot].intensity <= 1e-3 {
                        p.relight_lights[active_slot].intensity = 100.0;
                    }
                    auto_enable_relight(p, true);
                    // Defer commit briefly so a quick double-click reset coalesces into 1 Undo entry.
                    let now = Instant::now();
                    ui.data_mut(|d| {
                        d.insert_temp(Id::new("parameter-change"), now);
                        d.insert_temp(Id::new("slider-defer-commit"), now);
                    });
                    changed = true;
                }
            }
        }
        if !resp.dragged() {
            ui.ctx().data_mut(|d| {
                d.remove::<Pos2>(prev_pt_id);
                d.remove::<bool>(back_drag_id);
            });
        }
    }

    // Paint markers (`1..4`), active slot last so it draws on top
    let cur_active = (p.relight_active_slot as usize).min(3);
    let mut draw_order: Vec<usize> = (0..4).filter(|&i| i != cur_active).collect();
    draw_order.push(cur_active);
    for i in draw_order {
        let Some((mpos, is_back)) = marker_positions[i] else {
            continue;
        };
        let is_active = i == cur_active;
        let color = light_swatch_color32(&p.relight_lights[i]);
        let radius = if is_active { 9.5 } else { 7.5 };
        if is_active {
            ui.painter()
                .circle_stroke(mpos, radius + 2.5, Stroke::new(1.5_f32, palette.accent));
        }
        let num_fg = if is_back {
            let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 150);
            ui.painter().circle(
                mpos,
                radius,
                fill,
                Stroke::new(
                    1.4_f32,
                    if is_active {
                        Color32::WHITE
                    } else {
                        palette.line
                    },
                ),
            );
            let alpha = 150.0 / 255.0;
            let blended = Color32::from_rgb(
                (color.r() as f32 * alpha + palette.inset.r() as f32 * (1.0 - alpha)) as u8,
                (color.g() as f32 * alpha + palette.inset.g() as f32 * (1.0 - alpha)) as u8,
                (color.b() as f32 * alpha + palette.inset.b() as f32 * (1.0 - alpha)) as u8,
            );
            if color_luma(blended) > 0.55 {
                Color32::from_rgb(0x16, 0x16, 0x1A)
            } else {
                Color32::WHITE
            }
        } else {
            ui.painter().circle(
                mpos,
                radius,
                color,
                Stroke::new(
                    1.4_f32,
                    if is_active {
                        Color32::WHITE
                    } else {
                        Color32::from_black_alpha(150)
                    },
                ),
            );
            if color_luma(color) > 0.55 {
                Color32::from_rgb(0x16, 0x16, 0x1A)
            } else {
                Color32::WHITE
            }
        };
        ui.painter().text(
            mpos,
            Align2::CENTER_CENTER,
            (i + 1).to_string(),
            FontId::monospace(if is_active { 10.5 } else { 9.5 }),
            num_fg,
        );
    }

    // Bottom readout strip inside well
    let slot = &p.relight_lights[cur_active];
    let readout = if is_en() {
        format!("Az {:+.0}°  El {:+.0}°", slot.azimuth, slot.elevation)
    } else {
        format!("方位 {:+.0}°  仰角 {:+.0}°", slot.azimuth, slot.elevation)
    };
    ui.painter().text(
        pos2(well_rect.left() + 10.0, well_rect.bottom() - 10.0),
        Align2::LEFT_CENTER,
        readout,
        FontId::monospace(10.5),
        palette.secondary,
    );
    ui.painter().text(
        pos2(well_rect.right() - 10.0, well_rect.bottom() - 10.0),
        Align2::RIGHT_CENTER,
        tr("双击重置位置"),
        FontId::proportional(10.0),
        palette.muted,
    );

    changed
}

fn hit_sphere_marker(
    markers: &[Option<(Pos2, bool)>; 4],
    pos: Pos2,
    active_slot: usize,
) -> Option<usize> {
    if let Some((mpos, _)) = markers[active_slot] {
        if mpos.distance(pos) <= 11.5 {
            return Some(active_slot);
        }
    }
    markers
        .iter()
        .enumerate()
        .filter_map(|(i, m)| Some((i, (*m)?.0.distance(pos))))
        .filter(|&(_, d)| d <= 11.5)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

fn ensure_sphere_texture(ctx: &egui::Context, palette: Palette, p: &AdjustParams) -> egui::TextureId {
    let mut hasher = DefaultHasher::new();
    palette.light.hash(&mut hasher);
    p.relight_ambient.to_bits().hash(&mut hasher);
    p.relight_sss.to_bits().hash(&mut hasher);
    for slot in &p.relight_lights {
        slot.enabled.hash(&mut hasher);
        slot.kind.hash(&mut hasher);
        slot.azimuth.to_bits().hash(&mut hasher);
        slot.elevation.to_bits().hash(&mut hasher);
        slot.distance.to_bits().hash(&mut hasher);
        slot.intensity.to_bits().hash(&mut hasher);
        slot.kelvin.to_bits().hash(&mut hasher);
        slot.color_sat.to_bits().hash(&mut hasher);
        slot.color_hue.to_bits().hash(&mut hasher);
        slot.softness.to_bits().hash(&mut hasher);
    }
    let key = hasher.finish();
    let prev_key = ctx.data(|d| d.get_temp::<u64>(Id::new(SPHERE_HASH_ID)));
    let existing = ctx.data(|d| d.get_temp::<TextureHandle>(Id::new(SPHERE_TEX_ID)));
    if prev_key == Some(key) {
        if let Some(handle) = existing {
            return handle.id();
        }
    }

    let img = render_sphere_image(palette, p);
    let handle = if let Some(mut handle) = existing {
        handle.set(img, TextureOptions::LINEAR);
        handle
    } else {
        ctx.load_texture("relight-sphere", img, TextureOptions::LINEAR)
    };
    let id = handle.id();
    ctx.data_mut(|d| {
        d.insert_temp(Id::new(SPHERE_HASH_ID), key);
        d.insert_temp(Id::new(SPHERE_TEX_ID), handle);
    });
    id
}

fn render_sphere_image(palette: Palette, p: &AdjustParams) -> egui::ColorImage {
    let n = SPHERE_TEX_PX;
    let mut pixels = vec![Color32::TRANSPARENT; n * n];
    let inv_half = 2.0 / n as f32;
    let ambient_scale = (p.relight_ambient / 100.0).clamp(0.0, 2.0);
    let sss = (p.relight_sss / 100.0).clamp(0.0, 1.0);
    let base_albedo = if palette.light {
        [0.48_f32, 0.36, 0.31]
    } else {
        [0.44_f32, 0.33, 0.28]
    };

    struct PreparedLight {
        dir: [f32; 3],
        rgb: [f32; 3],
        power: f32,
        shininess: f32,
        spec_weight: f32,
        is_rim: bool,
    }
    let lights: Vec<PreparedLight> = p
        .relight_lights
        .iter()
        .filter(|s| s.enabled && s.intensity > 1e-3 && s.kind != 0)
        .map(|s| {
            let dir = angles_to_dir(s.azimuth, s.elevation);
            let rgb = relight_light_linear_rgb(s.kelvin, s.color_hue, s.color_sat);
            let power = (s.intensity / 100.0).clamp(0.0, 2.0)
                * (1.15 / s.distance.clamp(0.3, 3.0).powf(0.45));
            let soft = (s.softness / 100.0).clamp(0.0, 1.0);
            let shininess = match s.kind {
                3 => 10.0 + (1.0 - soft) * 18.0,
                2 => 28.0 + (1.0 - soft) * 44.0,
                _ => 20.0 + (1.0 - soft) * 32.0,
            };
            let spec_weight = match s.kind {
                3 => 0.14,
                4 => 0.22,
                _ => 0.28,
            };
            PreparedLight {
                dir,
                rgb,
                power,
                shininess,
                spec_weight,
                is_rim: s.kind == 4,
            }
        })
        .collect();

    for y in 0..n {
        let ny = 1.0 - (y as f32 + 0.5) * inv_half;
        for x in 0..n {
            let nx = (x as f32 + 0.5) * inv_half - 1.0;
            let r2 = nx * nx + ny * ny;
            if r2 >= 1.0 {
                continue;
            }
            let r = r2.sqrt();
            let aa = ((1.0 - r) * (n as f32 * 0.5)).clamp(0.0, 1.0);
            let nz = (1.0 - r2).sqrt();

            // Subtle hemisphere ambient + studio floor bounce
            let sky = 0.5 + 0.5 * ny;
            let amb_factor = (0.09 + 0.08 * sky) * ambient_scale + 0.03;
            let mut lin = [
                base_albedo[0] * amb_factor,
                base_albedo[1] * amb_factor,
                base_albedo[2] * amb_factor,
            ];

            for l in &lights {
                let ndotl_raw = nx * l.dir[0] + ny * l.dir[1] + nz * l.dir[2];
                let ndotl = ndotl_raw.max(0.0);
                let wrap = ((ndotl_raw + 0.38 * sss) / (1.0 + 0.38 * sss)).clamp(0.0, 1.0);
                let sss_term = (wrap - ndotl).max(0.0) * 0.35 * sss;

                // Blinn-Phong half vector with V = (0, 0, 1)
                let hx = l.dir[0];
                let hy = l.dir[1];
                let hz = l.dir[2] + 1.0;
                let hlen = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-5);
                let ndoth = ((nx * hx + ny * hy + nz * hz) / hlen).max(0.0);
                let spec = ndoth.powf(l.shininess) * l.spec_weight * (ndotl > 0.0) as u8 as f32;

                let rim = if l.is_rim {
                    (1.0 - nz).powf(2.2) * (0.45 + 0.55 * (ndotl_raw * 0.5 + 0.5)) * 0.85
                } else {
                    0.0
                };

                let d_w = (ndotl + rim) * l.power;
                lin[0] += l.rgb[0]
                    * (base_albedo[0] * d_w + sss_term * l.power * 1.15 + spec * l.power);
                lin[1] += l.rgb[1]
                    * (base_albedo[1] * d_w + sss_term * l.power * 0.48 + spec * l.power);
                lin[2] += l.rgb[2]
                    * (base_albedo[2] * d_w + sss_term * l.power * 0.30 + spec * l.power);
            }

            // Soft filmic tone-map + sRGB conversion
            let sr = linear_to_srgb_u8(lin[0] / (1.0 + lin[0] * 0.65));
            let sg = linear_to_srgb_u8(lin[1] / (1.0 + lin[1] * 0.65));
            let sb = linear_to_srgb_u8(lin[2] / (1.0 + lin[2] * 0.65));
            let a = (aa * 255.0).round() as u8;
            pixels[y * n + x] = Color32::from_rgba_unmultiplied(sr, sg, sb, a);
        }
    }
    egui::ColorImage {
        size: [n, n],
        pixels,
    }
}

#[inline]
fn project_src_uv_to_output(uv: [f32; 2], frame: Option<(CropFrame, SourceSize)>) -> [f32; 2] {
    if let Some((f, src)) = frame {
        let out = f.source_to_output([
            uv[0] as f64 * src.width as f64,
            uv[1] as f64 * src.height as f64,
        ]);
        [out[0] as f32, out[1] as f32]
    } else {
        uv
    }
}

/// Interactive Canvas 2.5D Light Handles rendered over the photo when Beauty + Relight are active.
pub(crate) fn canvas_gizmo(
    ctx: &egui::Context,
    photo_rect: Rect,
    canvas_bounds: Rect,
    p: &mut AdjustParams,
    info_anchor: Option<[f32; 4]>,
    source_size: Option<SourceSize>,
) -> Option<&'static str> {
    if !p.is_relight_active() || !gizmo_visible(ctx) || !photo_rect.is_positive() {
        clear_gizmo_capture(ctx);
        return None;
    }
    let clip = photo_rect.intersect(canvas_bounds);
    if clip.width() < 24.0 || clip.height() < 24.0 {
        clear_gizmo_capture(ctx);
        return None;
    }

    let anchor = p
        .relight_anchor
        // The lightweight summary describes the primary face only.
        .or_else(|| info_anchor.filter(|_| matches!(p.active_face, -1.0 | 0.0)))
        .unwrap_or(pm_engine::DEFAULT_RELIGHT_ANCHOR);
    let crop_frame = source_size.and_then(|src| p.crop.frame(src).ok().map(|f| (f, src)));
    let anchor_out = project_src_uv_to_output([anchor[0], anchor[1]], crop_frame);
    if !anchor_out[0].is_finite()
        || !anchor_out[1].is_finite()
        || !(-0.25..=1.25).contains(&anchor_out[0])
        || !(-0.25..=1.25).contains(&anchor_out[1])
    {
        clear_gizmo_capture(ctx);
        return None;
    }

    let anchor_u = anchor_out[0].clamp(0.02, 0.98);
    let anchor_v = anchor_out[1].clamp(0.02, 0.98);
    let face_h_src = anchor[2].clamp(0.08, 0.90);
    let face_h = if crop_frame.is_some() {
        let top = project_src_uv_to_output([anchor[0], anchor[1] - face_h_src * 0.5], crop_frame);
        let bot = project_src_uv_to_output([anchor[0], anchor[1] + face_h_src * 0.5], crop_frame);
        (bot[0] - top[0]).hypot(bot[1] - top[1]).clamp(0.10, 0.90)
    } else {
        face_h_src.clamp(0.10, 0.90)
    };
    let anchor_pos = pos2(
        photo_rect.left() + anchor_u * photo_rect.width(),
        photo_rect.top() + anchor_v * photo_rect.height(),
    );
    let orbit_scale = (face_h * photo_rect.height() * 0.65)
        .clamp(72.0, photo_rect.size().min_elem() * 0.42);

    let mut changed = None;
    let mut capturing = false;
    let active_slot = (p.relight_active_slot as usize).min(3);

    egui::Area::new(Id::new("pm-relight-canvas-gizmo"))
        .order(egui::Order::Middle)
        .fixed_pos(canvas_bounds.min)
        .show(ctx, |ui| {
            ui.set_clip_rect(clip);
            let painter = ui.painter_at(clip);
            let palette = Palette::get(ctx);

            // Face anchor reticle
            painter.circle(
                anchor_pos,
                4.5,
                Color32::from_black_alpha(150),
                Stroke::new(1.5_f32, Color32::WHITE),
            );

            // Project enabled lights around anchor_pos, ordered active-slot-last so active draws & hits on top
            let mut order: Vec<usize> = (0..4).filter(|&i| i != active_slot).collect();
            order.push(active_slot);
            let mut raw_handles: Vec<(usize, Pos2, bool)> = Vec::with_capacity(4);
            for i in order {
                let slot = &p.relight_lights[i];
                if !slot.enabled || slot.intensity <= 1e-3 || slot.kind == 0 {
                    continue;
                }
                let dir = angles_to_dir(slot.azimuth, slot.elevation);
                let r_px = slot.distance.clamp(0.3, 3.0) * orbit_scale;
                let mut offset = vec2(dir[0] * r_px, -dir[1] * r_px);
                if offset.length() < 12.0 {
                    let angle = i as f32 * 0.9;
                    offset = vec2(angle.cos(), angle.sin()) * 14.0;
                }
                raw_handles.push((i, anchor_pos + offset, dir[2] < 0.0));
            }

            // Distance radius circle + handle for active enabled light (placed away from handles when possible)
            let active_enabled = p.relight_lights[active_slot].enabled
                && p.relight_lights[active_slot].intensity > 1e-3;
            let mut dist_knob_pos = None;
            if active_enabled {
                let slot = &p.relight_lights[active_slot];
                let ring_r = slot.distance.clamp(0.3, 3.0) * orbit_scale;
                let ring_color = light_swatch_color32(slot);
                let ring_pts = circle_polyline(anchor_pos, ring_r, 64);
                painter.extend(Shape::dashed_line(
                    &ring_pts,
                    Stroke::new(
                        1.15_f32,
                        Color32::from_rgba_unmultiplied(
                            ring_color.r(),
                            ring_color.g(),
                            ring_color.b(),
                            150,
                        ),
                    ),
                    5.0,
                    4.0,
                ));
                let knob = pick_clear_dist_knob_pos(anchor_pos, ring_r, &raw_handles);
                dist_knob_pos = Some((knob, ring_color));
            }

            // Apply <29px anti-overlap offset across all handles (and away from dist_knob_pos)
            let mut disp_positions: Vec<Pos2> = raw_handles.iter().map(|h| h.1).collect();
            for _pass in 0..4 {
                for a in 0..disp_positions.len() {
                    for b in (a + 1)..disp_positions.len() {
                        let delta = disp_positions[b] - disp_positions[a];
                        let dist = delta.length();
                        if dist < MIN_HANDLE_SEPARATION_PX {
                            let push_dir = if dist > 0.5 {
                                delta / dist
                            } else {
                                vec2(1.0, 0.35).normalized()
                            };
                            let half_push = (MIN_HANDLE_SEPARATION_PX - dist) * 0.52;
                            disp_positions[a] -= push_dir * half_push;
                            disp_positions[b] += push_dir * half_push;
                        }
                    }
                    if let Some((knob, _)) = dist_knob_pos {
                        let delta = disp_positions[a] - knob;
                        let dist = delta.length();
                        if dist < MIN_HANDLE_SEPARATION_PX {
                            let push_dir = if dist > 0.5 {
                                delta / dist
                            } else {
                                vec2(-1.0, 0.35).normalized()
                            };
                            disp_positions[a] += push_dir * (MIN_HANDLE_SEPARATION_PX - dist);
                        }
                    }
                }
            }

            let mut handle_drag_started = false;

            // Draw aim & spot cone guide lines + numbered color rings (active slot is last = on top)
            for (idx, &(slot_i, raw_pos, is_back)) in raw_handles.iter().enumerate() {
                let hpos = disp_positions[idx];
                let slot = &p.relight_lights[slot_i];
                let color = light_swatch_color32(slot);
                let is_active = slot_i == active_slot;

                let target_pos = if slot.target_offset == [0.0, 0.0] {
                    anchor_pos
                } else {
                    let t_src = [
                        anchor[0] + slot.target_offset[0] * face_h_src,
                        anchor[1] + slot.target_offset[1] * face_h_src,
                    ];
                    let t_out = project_src_uv_to_output(t_src, crop_frame);
                    pos2(
                        photo_rect.left() + t_out[0] * photo_rect.width(),
                        photo_rect.top() + t_out[1] * photo_rect.height(),
                    )
                };

                // Aim vector from handle toward target
                let ray_alpha = if is_active { 190 } else { 95 };
                let ray_col =
                    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), ray_alpha);
                if is_back {
                    painter.extend(Shape::dashed_line(
                        &[hpos, target_pos],
                        Stroke::new(1.3_f32, ray_col),
                        4.0,
                        4.0,
                    ));
                } else {
                    painter.line_segment(
                        [hpos, target_pos],
                        Stroke::new(2.6_f32, Color32::from_black_alpha(110)),
                    );
                    painter.line_segment([hpos, target_pos], Stroke::new(1.3_f32, ray_col));
                }

                // Spot cone guide lines when kind == 2 (Spot)
                if slot.kind == 2 && (is_active || !is_back) {
                    let aim_vec = target_pos - hpos;
                    let aim_len = aim_vec.length().max(1.0);
                    let aim_dir = aim_vec / aim_len;
                    let half_cone = (slot.cone_angle.clamp(15.0, 120.0) * 0.5).to_radians();
                    let cone_len = (aim_len * 0.85).clamp(32.0, orbit_scale * 1.4);
                    for sign in [-1.0_f32, 1.0] {
                        let (s, c) = (sign * half_cone).sin_cos();
                        let ray =
                            vec2(aim_dir.x * c - aim_dir.y * s, aim_dir.x * s + aim_dir.y * c);
                        let end = hpos + ray * cone_len;
                        painter.extend(Shape::dashed_line(
                            &[hpos, end],
                            Stroke::new(
                                if is_active { 1.25_f32 } else { 0.9_f32 },
                                Color32::from_rgba_unmultiplied(
                                    color.r(),
                                    color.g(),
                                    color.b(),
                                    if is_active { 180 } else { 80 },
                                ),
                            ),
                            4.0,
                            3.5,
                        ));
                    }
                }

                // Anti-overlap tether if shifted away from raw_pos
                if hpos.distance(raw_pos) > 3.0 {
                    painter.line_segment(
                        [raw_pos, hpos],
                        Stroke::new(1.0_f32, Color32::from_white_alpha(110)),
                    );
                }

                // Handle interaction
                let handle_r = if is_active { 13.5 } else { 11.5 };
                let hit_rect = Rect::from_center_size(hpos, Vec2::splat(handle_r * 2.4));
                let h_id = ui.id().with(("relight-canvas-handle", slot_i));
                let tip = if is_en() {
                    format!(
                        "Light {} · Drag to aim · Drag radius ring for distance",
                        slot_i + 1
                    )
                } else {
                    format!("灯 {} · 拖动调整方向 · 拖动距离圈调整远近", slot_i + 1)
                };
                let resp = ui
                    .interact(hit_rect, h_id, Sense::click_and_drag())
                    .on_hover_cursor(CursorIcon::Grab)
                    .on_hover_text(tip);
                if resp.hovered() || resp.is_pointer_button_down_on() || resp.dragged() {
                    capturing = true;
                }
                if resp.clicked() {
                    let chosen = resp
                        .interact_pointer_pos()
                        .and_then(|pt| closest_canvas_handle(pt, &raw_handles, &disp_positions, active_slot))
                        .unwrap_or(slot_i);
                    p.relight_active_slot = chosen as u8;
                }
                if resp.drag_started() {
                    let chosen = resp
                        .interact_pointer_pos()
                        .and_then(|pt| closest_canvas_handle(pt, &raw_handles, &disp_positions, active_slot))
                        .unwrap_or(slot_i);
                    p.relight_active_slot = chosen as u8;
                    let chosen_slot = &p.relight_lights[chosen];
                    let back = angles_to_dir(chosen_slot.azimuth, chosen_slot.elevation)[2] < 0.0;
                    handle_drag_started = true;
                    ctx.data_mut(|d| {
                        d.insert_temp(
                            Id::new(GIZMO_DRAG_ID),
                            CanvasDrag::LightDir {
                                slot: chosen,
                                back_hemisphere: back,
                            },
                        );
                    });
                }

                // Paint numbered color ring
                let hot = resp.hovered() || resp.dragged();
                if is_active {
                    painter.circle_stroke(
                        hpos,
                        handle_r + 3.0,
                        Stroke::new(1.8_f32, palette.accent),
                    );
                }
                painter.circle(
                    hpos,
                    handle_r,
                    Color32::from_black_alpha(185),
                    Stroke::new(if hot || is_active { 2.4_f32 } else { 1.8_f32 }, color),
                );
                painter.text(
                    hpos,
                    Align2::CENTER_CENTER,
                    (slot_i + 1).to_string(),
                    FontId::monospace(if is_active { 12.0 } else { 11.0 }),
                    Color32::WHITE,
                );
            }

            // Distance radius circle handle (guarded against simultaneous handle drag)
            if let Some((knob, ring_color)) = dist_knob_pos {
                let d_id = ui.id().with("relight-canvas-dist-knob");
                let d_rect = Rect::from_center_size(knob, Vec2::splat(22.0));
                let d_resp = ui
                    .interact(d_rect, d_id, Sense::click_and_drag())
                    .on_hover_cursor(CursorIcon::ResizeHorizontal)
                    .on_hover_text(tr("拖动调整灯光距离"));
                if d_resp.hovered() || d_resp.is_pointer_button_down_on() || d_resp.dragged() {
                    capturing = true;
                }
                if d_resp.drag_started() && !handle_drag_started {
                    ctx.data_mut(|d| {
                        d.insert_temp(
                            Id::new(GIZMO_DRAG_ID),
                            CanvasDrag::LightDist { slot: active_slot },
                        );
                    });
                }
                let hot = d_resp.hovered() || d_resp.dragged();
                painter.circle(
                    knob,
                    if hot { 7.0 } else { 5.5 },
                    ring_color,
                    Stroke::new(1.5_f32, Color32::WHITE),
                );
            }

            // Process active canvas drag (including final release frame)
            if let Some(drag) = ctx.data(|d| d.get_temp::<CanvasDrag>(Id::new(GIZMO_DRAG_ID))) {
                let down = ctx.input(|i| i.pointer.primary_down());
                let released = ctx.input(|i| i.pointer.primary_released());
                if down || released {
                    if down {
                        capturing = true;
                        ctx.set_cursor_icon(CursorIcon::Grabbing);
                    }
                    if let Some(ptr) = ctx.input(crate::widgets::gesture_position) {
                        match drag {
                            CanvasDrag::LightDir {
                                slot: slot_i,
                                back_hemisphere,
                            } => {
                                let r_orbit =
                                    (p.relight_lights[slot_i].distance * orbit_scale).max(24.0);
                                let mut ux = (ptr.x - anchor_pos.x) / r_orbit;
                                let mut uy = -(ptr.y - anchor_pos.y) / r_orbit;
                                let len = ux.hypot(uy);
                                let uz = if len <= 1.0 {
                                    let z = (1.0 - len * len).sqrt();
                                    if back_hemisphere { -z } else { z }
                                } else {
                                    ux /= len;
                                    uy /= len;
                                    0.0
                                };
                                let (az, el) = dir_to_angles([ux, uy, uz]);
                                p.relight_lights[slot_i].azimuth = az;
                                p.relight_lights[slot_i].elevation = el;
                                changed = Some("3D 打光位置");
                            }
                            CanvasDrag::LightDist { slot: slot_i } => {
                                let r_px = ptr.distance(anchor_pos);
                                let next_dist = (r_px / orbit_scale.max(1.0)).clamp(0.3, 3.0);
                                p.relight_lights[slot_i].distance =
                                    (next_dist * 100.0).round() / 100.0;
                                changed = Some("3D 打光距离");
                            }
                        }
                    }
                }
                if !down {
                    ctx.data_mut(|d| d.remove::<CanvasDrag>(Id::new(GIZMO_DRAG_ID)));
                }
            }
        });

    ctx.data_mut(|d| d.insert_temp(Id::new(GIZMO_CAPTURE_ID), capturing));
    changed
}

fn pick_clear_dist_knob_pos(
    anchor_pos: Pos2,
    ring_r: f32,
    handles: &[(usize, Pos2, bool)],
) -> Pos2 {
    let mut best = anchor_pos + vec2(ring_r, 0.0);
    let mut best_min_dist = -1.0_f32;
    for step in 0..8 {
        let angle = step as f32 * std::f32::consts::FRAC_PI_4;
        let cand = anchor_pos + vec2(angle.cos() * ring_r, angle.sin() * ring_r);
        let min_d = handles
            .iter()
            .map(|h| h.1.distance(cand))
            .fold(f32::INFINITY, f32::min);
        if min_d >= MIN_HANDLE_SEPARATION_PX {
            return cand;
        }
        if min_d > best_min_dist {
            best_min_dist = min_d;
            best = cand;
        }
    }
    best
}

fn closest_canvas_handle(
    pt: Pos2,
    raw_handles: &[(usize, Pos2, bool)],
    disp_positions: &[Pos2],
    active_slot: usize,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (&(slot_i, _, _), &hpos) in raw_handles.iter().zip(disp_positions.iter()) {
        let d = hpos.distance(pt);
        let hit_limit = if slot_i == active_slot { 16.5 } else { 14.5 };
        if d <= hit_limit {
            let eff_d = if slot_i == active_slot { d - 2.0 } else { d };
            if best.is_none_or(|(_, bd)| eff_d < bd) {
                best = Some((slot_i, eff_d));
            }
        }
    }
    best.map(|(slot_i, _)| slot_i)
}

fn circle_polyline(center: Pos2, radius: f32, segments: usize) -> Vec<Pos2> {
    (0..=segments)
        .map(|i| {
            let a = i as f32 * std::f32::consts::TAU / segments as f32;
            pos2(center.x + a.cos() * radius, center.y + a.sin() * radius)
        })
        .collect()
}

#[inline]
fn angles_to_dir(azimuth_deg: f32, elevation_deg: f32) -> [f32; 3] {
    let az = azimuth_deg.clamp(-180.0, 180.0).to_radians();
    let el = elevation_deg.clamp(-75.0, 85.0).to_radians();
    [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()]
}

#[inline]
fn dir_to_angles(dir: [f32; 3]) -> (f32, f32) {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
        .sqrt()
        .max(1e-5);
    let x = dir[0] / len;
    let y = (dir[1] / len).clamp(-1.0, 1.0);
    let z = dir[2] / len;
    let az = x.atan2(z).to_degrees().clamp(-180.0, 180.0);
    let el = y.asin().to_degrees().clamp(-75.0, 85.0);
    (az.round(), el.round())
}

/// Shoemake hyperbolic trackball projection onto unit sphere + hyperbolic sheet.
fn shoemake_trackball_vec(pt: Pos2, center: Pos2, radius: f32, back_hemisphere: bool) -> [f32; 3] {
    let r = radius.max(1.0);
    let nx = (pt.x - center.x) / r;
    let ny = -(pt.y - center.y) / r;
    let d2 = nx * nx + ny * ny;
    let t2 = 0.5_f32;
    let mut nz = if d2 < t2 {
        (1.0 - d2).sqrt()
    } else {
        t2 / d2.sqrt().max(1e-4)
    };
    if back_hemisphere {
        nz = -nz;
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
    [nx / len, ny / len, nz / len]
}

fn rotate_vec_between(v: [f32; 3], a: [f32; 3], b: [f32; 3], gain: f32) -> [f32; 3] {
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let clen = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if clen < 1e-5 {
        return v;
    }
    let axis = [cross[0] / clen, cross[1] / clen, cross[2] / clen];
    let angle = clen.atan2(dot) * gain;
    let (s, c) = angle.sin_cos();
    let k_dot_v = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let k_cross_v = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    let out = [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2])
        .sqrt()
        .max(1e-5);
    [out[0] / len, out[1] / len, out[2] / len]
}

#[inline]
fn angular_diff_deg(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

#[inline]
fn hex_color(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn light_swatch_color32(slot: &RelightSlot) -> Color32 {
    let lin = relight_light_linear_rgb(slot.kelvin, slot.color_hue, slot.color_sat);
    let peak = lin[0].max(lin[1]).max(lin[2]).max(1.0);
    Color32::from_rgb(
        linear_to_srgb_u8(lin[0] / peak),
        linear_to_srgb_u8(lin[1] / peak),
        linear_to_srgb_u8(lin[2] / peak),
    )
}

fn color_luma(c: Color32) -> f32 {
    (0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32) / 255.0
}
