use egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle};

pub const ACCENT: Color32 = Color32::from_rgb(238, 43, 91);
pub const MUTED: Color32 = Color32::from_rgb(118, 118, 130);
pub const CANVAS: Color32 = Color32::from_rgb(18, 18, 20);
pub const PANEL: Color32 = Color32::from_rgb(26, 26, 29);
pub const LINE: Color32 = Color32::from_rgb(38, 38, 44);
pub const GOLD: Color32 = Color32::from_rgb(229, 169, 59);

pub fn install(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Some((bytes, index)) = chinese_font() {
        let mut font = egui::FontData::from_owned(bytes);
        font.index = index;
        fonts.font_data.insert("chinese".into(), font.into());
        for family in fonts.families.values_mut() {
            family.push("chinese".into());
        }
        ctx.set_fonts(fonts);
    }
    crate::icons::install(ctx);
    theme(ctx, true);
}

pub fn theme(ctx: &egui::Context, dark: bool) {
    let mut style = (*ctx.style()).clone();
    style.visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let v = &mut style.visuals;
    v.window_fill = if dark { PANEL } else { Color32::WHITE };
    v.panel_fill = v.window_fill;
    v.faint_bg_color = if dark {
        Color32::from_rgb(34, 34, 40)
    } else {
        Color32::from_rgb(237, 237, 243)
    };
    v.extreme_bg_color = if dark {
        CANVAS
    } else {
        Color32::from_rgb(230, 230, 236)
    };
    v.widgets.noninteractive.bg_stroke = Stroke::new(
        1_f32,
        if dark {
            LINE
        } else {
            Color32::from_rgb(220, 220, 229)
        },
    );
    v.widgets.noninteractive.fg_stroke.color = if dark {
        Color32::from_rgb(180, 180, 192)
    } else {
        Color32::from_rgb(72, 72, 88)
    };
    v.widgets.inactive.weak_bg_fill = v.faint_bg_color;
    v.widgets.inactive.fg_stroke.color = if dark {
        Color32::from_rgb(236, 236, 239)
    } else {
        Color32::from_rgb(24, 24, 32)
    };
    v.widgets.hovered.bg_stroke = Stroke::new(1_f32, ACCENT);
    v.widgets.active.fg_stroke.color = ACCENT;
    v.selection.bg_fill = if dark {
        Color32::from_rgb(45, 24, 32)
    } else {
        Color32::from_rgb(253, 236, 239)
    };
    v.selection.stroke = Stroke::new(1_f32, ACCENT);
    v.slider_trailing_fill = true;
    style.spacing.item_spacing = egui::vec2(6., 4.);
    style.spacing.button_padding = egui::vec2(8., 4.);
    style.spacing.interact_size.y = 24.;
    style.spacing.scroll.bar_width = 4.;
    style.spacing.scroll.floating_width = 4.;
    style.spacing.scroll.dormant_handle_opacity = 0.65;
    style.spacing.slider_width = 152.;
    for (text, size) in [
        (TextStyle::Heading, 14.),
        (TextStyle::Body, 12.),
        (TextStyle::Button, 12.),
        (TextStyle::Small, 11.),
    ] {
        style
            .text_styles
            .insert(text, FontId::new(size, FontFamily::Proportional));
    }
    ctx.set_style(style);
}

fn chinese_font() -> Option<(Vec<u8>, u32)> {
    #[cfg(target_os = "linux")]
    if let Ok(output) = std::process::Command::new("fc-match")
        .args(["-f", "%{file}\\n%{index}", ":lang=zh-cn"])
        .output()
    {
        let font = String::from_utf8_lossy(&output.stdout);
        if let Some((file, index)) = font.split_once('\n') {
            if let Ok(data) = std::fs::read(file) {
                return Some((data, index.parse().unwrap_or(0)));
            }
        }
    }
    [
        ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
        ("C:/Windows/Fonts/msyh.ttc", 0),
        ("/System/Library/Fonts/PingFang.ttc", 0),
    ]
    .iter()
    .find_map(|(file, index)| std::fs::read(file).ok().map(|bytes| (bytes, *index)))
}
