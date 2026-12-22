use crate::library::widgets::Palette;
use egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle, Theme};
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

// Keep the canvas overlay independent of the workbench accent.
pub const ACCENT: Color32 = Color32::from_rgb(238, 43, 91);
pub const CANVAS: Color32 = Color32::from_rgb(18, 18, 20);
pub const PANEL: Color32 = Color32::from_rgb(33, 34, 36);
pub const LINE: Color32 = Color32::from_rgb(61, 63, 67);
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
    let dark = config_dir()
        .and_then(|dir| fs::read_to_string(dir.join("theme")).ok())
        .is_some_and(|value| value.trim() == "dark");
    theme(ctx, dark);
}

fn config_dir() -> Option<PathBuf> {
    let path = |key| {
        env::var_os(key)
            .map(PathBuf::from)
            .filter(|dir| dir.is_absolute())
    };
    #[cfg(target_os = "windows")]
    let root = path("APPDATA")?;
    #[cfg(target_os = "macos")]
    let root = path("HOME")?.join("Library/Application Support");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let root = path("XDG_CONFIG_HOME").or_else(|| path("HOME").map(|home| home.join(".config")))?;
    Some(root.join("pixelmaster"))
}

pub fn save_theme(dark: bool) -> io::Result<()> {
    let dir =
        config_dir().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "缺少用户配置目录"))?;
    fs::create_dir_all(&dir)?;
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    file.write_all(if dark { b"dark" } else { b"light" })?;
    file.persist(dir.join("theme"))?;
    Ok(())
}

pub fn theme(ctx: &egui::Context, dark: bool) {
    ctx.set_theme(if dark { Theme::Dark } else { Theme::Light });
    let p = Palette::get(ctx);
    let mut style = (*ctx.style()).clone();
    style.visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let v = &mut style.visuals;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1_f32, p.line);
    v.panel_fill = p.panel;
    v.faint_bg_color = p.raised;
    v.extreme_bg_color = p.stage;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warning;
    v.error_fg_color = p.danger;
    v.widgets.noninteractive.bg_stroke = v.window_stroke;
    v.widgets.noninteractive.fg_stroke.color = p.secondary;
    v.widgets.inactive.weak_bg_fill = p.raised;
    v.widgets.inactive.bg_fill = p.raised;
    v.widgets.inactive.fg_stroke.color = p.text;
    v.widgets.hovered.weak_bg_fill = p.hover;
    v.widgets.hovered.bg_fill = p.hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1_f32, p.accent);
    v.widgets.hovered.fg_stroke.color = p.text;
    v.widgets.active.weak_bg_fill = p.selected;
    v.widgets.active.bg_fill = p.selected;
    v.widgets.active.bg_stroke = Stroke::new(1_f32, p.accent);
    v.widgets.active.fg_stroke.color = p.accent;
    v.widgets.open.weak_bg_fill = p.hover;
    v.widgets.open.bg_fill = p.hover;
    v.widgets.open.bg_stroke = Stroke::new(1_f32, p.accent);
    v.widgets.open.fg_stroke.color = p.text;
    v.selection.bg_fill = p.selected;
    v.selection.stroke = Stroke::new(1_f32, p.accent);
    v.slider_trailing_fill = true;
    // Native collapsing groups use 150 ms; zero remains the reduced-motion opt-out.
    style.animation_time = if style.animation_time <= 0. { 0. } else { 0.15 };
    style.spacing.item_spacing = egui::vec2(6., 4.);
    style.spacing.button_padding = egui::vec2(8., 4.);
    style.spacing.interact_size.y = 24.;
    style.spacing.scroll.bar_width = 4.;
    style.spacing.scroll.floating_width = 4.;
    style.spacing.scroll.dormant_handle_opacity = 0.65;
    style.spacing.slider_width = 152.;
    for (text, size) in [
        (TextStyle::Heading, 16.),
        (TextStyle::Body, 14.),
        (TextStyle::Button, 13.),
        (TextStyle::Small, 12.),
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
