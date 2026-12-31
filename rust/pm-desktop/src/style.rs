use crate::library::widgets::Palette;
use egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle, Theme};
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

// Keep the canvas overlay independent of the workbench accent.
pub const ACCENT: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);
pub const CANVAS: Color32 = Color32::from_rgb(0x0D, 0x0D, 0x0F);
pub const PANEL: Color32 = Color32::from_rgb(0x18, 0x18, 0x1C);
pub const LINE: Color32 = Color32::from_rgb(0x26, 0x26, 0x2C);
pub const GOLD: Color32 = Color32::from_rgb(0xD4, 0xA8, 0x53);

pub const R_XS: u8 = 4;
pub const R_SM: u8 = 6;
pub const R_MD: u8 = 8;
pub const R_LG: u8 = 12;

pub const COMMAND_KEY: &str = if cfg!(target_os = "macos") {
    "⌘"
} else {
    "Ctrl"
};

pub fn shortcut_label(label: &'static str) -> String {
    crate::i18n::tr(label).replace("Ctrl", COMMAND_KEY)
}

pub fn medium_font(ctx: &egui::Context, size: f32) -> FontId {
    let installed = ctx.data(|d| {
        d.get_temp::<bool>(egui::Id::new("pm-medium-font"))
            .unwrap_or(false)
    });
    if installed {
        FontId::new(size, FontFamily::Name("medium".into()))
    } else {
        FontId::proportional(size)
    }
}

pub fn install(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut updated_fonts = false;
    if let Some((bytes, index)) = chinese_font() {
        let mut font = egui::FontData::from_owned(bytes);
        font.index = index;
        fonts.font_data.insert("chinese".into(), font.into());
        for family in fonts.families.values_mut() {
            family.push("chinese".into());
        }
        updated_fonts = true;
    }
    if let Some((bytes, index)) = medium_chinese_font() {
        let mut font = egui::FontData::from_owned(bytes);
        font.index = index;
        fonts.font_data.insert("chinese_medium".into(), font.into());
        let mut medium_family = fonts
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        if let Some(pos) = medium_family.iter().position(|name| name == "chinese") {
            medium_family.insert(pos, "chinese_medium".into());
        } else {
            medium_family.push("chinese_medium".into());
        }
        fonts
            .families
            .insert(FontFamily::Name("medium".into()), medium_family);
        ctx.data_mut(|d| d.insert_temp(egui::Id::new("pm-medium-font"), true));
        updated_fonts = true;
    }
    if updated_fonts {
        ctx.set_fonts(fonts);
    }
    crate::icons::install(ctx);
    // Raise click drag tolerance from egui's 6 px default so brisk mouse/stylus clicks never drop.
    ctx.options_mut(|o| {
        o.input_options.max_click_dist = o.input_options.max_click_dist.max(12.0);
    });
    let dark = config_dir()
        .and_then(|dir| fs::read_to_string(dir.join("theme")).ok())
        .map_or(true, |value| value.trim() != "light");
    theme(ctx, dark);
}

pub(crate) fn config_dir() -> Option<PathBuf> {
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
    let dir = config_dir()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, crate::i18n::tr("缺少用户配置目录")))?;
    fs::create_dir_all(&dir)?;
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    file.write_all(if dark { b"dark" } else { b"light" })?;
    file.persist(dir.join("theme"))?;
    Ok(())
}

pub fn theme(ctx: &egui::Context, dark: bool) {
    ctx.set_theme(if dark { Theme::Dark } else { Theme::Light });
    let p = Palette::for_theme(dark);
    let mut style = (*ctx.style()).clone();
    style.visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let v = &mut style.visuals;
    let disabled_fill = if dark {
        Color32::from_rgb(0x20, 0x20, 0x23)
    } else {
        Color32::from_rgb(0xEC, 0xED, 0xF0)
    };
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1_f32, p.line_subtle);
    v.window_corner_radius = R_LG.into();
    v.menu_corner_radius = R_MD.into();
    v.panel_fill = p.panel;
    v.faint_bg_color = p.raised;
    v.extreme_bg_color = p.stage;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warning;
    v.error_fg_color = p.danger;
    v.widgets.noninteractive.bg_fill = disabled_fill;
    v.widgets.noninteractive.weak_bg_fill = disabled_fill;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, p.line_subtle);
    v.widgets.noninteractive.fg_stroke.color = p.secondary;
    v.widgets.noninteractive.corner_radius = R_SM.into();
    v.widgets.inactive.weak_bg_fill = p.raised;
    v.widgets.inactive.bg_fill = p.inset;
    v.widgets.inactive.bg_stroke = if dark {
        Stroke::NONE
    } else {
        Stroke::new(1_f32, p.line_subtle)
    };
    v.widgets.inactive.fg_stroke.color = p.text;
    v.widgets.inactive.corner_radius = R_SM.into();
    v.widgets.hovered.weak_bg_fill = p.hover;
    v.widgets.hovered.bg_fill = p.hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1_f32, p.strong);
    v.widgets.hovered.fg_stroke.color = p.text;
    v.widgets.hovered.corner_radius = R_SM.into();
    v.widgets.active.weak_bg_fill = p.selected;
    v.widgets.active.bg_fill = p.selected;
    v.widgets.active.bg_stroke = Stroke::new(1_f32, p.selected_border);
    v.widgets.active.fg_stroke.color = p.text;
    v.widgets.active.corner_radius = R_SM.into();
    v.widgets.open.weak_bg_fill = p.hover;
    v.widgets.open.bg_fill = p.hover;
    v.widgets.open.bg_stroke = Stroke::new(1_f32, p.strong);
    v.widgets.open.fg_stroke.color = p.text;
    v.widgets.open.corner_radius = R_SM.into();
    v.selection.bg_fill = p.selected;
    v.selection.stroke = Stroke::new(1_f32, p.accent);
    v.slider_trailing_fill = true;
    // Native collapsing groups use 150 ms; zero remains the reduced-motion opt-out.
    style.animation_time = if style.animation_time <= 0. { 0. } else { 0.15 };
    style.spacing.item_spacing = egui::vec2(6., 4.);
    style.spacing.button_padding = egui::vec2(8., 4.);
    style.spacing.interact_size.y = 24.;
    style.spacing.scroll.bar_width = 5.;
    style.spacing.scroll.floating_width = 5.;
    style.spacing.scroll.dormant_handle_opacity = 0.25;
    style.spacing.scroll.active_handle_opacity = 0.7;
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

fn read_font(path: impl AsRef<std::path::Path>, index: u32) -> Option<(Vec<u8>, u32)> {
    use ab_glyph::{Font, FontRef};
    let bytes = fs::read(path).ok()?;
    let face = FontRef::try_from_slice_and_index(&bytes, index).ok()?;
    face.units_per_em()?;
    if face.height_unscaled() <= 0. || face.glyph_id('中').0 == 0 {
        return None;
    }
    Some((bytes, index))
}

fn chinese_font() -> Option<(Vec<u8>, u32)> {
    if let Some(path) = env::var_os("PM_CJK_FONT").filter(|p| !p.is_empty()) {
        let index = env::var_os("PM_CJK_FONT_INDEX")
            .map_or(Some(0), |value| value.to_str()?.trim().parse().ok());
        if let Some(font) = index.and_then(|i| read_font(&path, i)) {
            return Some(font);
        }
        eprintln!(
            "[desktop] rejected PM_CJK_FONT={path:?} PM_CJK_FONT_INDEX={index:?}; using system fonts"
        );
    }
    #[cfg(target_os = "windows")]
    for root in ["SystemRoot", "WINDIR"].into_iter().filter_map(env::var_os) {
        let fonts = PathBuf::from(root).join("Fonts");
        if !fonts.is_absolute() {
            continue;
        }
        for file in [
            "msyh.ttc", "msyh.ttf", "simsun.ttc", "simhei.ttf", "Deng.ttf", "YuGothR.ttc",
        ] {
            if let Some(font) = read_font(fonts.join(file), 0) {
                return Some(font);
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(output) = std::process::Command::new("fc-match")
        .args(["-f", "%{file}\\n%{index}", ":lang=zh-cn"])
        .output()
    {
        let font = String::from_utf8_lossy(&output.stdout);
        if let Some((file, index)) = font.split_once('\n') {
            if let Some(font) = index.parse().ok().and_then(|i| read_font(file, i)) {
                return Some(font);
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(found) = macos_chinese_font() {
        return Some(found);
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    for file in [
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ] {
        if let Some(font) = read_font(file, 2) {
            return Some(font);
        }
    }
    None
}

fn medium_chinese_font() -> Option<(Vec<u8>, u32)> {
    #[cfg(target_os = "windows")]
    for root in ["SystemRoot", "WINDIR"].into_iter().filter_map(env::var_os) {
        let fonts = PathBuf::from(root).join("Fonts");
        if !fonts.is_absolute() {
            continue;
        }
        for file in ["msyhbd.ttc", "msyhbd.ttf", "YuGothM.ttc", "Dengb.ttf"] {
            if let Some(font) = read_font(fonts.join(file), 0) {
                return Some(font);
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(output) = std::process::Command::new("fc-match")
        .args(["-f", "%{file}\\n%{index}", ":lang=zh-cn:weight=medium"])
        .output()
    {
        let font = String::from_utf8_lossy(&output.stdout);
        if let Some((file, index)) = font.split_once('\n') {
            if let Some(font) = index.trim().parse().ok().and_then(|i| read_font(file, i)) {
                return Some(font);
            }
        }
    }
    #[cfg(target_os = "macos")]
    for (file, index) in [
        ("/System/Library/Fonts/PingFang.ttc", 2),
        ("/System/Library/Fonts/PingFang.ttc", 4),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ] {
        if let Some(font) = read_font(file, index) {
            return Some(font);
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    for file in [
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ] {
        if let Some(font) = read_font(file, 2) {
            return Some(font);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn macos_chinese_font() -> Option<(Vec<u8>, u32)> {
    use std::path::Path;

    const STATIC_CANDIDATES: &[(&str, u32)] = &[
        ("/System/Library/Fonts/PingFang.ttc", 0),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
        ("/System/Library/Fonts/STHeiti Light.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Songti.ttc", 0),
        ("/System/Library/Fonts/Supplemental/STSong.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
    ];
    for &(file, index) in STATIC_CANDIDATES {
        if let Some(font) = read_font(file, index) {
            return Some(font);
        }
    }

    fn font_priority(name: &str) -> Option<u8> {
        let lower = name.to_ascii_lowercase();
        let valid_ext = lower.ends_with(".ttc")
            || lower.ends_with(".ttf")
            || lower.ends_with(".otf");
        if !valid_ext {
            return None;
        }
        if lower == "pingfang.ttc" || lower.starts_with("pingfangsc") {
            Some(0)
        } else if lower.starts_with("pingfang") {
            Some(1)
        } else if lower.starts_with("hiragino sans gb") || lower.starts_with("hiraginosansgb") {
            Some(2)
        } else if lower.starts_with("stheiti") {
            Some(3)
        } else if lower.starts_with("songti") {
            Some(4)
        } else if lower.starts_with("notosanscjk")
            || lower.starts_with("notosanssc")
            || lower.starts_with("sourcehansans")
            || lower.starts_with("lxgwwenkai")
        {
            Some(5)
        } else {
            None
        }
    }

    fn scan_dir_bounded(
        root: &Path,
        max_depth: usize,
        budget: &mut usize,
        best: &mut Option<(u8, Vec<u8>)>,
    ) {
        if *budget == 0 || best.as_ref().is_some_and(|(prio, _)| *prio == 0) {
            return;
        }
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            if *budget == 0 {
                break;
            }
            *budget -= 1;
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_file() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if let Some(prio) = font_priority(name) {
                        if best.as_ref().is_none_or(|(cur, _)| prio < *cur) {
                            let Some((bytes, _)) = read_font(&path, 0) else {
                                continue;
                            };
                            *best = Some((prio, bytes));
                            if prio == 0 {
                                return;
                            }
                        }
                    }
                }
            } else if ft.is_dir() && max_depth > 0 {
                scan_dir_bounded(&path, max_depth - 1, budget, best);
                if best.as_ref().is_some_and(|(prio, _)| *prio == 0) {
                    return;
                }
            }
        }
    }

    let mut best: Option<(u8, Vec<u8>)> = None;
    let mut budget = 4096usize;

    // macOS 15+/26/27 moved PingFang.ttc into MobileAsset bundles under /System/Library/AssetsV2/.
    if let Ok(entries) = fs::read_dir("/System/Library/AssetsV2") {
        let mut asset_dirs: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let name = name.to_str()?;
                if name.starts_with("com_apple_MobileAsset_Font")
                    && e.file_type().is_ok_and(|ft| ft.is_dir())
                {
                    Some(e.path())
                } else {
                    None
                }
            })
            .collect();
        // Scan newest MobileAsset_FontN directory first (e.g. Font8 > Font7).
        asset_dirs.sort_by(|a, b| b.cmp(a));
        for dir in asset_dirs {
            scan_dir_bounded(&dir, 4, &mut budget, &mut best);
            if best.as_ref().is_some_and(|(prio, _)| *prio == 0) {
                break;
            }
        }
    }

    if best.is_none() {
        let mut extra_dirs = vec![
            PathBuf::from("/System/Library/Fonts/Supplemental"),
            PathBuf::from("/Library/Fonts"),
        ];
        if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
            extra_dirs.push(home.join("Library/Fonts"));
        }
        for dir in extra_dirs {
            scan_dir_bounded(&dir, 2, &mut budget, &mut best);
            if best.as_ref().is_some_and(|(prio, _)| *prio == 0) {
                break;
            }
        }
    }

    best.map(|(_, bytes)| (bytes, 0))
}
