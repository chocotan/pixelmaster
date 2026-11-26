//! Lightroom Darkroom × PixCake Studio obsidian & warm-gold design tokens.
//! Neutral darkroom surfaces preserve color judgement while warm gold highlights active controls.
use gpui_kit::*;

pub const APP_BG: u32 = 0x141416;
pub const PANEL_BG: u32 = 0x1C1C20;
pub const CANVAS_BG: u32 = 0x0F0F12;
pub const RAISED_BG: u32 = 0x26262E;
pub const RAISED_BORDER: u32 = 0x3C3C48;
pub const HAIRLINE: u32 = 0x2C2C34;
pub const ACCENT: u32 = 0xFFDD4C;
pub const AI_ACCENT: u32 = 0xFFDD4C;
pub const TEXT_PRIMARY: u32 = 0xECECEF;
pub const ON_ACCENT: u32 = 0x141414;
pub const FOCUS_RING: u32 = 0xFFDD4C;
pub const CONTROL_HOVER: u32 = 0x32323D;
pub const TEXT_SECONDARY: u32 = 0xA2A2AD;
pub const TEXT_DISABLED: u32 = 0x686873;
pub const SUCCESS: u32 = 0x7ED496;
pub const HISTO_R: u32 = 0xE06C6A;
pub const HISTO_G: u32 = 0x7BC48B;
pub const HISTO_B: u32 = 0x74A2DE;
pub const AI_BADGE_BG: u32 = 0x2D2818;
pub const AI_BADGE_FG: u32 = 0xFFDD4C;
pub const AI_BADGE_BORDER: u32 = 0x6E5F28;
pub const MANUAL_BADGE_BG: u32 = 0x1F2C3B;
pub const MANUAL_BADGE_FG: u32 = 0x9BD1F5;
pub const MANUAL_BADGE_BORDER: u32 = 0x354B63;
pub const CARD_SURFACE: u32 = 0x1F1F25;
pub const CARD_BORDER: u32 = 0x30303A;
pub const OVERLAY_ACTIVE: u32 = 0xFF5555;
pub const SECTION_HEADER: u32 = 0x9E9EAA;
pub const ROW_H: f32 = 42.0;
pub const LABEL_W: f32 = 96.0;
pub const LEFT_W: f32 = 242.0;
pub const RIGHT_W: f32 = 318.0;
pub const HEADER_H: f32 = 54.0;
pub const TOOLBAR_H: f32 = 38.0;
pub const FILM_H: f32 = 130.0;
pub const FILM_HEADER_H: f32 = 30.0;

pub fn rgb(hex: u32) -> Hsla {
    gpui_kit::rgb(hex).into()
}

/// Darkroom flat controls with PixCake Studio gold primary accents.
pub fn install_component_theme(cx: &mut App) {
    use gpui_kit::component::Theme;
    let theme = Theme::global_mut(cx);
    theme.radius = px(5.0);
    theme.radius_lg = px(7.0);
    theme.shadow = false;
    theme.focus_ring = true;
    theme.colors.button = rgb(RAISED_BG);
    theme.colors.button_foreground = rgb(TEXT_PRIMARY);
    theme.colors.button_hover = rgb(CONTROL_HOVER);
    theme.colors.button_active = rgb(RAISED_BORDER);
    theme.colors.button_primary = rgb(ACCENT);
    theme.colors.button_primary_foreground = rgb(ON_ACCENT);
    theme.colors.button_primary_hover = rgb(0xFFE66D);
    theme.colors.button_primary_active = rgb(0xE6C438);
    theme.colors.button_secondary = rgb(RAISED_BG);
    theme.colors.button_secondary_foreground = rgb(TEXT_PRIMARY);
    theme.colors.button_secondary_hover = rgb(CONTROL_HOVER);
    theme.colors.button_secondary_active = rgb(RAISED_BORDER);
    theme.colors.ring = rgb(FOCUS_RING);
    theme.colors.list_active = rgb(0x2E2A1B);
    theme.colors.list_active_border = rgb(ACCENT);
    theme.colors.list_hover = rgb(CONTROL_HOVER);
    theme.colors.input = rgb(0x16161B);
    theme.colors.border = rgb(HAIRLINE);
    theme.tokens = (&theme.colors).into();
    Theme::sync_base(cx);
}
