//! Approved Classic layout tokens. Neutral chrome preserves color judgement.
use gpui_kit::*;

pub const APP_BG: u32 = 0x191919;
pub const PANEL_BG: u32 = 0x2B2B2B;
pub const CANVAS_BG: u32 = 0x1E1E1E;
pub const RAISED_BG: u32 = 0x303030;
pub const RAISED_BORDER: u32 = 0x575757;
pub const HAIRLINE: u32 = 0x3D3D3D;
pub const ACCENT: u32 = 0xB8C9DF;
pub const AI_ACCENT: u32 = 0xC4CBD5;
pub const TEXT_PRIMARY: u32 = 0xE1E1E1;
pub const ON_ACCENT: u32 = APP_BG;
pub const FOCUS_RING: u32 = 0xF2CC73;
pub const CONTROL_HOVER: u32 = 0x525E6B;
pub const TEXT_SECONDARY: u32 = 0xB5B5B5;
pub const TEXT_DISABLED: u32 = 0x8A8A8A;
pub const SUCCESS: u32 = 0x8CBC99;
pub const HISTO_R: u32 = 0xCC7371;
pub const HISTO_G: u32 = 0x84B18E;
pub const HISTO_B: u32 = 0x829FC9;
pub const AI_BADGE_BG: u32 = 0x2E273B;
pub const AI_BADGE_FG: u32 = 0xD4C4FC;
pub const AI_BADGE_BORDER: u32 = 0x483E5C;
pub const MANUAL_BADGE_BG: u32 = 0x222F3E;
pub const MANUAL_BADGE_FG: u32 = 0x9BD1F5;
pub const MANUAL_BADGE_BORDER: u32 = 0x384D63;
pub const CARD_SURFACE: u32 = 0x242426;
pub const CARD_BORDER: u32 = 0x38393F;
pub const OVERLAY_ACTIVE: u32 = 0xFF5555;
pub const SECTION_HEADER: u32 = 0x9E9EA4;
pub const ROW_H: f32 = 42.0;
pub const LABEL_W: f32 = 96.0;
pub const LEFT_W: f32 = 238.0;
pub const RIGHT_W: f32 = 312.0;
pub const HEADER_H: f32 = 58.0;
pub const TOOLBAR_H: f32 = 38.0;
pub const FILM_H: f32 = 130.0;
pub const FILM_HEADER_H: f32 = 30.0;

pub fn rgb(hex: u32) -> Hsla {
    gpui_kit::rgb(hex).into()
}

/// Neutral flat controls following the photo editor chrome, including popups
/// and dialogs implemented by gpui-kit rather than our own rows.
pub fn install_component_theme(cx: &mut App) {
    use gpui_kit::component::Theme;
    let theme = Theme::global_mut(cx);
    theme.radius = px(3.0);
    theme.radius_lg = px(4.0);
    theme.shadow = false;
    theme.focus_ring = true;
    theme.colors.button = rgb(RAISED_BG);
    theme.colors.button_foreground = rgb(TEXT_PRIMARY);
    theme.colors.button_hover = rgb(RAISED_BORDER);
    theme.colors.button_active = rgb(CONTROL_HOVER);
    theme.colors.button_primary = rgb(ACCENT);
    theme.colors.button_primary_foreground = rgb(ON_ACCENT);
    theme.colors.button_primary_hover = rgb(0xD3E0F0);
    theme.colors.button_primary_active = rgb(0xA3BADC);
    theme.colors.button_secondary = rgb(RAISED_BG);
    theme.colors.button_secondary_foreground = rgb(TEXT_PRIMARY);
    theme.colors.button_secondary_hover = rgb(CONTROL_HOVER);
    theme.colors.button_secondary_active = rgb(CONTROL_HOVER);
    theme.colors.ring = rgb(FOCUS_RING);
    theme.colors.list_active = rgb(CONTROL_HOVER);
    theme.colors.list_active_border = rgb(ACCENT);
    theme.colors.list_hover = rgb(CONTROL_HOVER);
    theme.colors.input = rgb(PANEL_BG);
    theme.colors.border = rgb(HAIRLINE);
    theme.tokens = (&theme.colors).into();
    Theme::sync_base(cx);
}
