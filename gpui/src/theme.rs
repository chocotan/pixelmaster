//! PixelMaster design language constants (from design/DESIGN.md).
//! Dark-only editing surfaces; the photograph is the hero, chrome recedes.

use gpui_kit::*;

pub const APP_BG: u32 = 0x16181D; // app/canvas background, zero color cast
pub const PANEL_BG: u32 = 0x1E2128;
pub const RAISED_BG: u32 = 0x262A33; // dialogs/dropdowns, + 1px border RAISED_BORDER
pub const RAISED_BORDER: u32 = 0x333845;
pub const HAIRLINE: u32 = 0x2B303B;
pub const ACCENT: u32 = 0x6E8BFF; // desaturated indigo-blue, used sparingly
pub const AI_ACCENT: u32 = 0x9B7BFF; // violet, AI retouch controls only
pub const TEXT_PRIMARY: u32 = 0xE8EAF0;
pub const TEXT_SECONDARY: u32 = 0x9BA1AE;
pub const TEXT_DISABLED: u32 = 0x5A606D;
pub const SUCCESS: u32 = 0x4CAF7D;
pub const HISTO_R: u32 = 0xE05C5C;
pub const HISTO_G: u32 = 0x4CAF7D;
pub const HISTO_B: u32 = 0x5C8DE0;

// Density (4px base grid)
pub const ROW_H: f32 = 28.0;

pub fn rgb(hex: u32) -> Hsla {
    gpui_kit::rgb(hex).into()
}
