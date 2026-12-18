//! Logical points. Shared deductions live next to the panel that reserves them.
use egui::{vec2, Rect};

pub const WINDOW: [f32; 2] = [1560., 951.];
pub const MIN_WINDOW: [f32; 2] = [1120., 691.];
pub const TOP_BAR: f32 = 48.;
pub const STRIP_COLLAPSED: f32 = 37.;
pub const STRIP_HEIGHT: f32 = STRIP_COLLAPSED + 82.;
pub const RAIL: f32 = 42.;
pub const INSPECTOR: f32 = 316.;
pub const INSET: f32 = 13.;
pub const INSPECTOR_CONTENT: f32 = INSPECTOR - INSET - 16.;
pub const PROPERTIES: f32 = 252.;
pub const PROPERTY_CONTENT: f32 = PROPERTIES - 25.;
pub const PANEL_FOOTER: f32 = 45.;

/// Drawing and pointer exclusion must use the very same rectangles.
pub struct CanvasControls {
    pub tools: Option<Rect>,
    pub presets: Option<Rect>,
    pub zoom: Rect,
    pub split: Rect,
    pub original: Rect,
}

impl CanvasControls {
    pub fn new(viewport: Rect, show_tools: bool) -> Self {
        let area = viewport.shrink(12.);
        let lower = |right, width| {
            Rect::from_min_size(area.right_bottom() - vec2(right, 32.), vec2(width, 32.))
        };
        Self {
            tools: show_tools.then(|| Rect::from_min_size(area.min, vec2(216., 42.))),
            presets: show_tools
                .then(|| Rect::from_min_size(area.right_top() - vec2(98., 0.), vec2(98., 32.))),
            zoom: Rect::from_min_size(area.left_bottom() - vec2(0., 32.), vec2(119., 32.)),
            split: lower(184., 90.),
            original: lower(88., 88.),
        }
    }

    pub fn contains(&self, pos: egui::Pos2) -> bool {
        self.tools
            .into_iter()
            .chain(self.presets)
            .chain([self.zoom, self.split, self.original])
            .any(|r| r.expand(4.).contains(pos))
    }
}
