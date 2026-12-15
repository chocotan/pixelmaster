use super::{workspace::InspectorTab, Desktop};
use crate::{
    icons,
    layout::RAIL,
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::vec2;

#[derive(Clone, Copy)]
enum Page {
    Adjust,
    Beauty,
    Composition,
    History,
}

impl Page {
    fn tab(self) -> Option<InspectorTab> {
        match self {
            Self::Adjust => Some(InspectorTab::Adjust),
            Self::Beauty => Some(InspectorTab::Beauty),
            Self::History => Some(InspectorTab::History),
            Self::Composition => None,
        }
    }
}

impl Desktop {
    pub(super) fn rail(&mut self, ctx: &egui::Context) {
        const BUTTON: f32 = 36.;
        const PAD: f32 = (RAIL - BUTTON) / 2.;
        let p = Palette::get(ctx);
        let composing = self.editor.activity.is_composing();
        let ws = &mut self.workspace;
        let mut clicked = None;
        egui::SidePanel::right("rail")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(RAIL)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());
                for (slot, page, icon, label) in [
                    (0, Page::Adjust, "sliders-horizontal", "图像调整"),
                    (1, Page::Beauty, "smile", "人像美颜"),
                    (4, Page::Composition, "crop", "构图调整 (C)"),
                    (6, Page::History, "clock", "历史记录"),
                ] {
                    let y = 8.
                        + slot as f32 * RAIL
                        + if matches!(page, Page::History) {
                            14.
                        } else {
                            0.
                        };
                    let active = match page.tab() {
                        Some(tab) => !composing && !ws.folded && ws.inspector == tab,
                        None => composing,
                    };
                    let look = if active {
                        Look::Active
                    } else if matches!(page, Page::Composition) && self.editor.info.is_none() {
                        Look::Off
                    } else {
                        Look::Flat
                    };
                    if button(ui, at(r, PAD, y, BUTTON, BUTTON), icon, "", label, look).clicked() {
                        clicked = Some(page);
                    }
                }
                for (slot, icon) in [(2, "shirt"), (3, "image"), (5, "sparkles")] {
                    let rect = at(r, PAD, 8. + slot as f32 * RAIL, BUTTON, BUTTON);
                    icons::paint(ui.painter(), rect.shrink(10.), icon, p.subtle);
                    ui.interact(rect, ui.id().with(icon), egui::Sense::hover())
                        .on_hover_text("本期未开放");
                }
                let separator = 6. * RAIL + 12.;
                line(
                    ui,
                    r.min + vec2(11., separator),
                    r.min + vec2(RAIL - 11., separator),
                );
                if button(
                    ui,
                    at(r, PAD, r.height() - RAIL, BUTTON, BUTTON),
                    if ws.folded {
                        "chevron-left"
                    } else {
                        "chevron-right"
                    },
                    "",
                    "收起或展开侧栏",
                    Look::Flat,
                )
                .clicked()
                {
                    ws.folded = !ws.folded;
                }
            });
        if let Some(page) = clicked {
            if let Some(tab) = page.tab() {
                if self.finish_crop(true) {
                    self.workspace.inspector = tab;
                    self.workspace.folded = false;
                }
            } else {
                self.toggle_crop();
            }
        }
    }
}
