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
    AiRemove,
    History,
}

impl Page {
    fn tab(self) -> Option<InspectorTab> {
        match self {
            Self::Adjust => Some(InspectorTab::Adjust),
            Self::Beauty => Some(InspectorTab::Beauty),
            Self::History => Some(InspectorTab::History),
            Self::Composition | Self::AiRemove => None,
        }
    }
}

impl Desktop {
    pub(super) fn rail(&mut self, ctx: &egui::Context) {
        const BUTTON: f32 = 36.;
        const PAD: f32 = (RAIL - BUTTON) / 2.;
        let p = Palette::get(ctx);
        let composing = self.editor.activity.is_composing();
        let ai_removing = self.editor.activity.is_ai_removing();
        let busy = self.editor.is_modal_busy();
        let visual_busy = self.editor.is_visual_modal_busy();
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
                    (5, Page::AiRemove, "sparkles", "AI 消除（去杂物 / 祛路人）"),
                    (6, Page::History, "clock", "历史记录"),
                ] {
                    let y = 8.
                        + slot as f32 * RAIL
                        + if matches!(page, Page::History) {
                            14.
                        } else {
                            0.
                        };
                    let active = match page {
                        Page::Composition => composing,
                        Page::AiRemove => ai_removing,
                        _ => !composing && !ai_removing && !ws.folded && ws.inspector == page.tab().unwrap(),
                    };
                    let disabled = visual_busy
                        || (matches!(page, Page::Composition | Page::AiRemove)
                            && self.editor.info.is_none());
                    let look = if active {
                        Look::Active
                    } else if disabled {
                        Look::Off
                    } else {
                        Look::Flat
                    };
                    if button(ui, at(r, PAD, y, BUTTON, BUTTON), icon, "", label, look).clicked()
                        && !busy
                    {
                        clicked = Some(page);
                    }
                }
                for (slot, icon) in [(2, "shirt"), (3, "image")] {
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
            match page {
                Page::Composition => self.toggle_crop(),
                Page::AiRemove => self.toggle_ai_remove(),
                _ => {
                    if let Some(tab) = page.tab() {
                        if self.finish_exclusive_activity(true) {
                            self.workspace.inspector = tab;
                            self.workspace.folded = false;
                        }
                    }
                }
            }
        }
    }
}
