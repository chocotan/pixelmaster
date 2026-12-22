use super::{Desktop, Duration, Instant};
use crate::library::widgets::Palette;
use egui::{Align, Label, Layout, Rect, RichText, Ui, UiBuilder};

pub(super) struct Feedback {
    message: String,
    output: bool,
    until: Option<Instant>,
}

impl Desktop {
    pub(super) fn notify(&mut self, message: impl Into<String>) {
        self.notice = message.into();
        self.workspace.feedback = Some(Feedback {
            message: self.notice.clone(),
            output: false,
            until: None,
        });
    }

    pub(super) fn notify_export(&mut self) {
        self.workspace.feedback = Some(Feedback {
            message: self.export.message.clone(),
            output: true,
            until: None,
        });
    }

    // The status line stays inside existing chrome. It never covers or resizes the canvas.
    pub(super) fn show_feedback(&mut self, ui: &mut Ui, rect: Rect) -> bool {
        if self.dialog_open() || ui.memory(|m| m.top_modal_layer().is_some()) {
            return false;
        }
        let Some(feedback) = &mut self.workspace.feedback else {
            return false;
        };
        // Don't move the project menu or unmount an open output directory picker.
        let popup = ui.memory(|m| m.any_popup_open());
        if popup && feedback.until.is_none() {
            return false;
        }
        let now = Instant::now();
        let until = *feedback.until.get_or_insert(now + Duration::from_secs(4));
        if (feedback.output && self.export.busy())
            || (now >= until && !popup && !ui.rect_contains_pointer(rect))
        {
            self.workspace.feedback = None;
            return false;
        }
        if now < until {
            ui.ctx().request_repaint_after(until - now);
        }
        let mut line = ui.new_child(
            UiBuilder::new()
                .id_salt("feedback")
                .max_rect(rect)
                .layout(Layout::right_to_left(Align::Center)),
        );
        line.set_clip_rect(rect);
        if feedback.output {
            self.export.output_button(&mut line);
            if self.export.message != feedback.message {
                feedback.message.clone_from(&self.export.message);
            }
        }
        let p = Palette::get(ui.ctx());
        line.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add(
                Label::new(RichText::new(&feedback.message).size(13.).color(p.accent)).truncate(),
            )
            .on_hover_text(&feedback.message);
        });
        true
    }
}
