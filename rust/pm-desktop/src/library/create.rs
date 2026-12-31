use super::{document::validate_name, widgets::*, Command, Library};
use crate::{
    i18n::{is_en, tr},
    style,
};
use egui::{vec2, Align2, Key, Ui};
use std::time::{SystemTime, UNIX_EPOCH};

// ProjectHome 以 UTC 日期命名；避免依赖本地时区和平台日期命令。
fn default_name() -> String {
    let mut day = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        / 86400;
    let mut year = 1970;
    loop {
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let days = if leap { 366 } else { 365 };
        if day < days {
            let mut month = 1;
            let february = if leap { 29 } else { 28 };
            for count in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
                if day < count {
                    break;
                }
                day -= count;
                month += 1;
            }
            return format!("PixelMaster_{year:04}-{month:02}-{:02}", day + 1);
        }
        day -= days;
        year += 1;
    }
}

impl Library {
    pub(super) fn create_dialog(&mut self, ui: &Ui, p: Palette, opening: bool) -> Option<Command> {
        let mut name = self.creating.take()?;
        let default = default_name();
        let mut submit = false;
        let mut close = false;
        let modal = p
            .modal(ui.id().with("create-project"))
            .show(ui.ctx(), |ui| {
                let o = ui.min_rect().min + vec2(20., 20.);
                ui.painter().text(
                    o + vec2(0., 12.),
                    Align2::LEFT_CENTER,
                    tr("新建项目"),
                    style::medium_font(ui.ctx(), 16.),
                    p.text,
                );
                close = p
                    .icon_button(ui, rect(o, 318., 0., 24., 24.), "x", "关闭  Esc")
                    .clicked();
                let id = ui.id().with("项目名称");
                if opening {
                    ui.memory_mut(|m| m.request_focus(id));
                }
                let input = p.input(
                    ui,
                    rect(o, 0., 40., 342., 36.),
                    id,
                    &mut name,
                    &default,
                    false,
                );
                let error = (!name.trim().is_empty())
                    .then(|| validate_name(&name).err())
                    .flatten();
                let y = 112.;
                if let Some(e) = &error {
                    text(ui, o + vec2(0., 90.), &e.to_string(), 12., p.danger);
                }
                // Reserve validation space so the action buttons never move under the pointer.
                ui.set_min_size(vec2(382., y + 72.));
                let can_w = if is_en() { 62. } else { 52. };
                let cre_w = if is_en() { 64. } else { 56. };
                close |= p
                    .button(
                        ui,
                        rect(o, 342. - cre_w - 8. - can_w, y, can_w, 32.),
                        "取消",
                        false,
                        style::R_SM,
                        true,
                    )
                    .clicked();
                let create = p.button(
                    ui,
                    rect(o, 342. - cre_w, y, cre_w, 32.),
                    "创建",
                    true,
                    style::R_SM,
                    error.is_none(),
                );
                let enter_pressed = ui.input(|i| i.key_pressed(Key::Enter));
                let esc_pressed = ui.input(|i| i.key_pressed(Key::Escape));
                close |= esc_pressed;
                submit = error.is_none()
                    && !esc_pressed
                    && (create.clicked()
                        || ((input.has_focus() || input.lost_focus()) && enter_pressed));
                if error.is_some() && enter_pressed {
                    ui.memory_mut(|m| m.request_focus(id));
                }
            });
        if close || modal.should_close() {
            return None;
        }
        if submit {
            return Some(Command::Create(if name.trim().is_empty() {
                default
            } else {
                name.trim().to_owned()
            }));
        }
        self.creating = Some(name);
        None
    }
}
