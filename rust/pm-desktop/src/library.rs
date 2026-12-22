mod cards;
mod covers;
mod create;
mod document;
mod import;
mod list;
pub(crate) mod widgets;

use std::{fs, path::PathBuf, time::SystemTime};

use crate::widgets::{button, Look};
use egui::{self, vec2, FontId, Pos2, Sense, Ui};
use widgets::{icon, rect, target, text, truncate, Palette};

pub use document::Document;
pub use import::{files, pick_files, pick_folder};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStamp {
    modified: SystemTime,
    bytes: u64,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl FileStamp {
    pub(crate) fn new(meta: &fs::Metadata) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            modified: meta.modified()?,
            bytes: meta.len(),
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino()),
        })
    }
}

pub enum Command {
    Create(String),
    Open(PathBuf),
    Import(Vec<PathBuf>),
    Rename(PathBuf, String, FileStamp),
    Delete(PathBuf, FileStamp),
}

enum Edit {
    Rename(PathBuf, String),
    Delete(PathBuf),
}

#[derive(Default)]
pub struct Library {
    items: Vec<list::Item>,
    covers: covers::Covers,
    error: Option<String>,
    creating: Option<String>,
    edit: Option<Edit>,
}

impl Library {
    pub fn projects(&self) -> impl Iterator<Item = &PathBuf> {
        self.items
            .iter()
            .filter(|item| item.photos.is_ok())
            .map(|item| &item.path)
    }

    pub fn refresh(&mut self) {
        self.edit = None;
        self.creating = None;
        self.covers = covers::Covers::default();
        match list::load(&self.items) {
            Ok(items) => {
                self.items = items;
                self.error = None;
            }
            Err(error) => {
                self.items.clear();
                self.error = Some(format!("项目列表加载失败，{error:#}"));
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui) -> Option<Command> {
        let p = Palette::get(ui.ctx());
        ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
        ui.spacing_mut().scroll.bar_width = 4.;
        ui.painter()
            .rect_filled(ui.available_rect_before_wrap(), 0, p.base);
        self.header(ui, p);
        self.covers.poll(ui.ctx());

        let opening = self.creating.is_none();
        let mut command = None;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show_viewport(ui, |ui, view| {
                let width = ui.available_width().min(1152.) - 48.;
                let origin = ui.min_rect().min + vec2((ui.available_width() - width) / 2., 28.);
                text(ui, origin + vec2(0., 12.), "项目库", 20., p.text);
                text(
                    ui,
                    origin + vec2(0., 41.),
                    "管理本地项目，继续选片与人像精修",
                    12.,
                    p.muted,
                );
                command = self.actions(ui, origin, width, p);
                text(
                    ui,
                    origin + vec2(0., 80.),
                    &format!("全部项目 ({})", self.items.len()),
                    13.,
                    p.secondary,
                );
                let height = self.grid(ui, p, origin + vec2(0., 104.), width, view, &mut command);
                ui.set_min_height(28. + 104. + height + 28.);
            });
        if self.creating.is_some() {
            return self.create_dialog(ui, p, opening);
        }
        if command.is_some() {
            self.edit = None;
        }
        command
    }

    fn header(&mut self, ui: &mut Ui, p: Palette) {
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 60.), Sense::hover());
        ui.painter().rect_filled(bar, 0, p.panel);
        ui.painter()
            .hline(bar.x_range(), bar.bottom() - 0.5, (1., p.line));
        let badge = rect(bar.min, 24., 14., 32., 32.);
        ui.painter().rect_filled(badge, 8, p.selected);
        icon(ui, badge.center(), "sparkles", 18., p.accent);
        let title = text(
            ui,
            bar.left_center() + vec2(68., -7.),
            "PixelMaster Studio",
            15.,
            p.text,
        );
        text(
            ui,
            bar.left_center() + vec2(68., 12.),
            "本地人像精修工作台",
            12.,
            p.muted,
        );
        if !ui.is_enabled() {
            egui::Spinner::new()
                .size(14.)
                .paint_at(ui, rect(title.right_center(), 14., -7., 14., 14.));
            text(
                ui,
                title.right_center() + vec2(36., 0.),
                "正在读取文件…",
                12.,
                p.subtle,
            );
        }
        let r = rect(bar.right_top(), -104., 14., 80., 32.);
        let (name, label) = if p.light {
            ("moon", "暗色")
        } else {
            ("sun", "亮色")
        };
        if button(ui, r, name, label, "切换主题", Look::Box).clicked() {
            p.toggle(ui.ctx());
        }

        if let Some(error) = &self.error {
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 29.), Sense::hover());
            let fill = p
                .panel
                .lerp_to_gamma(p.danger, if p.light { 0.07 } else { 0.18 });
            let line = p.danger;
            ui.painter().rect_filled(r, 0, fill);
            ui.painter()
                .hline(r.x_range(), r.bottom() - 0.5, (1., line));
            let message = rect(r.min, 24., 0., r.width() - 88., 29.);
            truncate(ui, message, error, FontId::proportional(12.), p.danger);
            ui.interact(message, ui.id().with("error"), Sense::hover())
                .on_hover_text(error);
            let label = text(ui, r.right_center() - vec2(48., 0.), "关闭", 12., p.danger);
            ui.painter()
                .hline(label.x_range(), label.bottom(), (1., p.danger));
            if target(ui, label, "关闭", true).clicked() {
                self.error = None;
            }
        }
    }

    fn actions(&mut self, ui: &mut Ui, origin: Pos2, width: f32, p: Palette) -> Option<Command> {
        let create = rect(origin, width - 244., 0., 110., 36.);
        let add = button(ui, create, "plus", "新建项目", "", Look::Primary);
        if add.clicked() {
            self.creating = Some(String::new());
            self.edit = None;
            ui.memory_mut(|m| m.close_popup());
        }
        let r = rect(origin, width - 124., 0., 124., 36.);
        let mut import = button(ui, r, "image-plus", "导入图片", "导入或打开", Look::Box);
        let popup = import.id.with("menu");
        if import.clicked() {
            ui.memory_mut(|m| m.toggle_popup(popup));
        }
        let shortcut = ui.is_enabled()
            && self.creating.is_none()
            && self.edit.is_none()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O));
        p.popup(ui);
        import.rect.max.y += 4.;
        let choice = egui::popup_below_widget(
            ui,
            popup,
            &import,
            egui::popup::PopupCloseBehavior::CloseOnClick,
            |ui| {
                ui.set_width(206.);
                ui.spacing_mut().item_spacing.y = 0.;
                let mut choice = None;
                for (i, (name, label, hint, color)) in [
                    ("image-plus", "选择图片", "多选图片直接创建项目", p.accent),
                    (
                        "folder-open",
                        "选择文件夹",
                        "扫描文件夹内图片创建项目",
                        p.gold,
                    ),
                    (
                        "folder-open",
                        "打开已有工程",
                        "PixelMaster 工程 (.pmn)",
                        p.secondary,
                    ),
                ]
                .into_iter()
                .enumerate()
                {
                    let (r, _) = ui.allocate_exact_size(vec2(206., 47.), Sense::hover());
                    let item = target(ui, r, label, true);
                    let hover = crate::widgets::animate_bool(
                        ui.ctx(),
                        item.id.with("hover"),
                        item.hovered(),
                        0.1,
                    );
                    if hover > 0. {
                        ui.painter().rect_filled(
                            r,
                            0,
                            egui::Color32::TRANSPARENT.lerp_to_gamma(p.hover, hover),
                        );
                    }
                    icon(ui, r.left_center() + vec2(19., 0.), name, 14., color);
                    text(ui, r.min + vec2(34., 16.), label, 13., p.text);
                    text(ui, r.min + vec2(34., 31.5), hint, 12., p.subtle);
                    if item.clicked() {
                        choice = Some(i);
                    }
                }
                choice
            },
        )
        .flatten();
        match if shortcut { Some(2) } else { choice }? {
            2 => rfd::FileDialog::new()
                .set_title("打开已有工程")
                .add_filter("PixelMaster 工程", &["pmn", "PMN"])
                .pick_file()
                .map(Command::Open),
            i => {
                let paths = if i == 0 { pick_files() } else { pick_folder() };
                (!paths.is_empty()).then_some(Command::Import(paths))
            }
        }
    }
}
