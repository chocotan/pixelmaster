mod cards;
mod covers;
mod create;
mod document;
mod import;
mod list;
pub(crate) mod widgets;

use std::{fs, path::PathBuf, time::SystemTime};

use egui::{self, vec2, Color32, FontId, Pos2, Sense, StrokeKind, Ui};
use widgets::{icon, rect, target, text, truncate, Palette, ACCENT};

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
    logo: Option<egui::TextureHandle>,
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
                let origin = ui.min_rect().min + vec2((ui.available_width() - width) / 2., 24.);
                command = self.actions(ui, origin, p);
                text(
                    ui,
                    origin + vec2(0., 70.),
                    &format!("全部项目 ({})", self.items.len()),
                    14.,
                    p.text,
                );
                let height = self.grid(ui, p, origin + vec2(0., 92.), width, view, &mut command);
                ui.set_min_height(24. + 92. + height + 24.);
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
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 48.), Sense::hover());
        ui.painter().rect_filled(bar, 0, p.panel);
        ui.painter()
            .hline(bar.x_range(), bar.bottom() - 0.5, (1., p.line));
        let logo = self.logo.get_or_insert_with(|| {
            let mut image = egui::ColorImage::new([28, 28], ACCENT);
            let purple = Color32::from_rgb(139, 92, 246);
            for (i, pixel) in image.pixels.iter_mut().enumerate() {
                let t = (i % 28 + i / 28) as f32 / 27.;
                *pixel = if t < 1. {
                    ACCENT.lerp_to_gamma(purple, t)
                } else {
                    purple.lerp_to_gamma(Color32::from_rgb(56, 189, 248), t - 1.)
                };
            }
            ui.ctx()
                .load_texture("pm-logo", image, egui::TextureOptions::LINEAR)
        });
        let badge = rect(bar.min, 24., 10., 28., 28.);
        egui::Image::new(&*logo)
            .corner_radius(8)
            .paint_at(ui, badge);
        icon(ui, badge.center(), "sparkles", 14., Color32::WHITE);
        let title = text(
            ui,
            bar.left_center() + vec2(64., 0.),
            "PixelMaster Studio",
            14.,
            if p.light { p.text } else { Color32::WHITE },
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
        let r = rect(bar.right_top(), -90., 10., 66., 28.);
        let (name, label, color) = if p.light {
            ("moon", "暗色", p.muted)
        } else {
            ("sun", "亮色", p.gold)
        };
        let theme = target(ui, r, label, true).on_hover_text(format!("切换至{label}主题"));
        ui.painter().rect(
            r,
            6,
            if theme.hovered() { p.hover } else { p.raised },
            (1., p.line),
            StrokeKind::Inside,
        );
        icon(ui, r.left_center() + vec2(18., 0.), name, 14., color);
        text(ui, r.left_center() + vec2(31., 0.), label, 12., p.text);
        if theme.clicked() {
            p.toggle(ui.ctx());
        }

        if let Some(error) = &self.error {
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 29.), Sense::hover());
            let (fill, line) = if p.light {
                (
                    Color32::from_rgb(253, 236, 239),
                    Color32::from_rgb(243, 193, 207),
                )
            } else {
                (
                    Color32::from_rgb(56, 26, 34),
                    Color32::from_rgb(128, 48, 68),
                )
            };
            ui.painter().rect_filled(r, 0, fill);
            ui.painter()
                .hline(r.x_range(), r.bottom() - 0.5, (1., line));
            let message = rect(r.min, 24., 0., r.width() - 88., 29.);
            truncate(ui, message, error, FontId::proportional(12.), p.warning);
            ui.interact(message, ui.id().with("error"), Sense::hover())
                .on_hover_text(error);
            let label = text(ui, r.right_center() - vec2(48., 0.), "关闭", 12., p.warning);
            ui.painter()
                .hline(label.x_range(), label.bottom(), (1., p.warning));
            if target(ui, label, "关闭", true).clicked() {
                self.error = None;
            }
        }
    }

    fn actions(&mut self, ui: &mut Ui, origin: Pos2, p: Palette) -> Option<Command> {
        let create = rect(origin, 0., 0., 102., 36.);
        let add = target(ui, create, "新建项目", true);
        ui.painter().rect_filled(
            create,
            8,
            if add.hovered() {
                p.accent_hover
            } else {
                ACCENT
            },
        );
        icon(
            ui,
            create.left_center() + vec2(24., 0.),
            "plus",
            16.,
            Color32::WHITE,
        );
        text(
            ui,
            create.left_center() + vec2(38., 0.),
            "新建项目",
            12.,
            Color32::WHITE,
        );
        if add.clicked() {
            self.creating = Some(String::new());
            self.edit = None;
            ui.memory_mut(|m| m.close_popup());
        }
        let r = rect(origin, 114., 0., 124., 36.);
        let mut import = target(ui, r, "导入图片", true);
        ui.painter().rect(
            r,
            8,
            if import.hovered() { p.raised } else { p.panel },
            (1., p.line),
            StrokeKind::Inside,
        );
        icon(
            ui,
            r.left_center() + vec2(25., 0.),
            "image-plus",
            16.,
            ACCENT,
        );
        text(ui, r.left_center() + vec2(39., 0.), "导入图片", 12., p.text);
        icon(
            ui,
            r.right_center() - vec2(24., 0.),
            "chevron-down",
            14.,
            p.subtle,
        );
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
                    ("image-plus", "选择图片", "多选图片直接创建项目", ACCENT),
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
                    if item.hovered() {
                        ui.painter().rect_filled(r, 0, p.hover);
                    }
                    icon(ui, r.left_center() + vec2(19., 0.), name, 14., color);
                    text(ui, r.min + vec2(34., 16.), label, 12., p.text);
                    text(ui, r.min + vec2(34., 31.5), hint, 10., p.subtle);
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
