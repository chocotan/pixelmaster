mod cards;
mod covers;
mod create;
mod document;
mod import;
mod list;
pub(crate) mod widgets;

use std::{
    fs,
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, SystemTime},
};

use crate::{
    i18n::{self, is_en, Lang},
    widgets::{button, Look},
};
use egui::{self, vec2, FontId, Key, Pos2, Sense, Ui};
use widgets::{icon, rect, target, text, truncate, Palette};

pub use document::Document;
pub(crate) use document::{record_recent_project, remove_autosave_for, rename_autosave_for};
pub use import::{pick_files, pick_folder};
pub(crate) use import::{pick_project, pick_relink_folder, scan_import, ImportReport};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub(crate) modified: SystemTime,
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
    PickFiles,
    PickFolder,
    PickProject,
    Relink(PathBuf, Option<PathBuf>, FileStamp),
    Rename(PathBuf, String, FileStamp),
    Delete(PathBuf, FileStamp),
}

enum Edit {
    Rename(PathBuf, String),
    Delete(PathBuf),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SortOrder {
    #[default]
    Modified,
    Name,
    PhotoCount,
}

impl SortOrder {
    fn label(self) -> &'static str {
        match self {
            Self::Modified => "最近修改",
            Self::Name => "按名称",
            Self::PhotoCount => "按张数",
        }
    }

    fn next(self) -> Self {
        match self {
            Self::Modified => Self::Name,
            Self::Name => Self::PhotoCount,
            Self::PhotoCount => Self::Modified,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum LayoutMode {
    #[default]
    Grid,
    List,
}

#[derive(Default)]
pub struct Library {
    items: Vec<list::Item>,
    covers: covers::Covers,
    error: Option<String>,
    creating: Option<String>,
    edit: Option<Edit>,
    search: String,
    sort: SortOrder,
    layout: LayoutMode,
    refresh_rx: Option<mpsc::Receiver<anyhow::Result<Vec<list::Item>>>>,
    refresh_queued: bool,
}

impl Library {
    pub fn projects(&self) -> impl Iterator<Item = &PathBuf> {
        self.items
            .iter()
            .filter(|item| item.photos.is_ok())
            .map(|item| &item.path)
    }

    /// 原地移除已删除的单个项目并清理独占封面，避免触发整页刷新或封面重载闪烁。
    pub fn remove_item(&mut self, path: &std::path::Path) {
        let removed_cover = self
            .items
            .iter()
            .find(|item| item.path == path)
            .and_then(|item| item.photos.as_ref().ok()?.cover.clone());
        self.items.retain(|item| item.path != path);
        if matches!(&self.edit, Some(Edit::Delete(p) | Edit::Rename(p, _)) if p == path) {
            self.edit = None;
        }
        if let Some(cover) = removed_cover {
            let still_used = self.items.iter().any(|item| {
                item.photos
                    .as_ref()
                    .ok()
                    .and_then(|h| h.cover.as_ref())
                    .is_some_and(|c| c == &cover)
            });
            if !still_used {
                self.covers.remove(&cover);
            }
        }
    }

    /// 原地更新已重命名的单个项目条目，避免触发整页刷新。
    pub(crate) fn rename_item(
        &mut self,
        old_path: &std::path::Path,
        new_path: PathBuf,
        new_stamp: Option<FileStamp>,
    ) {
        if let Some(item) = self.items.iter_mut().find(|item| item.path == old_path) {
            let title = new_path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let mut search_key = title.to_lowercase();
            if let Some(dir) = item.cover_folder.as_deref() {
                search_key.push(' ');
                search_key.push_str(&dir.to_string_lossy().to_lowercase());
            }
            item.path = new_path;
            item.title = title;
            item.search_key = search_key;
            if let Some(stamp) = new_stamp {
                item.stamp = stamp;
            }
        }
        if matches!(&self.edit, Some(Edit::Rename(p, _)) if p == old_path) {
            self.edit = None;
        }
    }

    /// 异步刷新本地项目列表，避免在主 UI 线程阻塞磁盘 I/O，同时保留已解码的封面纹理。
    pub fn refresh(&mut self) {
        self.edit = None;
        self.creating = None;
        self.covers.retain_on_refresh();
        if self.refresh_rx.is_some() {
            self.refresh_queued = true;
            return;
        }
        let snapshot = self.items.clone();
        let (tx, rx) = mpsc::channel();
        match thread::Builder::new()
            .name("pm-library-scan".into())
            .spawn(move || {
                let _ = tx.send(list::load(&snapshot));
            }) {
            Ok(_) => self.refresh_rx = Some(rx),
            Err(_) => {
                // 极端情况下线程创建失败时降级为同步加载。
                match list::load(&self.items) {
                    Ok(items) => {
                        self.items = items;
                        self.error = None;
                    }
                    Err(error) => {
                        self.items.clear();
                        self.error = Some(if is_en() {
                            format!("Failed to load project list: {error:#}")
                        } else {
                            format!("项目列表加载失败，{error:#}")
                        });
                    }
                }
            }
        }
    }

    pub(crate) fn poll(&mut self, ctx: &egui::Context) {
        self.covers.poll(ctx);
        let Some(rx) = &self.refresh_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(items)) => {
                self.items = items;
                self.error = None;
                self.refresh_rx = None;
                if std::mem::take(&mut self.refresh_queued) {
                    self.refresh();
                }
                ctx.request_repaint();
            }
            Ok(Err(error)) => {
                self.items.clear();
                self.error = Some(if is_en() {
                    format!("Failed to load project list: {error:#}")
                } else {
                    format!("项目列表加载失败，{error:#}")
                });
                self.refresh_rx = None;
                self.refresh_queued = false;
                ctx.request_repaint();
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.refresh_rx = None;
                self.refresh_queued = false;
            }
        }
    }

    fn visible_indices(&self) -> Vec<usize> {
        let query = self.search.trim().to_lowercase();
        let mut indices: Vec<usize> = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| query.is_empty() || item.search_key.contains(&query))
            .map(|(idx, _)| idx)
            .collect();
        match self.sort {
            SortOrder::Modified => {
                indices.sort_unstable_by(|&a, &b| {
                    self.items[b]
                        .stamp
                        .modified
                        .cmp(&self.items[a].stamp.modified)
                        .then_with(|| self.items[a].path.cmp(&self.items[b].path))
                });
            }
            SortOrder::Name => {
                indices.sort_unstable_by(|&a, &b| {
                    self.items[a]
                        .title
                        .to_lowercase()
                        .cmp(&self.items[b].title.to_lowercase())
                        .then_with(|| self.items[a].path.cmp(&self.items[b].path))
                });
            }
            SortOrder::PhotoCount => {
                indices.sort_unstable_by(|&a, &b| {
                    let count = |idx: usize| {
                        self.items[idx]
                            .photos
                            .as_ref()
                            .map_or(0, |h| h.count)
                    };
                    count(b)
                        .cmp(&count(a))
                        .then_with(|| self.items[b].stamp.modified.cmp(&self.items[a].stamp.modified))
                });
            }
        }
        indices
    }

    pub fn show(&mut self, ui: &mut Ui) -> Option<Command> {
        let p = Palette::get(ui.ctx());
        ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
        ui.spacing_mut().scroll.bar_width = 7.;
        ui.painter()
            .rect_filled(ui.available_rect_before_wrap(), 0, p.stage);
        self.poll(ui.ctx());
        self.header(ui, p);

        let opening = self.creating.is_none();
        let mut command = None;
        let visible_indices = self.visible_indices();
        let search_id = ui.id().with("library-search");
        if ui.is_enabled()
            && self.creating.is_none()
            && self.edit.is_none()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F))
        {
            ui.memory_mut(|m| m.request_focus(search_id));
        }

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
                self.toolbar(ui, origin + vec2(0., 70.), width, p, visible_indices.len(), search_id);
                let height = self.render_projects(
                    ui,
                    p,
                    origin + vec2(0., 112.),
                    width,
                    view,
                    &visible_indices,
                    &mut command,
                );
                ui.set_min_height(28. + 112. + height + 28.);
            });
        if self.creating.is_some() {
            return self.create_dialog(ui, p, opening);
        }
        if command.is_some() {
            self.edit = None;
        }
        command
    }

    fn toolbar(
        &mut self,
        ui: &mut Ui,
        origin: Pos2,
        width: f32,
        p: Palette,
        shown: usize,
        search_id: egui::Id,
    ) {
        let total = self.items.len();
        let summary = if !self.search.trim().is_empty() {
            if is_en() {
                format!("Matched {shown} / {total} projects")
            } else {
                format!("匹配 {shown} / {total} 个项目")
            }
        } else if self.refresh_rx.is_some() && total == 0 {
            i18n::tr("正在扫描本地项目…").into()
        } else if is_en() {
            format!("All Projects ({total})")
        } else {
            format!("全部项目 ({total})")
        };
        text(ui, origin + vec2(0., 15.), &summary, 13., p.secondary);

        let search_w = (width - 330.).clamp(140., 240.);
        let right = origin.x + width;
        let refresh_rect = rect(Pos2::new(right - 30., origin.y), 0., 1., 30., 28.);
        let list_rect = rect(Pos2::new(right - 66., origin.y), 0., 1., 30., 28.);
        let grid_rect = rect(Pos2::new(right - 98., origin.y), 0., 1., 30., 28.);
        let sort_rect = rect(Pos2::new(right - 196., origin.y), 0., 1., 90., 28.);
        let search_rect = rect(
            Pos2::new(sort_rect.left() - search_w - 8., origin.y),
            0.,
            1.,
            search_w,
            28.,
        );

        let input = p.input(
            ui,
            search_rect,
            search_id,
            &mut self.search,
            "搜索项目或目录… (Ctrl+F)",
            false,
        );
        if !self.search.is_empty() {
            let clear = p.icon_button(
                ui,
                rect(search_rect.right_top(), -24., 3., 22., 22.),
                "x",
                "清除搜索 (Esc)",
            );
            if clear.clicked()
                || (input.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)))
            {
                self.search.clear();
                ui.memory_mut(|m| m.surrender_focus(search_id));
            }
        } else if input.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
            ui.memory_mut(|m| m.surrender_focus(search_id));
        }

        if button(
            ui,
            sort_rect,
            "arrow-up-down",
            self.sort.label(),
            "切换项目排序方式（最近修改 / 按名称 / 按张数）",
            Look::Box,
        )
        .clicked()
        {
            self.sort = self.sort.next();
        }
        if button(
            ui,
            grid_rect,
            "grid-2x2",
            "",
            "网格视图",
            if self.layout == LayoutMode::Grid {
                Look::Active
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            self.layout = LayoutMode::Grid;
        }
        if button(
            ui,
            list_rect,
            "list-checks",
            "",
            "列表视图",
            if self.layout == LayoutMode::List {
                Look::Active
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            self.layout = LayoutMode::List;
        }
        if button(
            ui,
            refresh_rect,
            "refresh-cw",
            "",
            "刷新项目列表并重试缺失封面",
            Look::Box,
        )
        .clicked()
        {
            self.refresh();
        }
    }

    fn header(&mut self, ui: &mut Ui, p: Palette) {
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 60.), Sense::hover());
        ui.painter().rect_filled(bar, 0, p.base);
        ui.painter()
            .hline(bar.x_range(), bar.bottom() - 0.5, (1., p.line_subtle));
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
                "正在处理文件…",
                12.,
                p.subtle,
            );
        }
        let lang_rect = rect(bar.right_top(), -178., 14., 66., 32.);
        let (lang_label, lang_hint) = match i18n::current_lang() {
            Lang::Zh => ("中文", "切换界面语言（中文 / English）"),
            Lang::En => ("EN", "Switch UI language (English / 中文)"),
        };
        if button(ui, lang_rect, "", lang_label, lang_hint, Look::Box).clicked() {
            i18n::toggle_lang();
            ui.ctx().request_repaint();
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
        let create_w = if is_en() { 118. } else { 110. };
        let import_w = 124.;
        let create = rect(origin, width - import_w - 10. - create_w, 0., create_w, 36.);
        let add = button(ui, create, "plus", "新建项目", "", Look::Primary);
        if add.clicked() {
            self.creating = Some(String::new());
            self.edit = None;
            ui.memory_mut(|m| m.close_popup());
        }
        let r = rect(origin, width - import_w, 0., import_w, 36.);
        let mut import = button(ui, r, "image-plus", "导入图片", "导入或打开", Look::Box);
        let popup = import.id.with("menu");
        if import.clicked() {
            ui.memory_mut(|m| m.toggle_popup(popup));
        }
        let shortcut = ui.is_enabled()
            && self.creating.is_none()
            && self.edit.is_none()
            && !crate::widgets::editing_text(ui.ctx())
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O));
        p.popup(ui);
        import.rect.max.y += 4.;
        let choice = egui::popup_below_widget(
            ui,
            popup,
            &import,
            egui::popup::PopupCloseBehavior::CloseOnClick,
            |ui| {
                let popup_w = if is_en() { 236. } else { 206. };
                ui.set_width(popup_w);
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
                    let (r, _) = ui.allocate_exact_size(vec2(popup_w, 47.), Sense::hover());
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
            0 => Some(Command::PickFiles),
            1 => Some(Command::PickFolder),
            _ => Some(Command::PickProject),
        }
    }
}
