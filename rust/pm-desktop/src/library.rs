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
    i18n::{is_en, pick, tr, Lang},
    style,
    widgets::{button, Look},
};
use egui::{self, vec2, Align2, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Ui};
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
    RescanFolders(Vec<PathBuf>),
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
        let launchpad_mode = self.items.is_empty() && self.search.trim().is_empty();
        let search_id = ui.id().with("library-search");
        if !launchpad_mode
            && ui.is_enabled()
            && self.creating.is_none()
            && self.edit.is_none()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F))
        {
            ui.memory_mut(|m| m.request_focus(search_id));
        }

        if launchpad_mode {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    command = self.launchpad(ui, p);
                });
        } else {
            let visible_indices = self.visible_indices();
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show_viewport(ui, |ui, view| {
                    let width = ui.available_width().min(1152.) - 48.;
                    let origin = ui.min_rect().min + vec2((ui.available_width() - width) / 2., 28.);
                    ui.painter().text(
                        origin + vec2(0., 12.),
                        Align2::LEFT_CENTER,
                        tr("项目库"),
                        style::medium_font(ui.ctx(), 20.),
                        p.text,
                    );
                    text(
                        ui,
                        origin + vec2(0., 41.),
                        "管理本地项目，继续选片与人像精修",
                        12.,
                        p.muted,
                    );
                    command = self.actions(ui, origin, width, p);
                    self.toolbar(
                        ui,
                        origin + vec2(0., 70.),
                        width,
                        p,
                        visible_indices.len(),
                        search_id,
                    );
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
        }
        if self.creating.is_some() {
            return self.create_dialog(ui, p, opening);
        }
        if command.is_some() {
            self.edit = None;
        }
        command
    }

    fn launchpad(&mut self, ui: &mut Ui, p: Palette) -> Option<Command> {
        let mut command = None;
        if ui.is_enabled()
            && self.creating.is_none()
            && self.edit.is_none()
            && !crate::widgets::editing_text(ui.ctx())
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::O))
        {
            command = Some(Command::PickProject);
        }

        let avail_w = ui.available_width();
        let avail_h = ui.available_height();
        let width = (avail_w - 64.).clamp(320., 936.);
        let stacked = width < 720.;
        let gap = 16.;
        let card_w = if stacked {
            width
        } else {
            (width - gap * 2.) / 3.
        };
        let card_h = 96.;
        let cards_h = if stacked {
            card_h * 3. + gap * 2.
        } else {
            card_h
        };
        let content_h = 68. + cards_h + 74.;
        let top_pad = ((avail_h - content_h) * 0.42).max(44.);
        let origin = ui.min_rect().min + vec2((avail_w - width) * 0.5, top_pad);

        // Centered studio greeting
        ui.painter().text(
            Pos2::new(origin.x + width * 0.5, origin.y + 12.),
            Align2::CENTER_CENTER,
            pick("开始今天的人像与 RAW 工作流", "Start Your Portrait & RAW Workflow"),
            style::medium_font(ui.ctx(), 20.),
            p.text,
        );
        ui.painter().text(
            Pos2::new(origin.x + width * 0.5, origin.y + 39.),
            Align2::CENTER_CENTER,
            pick(
                "免建工程直修单图、按拍摄目录智能选片，或创建命名商业项目",
                "Jump straight into retouching, import a shoot folder, or create a studio project",
            ),
            FontId::proportional(13.),
            p.secondary,
        );

        let cards_top = origin.y + 68.;
        let items = [
            (
                "image-plus",
                p.accent,
                pick("打开照片 / RAW 直修", "Open Photos / RAW"),
                pick("免建工程，选图直接进入暗房精修", "Skip setup and jump straight into darkroom retouching"),
                0u8,
            ),
            (
                "folder-open",
                p.gold,
                pick("导入拍摄文件夹", "Import Shoot Folder"),
                pick("按目录自动归档并开启 AI 智能选片", "Organize by folder and enable AI Smart Culling"),
                1u8,
            ),
            (
                "folder-plus",
                p.accent,
                pick("新建商业项目", "New Studio Project"),
                pick("创建命名工程，管理多批次选片精修", "Create a named project for multi-batch culling & retouching"),
                2u8,
            ),
        ];

        for (i, (glyph, tint, title, subtitle, kind)) in items.into_iter().enumerate() {
            let x = if stacked {
                origin.x
            } else {
                origin.x + i as f32 * (card_w + gap)
            };
            let y = if stacked {
                cards_top + i as f32 * (card_h + gap)
            } else {
                cards_top
            };
            let card_rect = Rect::from_min_size(Pos2::new(x, y), vec2(card_w, card_h));
            let resp = target(ui, card_rect, title, true);
            let hover = crate::widgets::animate_bool(
                ui.ctx(),
                resp.id.with("launchpad-hover"),
                resp.hovered(),
                0.1,
            );
            let mut fill = p.raised.lerp_to_gamma(p.hover, hover);
            if resp.is_pointer_button_down_on() {
                fill = fill.lerp_to_gamma(p.pressed, 0.7);
            }
            let stroke = if resp.has_focus() {
                Stroke::new(1.5_f32, p.accent)
            } else if resp.hovered() {
                Stroke::new(1.0_f32, p.selected_border)
            } else if p.light {
                Stroke::new(1.0_f32, p.line_subtle)
            } else {
                Stroke::NONE
            };
            ui.painter()
                .rect(card_rect, style::R_LG, fill, stroke, StrokeKind::Inside);

            let badge = Rect::from_min_size(card_rect.min + vec2(18., 26.), vec2(44., 44.));
            let badge_fill = if p.light { p.chip_bg } else { p.selected };
            ui.painter().rect_filled(badge, style::R_MD, badge_fill);
            icon(ui, badge.center(), glyph, 20., tint);

            let text_x = badge.right() + 14.;
            let text_w = (card_rect.right() - 16. - text_x).max(80.);
            ui.painter().text(
                Pos2::new(text_x, card_rect.top() + 30.),
                Align2::LEFT_CENTER,
                title,
                style::medium_font(ui.ctx(), 14.5),
                p.text,
            );
            let mut sub_job = egui::text::LayoutJob::simple(
                subtitle.to_owned(),
                FontId::proportional(12.),
                p.secondary,
                text_w,
            );
            sub_job.wrap.max_rows = 2;
            let sub_galley = ui.painter().layout_job(sub_job);
            ui.painter().galley(
                Pos2::new(text_x, card_rect.top() + 44.),
                sub_galley,
                p.secondary,
            );

            if resp.clicked() {
                match kind {
                    0 => command = Some(Command::PickFiles),
                    1 => command = Some(Command::PickFolder),
                    _ => {
                        self.creating = Some(String::new());
                        self.edit = None;
                    }
                }
            }
        }

        // Clean drag-and-drop footer strip with muted RAW format pills
        let footer_y = cards_top + cards_h + 26.;
        let formats = ["ARW", "CR3", "NEF", "RAF", "DNG", "TIFF"];
        let pill_w = 42.;
        let pill_gap = 6.;
        let pills_total_w = formats.len() as f32 * pill_w + (formats.len() - 1) as f32 * pill_gap;
        let pills_x = origin.x + (width - pills_total_w) * 0.5;
        for (idx, ext) in formats.iter().enumerate() {
            let pr = Rect::from_min_size(
                Pos2::new(pills_x + idx as f32 * (pill_w + pill_gap), footer_y),
                vec2(pill_w, 20.),
            );
            let stroke = if p.light {
                Stroke::new(1.0_f32, p.line_subtle)
            } else {
                Stroke::NONE
            };
            ui.painter()
                .rect(pr, style::R_XS, p.chip_bg, stroke, StrokeKind::Inside);
            ui.painter().text(
                pr.center(),
                Align2::CENTER_CENTER,
                *ext,
                FontId::monospace(10.5),
                p.subtle,
            );
        }

        let hint_y = footer_y + 34.;
        let open_btn_w = if is_en() { 150. } else { 132. };
        let hint_text = pick(
            "支持直接拖拽照片或文件夹到窗口中  ·  ",
            "Drag and drop photos or folders here  ·  ",
        );
        let hint_font = FontId::proportional(12.);
        let hint_galley = ui
            .painter()
            .layout_no_wrap(hint_text.to_owned(), hint_font, p.muted);
        let total_row_w = hint_galley.size().x + open_btn_w;
        let row_x = origin.x + (width - total_row_w) * 0.5;
        ui.painter().galley(
            Pos2::new(row_x, hint_y - hint_galley.size().y * 0.5),
            hint_galley,
            p.muted,
        );
        let open_rect = Rect::from_min_size(
            Pos2::new(row_x + total_row_w - open_btn_w, hint_y - 12.),
            vec2(open_btn_w, 24.),
        );
        let open_resp = target(ui, open_rect, "打开已有工程", true);
        if open_resp.hovered() {
            ui.painter().rect_filled(open_rect, style::R_XS, p.hover);
        }
        ui.painter().text(
            open_rect.center(),
            Align2::CENTER_CENTER,
            pick("打开 .pmn 工程 (Ctrl+O)", "Open .pmn Project (Ctrl+O)"),
            FontId::proportional(12.),
            if open_resp.hovered() { p.accent } else { p.secondary },
        );
        if open_resp.clicked() {
            command = Some(Command::PickProject);
        }

        if self.refresh_rx.is_some() {
            let scan_y = hint_y + 24.;
            egui::Spinner::new()
                .size(12.)
                .color(p.muted)
                .paint_at(ui, Rect::from_center_size(Pos2::new(origin.x + width * 0.5 - 56., scan_y), vec2(12., 12.)));
            ui.painter().text(
                Pos2::new(origin.x + width * 0.5 - 42., scan_y),
                Align2::LEFT_CENTER,
                tr("正在扫描本地项目…"),
                FontId::proportional(11.5),
                p.muted,
            );
        }

        ui.set_min_height((top_pad + content_h + 48.).max(avail_h));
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
            tr("正在扫描本地项目…").into()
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
        let (lang_label, lang_hint) = match crate::i18n::current_lang() {
            Lang::Zh => ("中文", "切换界面语言（中文 / English）"),
            Lang::En => ("EN", "Switch UI language (English / 中文)"),
        };
        if button(ui, lang_rect, "", lang_label, lang_hint, Look::Box).clicked() {
            crate::i18n::toggle_lang();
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
        let import_w = if is_en() { 108. } else { 100. };
        let create = rect(origin, width - create_w, 0., create_w, 36.);
        let add = button(ui, create, "plus", "新建项目", "", Look::Primary);
        if add.clicked() {
            self.creating = Some(String::new());
            self.edit = None;
            ui.memory_mut(|m| m.close_popup());
        }
        let r = rect(origin, width - create_w - 10. - import_w, 0., import_w, 36.);
        let mut import = button(ui, r, "", "", "导入或打开", Look::Box);
        let import_label = tr("导入");
        let import_galley = ui.painter().layout_no_wrap(
            import_label.to_owned(),
            FontId::proportional(13.5),
            p.text,
        );
        let import_span = 15. + 5. + import_galley.size().x + 4. + 13.;
        let ix = r.center().x - import_span * 0.5;
        let iy = r.center().y;
        icon(ui, Pos2::new(ix + 7.5, iy), "plus", 15., p.text);
        ui.painter().galley(
            Pos2::new(ix + 20., iy - import_galley.size().y * 0.5),
            import_galley,
            p.text,
        );
        icon(
            ui,
            Pos2::new(ix + import_span - 6.5, iy),
            "chevron-down",
            13.,
            p.secondary,
        );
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
