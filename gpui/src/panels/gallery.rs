use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use gpui_kit::{
    div, img, px, Context, Entity, ExternalPaths, InteractiveElement, IntoElement, MouseButton,
    ParentElement, PathPromptOptions, Render, StatefulInteractiveElement, Styled, Window,
};

use gpui_kit::component::{scroll::ScrollableElement, tooltip::Tooltip};

use crate::{
    bridge::RenderBridge,
    project::{self, Project},
    state::{EditorState, ProjectState},
    theme,
    thumbnails::ThumbnailCache,
};

pub struct GalleryPanel {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    delete_candidate: Option<(PathBuf, Instant)>,
    thumbnails: ThumbnailCache,
    _subscription: gpui_kit::Subscription,
    error: Option<String>,
    /// Project highlighted in the overview; independent from the loaded editor project.
    pub selected: Option<PathBuf>,
}

fn is_supported_photo(path: &std::path::Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "arw"
            | "cr2"
            | "cr3"
            | "nef"
            | "nrw"
            | "dng"
            | "orf"
            | "raf"
            | "rw2"
            | "pef"
            | "srw"
            | "jpg"
            | "jpeg"
            | "png"
            | "tif"
            | "tiff"
            | "webp"
    )
}

fn expand_photo_paths(paths: Vec<PathBuf>) -> (Vec<PathBuf>, Option<String>) {
    let mut out = Vec::new();
    let mut first_dir_name = None;
    for path in paths {
        if path.is_dir() {
            if first_dir_name.is_none() {
                first_dir_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_owned);
            }
            if let Ok(entries) = std::fs::read_dir(&path) {
                let mut dir_files: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_file() && is_supported_photo(p))
                    .collect();
                dir_files.sort();
                out.extend(dir_files);
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
    (out, first_dir_name)
}

impl GalleryPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        project.update(cx, |state, _| {
            state.summaries = project::list_projects().unwrap_or_default();
        });
        let thumbnails = ThumbnailCache::new();
        let thumbnail_cache = thumbnails.clone();
        cx.spawn(async move |view, cx| {
            let mut revision = 0;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
                let next = thumbnail_cache.revision();
                if next != revision {
                    revision = next;
                    if view.update(cx, |_, cx| cx.notify()).is_err() {
                        break;
                    }
                }
            }
        })
        .detach();
        let subscription = cx.observe(&project, |_, _, cx| cx.notify());
        Self {
            project,
            editor,
            bridge,
            delete_candidate: None,
            thumbnails,
            _subscription: subscription,
            error: None,
            selected: None,
        }
    }

    pub fn error(&self) -> Option<String> {
        self.error.clone()
    }

    pub fn select(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.selected = Some(path);
        cx.notify();
    }

    fn flush_saves(&mut self, cx: &mut Context<Self>) -> bool {
        match self.project.read(cx).save_debouncer.flush() {
            Ok(()) => {
                self.error = None;
                true
            }
            Err(error) => {
                self.error = Some(format!("保存失败：{error:#}"));
                cx.notify();
                false
            }
        }
    }

    /// Load a project into the editor state without changing the workspace.
    /// Returns false when the project could not be opened; the reason is kept in `error`.
    pub fn load(&mut self, path: PathBuf, cx: &mut Context<Self>) -> bool {
        self.project.update(cx, |state, cx| {
            if let Some(current) = state.current {
                state.sync_from_editor(current, self.editor.read(cx));
            }
            state.end_history_gesture();
        });
        if !self.flush_saves(cx) {
            return false;
        }
        eprintln!("[pixelmaster] gallery open path={}", path.display());
        let mut loaded = match project::Project::load(&path) {
            Ok(loaded) => loaded,
            Err(error) => {
                self.error = Some(format!("无法打开工程 {}：{error:#}", path.display()));
                cx.notify();
                return false;
            }
        };
        self.error = None;
        self.selected = Some(path);
        let current = loaded.current.max(0) as usize;
        let photo = loaded.photos.get(current).or_else(|| loaded.photos.first());
        let Some(photo) = photo else {
            let _ = self.bridge.clear_source();
            loaded.current = -1;
            self.project.update(cx, |state, cx| {
                state.store = Some(loaded);
                state.source_path = None;
                state.current = None;
                cx.notify();
            });
            return true;
        };
        let source = photo.path.clone();
        let params = photo.params;
        let curves = photo.curves.clone();
        let local_curves = photo.local_curves.clone();
        let snapshot = photo.editor_snapshot();
        self.project.update(cx, |state, cx| {
            state.current = Some(current);
            state.source_path = Some(source.clone());
            state.store = Some(loaded);
            cx.notify();
        });
        self.editor.update(cx, |state, cx| {
            state.restore_snapshot(&snapshot);
            cx.notify();
        });
        let _ = self.bridge.load_source(source);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
        if let Err(error)=self.bridge.restore_custom_masks(&snapshot.local_masks,params) {
            self.error=Some(format!("恢复基础蒙版失败：{error:#}"));
        }
        let _ = self
            .bridge
            .restore_remove(crate::remove::from_tool_state(&snapshot.tool_state), params);
        true
    }

    /// Open a project for editing: load it, then enter Develop when it has photos.
    pub fn open(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !self.load(path, cx) {
            return;
        }
        if self.project.read(cx).current.is_some() {
            self.editor.update(cx, |state, cx| {
                state.set_mode(crate::state::AppMode::Develop);
                cx.notify();
            });
        }
    }

    /// Append photos to `target` (or the loaded project, or a new project) and
    /// open the first added photo for editing.
    pub fn import_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        let (paths, dir_name) = expand_photo_paths(paths);
        if paths.is_empty() {
            return;
        }
        let mut loaded = self.project.read(cx).store.clone();
        if loaded.is_none() {
            let default_name = dir_name.unwrap_or_else(|| "未命名工程".into());
            loaded = match Project::create(&default_name) {
                Ok(project) => Some(project),
                Err(error) => {
                    self.error = Some(format!("创建失败：{error:#}"));
                    cx.notify();
                    return;
                }
            };
        }
        let Some(mut loaded) = loaded else {
            return;
        };
        let before = loaded.photos.len();
        loaded.append_photos(paths);
        if loaded.photos.len() == before {
            self.error = Some("没有新增照片：文件不存在或已在工程中".into());
            cx.notify();
            return;
        }
        // Open the first newly added photo rather than the project's remembered one.
        loaded.current = before as i32;
        let current = before;
        let Some(photo) = loaded.photos.get(current) else {
            return;
        };
        let source = photo.path.clone();
        let params = photo.params;
        let curves = photo.curves.clone();
        let local_curves = photo.local_curves.clone();
        let snapshot = photo.editor_snapshot();
        if let Err(error) = loaded.save() {
            eprintln!("[pixelmaster] imported project save failed: {error}");
            self.error = Some(format!("工程保存失败：{error:#}"));
        } else {
            self.error = None;
        }
        self.selected = loaded.path.clone();
        self.project.update(cx, |state, cx| {
            state.store = Some(loaded);
            state.current = Some(current);
            state.source_path = Some(source.clone());
            state.summaries = project::list_projects().unwrap_or_default();
            cx.notify();
        });
        self.editor.update(cx, |state, cx| {
            state.restore_snapshot(&snapshot);
            state.set_mode(crate::state::AppMode::Develop);
            cx.notify();
        });
        let _ = self.bridge.load_source(source);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
        if let Err(error)=self.bridge.restore_custom_masks(&snapshot.local_masks,params) {
            self.error=Some(format!("恢复基础蒙版失败：{error:#}"));
        }
        let _ = self
            .bridge
            .restore_remove(crate::remove::from_tool_state(&snapshot.tool_state), params);
    }

    pub fn choose_photos(&self, target: Option<PathBuf>, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("添加照片".into()),
        });
        cx.spawn(async move |view, cx| match receiver.await {
            Ok(Ok(Some(paths))) => {
                let _ = view.update(cx, |panel, cx| {
                    if paths.is_empty() || !panel.flush_saves(cx) {
                        return;
                    }
                    if let Some(path) = target {
                        match Project::load(&path) {
                            Ok(store) => panel.project.update(cx, |state, _| {
                                state.store = Some(store);
                                state.current = None;
                                state.source_path = None;
                            }),
                            Err(error) => {
                                eprintln!(
                                    "[pixelmaster] import target cannot be opened: {}",
                                    path.display()
                                );
                                panel.error =
                                    Some(format!("无法打开目标工程 {}：{error:#}", path.display()));
                                cx.notify();
                                return;
                            }
                        }
                    }
                    panel.import_paths(paths, cx);
                });
            }
            Ok(Ok(None)) => {}
            error => {
                let _ = view.update(cx, |panel, cx| {
                    panel.error = Some(format!("无法打开文件选择器：{error:?}"));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn choose_folder(&self, target: Option<PathBuf>, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("选择文件夹导入图库".into()),
        });
        cx.spawn(async move |view, cx| match receiver.await {
            Ok(Ok(Some(paths))) => {
                let _ = view.update(cx, |panel, cx| {
                    if paths.is_empty() || !panel.flush_saves(cx) {
                        return;
                    }
                    if let Some(path) = target {
                        if let Ok(store) = Project::load(&path) {
                            panel.project.update(cx, |state, _| {
                                state.store = Some(store);
                                state.current = None;
                                state.source_path = None;
                            });
                        }
                    } else if let Some(first_dir) = paths.first() {
                        let name = first_dir
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("未命名工程");
                        if let Ok(store) = Project::create(name) {
                            panel.selected = store.path.clone();
                            panel.project.update(cx, |state, _| {
                                state.store = Some(store);
                                state.current = None;
                                state.source_path = None;
                            });
                        }
                    }
                    panel.import_paths(paths, cx);
                    panel.refresh(cx);
                });
            }
            Ok(Ok(None)) => {}
            error => {
                let _ = view.update(cx, |panel, cx| {
                    panel.error = Some(format!("无法打开文件夹选择器：{error:?}"));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn refresh(&mut self, cx: &mut Context<Self>) {
        match project::list_projects() {
            Ok(summaries) => self.project.update(cx, |state, cx| {
                state.summaries = summaries;
                cx.notify();
            }),
            Err(error) => {
                self.error = Some(format!("无法读取工程目录：{error:#}"));
                cx.notify();
            }
        }
    }

    /// Files dropped on the overview go to the selected project; without a
    /// selection they start a new project instead of a hidden historical one.
    pub fn import_dropped(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        let (expanded, dir_name) = expand_photo_paths(paths);
        if expanded.is_empty() {
            return;
        }
        let target = self.selected.clone();
        if !self.flush_saves(cx) {
            return;
        }
        let default_name = dir_name.as_deref().unwrap_or("未命名工程");
        let store = match target {
            Some(path) => match Project::load(&path) {
                Ok(store) => store,
                Err(error) => {
                    self.error = Some(format!("无法打开目标工程 {}：{error:#}", path.display()));
                    cx.notify();
                    return;
                }
            },
            None => match Project::create(default_name) {
                Ok(store) => store,
                Err(error) => {
                    self.error = Some(format!("创建失败：{error:#}"));
                    cx.notify();
                    return;
                }
            },
        };
        self.project.update(cx, |state, _| {
            state.store = Some(store);
            state.current = None;
            state.source_path = None;
        });
        self.import_paths(expanded, cx);
    }

    fn delete_or_confirm(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let confirmed = self
            .delete_candidate
            .as_ref()
            .is_some_and(|(candidate, at)| {
                candidate == &path && at.elapsed() <= Duration::from_secs(3)
            });
        if !confirmed {
            self.delete_candidate = Some((path, Instant::now()));
            cx.notify();
            return;
        }
        if !self.flush_saves(cx) {
            return;
        }
        if let Err(error) = project::remove_project(&path) {
            self.error = Some(format!("删除失败：{error:#}"));
            cx.notify();
            return;
        }
        let active = self
            .project
            .read(cx)
            .store
            .as_ref()
            .and_then(|p| p.path.as_ref())
            == Some(&path);
        if active {
            self.project.update(cx, |state, cx| {
                state.store = None;
                state.current = None;
                state.source_path = None;
                cx.notify();
            });
            let _ = self.bridge.clear_source();
        }
        if self.selected.as_ref() == Some(&path) {
            self.selected = None;
        }
        self.delete_candidate = None;
        self.refresh(cx);
    }

    pub fn create_project(&mut self, cx: &mut Context<Self>) {
        if !self.flush_saves(cx) {
            return;
        }
        match Project::create("未命名工程") {
            Ok(project) => {
                self.selected = project.path.clone();
                self.project.update(cx, |state, cx| {
                    state.store = Some(project);
                    state.current = None;
                    state.source_path = None;
                    cx.notify();
                });
                let _ = self.bridge.clear_source();
                self.refresh(cx);
            }
            Err(error) => {
                self.error = Some(format!("创建失败：{error:#}"));
                cx.notify();
            }
        }
    }
}

impl Render for GalleryPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let summaries = self.project.read(cx).summaries.clone();
        let loaded = self
            .project
            .read(cx)
            .store
            .as_ref()
            .and_then(|p| p.path.clone());
        let empty = summaries.is_empty();
        let error = self.error.clone();
        let selected = self.selected.clone();
        let cards = summaries.into_iter().enumerate().map(|(index, summary)| {
            let view_open = view.clone();
            let view_open_card = view.clone();
            let view_select = view.clone();
            let view_delete = view.clone();
            let view_right_delete = view.clone();
            let view_add = view.clone();
            let view_add_extra = view.clone();
            let path = summary.path.clone();
            let select_path = path.clone();
            let name = summary.name.clone();
            let tooltip_name = name.clone();
            let photo_count = summary.photo_count;
            let cover_path = summary.cover_path.clone();
            let thumbnail = cover_path
                .as_ref()
                .and_then(|path| self.thumbnails.get(path));
            let delete_path = path.clone();
            let right_path = path.clone();
            let add_path = path.clone();
            let add_extra_path = path.clone();
            let is_selected = selected.as_ref() == Some(&path);
            let is_loaded = loaded.as_ref() == Some(&path);
            let confirmed = self
                .delete_candidate
                .as_ref()
                .is_some_and(|(candidate, at)| {
                    candidate == &path && at.elapsed() <= Duration::from_secs(3)
                });
            div()
                .id(("project-card", index))
                .relative()
                .w(px(220.0))
                .h(px(184.0))
                .flex_shrink_0()
                .rounded(px(6.0))
                .cursor_pointer()
                .hover(|style| style.border_color(theme::rgb(theme::TEXT_SECONDARY)))
                .flex()
                .flex_col()
                .gap_1()
                .p_3()
                .bg(theme::rgb(if is_selected {
                    0x3A3A3A
                } else {
                    theme::RAISED_BG
                }))
                .border_1()
                .border_color(theme::rgb(if is_selected {
                    theme::ACCENT
                } else {
                    theme::RAISED_BORDER
                }))
                .children(
                    cover_path
                        .clone()
                        .map(|path| self.thumbnails.visible_request(path)),
                )
                .child(
                    div()
                        .id(("project-name", index))
                        .h(px(20.0))
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .gap_1()
                        .text_color(theme::rgb(theme::TEXT_PRIMARY))
                        .text_sm()
                        .tooltip(move |window, cx| {
                            Tooltip::new(tooltip_name.clone()).build(window, cx)
                        })
                        .child(div().flex_1().min_w_0().truncate().child(name))
                        .children(is_loaded.then(|| {
                            div()
                                .flex_shrink_0()
                                .text_xs()
                                .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                .child("编辑中")
                        })),
                )
                .child(
                    div()
                        .h(px(100.0))
                        .flex_shrink_0()
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(theme::rgb(theme::APP_BG))
                        .child(if let Some(image) = thumbnail {
                            img(image).size_full().into_any_element()
                        } else {
                            div()
                                .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                .text_xs()
                                .child(match cover_path.as_ref() {
                                    None => "空图库 · 点击添加照片",
                                    Some(path) if self.thumbnails.is_failed(path) => "预览不可用",
                                    _ => "缩略图加载中",
                                })
                                .into_any_element()
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(theme::rgb(theme::TEXT_SECONDARY))
                        .child(format!("{} 张", photo_count))
                        .children((photo_count > 0).then(|| {
                            div()
                                .id(("project-add", index))
                                .px_1()
                                .text_color(theme::rgb(theme::ACCENT))
                                .child("＋加图")
                                .on_click(move |_, _, cx| {
                                    cx.stop_propagation();
                                    view_add_extra.update(cx, |panel, cx| {
                                        panel.choose_photos(Some(add_extra_path.clone()), cx)
                                    });
                                })
                        }))
                        .child(
                            div()
                                .id(("project-open", index))
                                .px_1()
                                .text_color(theme::rgb(theme::ACCENT))
                                .child(if photo_count == 0 {
                                    "添加照片"
                                } else {
                                    "打开"
                                })
                                .on_click(move |_, _, cx| {
                                    cx.stop_propagation();
                                    if photo_count == 0 {
                                        view_add.update(cx, |panel, cx| {
                                            panel.choose_photos(Some(add_path.clone()), cx)
                                        });
                                    } else {
                                        view_open
                                            .update(cx, |panel, cx| panel.open(path.clone(), cx));
                                    }
                                }),
                        )
                        .child(
                            div()
                                .id(("project-delete", index))
                                .px_1()
                                .text_color(theme::rgb(if confirmed {
                                    theme::HISTO_R
                                } else {
                                    theme::TEXT_SECONDARY
                                }))
                                .child(if confirmed {
                                    "确认删除？"
                                } else {
                                    "删除"
                                })
                                .on_click(move |_, _, cx| {
                                    cx.stop_propagation();
                                    view_delete.update(cx, |panel, cx| {
                                        panel.delete_or_confirm(delete_path.clone(), cx)
                                    });
                                }),
                        ),
                )
                .on_click(move |event, _, cx| {
                    if event.click_count() >= 2 {
                        view_open_card.update(cx, |panel, cx| panel.open(select_path.clone(), cx))
                    } else {
                        view_select.update(cx, |panel, cx| panel.select(select_path.clone(), cx))
                    }
                })
                .on_mouse_down(MouseButton::Right, move |_, _, cx| {
                    cx.stop_propagation();
                    view_right_delete.update(cx, |panel, cx| {
                        panel.delete_or_confirm(right_path.clone(), cx)
                    });
                })
        });
        let view = view.clone();
        let choose = view.clone();
        let choose_dir = view.clone();
        let choose_files = view.clone();
        let drop_view = view.clone();
        let selected_for_add = self.selected.clone();
        div()
            .id("gallery-scroll")
            .size_full()
            .min_h_0()
            .overflow_hidden()
            .flex()
            .flex_col()
            .gap_3()
            .p_5()
            .bg(theme::rgb(theme::RAISED_BG))
            .on_drop::<ExternalPaths>(move |paths, _, cx| {
                drop_view.update(cx, |panel, cx| {
                    panel.import_dropped(paths.paths().to_vec(), cx)
                });
            })
            .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(theme::rgb(theme::HAIRLINE)))
            .child(
                div()
                    .h(px(40.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap_3()
                            .child(
                                div()
                                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                                    .text_lg()
                                    .child("全部图库 / 文件夹"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                    .child("图库、项目与文件夹等价 · 单击选择 · 双击打开 · 支持拖入照片或文件夹"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .id("import-folder-project")
                                    .cursor_pointer()
                                    .rounded(px(4.0))
                                    .px_3()
                                    .py_2()
                                    .bg(theme::rgb(theme::CARD_SURFACE))
                                    .border_1()
                                    .border_color(theme::rgb(theme::RAISED_BORDER))
                                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                                    .on_click(move |_, _, cx| {
                                        choose_dir.update(cx, |panel, cx| {
                                            panel.choose_folder(None, cx)
                                        })
                                    })
                                    .child("📁 导入文件夹"),
                            )
                            .child(
                                div()
                                    .id("add-photos-project")
                                    .cursor_pointer()
                                    .rounded(px(4.0))
                                    .px_3()
                                    .py_2()
                                    .bg(theme::rgb(theme::CARD_SURFACE))
                                    .border_1()
                                    .border_color(theme::rgb(theme::RAISED_BORDER))
                                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                                    .on_click(move |_, _, cx| {
                                        let target = selected_for_add.clone();
                                        choose_files.update(cx, |panel, cx| {
                                            panel.choose_photos(target, cx)
                                        })
                                    })
                                    .child("＋ 添加照片"),
                            )
                            .child(
                                div()
                                    .id("new-project")
                                    .cursor_pointer()
                                    .rounded(px(4.0))
                                    .px_3()
                                    .py_2()
                                    .bg(theme::rgb(theme::ACCENT))
                                    .text_color(theme::rgb(theme::ON_ACCENT))
                                    .on_click(move |_, _, cx| {
                                        choose.update(cx, |panel, cx| panel.create_project(cx))
                                    })
                                    .child("＋ 新建图库/文件夹"),
                            ),
                    ),
            )
            .children(error.map(|message| {
                div()
                    .text_sm()
                    .text_color(theme::rgb(theme::HISTO_R))
                    .child(message)
            }))
            .children(empty.then(|| {
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_2()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("还没有图库 / 文件夹")
                    .child(
                        div()
                            .id("gallery-empty-import")
                            .px_3()
                            .py_2()
                            .bg(theme::rgb(theme::ACCENT))
                            .text_color(theme::rgb(theme::ON_ACCENT))
                            .on_click(move |_, _, cx| {
                                view.update(cx, |panel, cx| panel.choose_photos(None, cx))
                            })
                            .child("打开照片并创建图库"),
                    )
            }))
            .children((!empty).then(|| {
                div()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scrollbar()
                    .child(div().flex().flex_wrap().gap_3().children(cards))
            }))
    }
}
