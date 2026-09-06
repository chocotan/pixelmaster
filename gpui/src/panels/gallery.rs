use std::{path::PathBuf, sync::Arc, time::{Duration, Instant}};

use gpui_kit::{
    div, img, px, AppContext, Context, Entity, ExternalPaths, InteractiveElement,
    IntoElement, ParentElement, PathPromptOptions, Render, StatefulInteractiveElement, Styled, Window,
};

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
        for summary in project.read(cx).summaries.iter() {
            if let Some(path) = &summary.cover_path {
                thumbnails.request(path);
            }
        }
        let thumbnail_cache = thumbnails.clone();
        cx.spawn(async move |view, cx| {
            let mut revision = 0;
            loop {
                cx.background_executor().timer(Duration::from_millis(100)).await;
                let next = thumbnail_cache.revision();
                if next != revision {
                    revision = next;
                    if view.update(cx, |_, cx| cx.notify()).is_err() {
                        break;
                    }
                }
            }
        }).detach();
        Self {
            project,
            editor,
            bridge,
            delete_candidate: None,
            thumbnails,
        }
    }

    fn open(&self, path: PathBuf, cx: &mut Context<Self>) {
        eprintln!("[pixelmaster] gallery open path={}", path.display());
        let Ok(mut loaded) = project::Project::load(&path) else {
            return;
        };
        let current = loaded.current.max(0) as usize;
        let photo = loaded.photos.get(current).or_else(|| loaded.photos.first());
        let Some(photo) = photo else {
            loaded.current = -1;
            self.project.update(cx, |state, cx| {
                state.store = Some(loaded);
                state.source_path = None;
                state.current = None;
                cx.notify();
            });
            return;
        };
        let source = photo.path.clone();
        let params = photo.params;
        let curves = photo.curves.clone();
        let local_curves = photo.local_curves.clone();
        self.project.update(cx, |state, cx| {
            state.current = Some(current);
            state.source_path = Some(source.clone());
            state.store = Some(loaded);
            cx.notify();
        });
        self.editor.update(cx, |state, cx| {
            state.params = params;
            state.curves = curves.clone();
            state.local_curves = local_curves.clone();
            state.mode = crate::state::AppMode::Develop;
            cx.notify();
        });
        let _ = self.bridge.load_source(source);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
    }

    pub fn import_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        let mut loaded = self.project.read(cx).store.clone();
        if loaded.is_none() {
            loaded = Project::create("未命名工程").ok();
        }
        let Some(mut loaded) = loaded else {
            return;
        };
        let before = loaded.photos.len();
        loaded.append_photos(paths);
        if loaded.photos.len() == before {
            return;
        }
        let current = loaded.current.max(0) as usize;
        let Some(photo) = loaded.photos.get(current) else {
            return;
        };
        let source = photo.path.clone();
        let params = photo.params;
        let curves = photo.curves.clone();
        let local_curves = photo.local_curves.clone();
        if let Err(error) = loaded.save() {
            eprintln!("[pixelmaster] imported project save failed: {error}");
        }
        self.project.update(cx, |state, cx| {
            state.store = Some(loaded);
            state.current = Some(current);
            state.source_path = Some(source.clone());
            state.summaries = project::list_projects().unwrap_or_default();
            cx.notify();
        });
        self.editor.update(cx, |state, cx| {
            state.params = params;
            state.curves = curves.clone();
            state.local_curves = local_curves.clone();
            state.mode = crate::state::AppMode::Develop;
            cx.notify();
        });
        let _ = self.bridge.load_source(source);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
    }

    fn choose_photos(&self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("打开照片".into()),
        });
        cx.spawn(async move |view, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                let _ = view.update(cx, |panel, cx| panel.import_paths(paths, cx));
            }
        })
        .detach();
    }

    fn refresh(&mut self, cx: &mut Context<Self>) {
        self.project.update(cx, |state, cx| {
            state.summaries = project::list_projects().unwrap_or_default();
            cx.notify();
        });
    }
}

impl Render for GalleryPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let summaries = self.project.read(cx).summaries.clone();
        let empty = summaries.is_empty();
        let cards = summaries.into_iter().enumerate().map(|(index, summary)| {
            let view_open = view.clone();
            let view_delete = view.clone();
            let view_add = view.clone();
            let path = summary.path.clone();
            let name = summary.name.clone();
            let photo_count = summary.photo_count;
            let cover_path = summary.cover_path.clone();
            if let Some(path) = &cover_path {
                self.thumbnails.request(path);
            }
            let thumbnail = cover_path.as_ref().and_then(|path| self.thumbnails.get(path));
            let delete_path = path.clone();
            let confirmed = self
                .delete_candidate
                .as_ref()
                .is_some_and(|(candidate, at)| candidate == &path && at.elapsed() <= Duration::from_secs(3));
            div()
                .id(("project-card", index))
                .w(px(220.0))
                .h(px(156.0))
                .flex()
                .flex_col()
                .gap_1()
                .p_3()
                .bg(theme::rgb(theme::RAISED_BG))
                .border_1()
                .border_color(theme::rgb(theme::RAISED_BORDER))
                .child(div().text_color(theme::rgb(theme::TEXT_PRIMARY)).text_sm().child(name))
                .child(
                    div()
                        .h(px(100.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(theme::rgb(theme::APP_BG))
                        .child(if let Some(image) = thumbnail {
                            img(image).size_full().into_any_element()
                        } else {
                            div()
                                .text_color(theme::rgb(theme::TEXT_DISABLED))
                                .child("缩略图加载中")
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
                        .child(format!("{} 张照片", photo_count))
                        .child(
                            div()
                                .id(("project-add", index))
                                .px_2()
                                .text_color(theme::rgb(theme::ACCENT))
                                .child("添加照片")
                                .on_click(move |_, _, cx| {
                                    cx.stop_propagation();
                                    view_add.update(cx, |panel, cx| panel.choose_photos(cx));
                                }),
                        )
                        .child(
                            div()
                                .id(("project-delete", index))
                                .px_2()
                                .text_color(theme::rgb(if confirmed { theme::HISTO_R } else { theme::TEXT_SECONDARY }))
                                .child(if confirmed { "确认删除？" } else { "删除" })
                                .on_click(move |_, _, cx| {
                                    cx.stop_propagation();
                                    view_delete.update(cx, |panel, cx| {
                                        if panel.delete_candidate.as_ref().is_some_and(|(candidate, at)| candidate == &delete_path && at.elapsed() <= Duration::from_secs(3)) {
                                            let _ = project::remove_project(&delete_path);
                                            panel.delete_candidate = None;
                                            panel.refresh(cx);
                                        } else {
                                            panel.delete_candidate = Some((delete_path.clone(), Instant::now()));
                                            cx.notify();
                                        }
                                    });
                                }),
                        ),
                )
                .on_click(move |_, _, cx| view_open.update(cx, |panel, cx| panel.open(path.clone(), cx)))
        });
        let view = view.clone();
        let choose = view.clone();
        let drop_view = view.clone();
        div()
            .id("gallery-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_5()
            .bg(theme::rgb(theme::APP_BG))
            .on_drop::<ExternalPaths>(move |paths, _, cx| {
                drop_view.update(cx, |panel, cx| panel.import_paths(paths.paths().to_vec(), cx));
            })
            .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(theme::rgb(theme::HAIRLINE)))
            .child(
                div()
                    .relative()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_color(theme::rgb(theme::TEXT_PRIMARY)).text_lg().child("全部工程"))
                    .child(
                        div()
                            .id("new-project")
                            .absolute()
                            .left(px(1000.0))
                            .px_3()
                            .py_2()
                            .bg(theme::rgb(theme::ACCENT))
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .on_click(move |_, _, cx| {
                                if let Ok(project) = Project::create("未命名工程") {
                                    choose.update(cx, |panel, cx| {
                                        panel.project.update(cx, |state, cx| {
                                            state.store = Some(project);
                                            cx.notify();
                                        });
                                        panel.refresh(cx);
                                    });
                                }
                            })
                            .child("新建工程"),
                    ),
            )
            .child(if empty {
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_2()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("还没有工程")
                    .child(
                        div()
                            .id("gallery-empty-import")
                            .px_3()
                            .py_2()
                            .bg(theme::rgb(theme::ACCENT))
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .on_click(move |_, _, cx| view.update(cx, |panel, cx| panel.choose_photos(cx)))
                            .child("打开照片"),
                    )
            } else {
                div()
            })
            .child(div().flex().flex_wrap().gap_3().children(cards))
    }
}
