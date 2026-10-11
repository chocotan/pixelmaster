use std::sync::Arc;

use gpui_kit::{
    div, img, px, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

use gpui_kit::component::scroll::ScrollableElement;

use crate::{
    bridge::RenderBridge,
    project::Project,
    state::{EditorState, ProjectState},
    theme,
    thumbnails::ThumbnailCache,
};

pub struct FilmstripPanel {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    thumbnails: ThumbnailCache,
    _subscription: gpui_kit::Subscription,
    scroll: gpui_kit::ScrollHandle,
    last_selection: Option<(Option<std::path::PathBuf>, usize)>,
}

impl FilmstripPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let thumbnails = ThumbnailCache::new();
        let thumbnail_cache = thumbnails.clone();
        cx.spawn(async move |view, cx| {
            let mut revision = 0;
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(100))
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
            thumbnails,
            _subscription: subscription,
            scroll: gpui_kit::ScrollHandle::new(),
            last_selection: None,
        }
    }

    pub fn activate(&self, index: usize, cx: &mut Context<Self>) {
        if self.project.read(cx).current == Some(index) {
            return;
        }
        self.project.update(cx, |state, cx| {
            if let Some(current) = state.current {
                state.sync_from_editor(current, self.editor.read(cx));
            }
            state.end_history_gesture();
        });
        let Some(project) = self.project.read(cx).store.clone() else {
            return;
        };
        let Some(photo) = project.photos.get(index) else {
            return;
        };
        let path = photo.path.clone();
        let params = photo.params;
        let curves = photo.curves.clone();
        let local_curves = photo.local_curves.clone();
        let snapshot = photo.editor_snapshot();
        self.project.update(cx, |state, cx| {
            state.current = Some(index);
            state.source_path = Some(path.clone());
            if let Some(store) = state.store.as_mut() {
                store.current = index as i32;
                state.save_debouncer.schedule(store);
            }
            cx.notify();
        });
        self.editor.update(cx, |state, cx| {
            state.restore_snapshot(&snapshot);
            cx.notify();
        });
        let _ = self.bridge.load_source(path);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
        if let Err(error)=self.bridge.restore_custom_masks(&snapshot.local_masks,params) {
            eprintln!("[pixelmaster] restore masks failed: {error:#}");
        }
        let _ = self
            .bridge
            .restore_remove(crate::remove::from_tool_state(&snapshot.tool_state), params);
    }
}

impl Render for FilmstripPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let (photos, current) = self
            .project
            .read(cx)
            .store
            .as_ref()
            .map(|project: &Project| (project.photos.clone(), project.current.max(0) as usize))
            .unwrap_or_default();
        eprintln!(
            "[pixelmaster] filmstrip photos={} current={current}",
            photos.len()
        );
        let selection = (
            self.project
                .read(cx)
                .store
                .as_ref()
                .and_then(|p| p.path.clone()),
            current,
        );
        if self.last_selection.as_ref() != Some(&selection) {
            self.scroll.scroll_to_item(current);
            self.last_selection = Some(selection);
        }
        let items = photos.into_iter().enumerate().map(|(index, photo)| {
            let view = view.clone();
            let path = photo.path.clone();
            let thumbnail = self.thumbnails.get(&path);
            div()
                .id(("filmstrip-photo", index))
                .relative()
                .w(px(98.0))
                .h(px(86.0))
                .p_1()
                .flex_shrink_0()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .bg(theme::rgb(if index == current {
                    0x555555
                } else {
                    theme::RAISED_BG
                }))
                .border_1()
                .border_color(theme::rgb(if index == current {
                    theme::ACCENT
                } else {
                    theme::HAIRLINE
                }))
                .text_color(theme::rgb(if index == current {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                }))
                .text_xs()
                .child(self.thumbnails.visible_request(path.clone()))
                .child(if let Some(image) = thumbnail {
                    img(image).size_full().into_any_element()
                } else {
                    div()
                        .text_color(theme::rgb(theme::TEXT_DISABLED))
                        .child(if self.thumbnails.is_failed(&path) {
                            "预览不可用"
                        } else {
                            "缩略图加载中"
                        })
                        .into_any_element()
                })
                .tooltip({
                    let name = format!(
                        "{} · {}",
                        index + 1,
                        path.file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    );
                    move |window, cx| {
                        gpui_kit::component::tooltip::Tooltip::new(name.clone()).build(window, cx)
                    }
                })
                .on_click(move |_, _, cx| view.update(cx, |panel, cx| panel.activate(index, cx)))
        });
        div()
            .id("filmstrip-scroll")
            .w_full()
            .min_w_0()
            .h_full()
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap_1()
            .px_3()
            .overflow_x_scroll()
            .track_scroll(&self.scroll)
            .bg(theme::rgb(theme::PANEL_BG))
            .border_t_1()
            .border_color(theme::rgb(theme::HAIRLINE))
            .children(items)
            .horizontal_scrollbar(&self.scroll)
    }
}
