use std::sync::Arc;

use gpui_kit::{
    div, img, px, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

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
                cx.background_executor().timer(std::time::Duration::from_millis(100)).await;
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
            thumbnails,
        }
    }

    fn activate(&self, index: usize, cx: &mut Context<Self>) {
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
            state.params = params;
            state.curves = curves.clone();
            state.local_curves = local_curves.clone();
            cx.notify();
        });
        let _ = self.bridge.load_source(path);
        let _ = self.bridge.restore_editor(params, &curves, &local_curves);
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
        let items = photos.into_iter().enumerate().map(|(index, photo)| {
            let view = view.clone();
            let path = photo.path.clone();
            self.thumbnails.request(&path);
            let thumbnail = self.thumbnails.get(&path);
            div()
                .id(("filmstrip-photo", index))
                .w(px(96.0))
                .h(px(72.0))
                .flex_shrink_0()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .bg(theme::rgb(theme::RAISED_BG))
                .border_b_1()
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
                .child(if let Some(image) = thumbnail {
                    img(image).size_full().into_any_element()
                } else {
                    div()
                        .text_color(theme::rgb(theme::TEXT_DISABLED))
                        .child("缩略图加载中")
                        .into_any_element()
                })
                .on_click(move |_, _, cx| view.update(cx, |panel, cx| panel.activate(index, cx)))
        });
        div()
            .h(px(88.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .overflow_hidden()
            .bg(theme::rgb(theme::PANEL_BG))
            .border_t_1()
            .border_color(theme::rgb(theme::HAIRLINE))
            .children(items)
    }
}
