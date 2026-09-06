mod bridge;
mod panels;
mod project;
mod state;
mod theme;
mod thumbnails;
mod widgets;

use std::{env, path::PathBuf, sync::Arc};

use bridge::RenderBridge;
use gpui_kit::{
    component::{Root, WindowExt}, div, point, px, size, AppContext, Bounds, Context, Entity,
    ExternalPaths, InteractiveElement,
    IntoElement, ParentElement, Render, StatefulInteractiveElement, Styled, Window, WindowBounds,
    WindowOptions,
};
use panels::{
    adjustment::AdjustmentPanel, canvas::CanvasView, export::ExportPanel,
    filmstrip::FilmstripPanel, gallery::GalleryPanel, local_tone::LocalTonePanel,
    portrait::PortraitPanel,
};
use state::{
    AppEntities, AppMode, EditorState, ExportState, InspectorTab, ProjectState, RenderState,
};
use theme::rgb;

struct PixelMaster {
    entities: AppEntities,
    canvas: Entity<CanvasView>,
    adjustment: Entity<AdjustmentPanel>,
    portrait: Entity<PortraitPanel>,
    local_tone: Entity<LocalTonePanel>,
    gallery: Entity<GalleryPanel>,
    filmstrip: Entity<FilmstripPanel>,
    export: Entity<ExportPanel>,
    _keyboard: gpui_kit::Subscription,
}

impl PixelMaster {
    fn new(cx: &mut Context<Self>, entities: AppEntities, bridge: Arc<RenderBridge>) -> Self {
        let canvas = cx.new(|_| {
            CanvasView::new(
                entities.render.clone(),
                entities.editor.clone(),
                entities.project.clone(),
                bridge.clone(),
            )
        });
        let adjustment = cx.new(|cx| {
            AdjustmentPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
            )
        });
        let portrait = cx.new(|cx| {
            PortraitPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
            )
        });
        let local_tone = cx.new(|cx| {
            LocalTonePanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
            )
        });
        let gallery = cx.new(|cx| {
            GalleryPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                bridge.clone(),
            )
        });
        let filmstrip = cx.new(|cx| {
            FilmstripPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                bridge.clone(),
            )
        });
        let export =
            cx.new(|_| ExportPanel::new(entities.project.clone(), entities.export.clone(), bridge));
        let keyboard = cx.observe_keystrokes({
            let editor = entities.editor.clone();
            let canvas = canvas.clone();
            move |_, event, window, cx| {
                if matches!(event.keystroke.key.as_str(), "\\" | "backslash") {
                    canvas.update(cx, |view, cx| view.compare_start(cx));
                    return;
                }
                if window.has_focused_input(cx) {
                    return;
                }
                let mode = match event.keystroke.key.as_str() {
                    "1" => Some(AppMode::Library),
                    "2" => Some(AppMode::Develop),
                    "3" => Some(AppMode::AiRetouch),
                    "4" => Some(AppMode::Export),
                    _ => None,
                };
                if let Some(mode) = mode {
                    editor.update(cx, |state, cx| {
                        state.mode = mode;
                        if mode == AppMode::AiRetouch {
                            state.inspector_tab = InspectorTab::Portrait;
                        }
                        cx.notify();
                    });
                }
            }
        });
        Self {
            entities,
            canvas,
            adjustment,
            portrait,
            local_tone,
            gallery,
            filmstrip,
            export,
            _keyboard: keyboard,
        }
    }

    fn rail_button(
        &self,
        id: &'static str,
        short: &'static str,
        mode: AppMode,
        active: AppMode,
    ) -> impl IntoElement {
        let editor = self.entities.editor.clone();
        div()
            .id(id)
            .w(px(56.0))
            .h(px(36.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_center()
            .text_sm()
            .text_color(rgb(if mode == active {
                theme::ACCENT
            } else {
                theme::TEXT_SECONDARY
            }))
            .bg(rgb(if mode == active {
                theme::RAISED_BG
            } else {
                theme::PANEL_BG
            }))
            .on_click(move |_, _, cx| {
                editor.update(cx, |editor, cx| {
                    editor.mode = mode;
                    if mode == AppMode::AiRetouch
                        && !matches!(
                            editor.inspector_tab,
                            InspectorTab::Portrait | InspectorTab::LocalTone
                        )
                    {
                        editor.inspector_tab = InspectorTab::Portrait;
                    }
                    cx.notify();
                });
            })
            .child(short)
    }

    fn render_rail(&self, cx: &Context<Self>) -> impl IntoElement {
        let active = self.entities.editor.read(cx).mode;
        div()
            .w(px(56.0))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .items_center()
            .gap_2()
            .p_0()
            .bg(rgb(theme::PANEL_BG))
            .border_r_1()
            .border_color(rgb(theme::HAIRLINE))
            .child(self.rail_button("Library", "图库", AppMode::Library, active))
            .child(self.rail_button("Develop", "修图", AppMode::Develop, active))
            .child(self.rail_button("AI Retouch", "精修", AppMode::AiRetouch, active))
            .child(self.rail_button("Export", "导出", AppMode::Export, active))
    }

    fn render_ai_inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let active = self.entities.editor.read(cx).inspector_tab;
        let editor = self.entities.editor.clone();
        let tab = |id: &'static str, label: &'static str, tab: InspectorTab| {
            let editor = editor.clone();
            div()
                .id(id)
                .flex_1()
                .h(px(28.0))
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(rgb(if active == tab {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                }))
                .bg(rgb(if active == tab {
                    theme::AI_ACCENT
                } else {
                    theme::RAISED_BG
                }))
                .on_click(move |_, _, cx| {
                    editor.update(cx, |state, cx| {
                        state.inspector_tab = tab;
                        cx.notify();
                    })
                })
                .child(label)
        };
        let body = match active {
            InspectorTab::LocalTone => self.local_tone.clone().into_any_element(),
            _ => self.portrait.clone().into_any_element(),
        };
        div()
            .w(px(300.0))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex()
                    .gap_1()
                    .p_2()
                    .bg(rgb(theme::PANEL_BG))
                    .child(tab("ai-portrait-tab", "人像", InspectorTab::Portrait))
                    .child(tab("ai-local-tab", "局部影调", InspectorTab::LocalTone)),
            )
            .child(body)
    }

    fn render_inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        match self.entities.editor.read(cx).mode {
            AppMode::AiRetouch => self.render_ai_inspector(cx).into_any_element(),
            AppMode::Library | AppMode::Export => div()
                .w(px(0.0))
                .h_full()
                .bg(rgb(theme::APP_BG))
                .into_any_element(),
            AppMode::Develop => self.adjustment.clone().into_any_element(),
        }
    }
}

impl Render for PixelMaster {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = self.entities.editor.read(cx).mode;
        let (title, center) = match mode {
            AppMode::Library => ("Library", self.gallery.clone().into_any_element()),
            AppMode::Export => ("Export", self.export.clone().into_any_element()),
            AppMode::Develop | AppMode::AiRetouch => (
                if mode == AppMode::Develop {
                    "Develop"
                } else {
                    "AI Retouch"
                },
                self.canvas.clone().into_any_element(),
            ),
        };
        let inspector_width = if matches!(mode, AppMode::Library | AppMode::Export) {
            0.0
        } else {
            300.0
        };
        let gallery = self.gallery.clone();
        let canvas_for_release = self.canvas.clone();
        div()
            .id("pixelmaster-root")
            .size_full()
            .on_key_up(move |event, _, cx| {
                if matches!(event.keystroke.key.as_str(), "\\" | "backslash") {
                    canvas_for_release.update(cx, |view, cx| view.compare_end(cx));
                    cx.stop_propagation();
                }
            })
            .on_drop::<ExternalPaths>(move |paths, _, cx| {
                gallery.update(cx, |panel, cx| panel.import_paths(paths.paths().to_vec(), cx));
            })
            .flex()
            .flex_col()
            .bg(rgb(theme::APP_BG))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .child(self.render_rail(cx))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .min_h_0()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .h(px(44.0))
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .px_4()
                                    .border_b_1()
                                    .border_color(rgb(theme::HAIRLINE))
                                    .text_color(rgb(theme::TEXT_PRIMARY))
                                    .child(title),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .min_h_0()
                                    .flex()
                                    .flex_col()
                                    .child(center),
                            ),
                    )
                    .child(
                        div()
                            .w(px(inspector_width))
                            .flex_shrink_0()
                            .flex()
                            .flex_col()
                            .child(self.render_inspector(cx)),
                    ),
            )
            .child(
                div()
                    .h(px(88.0))
                    .flex_shrink_0()
                    .flex()
                    .child(self.filmstrip.clone()),
            )
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let mut positional = None;
    let mut grab_path = None;
    while let Some(arg) = args.next() {
        if arg == "--grab" {
            grab_path = args.next().map(PathBuf::from);
        } else if positional.is_none() {
            positional = Some(arg);
        }
    }
    let source_path = positional.map(|path| {
        let path = PathBuf::from(path);
        if path.exists() {
            path
        } else {
            env::current_dir().unwrap_or_default().join("..").join(path)
        }
    });
    gpui_kit::application().run(move |cx| {
        gpui_kit::init(cx);
        cx.spawn(async move |cx| {
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(Bounds {
                        origin: point(px(0.0), px(0.0)),
                        size: size(px(1440.0), px(900.0)),
                    })),
                    window_min_size: Some(size(px(1440.0), px(900.0))),
                    ..Default::default()
                },
                |window, cx| {
                    let project = cx.new(|_| ProjectState::default());
                    let editor = cx.new(|_| EditorState::default());
                    let render = cx.new(|_| RenderState::default());
                    let export = cx.new(|_| ExportState::default());
                    let entities = AppEntities {
                        project,
                        editor: editor.clone(),
                        render: render.clone(),
                        export: export.clone(),
                    };
                    let mut bridge = RenderBridge::new();
                    bridge.start_event_pump(render, editor.clone(), export, cx, grab_path.clone());
                    let bridge = Arc::new(bridge);
                    let app = cx.new(|cx| PixelMaster::new(cx, entities, bridge.clone()));
                    if let Some(path) = source_path.clone() {
                        if let Err(error) = bridge.load_source(path) {
                            eprintln!("[pixelmaster] load request failed: {error}");
                        } else if let Err(error) =
                            bridge.submit_render(pm_engine::AdjustParams::default(), 1536, 1024)
                        {
                            eprintln!("[pixelmaster] initial render request failed: {error}");
                        }
                    }
                    cx.new(|cx| Root::new(app, window, cx))
                },
            )
            .expect("failed to open PixelMaster window");
        })
        .detach();
    });
}
