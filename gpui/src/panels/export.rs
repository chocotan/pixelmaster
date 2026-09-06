use std::sync::Arc;

use gpui_kit::{
    div, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

use gpui_kit::component::scroll::ScrollableElement;

use crate::{
    bridge::{ExportItem, RenderBridge},
    project::project_root,
    state::{ExportState, ProjectState},
    theme,
};

pub struct ExportPanel {
    project: Entity<ProjectState>,
    export: Entity<ExportState>,
    bridge: Arc<RenderBridge>,
}

impl ExportPanel {
    pub fn new(
        project: Entity<ProjectState>,
        export: Entity<ExportState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        Self {
            project,
            export,
            bridge,
        }
    }

    fn start(&self, cx: &mut Context<Self>) {
        let Some(project) = self.project.read(cx).store.clone() else {
            return;
        };
        if project.photos.is_empty() {
            return;
        }
        let name = project
            .path
            .as_ref()
            .and_then(|path| path.file_stem())
            .and_then(|value| value.to_str())
            .unwrap_or("project");
        let output_root = match project_root() {
            Ok(root) => root.join("exports").join(name),
            Err(error) => {
                eprintln!("[pixelmaster] export directory: {error}");
                return;
            }
        };
        let jobs = project
            .photos
            .iter()
            .enumerate()
            .map(|(index, photo)| {
                let stem = photo
                    .path
                    .file_stem()
                    .and_then(|value| value.to_str())
                    .unwrap_or("photo");
                let output = output_root.join(format!("{index:04}-{stem}.jpg"));
                crate::state::ExportJob {
                    path: photo.path.clone(),
                    output,
                    progress: 0.0,
                    ok: true,
                    reason: None,
                }
            })
            .collect::<Vec<_>>();
        let items = jobs
            .iter()
            .zip(project.photos.iter())
            .map(|(job, photo)| ExportItem {
                input: photo.path.clone(),
                output: job.output.clone(),
                params: photo.params,
                curves: photo.curves.clone(),
            })
            .collect::<Vec<_>>();
        self.export.update(cx, |state, cx| {
            state.jobs = jobs;
            state.running = true;
            cx.notify();
        });
        if let Err(error) = self.bridge.export_queue(items) {
            self.export.update(cx, |state, cx| {
                state.running = false;
                for job in &mut state.jobs {
                    job.progress = 1.0;
                    job.ok = false;
                }
                cx.notify();
            });
        }
    }
}

impl Render for ExportPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let running = self.export.read(cx).running;
        let jobs = self.export.read(cx).jobs.clone();
        let button = {
            let view = view.clone();
            div()
                .id("export-start")
                .absolute()
                .left(px(1000.0))
                .top(px(4.0))
                .px_3()
                .py_2()
                .bg(theme::rgb(if running {
                    theme::RAISED_BG
                } else {
                    theme::ACCENT
                }))
                .text_color(theme::rgb(theme::TEXT_PRIMARY))
                .child(if running {
                    "导出中"
                } else {
                    "导出全部照片"
                })
                .on_click(move |_, _, cx| {
                    view.update(cx, |panel, cx| {
                        if !panel.export.read(cx).running {
                            panel.start(cx);
                        }
                    })
                })
        };
        let rows = jobs.into_iter().enumerate().map(|(index, job)| {
            let progress = job.progress.clamp(0.0, 1.0);
            div()
                .id(("export-job", index))
                .w_full()
                .flex()
                .flex_col()
                .gap_1()
                .p_3()
                .bg(theme::rgb(theme::RAISED_BG))
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_color(theme::rgb(theme::TEXT_PRIMARY))
                        .child(
                            job.path
                                .file_name()
                                .and_then(|value| value.to_str())
                                .unwrap_or("photo")
                                .to_string(),
                        )
                        .child(if progress < 1.0 {
                            "导出中"
                        } else if job.ok {
                            "完成"
                        } else {
                            "失败"
                        }),
                )
                .child(
                    div()
                        .h(px(6.0))
                        .w_full()
                        .bg(theme::rgb(theme::HAIRLINE))
                        .child(div().h(px(6.0)).w(px(260.0 * progress)).bg(theme::rgb(
                            if progress >= 1.0 {
                                theme::SUCCESS
                            } else {
                                theme::ACCENT
                            },
                        ))),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::rgb(if job.ok {
                            theme::TEXT_DISABLED
                        } else {
                            theme::HISTO_R
                        }))
                        .child(job.reason.unwrap_or_else(|| job.output.display().to_string())),
                )
        });
        let header_view = view.clone();
        div()
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_5()
            .bg(theme::rgb(theme::APP_BG))
            .child(
                div()
                    .relative()
                    .id("export-header")
                    .flex()
                    .items_center()
                    .justify_between()
                    .on_click(move |_, _, cx| {
                        header_view.update(cx, |panel, cx| {
                            if !panel.export.read(cx).running {
                                panel.start(cx);
                            }
                        });
                    })
                    .child(
                        div()
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .text_lg()
                            .child("导出队列"),
                    )
                    .child(button),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scrollbar()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .children(rows),
            )
    }
}
