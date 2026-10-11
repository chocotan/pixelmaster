use std::{path::PathBuf, sync::Arc};

use gpui_kit::{
    div, px, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render, Styled,
    Window,
};

use gpui_kit::component::{
    button::{Button, ButtonVariants},
    scroll::ScrollableElement,
    Disableable,Sizable,
};

use crate::{
    bridge::{ExportItem, RenderBridge},
    project::{project_root, Project},
    state::{ExportBatch, ExportState, ProjectState},
    theme,
};

pub struct ExportPanel {
    project: Entity<ProjectState>,
    export: Entity<ExportState>,
    bridge: Arc<RenderBridge>,
    /// Project chosen for the next batch; defaults to the loaded project.
    pub target: Option<PathBuf>,
    error: Option<String>,
    hdr_exr:bool,
    _subscriptions: Vec<gpui_kit::Subscription>,
}

/// Output directory for a project export batch.
pub fn export_root(project: &Project) -> anyhow::Result<PathBuf> {
    let name = project
        .path
        .as_ref()
        .and_then(|path| path.file_stem())
        .and_then(|value| value.to_str())
        .unwrap_or("project");
    Ok(project_root()?.join("exports").join(name))
}

impl ExportPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        export: Entity<ExportState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let subscriptions = vec![
            cx.observe(&project, |_, _, cx| cx.notify()),
            cx.observe(&export, |_, _, cx| cx.notify()),
        ];
        Self {
            project,
            export,
            bridge,
            target: None,
            error: None,
            hdr_exr:false,
            _subscriptions: subscriptions,
        }
    }

    pub fn set_target(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.target = path;
        self.error = None;
        cx.notify();
    }

    /// The project the next batch would export: explicit target, else the loaded project.
    fn target_project(&self, cx: &Context<Self>) -> Option<Project> {
        let state = self.project.read(cx);
        match &self.target {
            Some(path) => {
                if state.store.as_ref().and_then(|p| p.path.as_ref()) == Some(path) {
                    state.store.clone()
                } else {
                    Project::load(path).ok()
                }
            }
            None => state.store.clone(),
        }
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        if self.export.read(cx).running {
            return;
        }
        // Pending edits of the loaded project must reach disk and the batch snapshot.
        if let Err(error) = self.project.read(cx).save_debouncer.flush() {
            self.error = Some(format!("保存失败，未开始导出：{error:#}"));
            cx.notify();
            return;
        }
        let Some(project) = self.target_project(cx) else {
            self.error = Some("没有可导出的工程".into());
            cx.notify();
            return;
        };
        if project.photos.is_empty() {
            self.error = Some("工程中没有照片".into());
            cx.notify();
            return;
        }
        if self.hdr_exr && project.photos.iter().any(|photo|!photo.params.hdr_enabled) {
            self.error=Some("OpenEXR HDR 导出要求批次中每张照片已启用 HDR 编辑。".into());cx.notify();return;
        }
        let Some(project_path) = project.path.clone() else {
            return;
        };
        let output_root = match export_root(&project) {
            Ok(root) => root,
            Err(error) => {
                self.error = Some(format!("无法确定导出目录：{error:#}"));
                cx.notify();
                return;
            }
        };
        self.error = None;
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
                crate::state::ExportJob {
                    path: photo.path.clone(),
                    output: output_root.join(format!("{index:04}-{stem}.{}",if self.hdr_exr {"exr"} else {"jpg"})),
                    progress: 0.0,
                    started: false,
                    ok: true,
                    reason: None,
                }
            })
            .collect::<Vec<_>>();
        let items = jobs
            .iter()
            .zip(project.photos.iter())
            .map(|(job, photo)| Ok::<_,anyhow::Error>(ExportItem {
                input: photo.path.clone(),
                output: job.output.clone(),
                params: photo.params,
                curves: photo.curves.clone(),
                local_curves: photo.local_curves.clone(),
                remove: crate::remove::from_tool_state(&photo.tool_state),
                custom_masks:crate::bridge::custom_mask_document(&photo.local_masks)?,
            }))
            .collect::<anyhow::Result<Vec<_>>>();
        let items=match items {
            Ok(items)=>items,
            Err(error)=>{self.error=Some(format!("工程蒙版无效，未开始导出：{error:#}"));cx.notify();return;}
        };
        let name = project_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.export.update(cx, |state, cx| {
            state.batch = Some(ExportBatch {
                project: project_path,
                name,
                output_root,
            });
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
                    job.reason = Some(error.to_string());
                }
                cx.notify();
            });
        }
    }
}

fn info_row(label: &'static str, value: String) -> impl IntoElement {
    div()
        .flex()
        .gap_3()
        .text_sm()
        .child(
            div()
                .w(px(72.0))
                .flex_shrink_0()
                .text_color(theme::rgb(theme::TEXT_SECONDARY))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .text_color(theme::rgb(theme::TEXT_PRIMARY))
                .child(value),
        )
}

impl Render for ExportPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let running = self.export.read(cx).running;
        let batch = self.export.read(cx).batch.clone();
        let jobs = self.export.read(cx).jobs.clone();
        let target = self.target_project(cx);
        let target_count = target.as_ref().map_or(0, |p| p.photos.len());
        let target_name = target
            .as_ref()
            .and_then(|p| p.path.as_ref())
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned());
        let target_root = target.as_ref().and_then(|p| export_root(p).ok());
        let button = {
            let view = view.clone();
            Button::new("export-start")
                .primary()
                .disabled(running || target_count == 0)
                .label(if running {
                    "导出中".to_string()
                } else {
                    format!("导出 {target_count} 张照片")
                })
                .on_click(move |_, _, cx| view.update(cx, |panel, cx| panel.start(cx)))
        };
        let done = jobs.iter().filter(|j| j.progress >= 1.0).count();
        let failed = jobs.iter().filter(|j| j.progress >= 1.0 && !j.ok).count();
        let rows = jobs.into_iter().enumerate().map(|(index, job)| {
            let progress = job.progress.clamp(0.0, 1.0);
            let (status, color) = if progress >= 1.0 && !job.ok {
                ("失败", theme::HISTO_R)
            } else if progress >= 1.0 {
                ("完成", theme::SUCCESS)
            } else if job.started {
                ("导出中", theme::ACCENT)
            } else {
                ("等待", theme::TEXT_DISABLED)
            };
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
                        .child(format!(
                            "{:>3}  {}",
                            index + 1,
                            job.path
                                .file_name()
                                .and_then(|value| value.to_str())
                                .unwrap_or("photo")
                        ))
                        .child(div().text_color(theme::rgb(color)).child(status)),
                )
                .child(
                    div()
                        .h(px(6.0))
                        .w_full()
                        .bg(theme::rgb(theme::HAIRLINE))
                        .child(
                            div()
                                .h(px(6.0))
                                .w(gpui_kit::relative(if job.started || progress >= 1.0 {
                                    progress.max(0.05)
                                } else {
                                    0.0
                                }))
                                .bg(theme::rgb(color)),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::rgb(if job.ok {
                            theme::TEXT_SECONDARY
                        } else {
                            theme::HISTO_R
                        }))
                        .child(
                            job.reason
                                .unwrap_or_else(|| job.output.display().to_string()),
                        ),
                )
        });
        div()
            .size_full()
            .min_h_0()
            .overflow_hidden()
            .flex()
            .flex_col()
            .gap_3()
            .p_5()
            .bg(theme::rgb(theme::APP_BG))
            .child(
                div()
                    .id("export-header")
                    .h(px(40.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .text_lg()
                            .child("导出"),
                    )
                    .child(button),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .bg(theme::rgb(theme::PANEL_BG))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
                            .child("待导出"),
                    )
                    .child(info_row(
                        "工程",
                        target_name
                            .clone()
                            .unwrap_or_else(|| "未选择工程（在图库选择或打开一个工程）".into()),
                    ))
                    .child(info_row(
                        "照片",
                        if target.is_some() {
                            format!("{target_count} 张 · 使用各照片已保存的调整")
                        } else {
                            "—".into()
                        },
                    ))
                    .child(div().flex().gap_2()
                        .child(Button::new("export-format-sdr").ghost().small().disabled(running)
                            .label(if self.hdr_exr {"JPEG / SDR"} else {"✓ JPEG / SDR"})
                            .on_click(cx.listener(|panel,_,_,cx|{panel.hdr_exr=false;panel.error=None;cx.notify();})))
                        .child(Button::new("export-format-hdr").ghost().small().disabled(running)
                            .label(if self.hdr_exr {"✓ OpenEXR / HDR"} else {"OpenEXR / HDR"})
                            .on_click(cx.listener(|panel,_,_,cx|{panel.hdr_exr=true;panel.error=None;cx.notify();}))))
                    .child(info_row("格式", if self.hdr_exr {"OpenEXR · 线性 sRGB / D65 · RGBA-f32 · 原始分辨率"} else {"JPEG · 质量 95 · SDR rendition · 原始分辨率"}.into()))
                    .child(info_row(
                        "输出目录",
                        target_root
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "—".into()),
                    )),
            )
            .children(self.error.clone().map(|message| {
                div()
                    .text_sm()
                    .text_color(theme::rgb(theme::HISTO_R))
                    .child(message)
            }))
            .children(batch.map(|batch| {
                div()
                    .flex()
                    .items_baseline()
                    .gap_3()
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .child(format!("批次：{}", batch.name)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
                            .child(if running {
                                format!("{done} / {} 完成", self.export.read(cx).jobs.len())
                            } else if failed > 0 {
                                format!("{done} 完成 · {failed} 失败")
                            } else {
                                format!("{done} 完成 · {}", batch.output_root.display())
                            }),
                    )
            }))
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
