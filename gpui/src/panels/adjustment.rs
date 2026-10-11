use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState, RenderState},
    theme,
    widgets::{
        curve::CurveEditor,
        hsl_grid::HslGrid,
        reset_slider::{ParamField, ResetSlider},
        section,
    },
};
use gpui_kit::*;
use std::sync::Arc;

pub struct AdjustmentPanel {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    tone_rows: Vec<Entity<ResetSlider>>,
    parametric_rows: Vec<Entity<ResetSlider>>,
    hdr_rows:Vec<Entity<ResetSlider>>,
    ai_denoise:Entity<ResetSlider>,
    denoise_busy:bool,
    denoise_error:Option<String>,
    color_rows: Vec<Entity<ResetSlider>>,
    effect_rows: Vec<Entity<ResetSlider>>,
    detail_rows: Vec<Entity<ResetSlider>>,
    bw_rows: Vec<Entity<ResetSlider>>,
    grading_rows: Vec<Entity<ResetSlider>>,
    grading_wheels: Vec<Entity<crate::widgets::grading_wheel::GradingWheel>>,
    profile_amount: Entity<ResetSlider>,
    point_rows: Vec<Vec<Entity<ResetSlider>>>,
    point_selected: usize,
    point_count_seen: usize,
    _subscription: Subscription,
    calibration_rows: Vec<Entity<ResetSlider>>,
    geometry_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 10],
}

impl AdjustmentPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        _render: Entity<RenderState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let curve =
            cx.new(|cx| CurveEditor::new(cx, project.clone(), editor.clone(), bridge.clone()));
        let hsl = cx.new(|cx| HslGrid::new(cx, project.clone(), editor.clone(), bridge.clone()));
        let mut rows = |fields: &[ParamField]| -> Vec<Entity<ResetSlider>> {
            fields
                .iter()
                .map(|&field| {
                    cx.new(|cx| {
                        ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                    })
                })
                .collect()
        };
        let tone_rows = rows(&[
            ParamField::Exposure,
            ParamField::Contrast,
            ParamField::Brightness,
            ParamField::Highlights,
            ParamField::Shadows,
            ParamField::Whites,
            ParamField::Blacks,
        ]);
        let color_rows = rows(&[
            ParamField::Kelvin,
            ParamField::Tint,
            ParamField::Vibrance,
            ParamField::Saturation,
        ]);
        let parametric_rows=rows(&(0..7).map(|index|ParamField::Parametric { index }).collect::<Vec<_>>());
        let hdr_rows=rows(&(0..7).map(|index|ParamField::Hdr {index}).collect::<Vec<_>>());
        let ai_denoise=rows(&[ParamField::AiDenoiseAmount]).remove(0);
        let effect_rows = rows(&[
            ParamField::Texture,
            ParamField::Clarity,
            ParamField::Dehaze,
            ParamField::Vignette,
            ParamField::VignetteMid,
            ParamField::VignetteFeather,
            ParamField::VignetteRoundness,
            ParamField::VignetteHighlights,
            ParamField::GrainAmount,
            ParamField::GrainSize,
            ParamField::GrainRoughness,
        ]);
        let detail_rows = rows(&[
            ParamField::Sharpen,
            ParamField::SharpenRadius,
            ParamField::SharpenDetail,
            ParamField::NoiseDetail { index:4 },
            ParamField::NoiseReduction,
            ParamField::NoiseDetail { index:0 },
            ParamField::NoiseDetail { index:1 },
            ParamField::ColorNoise,
            ParamField::NoiseDetail { index:2 },
            ParamField::NoiseDetail { index:3 },
        ]);
        let bw_rows = rows(
            &(0..8)
                .map(|sector| ParamField::BwMix { sector })
                .collect::<Vec<_>>(),
        );
        let grading_rows = rows(
            &(0..4)
                .flat_map(|wheel| {
                    (0..3).map(move |component| ParamField::Grading { wheel, component })
                })
                .chain([ParamField::GradingBlending, ParamField::GradingBalance])
                .collect::<Vec<_>>(),
        );
        let calibration_rows = rows(&[
            ParamField::CalibRh,
            ParamField::CalibRs,
            ParamField::CalibGh,
            ParamField::CalibGs,
            ParamField::CalibBh,
            ParamField::CalibBs,
        ]);
        let geometry_rows = rows(&[
            ParamField::Distortion,
            ParamField::ChromaticAberration,
            ParamField::KeystoneV,
            ParamField::KeystoneH,
            ParamField::Rotate,
            ParamField::Zoom,
        ]);
        let point_rows = (0..8)
            .map(|index| {
                rows(
                    &(0..8)
                        .map(|component| ParamField::PointColor { index, component })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let grading_wheels = (0..4)
            .map(|wheel| {
                cx.new(|cx| {
                    crate::widgets::grading_wheel::GradingWheel::new(
                        wheel,
                        editor.clone(),
                        project.clone(),
                        bridge.clone(),
                        cx,
                    )
                })
            })
            .collect();
        let profile_amount = cx.new(|cx| {
            ResetSlider::new(
                cx,
                project.clone(),
                editor.clone(),
                bridge.clone(),
                ParamField::ProfileAmount,
            )
        });
        let subscription = cx.observe(&editor, |panel, editor, cx| {
            let count = editor.read(cx).params.point_count.clamp(0.0, 8.0) as usize;
            if count > panel.point_count_seen {
                panel.point_selected = count - 1;
            }
            panel.point_count_seen = count;
            cx.notify();
        });
        Self {
            project,
            editor,
            bridge,
            curve,
            hsl,
            tone_rows,
            parametric_rows,
            hdr_rows,
            ai_denoise,denoise_busy:false,denoise_error:None,
            color_rows,
            effect_rows,
            detail_rows,
            bw_rows,
            grading_rows,
            grading_wheels,
            profile_amount,
            point_rows,
            point_selected: 0,
            point_count_seen: 0,
            _subscription: subscription,
            calibration_rows,
            geometry_rows,
            open: [true, true, false, false, false, false, false, false, false, false],
        }
    }
}

impl AdjustmentPanel {
    fn toggle_denoise(&mut self,cx:&mut Context<Self>) {
        if self.denoise_busy {self.bridge.cancel_denoise();self.denoise_error=Some("正在取消降噪…".into());cx.notify();return;}
        if self.editor.read(cx).params.ai_denoise_amount>0.0 {
            self.commit_denoise(0.0,cx);return;
        }
        let Some(path)=self.project.read(cx).source_path.clone() else {return;};
        let epoch=self.bridge.current_epoch();
        let receiver=match self.bridge.prepare_denoise(path) {
            Ok(receiver)=>receiver,Err(error)=>{self.denoise_error=Some(format!("AI 降噪失败：{error:#}"));cx.notify();return;}
        };
        self.denoise_busy=true;self.denoise_error=None;cx.notify();
        cx.spawn(async move |view,cx| {
            let result=loop {match receiver.try_recv() {
                Ok(result)=>break result,
                Err(std::sync::mpsc::TryRecvError::Disconnected)=>break Err(anyhow::anyhow!("render thread stopped")),
                Err(std::sync::mpsc::TryRecvError::Empty)=>cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
            }};
            let _=view.update(cx,|panel,cx| {
                panel.denoise_busy=false;
                if panel.bridge.current_epoch()!=epoch {panel.denoise_error=None;cx.notify();return;}
                match result {Ok(())=>panel.commit_denoise(50.0,cx),Err(error)=>{panel.denoise_error=Some(format!("AI 降噪失败：{error:#}"));cx.notify();}}
            });
        }).detach();
    }
    fn commit_denoise(&mut self,amount:f32,cx:&mut Context<Self>) {
        self.editor.update(cx,|editor,cx|{editor.params.ai_denoise_amount=amount;cx.notify();});
        let editor=self.editor.clone();
        self.project.update(cx,|project,cx|{if let Some(index)=project.current {project.sync_from_editor_named(index,editor.read(cx),Some("AI 降噪"));}cx.notify();});
        self.denoise_error=None;
        let _=self.bridge.submit_render(self.editor.read(cx).params,4096,4096);cx.notify();
    }
}

impl Render for AdjustmentPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bw = pm_engine::profiles::effective(&self.editor.read(cx).params).bw_enabled > 0.5;
        let profile = self.editor.read(cx).params.profile_id as usize;
        let vignette_style = self.editor.read(cx).params.vignette_style as usize;
        let point_count = self.editor.read(cx).params.point_count.clamp(0.0, 8.0) as usize;
        self.point_selected = self.point_selected.min(point_count.saturating_sub(1));
        let tone = div()
            .flex()
            .flex_col()
            .children(self.tone_rows.iter().cloned())
            .child(div().id("hdr-edit-toggle").py_2().cursor_pointer()
                .child(if self.editor.read(cx).params.hdr_enabled {"☑ HDR 编辑"} else {"□ HDR 编辑"})
                .on_click(cx.listener(|panel,_,_,cx| {
                    panel.editor.update(cx,|editor,cx|{editor.params.hdr_enabled=!editor.params.hdr_enabled;cx.notify();});
                    let editor=panel.editor.clone();
                    panel.project.update(cx,|project,cx| {if let Some(index)=project.current {project.sync_from_editor_named(index,editor.read(cx),Some("HDR 编辑"));}cx.notify();});
                    let _=panel.bridge.submit_render(panel.editor.read(cx).params,4096,4096);cx.notify();
                })))
            .children(self.editor.read(cx).params.hdr_enabled.then(||div().flex().flex_col()
                .child(div().py_2().text_xs().child("当前预览为 SDR；HDR 导出使用线性 OpenEXR。"))
                .children(self.hdr_rows.iter().cloned())))
            .into_any_element();
        let groups = [
            ("basic-section", "光影", tone),
            (
                "color-section",
                "颜色",
                div()
                    .flex()
                    .flex_col()
                    .children(self.color_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "curve-section",
                "色调曲线",
                div().flex().flex_col().child(self.curve.clone())
                    .child(div().py_2().text_sm().child("参数曲线"))
                    .children(self.parametric_rows.iter().cloned()).into_any_element(),
            ),
            (
                "hsl-section",
                "颜色混合器",
                if bw {
                    div()
                        .flex()
                        .flex_col()
                        .children(self.bw_rows.iter().cloned())
                        .into_any_element()
                } else {
                    self.hsl.clone().into_any_element()
                },
            ),
            (
                "grading-section",
                "色彩分级",
                div()
                    .flex()
                    .flex_col()
                    .children(
                        self.grading_rows
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(i, row)| {
                                div()
                                    .children((i % 3 == 0 && i < 12).then(|| {
                                        div()
                                            .py_2()
                                            .text_sm()
                                            .child(["阴影", "中间调", "高光", "全局"][i / 3])
                                    }))
                                    .children(
                                        (i % 3 == 0 && i < 12)
                                            .then(|| self.grading_wheels[i / 3].clone()),
                                    )
                                    .child(row)
                            }),
                    )
                    .into_any_element(),
            ),
            (
                "point-color-section",
                "点颜色",
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .id("point-color-pick")
                            .px_2()
                            .py_2()
                            .cursor_pointer()
                            .text_sm()
                            .child(if bw {
                                "切回彩色模式以采样"
                            } else if point_count == 8 {
                                "最多 8 个样本"
                            } else {
                                "从照片采样颜色"
                            })
                            .on_click(cx.listener(move |panel, _, _, cx| {
                                if !bw && point_count < 8 {
                                    panel.editor.update(cx, |editor, cx| {
                                        editor.point_picker = !editor.point_picker;
                                        cx.notify();
                                    });
                                    cx.notify();
                                }
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_1()
                            .children((0..point_count).map(|index| {
                                div()
                                    .id(("point-color-select", index))
                                    .px_2()
                                    .py_1()
                                    .cursor_pointer()
                                    .text_xs()
                                    .bg(theme::rgb(if index == self.point_selected {
                                        theme::RAISED_BORDER
                                    } else {
                                        theme::RAISED_BG
                                    }))
                                    .child(format!("样本 {}", index + 1))
                                    .on_click(cx.listener(move |panel, _, _, cx| {
                                        panel.point_selected = index;
                                        cx.notify();
                                    }))
                            })),
                    )
                    .children((point_count > 0 && !bw).then(|| {
                        div()
                            .flex()
                            .flex_col()
                            .children(self.point_rows[self.point_selected].iter().cloned())
                    }))
                    .children((point_count > 0).then(|| {
                        div()
                            .id("point-color-delete")
                            .px_2()
                            .py_1()
                            .cursor_pointer()
                            .text_xs()
                            .child("删除样本")
                            .on_click(cx.listener(|panel, _, _, cx| {
                                let index = panel.point_selected;
                                panel.editor.update(cx, |editor, cx| {
                                    let count = editor.params.point_count.clamp(0.0, 8.0) as usize;
                                    if index < count {
                                        for i in index..count - 1 {
                                            editor.params.point_colors[i] =
                                                editor.params.point_colors[i + 1];
                                        }
                                        editor.params.point_colors[count - 1] = Default::default();
                                        editor.params.point_count = (count - 1) as f32;
                                    }
                                    cx.notify();
                                });
                                let editor = panel.editor.clone();
                                panel.project.update(cx, |p, cx| {
                                    if let Some(i) = p.current {
                                        p.sync_from_editor_named(
                                            i,
                                            editor.read(cx),
                                            Some("删除点颜色"),
                                        );
                                    }
                                    cx.notify();
                                });
                                let _ = panel.bridge.submit_render(
                                    panel.editor.read(cx).params,
                                    4096,
                                    4096,
                                );
                                cx.notify();
                            }))
                    }))
                    .into_any_element(),
            ),
            (
                "effects-section",
                "效果",
                div()
                    .flex()
                    .flex_col()
                    .children(self.effect_rows.iter().cloned().enumerate().map(|(i,row)|div()
                        .children((i==3).then(||div().flex().gap_1().children(["高光优先","颜色优先","绘画叠加"].into_iter().enumerate()
                            .map(|(style,label)|div().id(("vignette-style",style)).px_2().py_1().text_xs().cursor_pointer()
                                .bg(theme::rgb(if style==vignette_style{theme::RAISED_BORDER}else{theme::RAISED_BG}))
                                .child(label).on_click(cx.listener(move|panel,_,_,cx|{
                                    panel.editor.update(cx,|e,cx|{e.params.vignette_style=style as f32;cx.notify();});
                                    let editor=panel.editor.clone();panel.project.update(cx,|p,cx|{if let Some(i)=p.current{p.sync_from_editor_named(i,editor.read(cx),Some("暗角样式"));}cx.notify();});
                                    let _=panel.bridge.submit_render(panel.editor.read(cx).params,4096,4096);cx.notify();
                                }))))))
                        .child(row)))
                    .into_any_element(),
            ),
            (
                "detail-section",
                "细节",
                div()
                    .flex()
                    .flex_col()
                    .child(div().id("ai-denoise-toggle").py_2().cursor_pointer()
                        .child(if self.denoise_busy {"取消 AI 降噪…"} else if self.editor.read(cx).params.ai_denoise_amount>0.0 {"☑ AI 降噪 · 关闭"} else {"□ AI 降噪（Bayer RAW）"})
                        .on_click(cx.listener(|panel,_,_,cx|panel.toggle_denoise(cx))))
                    .children((self.editor.read(cx).params.ai_denoise_amount>0.0).then(||self.ai_denoise.clone()))
                    .children(self.denoise_error.iter().map(|error|div().py_2().text_xs().child(error.clone())))
                    .children(self.detail_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "calibration-section",
                "校准",
                div()
                    .flex()
                    .flex_col()
                    .children(self.calibration_rows.iter().cloned())
                .into_any_element(),
            ),
            ("geometry-section","几何与光学",div().flex().flex_col().children(self.geometry_rows.iter().cloned()).into_any_element()),
        ];
        div()
            .id("adjust-scroll")
            .size_full()
            .min_h_0()
            .bg(theme::rgb(theme::PANEL_BG))
            .overflow_y_scroll()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_2()
                    .py_2()
                    .text_sm()
                    .child("编辑")
                    .child(
                        div()
                            .id("edit-bw-toggle")
                            .px_3()
                            .py_1()
                            .cursor_pointer()
                            .bg(theme::rgb(if bw {
                                theme::RAISED_BORDER
                            } else {
                                theme::RAISED_BG
                            }))
                            .child("黑白")
                            .on_click(cx.listener(|panel, _, _, cx| {
                                panel.editor.update(cx, |editor, cx| {
                                    let active = pm_engine::profiles::effective(&editor.params)
                                        .bw_enabled
                                        > 0.5;
                                    editor.params.bw_enabled = if active { 0.0 } else { 1.0 };
                                    if active && editor.params.profile_id == 5.0 {
                                        editor.params.profile_id = 0.0;
                                    }
                                    cx.notify();
                                });
                                let editor = panel.editor.clone();
                                panel.project.update(cx, |project, cx| {
                                    if let Some(index) = project.current {
                                        project.sync_from_editor_named(
                                            index,
                                            editor.read(cx),
                                            Some("黑白模式"),
                                        );
                                    }
                                    cx.notify();
                                });
                                let _ = panel.bridge.submit_render(
                                    panel.editor.read(cx).params,
                                    4096,
                                    4096,
                                );
                                cx.notify();
                            })),
                    ),
            )
            .child(
                div()
                    .px_2()
                    .py_2()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .text_xs()
                    .child("配置文件")
                    .child(div().flex().flex_wrap().gap_1().children(
                        pm_engine::profiles::PROFILES.into_iter().enumerate().map(
                            |(index, (_, label))| {
                                div()
                                    .id(("profile-choice", index))
                                    .px_2()
                                    .py_1()
                                    .cursor_pointer()
                                    .bg(theme::rgb(if profile == index {
                                        theme::RAISED_BORDER
                                    } else {
                                        theme::RAISED_BG
                                    }))
                                    .child(label)
                                    .on_click(cx.listener(move |panel, _, _, cx| {
                                        panel.editor.update(cx, |editor, cx| {
                                            editor.params.profile_id = index as f32;
                                            cx.notify();
                                        });
                                        let editor = panel.editor.clone();
                                        panel.project.update(cx, |project, cx| {
                                            if let Some(i) = project.current {
                                                project.sync_from_editor_named(
                                                    i,
                                                    editor.read(cx),
                                                    Some("配置文件"),
                                                );
                                            }
                                            cx.notify();
                                        });
                                        let _ = panel.bridge.submit_render(
                                            panel.editor.read(cx).params,
                                            4096,
                                            4096,
                                        );
                                        cx.notify();
                                    }))
                            },
                        ),
                    ))
                    .child(self.profile_amount.clone()),
            )
            .children(
                groups
                    .into_iter()
                    .enumerate()
                    .map(|(i, (id, title, content))| {
                        section(
                            id,
                            title,
                            self.open[i],
                            content,
                            cx.listener(move |this, _, _, cx| {
                                this.open[i] = !this.open[i];
                                cx.notify();
                            }),
                        )
                    }),
            )
    }
}
