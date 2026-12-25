//! Right-hand inspector panel for AI Object Removal & One-Click Passerby Removal.

use super::{AiRemove, ObjectTool, PanelEvent, PasserbyTool, SubMode, SubmitSpec};
use crate::{
    adjust,
    i18n::{is_en, tr, tr_str},
    layout::INSET,
    library::widgets::Palette,
    widgets::{at, button, card, line, Look},
};
use egui::{vec2, Align2, Color32, FontId, Sense, Ui};
use pm_sdk::{AiRemoveEngine, AiRemoveRequest, MaskTarget, SubjectProtectMode};

impl AiRemove {
    pub fn panel(&mut self, ui: &mut Ui, footer_height: f32) -> Option<PanelEvent> {
        self.editing_text = ui
            .memory(|m| m.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());

        let p = Palette::get(ui.ctx());
        let r = ui.max_rect();
        let content_width = r.width() - 2. * INSET;
        let mut out: Option<PanelEvent> = None;

        line(ui, r.left_top(), r.left_bottom());

        // Header bar (height 42px)
        ui.painter().text(
            r.min + vec2(INSET, 21.0),
            Align2::LEFT_CENTER,
            tr("AI 消除"),
            FontId::proportional(15.0),
            p.text,
        );
        let state = if self.is_heavy_busy() {
            "推理中…"
        } else if self.replay_paused() {
            "待恢复选区"
        } else if self.has_selection() {
            if self.has_mask || self.has_pending_add_stroke() {
                "待消除"
            } else {
                "待补充选区"
            }
        } else if self.ai_patch_count > 0 {
            "已完成"
        } else {
            "未选择"
        };
        let state_display = tr(state);
        let status = if self.ai_patch_count > 0 {
            if is_en() {
                format!("{state_display} · {}x", self.ai_patch_count)
            } else {
                format!("{state_display} · {} 次", self.ai_patch_count)
            }
        } else {
            state_display.to_owned()
        };
        ui.painter().text(
            r.min + vec2(INSET + if is_en() { 86. } else { 76. }, 21.),
            Align2::LEFT_CENTER,
            status,
            FontId::proportional(13.),
            p.accent,
        );
        if button(
            ui,
            at(r, r.width() - 68.0, 8.0, 26.0, 26.0),
            if self.show_overlay { "eye" } else { "eye-off" },
            "",
            if self.show_overlay {
                "隐藏选区叠加"
            } else {
                "显示选区叠加"
            },
            if self.show_overlay {
                Look::Flat
            } else {
                Look::Active
            },
        )
        .clicked()
        {
            self.show_overlay = !self.show_overlay;
        }
        if button(
            ui,
            at(r, r.width() - 38.0, 8.0, 26.0, 26.0),
            "x",
            "",
            "关闭 AI 消除，有改动时选择应用或放弃",
            if self.is_heavy_busy() {
                Look::Off
            } else {
                Look::Flat
            },
        )
        .clicked()
        {
            out = Some(PanelEvent::RequestClose);
        }

        // Sub-mode switcher: 智能去杂物 | AI 祛路人
        let tabs_rect = at(r, INSET, 46.0, content_width, 31.0);
        card(ui, tabs_rect, p.raised, 6);
        let tab_w = (tabs_rect.width() - 8.0) * 0.5;
        for (idx, (mode, label)) in [
            (SubMode::Object, "智能去杂物"),
            (SubMode::Passerby, "AI 祛路人"),
        ]
        .into_iter()
        .enumerate()
        {
            let tab_rect = at(
                tabs_rect,
                3.0 + idx as f32 * (tab_w + 2.0),
                3.0,
                tab_w,
                25.0,
            );
            if button(
                ui,
                tab_rect,
                "",
                label,
                label,
                if self.is_heavy_busy() {
                    Look::Off
                } else if self.mode == mode {
                    Look::Segment
                } else {
                    Look::Flat
                },
            )
            .clicked()
                && !self.is_heavy_busy()
                && self.mode != mode
            {
                if self.has_selection() {
                    return Some(PanelEvent::RequestClose);
                }
                self.mode = mode;
                self.erase_back = false;
                self.cancel_gesture();
                if mode == SubMode::Passerby && self.candidates.is_empty() {
                    self.passerby_edit_mask = true;
                    self.passerby_brush_add = true;
                }
                if let Some(preview) = self.build_preview_spec() {
                    out = Some(PanelEvent::Submit(preview));
                }
            }
        }

        let history_top = r.height() - footer_height;
        line(ui, r.min + vec2(0., 84.), r.min + vec2(r.width(), 84.));

        // Scrollable content body
        let body_rect = at(
            r,
            INSET,
            85.0,
            r.width() - INSET - 2.0,
            (history_top - 86.0).max(1.0),
        );
        let mut body = ui.new_child(egui::UiBuilder::new().max_rect(body_rect));
        body.set_clip_rect(body_rect.with_min_x(r.left() + 2.));
        egui::ScrollArea::vertical()
            .id_salt(("ai-remove-body", self.mode))
            .auto_shrink([false, false])
            .show(&mut body, |ui| {
                ui.set_width(content_width);
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                ui.add_space(6.0);

                if self.ai_patch_count > 0 {
                    let row = ui.allocate_space(vec2(ui.available_width(), 32.)).1;
                    let half = (row.width() - 6.) * 0.5;
                    let compare = button(
                        ui,
                        at(row, 0., 0., half, 32.),
                        "eye",
                        "按住看原图",
                        "按住对比原图，也可按住反斜杠键",
                        Look::Box,
                    );
                    if compare.is_pointer_button_down_on() {
                        out = Some(PanelEvent::Compare);
                    }
                    if button(
                        ui,
                        at(row, half + 6., 0., half, 32.),
                        "rotate-ccw",
                        "重新处理",
                        "撤销上次消除，恢复选区后可调整参数再执行",
                        if self.can_reprocess() {
                            Look::Box
                        } else {
                            Look::Off
                        },
                    )
                    .clicked()
                    {
                        out = Some(PanelEvent::Reprocess);
                    }
                }
                if let Some(warning) = self.availability.as_ref().and_then(|a| a.summary_warning())
                {
                    if self.warning_banner(ui, &warning, p) {
                        out = Some(PanelEvent::RecheckModels);
                    }
                }

                ui.add_enabled_ui(!self.is_heavy_busy() && !self.replay_paused(), |ui| {
                    let ev = match self.mode {
                        SubMode::Object => self.object_section(ui, p),
                        SubMode::Passerby => self.passerby_section(ui, p),
                    };
                    if ev.is_some() {
                        out = ev;
                    }

                    if (self.ai_patch_count > 0 || self.passerby_applied) && !self.has_selection() {
                        ui.add_space(4.0);
                        self.erase_back_section(ui, p);
                    }
                });

                if !self.status_note.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(tr_str(&self.status_note).as_ref())
                            .size(13.0)
                            .color(p.secondary),
                    );
                }
                ui.add_space(10.0);
            });

        out
    }

    fn warning_banner(&self, ui: &mut Ui, warning: &str, p: Palette) -> bool {
        let mut recheck = false;
        egui::Frame::NONE
            .fill(p.warning.gamma_multiply(0.12))
            .stroke((1.0, p.warning.gamma_multiply(0.5)))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.label(egui::RichText::new(tr_str(warning).as_ref()).size(13.0).color(p.text));
                ui.add_space(4.0);
                let (_, rect) = ui.allocate_space(vec2(if is_en() { 96.0 } else { 88.0 }, 22.0));
                if button(
                    ui,
                    rect,
                    "refresh-cw",
                    "重新检测",
                    "重新检测模型目录",
                    Look::Box,
                )
                .clicked()
                {
                    recheck = true;
                }
            });
        recheck
    }

    fn object_section(&mut self, ui: &mut Ui, p: Palette) -> Option<PanelEvent> {
        let mut out = None;
        let deep_ready = self.availability.as_ref().is_none_or(|a| a.deep_ready());
        let sam2_ready = self.availability.as_ref().is_none_or(|a| a.sam2_ready());

        section_title(ui, "消除引擎", p);
        let row = ui.allocate_space(vec2(ui.available_width(), 30.0)).1;
        let half = (row.width() - 6.0) * 0.5;
        let deep_look = if !deep_ready {
            Look::Off
        } else if self.engine == AiRemoveEngine::Deep {
            Look::Active
        } else {
            Look::Box
        };
        if button(
            ui,
            at(row, 0.0, 0.0, half, 30.0),
            "sparkles",
            "深度消除 (AI)",
            if deep_ready {
                "Big-LaMa 深度学习填补 + 局部高清 ROI"
            } else {
                "缺少 LaMa 模型"
            },
            deep_look,
        )
        .clicked()
        {
            self.engine = AiRemoveEngine::Deep;
        }
        if button(
            ui,
            at(row, half + 6.0, 0.0, half, 30.0),
            "blend",
            "快速消除",
            "轻量无模型结构填补，适合小杂物与快速涂抹",
            if self.engine == AiRemoveEngine::Fast {
                Look::Active
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            self.engine = AiRemoveEngine::Fast;
        }

        adjust::switch(
            ui,
            "涂抹抬笔后自动消除",
            &mut self.auto_erase_after_stroke,
            None,
        );

        ui.add_space(2.0);
        section_title(ui, "选区方式", p);
        let tools_row = ui.allocate_space(vec2(ui.available_width(), 30.0)).1;
        let third = (tools_row.width() - 8.0) / 3.0;
        let tools = [
            (
                ObjectTool::Select,
                "mouse-pointer-2",
                "智能选物",
                if sam2_ready {
                    "点选/框选目标 (SAM 2)；再次框选或按住 Shift 可累加多物体"
                } else {
                    "缺少 SAM 2 模型"
                },
                sam2_ready,
            ),
            (
                ObjectTool::Brush,
                "brush",
                "添加画笔",
                "自由涂抹添加消除范围，按住 Alt 临时切换减去，[ / ] 调大小",
                true,
            ),
            (
                ObjectTool::Eraser,
                "eraser",
                "减去橡皮",
                "擦除多余或误选范围，按住 Alt 临时切换添加，[ / ] 调大小",
                true,
            ),
        ];
        for (i, (tool, icon, label, hint, ok)) in tools.into_iter().enumerate() {
            let look = if !ok {
                Look::Off
            } else if !self.erase_back && self.object_tool == tool {
                Look::Active
            } else {
                Look::Box
            };
            if button(
                ui,
                at(tools_row, i as f32 * (third + 4.0), 0.0, third, 30.0),
                icon,
                label,
                hint,
                look,
            )
            .clicked()
            {
                self.object_tool = tool;
                self.erase_back = false;
            }
        }

        if self.object_tool == ObjectTool::Select && sam2_ready && !self.erase_back {
            adjust::switch(
                ui,
                "累加多物体选区",
                &mut self.object_additive_select,
                None,
            );
        }

        // Invert / Clear selection row (1-click direct clear!)
        let act_row = ui.allocate_space(vec2(ui.available_width(), 26.0)).1;
        let half = (act_row.width() - 6.0) * 0.5;
        if button(
            ui,
            at(act_row, 0.0, 0.0, half, 26.0),
            "contrast",
            "反选选区",
            "反转当前物体选区",
            if self.has_mask { Look::Box } else { Look::Off },
        )
        .clicked()
        {
            out = Some(PanelEvent::Submit(SubmitSpec::new(
                AiRemoveRequest::InvertMask {
                    target: MaskTarget::Object,
                    candidate_ids: Vec::new(),
                    dilate_px: self.dilate_px.round() as u32,
                    subject_protect: self.effective_protect_mode(),
                    outer_edge_optimize: self.protect_outer_edge,
                },
                "反选选区…",
            )));
        }
        if button(
            ui,
            at(act_row, half + 6.0, 0.0, half, 26.0),
            "x-circle",
            "清空选区",
            "一键清空当前选区与提示点",
            if self.has_selection() {
                Look::Box
            } else {
                Look::Off
            },
        )
        .clicked()
        {
            out = Some(PanelEvent::ClearSelection);
        }

        if let Some(iou) = self.object_iou {
            ui.label(
                egui::RichText::new(if is_en() {
                    format!(
                        "SAM 2 confidence {:.0}% · {} pt(s){}",
                        (iou * 100.0).clamp(0.0, 100.0),
                        self.points.len(),
                        if self.object_has_brush_edits {
                            " · Brush"
                        } else {
                            ""
                        }
                    )
                } else {
                    format!(
                        "SAM 2 选区置信度 {:.0}% · 提示点 {} 个{}",
                        (iou * 100.0).clamp(0.0, 100.0),
                        self.points.len(),
                        if self.object_has_brush_edits {
                            " · 含手涂"
                        } else {
                            ""
                        }
                    )
                })
                .size(12.5)
                .color(p.secondary),
            );
        } else if self.object_has_brush_edits {
            ui.label(
                egui::RichText::new(tr("含手动涂抹选区"))
                    .size(12.5)
                    .color(p.secondary),
            );
        }

        if matches!(self.object_tool, ObjectTool::Brush | ObjectTool::Eraser) && !self.erase_back {
            adjust::slider(ui, "画笔大小", &mut self.brush_size, 4.0..=250.0, 36.0, 0);
        }
        if adjust::slider(ui, "边缘扩展", &mut self.dilate_px, 0.0..=36.0, 12.0, 0) {
            self.schedule_preview_debounce();
        }
        adjust::slider(ui, "过渡羽化", &mut self.feather_px, 0.0..=32.0, 8.0, 0);

        // Collapsible Subject Protection card
        let protect_ev = self.subject_protect_card(ui, p);
        if protect_ev.is_some() {
            out = protect_ev;
        }

        out
    }

    fn subject_protect_card(&mut self, ui: &mut Ui, p: Palette) -> Option<PanelEvent> {
        let mut out = None;
        egui::Frame::NONE
            .fill(p.base)
            .stroke((1.0, p.line))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                let head = ui.allocate_space(vec2(ui.available_width(), 22.0)).1;
                let resp = ui
                    .interact(head, ui.id().with("protect-header"), Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                if resp.clicked() {
                    self.protect_open = !self.protect_open;
                }
                crate::icons::paint(
                    ui.painter(),
                    at(head, 0., 4., 14., 14.),
                    if self.protect_open {
                        "chevron-down"
                    } else {
                        "chevron-right"
                    },
                    p.secondary,
                );
                ui.painter().text(
                    head.left_center() + vec2(20., 0.),
                    Align2::LEFT_CENTER,
                    tr("主体保护"),
                    FontId::proportional(13.),
                    p.text,
                );
                let badge = if self.protect_enabled {
                    if self.analysis_ready {
                        ("已开启", p.success)
                    } else if self.analysis_pending {
                        ("识别中…", p.warning)
                    } else {
                        ("待识别", p.warning)
                    }
                } else {
                    ("已关闭", p.subtle)
                };
                ui.painter().text(
                    head.right_center(),
                    Align2::RIGHT_CENTER,
                    tr(badge.0),
                    FontId::proportional(13.0),
                    badge.1,
                );

                if self.protect_open {
                    ui.add_space(4.0);
                    let prev_enabled = self.protect_enabled;
                    if adjust::switch(ui, "保护主体人物不被误删", &mut self.protect_enabled, None)
                    {
                        if self.protect_enabled && !prev_enabled && !self.analysis_ready {
                            out = Some(PanelEvent::RequestAnalysis);
                        } else {
                            self.schedule_preview_debounce();
                        }
                    }
                    if self.protect_enabled {
                        if !self.analysis_ready && !self.analysis_pending {
                            let r = ui.allocate_space(vec2(ui.available_width(), 26.0)).1;
                            if button(
                                ui,
                                r,
                                "scan",
                                "立即识别人像主体",
                                "运行人像语义分割以生成主体保护蒙版",
                                Look::Box,
                            )
                            .clicked()
                            {
                                out = Some(PanelEvent::RequestAnalysis);
                            }
                        } else if self.analysis_pending {
                            ui.label(
                                egui::RichText::new(tr("正在后台识别人像主体，完成后自动生效…"))
                                    .size(13.0)
                                    .color(p.secondary),
                            );
                        }
                        let row = ui.allocate_space(vec2(ui.available_width(), 26.0)).1;
                        let half = (row.width() - 6.0) * 0.5;
                        for (idx, (scope, lbl)) in [
                            (SubjectProtectMode::Subject, "仅主体人物"),
                            (SubjectProtectMode::SubjectRelated, "主体及关联区"),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            if button(
                                ui,
                                at(row, idx as f32 * (half + 6.0), 0.0, half, 26.0),
                                "",
                                lbl,
                                lbl,
                                if self.protect_scope == scope {
                                    Look::Active
                                } else {
                                    Look::Box
                                },
                            )
                            .clicked()
                            {
                                self.protect_scope = scope;
                                self.schedule_preview_debounce();
                            }
                        }
                        if adjust::switch(ui, "外缘微调保护", &mut self.protect_outer_edge, None)
                        {
                            self.schedule_preview_debounce();
                        }
                    }
                }
            });
        out
    }

    fn passerby_section(&mut self, ui: &mut Ui, p: Palette) -> Option<PanelEvent> {
        let mut out = None;
        let ready = self
            .availability
            .as_ref()
            .is_none_or(|a| a.passerby_ready());

        // Primary auto-detect button (1-click scan or rescan, never trapped in RequestClose).
        let scan_row = ui.allocate_space(vec2(ui.available_width(), 32.0)).1;
        if button(
            ui,
            scan_row,
            "scan",
            if self.passerby_scanned {
                "重新智能识别人物"
            } else {
                "智能识别人物与路人"
            },
            if ready {
                "自动识别画面人物并区分主角与背景路人；漏检路人可直接用下方画笔补充"
            } else {
                "需要行人检测 + SAM 2 + LaMa 模型；也可直接使用下方「添加画笔」手动涂抹"
            },
            if !ready || self.is_heavy_busy() {
                Look::Off
            } else if !self.has_selection() && self.ai_patch_count == 0 && !self.passerby_scanned {
                Look::Primary
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            self.erase_back = false;
            self.cancel_lightweight_pending();
            self.mask_redo.clear();
            out = Some(PanelEvent::Submit(self.build_detect_passersby_spec()));
        }

        // Always-available 3-way selection mode strip (mirrors 智能去杂物, NEVER locked out!).
        ui.add_space(2.0);
        section_title(ui, "选区方式", p);
        let tools_row = ui.allocate_space(vec2(ui.available_width(), 30.0)).1;
        let third = (tools_row.width() - 8.0) / 3.0;
        let active_tool = self.passerby_tool();
        let has_candidates = !self.candidates.is_empty();
        let tools = [
            (
                PasserbyTool::Pick,
                "mouse-pointer-2",
                "点选人物",
                if has_candidates {
                    "点击画布中的红/绿人物框切换祛除或保护"
                } else {
                    "先点击「智能识别」识别人物，或直接用右侧「添加画笔」涂抹"
                },
                has_candidates,
            ),
            (
                PasserbyTool::Brush,
                "brush",
                "添加画笔",
                "手动涂抹添加待祛除路人（含虚化/遮挡/背包/影子），按住 Alt 临时保护",
                true,
            ),
            (
                PasserbyTool::Protect,
                "eraser",
                "保护橡皮",
                "手动涂抹保护不想被误删的主角区域，按住 Alt 临时添加",
                true,
            ),
        ];
        for (i, (tool, icon, label, hint, ok)) in tools.into_iter().enumerate() {
            let look = if !ok {
                Look::Off
            } else if !self.erase_back && active_tool == tool {
                Look::Active
            } else {
                Look::Box
            };
            if button(
                ui,
                at(tools_row, i as f32 * (third + 4.0), 0.0, third, 30.0),
                icon,
                label,
                hint,
                look,
            )
            .clicked()
            {
                self.set_passerby_tool(tool);
            }
        }

        if matches!(active_tool, PasserbyTool::Brush | PasserbyTool::Protect) && !self.erase_back {
            adjust::slider(ui, "画笔大小", &mut self.brush_size, 4.0..=250.0, 36.0, 0);
        }

        // Mask quick actions: 反选选区 | 清除手涂 / 清空选区
        let act_row = ui.allocate_space(vec2(ui.available_width(), 26.0)).1;
        if self.passerby_has_brush_edits && self.passerby_scanned {
            let third_w = (act_row.width() - 8.0) / 3.0;
            if button(
                ui,
                at(act_row, 0.0, 0.0, third_w, 26.0),
                "contrast",
                "反选",
                "反转当前路人祛除范围",
                if self.has_mask { Look::Box } else { Look::Off },
            )
            .clicked()
            {
                out = Some(PanelEvent::Submit(SubmitSpec::new(
                    AiRemoveRequest::InvertMask {
                        target: MaskTarget::Passerby,
                        candidate_ids: self.selected_ids.clone(),
                        dilate_px: self.passerby_dilate_px.round() as u32,
                        subject_protect: SubjectProtectMode::None,
                        outer_edge_optimize: true,
                    },
                    "反选路人选区…",
                )));
            }
            if button(
                ui,
                at(act_row, third_w + 4.0, 0.0, third_w, 26.0),
                "rotate-ccw",
                "清手涂",
                "仅清除手动涂抹，保留自动识别人物",
                Look::Box,
            )
            .clicked()
            {
                out = Some(PanelEvent::ClearPasserbyBrush);
            }
            if button(
                ui,
                at(act_row, 2.0 * (third_w + 4.0), 0.0, third_w, 26.0),
                "x-circle",
                "清空",
                "一键清空全部待祛除选区",
                if self.has_selection() {
                    Look::Box
                } else {
                    Look::Off
                },
            )
            .clicked()
            {
                out = Some(PanelEvent::ClearSelection);
            }
        } else {
            let half = (act_row.width() - 6.0) * 0.5;
            if button(
                ui,
                at(act_row, 0.0, 0.0, half, 26.0),
                "contrast",
                "反选选区",
                "反转当前路人祛除范围",
                if self.has_mask { Look::Box } else { Look::Off },
            )
            .clicked()
            {
                out = Some(PanelEvent::Submit(SubmitSpec::new(
                    AiRemoveRequest::InvertMask {
                        target: MaskTarget::Passerby,
                        candidate_ids: self.selected_ids.clone(),
                        dilate_px: self.passerby_dilate_px.round() as u32,
                        subject_protect: SubjectProtectMode::None,
                        outer_edge_optimize: true,
                    },
                    "反选路人选区…",
                )));
            }
            if button(
                ui,
                at(act_row, half + 6.0, 0.0, half, 26.0),
                "x-circle",
                "清空选区",
                "一键清空全部待祛除选区",
                if self.has_selection() {
                    Look::Box
                } else {
                    Look::Off
                },
            )
            .clicked()
            {
                out = Some(PanelEvent::ClearSelection);
            }
        }

        if self.passerby_has_brush_edits {
            ui.label(
                egui::RichText::new(tr("含手动涂抹选区"))
                    .size(12.5)
                    .color(p.accent),
            );
        }

        if self.passerby_scanned {
            egui::Frame::NONE
                .fill(p.base)
                .stroke((1.0, p.line))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    let head = ui.allocate_space(vec2(ui.available_width(), 22.0)).1;
                    ui.painter().text(
                        head.left_center(),
                        Align2::LEFT_CENTER,
                        if is_en() {
                            format!(
                                "People · {}/{} selected",
                                self.selected_ids.len(),
                                self.candidates.len()
                            )
                        } else {
                            format!(
                                "人物列表 · 已选 {}/{}",
                                self.selected_ids.len(),
                                self.candidates.len()
                            )
                        },
                        FontId::proportional(13.0),
                        p.text,
                    );
                    let keep_w = if is_en() { 58.0 } else { 48.0 };
                    let all_w = if is_en() { 34.0 } else { 44.0 };
                    if button(
                        ui,
                        at(head, head.width() - keep_w - all_w - 4.0, 0.0, all_w, 22.0),
                        "",
                        "全选",
                        "选中全部人物",
                        if self.candidates.is_empty() {
                            Look::Off
                        } else {
                            Look::Flat
                        },
                    )
                    .clicked()
                    {
                        self.selected_ids = self.candidates.iter().map(|c| c.id).collect();
                        if let Some(prev) = self.build_preview_spec() {
                            out = Some(PanelEvent::Submit(prev));
                        }
                    }
                    if button(
                        ui,
                        at(head, head.width() - keep_w, 0.0, keep_w, 22.0),
                        "",
                        "全保护",
                        "取消选中全部人物",
                        if self.candidates.is_empty() {
                            Look::Off
                        } else {
                            Look::Flat
                        },
                    )
                    .clicked()
                    {
                        self.selected_ids.clear();
                        if let Some(prev) = self.build_preview_spec() {
                            out = Some(PanelEvent::Submit(prev));
                        }
                    }

                    if self.candidates.is_empty() {
                        ui.label(
                            egui::RichText::new(tr(
                                "未自动检测到人物，请直接用上方「添加画笔」涂抹漏检的虚化路人",
                            ))
                            .size(12.5)
                            .color(p.secondary),
                        );
                    } else {
                        let depth_active = self.depth_used == Some(true);
                        let mut toggled = None;
                        for person in &self.candidates {
                            let selected = self.selected_ids.contains(&person.id);
                            let row = ui.allocate_space(vec2(ui.available_width(), 26.0)).1;
                            let resp = ui
                                .interact(
                                    row,
                                    ui.id().with(("passerby-row", person.id)),
                                    Sense::click(),
                                )
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let bg = if resp.hovered() {
                                p.raised
                            } else if selected {
                                p.selected
                            } else {
                                Color32::TRANSPARENT
                            };
                            ui.painter().rect_filled(row, 4.0, bg);
                            let dot = if selected { p.accent } else { p.success };
                            ui.painter().circle_filled(
                                row.left_center() + vec2(8.0, 0.0),
                                4.0,
                                dot,
                            );
                            let role = if person.is_passerby {
                                "路人"
                            } else {
                                "主角"
                            };
                            let left_txt = format!("#{}  {}", person.id + 1, tr(role));
                            ui.painter().text(
                                row.left_center() + vec2(18.0, 0.0),
                                Align2::LEFT_CENTER,
                                left_txt,
                                FontId::proportional(13.0),
                                p.text,
                            );
                            let action_lbl = tr(if selected { "祛除" } else { "保护" });
                            let right_txt = if depth_active {
                                if is_en() {
                                    format!(
                                        "Depth {:.0}% · {action_lbl}",
                                        (person.depth_score * 100.0).clamp(0.0, 100.0),
                                    )
                                } else {
                                    format!(
                                        "景深 {:.0}% · {action_lbl}",
                                        (person.depth_score * 100.0).clamp(0.0, 100.0),
                                    )
                                }
                            } else {
                                action_lbl.to_owned()
                            };
                            ui.painter().text(
                                row.right_center() - vec2(6.0, 0.0),
                                Align2::RIGHT_CENTER,
                                right_txt,
                                FontId::proportional(13.0),
                                dot,
                            );
                            if resp.clicked() {
                                toggled = Some(person.id);
                            }
                        }
                        if let Some(id) = toggled {
                            self.toggle_candidate(id);
                            if let Some(prev) = self.build_preview_spec() {
                                out = Some(PanelEvent::Submit(prev));
                            }
                        }
                        if self.depth_used == Some(false) {
                            ui.label(
                                egui::RichText::new(tr("景深模型未启用，已按位置与主体比例排序"))
                                    .size(12.5)
                                    .color(p.secondary),
                            );
                        }
                    }
                });
        }

        if adjust::slider(
            ui,
            "边缘扩展",
            &mut self.passerby_dilate_px,
            0.0..=36.0,
            14.0,
            0,
        ) {
            self.schedule_preview_debounce();
        }
        adjust::slider(
            ui,
            "过渡羽化",
            &mut self.passerby_feather_px,
            0.0..=32.0,
            8.0,
            0,
        );

        out
    }

    fn erase_back_section(&mut self, ui: &mut Ui, p: Palette) {
        egui::Frame::NONE
            .fill(p.base)
            .stroke((
                1.0,
                if self.erase_back {
                    Color32::from_rgb(56, 189, 248)
                } else {
                    p.line
                },
            ))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                adjust::switch(ui, "蒙版精修 · 擦回原图", &mut self.erase_back, None);
                if self.erase_back {
                    ui.label(
                        egui::RichText::new(tr(
                            "涂抹可擦回被误删的原图细节；按住 Alt 涂抹可重新恢复消除效果",
                        ))
                        .size(13.0)
                        .color(p.secondary),
                    );
                    adjust::slider(
                        ui,
                        "画笔大小",
                        &mut self.erase_back_size,
                        4.0..=250.0,
                        40.0,
                        0,
                    );
                    adjust::slider(
                        ui,
                        "羽化",
                        &mut self.erase_back_feather,
                        0.0..=100.0,
                        65.0,
                        0,
                    );
                    adjust::slider(
                        ui,
                        "不透明度",
                        &mut self.erase_back_opacity,
                        5.0..=100.0,
                        85.0,
                        0,
                    );
                }
            });
    }
}

fn section_title(ui: &mut Ui, title: &str, p: Palette) {
    let r = ui.allocate_space(vec2(ui.available_width(), 18.0)).1;
    ui.painter().text(
        r.left_center(),
        Align2::LEFT_CENTER,
        tr_str(title).as_ref(),
        FontId::proportional(13.0),
        p.subtle,
    );
}
