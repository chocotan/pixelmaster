use super::*;
use crate::{
    i18n::tr,
    shortcuts::{labels, ShortcutScope},
};

impl Desktop {
    pub(super) fn shortcuts_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        if !self.workspace.shortcuts_help {
            return;
        }
        let close_key = ShortcutScope::Global.consume(ctx, Cmd::Help);
        let mut close_clicked = false;
        let modal = p.dialog(egui::Id::new("shortcuts-help")).show(ctx, |ui| {
            let width = if crate::i18n::is_en() { 640. } else { 560. };
            ui.set_width(width);
            ui.spacing_mut().item_spacing = egui::vec2(12., 8.);
            let (hdr, _) = ui.allocate_exact_size(egui::vec2(width, 28.), egui::Sense::hover());
            ui.painter().text(
                hdr.left_center(),
                egui::Align2::LEFT_CENTER,
                crate::i18n::tr("快捷键"),
                crate::style::medium_font(ui.ctx(), 16.),
                p.text,
            );
            if p.icon_button(
                ui,
                egui::Rect::from_min_size(
                    egui::pos2(hdr.right() - 26., hdr.center().y - 13.),
                    egui::vec2(26., 26.),
                ),
                "x",
                "关闭",
            )
            .clicked()
            {
                close_clicked = true;
            }
            let (sep, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep.x_range(), sep.center().y, (1., p.line_subtle));
            let groups: [(&str, &[(String, &str)]); 4] = [
                (
                    tr("对比与画布"),
                    &[
                        (Cmd::CompareOriginal.label(), tr("按住对比原图")),
                        (Cmd::Split.label(), tr("切换分屏对比")),
                        (tr("双击画布").into(), tr("指针处切换 100% / 适应窗口")),
                        (tr("滚轮 / 空格+拖动").into(), tr("光标缩放 / 平移画布")),
                        (
                            labels(&[Cmd::Fit, Cmd::ActualSize, Cmd::DoubleSize]),
                            tr("适应窗口 / 100% / 200%"),
                        ),
                        (labels(&[Cmd::ZoomIn, Cmd::ZoomOut]), tr("逐步放大 / 缩小")),
                        (Cmd::ToggleInspector.label(), tr("收起 / 展开右侧属性栏")),
                    ],
                ),
                (
                    tr("选片与滑块"),
                    &[
                        ("1–5 / 0".into(), tr("评星 1–5 星 / 清除星级")),
                        (
                            labels(&[Cmd::FlagPicked, Cmd::FlagRejected, Cmd::FlagPending]),
                            tr("入选 / 淘汰 / 待定"),
                        ),
                        (
                            labels(&[Cmd::GalleryView, Cmd::DevelopView]),
                            tr("切换图库网格 / 精修视图"),
                        ),
                        ("Enter / Space".into(), tr("图库中打开选中照片进入精修")),
                        (tr("← / → (图库 ↑/↓)").into(), tr("切换照片")),
                        (
                            format!("{} / Esc", Cmd::SelectAll.label()),
                            tr("全选可见照片 / 取消多选"),
                        ),
                        (
                            tr("双击滑块 / Shift+拖").into(),
                            tr("归零复位 / 0.1× 精细微调"),
                        ),
                    ],
                ),
                (
                    tr("工具与蒙版"),
                    &[
                        (Cmd::ToggleCrop.label(), tr("进入 / 退出构图裁剪")),
                        (Cmd::CropGuide.label(), tr("切换构图辅助线")),
                        (Cmd::SwapRatio.label(), tr("横竖比例互换")),
                        (Cmd::MaskOverlay.label(), tr("局部蒙版红膜开关")),
                        (Cmd::MaskSubtract.label(), tr("切换添加 / 减去")),
                        (Cmd::LightGuides.label(), tr("显示/隐藏画布 3D 控光手柄")),
                        (
                            labels(&[Cmd::BrushSmaller, Cmd::BrushLarger]),
                            tr("缩小 / 放大画笔尺寸"),
                        ),
                        (
                            labels(&[Cmd::LessPressure, Cmd::MorePressure]),
                            tr("调整液化压力 / 羽化"),
                        ),
                        (
                            tr("Alt + 点击 / 拖动").replacen(
                                "Alt",
                                if cfg!(target_os = "macos") {
                                    "Option"
                                } else {
                                    "Alt"
                                },
                                1,
                            ),
                            tr("图章取样 / 液化反向"),
                        ),
                        (
                            labels(&[Cmd::ToolApply, Cmd::ToolCancel]),
                            tr("应用 / 取消当前工具"),
                        ),
                    ],
                ),
                (
                    tr("同步、历史与导出"),
                    &[
                        (Cmd::Undo.label(), tr("撤销")),
                        (Cmd::Redo.label(), tr("重做")),
                        (Cmd::CopySettings.label(), tr("复制参数")),
                        (Cmd::PasteSettings.label(), tr("粘贴参数")),
                        (Cmd::SyncSettings.label(), tr("批量同步设置（含人像美颜）")),
                        (Cmd::Export.label(), tr("导出弹窗（Enter 立即导出）")),
                        (Cmd::QuickExport.label(), tr("沿用上次设置一键快速导出")),
                        (Cmd::Save.label(), tr("保存项目")),
                        (Cmd::Import.label(), tr("导入图片…")),
                    ],
                ),
            ];
            let col_w = (width - 24.) * 0.5;
            let key_w = if crate::i18n::is_en() { 148. } else { 122. };
            egui::ScrollArea::vertical()
                .max_height((ctx.screen_rect().height() - 165.).max(140.))
                .show(ui, |ui| {
                    for pair in groups.chunks(2) {
                        ui.horizontal_top(|ui| {
                            for &(title, rows) in pair {
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    ui.spacing_mut().item_spacing = egui::vec2(8., 5.);
                                    ui.label(
                                        egui::RichText::new(title)
                                            .font(crate::style::medium_font(ui.ctx(), 13.))
                                            .color(p.accent),
                                    );
                                    ui.add_space(2.);
                                    for (keys, desc) in rows {
                                        ui.horizontal(|ui| {
                                            let (kr, _) = ui.allocate_exact_size(
                                                egui::vec2(key_w, 20.),
                                                egui::Sense::hover(),
                                            );
                                            let stroke = if p.light {
                                                egui::Stroke::new(1_f32, p.line_subtle)
                                            } else {
                                                egui::Stroke::NONE
                                            };
                                            ui.painter().rect(
                                                kr,
                                                crate::style::R_XS,
                                                p.chip_bg,
                                                stroke,
                                                egui::StrokeKind::Inside,
                                            );
                                            ui.painter().text(
                                                kr.left_center() + egui::vec2(6., 0.),
                                                egui::Align2::LEFT_CENTER,
                                                keys,
                                                egui::FontId::monospace(10.5),
                                                p.text,
                                            );
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(*desc).color(p.secondary),
                                                )
                                                .wrap(),
                                            );
                                        });
                                    }
                                });
                            }
                        });
                        ui.add_space(4.);
                    }
                });
            let (sep2, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep2.x_range(), sep2.center().y, (1., p.line_subtle));
            let (bar, _) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.), egui::Sense::hover());
            let btn = bar.with_min_x(bar.right() - 88.);
            if p.button(ui, btn, "关闭", true, crate::style::R_SM, true)
                .clicked()
            {
                close_clicked = true;
            }
        });
        if close_key || close_clicked || modal.should_close() {
            self.workspace.shortcuts_help = false;
        }
    }
}
