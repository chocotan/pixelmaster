use super::*;

impl Desktop {
    pub(super) fn shortcuts_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        if !self.workspace.shortcuts_help {
            return;
        }
        let close_key = ctx.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Questionmark)
                || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Questionmark)
                || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Slash)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::F1)
        });
        let mut close_clicked = false;
        let modal = p.dialog(egui::Id::new("shortcuts-help")).show(ctx, |ui| {
            let width = if crate::i18n::is_en() { 640. } else { 560. };
            ui.set_width(width);
            ui.spacing_mut().item_spacing = egui::vec2(12., 8.);
            let (hdr, _) =
                ui.allocate_exact_size(egui::vec2(width, 28.), egui::Sense::hover());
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
                "关闭  Esc",
            )
            .clicked()
            {
                close_clicked = true;
            }
            let (sep, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep.x_range(), sep.center().y, (1., p.line_subtle));
            let groups: [(&str, &[(&str, &str)]); 4] = [
                (
                    "对比与画布",
                    &[
                        ("\\", "按住对比原图"),
                        ("Y", "切换分屏对比"),
                        ("双击画布", "指针处切换 100% / 适应窗口"),
                        ("滚轮 / 空格+拖动", "光标缩放 / 平移画布"),
                        ("Ctrl + 0 / 1 / 2", "适应窗口 / 100% / 200%"),
                        ("Ctrl + + / -", "逐步放大 / 缩小"),
                    ],
                ),
                (
                    "选片与滑块",
                    &[
                        ("1 – 5 / 0", "评星 1–5 星 / 清除星级"),
                        ("P / X / U", "入选 / 淘汰 / 待定"),
                        ("G / D", "切换图库网格 / 精修视图"),
                        ("Enter / Space", "图库中打开选中照片进入精修"),
                        ("← / → (图库 ↑/↓)", "切换照片"),
                        ("Ctrl + A / Esc", "全选可见照片 / 取消多选"),
                        ("双击滑块 / Shift+拖", "归零复位 / 0.1× 精细微调"),
                        ("Tab", "收起 / 展开右侧属性栏"),
                    ],
                ),
                (
                    "工具与蒙版",
                    &[
                        ("C", "进入 / 退出构图裁剪"),
                        ("O", "局部蒙版红膜开关"),
                        ("H", "显示/隐藏画布 3D 控光手柄"),
                        ("[ / ]", "缩小 / 放大画笔尺寸"),
                        ("Shift + [ / ]", "调整液化压力 / 羽化"),
                        ("Alt + 点击 / 拖动", "图章取样 / 液化反向"),
                        ("Enter / Esc", "应用 / 取消当前工具"),
                    ],
                ),
                (
                    "同步、历史与导出",
                    &[
                        ("Ctrl + Z / Shift+Z", "撤销 / 重做"),
                        ("Ctrl + Shift + C / V", "复制 / 粘贴参数到已选"),
                        ("Ctrl + Shift + S", "批量同步设置（含人像美颜）"),
                        ("Ctrl + E", "导出弹窗（Enter 立即导出）"),
                        ("Ctrl + Shift + E", "沿用上次设置一键快速导出"),
                        ("Ctrl + S / Ctrl + O", "保存项目 / 导入照片"),
                    ],
                ),
            ];
            let col_w = if crate::i18n::is_en() { 308. } else { 268. };
            let key_w = if crate::i18n::is_en() { 138. } else { 126. };
            for pair in groups.chunks(2) {
                ui.horizontal_top(|ui| {
                    for &(title, rows) in pair {
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new(crate::i18n::tr(title))
                                    .font(crate::style::medium_font(ui.ctx(), 13.))
                                    .color(p.accent),
                            );
                            ui.add_space(2.);
                            for &(keys, desc) in rows {
                                ui.horizontal(|ui| {
                                    let (kr, _) = ui.allocate_exact_size(
                                        egui::vec2(key_w, 20.),
                                        egui::Sense::hover(),
                                    );
                                    let stroke = if p.light {
                                        egui::Stroke::new(1.0_f32, p.line_subtle)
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
                                        shortcut_label(keys),
                                        egui::FontId::monospace(10.5),
                                        p.text,
                                    );
                                    ui.colored_label(p.secondary, crate::i18n::tr(desc));
                                });
                            }
                        });
                    }
                });
                ui.add_space(4.);
            }
            let (sep2, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep2.x_range(), sep2.center().y, (1., p.line_subtle));
            let (bar, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), 32.),
                egui::Sense::hover(),
            );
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
