use super::*;
use crate::{filmstrip::BatchScope, library::widgets::Palette};
use anyhow::Context;
use pm_engine::presets::EditPreset;

impl Desktop {
    pub(super) fn reset_global(&mut self) {
        let Some(photo) = self.photo() else { return };
        let base = PhotoEntry::new(photo.path.clone());
        match EditPreset::capture("重置全局调整".into(), base.params, base.curves) {
            Ok(p) => self.apply_preset(&p, true),
            Err(e) => self.error = Some(e.to_string()),
        }
    }
    pub(super) fn apply_preset(&mut self, preset: &EditPreset, reset: bool) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        match preset.apply(photo.params) {
            Ok((params, curves)) => {
                photo.params = params;
                photo.curves = curves;
                if reset {
                    photo.set_dcp_profile_path(None);
                    photo.set_lens_profile_override(None);
                } else if photo.dcp_profile_path().is_some() {
                    photo.params.profile_id = 0.;
                }
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some(&preset.name));
                if !reset && self.error.is_none() {
                    self.notify("预设已应用");
                }
            }
            Err(e) => self.error = Some(format!("应用预设失败 · {e:#}")),
        }
    }

    pub(super) fn dialogs(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        self.details(ctx);
        self.progress(ctx);
        self.remove_photo(ctx, p);
        self.sync_dialog(ctx, p);
        self.save_preset(ctx, p);
        self.preset_picker(ctx);
    }

    fn sync_to(&mut self, targets: &[usize]) -> Result<()> {
        let source = self
            .photo()
            .ok_or_else(|| anyhow::anyhow!("没有选中照片"))?;
        let mut preset =
            EditPreset::capture("同步调整".into(), source.params, source.curves.clone())?;
        let ws = &self.workspace;
        // Follow the adjustment panel's sections, including both kinds of curves.
        preset.adjustments.retain(|key, _| match key.as_str() {
            "kelvin" | "temperature" | "tint" | "vibrance" | "saturation" | "hsl" | "bwEnabled"
            | "bwMix" | "colorGrading" | "gradingBlending" | "gradingBalance" | "pointCount"
            | "pointColors" | "calibRh" | "calibRs" | "calibGh" | "calibGs" | "calibBh"
            | "calibBs" | "profileId" | "profileAmount" => !ws.skip_color,
            "exposure" | "contrast" | "brightness" | "highlights" | "shadows" | "whites"
            | "blacks" | "clarity" | "dehaze" | "levelsInBlack" | "levelsInWhite"
            | "levelsGamma" | "levelsOutBlack" | "levelsOutWhite" => !ws.skip_tone,
            k if k.starts_with("hdr") || k.starts_with("sdr") => !ws.skip_tone,
            k if k == "applyCurve" || k.starts_with("parametric") => !ws.skip_curves,
            _ => !ws.skip_global,
        });
        anyhow::ensure!(
            !targets.is_empty() && !preset.adjustments.is_empty(),
            "请先选择同步目标和调整项"
        );
        let photos = &mut self.doc.as_mut().context("工程已关闭")?.project.photos;
        // History validation can fail too. Stage the complete edit before publishing any of it.
        let mut changes = Vec::new();
        for &i in targets {
            anyhow::ensure!(i != self.editor.index, "同步目标包含源片");
            let mut photo = photos.get(i).context("同步目标已移除")?.clone();
            let before = photo.editor_snapshot();
            let (params, curves) = preset
                .apply(photo.params)
                .with_context(|| photo.path.display().to_string())?;
            photo.params = params;
            // Keep the destination's RAW profile. Other groups must not change profile_id.
            if !ws.skip_color && photo.dcp_profile_path().is_some() {
                photo.params.profile_id = 0.;
            }
            if !ws.skip_curves {
                photo.curves = curves;
            }
            let after = photo.editor_snapshot();
            if photo
                .history
                .record(before, after, Some(&preset.name))
                .with_context(|| photo.path.display().to_string())?
            {
                changes.push((i, photo));
            }
        }
        let changed = changes.len();
        for (i, photo) in changes {
            photos[i] = photo;
        }
        self.modified += changed as u64;
        self.notify(format!(
            "同步完成 · 目标 {} 张，已更新 {changed} 张，{} 张无需更改",
            targets.len(),
            targets.len() - changed
        ));
        Ok(())
    }

    fn details(&mut self, ctx: &egui::Context) {
        if self.workspace.details {
            egui::Window::new("照片和处理信息")
                .open(&mut self.workspace.details)
                .collapsible(false)
                .show(ctx, |ui| {
                    if let Some(info) = &self.editor.info {
                        ui.label(&info.path);
                        ui.label(format!(
                            "{} × {}     {}    {}    {}",
                            info.width, info.height, info.format, info.camera, info.lens
                        ));
                    }
                    ui.label(format!(
                        "照片代次 {}    编辑版本 {}    最近一次视口 {:.2} ms",
                        self.editor.source, self.editor.edit, self.editor.sdk_ms
                    ));
                    ui.weak("视口时间仅指图像处理。上传和显示等待单独计量。");
                });
        }
    }

    fn progress(&mut self, ctx: &egui::Context) {
        if self.workspace.progress {
            let mut retry = false;
            egui::Window::new("进度")
                .open(&mut self.workspace.progress)
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.set_width(345.);
                    if self.file_op.is_some() {
                        ui.label("正在处理项目文件…");
                    }
                    self.workspace.preparation.progress(ui);
                    if self.workspace.preparation.can_retry() {
                        retry = ui
                            .add_enabled(self.file_op.is_none(), egui::Button::new("重新准备项目"))
                            .clicked();
                    }
                    ui.label(if self.export.message.is_empty() {
                        "暂无导出任务"
                    } else {
                        &self.export.message
                    });
                    self.export.output_button(ui);
                    if !self.notice.is_empty() {
                        ui.label(&self.notice);
                    }
                    if self.export.busy() && ui.button("查看导出队列").clicked() {
                        self.export.open = true;
                    }
                });
            if retry {
                self.prepare_project(ctx);
            }
        }
    }

    fn remove_photo(&mut self, ctx: &egui::Context, p: Palette) {
        if let Some(i) = self.workspace.remove {
            if self.export.busy()
                && self
                    .doc
                    .as_ref()
                    .is_some_and(|d| d.project.photos.len() == 1)
            {
                self.workspace.remove = None;
                self.export.open = true;
                self.error = Some("导出期间不能移除最后一张照片，请等待完成或取消导出".into());
                return;
            }
            let modal = p.dialog(egui::Id::new("remove")).show(ctx, |ui| {
                ui.heading("从项目移除照片？");
                ui.label("只移除项目中的照片及编辑记录，保留原始文件。");
                ui.horizontal(|ui| {
                    if ui.button("取消").clicked() {
                        self.workspace.remove = None;
                    }
                    if ui
                        .add_enabled(!self.editor.is_modal_busy(), egui::Button::new("移除"))
                        .clicked()
                        && self.finish_exclusive_activity(true)
                    {
                        self.commit(None);
                        let doc = self.doc.as_mut().unwrap();
                        if i < doc.project.photos.len() {
                            let path = doc.project.photos.remove(i).path;
                            self.workspace.preparation = Default::default();
                            if let Some(key) = path.to_str() {
                                doc.project.meta.remove(key);
                            }
                            let index = self
                                .editor
                                .index
                                .saturating_sub(usize::from(i < self.editor.index))
                                .min(doc.project.photos.len().saturating_sub(1));
                            self.modified += 1;
                            self.strip.removed(i, index, doc.project.photos.len());
                            self.select(index);
                        }
                        self.workspace.remove = None;
                    }
                });
            });
            if modal.should_close() {
                self.workspace.remove = None;
            }
        }
    }

    fn sync_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        if self.workspace.sync {
            let active = self.editor.index;
            let Some((doc, source)) = self
                .doc
                .as_ref()
                .and_then(|doc| doc.project.photos.get(active).map(|source| (doc, source)))
            else {
                self.workspace.sync = false;
                self.workspace.sync_hidden = false;
                self.workspace.sync_scope = Default::default();
                self.error = Some("无法同步 · 当前源片不可用，请重新选择照片".into());
                return;
            };
            let source_name = source
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy();
            let thumbnail = self.strip.cached_thumbnail(&source.path);
            let batch = self.strip.batch(doc, active).excluding_source();
            let mut submit = None;
            let modal = p.dialog(egui::Id::new("sync")).show(ctx, |ui| {
                ui.set_width(470.);
                ui.spacing_mut().item_spacing = egui::vec2(10., 8.);
                ui.heading("同步配置");
                ui.horizontal(|ui| {
                    if let Some(texture) = thumbnail {
                        let (frame, _) =
                            ui.allocate_exact_size(egui::vec2(72., 48.), egui::Sense::hover());
                        ui.painter().rect_filled(frame, 5, p.stage);
                        let size = texture.size * (frame.size() / texture.size).min_elem();
                        egui::Image::new(texture)
                            .corner_radius(5)
                            .paint_at(ui, egui::Rect::from_center_size(frame.center(), size));
                    }
                    ui.vertical(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!("源片 · {source_name}")).color(p.text),
                            )
                            .truncate(),
                        )
                        .on_hover_text(source.path.display().to_string());
                        ui.colored_label(p.subtle, batch.selection_label());
                    });
                });
                ui.colored_label(
                    p.subtle,
                    "下列范围均排除源片，后续照片按当前筛选和排序确定。",
                );
                let previous_scope = self.workspace.sync_scope;
                ui.horizontal_wrapped(|ui| {
                    for scope in BatchScope::SCOPES
                        .into_iter()
                        .filter(|&s| s != BatchScope::Current)
                    {
                        let (count, hidden) = batch.counts(scope);
                        let label = if hidden > 0 {
                            format!("{} ({count} · 隐藏 {hidden})", scope.label())
                        } else {
                            format!("{} ({count})", scope.label())
                        };
                        ui.radio_value(&mut self.workspace.sync_scope, scope, label);
                    }
                });
                if self.workspace.sync_scope != previous_scope {
                    self.workspace.sync_hidden = false;
                }
                let scope = self.workspace.sync_scope;
                let (total, hidden) = batch.counts(scope);
                ui.horizontal(|ui| {
                    if hidden > 0 {
                        ui.checkbox(
                            &mut self.workspace.sync_hidden,
                            format!("包含 {hidden} 张隐藏照片"),
                        );
                    } else {
                        self.workspace.sync_hidden = false;
                    }
                    if scope == BatchScope::All {
                        ui.colored_label(p.warning, "已选择全工程，请核对最终同步数量。");
                    } else if hidden == 0 {
                        ui.colored_label(p.subtle, "此范围没有隐藏目标。");
                    }
                });
                let visible = total - hidden;
                let included = if self.workspace.sync_hidden {
                    hidden
                } else {
                    0
                };
                let count = visible + included;
                ui.separator();
                let mut color = !self.workspace.skip_color;
                let mut tone = !self.workspace.skip_tone;
                let mut curves = !self.workspace.skip_curves;
                let mut global = !self.workspace.skip_global;
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut color, "颜色");
                    ui.checkbox(&mut tone, "影调");
                    ui.checkbox(&mut curves, "曲线");
                    ui.checkbox(&mut global, "其余全局调整");
                });
                self.workspace.skip_color = !color;
                self.workspace.skip_tone = !tone;
                self.workspace.skip_curves = !curves;
                self.workspace.skip_global = !global;
                ui.separator();
                ui.label(format!(
                    "可见 {visible} 张 · 包含隐藏 {included} 张 · 最终同步 {count} 张"
                ));
                ui.horizontal(|ui| {
                    ui.colored_label(p.subtle, "目标");
                    if count == 0 {
                        ui.colored_label(p.subtle, "暂无照片");
                    }
                    let width = if count == 1 { 400. } else { 150. };
                    for index in batch
                        .preview(scope, self.workspace.sync_hidden)
                        .into_iter()
                        .flatten()
                    {
                        let path = &doc.project.photos[index].path;
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        ui.add_sized([width, 20.], egui::Label::new(name.as_ref()).truncate())
                            .on_hover_text(path.display().to_string());
                    }
                    if count > 2 {
                        ui.colored_label(p.subtle, format!("另 {} 张", count - 2));
                    }
                });
                let any_group = color || tone || curves || global;
                if count == 0 {
                    ui.colored_label(p.warning, batch.empty_reason(scope));
                } else if !any_group {
                    ui.colored_label(p.warning, "请至少选择一组调整项。");
                } else {
                    ui.colored_label(
                        p.subtle,
                        "保留每张照片的 DCP 和局部调整，可在目标照片的历史中撤销。",
                    );
                }
                ui.add_space(4.);
                let (footer, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 36.),
                    egui::Sense::hover(),
                );
                let action = footer.with_min_x(footer.right() - 152.);
                let cancel = footer
                    .with_min_x(action.left() - 106.)
                    .with_max_x(action.left() - 10.);
                if p.button(ui, cancel, "取消", false, 6, true).clicked() {
                    self.workspace.sync = false;
                }
                let enabled = count > 0 && any_group && !self.editor.is_modal_busy();
                if p.button(ui, action, &format!("开始同步 ({count})"), true, 6, enabled)
                    .clicked()
                    && enabled
                {
                    submit = Some(batch.targets(scope, self.workspace.sync_hidden));
                    self.workspace.sync = false;
                }
            });
            if let Some(targets) = submit {
                if let Err(err) = self.sync_to(&targets) {
                    self.error = Some(format!("同步失败 · {err:#}"));
                }
            }
            if modal.should_close() || !self.workspace.sync {
                self.workspace.sync = false;
                self.workspace.sync_hidden = false;
                self.workspace.sync_scope = Default::default();
            }
        }
    }
}
