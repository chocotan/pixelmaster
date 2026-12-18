use super::workspace::SyncScope;
use super::*;
use crate::library::widgets::Palette;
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
        if self.workspace.skip_global {
            preset.adjustments.retain(|key, _| key == "applyCurve");
        } else if self.workspace.skip_curves {
            preset.adjustments.remove("applyCurve");
        }
        let doc = self.doc.as_mut().unwrap();
        let changes = targets
            .iter()
            .map(|&i| preset.apply(doc.project.photos[i].params))
            .collect::<Result<Vec<_>>>()?;
        for (&i, (params, curves)) in targets.iter().zip(changes) {
            let photo = &mut doc.project.photos[i];
            let before = photo.editor_snapshot();
            photo.params = params;
            if photo.dcp_profile_path().is_some() {
                photo.params.profile_id = 0.;
            }
            if !self.workspace.skip_curves {
                photo.curves = curves;
            }
            let after = photo.editor_snapshot();
            if photo.history.record(before, after, Some(&preset.name))? {
                self.modified += 1;
            }
        }
        self.notice = format!("已同步到 {} 张照片", targets.len());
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
            egui::Window::new("进度")
                .open(&mut self.workspace.progress)
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.set_width(345.);
                    self.workspace.preparation.progress(ui);
                    ui.label(if self.export.message.is_empty() {
                        "暂无导出任务"
                    } else {
                        &self.export.message
                    });
                    if !self.notice.is_empty() {
                        ui.label(&self.notice);
                    }
                    if self.export.busy() && ui.button("查看导出队列").clicked() {
                        self.export.open = true;
                    }
                });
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
            let count = self.doc.as_ref().unwrap().project.photos.len();
            let source = self.editor.index;
            let modal = p.dialog(egui::Id::new("sync")).show(ctx, |ui| {
                ui.set_width(358.);
                ui.spacing_mut().item_spacing = egui::vec2(12., 10.);
                ui.heading("同步配置");
                ui.horizontal(|ui| {
                    let scope = &mut self.workspace.sync_scope;
                    ui.radio_value(scope, SyncScope::Selected, "已选照片");
                    ui.radio_value(scope, SyncScope::Following, "当前照片之后");
                    ui.radio_value(scope, SyncScope::All, "全部照片");
                });
                let targets: Vec<_> = match self.workspace.sync_scope {
                    SyncScope::Selected => self
                        .strip
                        .selected
                        .iter()
                        .copied()
                        .filter(|&i| i != source && i < count)
                        .collect(),
                    SyncScope::Following => (source + 1..count).collect(),
                    SyncScope::All => (0..count).filter(|&i| i != source).collect(),
                };
                ui.separator();
                let mut global = !self.workspace.skip_global;
                let mut curves = !self.workspace.skip_curves;
                ui.horizontal(|ui| {
                    ui.checkbox(&mut global, "全局调色");
                    ui.checkbox(&mut curves, "曲线");
                });
                self.workspace.skip_global = !global;
                self.workspace.skip_curves = !curves;
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(format!("目标：{} 张", targets.len()));
                    if ui.button("取消").clicked() {
                        self.workspace.sync = false;
                    }
                    if ui
                        .add_enabled(
                            !targets.is_empty()
                                && (global || curves)
                                && !self.editor.is_modal_busy(),
                            egui::Button::new("开始同步"),
                        )
                        .clicked()
                    {
                        if let Err(err) = self.sync_to(&targets) {
                            self.error = Some(format!("同步失败 · {err:#}"));
                        }
                        self.workspace.sync = false;
                    }
                });
            });
            if modal.should_close() {
                self.workspace.sync = false;
            }
        }
    }
}
