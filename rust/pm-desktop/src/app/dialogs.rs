use super::{workspace::CopiedSettings, *};
use crate::style::{shortcut_label, COMMAND_KEY};
use crate::{filmstrip::BatchScope, library::widgets::Palette};
use pm_engine::{
    presets::EditPreset,
    project::{LocalMaskSyncReport, MaskSyncMode},
};

mod batch;
mod groups;
mod relight;
mod selection;
mod shortcuts;
mod transfer;

pub(super) use groups::SyncGroups;
pub(super) use relight::RelightFaceAnchor;
pub(super) use selection::SyncDialog;

impl Desktop {
    pub(super) fn reset_global(&mut self) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let baseline = project::edit_baseline(self.photo_is_raw());
        let Some(photo) = self
            .doc
            .as_mut()
            .and_then(|doc| doc.project.photos.get_mut(self.editor.index))
        else {
            return;
        };
        let reset =
            EditPreset::capture("重置全局调整".into(), baseline, project::identity_curves())
                .and_then(|preset| preset.apply(photo.params));
        match reset {
            Ok((params, curves)) => {
                photo.params = params;
                photo.curves = curves;
                photo.set_dcp_profile_path(None);
                photo.set_lens_profile_override(None);
                photo.set_color_match_ref_path(None);
                photo.set_global_lut_path(None);
                photo.params.keystone_v = 0.;
                photo.params.keystone_h = 0.;
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some("重置全局调整"));
                if self.error.is_none() {
                    self.notify(shortcut_label("已重置全局调整 · Ctrl+Z 可撤销"));
                }
            }
            Err(e) => {
                self.error = Some(if crate::i18n::is_en() {
                    format!("Failed to apply preset · {e:#}")
                } else {
                    format!("应用预设失败 · {e:#}")
                });
            }
        }
    }

    pub(super) fn reset_beauty(&mut self) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        if !crate::beauty::Panel::reset_all(&mut photo.params) {
            return;
        }
        self.editor.edit += 1;
        self.editor.gesture = true;
        self.commit(Some("重置人像美颜"));
        if self.error.is_none() {
            self.notify(shortcut_label("已重置人像美颜 · Ctrl+Z 可撤销"));
        }
    }

    pub(super) fn dialogs(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        if !self.dialog_open()
            && !crate::widgets::editing_text(ctx)
            && self.workspace.details
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            self.workspace.details = false;
        }
        self.details(ctx);
        self.task_center_popover(ctx);
        self.shortcuts_dialog(ctx, p);
        self.workspace.diagnostics.show(ctx, p);
        self.remove_photo(ctx, p);
        self.sync_dialog(ctx, p);
        self.save_preset(ctx, p);
        self.preset_picker(ctx);
    }

    fn details(&mut self, ctx: &egui::Context) {
        if self.workspace.details {
            egui::Window::new(crate::i18n::tr("照片和处理信息"))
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
                    ui.label(if crate::i18n::is_en() {
                        format!(
                            "Source #{}    Edit #{}    Last viewport {:.2} ms",
                            self.editor.source, self.editor.edit, self.editor.sdk_ms
                        )
                    } else {
                        format!(
                            "照片代次 {}    编辑版本 {}    最近一次视口 {:.2} ms",
                            self.editor.source, self.editor.edit, self.editor.sdk_ms
                        )
                    });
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
                self.error = Some(
                    crate::i18n::tr("导出期间不能移除最后一张照片，请等待完成或取消导出").into(),
                );
                return;
            }
            let filename = self
                .doc
                .as_ref()
                .and_then(|d| d.project.photos.get(i))
                .and_then(|p| p.path.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut confirmed = false;
            let modal = p.dialog(egui::Id::new("remove")).show(ctx, |ui| {
                ui.set_width(360.);
                ui.spacing_mut().item_spacing = egui::vec2(10., 10.);
                let title = if filename.is_empty() {
                    crate::i18n::tr("从项目移除照片？").into()
                } else if crate::i18n::is_en() {
                    format!("Remove \"{filename}\" from project?")
                } else {
                    format!("从项目移除「{filename}」？")
                };
                ui.label(
                    egui::RichText::new(title)
                        .font(crate::style::medium_font(ui.ctx(), 15.5))
                        .color(p.text),
                );
                ui.label(
                    egui::RichText::new(crate::i18n::tr(
                        "只移除项目中的照片及编辑记录，磁盘上的原始文件始终保留。",
                    ))
                    .size(12.5)
                    .color(p.secondary),
                );
                ui.add_space(4.);
                let (bar, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 32.),
                    egui::Sense::hover(),
                );
                let del_w = if crate::i18n::is_en() { 96. } else { 88. };
                let can_w = if crate::i18n::is_en() { 76. } else { 68. };
                let del_rect = bar.with_min_x(bar.right() - del_w);
                let can_rect = egui::Rect::from_min_size(
                    egui::pos2(del_rect.left() - can_w - 8., bar.top()),
                    egui::vec2(can_w, 32.),
                );
                if p.button(ui, can_rect, "取消", false, crate::style::R_SM, true)
                    .clicked()
                {
                    self.workspace.remove = None;
                }
                let enabled = !self.editor.is_modal_busy();
                let del_resp = ui.interact(
                    del_rect,
                    ui.id().with("confirm-remove-btn"),
                    if enabled {
                        egui::Sense::click()
                    } else {
                        egui::Sense::hover()
                    },
                );
                let fill = if !enabled {
                    p.muted
                } else if del_resp.hovered() {
                    p.danger.gamma_multiply(0.85)
                } else {
                    p.danger
                };
                ui.painter().rect_filled(del_rect, crate::style::R_SM, fill);
                ui.painter().text(
                    del_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    crate::i18n::tr("确认移除"),
                    crate::style::medium_font(ui.ctx(), 13.),
                    p.on_accent,
                );
                if enabled
                    && del_resp
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                {
                    confirmed = true;
                }
                if enabled
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter))
                {
                    confirmed = true;
                }
            });
            if confirmed && self.finish_exclusive_activity(true) {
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
            if modal.should_close() {
                self.workspace.remove = None;
            }
        }
    }
}

#[cfg(test)]
use pm_engine::{
    project::transfer::{copy_beauty_skin, count_beauty_skin_diffs},
    AdjustParams,
};
#[cfg(test)]
use relight::apply_relight_semantic_sync;

#[cfg(test)]
mod relight_sync_tests {
    use super::*;

    #[test]
    fn beauty_skin_sync_counts_and_reanchors_relight() {
        let base = AdjustParams::default();
        let mut inactive = AdjustParams::default();
        inactive.relight_amount = 80.0;
        inactive.relight_ambient = 45.0;
        inactive.relight_enabled = false;
        assert!(!inactive.is_relight_active());
        assert_eq!(count_beauty_skin_diffs(&inactive, &base), 0);

        inactive.relight_enabled = true;
        inactive.relight_amount = 0.0;
        assert!(!inactive.is_relight_active());
        assert_eq!(count_beauty_skin_diffs(&inactive, &base), 0);

        let mut src = AdjustParams::default();
        pm_engine::apply_relight_preset(&mut src, 1);
        let init_az = src.relight_lights[0].azimuth;
        assert!(count_beauty_skin_diffs(&src, &base) >= 3);

        let mut dst = AdjustParams::default();
        copy_beauty_skin(&mut dst, &src);
        assert!(dst.is_relight_active());
        assert_eq!(dst.relight_preset, 1);

        let src_anchor = RelightFaceAnchor {
            anchor: [0.48, 0.40, 0.42, -20.0],
            has_valid_yaw: true,
        };
        let dst_anchor = RelightFaceAnchor {
            anchor: [0.52, 0.24, 0.14, 16.0],
            has_valid_yaw: true,
        };
        apply_relight_semantic_sync(&mut dst, src_anchor, dst_anchor, &src.crop);
        assert_eq!(dst.relight_anchor, Some([0.52, 0.24, 0.14, 16.0]));
        assert!((dst.relight_lights[0].azimuth - (init_az + 18.0)).abs() < 1e-4);

        let mut flipped_dst = AdjustParams::default();
        copy_beauty_skin(&mut flipped_dst, &src);
        flipped_dst.crop.flip_h = true;
        apply_relight_semantic_sync(&mut flipped_dst, src_anchor, dst_anchor, &src.crop);
        // dst yaw = -16.0 when flipped_h, src yaw = -20.0 => delta = +2.0 deg
        assert!((flipped_dst.relight_lights[0].azimuth - (init_az + 2.0)).abs() < 1e-4);

        let mut fallback_dst = AdjustParams::default();
        copy_beauty_skin(&mut fallback_dst, &src);
        apply_relight_semantic_sync(
            &mut fallback_dst,
            src_anchor,
            RelightFaceAnchor::fallback(),
            &src.crop,
        );
        assert_eq!(fallback_dst.relight_anchor, Some([0.5, 0.42, 0.35, 0.0]));
        assert!((fallback_dst.relight_lights[0].azimuth - init_az).abs() < 1e-4);
    }
}
