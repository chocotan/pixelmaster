mod actions;
mod navigation;

use super::{Desktop, Leave};
use crate::{
    filmstrip::Action,
    i18n::{is_en, tr},
    layout::{GALLERY_TOP_BAR, STRIP_COLLAPSED, STRIP_HEIGHT, TOP_BAR},
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::{pos2, Rect, Ui};

const ACTIONS_WIDTH: f32 = 276.;

fn top_button(r: Rect, x: f32, width: f32) -> Rect {
    let h = 28.;
    at(r, x, (r.height() - h) * 0.5, width, h)
}

impl Desktop {
    pub(super) fn top_bar(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        egui::TopBottomPanel::top("top")
            .frame(egui::Frame::NONE.fill(p.base))
            .exact_height(if self.workspace.gallery {
                GALLERY_TOP_BAR
            } else {
                TOP_BAR
            })
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(
                    ui,
                    pos2(r.left(), r.bottom() - 0.5),
                    pos2(r.right(), r.bottom() - 0.5),
                );
                if button(
                    ui,
                    top_button(r, 10., 30.),
                    "house",
                    "",
                    "返回项目库",
                    Look::Flat,
                )
                .clicked()
                {
                    self.request_leave(ctx, Leave::Library);
                    return;
                }
                self.project_menu(ui, r, p);
                if self.doc.is_none() {
                    return;
                }
                self.workspace_tabs(ui, r, p);
                self.export_button(ui, r, p);

                let ready = self.photo().is_some() && !self.editor.activity.is_composing();
                self.view_actions(ui, r, p);
                self.history_actions(ui, r, ready);
            });
    }

    pub(super) fn bottom(&mut self, ctx: &egui::Context) {
        let height = if self.strip.collapsed {
            STRIP_COLLAPSED
        } else {
            STRIP_HEIGHT
        };
        egui::TopBottomPanel::bottom("strip")
            .frame(egui::Frame::NONE.fill(Palette::get(ctx).base))
            .exact_height(height)
            .show(ctx, |ui| self.photos_ui(ui, false));
    }

    pub(super) fn gallery(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Palette::get(ctx).stage))
            .show(ctx, |ui| self.photos_ui(ui, true));
    }

    pub(super) fn quick_export(&mut self, ctx: &egui::Context) {
        if self.editor.is_modal_busy() {
            self.notify(tr("请先完成当前工具操作后再快速导出"));
            return;
        }
        let Some(doc) = self.doc.as_ref() else {
            return;
        };
        match self
            .export
            .quick_start(ctx, &mut self.strip, doc, self.editor.index)
        {
            Ok(count) => self.notify(if is_en() {
                format!("Quick-exporting {count} photo(s) in background")
            } else {
                format!("已开始快速导出 {count} 张照片（后台运行中）")
            }),
            Err(err) => {
                self.export.message = format!("{err:#}");
                self.export.open = true;
            }
        }
    }

    fn remove_photos_batch(&mut self, mut indices: Vec<usize>) {
        if self.editor.is_modal_busy() {
            self.notify(tr("请先完成当前工具操作再移除照片"));
            return;
        }
        if !self.finish_exclusive_activity(true) {
            self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再移除照片"));
            return;
        }
        indices.sort_unstable();
        indices.dedup();
        let Some(total) = self.doc.as_ref().map(|d| d.project.photos.len()) else {
            return;
        };
        indices.retain(|&i| i < total);
        if indices.is_empty() {
            return;
        }
        if self.export.busy() && indices.len() >= total {
            self.export.open = true;
            self.error = Some(tr("导出期间不能移除全部照片，请等待完成或取消导出").into());
            return;
        }
        self.commit(None);
        let removed_count = indices.len();
        let mut active = self.editor.index;
        let doc = self.doc.as_mut().unwrap();
        for &i in indices.iter().rev() {
            let path = doc.project.photos.remove(i).path;
            if let Some(key) = path.to_str() {
                doc.project.meta.remove(key);
            }
            if i < active {
                active = active.saturating_sub(1);
            }
        }
        let remaining = doc.project.photos.len();
        let next_index = active.min(remaining.saturating_sub(1));
        self.workspace.preparation = Default::default();
        self.modified += 1;
        self.strip.removed_many(&indices, next_index, remaining);
        self.select(next_index);
        self.notify(if is_en() {
            format!("Removed {removed_count} photo(s) from project (originals kept)")
        } else {
            format!("已从项目移除 {removed_count} 张照片（原图保留）")
        });
    }

    fn photos_ui(&mut self, ui: &mut Ui, gallery: bool) {
        if self.strip.cache.is_none() {
            self.strip.cache = self.worker.cache_handle();
        }
        // The strip updates selection before returning a request to switch photos.
        let previous = self.tool_in_progress().then(|| self.strip.selected.clone());
        let exported = &self.export.exported_sources;
        let (prev_orig, prev_split) = (self.editor.canvas.original, self.editor.canvas.split);
        let action = if gallery {
            let doc = self.doc.as_mut().unwrap();
            self.strip.gallery(ui, doc, self.editor.index, exported)
        } else {
            let doc = self.doc.as_mut().unwrap();
            self.strip.show(
                ui,
                doc,
                self.editor.index,
                &mut self.editor.canvas,
                exported,
            )
        };
        if self.editor.canvas.original != prev_orig {
            self.editor.changed_at = Some(std::time::Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if self.editor.canvas.original {
                    "original_on"
                } else {
                    "original_off"
                },
                format!("edit={}", self.editor.edit),
            );
        } else if self.editor.canvas.split != prev_split {
            self.editor.changed_at = Some(std::time::Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if self.editor.canvas.split {
                    "split_on"
                } else {
                    "split_off"
                },
                format!("edit={}", self.editor.edit),
            );
        }
        match action {
            Some(Action::Changed) => self.modified += 1,
            Some(Action::ChangedNotice(msg)) => {
                self.modified += 1;
                self.notify(msg);
            }
            Some(Action::Open(_) | Action::Select(_)) if previous.is_some() => {
                self.strip.selected = previous.unwrap();
                self.notify(tr("请先完成当前工具操作再切换照片"));
            }
            Some(Action::Open(i)) => {
                if self.finish_exclusive_activity(true) {
                    self.workspace.gallery = false;
                    if self.editor.index != i {
                        self.select(i);
                    }
                }
            }
            Some(Action::Select(i)) if self.editor.index != i => self.select(i),
            Some(Action::PickFiles) => self.command(ui.ctx(), crate::library::Command::PickFiles),
            Some(Action::PickFolder) => self.command(ui.ctx(), crate::library::Command::PickFolder),
            Some(Action::AiCull) => {
                if let Some(doc) = self.doc.as_ref() {
                    self.strip.start_ai_culling(ui.ctx(), doc);
                    self.workspace.gallery = true;
                }
            }
            Some(Action::CopySettings) => self.copy_settings(),
            Some(Action::PasteSettings) => {
                if self.finish_exclusive_activity(true) {
                    self.paste_settings();
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再粘贴参数"));
                }
            }
            Some(Action::Sync) => {
                if self.finish_exclusive_activity(true) {
                    self.workspace.open_sync();
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再同步设置"));
                }
            }
            Some(Action::Export) => {
                if self.export.busy() || self.finish_exclusive_activity(true) {
                    self.export.open = true;
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
                }
            }
            Some(Action::QuickExport) => {
                if self.finish_exclusive_activity(true) {
                    self.quick_export(ui.ctx());
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
                }
            }
            Some(Action::Remove(i)) => {
                if self.finish_exclusive_activity(true) {
                    self.workspace.remove = Some(i);
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再移除照片"));
                }
            }
            Some(Action::RemoveMany(indices)) => self.remove_photos_batch(indices),
            Some(Action::Reveal(path)) => {
                let dir = path.parent().unwrap_or(&path);
                if let Err(err) = crate::export::open_folder_path(dir) {
                    self.notify(if is_en() {
                        format!("Failed to open source folder · {err}")
                    } else {
                        format!("无法打开原图目录 · {err}")
                    });
                }
            }
            _ => (),
        }
    }
}
