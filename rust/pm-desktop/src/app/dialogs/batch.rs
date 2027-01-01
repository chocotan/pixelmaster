//! The clipboard owns its source anchor. The working photo is updated only after
//! all destinations have been staged and validated.
use super::groups::SyncGroup;
use super::relight::photo_anchor;
use super::transfer::{measure_source_groups, SyncPlan};
use super::*;

struct BatchRequest<'a> {
    source: &'a PhotoEntry,
    is_raw: bool,
    groups: SyncGroups,
    mask_mode: MaskSyncMode,
    relight_anchor: Option<RelightFaceAnchor>,
    history_label: &'static str,
}

impl Desktop {
    pub(in crate::app) fn request_sync(&mut self, blocked_message: Option<&'static str>) {
        if self.prepare_command(Cmd::SyncSettings) {
            self.workspace.open_sync();
        } else if let Some(message) = blocked_message {
            self.notify(message);
        }
    }

    pub(in crate::app) fn paste_from_menu(&mut self) {
        if self.prepare_command(Cmd::PasteSettings) {
            self.paste_settings();
        } else {
            self.notify(crate::i18n::tr("当前工具有未应用的修改，请先「应用」或「放弃」后再粘贴参数"));
        }
    }

    pub(in crate::app) fn copy_settings(&mut self) {
        if !self.prepare_command(Cmd::CopySettings) {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let Some(source) = self.photo() else { return };
        let counts = match measure_source_groups(source, self.photo_is_raw()) {
            Ok(counts) => counts,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let mut groups = counts.default_safe_selection();
        if !groups.any() && counts.modified[SyncGroup::Reshape] > 0 {
            groups[SyncGroup::Reshape] = true;
        }
        if counts.is_empty() || !groups.any() {
            self.notify(crate::i18n::tr("当前照片暂无已修改参数可复制"));
            return;
        }
        let summary = groups.summary_labels().join(" · ");
        let mut copied_params = source.params;
        let relight_anchor = if groups[SyncGroup::Skin] && copied_params.is_relight_active() {
            let cache = self.relight_cache();
            let anchor_a = photo_anchor(cache.as_ref(), source, self.editor.info.as_ref())
                .unwrap_or_else(RelightFaceAnchor::fallback);
            if copied_params.relight_anchor.is_none() {
                copied_params.relight_anchor = Some(anchor_a.anchor);
            }
            Some(anchor_a)
        } else {
            None
        };
        self.workspace.copied = Some(CopiedSettings {
            source_is_raw: self.photo_is_raw(),
            relight_anchor,
            params: copied_params,
            curves: source.curves.clone(),
            local_curves: source.local_curves.clone(),
            local_pro_grading: source.local_pro_grading(),
            global_lut_path: source.global_lut_path().map(str::to_owned),
            color_match_ref_path: source.color_match_ref_path().map(str::to_owned),
            local_masks: source.local_masks.clone(),
            mask_mode: self.workspace.sync_mask_mode,
            groups,
            summary: summary.clone(),
        });
        self.notify(if crate::i18n::is_en() {
            format!("Copied settings ({summary}) · {} to paste", Cmd::PasteSettings.label())
        } else {
            format!("已复制参数（{summary}）· {} 粘贴", Cmd::PasteSettings.label())
        });
    }

    pub(in crate::app) fn paste_settings(&mut self) {
        if self.editor.is_modal_busy() || self.editor.activity.is_composing() {
            self.notify(crate::i18n::tr("请先完成当前工具操作再粘贴参数"));
            return;
        }
        let Some(copied) = self.workspace.copied.clone() else {
            self.notify(Cmd::CopySettings.hint(crate::i18n::tr("剪贴板暂无参数")));
            return;
        };
        let Some(total) = self.doc.as_ref().map(|d| d.project.photos.len()) else {
            return;
        };
        let targets = self.strip.action_targets(self.editor.index, total);
        if targets.is_empty() {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let toast_prefix = if crate::i18n::is_en() {
            format!("Pasted settings ({})", copied.summary)
        } else {
            format!("已粘贴参数（{}）", copied.summary)
        };
        let mut src_photo = PhotoEntry::new(std::path::PathBuf::new());
        src_photo.params = copied.params;
        src_photo.curves = copied.curves;
        src_photo.local_curves = copied.local_curves;
        src_photo.set_local_pro_grading(copied.local_pro_grading);
        src_photo.set_global_lut_path(copied.global_lut_path.as_deref());
        src_photo.set_color_match_ref_path(copied.color_match_ref_path.as_deref());
        src_photo.local_masks = copied.local_masks;
        let request = BatchRequest {
            source: &src_photo,
            is_raw: copied.source_is_raw,
            groups: copied.groups,
            mask_mode: copied.mask_mode,
            relight_anchor: copied.relight_anchor,
            history_label: "粘贴参数",
        };
        if let Err(err) = self.apply_batch_params(&targets, request, &toast_prefix) {
            self.error = Some(if crate::i18n::is_en() {
                format!("Failed to paste settings · {err:#}")
            } else {
                format!("粘贴参数失败 · {err:#}")
            });
        }
    }

    pub(in crate::app) fn undo_last_batch_sync(&mut self) {
        if self.tool_in_progress() || self.editor.masks.dragging() {
            self.notify(crate::i18n::tr("请先完成当前工具操作再撤销"));
            return;
        }
        self.commit(None);
        let Some(undo) = self.workspace.last_batch_undo.take() else {
            return;
        };
        let Some(doc) = self.doc.as_mut() else { return };
        let mut undone = 0usize;
        let mut active_changed = false;
        for step in undo.entries {
            let idx = step.index;
            let Some(photo) = doc.project.photos.get_mut(idx) else {
                continue;
            };
            if step.matches(photo) {
                if let Some(snapshot) = photo.apply_history(HistoryAction::Undo) {
                    undone += 1;
                    if idx == self.editor.index {
                        self.editor.committed = Some(snapshot);
                        active_changed = true;
                    }
                }
            }
        }
        if active_changed {
            self.refresh_batch_edit();
        }
        if undone > 0 {
            self.modified += undone as u64;
            let detail = if crate::i18n::is_en() {
                format!(
                    "Undid {} · restored {undone} photo(s)",
                    crate::i18n::tr_str(&undo.label)
                )
            } else {
                format!("已撤销{} · 恢复 {undone} 张", undo.label)
            };
            self.workspace
                .tasks
                .mark_sync_undone(undo.id, detail.clone());
            self.notify(detail);
        } else {
            self.workspace.tasks.mark_sync_undone(
                undo.id,
                crate::i18n::tr("目标照片已有后续编辑，无法撤销").into(),
            );
            self.notify(crate::i18n::tr("目标照片已有后续编辑，无法自动批量撤销"));
        }
    }

    pub(super) fn sync_to(&mut self, targets: &[usize], groups: SyncGroups) -> Result<()> {
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let src_photo = self
            .photo()
            .ok_or_else(|| anyhow::anyhow!(crate::i18n::tr("没有选中照片")))?
            .clone();
        let src_is_raw = self.photo_is_raw();
        let mask_mode = self.workspace.sync_mask_mode;
        anyhow::ensure!(
            !targets.is_empty() && groups.any(),
            "{}",
            crate::i18n::tr("请先选择同步目标和调整项")
        );
        for &i in targets {
            anyhow::ensure!(
                i != self.editor.index,
                "{}",
                crate::i18n::tr("同步目标包含源片")
            );
        }
        let summary = groups.summary_labels().join(" · ");
        let toast_prefix = if crate::i18n::is_en() {
            format!("Batch Sync · {summary}")
        } else {
            format!("批量同步 · {summary}")
        };
        let request = BatchRequest {
            source: &src_photo,
            is_raw: src_is_raw,
            groups,
            mask_mode,
            relight_anchor: None,
            history_label: "同步调整",
        };
        self.apply_batch_params(targets, request, &toast_prefix)
    }

    fn relight_cache(&self) -> Option<pm_sdk::BackgroundCacheHandle> {
        self.strip
            .cache
            .clone()
            .or_else(|| self.worker.cache_handle())
    }

    fn apply_batch_params(
        &mut self,
        targets: &[usize],
        request: BatchRequest<'_>,
        toast_prefix: &str,
    ) -> Result<()> {
        let BatchRequest {
            source,
            is_raw,
            groups,
            mask_mode,
            relight_anchor,
            history_label,
        } = request;
        let plan = SyncPlan::new(source, is_raw, groups, mask_mode, history_label)?;
        let sync_relight = groups[SyncGroup::Skin] && source.params.is_relight_active();
        let cache = sync_relight.then(|| self.relight_cache()).flatten();
        let src_anchor = sync_relight.then(|| {
            relight_anchor
                .or_else(|| photo_anchor(cache.as_ref(), source, self.editor.info.as_ref()))
                .unwrap_or_else(RelightFaceAnchor::fallback)
        });
        let mut masks = MaskTotals::default();
        let outcome = self.apply_photo_edits(targets, history_label, |_, photo, info| {
            let anchors = src_anchor
                .and_then(|src| photo_anchor(cache.as_ref(), photo, info).map(|dst| (src, dst)));
            let dst_is_raw = crate::adjust::is_raw_for_edit(photo, info);
            if let Some(report) = plan.stage(photo, dst_is_raw, anchors)? {
                masks.add(report);
            }
            Ok(())
        })?;

        let changed = outcome.changed;
        let suffix = masks.note();
        let detail = if outcome.undo_id.is_some() {
            if crate::i18n::is_en() {
                format!("Updated {changed}/{}{suffix}", targets.len())
            } else {
                format!("已完成 {changed}/{} 张{suffix}", targets.len())
            }
        } else if changed > 0 {
            if crate::i18n::is_en() {
                format!("Updated {changed} photo(s){suffix}")
            } else {
                format!("已完成 {changed} 张{suffix}")
            }
        } else if crate::i18n::is_en() {
            format!(
                "All {} target(s) already match — no changes{suffix}",
                targets.len()
            )
        } else {
            format!("目标 {} 张参数一致，无需更改{suffix}", targets.len())
        };
        if !suffix.is_empty() {
            self.notify(detail.clone());
        }
        self.workspace
            .tasks
            .push_sync(toast_prefix.to_owned(), detail, outcome.undo_id);
        Ok(())
    }
}

/// Capacity depends on each destination. Report the whole batch even when the
/// first photo accepted all masks or had no space left.
#[derive(Default)]
struct MaskTotals {
    synced: usize,
    skipped: usize,
    hybrid: usize,
    dropped: usize,
}

impl MaskTotals {
    fn add(&mut self, report: LocalMaskSyncReport) {
        self.synced += report.syncable_count();
        self.skipped += report.skipped_photo_bound_count();
        self.hybrid += report.stripped_hybrid_slots;
        self.dropped += report.dropped_capacity_slots;
    }

    fn note(self) -> String {
        let Self {
            synced,
            skipped,
            hybrid,
            dropped,
        } = self;
        if skipped == 0 && hybrid == 0 && dropped == 0 {
            return String::new();
        }
        let english = crate::i18n::is_en();
        let mut note = if english {
            format!(" · {synced} dynamic mask(s) synced")
        } else {
            format!(" · 已动态同步 {synced} 个蒙版")
        };
        if hybrid > 0 {
            note += &if english {
                format!(" · Brushes omitted from {hybrid} hybrid mask(s)")
            } else {
                format!(" · 其中 {hybrid} 个混合蒙版已剥离手绘笔触")
            };
        }
        if skipped > 0 {
            note += &if english {
                format!(" · {skipped} photo-bound mask(s) skipped")
            } else {
                format!(" · 跳过 {skipped} 个手绘或单人蒙版")
            };
        }
        if dropped > 0 {
            note += &if english {
                format!(" · No free slot for {dropped} mask(s)")
            } else {
                format!(" · {dropped} 个蒙版因目标槽位已满未追加")
            };
        }
        note
    }
}
