//! Commit applied presets and strength changes, including staged multi-photo edits.
use super::{is_en, tr, tr_str, ActivePreset, Desktop, EditPreset, PresetUiState};
use super::{AdjustParams, CurveBank, PhotoEntry};
use std::{sync::Arc, time::Instant};

/// Every preview, strength change and batch uses the same destination profile policy.
pub(super) fn project_preset(
    preset: &EditPreset,
    target: &PhotoEntry,
    base: (AdjustParams, &CurveBank),
    is_raw: bool,
    strength: f32,
) -> anyhow::Result<(AdjustParams, CurveBank)> {
    let (mut params, curves) = preset.apply_with_strength(base.0, base.1, is_raw, strength)?;
    if target.dcp_profile_path().is_some() && preset.adjustments.contains_key("profileId") {
        params.profile_id = 0.;
    }
    // The interchange format may contain more points than a renderable recipe.
    // Even two valid curves can exceed that limit after their knots are merged.
    // Reject before hover, history, or a named snapshot can observe the result.
    let mut candidate = crate::render::recipe(target);
    candidate.params = params;
    candidate.curves = curves;
    candidate.validate()?;
    Ok((candidate.params, candidate.curves))
}

/// Only the active strength control is relative to a previous audition.
/// A library command modifies the selected groups on each current photo.
pub(super) enum BatchPreset<'a> {
    Current(&'a ActivePreset, f32),
    Library(&'a EditPreset),
}

impl Desktop {
    pub(super) fn apply_studio_preset(
        &mut self,
        ctx: &egui::Context,
        id: String,
        preset: EditPreset,
    ) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        // Always unwind any transient hover preview so history records cleanly from committed state.
        self.restore_hover_preview_if_needed(ctx, true);
        self.commit(None);

        let is_raw = self.photo_is_raw();
        let Some(current) = self.photo() else { return };
        let photo_path = current.path.clone();
        let handle = PresetUiState::handle(ctx);
        let (base_params, base_curves) = {
            let Ok(st) = handle.lock() else { return };
            st.audition_base(&photo_path, &current.params, &current.curves)
        };

        let result = project_preset(&preset, current, (base_params, &base_curves), is_raw, 100.0);
        match result {
            Ok((params, curves)) => {
                let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                photo.params = params;
                photo.curves = curves.clone();

                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                self.editor.gesture = true;
                self.commit(Some(&format!("预设：{}", preset.name)));

                if let Ok(mut st) = handle.lock() {
                    st.active = Some(Arc::new(ActivePreset {
                        photo_path,
                        id,
                        name: preset.name.clone(),
                        preset: preset.clone(),
                        base_params,
                        base_curves,
                        strength: 100.0,
                        applied_params: params,
                        applied_curves: curves,
                    }));
                }
                if self.error.is_none() {
                    let pname = tr_str(&preset.name);
                    self.notify(if is_en() {
                        format!("Applied preset \"{pname}\" · Ctrl+Z to undo")
                    } else {
                        format!("已应用预设「{pname}」· Ctrl+Z 可撤销")
                    });
                }
                ctx.request_repaint();
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to apply preset · {err:#}")
                } else {
                    format!("应用预设失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn update_active_preset_strength(&mut self, ctx: &egui::Context, strength: f32) {
        if self.editor.is_modal_busy() || self.photo().is_none() {
            return;
        }
        let is_raw = self.photo_is_raw();
        let handle = PresetUiState::handle(ctx);
        let snapshot = handle.lock().ok().and_then(|st| st.active.clone());
        let Some(active) = snapshot else { return };
        let Some(current) = self.photo().filter(|p| p.path == active.photo_path) else {
            return;
        };
        match project_preset(
            &active.preset,
            current,
            (active.base_params, &active.base_curves),
            is_raw,
            strength,
        ) {
            Ok((params, curves)) => {
                let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                photo.params = params;
                photo.curves = curves.clone();
                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                self.editor.gesture = true;
                if let Ok(mut st) = handle.lock() {
                    if let Some(cur) = st.active.as_mut() {
                        let cur = Arc::make_mut(cur);
                        cur.strength = strength;
                        cur.applied_params = params;
                        cur.applied_curves = curves;
                    }
                }
                ctx.request_repaint();
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to adjust preset strength · {err:#}")
                } else {
                    format!("调节预设强度失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn revert_active_preset(&mut self, ctx: &egui::Context) {
        if self.editor.is_modal_busy() || self.photo().is_none() {
            return;
        }
        let handle = PresetUiState::handle(ctx);
        let active = handle.lock().ok().and_then(|mut st| st.active.take());
        let Some(active) = active else { return };
        if self.photo().is_none_or(|p| p.path != active.photo_path) {
            return;
        }
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        photo.params = active.base_params;
        photo.curves = active.base_curves.clone();
        self.editor.edit += 1;
        self.editor.changed_at = Some(Instant::now());
        self.editor.gesture = true;
        self.commit(Some(&format!("撤回预设：{}", active.name)));
        let aname = tr_str(&active.name);
        self.notify(if is_en() {
            format!("Reverted preset \"{aname}\" · Ctrl+Z to undo")
        } else {
            format!("已恢复应用「{aname}」前的参数 · Ctrl+Z 可撤销")
        });
        ctx.request_repaint();
    }

    pub(super) fn batch_apply_preset(&mut self, ctx: &egui::Context, choice: BatchPreset<'_>) {
        if self.editor.is_modal_busy() {
            return;
        }
        self.restore_hover_preview_if_needed(ctx, true);
        self.commit(None);
        let targets: Vec<usize> = self.strip.selected.clone();
        if targets.is_empty() {
            self.notify(tr("请先在底部缩略图栏多选目标照片"));
            return;
        }
        let (preset, strength) = match choice {
            BatchPreset::Current(active, strength) => (&active.preset, strength),
            BatchPreset::Library(preset) => (preset, 100.0),
        };
        let active_index = self.editor.index;
        let label = format!("批量预设：{}", preset.name);
        let outcome = match self.apply_photo_edits(&targets, &label, |index, photo, info| {
            let is_raw = crate::adjust::is_raw_for_edit(photo, info);
            let baseline = match choice {
                BatchPreset::Current(active, _)
                    if index == active_index
                        && active.matches(&photo.path, &photo.params, &photo.curves) =>
                {
                    (active.base_params, &active.base_curves)
                }
                _ => (photo.params, &photo.curves),
            };
            (photo.params, photo.curves) =
                project_preset(preset, photo, baseline, is_raw, strength)?;
            Ok(())
        }) {
            Ok(outcome) => outcome,
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Batch apply preset failed · {err:#}")
                } else {
                    format!("批量应用预设失败 · {err:#}")
                });
                return;
            }
        };
        // A successful change from the library must not leave the previous
        // strength slider pointing at a pre-batch snapshot.
        if outcome.active_updated && matches!(choice, BatchPreset::Library(_)) {
            if let Ok(mut state) = PresetUiState::handle(ctx).lock() {
                state.active = None;
            }
        }
        let updated = outcome.changed;
        let pname = tr_str(&preset.name);
        let summary = if is_en() {
            format!(
                "Applied \"{pname}\" ({strength:.0}%) to {updated} / {} selected photo(s)",
                targets.len()
            )
        } else {
            format!(
                "已将预设「{pname}」({strength:.0}%) 应用到 {updated} / {} 张已选照片",
                targets.len()
            )
        };
        if outcome.undo_id.is_some() {
            self.workspace
                .tasks
                .push_sync(pname.into_owned(), summary.clone(), outcome.undo_id);
        }
        self.notify(summary);
        ctx.request_repaint();
    }
}
