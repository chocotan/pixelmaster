//! Per-photo UI state. Document edits live in PhotoEntry, GPU state in pm_sdk::Session.
use super::*;
use crate::composition::Composition;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Adjustment {
    #[default]
    Global,
    Local,
}

/// Only one tool can own canvas gestures. The underlying adjustment tab survives switching photos.
#[derive(Default)]
pub(super) enum Activity {
    #[default]
    Adjust,
    Manual {
        tool: Tool,
        before: serde_json::Value,
    },
    Compose(Box<Composition>),
    AiRemove {
        before: serde_json::Value,
    },
}

impl Activity {
    pub(super) fn is_adjust(&self) -> bool {
        matches!(self, Self::Adjust)
    }

    pub(super) fn is_composing(&self) -> bool {
        matches!(self, Self::Compose(_))
    }

    pub(super) fn is_ai_removing(&self) -> bool {
        matches!(self, Self::AiRemove { .. })
    }

    pub(super) fn manual(&self) -> Option<Tool> {
        match self {
            Self::Manual { tool, .. } => Some(*tool),
            _ => None,
        }
    }
}

#[derive(Default, PartialEq)]
pub(super) struct OverlayFingerprint {
    pub(super) analysis: u64,
    pub(super) crop: pm_engine::crop::CropSettings,
    pub(super) distortion: f32,
    pub(super) keystone_h: f32,
    pub(super) keystone_v: f32,
    pub(super) lens_profile_mode_bits: u32,
    pub(super) lens_distortion_amount_bits: u32,
    pub(super) lens_auto_crop_bits: u32,
    pub(super) lens_profile_override: Option<String>,
    pub(super) dense: Vec<f32>,
    pub(super) local_masks: serde_json::Value,
    pub(super) liquify: serde_json::Value,
    pub(super) dcp_profile_path: Option<String>,
    pub(super) profile_amount_bits: u32,
    pub(super) ai_denoise_amount_bits: u32,
}

impl OverlayFingerprint {
    pub(super) fn from_photo(analysis: u64, photo: &PhotoEntry) -> Self {
        Self {
            analysis,
            crop: photo.params.crop,
            distortion: photo.params.distortion,
            keystone_h: photo.params.keystone_h,
            keystone_v: photo.params.keystone_v,
            lens_profile_mode_bits: photo.params.lens_profile_mode.to_bits(),
            lens_distortion_amount_bits: photo.params.lens_distortion_amount.to_bits(),
            lens_auto_crop_bits: photo.params.lens_auto_crop.to_bits(),
            lens_profile_override: photo.lens_profile_override().map(str::to_owned),
            dense: pm_sdk::Session::mask_warp_signature(&photo.params),
            local_masks: photo.local_masks.clone(),
            liquify: photo.tool_state["manualLiquify"].clone(),
            dcp_profile_path: photo.dcp_profile_path().map(str::to_owned),
            profile_amount_bits: photo.params.profile_amount.to_bits(),
            ai_denoise_amount_bits: photo.params.ai_denoise_amount.to_bits(),
        }
    }
}

#[derive(Default)]
pub(super) struct PhotoSession {
    pub(super) index: usize,
    pub(super) source: u64,
    pub(super) edit: u64,
    pub(super) adjustment: Adjustment,
    pub(super) canvas: Canvas,
    pub(super) activity: Activity,
    pub(super) info: Option<LoadedPhotoInfo>,
    pub(super) masks: Masks,
    pub(super) beauty: Option<crate::beauty::Panel>,
    pub(super) beauty_edit: Option<&'static str>,
    pub(super) analysis_rev: u64,
    pub(super) pending_frame_analysis: Option<render::InstalledAnalysis>,
    pub(super) overlay_rev: u64,
    pub(super) overlay_edit: u64,
    pub(super) overlay_fingerprint: Option<OverlayFingerprint>,
    pub(super) overlay_cache:
        std::collections::HashMap<crate::masks::OverlayTarget, Option<egui::TextureHandle>>,
    pub(super) overlay_requested: Option<render::OverlayKey>,
    pub(super) overlay_shown: Option<crate::masks::OverlayTarget>,
    pub(super) picking_color: bool,
    pub(super) color_sample: Option<crate::adjust::PendingColorSample>,
    pub(super) depth_sample: Option<(u64, mpsc::Receiver<Result<f32>>)>,
    pub(super) tools: Tools,
    pub(super) ai_remove: crate::ai_remove::AiRemove,
    pub(super) liquify_base_requested: Option<crate::display::LiquifyBaseKey>,
    pub(super) liquify_commit_until_edit: Option<u64>,
    pub(super) liquify_fp_cache: Option<(u64, u64, u64)>,
    pub(super) requested: Option<Target>,
    pub(super) requested_seq: u64,
    pub(super) requested_topology: u64,
    pub(super) requested_at: Option<Instant>,
    pub(super) requested_cancelled: bool,
    pub(super) ai_preview_pending: bool,
    pub(super) last_open_edge: Option<u32>,
    pub(super) last_switch_at: Option<Instant>,
    pub(super) rapid_switch: bool,
    pub(super) cached_mask_doc: Option<(u64, std::sync::Arc<pm_render_contract::CustomMaskDocument>)>,
    pub(super) failed: Option<Target>,
    pub(super) restore_tools: bool,
    pub(super) sync_tools: bool,
    pub(super) tool_pending: bool,
    pub(super) tool_pending_needs_sync: bool,
    pub(super) local_opened: Option<Instant>,
    pub(super) local_first_frame: bool,
    pub(super) committed: Option<EditorSnapshot>,
    pub(super) gesture: bool,
    pub(super) sdk_ms: f64,
    pub(super) last_e2e_ms: f64,
    pub(super) before: bool,
    pub(super) before_key: bool,
    pub(super) changed_at: Option<Instant>,
    pub(super) history_hover: Option<(u64, std::sync::Arc<EditorSnapshot>)>,
    pub(super) history_snapshot_name: String,
}

impl PhotoSession {
    pub(super) fn empty(source: u64) -> Self {
        Self {
            source,
            ..Self::default()
        }
    }

    pub(super) fn is_modal_busy(&self) -> bool {
        self.tool_pending || self.is_visual_modal_busy()
    }

    // Committing a brush stroke locks conflicting edits without changing the panel.
    pub(super) fn is_visual_modal_busy(&self) -> bool {
        self.ai_remove.is_heavy_busy()
            || matches!(&self.activity, Activity::Compose(draft) if draft.busy())
    }

    fn change_source(&mut self, index: usize, photo: Option<&PhotoEntry>) {
        self.ai_remove.reset_photo();
        let ai_remove = std::mem::take(&mut self.ai_remove);
        self.tools.reset_photo();
        let tools = std::mem::take(&mut self.tools);
        let prev_edge = self.last_open_edge;
        let keep_view = self.canvas.keep_view_on_switch;
        let kept_view = self.canvas.capture_kept_view();
        let rapid_switch = self
            .last_switch_at
            .is_some_and(|t| t.elapsed() < Duration::from_millis(140));
        *self = Self {
            index,
            adjustment: self.adjustment,
            committed: photo.map(PhotoEntry::editor_snapshot),
            sync_tools: true,
            tools,
            ai_remove,
            last_open_edge: prev_edge,
            last_switch_at: Some(Instant::now()),
            rapid_switch,
            ..Self::empty(self.source + 1)
        };
        self.canvas.install_kept_view(keep_view, kept_view);
    }

    pub(super) fn cached_mask_doc(
        &mut self,
        photo: &PhotoEntry,
    ) -> Option<std::sync::Arc<pm_render_contract::CustomMaskDocument>> {
        if let Some((edit, doc)) = &self.cached_mask_doc {
            if *edit == self.edit {
                return Some(std::sync::Arc::clone(doc));
            }
        }
        let doc = crate::masks::document(photo).ok()?;
        let arc = std::sync::Arc::new(doc);
        self.cached_mask_doc = Some((self.edit, std::sync::Arc::clone(&arc)));
        Some(arc)
    }

    pub(super) fn desired_overlay(&self) -> Option<crate::masks::OverlayTarget> {
        if self.adjustment == Adjustment::Local
            && matches!(self.activity, Activity::Adjust)
            && !self.before
            && !self.canvas.original
        {
            self.masks.overlay_slot()
        } else {
            None
        }
    }

    pub(super) fn sync_overlay_revision(&mut self, photo: &PhotoEntry) {
        if self.overlay_fingerprint.is_some() && self.overlay_edit == self.edit {
            return;
        }
        self.overlay_edit = self.edit;
        let next = OverlayFingerprint::from_photo(self.analysis_rev, photo);
        let geometry_changed = self.overlay_fingerprint.as_ref().is_none_or(|old| {
            old.analysis != next.analysis
                || old.crop != next.crop
                || old.dense != next.dense
                || old.distortion != next.distortion
                || old.keystone_h != next.keystone_h
                || old.keystone_v != next.keystone_v
                || old.lens_profile_mode_bits != next.lens_profile_mode_bits
                || old.lens_distortion_amount_bits != next.lens_distortion_amount_bits
                || old.lens_auto_crop_bits != next.lens_auto_crop_bits
                || old.lens_profile_override != next.lens_profile_override
                || old.liquify != next.liquify
        });
        if geometry_changed {
            self.masks.invalidate_projection();
        }
        if self.overlay_fingerprint.as_ref() != Some(&next) {
            self.overlay_rev += 1;
            if let Some(old) = self.overlay_fingerprint.as_ref().filter(|old| {
                !geometry_changed
                    && old.dcp_profile_path == next.dcp_profile_path
                    && old.profile_amount_bits == next.profile_amount_bits
                    && old.ai_denoise_amount_bits == next.ai_denoise_amount_bits
            }) {
                // A stroke changes just one custom layer. Keep the last good red
                // overlay visible until its successor arrives, even during a drag.
                self.overlay_cache.retain(|slot, _| match *slot {
                    crate::masks::OverlayTarget::Semantic { .. } => true,
                    crate::masks::OverlayTarget::Custom(i) => {
                        let key = pm_engine::project::record_key(
                            pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS + i as usize,
                        );
                        old.local_masks.get(&key) == next.local_masks.get(&key)
                    }
                });
            } else {
                self.overlay_cache.clear();
                self.overlay_requested = None;
                self.overlay_shown = None;
                self.canvas.set_overlay(None);
            }
        }
        self.overlay_fingerprint = Some(next);
    }

    pub(super) fn liquify_base_fingerprint(&mut self, photo: &PhotoEntry) -> u64 {
        if let Some((edit, analysis, fp)) = self.liquify_fp_cache {
            if edit == self.edit && analysis == self.analysis_rev {
                return fp;
            }
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.analysis_rev.hash(&mut h);
        if let Ok(bytes) = serde_json::to_vec(&photo.params) {
            bytes.hash(&mut h);
        }
        if let Ok(bytes) = serde_json::to_vec(&photo.curves) {
            bytes.hash(&mut h);
        }
        if let Ok(bytes) = serde_json::to_vec(&photo.local_curves) {
            bytes.hash(&mut h);
        }
        if let Ok(bytes) = serde_json::to_vec(&photo.local_masks) {
            bytes.hash(&mut h);
        }
        photo
            .tool_state
            .get(crate::tools::REPAIR_KEY)
            .and_then(|v| v.as_str())
            .hash(&mut h);
        photo.dcp_profile_path().hash(&mut h);
        photo.global_lut_path().hash(&mut h);
        photo.color_match_ref_path().hash(&mut h);
        photo.lens_profile_override().hash(&mut h);
        let fp = h.finish();
        self.liquify_fp_cache = Some((self.edit, self.analysis_rev, fp));
        fp
    }

    pub(super) fn sync_pending_live(&mut self) {
        self.masks.reconcile_pending_live(
            self.source,
            self.canvas.displayed,
            self.overlay_shown,
            &self.overlay_cache,
            self.overlay_requested,
            self.overlay_rev,
        );
    }

    pub(super) fn target(&self) -> Target {
        self.canvas.target(
            self.source,
            self.edit,
            self.gesture || self.canvas.view_moving(),
            self.before,
            self.tools.comparing,
        )
    }

    pub(super) fn preview_photo<'a>(
        &self,
        photo: &'a PhotoEntry,
    ) -> std::borrow::Cow<'a, PhotoEntry> {
        if let Some((_, snap)) = &self.history_hover {
            let mut copy = photo.clone();
            copy.restore_snapshot(snap);
            std::borrow::Cow::Owned(copy)
        } else {
            std::borrow::Cow::Borrowed(photo)
        }
    }
}

impl Desktop {
    pub(super) fn select(&mut self, index: usize) {
        if !self.finish_exclusive_activity(true) {
            return;
        }
        self.commit(None);
        let Some(doc) = &mut self.doc else {
            return;
        };
        let photo = doc.project.photos.get(index);
        if let Some(photo) = photo {
            let name = photo
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            crate::trace::ui_trigger("photo_select", name, format!("index={index}"));
        }
        doc.project.current = if photo.is_some() { index as i32 } else { -1 };
        let proxy_path = photo.map(|p| p.path.clone());
        self.editor.change_source(index, photo);
        self.workspace.preparation.set_active(index);
        self.display.clear_live_liquify();
        self.worker.select_source(self.editor.source);
        self.presented = None;
        self.strip.reveal = true;
        if let Some(path) = proxy_path {
            if let Some(thumb) = self.strip.cached_thumbnail_texture(&path) {
                self.editor.canvas.seed_proxy_texture(self.editor.source, thumb);
            }
            self.worker.request_fast_preview(self.editor.source, path);
        }
        if photo.is_none() {
            self.strip.selected.clear();
            self.workspace.presets = None;
            self.workspace.preset_name = None;
            self.workspace.delete_preset = None;
            self.workspace.sync = None;
        } else if !self.strip.selected.contains(&index) {
            self.strip.selected = vec![index];
        }
        self.error = None;
    }

    pub(super) fn commit(&mut self, label: Option<&str>) {
        let editor = &mut self.editor;
        if !std::mem::take(&mut editor.gesture) {
            return;
        }
        let Some(photo) = self
            .doc
            .as_mut()
            .and_then(|d| d.project.photos.get_mut(editor.index))
        else {
            return;
        };
        let beauty_label = editor
            .beauty_edit
            .take()
            .map(|name| format!("人像美颜 · {name}"));
        let label = label.or(beauty_label.as_deref());
        let current = photo.editor_snapshot();
        let Some(previous) = editor.committed.replace(current.clone()) else {
            return;
        };
        match photo.history.record(previous.clone(), current, label) {
            Ok(true) => {
                if let Some(label) = beauty_label.filter(|_| self.display.trace) {
                    eprintln!(
                        "[beauty] source={} edit={} commit={label}",
                        editor.source, editor.edit
                    );
                }
                self.modified += 1;
                self.notice.clear();
            }
            Ok(false) => (),
            Err(err) => {
                // 回滚 photo 与 committed 快照，防止历史游标与当前状态失步导致工程无法保存。
                photo.restore_snapshot(&previous);
                editor.masks.restore_edit_state(photo);
                editor.committed = Some(previous);
                editor.edit += 1;
                self.error = Some(if crate::i18n::is_en() {
                    format!("Failed to record history; edit reverted · {err}")
                } else {
                    format!("无法写入历史，已回滚本次修改 · {err}")
                });
            }
        }
    }

    pub(super) fn history(&mut self, action: HistoryAction) {
        crate::trace::ui_trigger("history", format!("{action:?}"), "");
        if self.tool_in_progress() || self.editor.masks.dragging() {
            self.notify(crate::i18n::tr("请先完成当前工具操作再更改历史记录"));
            return;
        }
        if matches!(action, HistoryAction::Jump(_) | HistoryAction::Clear)
            && !self.finish_exclusive_activity(true)
        {
            return;
        }
        if self.editor.activity.is_composing() {
            self.crop_history(action);
            return;
        }
        if self.editor.activity.is_ai_removing() {
            match action {
                HistoryAction::Undo if self.editor.ai_remove.has_selection() => {
                    if self.editor.ai_remove.queue_mask_undo() {
                        self.dismiss_tool_exit();
                        return;
                    }
                    self.finish_exclusive_activity(true);
                    return;
                }
                HistoryAction::Redo => {
                    if self.editor.ai_remove.queue_mask_redo() {
                        self.dismiss_tool_exit();
                        return;
                    }
                    if self.editor.ai_remove.has_selection() {
                        self.finish_exclusive_activity(true);
                        return;
                    }
                }
                _ if self.editor.ai_remove.has_selection() => {
                    self.finish_exclusive_activity(true);
                    return;
                }
                _ => (),
            }
        }
        self.dismiss_tool_exit();
        self.commit(None);
        self.editor.history_hover = None;
        let Some(photo) = self
            .doc
            .as_mut()
            .and_then(|d| d.project.photos.get_mut(self.editor.index))
        else {
            return;
        };
        if let Some(snapshot) = photo.apply_history(action) {
            if self
                .editor
                .committed
                .as_ref()
                .is_some_and(|old| old.params.crop != snapshot.params.crop)
            {
                self.editor.canvas.fit();
            }
            if self.editor.activity.is_ai_removing() {
                self.editor.ai_remove.clear_selection();
                self.worker.reset_ai_remove_photo();
            }
            self.editor.masks.restore_edit_state(photo);
            self.editor.committed = Some(snapshot);
            self.editor.liquify_commit_until_edit = None;
            self.editor.edit += 1;
            self.editor.restore_tools = true;
            self.editor.sync_tools = true;
            self.editor.canvas.original = false;
            self.modified += 1;
            self.notice.clear();
            self.error = None;
        }
    }
}
