//! Unified Pro Preset Studio UI: Color Grading + Portrait Beauty presets, hover live preview,
//! continuous strength (0-150%), modular save checkboxes, favorites, search, import/export,
//! rename/update, and multi-photo batch apply.
use super::{workspace::InspectorTab, Desktop, PhotoEntry};
use crate::{
    i18n::{is_en, tr, tr_str},
    icons,
    layout::{INSET, INSPECTOR_CONTENT},
    library::widgets::{truncate, Palette},
    style,
    widgets::{at, button_with_id, editing_text, line, Look},
};
use anyhow::{ensure, Result};
use egui::{pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, FontId, Id, Key, Rect, Sense, Stroke, StrokeKind, Ui};
use pm_engine::{
    presets::{self, BuiltinPreset, EditPreset, PresetGroups},
    project::CurveBank,
    AdjustParams,
};
use rfd::FileDialog;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

const STATE_ID: &str = "pm-preset-ui-state";
const SAVE_NAME_INPUT_ID: &str = "pm-save-preset-name-input";
const RENAME_NAME_INPUT_ID: &str = "pm-rename-preset-name-input";
const SEARCH_INPUT_ID: &str = "pm-preset-search-input";

const QUICK_CATEGORIES: [&str; 6] = [
    "人像调色",
    "人像美颜",
    "商业全能",
    "胶片氛围",
    "黑白影调",
    "自定义",
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum FilterTab {
    #[default]
    All,
    Color,
    Beauty,
    Builtin,
    Favorites,
}

impl FilterTab {
    const ALL: [Self; 5] = [
        Self::All,
        Self::Color,
        Self::Beauty,
        Self::Builtin,
        Self::Favorites,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::All => "全部",
            Self::Color => "调色",
            Self::Beauty => "美颜",
            Self::Builtin => "内置",
            Self::Favorites => "收藏",
        }
    }
}

#[derive(Clone)]
struct ActivePreset {
    photo_path: PathBuf,
    id: String,
    name: String,
    preset: EditPreset,
    base_params: AdjustParams,
    base_curves: CurveBank,
    strength: f32,
    applied_params_json: Option<serde_json::Value>,
    applied_curves: CurveBank,
}

#[derive(Clone)]
struct HoverPreview {
    source: u64,
    photo_path: PathBuf,
    hovered_id: String,
    saved_params: AdjustParams,
    saved_curves: CurveBank,
    seen_this_frame: bool,
}

#[derive(Clone)]
struct SaveModalState {
    initialized: bool,
    groups: PresetGroups,
    category: String,
    focus_requested: bool,
}

impl Default for SaveModalState {
    fn default() -> Self {
        Self {
            initialized: false,
            groups: PresetGroups::DEFAULT_COLOR,
            category: "自定义".into(),
            focus_requested: false,
        }
    }
}

#[derive(Clone)]
struct RenameModalState {
    path: PathBuf,
    original: EditPreset,
    name: String,
    category: String,
    focus_requested: bool,
}

struct PresetUiState {
    filter: FilterTab,
    query: String,
    skipped_corrupt: usize,
    active: Option<ActivePreset>,
    hover: Option<HoverPreview>,
    cached_cur_json: Option<(PathBuf, u64, Option<serde_json::Value>)>,
    save_modal: SaveModalState,
    rename_modal: Option<RenameModalState>,
    builtin_favorites: Option<BTreeSet<String>>,
}

impl Default for PresetUiState {
    fn default() -> Self {
        Self {
            filter: FilterTab::All,
            query: String::new(),
            skipped_corrupt: 0,
            active: None,
            hover: None,
            cached_cur_json: None,
            save_modal: SaveModalState::default(),
            rename_modal: None,
            builtin_favorites: None,
        }
    }
}

impl PresetUiState {
    fn handle(ctx: &egui::Context) -> Arc<Mutex<Self>> {
        ctx.data_mut(|d| {
            d.get_temp_mut_or_insert_with(Id::new(STATE_ID), || Arc::new(Mutex::new(Self::default())))
                .clone()
        })
    }

    fn ensure_builtin_favorites(&mut self) -> &mut BTreeSet<String> {
        self.builtin_favorites
            .get_or_insert_with(load_builtin_favorites)
    }
}

fn builtin_favorites_path() -> PathBuf {
    presets::directory().join(".builtin-favorites.json")
}

fn load_builtin_favorites() -> BTreeSet<String> {
    fs::read(builtin_favorites_path())
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save_builtin_favorites(set: &BTreeSet<String>) {
    let path = builtin_favorites_path();
    let Some(parent) = path.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(set) {
        let tmp = parent.join(format!(".builtin-favorites-{}.tmp", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}

#[derive(Clone)]
enum PresetEntry {
    Builtin(&'static BuiltinPreset),
    User { path: PathBuf, preset: EditPreset },
}

impl PresetEntry {
    fn id(&self) -> String {
        match self {
            Self::Builtin(b) => b.id.to_owned(),
            Self::User { path, .. } => format!("user:{}", path.display()),
        }
    }

    fn preset(&self) -> &EditPreset {
        match self {
            Self::Builtin(b) => &b.preset,
            Self::User { preset, .. } => preset,
        }
    }

    fn is_builtin(&self) -> bool {
        matches!(self, Self::Builtin(_))
    }

    fn summary(&self) -> String {
        match self {
            Self::Builtin(b) => tr(b.summary).to_owned(),
            Self::User { preset, .. } => tr_str(&preset.scope_summary()).into_owned(),
        }
    }

    fn category_label(&self) -> String {
        match self {
            Self::Builtin(b) => tr_str(b.group).into_owned(),
            Self::User { preset, .. } => preset
                .category
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|c| {
                    if is_en() {
                        format!("My Presets · {}", tr_str(c))
                    } else {
                        format!("我的 · {c}")
                    }
                })
                .unwrap_or_else(|| tr("我的预设").into()),
        }
    }

    fn is_favorite(&self, builtin_favs: &BTreeSet<String>) -> bool {
        match self {
            Self::Builtin(b) => builtin_favs.contains(b.id),
            Self::User { preset, .. } => preset.favorite,
        }
    }
}

enum CardAction {
    Apply {
        id: String,
        preset: EditPreset,
    },
    BatchApply {
        preset: EditPreset,
    },
    ToggleFavorite(PresetEntry),
    UpdateWithCurrent(PathBuf, EditPreset),
    Rename(PathBuf, EditPreset),
    DuplicateBuiltin(&'static BuiltinPreset),
    Export(EditPreset),
    Delete(PathBuf),
}

impl Desktop {
    pub(super) fn reload_presets(&mut self) {
        self.workspace.delete_preset = None;
        self.workspace.presets = None;
        if self.photo().is_none() {
            return;
        }
        match presets::list_with_diagnostics() {
            Ok((list, _skipped)) => self.workspace.presets = Some(list),
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to load presets · {err:#}")
                } else {
                    format!("读取预设失败 · {err:#}")
                });
            }
        }
    }

    fn reload_presets_with_ctx(&mut self, ctx: &egui::Context) {
        self.workspace.delete_preset = None;
        self.workspace.presets = None;
        if self.photo().is_none() {
            return;
        }
        let handle = PresetUiState::handle(ctx);
        match presets::list_with_diagnostics() {
            Ok((list, skipped)) => {
                self.workspace.presets = Some(list);
                if let Ok(mut st) = handle.lock() {
                    st.skipped_corrupt = skipped;
                }
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to load presets · {err:#}")
                } else {
                    format!("读取预设失败 · {err:#}")
                });
            }
        }
    }

    fn photo_is_raw(&self) -> bool {
        self.editor
            .info
            .as_ref()
            .map(|i| i.is_raw)
            .unwrap_or_else(|| {
                self.photo().is_some_and(|p| {
                    pm_engine::source_decoder_route(&p.path) == "libraw"
                })
            })
    }

    fn restore_hover_preview_if_needed(&mut self, ctx: &egui::Context, force: bool) {
        let handle = PresetUiState::handle(ctx);
        let to_restore = {
            let Ok(mut st) = handle.lock() else { return };
            let should_restore = st.hover.as_ref().is_some_and(|h| {
                force
                    || !h.seen_this_frame
                    || self.workspace.inspector != InspectorTab::Presets
                    || self.workspace.folded
                    || self.dialog_open()
                    || self.editor.source != h.source
                    || self.photo().is_none_or(|p| p.path != h.photo_path)
            });
            if should_restore {
                st.hover.take()
            } else {
                if let Some(h) = st.hover.as_mut() {
                    h.seen_this_frame = false;
                }
                None
            }
        };
        if let Some(snap) = to_restore {
            self.workspace.hover_preview_active = false;
            if let Some(doc) = self.doc.as_mut() {
                if let Some(photo) = doc.project.photos.get_mut(self.editor.index) {
                    if photo.path == snap.photo_path {
                        photo.params = snap.saved_params;
                        photo.curves = snap.saved_curves;
                        self.editor.edit += 1;
                        self.editor.changed_at = Some(Instant::now());
                        ctx.request_repaint();
                    }
                }
            }
        }
    }

    fn preview_preset_hover(&mut self, ctx: &egui::Context, id: &str, preset: &EditPreset) {
        if self.dialog_open()
            || self.editor.is_modal_busy()
            || self.editor.gesture
            || !self.editor.activity.is_adjust()
            || ctx.input(|i| i.pointer.primary_down())
            || ctx.memory(|m| m.top_modal_layer().is_some() || m.any_popup_open())
        {
            return;
        }
        let is_raw = self.photo_is_raw();
        let Some(photo) = self.photo() else { return };
        let photo_path = photo.path.clone();
        let current_params = photo.params;
        let current_curves = photo.curves.clone();

        let handle = PresetUiState::handle(ctx);
        let (base_params, base_curves, needs_apply) = {
            let Ok(mut st) = handle.lock() else { return };
            if let Some(h) = st.hover.as_mut() {
                if h.source == self.editor.source && h.photo_path == photo_path {
                    h.seen_this_frame = true;
                    let changed = h.hovered_id != id;
                    if changed {
                        h.hovered_id = id.to_owned();
                    }
                    (h.saved_params, h.saved_curves.clone(), changed)
                } else {
                    *h = HoverPreview {
                        source: self.editor.source,
                        photo_path: photo_path.clone(),
                        hovered_id: id.to_owned(),
                        saved_params: current_params,
                        saved_curves: current_curves.clone(),
                        seen_this_frame: true,
                    };
                    (current_params, current_curves, true)
                }
            } else {
                st.hover = Some(HoverPreview {
                    source: self.editor.source,
                    photo_path: photo_path.clone(),
                    hovered_id: id.to_owned(),
                    saved_params: current_params,
                    saved_curves: current_curves.clone(),
                    seen_this_frame: true,
                });
                (current_params, current_curves, true)
            }
        };
        if !needs_apply {
            return;
        }
        self.workspace.hover_preview_active = true;
        if let Ok((params, curves)) = preset.apply_with_strength(base_params, &base_curves, is_raw, 100.0) {
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|d| d.project.photos.get_mut(self.editor.index))
            {
                photo.params = params;
                photo.curves = curves;
                if photo.dcp_profile_path().is_some() && preset.adjustments.contains_key("profileId") {
                    photo.params.profile_id = 0.;
                }
                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                ctx.request_repaint();
            }
        }
    }

    fn apply_studio_preset(&mut self, ctx: &egui::Context, id: String, preset: EditPreset) {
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
        let photo_path = self.photo().unwrap().path.clone();
        let handle = PresetUiState::handle(ctx);

        // If auditioning presets consecutively without manual edits in between, keep the original
        // pre-audition baseline so switching from Preset A -> Preset B replaces cleanly instead of stacking.
        let (base_params, base_curves) = {
            let current = self.photo().unwrap();
            let reuse_baseline = handle.lock().ok().and_then(|st| {
                let active = st.active.as_ref()?;
                if active.photo_path != photo_path {
                    return None;
                }
                let cur_json = serde_json::to_value(current.params).ok()?;
                if active.applied_params_json.as_ref() == Some(&cur_json)
                    && active.applied_curves == current.curves
                {
                    Some((active.base_params, active.base_curves.clone()))
                } else {
                    None
                }
            });
            reuse_baseline.unwrap_or_else(|| (current.params, current.curves.clone()))
        };

        let result = preset.apply_with_strength(base_params, &base_curves, is_raw, 100.0);
        match result {
            Ok((mut params, curves)) => {
                let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                if photo.dcp_profile_path().is_some() && preset.adjustments.contains_key("profileId") {
                    params.profile_id = 0.;
                }
                photo.params = params;
                photo.curves = curves.clone();
                let applied_json = serde_json::to_value(photo.params).ok();

                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                self.editor.gesture = true;
                self.commit(Some(&format!("预设：{}", preset.name)));

                if let Ok(mut st) = handle.lock() {
                    st.active = Some(ActivePreset {
                        photo_path,
                        id,
                        name: preset.name.clone(),
                        preset: preset.clone(),
                        base_params,
                        base_curves,
                        strength: 100.0,
                        applied_params_json: applied_json,
                        applied_curves: curves,
                    });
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

    fn update_active_preset_strength(&mut self, ctx: &egui::Context, strength: f32) {
        if self.editor.is_modal_busy() || self.photo().is_none() {
            return;
        }
        let is_raw = self.photo_is_raw();
        let handle = PresetUiState::handle(ctx);
        let snapshot = handle.lock().ok().and_then(|st| st.active.clone());
        let Some(active) = snapshot else { return };
        if self.photo().is_none_or(|p| p.path != active.photo_path) {
            return;
        }
        match active.preset.apply_with_strength(
            active.base_params,
            &active.base_curves,
            is_raw,
            strength,
        ) {
            Ok((mut params, curves)) => {
                let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                if photo.dcp_profile_path().is_some()
                    && active.preset.adjustments.contains_key("profileId")
                {
                    params.profile_id = 0.;
                }
                photo.params = params;
                photo.curves = curves.clone();
                let applied_json = serde_json::to_value(photo.params).ok();
                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                self.editor.gesture = true;
                if let Ok(mut st) = handle.lock() {
                    if let Some(cur) = st.active.as_mut() {
                        cur.strength = strength;
                        cur.applied_params_json = applied_json;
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

    fn revert_active_preset(&mut self, ctx: &egui::Context) {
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
        photo.curves = active.base_curves;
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

    fn batch_apply_preset(&mut self, ctx: &egui::Context, preset: &EditPreset, strength: f32) {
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
        let Some(doc) = self.doc.as_mut() else { return };
        let mut staged = Vec::new();
        for &idx in &targets {
            let Some(orig) = doc.project.photos.get(idx) else {
                continue;
            };
            let mut photo = orig.clone();
            let before = photo.editor_snapshot();
            let is_raw = pm_engine::source_decoder_route(&photo.path) == "libraw";
            let (mut params, curves) = match preset.apply_with_strength(
                photo.params,
                &photo.curves,
                is_raw,
                strength,
            ) {
                Ok(v) => v,
                Err(err) => {
                    self.error = Some(if is_en() {
                        format!("Batch apply preset failed · {err:#}")
                    } else {
                        format!("批量应用预设失败 · {err:#}")
                    });
                    return;
                }
            };
            if photo.dcp_profile_path().is_some() && preset.adjustments.contains_key("profileId") {
                params.profile_id = 0.;
            }
            photo.params = params;
            photo.curves = curves;
            let after = photo.editor_snapshot();
            match photo
                .history
                .record(before, after, Some(&format!("批量预设：{}", preset.name)))
            {
                Ok(true) => staged.push((idx, photo)),
                Ok(false) => {}
                Err(err) => {
                    self.error = Some(if is_en() {
                        format!("Failed to record batch history · {err:#}")
                    } else {
                        format!("写入批量历史失败 · {err:#}")
                    });
                    return;
                }
            }
        }
        let updated = staged.len();
        let active_touched = staged.iter().any(|(i, _)| *i == self.editor.index);
        for (idx, photo) in staged {
            doc.project.photos[idx] = photo;
        }
        if active_touched {
            if let Some(photo) = doc.project.photos.get(self.editor.index) {
                self.editor.committed = Some(photo.editor_snapshot());
                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
            }
        }
        self.modified += updated as u64;
        let pname = tr_str(&preset.name);
        self.notify(if is_en() {
            format!(
                "Applied \"{pname}\" ({strength:.0}%) to {updated} / {} selected photo(s)",
                targets.len()
            )
        } else {
            format!(
                "已将预设「{pname}」({strength:.0}%) 应用到 {updated} / {} 张已选照片",
                targets.len()
            )
        });
        ctx.request_repaint();
    }

    pub(super) fn save_preset(&mut self, ctx: &egui::Context, p: Palette) {
        let Some(mut name) = self.workspace.preset_name.take() else {
            let handle = PresetUiState::handle(ctx);
            if let Ok(mut st) = handle.lock() {
                st.save_modal.initialized = false;
            }
            return;
        };
        let Some(photo) = self.photo().cloned() else {
            return;
        };
        let is_raw = self.photo_is_raw();
        let modified_groups = PresetGroups::modified_on(&photo.params, &photo.curves, is_raw);

        let handle = PresetUiState::handle(ctx);
        let mut modal_state = handle
            .lock()
            .map(|mut st| {
                if !st.save_modal.initialized {
                    // Context-aware default checked groups based on active inspector tab & modified state.
                    let default_groups = match self.workspace.inspector {
                        InspectorTab::Beauty => {
                            let b_mod = PresetGroups::ALL_BEAUTY;
                            let only_mod = if modified_groups.has_beauty() {
                                intersect(modified_groups, b_mod)
                            } else {
                                PresetGroups::ALL_BEAUTY
                            };
                            only_mod
                        }
                        InspectorTab::Adjust => {
                            let c_mod = intersect(modified_groups, PresetGroups::DEFAULT_COLOR);
                            if !c_mod.is_empty() {
                                c_mod
                            } else {
                                PresetGroups::DEFAULT_COLOR
                            }
                        }
                        _ => {
                            let all_mod = intersect(modified_groups, PresetGroups::ALL_SAFE);
                            if !all_mod.is_empty() {
                                all_mod
                            } else {
                                PresetGroups::DEFAULT_COLOR
                            }
                        }
                    };
                    let default_category = if default_groups.has_beauty() && default_groups.has_color() {
                        "商业全能"
                    } else if default_groups.has_beauty() {
                        "人像美颜"
                    } else {
                        "人像调色"
                    };
                    st.save_modal = SaveModalState {
                        initialized: true,
                        groups: default_groups,
                        category: default_category.into(),
                        focus_requested: false,
                    };
                }
                st.save_modal.clone()
            })
            .unwrap_or_default();

        // Find any existing user preset with identical trimmed name for duplicate guard.
        let trimmed = name.trim().to_owned();
        let existing_same_name = self.workspace.presets.as_ref().and_then(|list| {
            list.iter()
                .find(|(_, pr)| !trimmed.is_empty() && pr.name.trim() == trimmed)
                .map(|(path, _)| path.clone())
        });

        let mut cancel = false;
        let mut save_new = false;
        let mut save_overwrite: Option<PathBuf> = None;

        let modal = p.dialog(Id::new("save-preset")).show(ctx, |ui| {
            ui.set_width(if is_en() { 510. } else { 470. });
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("保存预设"));

            // Name row with auto-focus + Enter submit (#188 dialog discipline).
            let (name_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let name_resp = p.input(
                ui,
                name_rect,
                Id::new(SAVE_NAME_INPUT_ID),
                &mut name,
                "预设名称",
                false,
            );
            if !modal_state.focus_requested {
                name_resp.request_focus();
                modal_state.focus_requested = true;
            }
            let enter_pressed = name_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

            // Category quick pills + editable category input.
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.subtle, tr("分类"));
                for &cat in &QUICK_CATEGORIES {
                    let selected = modal_state.category.trim() == cat;
                    if ui.selectable_label(selected, tr(cat)).clicked() {
                        modal_state.category = cat.into();
                    }
                }
            });

            ui.separator();

            // Quick selection bar for modular groups.
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.subtle, tr("快捷勾选"));
                if ui.small_button(tr("仅已修改项")).clicked() {
                    let m = intersect(modified_groups, PresetGroups::ALL_SAFE);
                    modal_state.groups = if m.is_empty() {
                        PresetGroups::DEFAULT_COLOR
                    } else {
                        m
                    };
                }
                if ui.small_button(tr("调色全选")).clicked() {
                    modal_state.groups = PresetGroups::DEFAULT_COLOR;
                    modal_state.category = "人像调色".into();
                }
                if ui.small_button(tr("美颜全选")).clicked() {
                    modal_state.groups = PresetGroups::ALL_BEAUTY;
                    modal_state.category = "人像美颜".into();
                }
                if ui.small_button(tr("调色+美颜全能")).clicked() {
                    modal_state.groups = PresetGroups::ALL_SAFE;
                    modal_state.category = "商业全能".into();
                }
            });

            // Two-column modular checkboxes (Color left | Portrait Beauty right).
            ui.columns(2, |cols| {
                cols[0].colored_label(p.accent, tr("全局调色参数"));
                for &(group, label, tip) in PresetGroups::COLOR_ITEMS {
                    let mut checked = modal_state.groups.contains(group);
                    let modified = modified_groups.contains(group);
                    let label_t = tr(label);
                    let display = if modified {
                        format!("{label_t}  ●")
                    } else {
                        label_t.into()
                    };
                    if cols[0]
                        .checkbox(&mut checked, display)
                        .on_hover_text(tr(tip))
                        .changed()
                    {
                        modal_state.groups.set(group, checked);
                    }
                }

                cols[1].colored_label(p.accent, tr("人像美颜参数"));
                for &(group, label, tip) in PresetGroups::BEAUTY_ITEMS {
                    let mut checked = modal_state.groups.contains(group);
                    let modified = modified_groups.contains(group);
                    let label_t = tr(label);
                    let display = if modified {
                        format!("{label_t}  ●")
                    } else {
                        label_t.into()
                    };
                    if cols[1]
                        .checkbox(&mut checked, display)
                        .on_hover_text(tr(tip))
                        .changed()
                    {
                        modal_state.groups.set(group, checked);
                    }
                }
            });

            if modal_state.groups.contains(PresetGroups::LENS) {
                ui.colored_label(
                    p.warning,
                    tr("镜头光学矫正将覆盖目标的自动裁切与畸变设置"),
                );
            }

            if let Some(ref dup_path) = existing_same_name {
                ui.colored_label(
                    p.warning,
                    if is_en() {
                        format!(
                            "A preset named \"{}\" already exists. Overwrite it or save a new copy.",
                            name.trim()
                        )
                    } else {
                        format!(
                            "已存在同名预设「{}」，可选择覆盖更新或另存为新副本。",
                            name.trim()
                        )
                    },
                );
                let _ = dup_path;
            }
            if modal_state.groups.is_empty() {
                ui.colored_label(p.warning, tr("请至少勾选一组要保存的参数。"));
            }

            let can_save = !name.trim().is_empty() && !modal_state.groups.is_empty();
            if enter_pressed && can_save {
                if let Some(ref path) = existing_same_name {
                    save_overwrite = Some(path.clone());
                } else {
                    save_new = true;
                }
            }

            ui.add_space(4.);
            let (footer_rect, _) = ui.allocate_exact_size(
                vec2(ui.available_width(), 34.),
                Sense::hover(),
            );
            if let Some(ref dup_path) = existing_same_name {
                let overwrite_rect = footer_rect.with_min_x(footer_rect.right() - 114.);
                let copy_rect = footer_rect
                    .with_min_x(overwrite_rect.left() - 108.)
                    .with_max_x(overwrite_rect.left() - 8.);
                let cancel_rect = footer_rect
                    .with_min_x(copy_rect.left() - 84.)
                    .with_max_x(copy_rect.left() - 8.);
                if p.button(ui, cancel_rect, "取消", false, 6, true).clicked() {
                    cancel = true;
                }
                if p.button(ui, copy_rect, "另存副本", false, 6, can_save).clicked() && can_save {
                    save_new = true;
                }
                if p.button(ui, overwrite_rect, "覆盖更新", true, 6, can_save).clicked() && can_save {
                    save_overwrite = Some(dup_path.clone());
                }
            } else {
                let save_rect = footer_rect.with_min_x(footer_rect.right() - 104.);
                let cancel_rect = footer_rect
                    .with_min_x(save_rect.left() - 92.)
                    .with_max_x(save_rect.left() - 8.);
                if p.button(ui, cancel_rect, "取消", false, 6, true).clicked() {
                    cancel = true;
                }
                if p.button(ui, save_rect, "保存预设", true, 6, can_save).clicked() && can_save {
                    save_new = true;
                }
            }
        });

        if cancel || modal.should_close() {
            if let Ok(mut st) = handle.lock() {
                st.save_modal.initialized = false;
            }
            return;
        }
        if let Ok(mut st) = handle.lock() {
            st.save_modal = modal_state.clone();
        }
        if !save_new && save_overwrite.is_none() {
            self.workspace.preset_name = Some(name);
            return;
        }
        if let Ok(mut st) = handle.lock() {
            st.save_modal.initialized = false;
        }

        let target_path = save_overwrite
            .clone()
            .unwrap_or_else(|| presets::directory().join(presets::suggested_filename(name.trim())));
        match write_modular_preset(
            &photo,
            name.trim(),
            Some(modal_state.category.trim().to_owned()),
            modal_state.groups,
            &target_path,
        ) {
            Ok(()) => {
                if save_overwrite.is_some() {
                    self.notify(if is_en() {
                        format!("Updated preset \"{}\"", name.trim())
                    } else {
                        format!("已更新预设「{}」", name.trim())
                    });
                } else {
                    self.notify(if is_en() {
                        format!("Saved preset \"{}\"", name.trim())
                    } else {
                        format!("预设「{}」已保存", name.trim())
                    });
                }
                self.reload_presets_with_ctx(ctx);
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to save preset · {err:#}")
                } else {
                    format!("保存预设失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn preset_panel(&mut self, ui: &mut Ui, p: Palette) {
        let ctx = ui.ctx().clone();
        let r = ui.max_rect();
        let bottom = r.height() - 8.;
        line(ui, r.min + vec2(0., 44.), r.min + vec2(r.width(), 44.));

        // Header actions: [+ 保存] + [导入] + [刷新]
        let has_photo = self.photo().is_some();
        let refresh_w = if is_en() { 64. } else { 54. };
        let import_w = if is_en() { 62. } else { 54. };
        let save_w = if is_en() { 56. } else { 54. };
        let refresh_rect = at(r, r.width() - INSET - refresh_w, 11., refresh_w, 26.);
        let import_rect = at(r, refresh_rect.left() - r.left() - import_w - 4., 11., import_w, 26.);
        let save_rect = at(r, import_rect.left() - r.left() - save_w - 4., 11., save_w, 26.);
        let save_look = if has_photo && !self.editor.tool_pending {
            Look::Box
        } else {
            Look::Off
        };
        if button_with_id(
            ui,
            ui.id().with("preset-save"),
            save_rect,
            "plus",
            if is_en() { "Save" } else { "保存" },
            "保存预设",
            save_look,
        )
        .clicked()
            && has_photo
            && !self.editor.tool_pending
        {
            self.workspace.preset_name = Some(String::new());
        }
        if button_with_id(
            ui,
            ui.id().with("preset-import"),
            import_rect,
            "file-up",
            "导入",
            "导入外部 .pmpreset 或 Lightroom .xmp 预设",
            Look::Flat,
        )
        .clicked()
        {
            self.import_presets_dialog(&ctx);
        }
        if button_with_id(
            ui,
            ui.id().with("preset-refresh"),
            refresh_rect,
            "refresh-cw",
            "刷新",
            "重新扫描预设目录",
            Look::Flat,
        )
        .clicked()
        {
            self.reload_presets_with_ctx(&ctx);
        }

        let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
            r,
            INSET,
            52.,
            r.width() - INSET - 1.,
            (bottom - 52.).max(1.),
        )));
        area.set_clip_rect(area.max_rect());

        if !has_photo {
            area.weak(tr("请先打开一张照片。"));
            return;
        }
        if self.workspace.presets.is_none() {
            self.reload_presets_with_ctx(&ctx);
        }

        let handle = PresetUiState::handle(&ctx);
        let (mut filter, mut query, skipped, active_opt, builtin_favs) = {
            let Ok(mut st) = handle.lock() else { return };
            let favs = st.ensure_builtin_favorites().clone();
            let active = st.active.clone();
            (st.filter, st.query.clone(), st.skipped_corrupt, active, favs)
        };

        // 1. Search Box + Clear button
        let (search_rect, _) = area
            .allocate_exact_size(vec2(INSPECTOR_CONTENT, 28.), Sense::hover());
        let has_query = !query.is_empty();
        let input_rect = if has_query {
            search_rect.with_max_x(search_rect.right() - 26.)
        } else {
            search_rect
        };
        let search_resp = p.input(
            &mut area,
            input_rect,
            Id::new(SEARCH_INPUT_ID),
            &mut query,
            "搜索调色或美颜预设…",
            false,
        );
        if search_resp.has_focus() && area.input(|i| i.key_pressed(Key::Escape)) {
            query.clear();
            search_resp.surrender_focus();
        }
        if has_query {
            let clear_rect = Rect::from_min_size(
                pos2(search_rect.right() - 24., search_rect.top() + 2.),
                vec2(24., 24.),
            );
            if p.icon_button(&area, clear_rect, "x", "清空搜索").clicked() {
                query.clear();
            }
        }
        area.add_space(6.);

        // 2. Filter Tabs (全部 | 调色 | 美颜 | 内置 | 收藏)
        let (tab_strip, _) = area
            .allocate_exact_size(vec2(INSPECTOR_CONTENT, 28.), Sense::hover());
        let tab_labels: Vec<&str> = FilterTab::ALL.iter().map(|t| t.label()).collect();
        let mut filter_idx = FilterTab::ALL.iter().position(|t| *t == filter).unwrap_or(0);
        if p.segmented(
            &area,
            tab_strip,
            area.id().with("preset-filter-tabs"),
            &tab_labels,
            &mut filter_idx,
        ) {
            filter = FilterTab::ALL[filter_idx];
        }
        area.add_space(6.);

        if let Ok(mut st) = handle.lock() {
            st.filter = filter;
            st.query = query.clone();
        }

        // 3. Active Preset Card + Live Continuous Strength Slider (0% - 150%) + Batch Apply
        let cur_photo_path = self.photo().unwrap().path.clone();
        let cur_photo_params = self.photo().unwrap().params;
        let cur_photo_curves = self.photo().unwrap().curves.clone();
        let selected_count = self.strip.selected.len();

        let mut strength_change: Option<f32> = None;
        let mut revert_clicked = false;
        let mut batch_apply_active: Option<(EditPreset, f32)> = None;

        if let Some(active) = active_opt.as_ref().filter(|a| a.photo_path == cur_photo_path) {
            let cur_edit = self.editor.edit;
            let tweaked = {
                let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
                let hit = st
                    .cached_cur_json
                    .as_ref()
                    .filter(|(p, e, _)| *p == cur_photo_path && *e == cur_edit)
                    .map(|(_, _, j)| j.clone());
                let cur_json = match hit {
                    Some(j) => j,
                    None => {
                        let j = serde_json::to_value(cur_photo_params).ok();
                        st.cached_cur_json = Some((cur_photo_path.clone(), cur_edit, j.clone()));
                        j
                    }
                };
                active.applied_params_json != cur_json || active.applied_curves != cur_photo_curves
            };
            let card_frame = egui::Frame::new()
                .fill(p.chip_selected_bg)
                .stroke(Stroke::new(1.0_f32, p.chip_selected_border))
                .corner_radius(style::R_MD)
                .inner_margin(egui::Margin::symmetric(10, 8));
            card_frame.show(&mut area, |ui| {
                ui.set_width(INSPECTOR_CONTENT - 20.);
                ui.horizontal(|ui| {
                    ui.colored_label(p.accent, "●");
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(tr_str(&active.name).as_ref())
                                .strong()
                                .color(p.text)
                                .size(12.5),
                        )
                        .truncate(),
                    );
                    if tweaked {
                        ui.colored_label(p.subtle, tr("· 已微调"));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (rev_r, _) = ui.allocate_exact_size(vec2(22., 22.), Sense::hover());
                        if p.icon_button(ui, rev_r, "rotate-ccw", "恢复应用此预设前的状态")
                            .clicked()
                        {
                            revert_clicked = true;
                        }
                        if selected_count > 1 {
                            let (batch_r, _) =
                                ui.allocate_exact_size(vec2(22., 22.), Sense::hover());
                            let batch_tip = if is_en() {
                                format!("Apply at current strength to {selected_count} selected photos")
                            } else {
                                format!("按当前强度应用到已选 {selected_count} 张照片")
                            };
                            if p.icon_button(ui, batch_r, "copy-check", &batch_tip)
                                .clicked()
                            {
                                batch_apply_active = Some((active.preset.clone(), active.strength));
                            }
                        }
                    });
                });
                ui.add_space(4.);
                let mut strength = active.strength;
                if crate::adjust::slider(ui, "预设强度", &mut strength, 0.0..=150.0, 100.0, 0) {
                    strength_change = Some(strength);
                }
            });
            area.add_space(6.);
        }

        if let Some(next_strength) = strength_change {
            self.update_active_preset_strength(&ctx, next_strength);
        }
        if revert_clicked {
            self.revert_active_preset(&ctx);
        }
        if let Some((preset, strength)) = batch_apply_active {
            self.batch_apply_preset(&ctx, &preset, strength);
        }

        if skipped > 0 {
            area.colored_label(
                p.subtle,
                if is_en() {
                    format!("Note: skipped {skipped} corrupted or oversized preset file(s)")
                } else {
                    format!("提示：预设目录中有 {skipped} 个损坏或超限文件已跳过")
                },
            );
            area.add_space(4.);
        }

        // 4. Build Filtered & Grouped Entry List (Built-in + User)
        let query_lc = query.trim().to_lowercase();
        let mut entries: Vec<PresetEntry> = Vec::new();
        if let Some(user_list) = &self.workspace.presets {
            for (path, preset) in user_list {
                entries.push(PresetEntry::User {
                    path: path.clone(),
                    preset: preset.clone(),
                });
            }
        }
        for b in presets::builtins() {
            entries.push(PresetEntry::Builtin(b));
        }

        entries.retain(|entry| {
            let pr = entry.preset();
            let tab_ok = match filter {
                FilterTab::All => true,
                FilterTab::Color => pr.has_color(),
                FilterTab::Beauty => pr.has_beauty(),
                FilterTab::Builtin => entry.is_builtin(),
                FilterTab::Favorites => entry.is_favorite(&builtin_favs),
            };
            if !tab_ok {
                return false;
            }
            if query_lc.is_empty() {
                return true;
            }
            pr.name.to_lowercase().contains(&query_lc)
                || tr_str(&pr.name).to_lowercase().contains(&query_lc)
                || entry.category_label().to_lowercase().contains(&query_lc)
                || entry.summary().to_lowercase().contains(&query_lc)
        });

        // Sort: Favorites first inside each section; User presets first when browsing All/Favorites.
        let mut sections: Vec<(String, Vec<PresetEntry>)> = Vec::new();
        for entry in entries {
            let group = entry.category_label();
            if let Some((_, list)) = sections.iter_mut().find(|(g, _)| g == &group) {
                list.push(entry);
            } else {
                sections.push((group, vec![entry]));
            }
        }

        let active_id = active_opt
            .as_ref()
            .filter(|a| a.photo_path == cur_photo_path)
            .map(|a| a.id.as_str());
        let thumb_tex = self.strip.cached_thumbnail(&cur_photo_path);

        let mut hovered_entry: Option<(String, EditPreset)> = None;
        let mut action: Option<CardAction> = None;

        if sections.is_empty() {
            area.add_space(16.);
            area.vertical_centered(|ui| {
                let msg = if !query_lc.is_empty() {
                    tr("没有匹配的预设")
                } else if filter == FilterTab::Favorites {
                    tr("暂无收藏预设")
                } else {
                    tr("暂无自定义预设")
                };
                ui.colored_label(p.subtle, msg);
            });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("presets-studio-list")
                .auto_shrink([false, false])
                .show(&mut area, |ui| {
                    ui.set_width(INSPECTOR_CONTENT);
                    for (sec_idx, (group_title, items)) in sections.iter().enumerate() {
                        if sec_idx > 0 {
                            ui.add_space(8.);
                        }
                        let (head_rect, _) = ui
                            .allocate_exact_size(vec2(ui.available_width(), 20.), Sense::hover());
                        ui.painter().text(
                            head_rect.left_center(),
                            Align2::LEFT_CENTER,
                            group_title,
                            FontId::proportional(11.5),
                            p.subtle,
                        );
                        ui.painter().text(
                            head_rect.right_center() - vec2(2., 0.),
                            Align2::RIGHT_CENTER,
                            format!("{}", items.len()),
                            FontId::monospace(10.5),
                            p.muted,
                        );
                        ui.add_space(3.);

                        for entry in items {
                            let id = entry.id();
                            let is_active = active_id == Some(id.as_str());
                            let is_fav = entry.is_favorite(&builtin_favs);
                            let (card_hovered, card_action) = render_preset_card(
                                ui,
                                p,
                                entry,
                                is_active,
                                is_fav,
                                thumb_tex,
                                selected_count,
                            );
                            if card_hovered {
                                hovered_entry = Some((id, entry.preset().clone()));
                            }
                            if card_action.is_some() {
                                action = card_action;
                            }
                            ui.add_space(4.);
                        }
                    }
                    ui.add_space(8.);
                });
        }

        // Handle actions (click overrides hover).
        if let Some(act) = action {
            match act {
                CardAction::Apply { id, preset } => self.apply_studio_preset(&ctx, id, preset),
                CardAction::BatchApply { preset } => self.batch_apply_preset(&ctx, &preset, 100.0),
                CardAction::ToggleFavorite(entry) => self.toggle_favorite(&ctx, entry),
                CardAction::UpdateWithCurrent(path, preset) => {
                    self.update_user_preset_from_current(&ctx, &path, &preset);
                }
                CardAction::Rename(path, preset) => {
                    self.restore_hover_preview_if_needed(&ctx, true);
                    if let Ok(mut st) = handle.lock() {
                        st.rename_modal = Some(RenameModalState {
                            path,
                            name: preset.name.clone(),
                            category: preset.category.clone().unwrap_or_else(|| "自定义".into()),
                            original: preset,
                            focus_requested: false,
                        });
                    }
                }
                CardAction::DuplicateBuiltin(b) => {
                    self.restore_hover_preview_if_needed(&ctx, true);
                    let mut copy = b.preset.clone();
                    copy.name = if is_en() {
                        format!("{} (Copy)", tr_str(&b.preset.name))
                    } else {
                        format!("{} (副本)", b.preset.name)
                    };
                    let dst = presets::directory().join(presets::suggested_filename(&copy.name));
                    match copy.save(&dst) {
                        Ok(()) => {
                            self.notify(if is_en() {
                                format!("Saved custom preset \"{}\"", copy.name)
                            } else {
                                format!("已另存为自定义预设「{}」", copy.name)
                            });
                            self.reload_presets_with_ctx(&ctx);
                        }
                        Err(err) => {
                            self.error = Some(if is_en() {
                                format!("Failed to duplicate preset · {err:#}")
                            } else {
                                format!("另存预设失败 · {err:#}")
                            });
                        }
                    }
                }
                CardAction::Export(preset) => self.export_preset_dialog(&preset),
                CardAction::Delete(path) => {
                    self.restore_hover_preview_if_needed(&ctx, true);
                    self.workspace.delete_preset = Some(path);
                }
            }
        } else if let Some((id, preset)) = hovered_entry {
            self.preview_preset_hover(&ctx, &id, &preset);
        }
    }

    fn toggle_favorite(&mut self, ctx: &egui::Context, entry: PresetEntry) {
        let handle = PresetUiState::handle(ctx);
        match entry {
            PresetEntry::Builtin(b) => {
                if let Ok(mut st) = handle.lock() {
                    let favs = st.ensure_builtin_favorites();
                    if !favs.remove(b.id) {
                        favs.insert(b.id.to_owned());
                    }
                    save_builtin_favorites(favs);
                }
            }
            PresetEntry::User { path, mut preset } => {
                preset.favorite = !preset.favorite;
                match preset.save(&path) {
                    Ok(()) => self.reload_presets_with_ctx(ctx),
                    Err(err) => {
                        self.error = Some(if is_en() {
                            format!("Failed to update favorite · {err:#}")
                        } else {
                            format!("更新收藏状态失败 · {err:#}")
                        });
                    }
                }
            }
        }
    }

    fn update_user_preset_from_current(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        existing: &EditPreset,
    ) {
        self.restore_hover_preview_if_needed(ctx, true);
        let Some(photo) = self.photo().cloned() else { return };
        let groups = {
            let g = existing.groups();
            if g.is_empty() {
                PresetGroups::DEFAULT_COLOR
            } else {
                g
            }
        };
        match EditPreset::capture_modular(
            existing.name.clone(),
            existing.category.clone(),
            photo.params,
            photo.curves.clone(),
            groups,
        ) {
            Ok(mut updated) => {
                updated.favorite = existing.favorite;
                match updated.save(path) {
                    Ok(()) => {
                        self.notify(if is_en() {
                            format!("Updated preset \"{}\" from current photo", updated.name)
                        } else {
                            format!("已用当前参数更新预设「{}」", updated.name)
                        });
                        self.reload_presets_with_ctx(ctx);
                    }
                    Err(err) => {
                        self.error = Some(if is_en() {
                            format!("Failed to update preset · {err:#}")
                        } else {
                            format!("更新预设失败 · {err:#}")
                        });
                    }
                }
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to capture current settings · {err:#}")
                } else {
                    format!("捕获当前参数失败 · {err:#}")
                });
            }
        }
    }

    fn import_presets_dialog(&mut self, ctx: &egui::Context) {
        self.restore_hover_preview_if_needed(ctx, true);
        let Some(paths) = FileDialog::new()
            .set_title(tr("导入预设文件"))
            .add_filter(tr("预设文件 (.pmpreset / Lightroom .xmp)"), &["pmpreset", "xmp"])
            .pick_files()
        else {
            return;
        };
        let mut imported = 0usize;
        let mut warn_count = 0usize;
        let mut first_warn: Option<String> = None;
        let mut failed = Vec::new();
        for src in paths {
            match presets::import_file_with_warnings(&src) {
                Ok((_, _, warnings)) => {
                    imported += 1;
                    if !warnings.is_empty() {
                        warn_count += warnings.len();
                        if first_warn.is_none() {
                            first_warn = warnings.into_iter().next();
                        }
                    }
                }
                Err(err) => failed.push(format!(
                    "{}: {err:#}",
                    src.file_name().unwrap_or_default().to_string_lossy()
                )),
            }
        }
        if imported > 0 {
            self.reload_presets_with_ctx(ctx);
            self.notify(if is_en() {
                if warn_count > 0 {
                    format!("Imported {imported} preset(s) · {warn_count} XMP compatibility note(s)")
                } else {
                    format!("Imported {imported} preset(s)")
                }
            } else if warn_count > 0 {
                format!(
                    "已导入 {imported} 个预设 · {warn_count} 条 XMP 兼容提示{}",
                    first_warn
                        .as_deref()
                        .map(|w| format!("（{w}）"))
                        .unwrap_or_default()
                )
            } else {
                format!("已导入 {imported} 个预设")
            });
        }
        if !failed.is_empty() {
            self.error = Some(if is_en() {
                format!("Failed to import {} preset(s) · {}", failed.len(), failed[0])
            } else {
                format!("部分预设导入失败（{} 个）· {}", failed.len(), failed[0])
            });
        }
    }

    fn export_preset_dialog(&mut self, preset: &EditPreset) {
        let default_name = format!("{}.pmpreset", preset.name.trim());
        let Some(mut dst) = FileDialog::new()
            .set_title(tr("导出预设文件"))
            .set_file_name(&default_name)
            .add_filter(tr("PixelMaster 预设"), &["pmpreset"])
            .save_file()
        else {
            return;
        };
        if dst.extension().is_none() {
            dst.set_extension("pmpreset");
        }
        match presets::export_file(preset, &dst) {
            Ok(()) => self.notify(if is_en() {
                format!("Exported preset \"{}\"", tr_str(&preset.name))
            } else {
                format!("已导出预设「{}」", preset.name)
            }),
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to export preset · {err:#}")
                } else {
                    format!("导出预设失败 · {err:#}")
                });
            }
        }
    }

    fn rename_preset_modal(&mut self, ctx: &egui::Context, p: Palette) {
        let handle = PresetUiState::handle(ctx);
        let Some(mut state) = handle.lock().ok().and_then(|mut st| st.rename_modal.take()) else {
            return;
        };
        let mut cancel = false;
        let mut confirm = false;
        let modal = p.dialog(Id::new("rename-preset")).show(ctx, |ui| {
            ui.set_width(360.);
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("重命名与分类"));
            let (name_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let resp = p.input(
                ui,
                name_rect,
                Id::new(RENAME_NAME_INPUT_ID),
                &mut state.name,
                "预设名称…",
                false,
            );
            if !state.focus_requested {
                resp.request_focus();
                state.focus_requested = true;
            }
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.subtle, tr("分类"));
                for &cat in &QUICK_CATEGORIES {
                    if ui
                        .selectable_label(state.category.trim() == cat, tr(cat))
                        .clicked()
                    {
                        state.category = cat.into();
                    }
                }
            });
            let valid = !state.name.trim().is_empty();
            if enter && valid {
                confirm = true;
            }
            ui.add_space(4.);
            let (footer_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let save_r = footer_rect.with_min_x(footer_rect.right() - 96.);
            let cancel_r = footer_rect
                .with_min_x(save_r.left() - 88.)
                .with_max_x(save_r.left() - 8.);
            if p.button(ui, cancel_r, "取消", false, 6, true).clicked() {
                cancel = true;
            }
            if p.button(ui, save_r, "确定", true, 6, valid).clicked() && valid {
                confirm = true;
            }
        });
        if cancel || modal.should_close() {
            return;
        }
        if !confirm {
            if let Ok(mut st) = handle.lock() {
                st.rename_modal = Some(state);
            }
            return;
        }
        let mut updated = state.original;
        updated.name = state.name.trim().to_owned();
        let cat = state.category.trim();
        updated.category = (!cat.is_empty()).then(|| cat.to_owned());
        match updated.save(&state.path) {
            Ok(()) => {
                self.notify(if is_en() {
                    format!("Preset updated to \"{}\"", updated.name)
                } else {
                    format!("预设已更新为「{}」", updated.name)
                });
                self.reload_presets_with_ctx(ctx);
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to rename preset · {err:#}")
                } else {
                    format!("重命名预设失败 · {err:#}")
                });
            }
        }
    }

    /// Runs every frame from `Desktop::dialogs(ctx)`: guarantees hover preview restores cleanly
    /// whenever the pointer leaves or switches panels, and renders Rename / Delete modals.
    pub(super) fn preset_picker(&mut self, ctx: &egui::Context) {
        self.restore_hover_preview_if_needed(ctx, false);

        let p = Palette::get(ctx);
        self.rename_preset_modal(ctx, p);

        if self.photo().is_none() {
            self.workspace.presets = None;
        }
        let Some(list) = &self.workspace.presets else {
            self.workspace.delete_preset = None;
            return;
        };
        let Some(selected) = &self.workspace.delete_preset else {
            return;
        };
        let Some((path, preset)) = list.iter().find(|(path, _)| path == selected).cloned() else {
            self.workspace.delete_preset = None;
            return;
        };
        let mut cancel = false;
        let mut delete = false;
        let modal = p.dialog(Id::new("delete-preset")).show(ctx, |ui| {
            ui.set_width(320.);
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("删除预设？"));
            ui.label(if is_en() {
                format!("Permanently delete preset \"{}\"?", preset.name)
            } else {
                format!("将永久删除预设「{}」。", preset.name)
            });
            ui.colored_label(p.subtle, tr_str(&preset.scope_summary()).as_ref());
            if let Some(file) = path.file_name() {
                ui.weak(file.to_string_lossy().as_ref());
            }
            ui.add_space(4.);
            let (footer_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let del_r = footer_rect.with_min_x(footer_rect.right() - 96.);
            let cancel_r = footer_rect
                .with_min_x(del_r.left() - 88.)
                .with_max_x(del_r.left() - 8.);
            if p.button(ui, cancel_r, "取消", false, 6, true).clicked() {
                cancel = true;
            }
            if p.button(ui, del_r, "确认删除", true, 6, true).clicked() {
                delete = true;
            }
        });
        if cancel || modal.should_close() {
            self.workspace.delete_preset = None;
        } else if delete {
            self.workspace.delete_preset = None;
            match remove_preset(&path, &preset) {
                Ok(()) => {
                    self.notify(if is_en() {
                        format!("Deleted preset \"{}\"", preset.name)
                    } else {
                        format!("已删除预设「{}」", preset.name)
                    });
                    self.reload_presets_with_ctx(ctx);
                }
                Err(err) => {
                    self.error = Some(if is_en() {
                        format!("Failed to delete preset · {err:#}")
                    } else {
                        format!("删除预设失败 · {err:#}")
                    });
                }
            }
        }
    }
}

fn intersect(a: PresetGroups, b: PresetGroups) -> PresetGroups {
    let mut out = PresetGroups::NONE;
    for &(g, _, _) in PresetGroups::COLOR_ITEMS
        .iter()
        .chain(PresetGroups::BEAUTY_ITEMS.iter())
    {
        if a.contains(g) && b.contains(g) {
            out.insert(g);
        }
    }
    out
}

fn render_preset_card(
    ui: &mut Ui,
    p: Palette,
    entry: &PresetEntry,
    active: bool,
    favorite: bool,
    thumb: Option<egui::load::SizedTexture>,
    selected_count: usize,
) -> (bool, Option<CardAction>) {
    let id = entry.id();
    let preset = entry.preset();
    let width = ui.available_width();
    let height = 48.;
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());

    // Reserve right-hand non-overlapping action hitboxes (Favorite star + More menu).
    let more_rect = Rect::from_min_size(pos2(rect.right() - 26., rect.center().y - 11.), vec2(22., 22.));
    let fav_rect = Rect::from_min_size(pos2(more_rect.left() - 24., rect.center().y - 11.), vec2(22., 22.));
    let main_rect = rect.with_max_x(fav_rect.left() - 4.);

    let main_resp = ui
        .interact(main_rect, ui.id().with(("preset-card", &id)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let card_hovered = ui.rect_contains_pointer(rect);

    let bg = if active {
        p.chip_selected_bg
    } else if card_hovered {
        p.hover
    } else {
        p.chip_bg
    };
    let border = if active {
        Stroke::new(1.0_f32, p.chip_selected_border)
    } else if p.light {
        Stroke::new(1.0_f32, if card_hovered { p.strong } else { p.line_subtle })
    } else {
        Stroke::NONE
    };
    ui.painter().rect(rect, style::R_MD, bg, border, StrokeKind::Inside);

    // Visual preview swatch on the left (46x32).
    let swatch_rect = Rect::from_min_size(pos2(rect.left() + 8., rect.center().y - 16.), vec2(46., 32.));
    paint_preset_swatch(ui, p, swatch_rect, entry, thumb);

    // Scope tag + Name + Subtitle
    let text_left = swatch_rect.right() + 9.;
    let text_right = fav_rect.left() - 4.;
    let tag = if preset.has_color() && preset.has_beauty() {
        (tr("全能"), p.accent)
    } else if preset.has_beauty() {
        (tr("美颜"), p.success)
    } else {
        (tr("调色"), p.secondary)
    };
    let tag_w = if is_en() { 44. } else { 28. };
    let name_rect = Rect::from_min_max(
        pos2(text_left, rect.top() + 7.),
        pos2((text_right - tag_w - 4.).max(text_left), rect.top() + 24.),
    );
    truncate(
        ui,
        name_rect,
        tr_str(&preset.name).as_ref(),
        FontId::proportional(12.5),
        if active { p.accent } else { p.text },
    );

    let badge_rect = Rect::from_min_size(pos2(text_right - tag_w, rect.top() + 8.), vec2(tag_w, 15.));
    ui.painter().rect(
        badge_rect,
        3,
        p.raised,
        Stroke::new(0.75_f32, tag.1.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );
    ui.painter().text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        tag.0,
        FontId::proportional(9.5),
        tag.1,
    );

    let sub_rect = Rect::from_min_max(
        pos2(text_left, rect.top() + 25.),
        pos2(text_right, rect.bottom() - 6.),
    );
    truncate(
        ui,
        sub_rect,
        &entry.summary(),
        FontId::proportional(10.5),
        p.subtle,
    );

    let mut action = None;
    if main_resp.clicked() {
        action = Some(CardAction::Apply {
            id: id.clone(),
            preset: preset.clone(),
        });
    }

    // Push per-card ID scope so `p.icon_button` (and popup IDs) never collide across cards.
    ui.push_id(&id, |ui| {
        // Favorite toggle button (always visible if favorited or hovered).
        let fav_resp = ui
            .interact(fav_rect, ui.id().with("preset-fav"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(if favorite { tr("取消收藏") } else { tr("收藏预设") });
        if favorite || card_hovered || fav_resp.hovered() {
            let star_color = if favorite {
                p.gold
            } else if fav_resp.hovered() {
                p.text
            } else {
                p.muted
            };
            icons::paint(ui.painter(), fav_rect.shrink(4.), "star", star_color);
        }
        if fav_resp.clicked() {
            action = Some(CardAction::ToggleFavorite(entry.clone()));
        }

        // Overflow / Context menu (`⋯` button OR right-click anywhere on the card).
        let more_resp = p.icon_button(ui, more_rect, "ellipsis", "更多预设操作");
        let menu_id = ui.id().with("preset-menu");
        if more_resp.clicked() || main_resp.secondary_clicked() {
            ui.memory_mut(|m| m.toggle_popup(menu_id));
        }
        egui::popup::popup_below_widget(
            ui,
            menu_id,
            &more_resp,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| {
                ui.set_min_width(184.);
                if ui.button(tr("应用预设")).clicked() {
                    action = Some(CardAction::Apply {
                        id: id.clone(),
                        preset: preset.clone(),
                    });
                }
                if selected_count > 1 && ui.button(tr("应用到已选照片")).clicked() {
                    action = Some(CardAction::BatchApply {
                        preset: preset.clone(),
                    });
                }
                ui.separator();
                match entry {
                    PresetEntry::User { path, preset } => {
                        if ui.button(tr("用当前照片更新此预设")).clicked() {
                            action =
                                Some(CardAction::UpdateWithCurrent(path.clone(), preset.clone()));
                        }
                        if ui.button(tr("重命名 / 修改分类…")).clicked() {
                            action = Some(CardAction::Rename(path.clone(), preset.clone()));
                        }
                        if ui.button(tr("导出 .pmpreset…")).clicked() {
                            action = Some(CardAction::Export(preset.clone()));
                        }
                        ui.separator();
                        if ui
                            .button(egui::RichText::new(tr("删除预设…")).color(p.danger))
                            .clicked()
                        {
                            action = Some(CardAction::Delete(path.clone()));
                        }
                    }
                    PresetEntry::Builtin(b) => {
                        if ui.button(tr("另存为自定义预设")).clicked() {
                            action = Some(CardAction::DuplicateBuiltin(b));
                        }
                        if ui.button(tr("导出 .pmpreset…")).clicked() {
                            action = Some(CardAction::Export(b.preset.clone()));
                        }
                    }
                }
            },
        );

        // Trigger live hover preview only when hovering main card body (not while interacting with menus/buttons).
        let hover_preview = main_resp.hovered()
            && !fav_resp.hovered()
            && !more_resp.hovered()
            && !editing_text(ui.ctx());
        (hover_preview, action)
    })
    .inner
}

fn paint_preset_swatch(
    ui: &Ui,
    p: Palette,
    rect: Rect,
    entry: &PresetEntry,
    thumb: Option<egui::load::SizedTexture>,
) {
    let painter = ui.painter();
    let swatch_stroke = if p.light {
        Stroke::new(1.0_f32, p.line_subtle)
    } else {
        Stroke::NONE
    };
    painter.rect(rect, style::R_XS, p.stage, swatch_stroke, StrokeKind::Inside);

    let preset = entry.preset();
    if preset.has_color() {
        if let Some(tex) = thumb {
            let tint = color_preview_tint(preset);
            let inner = rect.shrink(1.);
            let scale = (inner.size() / tex.size).max_elem();
            let src_uv = if scale > 0. {
                let drawn = tex.size * scale;
                let pad_x = ((drawn.x - inner.width()) / (2. * drawn.x)).clamp(0., 0.45);
                let pad_y = ((drawn.y - inner.height()) / (2. * drawn.y)).clamp(0., 0.45);
                Rect::from_min_max(pos2(pad_x, pad_y), pos2(1. - pad_x, 1. - pad_y))
            } else {
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.))
            };
            painter.add(
                egui::epaint::RectShape::filled(inner, CornerRadius::same(3), tint)
                    .with_texture(tex.id, src_uv),
            );
            // B&W desaturation veil when bwEnabled == 1.
            let is_bw = preset
                .adjustments
                .get("bwEnabled")
                .and_then(serde_json::Value::as_f64)
                .is_some_and(|v| v > 0.5);
            if is_bw {
                painter.rect_filled(inner, 3, Color32::from_rgba_unmultiplied(28, 28, 30, 128));
                painter.text(
                    inner.right_bottom() - vec2(4., 3.),
                    Align2::RIGHT_BOTTOM,
                    "BW",
                    FontId::monospace(8.5),
                    Color32::from_white_alpha(220),
                );
            }
            return;
        }
    }

    // Fallback or pure-Beauty swatch: calibrated 3-tone studio harmony dots.
    let colors = match entry {
        PresetEntry::Builtin(b) => b.swatch_rgb,
        PresetEntry::User { preset, .. } => derive_user_swatch(preset),
    };
    let y = rect.center().y;
    for (i, [r, g, b]) in colors.into_iter().enumerate() {
        let cx = rect.left() + 11. + i as f32 * 12.;
        painter.circle_filled(pos2(cx, y), 5., Color32::from_rgb(r, g, b));
        painter.circle_stroke(
            pos2(cx, y),
            5.,
            Stroke::new(0.75_f32, Color32::from_white_alpha(70)),
        );
    }
}

fn color_preview_tint(preset: &EditPreset) -> Color32 {
    let get = |k: &str| {
        preset
            .adjustments
            .get(k)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0) as f32
    };
    let ev = get("exposure").clamp(-1.5, 1.5);
    let temp = get("temperature").clamp(-50.0, 50.0) / 100.0;
    let tint = get("tint").clamp(-50.0, 50.0) / 100.0;
    let gain = (1.0 + ev * 0.22).clamp(0.72, 1.15);
    let r = (255.0 * (gain * (1.0 + temp * 0.28 + tint * 0.12)).clamp(0.65, 1.0)) as u8;
    let g = (255.0 * (gain * (1.0 - tint * 0.14)).clamp(0.65, 1.0)) as u8;
    let b = (255.0 * (gain * (1.0 - temp * 0.30 + tint * 0.10)).clamp(0.65, 1.0)) as u8;
    Color32::from_rgb(r, g, b)
}

fn derive_user_swatch(preset: &EditPreset) -> [[u8; 3]; 3] {
    if preset.has_beauty() && !preset.has_color() {
        [[246, 214, 200], [224, 174, 158], [182, 136, 126]]
    } else if preset.has_beauty() {
        [[242, 212, 194], [206, 176, 132], [116, 142, 166]]
    } else {
        let tint = color_preview_tint(preset);
        [
            [tint.r(), tint.g(), tint.b()],
            [tint.r().saturating_sub(42), tint.g().saturating_sub(42), tint.b().saturating_sub(36)],
            [tint.r().saturating_sub(96), tint.g().saturating_sub(96), tint.b().saturating_sub(88)],
        ]
    }
}

fn write_modular_preset(
    photo: &PhotoEntry,
    name: &str,
    category: Option<String>,
    groups: PresetGroups,
    target_path: &Path,
) -> Result<()> {
    let preset = EditPreset::capture_modular(
        name.into(),
        category,
        photo.params,
        photo.curves.clone(),
        groups,
    )?;
    preset.save(target_path)
}

fn remove_preset(path: &Path, selected: &EditPreset) -> Result<()> {
    let dir = presets::directory();
    ensure!(
        path.parent() == Some(dir.as_path())
            && path.extension().is_some_and(|ext| ext == "pmpreset")
            && dir.symlink_metadata()?.is_dir()
            && path.symlink_metadata()?.is_file()
            && path.canonicalize()?.parent() == Some(dir.canonicalize()?.as_path()),
        "{}",
        tr("只能删除原生预设目录中的普通 .pmpreset 文件")
    );
    let current = EditPreset::load(path)?;
    ensure!(
        current.content_eq(selected),
        "{}",
        tr("预设已在外部更改，请重新打开预设列表")
    );
    fs::remove_file(path)?;
    Ok(())
}
