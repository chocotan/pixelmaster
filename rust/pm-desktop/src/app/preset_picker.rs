//! Shared state and commands of the preset inspector and its dialogs.
use super::{workspace::InspectorTab, Desktop, PhotoEntry};
use crate::i18n::{is_en, tr, tr_str};
use egui::Id;
use pm_engine::{
    presets::{BuiltinPreset, EditPreset, PresetGroups},
    project::CurveBank,
    AdjustParams,
};
use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::{Arc, Mutex},
};

mod apply;
mod cards;
mod dialogs;
mod library;
mod panel;
mod preview;
mod save;

const STATE_ID: &str = "pm-preset-ui-state";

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
    applied_params: AdjustParams,
    applied_curves: CurveBank,
}

impl ActivePreset {
    fn matches(&self, path: &std::path::Path, params: &AdjustParams, curves: &CurveBank) -> bool {
        self.photo_path == path && self.applied_params == *params && self.applied_curves == *curves
    }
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
    active: Option<Arc<ActivePreset>>,
    hover: Option<HoverPreview>,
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
            save_modal: SaveModalState::default(),
            rename_modal: None,
            builtin_favorites: None,
        }
    }
}

impl PresetUiState {
    fn handle(ctx: &egui::Context) -> Arc<Mutex<Self>> {
        ctx.data_mut(|d| {
            d.get_temp_mut_or_insert_with(Id::new(STATE_ID), || {
                Arc::new(Mutex::new(Self::default()))
            })
            .clone()
        })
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
    Apply { id: String, preset: EditPreset },
    BatchApply { preset: EditPreset },
    ToggleFavorite(PresetEntry),
    UpdateWithCurrent(PathBuf, EditPreset),
    Rename(PathBuf, EditPreset),
    DuplicateBuiltin(&'static BuiltinPreset),
    Export(EditPreset),
    Delete(PathBuf),
}

impl Desktop {
    pub(super) fn photo_is_raw(&self) -> bool {
        self.photo()
            .is_some_and(|photo| crate::adjust::is_raw_for_edit(photo, self.editor.info.as_ref()))
    }
}
