use super::{culling::CullingState, Action, Document, Filmstrip, Palette};
use crate::i18n::tr;
use pm_engine::project::PhotoEntry;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Flag {
    Picked,
    Pending,
    Rejected,
}

impl Flag {
    pub const ALL: [Self; 3] = [Self::Picked, Self::Pending, Self::Rejected];

    pub(crate) fn get(doc: &Document, index: usize) -> Self {
        let key = doc
            .project
            .photos
            .get(index)
            .and_then(|p| p.path.to_str());
        match key
            .and_then(|k| doc.project.meta.get(k))
            .and_then(|m| m.get("flag")?.as_str())
        {
            Some("picked") => Self::Picked,
            Some("rejected") => Self::Rejected,
            _ => Self::Pending,
        }
    }

    pub fn label(self) -> &'static str {
        tr(match self {
            Self::Picked => "入选",
            Self::Pending => "待定",
            Self::Rejected => "淘汰",
        })
    }

    pub(crate) fn color(self, p: Palette) -> egui::Color32 {
        match self {
            Self::Picked => p.success,
            Self::Pending => p.secondary,
            Self::Rejected => p.danger,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Filter {
    #[default]
    All,
    Starred,
    RatingAtLeast(u8),
    Edited,
    Flag(Flag),
}

impl Filter {
    pub(super) const ALL: [Self; 8] = [
        Self::All,
        Self::Starred,
        Self::RatingAtLeast(3),
        Self::RatingAtLeast(4),
        Self::Edited,
        Self::Flag(Flag::Picked),
        Self::Flag(Flag::Pending),
        Self::Flag(Flag::Rejected),
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::All => tr("所有"),
            Self::Starred => tr("已星标"),
            Self::RatingAtLeast(3) => "≥3★",
            Self::RatingAtLeast(4) => "≥4★",
            Self::RatingAtLeast(_) => tr("高星级"),
            Self::Edited => tr("已修图"),
            Self::Flag(flag) => flag.label(),
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sort {
    #[default]
    Name,
    Order,
    Rating,
}

impl Sort {
    pub(super) const ALL: [Self; 3] = [Self::Name, Self::Order, Self::Rating];

    pub(super) fn label(self) -> &'static str {
        tr(match self {
            Self::Name => "文件名",
            Self::Order => "导入顺序",
            Self::Rating => "评分",
        })
    }
}

use std::collections::HashMap;
use std::path::{Path, PathBuf};

enum CompanionKind {
    Raw,
    Jpeg,
}

fn companion_key(path: &Path, kind: CompanionKind) -> Option<(PathBuf, String)> {
    let matches = match kind {
        CompanionKind::Raw => pm_engine::decode::is_raw_path(path),
        CompanionKind::Jpeg => {
            let ext = path.extension()?.to_str()?;
            ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg")
        }
    };
    if !matches {
        return None;
    }
    let stem = path.file_stem()?.to_string_lossy().to_ascii_lowercase();
    let dir = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
    Some((dir, stem))
}

/// Map companion `.jpg/.jpeg` paths that share directory + stem with a RAW file in `paths`.
/// Returns `raw_path -> Vec<companion_jpeg_paths>`.
pub(super) fn raw_jpeg_companion_map(paths: &[PathBuf]) -> HashMap<PathBuf, Vec<PathBuf>> {
    let mut raws: HashMap<(PathBuf, String), PathBuf> = HashMap::new();
    for p in paths {
        if let Some(key) = companion_key(p, CompanionKind::Raw) {
            raws.entry(key).or_insert_with(|| p.clone());
        }
    }
    let mut map: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    if raws.is_empty() {
        return map;
    }
    for p in paths {
        if let Some(key) = companion_key(p, CompanionKind::Jpeg) {
            if let Some(raw_path) = raws.get(&key) {
                map.entry(raw_path.clone()).or_default().push(p.clone());
            }
        }
    }
    map
}

pub(super) struct View {
    pub(super) filter: Filter,
    pub(super) sort: Sort,
    pub(super) search: String,
    pub(super) stack_raw_jpeg: bool,
    pub(super) visible: Vec<usize>,
    // Cover photo index -> (group id, matching frame count, expanded).
    pub(super) burst_stacks: HashMap<usize, (u32, usize, bool)>,
    cached: Option<(Filter, Sort, u64, String, bool)>,
    positions: Vec<usize>,
    has_raw_companion: Vec<bool>,
    hidden_companion: Vec<bool>,
    companion_pair_count: usize,
    pub(super) hidden_selected: Option<usize>,
    pub(super) first_selected: [usize; 3],
}

impl Default for View {
    fn default() -> Self {
        Self {
            filter: Filter::default(),
            sort: Sort::default(),
            search: String::new(),
            stack_raw_jpeg: true,
            visible: Vec::new(),
            burst_stacks: HashMap::new(),
            cached: None,
            positions: Vec::new(),
            has_raw_companion: Vec::new(),
            hidden_companion: Vec::new(),
            companion_pair_count: 0,
            hidden_selected: None,
            first_selected: [0; 3],
        }
    }
}

impl View {
    pub(super) fn has_companion_pairs(&self) -> bool {
        self.companion_pair_count > 0
    }

    pub(super) fn is_stacked_raw(&self, index: usize) -> bool {
        self.stack_raw_jpeg && self.has_raw_companion.get(index).copied().unwrap_or(false)
    }

    pub(super) fn position(&self, index: usize) -> Option<usize> {
        self.positions
            .get(index)
            .copied()
            .filter(|&pos| pos != usize::MAX)
    }

    pub(super) fn refresh(&mut self, doc: &Document, culling: &CullingState) {
        let query = self.search.trim().to_lowercase();
        let key = (
            self.filter,
            self.sort,
            culling.revision,
            query.clone(),
            self.stack_raw_jpeg,
        );
        if self.cached.as_ref() == Some(&key) && self.positions.len() == doc.project.photos.len() {
            return;
        }
        let photos = &doc.project.photos;
        self.has_raw_companion.clear();
        self.has_raw_companion.resize(photos.len(), false);
        self.hidden_companion.clear();
        self.hidden_companion.resize(photos.len(), false);
        self.companion_pair_count = 0;

        let mut raw_by_key: HashMap<(PathBuf, String), usize> = HashMap::new();
        for (i, photo) in photos.iter().enumerate() {
            if let Some(key) = companion_key(&photo.path, CompanionKind::Raw) {
                raw_by_key.entry(key).or_insert(i);
            }
        }
        if !raw_by_key.is_empty() {
            for (i, photo) in photos.iter().enumerate() {
                if let Some(key) = companion_key(&photo.path, CompanionKind::Jpeg) {
                    if let Some(&raw_idx) = raw_by_key.get(&key) {
                        self.has_raw_companion[raw_idx] = true;
                        self.hidden_companion[i] = true;
                        self.companion_pair_count += 1;
                    }
                }
            }
        }

        self.visible.clear();
        self.visible.extend((0..photos.len()).filter(|&i| {
            if self.stack_raw_jpeg && self.hidden_companion[i] {
                return false;
            }
            let base_ok = match self.filter {
                Filter::All => true,
                Filter::Starred => doc.rating(i) > 0,
                Filter::RatingAtLeast(min) => doc.rating(i) >= min,
                Filter::Edited => super::tiles::is_photo_edited(&photos[i]),
                Filter::Flag(flag) => Flag::get(doc, i) == flag,
            };
            let query_ok = query.is_empty()
                || photos[i]
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_lowercase()
                    .contains(&query);
            base_ok && query_ok && culling.matches_photo(&photos[i].path)
        }));
        if culling.group_bursts {
            match self.sort {
                Sort::Name => self.visible.sort_by_cached_key(|&i| {
                    (
                        culling.burst_sort_key(&photos[i].path),
                        photos[i]
                            .path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase(),
                    )
                }),
                Sort::Rating => self.visible.sort_by_cached_key(|&i| {
                    (
                        culling.burst_sort_key(&photos[i].path),
                        std::cmp::Reverse(doc.rating(i)),
                    )
                }),
                Sort::Order => self
                    .visible
                    .sort_by_cached_key(|&i| (culling.burst_sort_key(&photos[i].path), i)),
            }
        } else {
            match self.sort {
                Sort::Name => self.visible.sort_by_cached_key(|&i| {
                    photos[i]
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_lowercase()
                }),
                Sort::Rating => self
                    .visible
                    .sort_by_cached_key(|&i| std::cmp::Reverse(doc.rating(i))),
                Sort::Order => (),
            }
        }
        self.collapse_matching_bursts(photos, culling);
        self.positions.clear();
        self.positions.resize(photos.len(), usize::MAX);
        for (pos, &index) in self.visible.iter().enumerate() {
            self.positions[index] = pos;
        }
        self.hidden_selected = None;
        self.cached = Some(key);
    }

    // Grouped photos are already ordered by group and rank. Pick the best remaining
    // frame, even when the original rank 1 was filtered out or removed.
    pub(super) fn collapse_matching_bursts(&mut self, photos: &[PhotoEntry], culling: &CullingState) {
        self.burst_stacks.clear();
        if !culling.collapse_bursts {
            return;
        }
        let mut cover = None;
        self.visible.retain(|&i| {
            let Some(gid) = culling.get(&photos[i].path).and_then(|r| r.group_id) else {
                return true;
            };
            match cover {
                Some((previous, first)) if previous == gid => {
                    // A singleton has nothing to expand, so add its badge only on the second match.
                    let stack = self.burst_stacks.entry(first).or_insert_with(|| {
                        (gid, 1, culling.expanded_bursts.contains(&gid))
                    });
                    stack.1 += 1;
                    stack.2
                }
                _ => {
                    cover = Some((gid, i));
                    true
                }
            }
        });
    }
}

impl Filmstrip {
    pub fn is_filtered(&self) -> bool {
        self.view.filter != Filter::All
            || !self.view.search.trim().is_empty()
            || self.culling.filter != super::culling::AiCullingFilter::All
    }

    pub fn reset_filter(&mut self) {
        if self.view.filter != Filter::All
            || !self.view.search.trim().is_empty()
            || self.culling.filter != super::culling::AiCullingFilter::All
        {
            self.view.filter = Filter::All;
            self.view.search.clear();
            self.culling.set_filter(super::culling::AiCullingFilter::All);
            self.view.cached = None;
            self.reveal = true;
        }
    }

    pub(super) fn invalidate_view(&mut self, affected: impl Fn(Filter, Sort) -> bool) {
        // A collapsed strip can change controls without rebuilding its cached order.
        if self
            .view
            .cached
            .as_ref()
            .is_some_and(|(filter, sort, _, _, _)| affected(*filter, *sort))
        {
            self.view.cached = None;
        }
    }

    pub fn set_rating_many(&mut self, doc: &mut Document, indices: &[usize], rating: u8) -> usize {
        let mut changed = 0;
        for &index in indices {
            if index >= doc.project.photos.len() {
                continue;
            }
            let before = doc.rating(index);
            doc.set_rating(index, rating);
            if doc.rating(index) != before {
                changed += 1;
            }
        }
        if changed > 0 {
            self.invalidate_view(|filter, sort| {
                matches!(filter, Filter::Starred | Filter::RatingAtLeast(_)) || sort == Sort::Rating
            });
        }
        changed
    }

    pub fn set_flag_many(&mut self, doc: &mut Document, indices: &[usize], flag: Flag) -> usize {
        let value = match flag {
            Flag::Picked => "picked",
            Flag::Pending => "pending",
            Flag::Rejected => "rejected",
        };
        let mut changed = 0;
        for &index in indices {
            if index >= doc.project.photos.len() || Flag::get(doc, index) == flag {
                continue;
            }
            let Some(key) = doc.project.photos[index].path.to_str().map(str::to_owned) else {
                continue;
            };
            let meta = doc
                .project
                .meta
                .entry(key)
                .or_insert_with(|| serde_json::json!({}));
            if let Some(obj) = meta.as_object_mut() {
                obj.insert("flag".into(), value.into());
                changed += 1;
            }
        }
        if changed > 0 {
            self.invalidate_view(|filter, _| matches!(filter, Filter::Flag(_)));
        }
        changed
    }

    pub(super) fn set_flag(
        &mut self,
        doc: &mut Document,
        index: usize,
        flag: Flag,
    ) -> Option<Action> {
        (self.set_flag_many(doc, &[index], flag) > 0).then_some(Action::Changed)
    }
}
