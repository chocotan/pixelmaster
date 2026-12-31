use super::{Document, Filmstrip, View};
use crate::i18n::{is_en, tr};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum BatchScope {
    Current,
    #[default]
    VisibleSelected,
    Selected,
    Picked,
    Filtered,
    Following,
    All,
}

impl BatchScope {
    pub const SCOPES: [Self; 7] = [
        Self::Current,
        Self::VisibleSelected,
        Self::Selected,
        Self::Picked,
        Self::Filtered,
        Self::Following,
        Self::All,
    ];

    pub fn label(self) -> &'static str {
        tr(match self {
            Self::Current => "当前照片",
            Self::VisibleSelected => "仅可见已选",
            Self::Selected => "已选照片",
            Self::Picked => "全部留用",
            Self::Filtered => "当前筛选结果",
            Self::Following => "当前照片之后",
            Self::All => "全工程",
        })
    }
}

#[derive(Clone, Copy)]
pub struct BatchView<'a> {
    doc: &'a Document,
    view: &'a View,
    selected: &'a [usize],
    total: usize,
    active: usize,
    active_selected: bool,
    hidden_selected: usize,
    picked_total: usize,
    picked_hidden: usize,
    exclude_source: bool,
}

impl Filmstrip {
    pub(super) fn hidden_selected(&mut self, doc: &Document) -> usize {
        self.view.refresh(doc, &self.culling);
        // The editor can replace the selection with a single photo on navigation.
        if self.selected.len() > 1 {
            if let Some(count) = self.view.hidden_selected {
                return count;
            }
        }
        // Keep a spare candidate because the sync source may occupy either preview slot.
        let mut first = [(usize::MAX, usize::MAX); 3];
        let mut count = 0;
        for &index in &self.selected {
            let position = self.view.position(index);
            count += usize::from(position.is_none());
            let mut item = (position.unwrap_or(usize::MAX), index);
            for slot in &mut first {
                if item < *slot {
                    std::mem::swap(slot, &mut item);
                }
            }
        }
        self.view.first_selected = first.map(|(_, index)| index);
        self.view.hidden_selected = Some(count);
        count
    }

    pub fn batch<'a>(&'a mut self, doc: &'a Document, active: usize) -> BatchView<'a> {
        let hidden_selected = self.hidden_selected(doc);
        let mut picked_total = 0usize;
        let mut picked_hidden = 0usize;
        for i in 0..doc.project.photos.len() {
            if super::Flag::get(doc, i) == super::Flag::Picked {
                picked_total += 1;
                if self.view.position(i).is_none() {
                    picked_hidden += 1;
                }
            }
        }
        BatchView {
            doc,
            view: &self.view,
            selected: &self.selected,
            total: doc.project.photos.len(),
            active,
            active_selected: self.selected.binary_search(&active).is_ok(),
            hidden_selected,
            picked_total,
            picked_hidden,
            exclude_source: false,
        }
    }
}

impl BatchView<'_> {
    pub fn excluding_source(mut self) -> Self {
        self.exclude_source = true;
        self
    }

    /// Pick the most intuitive default export scope: honor multi-selection if > 1 photo selected.
    pub fn smart_export_scope(&self) -> (BatchScope, bool) {
        if self.selected.len() > 1 {
            if self.counts(BatchScope::VisibleSelected).0 > 0 {
                (BatchScope::VisibleSelected, false)
            } else {
                (BatchScope::Selected, true)
            }
        } else {
            (BatchScope::Current, self.active_hidden())
        }
    }

    /// Pick the most intuitive default sync scope so the user rarely lands on a disabled `(0)` scope.
    pub fn smart_sync_scope(&self) -> (BatchScope, bool) {
        for scope in [
            BatchScope::VisibleSelected,
            BatchScope::Following,
            BatchScope::Filtered,
            BatchScope::All,
        ] {
            let (total, hidden) = self.counts(scope);
            if total > hidden {
                return (scope, false);
            }
        }
        if self.counts(BatchScope::Selected).0 > 0 {
            (BatchScope::Selected, true)
        } else if self.counts(BatchScope::All).0 > 0 {
            (BatchScope::All, true)
        } else {
            (BatchScope::VisibleSelected, false)
        }
    }

    pub fn selection_label(&self) -> String {
        if is_en() {
            let current = match (self.active_selected, self.active_hidden()) {
                (false, true) => " · Active unselected & hidden",
                (false, false) => " · Active unselected",
                (true, true) => " · Active hidden",
                (true, false) => "",
            };
            if self.hidden_selected > 0 {
                format!(
                    "{} selected ({} hidden){current}",
                    self.selected.len(),
                    self.hidden_selected
                )
            } else {
                format!("{} selected{current}", self.selected.len())
            }
        } else {
            let current = match (self.active_selected, self.active_hidden()) {
                (false, true) => " · 当前照片未选中且已隐藏",
                (false, false) => " · 当前照片未选中",
                (true, true) => " · 当前照片已隐藏",
                (true, false) => "",
            };
            if self.hidden_selected > 0 {
                format!(
                    "已选 {} 张，含 {} 张已隐藏{current}",
                    self.selected.len(),
                    self.hidden_selected
                )
            } else {
                format!("已选 {} 张{current}", self.selected.len())
            }
        }
    }

    fn active_hidden(&self) -> bool {
        self.view.position(self.active).is_none()
    }

    fn following(&self) -> &[usize] {
        self.view
            .position(self.active)
            .map_or(&[], |pos| &self.view.visible[pos + 1..])
    }

    /// Candidate count and hidden subset, excluding the source only when present.
    pub fn counts(&self, scope: BatchScope) -> (usize, usize) {
        let visible = self.view.visible.len();
        let active_is_picked = super::Flag::get(self.doc, self.active) == super::Flag::Picked;
        let (count, hidden, contains_active) = match scope {
            BatchScope::Current => (1, usize::from(self.active_hidden()), true),
            BatchScope::VisibleSelected => (
                self.selected.len() - self.hidden_selected,
                0,
                self.active_selected && !self.active_hidden(),
            ),
            BatchScope::Selected => (
                self.selected.len(),
                self.hidden_selected,
                self.active_selected,
            ),
            BatchScope::Picked => (self.picked_total, self.picked_hidden, active_is_picked),
            BatchScope::Filtered => (visible, 0, !self.active_hidden()),
            BatchScope::Following => (self.following().len(), 0, false),
            BatchScope::All => (self.total, self.total - visible, true),
        };
        let exclude = self.exclude_source && contains_active;
        (
            count - usize::from(exclude),
            hidden - usize::from(exclude && self.active_hidden()),
        )
    }

    pub fn empty_reason(&self, scope: BatchScope) -> &'static str {
        tr(if self.counts(scope).1 > 0 {
            "仅有隐藏照片。请勾选包含隐藏照片，或更换范围。"
        } else if self.view.visible.is_empty() {
            "当前筛选没有匹配照片。请更换范围或调整筛选。"
        } else if scope == BatchScope::Following {
            if self.active_hidden() {
                "当前照片已隐藏，无法确定后续顺序。请调整筛选。"
            } else {
                "当前照片已是可见顺序中的最后一张。"
            }
        } else if scope == BatchScope::VisibleSelected && self.counts(BatchScope::Selected).1 > 0 {
            "没有可见的已选目标。可切换到“已选照片”并勾选包含隐藏照片。"
        } else if self.exclude_source && scope == BatchScope::Filtered {
            "当前筛选中只有源片。请选择其他范围。"
        } else if self.exclude_source && scope == BatchScope::All {
            "工程中只有源片。请先导入其他照片。"
        } else if self.exclude_source {
            "没有其他已选目标。请多选照片或更换范围。"
        } else {
            "此范围没有可导出的照片。请选择其他范围。"
        })
    }

    pub fn indices(
        &self,
        scope: BatchScope,
        include_hidden: bool,
    ) -> impl Iterator<Item = usize> + '_ {
        let (candidates, all_range): (&[usize], Option<std::ops::Range<usize>>) = match scope {
            BatchScope::Current => (std::slice::from_ref(&self.active), None),
            BatchScope::VisibleSelected | BatchScope::Selected => (self.selected, None),
            BatchScope::Picked => (&[], Some(0..self.total)),
            BatchScope::Filtered | BatchScope::All => (&self.view.visible, None),
            BatchScope::Following => (self.following(), None),
        };
        let hidden = if scope == BatchScope::All && include_hidden {
            self.total
        } else {
            0
        };
        let doc = self.doc;
        candidates
            .iter()
            .copied()
            .chain(all_range.into_iter().flatten().filter(move |&i| {
                scope != BatchScope::Picked || super::Flag::get(doc, i) == super::Flag::Picked
            }))
            .filter(move |&i| {
                (include_hidden && scope != BatchScope::VisibleSelected)
                    || self.view.position(i).is_some()
            })
            .chain((0..hidden).filter(|&i| self.view.position(i).is_none()))
            .filter(|&i| !self.exclude_source || i != self.active)
    }

    pub fn preview(&self, scope: BatchScope, include_hidden: bool) -> [Option<usize>; 2] {
        let preview = Self {
            selected: &self.view.first_selected[..self.selected.len().min(3)],
            ..*self
        };
        let mut indices = preview.indices(scope, include_hidden);
        [indices.next(), indices.next()]
    }

    pub fn targets(&self, scope: BatchScope, include_hidden: bool) -> Vec<usize> {
        let mut targets: Vec<_> = self.indices(scope, include_hidden).collect();
        // Selection is stored in project order. Sort only the submitted selection.
        if matches!(scope, BatchScope::VisibleSelected | BatchScope::Selected) {
            targets.sort_by_key(|&i| self.view.position(i).unwrap_or(usize::MAX));
        }
        targets
    }
}
