//! Batch settings and source measurements use the same ordered set of groups.
//! A group index is local to this dialog and never serialized.
use crate::i18n::tr;
use pm_engine::project::LocalMaskSyncReport;
use std::ops::{Index, IndexMut};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SyncGroup {
    WhiteBalance,
    Color,
    Tone,
    Curves,
    Details,
    LocalMasks,
    Skin,
    Makeup,
    Reshape,
}

impl SyncGroup {
    pub(super) const GLOBAL: [Self; 5] = [
        Self::WhiteBalance,
        Self::Color,
        Self::Tone,
        Self::Curves,
        Self::Details,
    ];
    pub(super) const ALL: [Self; 9] = [
        Self::WhiteBalance,
        Self::Color,
        Self::Tone,
        Self::Curves,
        Self::Details,
        Self::LocalMasks,
        Self::Skin,
        Self::Makeup,
        Self::Reshape,
    ];

    pub(super) fn title(self) -> &'static str {
        tr(match self {
            Self::WhiteBalance => "白平衡",
            Self::Color => "颜色",
            Self::Tone => "影调",
            Self::Curves => "曲线",
            Self::Details => "细节与特效",
            Self::LocalMasks => "局部蒙版",
            Self::Skin => "美肤去瑕与 3D 打光",
            Self::Makeup => "妆容与发色",
            Self::Reshape => "面部重塑与美体",
        })
    }

    fn summary(self) -> &'static str {
        match self {
            Self::Skin => tr("人像美肤"),
            Self::Reshape => tr("面部与美体塑形"),
            _ => self.title(),
        }
    }

    pub(super) fn tooltip(self) -> Option<&'static str> {
        Some(tr(match self {
            Self::LocalMasks => "同步 AI 主体、背景、天空、渐变与范围蒙版（目标图动态重算；自动跳过手绘笔触与单人蒙版）",
            Self::Skin => "磨皮、祛斑祛痘、祛纹、眼部、牙齿、头发柔顺/去碎发、手足美化、衣服去褶皱、3D 人像打光",
            Self::Makeup => "妆容主题/口红/腮红/美瞳、发色、眼神光",
            Self::Reshape => "瘦脸、五官微调与美体塑形（不同人物/角度建议按需勾选）",
            _ => return None,
        }))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::app) struct GroupValues<T>([T; SyncGroup::ALL.len()]);

impl<T> Index<SyncGroup> for GroupValues<T> {
    type Output = T;
    fn index(&self, group: SyncGroup) -> &T {
        &self.0[group as usize]
    }
}

impl<T> IndexMut<SyncGroup> for GroupValues<T> {
    fn index_mut(&mut self, group: SyncGroup) -> &mut T {
        &mut self.0[group as usize]
    }
}

pub(in crate::app) type SyncGroups = GroupValues<bool>;

impl SyncGroups {
    pub(super) fn all() -> Self {
        Self([true; SyncGroup::ALL.len()])
    }
    pub(super) fn any(self) -> bool {
        self.0.contains(&true)
    }
    pub(super) fn includes_global(self) -> bool {
        SyncGroup::GLOBAL.into_iter().any(|group| self[group])
    }
    pub(super) fn summary_labels(self) -> Vec<&'static str> {
        SyncGroup::ALL
            .into_iter()
            .filter(|&group| self[group])
            .map(SyncGroup::summary)
            .collect()
    }
}

/// Modified groups are measured against the source format's editing baseline.
/// A photo-bound mask is an edit even when it cannot be copied.
#[derive(Default)]
pub(super) struct GroupCounts {
    pub(super) modified: GroupValues<usize>,
    pub(super) masks: LocalMaskSyncReport,
}

impl GroupCounts {
    pub(super) fn is_empty(&self) -> bool {
        self.modified.0.iter().all(|&n| n == 0)
    }

    pub(super) fn default_safe_selection(&self) -> SyncGroups {
        use SyncGroup::*;
        let mut groups = SyncGroups::default();
        for group in SyncGroup::ALL {
            groups[group] = match group {
                // Body/face shape changes are always opt-in in the dialog.
                Reshape => false,
                LocalMasks => self.masks.syncable_count() > 0,
                _ => self.modified[group] > 0,
            };
        }
        if self.is_empty() {
            // An unedited source can reset a target's global adjustments.
            for group in SyncGroup::GLOBAL {
                groups[group] = true;
            }
        }
        groups
    }

    pub(super) fn has_unmodified_checked(&self, selected: SyncGroups) -> bool {
        SyncGroup::ALL
            .into_iter()
            .any(|group| selected[group] && self.modified[group] == 0)
    }
}
