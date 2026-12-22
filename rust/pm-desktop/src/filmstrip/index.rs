use super::{Action, Document, Filmstrip, Palette};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Flag {
    Picked,
    Pending,
    Rejected,
}

impl Flag {
    pub(super) const ALL: [Self; 3] = [Self::Picked, Self::Pending, Self::Rejected];

    pub(super) fn get(doc: &Document, index: usize) -> Self {
        let key = doc.project.photos[index].path.to_str();
        match key
            .and_then(|k| doc.project.meta.get(k))
            .and_then(|m| m.get("flag")?.as_str())
        {
            Some("picked") => Self::Picked,
            Some("rejected") => Self::Rejected,
            _ => Self::Pending,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Picked => "入选",
            Self::Pending => "待定",
            Self::Rejected => "淘汰",
        }
    }

    pub(super) fn color(self, p: Palette) -> egui::Color32 {
        match self {
            Self::Picked => p.success,
            Self::Pending => p.accent,
            Self::Rejected => p.danger,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Filter {
    #[default]
    All,
    Starred,
    Flag(Flag),
}

impl Filter {
    pub(super) const ALL: [Self; 5] = [
        Self::All,
        Self::Starred,
        Self::Flag(Flag::Picked),
        Self::Flag(Flag::Pending),
        Self::Flag(Flag::Rejected),
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::All => "所有",
            Self::Starred => "已星标",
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
        match self {
            Self::Name => "文件名",
            Self::Order => "导入顺序",
            Self::Rating => "评分",
        }
    }
}

#[derive(Default)]
pub(super) struct View {
    pub(super) filter: Filter,
    pub(super) sort: Sort,
    pub(super) visible: Vec<usize>,
    cached: Option<(Filter, Sort)>,
    positions: Vec<usize>,
    pub(super) hidden_selected: Option<usize>,
    pub(super) first_selected: [usize; 3],
}

impl View {
    pub(super) fn position(&self, index: usize) -> Option<usize> {
        self.positions
            .get(index)
            .copied()
            .filter(|&pos| pos != usize::MAX)
    }

    pub(super) fn refresh(&mut self, doc: &Document) {
        let key = (self.filter, self.sort);
        if self.cached == Some(key) && self.positions.len() == doc.project.photos.len() {
            return;
        }
        let photos = &doc.project.photos;
        self.visible.clear();
        self.visible
            .extend((0..photos.len()).filter(|&i| match self.filter {
                Filter::All => true,
                Filter::Starred => doc.rating(i) > 0,
                Filter::Flag(flag) => Flag::get(doc, i) == flag,
            }));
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
        self.positions.clear();
        self.positions.resize(photos.len(), usize::MAX);
        for (pos, &index) in self.visible.iter().enumerate() {
            self.positions[index] = pos;
        }
        self.hidden_selected = None;
        self.cached = Some(key);
    }
}

impl Filmstrip {
    pub(super) fn invalidate_view(&mut self, affected: impl Fn(Filter, Sort) -> bool) {
        // A collapsed strip can change controls without rebuilding its cached order.
        if self
            .view
            .cached
            .is_some_and(|(filter, sort)| affected(filter, sort))
        {
            self.view.cached = None;
        }
    }

    pub(super) fn set_flag(
        &mut self,
        doc: &mut Document,
        index: usize,
        flag: Flag,
    ) -> Option<Action> {
        if Flag::get(doc, index) == flag {
            return None;
        }
        let key = doc.project.photos[index].path.to_str()?;
        let meta = doc
            .project
            .meta
            .entry(key)
            .or_insert_with(|| serde_json::json!({}));
        let value = match flag {
            Flag::Picked => "picked",
            Flag::Pending => "pending",
            Flag::Rejected => "rejected",
        };
        meta.as_object_mut()?.insert("flag".into(), value.into());
        self.invalidate_view(|filter, _| matches!(filter, Filter::Flag(_)));
        Some(Action::Changed)
    }
}
