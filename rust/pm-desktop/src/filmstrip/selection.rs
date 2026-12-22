use super::{Action, Filmstrip};
use egui::Ui;

impl Filmstrip {
    pub fn removed(&mut self, index: usize, active: usize, len: usize) {
        self.removing = Some(index);
        self.sync_selection(active, len);
        self.invalidate_view(|_, _| true);
        self.photo_count = len;
    }

    pub fn edit_target(&mut self, doc: &super::Document, active: usize) -> Option<usize> {
        self.view.refresh(doc);
        let order = &self.view.visible;
        if self.view.position(active).is_some() {
            return Some(active);
        }
        order
            .iter()
            .copied()
            .find(|i| self.selected.binary_search(i).is_ok())
            .or_else(|| order.first().copied())
    }

    pub fn adjacent(&mut self, doc: &super::Document, active: usize, next: bool) -> Option<usize> {
        self.view.refresh(doc);
        let order = &self.view.visible;
        match self.view.position(active) {
            Some(pos) if next => order.get(pos + 1),
            Some(pos) => order.get(pos.checked_sub(1)?),
            None if next => order.first(),
            None => order.last(),
        }
        .copied()
    }

    pub(super) fn sync_selection(&mut self, active: usize, len: usize) {
        let was_multiple = self.selected.len() > 1;
        // Only reindex after the owner actually removes the requested photo.
        if len != self.photo_count {
            self.view.hidden_selected = None;
            if let Some(removed) = self.removing.take() {
                if len + 1 == self.photo_count {
                    let start = self.selected.partition_point(|&i| i < removed);
                    if self.selected.get(start) == Some(&removed) {
                        self.selected.remove(start);
                    }
                    for i in &mut self.selected[start..] {
                        *i -= 1;
                    }
                }
            }
        }
        if self.selected.last().is_some_and(|&i| i >= len) {
            self.view.hidden_selected = None;
            self.selected
                .truncate(self.selected.partition_point(|&i| i < len));
        }
        if active < len {
            if let Err(pos) = self.selected.binary_search(&active) {
                self.view.hidden_selected = None;
                if was_multiple {
                    self.selected.insert(pos, active);
                } else {
                    self.selected.clear();
                    self.selected.push(active);
                }
            }
        }
    }

    // Merge a sorted Shift range into the already sorted selection, keeping overlaps once.
    fn add_range(&mut self, range: impl Iterator<Item = usize>) {
        let mut merged = Vec::with_capacity(self.selected.len() + range.size_hint().0);
        let mut existing = self.selected.iter().copied().peekable();
        for index in range {
            while let Some(i) = existing.next_if(|&i| i < index) {
                merged.push(i);
            }
            if existing.peek() != Some(&index) {
                merged.push(index);
            }
        }
        merged.extend(existing);
        debug_assert!(merged.windows(2).all(|pair| pair[0] < pair[1]));
        self.selected = merged;
    }

    pub(super) fn select(
        &mut self,
        ui: &Ui,
        active: usize,
        pos: usize,
        open: bool,
    ) -> Option<Action> {
        let order = &self.view.visible;
        self.view.hidden_selected = None;
        let index = order[pos];
        let mods = ui.input(|i| i.modifiers);
        ui.ctx().request_repaint();
        if !open && self.selected.binary_search(&active).is_ok() {
            if mods.ctrl || mods.command {
                if index != active {
                    match self.selected.binary_search(&index) {
                        Ok(i) => {
                            self.selected.remove(i);
                        }
                        Err(i) => self.selected.insert(i, index),
                    }
                }
                return None;
            }
            if mods.shift {
                if let Some(anchor) = self.view.position(active) {
                    let mut range = order[anchor.min(pos)..=anchor.max(pos)].to_vec();
                    range.sort_unstable();
                    self.add_range(range.into_iter());
                    return None;
                }
                // A hidden anchor cannot define a range in the filtered list.
            }
        }
        self.selected.clear();
        self.selected.push(index);
        self.reveal = true;
        Some(if open {
            Action::Open(index)
        } else {
            Action::Select(index)
        })
    }
}
