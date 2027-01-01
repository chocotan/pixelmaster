//! Validate and record all target edits on private copies before replacing any document photo.
use super::{Desktop, EditorSnapshot, LoadedPhotoInfo, PhotoEntry, PhotoSession};
use anyhow::{Context, Result};
use std::sync::{Arc, Weak};
use std::time::Instant;

/// A history cursor can be reused after undo, history eviction or removal of an earlier photo.
/// Only the exact step produced by this batch is eligible for batch undo.
pub(super) struct BatchStep {
    pub index: usize,
    snapshot: Weak<EditorSnapshot>,
}

impl BatchStep {
    fn current(index: usize, photo: &PhotoEntry) -> Option<Self> {
        let step = photo.history.steps().get(photo.history.cursor())?;
        Some(Self {
            index,
            snapshot: Arc::downgrade(&step.snapshot),
        })
    }

    pub fn matches(&self, photo: &PhotoEntry) -> bool {
        let history = &photo.history;
        history.can_undo()
            && history
                .steps()
                .get(history.cursor())
                .is_some_and(|step| self.snapshot.as_ptr() == Arc::as_ptr(&step.snapshot))
    }
}

pub(super) struct BatchUndo {
    pub id: u64,
    pub label: String,
    pub entries: Vec<BatchStep>,
    // A selected but unchanged photo need not have a history at all. It can
    // trigger the batch undo until the user edits it or changes sources.
    unchanged_active: Option<(u64, u64)>,
}

impl BatchUndo {
    pub fn applies_to(&self, editor: &PhotoSession, photo: &PhotoEntry) -> bool {
        self.unchanged_active == Some((editor.source, editor.edit))
            || self
                .entries
                .iter()
                .any(|step| step.index == editor.index && step.matches(photo))
    }
}

pub(super) struct BatchOutcome {
    pub changed: usize,
    pub active_updated: bool,
    pub undo_id: Option<u64>,
}

impl Desktop {
    pub(super) fn apply_photo_edits(
        &mut self,
        targets: &[usize],
        label: &str,
        mut edit: impl FnMut(usize, &mut PhotoEntry, Option<&LoadedPhotoInfo>) -> Result<()>,
    ) -> Result<BatchOutcome> {
        let doc = self.doc.as_mut().context(crate::i18n::tr("工程已关闭"))?;
        let photos = &mut doc.project.photos;
        let mut staged = Vec::new();
        let mut seen = std::collections::HashSet::with_capacity(targets.len());
        for &index in targets {
            if !seen.insert(index) {
                continue;
            }
            let mut photo = photos
                .get(index)
                .context(crate::i18n::tr("目标照片已移除"))?
                .clone();
            let before = photo.editor_snapshot();
            let info = self
                .editor
                .info
                .as_ref()
                .filter(|_| index == self.editor.index);
            edit(index, &mut photo, info)
                .and_then(|()| crate::render::recipe(&photo).validate())
                .with_context(|| photo.path.display().to_string())?;
            let after = photo.editor_snapshot();
            if photo
                .history
                .record(before, after, Some(label))
                .with_context(|| photo.path.display().to_string())?
            {
                let step =
                    BatchStep::current(index, &photo).context("batch history step missing")?;
                staged.push((step, photo));
            }
        }

        let changed = staged.len();
        let mut entries = Vec::with_capacity(changed);
        let mut active_updated = false;
        for (step, photo) in staged {
            if step.index == self.editor.index {
                self.editor.committed = Some(photo.editor_snapshot());
                active_updated = true;
            }
            photos[step.index] = photo;
            entries.push(step);
        }
        let unchanged_active = (!active_updated && seen.contains(&self.editor.index))
            .then_some((self.editor.source, self.editor.edit));
        if active_updated {
            self.refresh_batch_edit();
        }
        self.modified += changed as u64;
        let undo_id = (changed > 0 && (seen.len() > 1 || !active_updated)).then(|| {
            let id = self.workspace.tasks.next_undo_id();
            self.workspace.last_batch_undo = Some(BatchUndo {
                id,
                label: label.to_owned(),
                entries,
                unchanged_active,
            });
            id
        });
        Ok(BatchOutcome {
            changed,
            active_updated,
            undo_id,
        })
    }

    pub(super) fn refresh_batch_edit(&mut self) {
        self.editor.edit += 1;
        self.editor.changed_at = Some(Instant::now());
        if let Some(photo) = self
            .doc
            .as_ref()
            .and_then(|doc| doc.project.photos.get(self.editor.index))
        {
            self.editor.masks.restore_edit_state(photo);
        }
        self.editor.restore_tools = true;
        self.editor.sync_tools = true;
        self.editor.canvas.original = false;
        self.error = None;
    }
}
