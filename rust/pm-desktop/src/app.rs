mod ai_remove;
mod chrome;
mod dialogs;
mod feedback;
mod files;
mod framing;
mod manual;
mod panels;
mod preparation;
mod preset_picker;
mod preview;
mod properties;
mod rail;
mod session;
mod ui;
mod workspace;

use session::{Activity, Adjustment, PhotoSession};

use crate::{
    canvas::Canvas,
    export::Export,
    filmstrip::Filmstrip,
    library::{self, Command, Document, Library},
    masks::Masks,
    render::{self, Event, Target, Worker},
    tools::{self, Tool, Tools},
};
use anyhow::Result;
use pm_engine::project::{
    self,
    history::{EditorSnapshot, HistoryAction},
    PhotoEntry,
};
use pm_sdk::LoadedPhotoInfo;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, PartialEq)]
enum Leave {
    Library,
    Project(PathBuf),
    Quit,
}

enum FileResult {
    Open(Box<Document>),
    Append(Vec<PathBuf>),
    Refresh,
    Saved { version: u64, photos: usize },
}

pub struct Desktop {
    library: Library,
    doc: Option<Document>,
    file_op: Option<mpsc::Receiver<Result<FileResult>>>,
    modified: u64,
    saved: u64,
    leave: Option<Leave>,
    error: Option<String>,
    notice: String,
    export: Export,
    strip: Filmstrip,
    // Drop the photo's analysis interest before Worker joins the inference thread.
    editor: PhotoSession,
    worker: Worker,
    display: crate::display::Display,
    presented: Option<(u64, u64, Instant)>,
    workspace: workspace::Workspace,
}

impl Desktop {
    pub fn new(
        ctx: egui::Context,
        paths: Vec<PathBuf>,
        gpu: egui_wgpu::RenderState,
    ) -> Result<Self> {
        let mut app = Self {
            library: Library::default(),
            doc: None,
            file_op: None,
            modified: 0,
            saved: 0,
            leave: None,
            error: None,
            notice: String::new(),
            export: Export::default(),
            strip: Filmstrip::default(),
            worker: Worker::new(ctx.clone(), gpu.clone())?,
            display: crate::display::Display::new(gpu),
            presented: None,
            editor: PhotoSession::default(),
            workspace: workspace::Workspace::default(),
        };
        if paths.is_empty() {
            app.library.refresh();
        } else {
            app.open_paths(&ctx, paths);
        }
        Ok(app)
    }

    pub fn take_present(&mut self) -> Option<(u64, u64, Instant)> {
        self.presented.take()
    }

    fn photo(&self) -> Option<&PhotoEntry> {
        self.doc.as_ref()?.project.photos.get(self.editor.index)
    }
    fn dirty(&self) -> bool {
        self.saved != self.modified
            || self.editor.gesture
            || self.editor.tool_pending
            || self.editor.ai_remove.is_busy()
    }
}
