//! Thin Session export facade; ExportHandler owns the export request workflow.
use crate::{ExportOptions, ExportResult, Recipe, Session};
use anyhow::Result;

mod handler;
use handler::ExportHandler;

impl Session {
    pub fn export(&mut self, recipe: &Recipe, options: ExportOptions) -> Result<ExportResult> {
        ExportHandler::handle(self, recipe, options)
    }
}
