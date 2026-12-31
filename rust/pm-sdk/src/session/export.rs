//! Thin Session export facade; ExportHandler owns the export request workflow.
use crate::{ExportDeliveryOptions, ExportOptions, ExportResult, Recipe, Session};
use anyhow::Result;

mod handler;
mod overlay;
use handler::ExportHandler;

impl Session {
    pub fn export(&mut self, recipe: &Recipe, options: ExportOptions) -> Result<ExportResult> {
        ExportHandler::handle(self, recipe, options)
    }

    pub fn export_with_max_edge(
        &mut self,
        recipe: &Recipe,
        options: ExportOptions,
        max_long_edge: Option<u32>,
    ) -> Result<ExportResult> {
        ExportHandler::handle_with_delivery(
            self,
            recipe,
            options,
            ExportDeliveryOptions {
                max_long_edge,
                ..Default::default()
            },
        )
    }

    pub fn export_with_delivery(
        &mut self,
        recipe: &Recipe,
        options: ExportOptions,
        delivery: ExportDeliveryOptions,
    ) -> Result<ExportResult> {
        ExportHandler::handle_with_delivery(self, recipe, options, delivery)
    }
}
