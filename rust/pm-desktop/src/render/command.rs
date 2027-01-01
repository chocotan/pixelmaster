//! Messages exchanged with the preview worker and the window.
use super::{
    AiRemoveDelivery, Frame, InstalledAnalysis, LocalAiMaskDelivery, LocalAiMaskRequest,
    OverlayKey, Target,
};
use crate::{models, tools};
use anyhow::Result;
use pm_engine::project::PhotoEntry;
use pm_sdk::Recipe;
use std::{
    sync::{mpsc, Arc},
    time::Instant,
};

pub(super) struct Envelope {
    pub(super) trace_id: u64,
    pub(super) queued_at: Instant,
    pub(super) cmd: Command,
}

pub enum Command {
    CheckBeauty(mpsc::Sender<models::BeautyAvailability>),
    CheckAiRemove(mpsc::Sender<models::AiRemoveAvailability>),
    Geometry {
        source: u64,
        recipe: Box<Recipe>,
        mode: crate::composition::Auto,
        reply: mpsc::Sender<Result<pm_engine::auto_geometry::AutoPerspective>>,
    },
    Render {
        trace_id: u64,
        seq: u64,
        target: Target,
        photo: Box<PhotoEntry>,
        restore: bool,
        start: Instant,
    },
    Overlay {
        key: OverlayKey,
        photo: Box<PhotoEntry>,
    },
    LiquifyBase {
        key: crate::display::LiquifyBaseKey,
        target: Target,
        photo: Box<PhotoEntry>,
    },
    Tool {
        source: u64,
        photo: Box<PhotoEntry>,
        action: tools::Action,
    },
    Sample {
        source: u64,
        recipe: Box<Recipe>,
        uv: [f64; 2],
        raw: bool,
        reply: mpsc::Sender<Result<[f32; 3]>>,
    },
    SampleDepth {
        source: u64,
        recipe: Box<Recipe>,
        uv: [f64; 2],
        reply: mpsc::Sender<Result<f32>>,
    },
    LocalAiMask {
        source: u64,
        photo: Box<PhotoEntry>,
        request: LocalAiMaskRequest,
        reply: mpsc::Sender<Result<LocalAiMaskDelivery>>,
    },
    TrimIdle {
        aggressive: bool,
    },
    Prewarm,
    Close,
}

pub enum Event {
    Analysis(u64, pm_sdk::CancellationToken, Result<InstalledAnalysis>),
    PreviewAnalysis(u64, pm_sdk::CancellationToken, Result<InstalledAnalysis>),
    PreliminaryRender(u64, Target, Box<Frame>),
    Render(u64, Target, Result<Box<Frame>>),
    RenderCancelled(u64, Target),
    Overlay(OverlayKey, Result<Option<Arc<egui::ColorImage>>>),
    LiquifyBase(crate::display::LiquifyBaseKey, Result<egui::ColorImage>),
    Tool(u64, Result<serde_json::Value>),
    AiRemove(u64, u64, Result<AiRemoveDelivery>),
}

impl Command {
    /// Background checks and trimming stay out of the interactive command trace.
    pub(super) fn trace_name(&self) -> Option<&'static str> {
        Some(match self {
            Self::CheckBeauty(_) | Self::CheckAiRemove(_) | Self::TrimIdle { .. } => return None,
            Self::Geometry { .. } => "Geometry",
            Self::Overlay { .. } => "Overlay",
            Self::Render { .. } => "Render",
            Self::LiquifyBase { .. } => "LiquifyBase",
            Self::Tool { .. } => "Tool",
            Self::Sample { .. } => "Sample",
            Self::SampleDepth { .. } => "SampleDepth",
            Self::LocalAiMask { .. } => "LocalAiMask",
            Self::Prewarm => "Prewarm",
            Self::Close => "Close",
        })
    }
}
