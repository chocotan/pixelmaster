//! Dedicated lock-free `pm-ai-remove` background worker thread.
//!
//! Runs SAM 2, Depth Anything V2, YOLOv8n-Pose, and Big-LaMa completely outside
//! the shared `Renderer` mutex using a 3-phase protocol:
//!   1. Prepare (short `Renderer` lock): render reference RGB + protect mask + HD ROIs
//!   2. Run (lock-free): `pm_sdk::AiRemoveWorker::execute` honoring `CancellationToken`
//!   3. Commit (short `Renderer` lock, only when patches/repair mutated): write patches
//!      to `Session::tools.repair` and export updated `manualRepair` snapshot.

use super::{overlay_image, recipe, Event, Foreground, Renderer};
use crate::tools;
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_sdk::{AiRemoveRequest, AiRemoveWorker, CancellationToken, ScoredPerson};
use std::{
    sync::{mpsc, Arc, Mutex},
    thread,
};

pub struct AiRemoveDelivery {
    pub overlay: Option<Arc<egui::ColorImage>>,
    pub has_mask: bool,
    pub object_iou: Option<f32>,
    pub candidates: Option<Vec<ScoredPerson>>,
    pub depth_used: Option<bool>,
    pub repair_changed: bool,
    pub updated_tool_state: Option<serde_json::Value>,
    pub repair_count: usize,
    pub ai_patch_count: usize,
    pub has_recent_ai_patch: bool,
}

pub(super) enum Msg {
    Run {
        source: u64,
        seq: u64,
        photo: Box<PhotoEntry>,
        restore_tools: bool,
        request: AiRemoveRequest,
        cancel: CancellationToken,
    },
    ResetPhoto,
    UnloadHeavy,
}

pub(super) fn start(
    ctx: egui::Context,
    shared: Arc<Mutex<Renderer>>,
    latest: Arc<Foreground>,
    events: mpsc::Sender<Event>,
) -> Result<(mpsc::Sender<Msg>, thread::JoinHandle<()>)> {
    let (send, rx) = mpsc::channel::<Msg>();
    let handle = thread::Builder::new()
        .name("pm-ai-remove".into())
        .stack_size(8 << 20)
        .spawn(move || {
            let mut worker = AiRemoveWorker::new();
            for msg in rx {
                match msg {
                    Msg::ResetPhoto => {
                        worker.reset_photo();
                    }
                    Msg::UnloadHeavy => {
                        worker.unload_heavy_models();
                    }
                    Msg::Run {
                        source,
                        seq,
                        photo,
                        restore_tools,
                        request,
                        cancel,
                    } => {
                        if latest.current() != source || cancel.is_cancelled() {
                            continue;
                        }
                        let result = run_one(
                            &mut worker,
                            &shared,
                            &latest,
                            source,
                            &photo,
                            restore_tools,
                            request,
                            &cancel,
                        );
                        if latest.current() != source || cancel.is_cancelled() {
                            continue;
                        }
                        if events.send(Event::AiRemove(source, seq, result)).is_err() {
                            break;
                        }
                        ctx.request_repaint();
                    }
                }
            }
            worker.reset_all();
        })?;
    Ok((send, handle))
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    worker: &mut AiRemoveWorker,
    shared: &Mutex<Renderer>,
    latest: &Foreground,
    source: u64,
    photo: &PhotoEntry,
    restore_tools: bool,
    request: AiRemoveRequest,
    cancel: &CancellationToken,
) -> Result<AiRemoveDelivery> {
    let rec = recipe(photo);

    if request.is_fast_session_only() {
        let res = {
            let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
            ensure!(
                renderer.source == source && latest.current() == source && !cancel.is_cancelled(),
                "照片已切换，操作已取消"
            );
            let session = renderer.session.as_mut().context("照片未就绪")?;
            if restore_tools {
                tools::restore(session, photo)?;
            }
            session.execute_ai_remove_session_only(&rec, &request)?
        };
        let updated_tool_state = if res.repair_changed {
            Some(tools::pack_repair_state(
                &photo.tool_state,
                res.exported_repair_state,
            )?)
        } else {
            None
        };
        return Ok(AiRemoveDelivery {
            overlay: None,
            has_mask: res.has_mask,
            object_iou: res.object_iou,
            candidates: res.candidates,
            depth_used: res.depth_used,
            repair_changed: res.repair_changed,
            updated_tool_state,
            repair_count: res.repair_count,
            ai_patch_count: res.ai_patch_count,
            has_recent_ai_patch: res.has_recent_ai_patch,
        });
    }

    // Phase 1 (short lock): snapshot reference RGB, protect masks, and planned HD ROIs.
    let prepared = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            renderer.source == source && latest.current() == source && !cancel.is_cancelled(),
            "照片已切换，操作已取消"
        );
        let session = renderer.session.as_mut().context("照片未就绪")?;
        if restore_tools {
            tools::restore(session, photo)?;
        }
        let hd_roi_rects = if request.needs_hd_rois().is_some() {
            let (mw, mh) = session.ai_remove_mask_dimensions_for_recipe(&rec)?;
            let protect = match &request {
                AiRemoveRequest::EraseObject {
                    subject_protect,
                    outer_edge_optimize,
                    ..
                } => session.ai_remove_protect_mask_for_recipe(
                    &rec,
                    mw,
                    mh,
                    *subject_protect,
                    *outer_edge_optimize,
                ),
                _ => None,
            };
            worker.plan_hd_rois_for_request(&request, mw, mh, protect.as_ref())
        } else {
            Vec::new()
        };
        session.prepare_ai_remove(&rec, request, worker.cached_rgb_key(), &hd_roi_rects)?
    };

    // Phase 2 (completely lock-free): run ONNX inference / mask rasterization + overlay conversion.
    let mut outcome = worker.execute(prepared, cancel)?;
    ensure!(
        latest.current() == source && !cancel.is_cancelled(),
        "操作已取消"
    );
    let overlay = outcome
        .overlay
        .take()
        .map(|o| overlay_image(o.width, o.height, &o.rgba).map(Arc::new))
        .transpose()?;

    // Phase 3 (short lock ONLY when repair patches were produced or cleared).
    if outcome.patches_to_commit.is_some() || outcome.repair_cleared {
        let res = {
            let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
            ensure!(
                renderer.source == source && latest.current() == source && !cancel.is_cancelled(),
                "照片已切换，消除结果已放弃"
            );
            let session = renderer.session.as_mut().context("照片已关闭")?;
            session.commit_ai_remove(outcome)?
        };
        let updated_tool_state = if res.repair_changed {
            Some(tools::pack_repair_state(
                &photo.tool_state,
                res.exported_repair_state,
            )?)
        } else {
            None
        };
        Ok(AiRemoveDelivery {
            overlay,
            has_mask: res.has_mask,
            object_iou: res.object_iou,
            candidates: res.candidates,
            depth_used: res.depth_used,
            repair_changed: res.repair_changed,
            updated_tool_state,
            repair_count: res.repair_count,
            ai_patch_count: res.ai_patch_count,
            has_recent_ai_patch: res.has_recent_ai_patch,
        })
    } else {
        Ok(AiRemoveDelivery {
            overlay,
            has_mask: outcome.has_mask,
            object_iou: outcome.object_iou,
            candidates: outcome.candidates,
            depth_used: outcome.depth_used,
            repair_changed: false,
            updated_tool_state: None,
            repair_count: 0,
            ai_patch_count: 0,
            has_recent_ai_patch: false,
        })
    }
}
