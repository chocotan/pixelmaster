//! Model availability state machine, control enablement rules, and active-face sanitization.
use super::schema::{Control, Requirement};
use crate::{
    models::{Availability, BeautyAvailability},
    render::{Command, Worker},
};
use pm_engine::AdjustParams;
use std::sync::mpsc;

pub(super) enum Checks {
    Pending(mpsc::Receiver<BeautyAvailability>),
    Ready(BeautyAvailability),
    Failed(String),
}

impl Checks {
    pub(super) fn start(worker: &Worker) -> Self {
        let (send, recv) = mpsc::channel();
        match worker.submit(Command::CheckBeauty(send)) {
            Ok(()) => Self::Pending(recv),
            Err(err) => Self::Failed(err.to_string()),
        }
    }

    pub(super) fn recheck(&mut self, worker: &Worker) -> bool {
        if matches!(self, Self::Pending(_)) {
            return false;
        }
        *self = Self::start(worker);
        true
    }

    pub(super) fn poll(&mut self) {
        if let Self::Pending(recv) = self {
            match recv.try_recv() {
                Ok(result) => *self = Self::Ready(result),
                Err(mpsc::TryRecvError::Disconnected) => {
                    *self = Self::Failed("模型检查中断".into())
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
    }

    pub(super) fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    pub(super) fn is_pending(&self) -> bool {
        matches!(self, Self::Pending(_))
    }

    pub(super) fn failed_reason(&self) -> Option<&str> {
        match self {
            Self::Failed(reason) => Some(reason.as_str()),
            _ => None,
        }
    }

    pub(super) fn unavailable_count(&self) -> usize {
        match self {
            Self::Ready(map) => map
                .values()
                .filter(|a| !matches!(a, Availability::Available))
                .count(),
            _ => 0,
        }
    }

    pub(super) fn disabled_reason(&self, key: &str) -> Option<String> {
        match self {
            Self::Ready(map) => match map.get(key) {
                Some(Availability::Available) => None,
                Some(Availability::Unreviewed(reason)) => {
                    Some(format!("模型 {key} 校验失败 · {reason}"))
                }
                _ => Some(format!("缺少模型 retouch/{key}.onnx，请检查精修模型目录")),
            },
            Self::Failed(reason) => Some(reason.clone()),
            Self::Pending(_) => Some("正在检查美颜模型…".into()),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AvailabilityContext<'a> {
    pub(super) checks: &'a Checks,
    pub(super) ready: bool,
    pub(super) faces_count: u32,
}

impl AvailabilityContext<'_> {
    pub(super) fn is_enabled(&self, c: &Control, reason: Option<&str>) -> bool {
        (self.ready || c.requirement == Requirement::Face) && reason.is_none()
    }

    pub(super) fn unavailable(&self, c: &Control) -> Option<String> {
        unavailable(self.checks, self.faces_count, c)
    }

    pub(super) fn child_unavailable(
        &self,
        parent: &Control,
        child: &Control,
        p: &AdjustParams,
        parent_reason: &Option<String>,
    ) -> Option<String> {
        child_unavailable(self.checks, self.faces_count, parent, child, p, parent_reason)
    }

    pub(super) fn directional_bounds(&self, c: &Control) -> (f32, f32, Option<String>) {
        directional_bounds(self.checks, c)
    }
}

fn is_valid_face_index(v: f32) -> bool {
    v.is_finite() && v.fract() == 0.0 && (0.0..=3.0).contains(&v)
}

/// Sanitize `active_face` before rendering or exporting so recipes loaded from history/disk
/// (even while the beauty panel is closed) can never submit out-of-range (`< -1`, `> 3`, NaN,
/// fractional) face selections to the GPU backend.
///
/// Valid non-negative integer indices (`0..=3`) are preserved even when absent from
/// `summary.slot_faces`, so the SDK keeps `SlotSelection::Unmapped` isolation (no-op) instead
/// of widening per-person edits onto all faces.
pub fn sanitize_active_face(
    params: &mut AdjustParams,
    _summary: Option<&pm_sdk::AnalysisSummary>,
) -> bool {
    let v = params.active_face;
    if v == -1.0 || is_valid_face_index(v) {
        return false;
    }
    params.active_face = -1.0;
    true
}

/// Sanitize malformed `active_face` values in the beauty panel without silently widening
/// a valid unmapped face index (`0..=3`) back to All (`-1.0`). Switching an unmapped
/// selection back to All or another detected person requires explicit user action.
pub(super) fn sanitize_panel_active_face(
    params: &mut AdjustParams,
    _ready: bool,
    _selectable_faces: &[u32],
    comparing: bool,
) -> bool {
    if comparing {
        return false;
    }
    sanitize_active_face(params, None)
}

pub(super) fn directional_reasons(
    checks: &Checks,
    c: &Control,
) -> (Option<String>, Option<String>) {
    let pos = c
        .models
        .iter()
        .find_map(|key| checks.disabled_reason(key));
    let neg = c
        .neg_models
        .iter()
        .find_map(|key| checks.disabled_reason(key));
    (pos, neg)
}

pub(super) fn directional_bounds(checks: &Checks, c: &Control) -> (f32, f32, Option<String>) {
    if !c.models.is_empty() && !c.neg_models.is_empty() {
        let (pos, neg) = directional_reasons(checks, c);
        let min = if neg.is_some() { c.min.max(0.0) } else { c.min };
        let max = if pos.is_some() { c.max.min(0.0) } else { c.max };
        let note = match (pos, neg) {
            (Some(r), None) => Some(format!("仅支持负向调整（正向不可用：{r}）")),
            (None, Some(r)) => Some(format!("仅支持正向调整（负向不可用：{r}）")),
            _ => None,
        };
        (min, max, note)
    } else {
        (c.min, c.max, None)
    }
}

pub(super) fn unavailable(checks: &Checks, faces_count: u32, c: &Control) -> Option<String> {
    if c.requirement == Requirement::Face && faces_count == 0 {
        return Some("未检测到人脸".into());
    }
    if !c.models.is_empty() && !c.neg_models.is_empty() {
        // Bidirectional slider: only fully disable when BOTH directions are unavailable.
        let (pos, neg) = directional_reasons(checks, c);
        return match (pos, neg) {
            (Some(p), Some(n)) => Some(format!("{p}；{n}")),
            _ => None,
        };
    }
    c.models
        .iter()
        .chain(c.neg_models.iter())
        .find_map(|key| checks.disabled_reason(key))
}

pub(super) fn child_unavailable(
    checks: &Checks,
    faces_count: u32,
    parent: &Control,
    child: &Control,
    p: &AdjustParams,
    parent_reason: &Option<String>,
) -> Option<String> {
    if child.models.is_empty() && child.neg_models.is_empty() && parent.models == ["qyd"] {
        if p.retouch_qyd > 0. {
            checks.disabled_reason("qyd")
        } else if p.dark_circle > 0. {
            checks.disabled_reason("hyq")
        } else {
            Some("先调整祛黑眼圈或祛眼袋".into())
        }
    } else if child.models.is_empty() && child.neg_models.is_empty() {
        if child.inherit_parent_models {
            parent_reason.clone()
        } else {
            unavailable(checks, faces_count, child)
        }
    } else {
        unavailable(checks, faces_count, child)
    }
}
