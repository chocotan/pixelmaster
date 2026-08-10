use crate::{ProtocolError, ProtocolResult, RevisionSnapshot};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RendererState {
    Starting,
    Ready,
    Rendering,
    Restarting,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailureAction {
    RestartAndReplay,
    BecomeUnavailable,
}

#[derive(Debug)]
pub struct Lifecycle {
    state: RendererState,
    active: Option<RevisionSnapshot>,
    automatic_restart_used: bool,
    explicit_retry_active: bool,
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self {
            state: RendererState::Starting,
            active: None,
            automatic_restart_used: false,
            explicit_retry_active: false,
        }
    }
}

impl Lifecycle {
    pub fn state(&self) -> RendererState {
        self.state
    }

    pub fn active_snapshot(&self) -> Option<RevisionSnapshot> {
        self.active
    }

    pub fn open_source(&mut self, snapshot: RevisionSnapshot) -> ProtocolResult<()> {
        snapshot.validate()?;
        let opens_another_source = self
            .active
            .is_none_or(|active| active.source_id != snapshot.source_id);
        self.active = Some(snapshot);
        self.state = RendererState::Starting;
        if opens_another_source {
            self.automatic_restart_used = false;
        }
        self.explicit_retry_active = false;
        Ok(())
    }

    pub fn mark_automatic_restart_used(&mut self) -> ProtocolResult<()> {
        if self.active.is_none() {
            return Err(ProtocolError::State(
                "automatic restart requires an active source".into(),
            ));
        }
        self.automatic_restart_used = true;
        Ok(())
    }

    pub fn worker_ready(&mut self) -> ProtocolResult<()> {
        if !matches!(
            self.state,
            RendererState::Starting | RendererState::Restarting
        ) {
            return Err(ProtocolError::State(format!(
                "worker cannot become ready from {:?}",
                self.state
            )));
        }
        if self.active.is_none() {
            return Err(ProtocolError::State(
                "worker cannot become ready without an active source".into(),
            ));
        }
        self.state = RendererState::Ready;
        self.explicit_retry_active = false;
        Ok(())
    }

    pub fn begin_render(&mut self, snapshot: RevisionSnapshot) -> ProtocolResult<()> {
        snapshot.validate()?;
        if !matches!(self.state, RendererState::Ready | RendererState::Rendering) {
            return Err(ProtocolError::State(format!(
                "render cannot begin from {:?}",
                self.state
            )));
        }
        if let Some(active) = self.active {
            ensure_monotonic(active, snapshot)?;
        }
        self.active = Some(snapshot);
        self.state = RendererState::Rendering;
        Ok(())
    }

    pub fn resume_render(&mut self, snapshot: RevisionSnapshot) -> ProtocolResult<()> {
        if self.state != RendererState::Ready || self.active != Some(snapshot) {
            return Err(ProtocolError::State(
                "only the exact interrupted render can resume".into(),
            ));
        }
        self.state = RendererState::Rendering;
        Ok(())
    }

    pub fn render_rejected(&mut self) -> ProtocolResult<()> {
        if self.state != RendererState::Rendering {
            return Err(ProtocolError::State(
                "only an active render can be rejected".into(),
            ));
        }
        self.state = RendererState::Ready;
        Ok(())
    }

    pub fn accepts_frame(&mut self, snapshot: RevisionSnapshot) -> bool {
        if self.state != RendererState::Rendering || self.active != Some(snapshot) {
            return false;
        }
        self.state = RendererState::Ready;
        true
    }

    pub fn maintenance_restart(&mut self) -> ProtocolResult<()> {
        if self.state != RendererState::Ready || self.active.is_none() {
            return Err(ProtocolError::State(
                "maintenance restart requires a ready worker with an active source".into(),
            ));
        }
        self.state = RendererState::Restarting;
        Ok(())
    }

    pub fn record_failure(&mut self) -> FailureAction {
        if self.explicit_retry_active || self.automatic_restart_used {
            self.state = RendererState::Unavailable;
            self.explicit_retry_active = false;
            FailureAction::BecomeUnavailable
        } else {
            self.automatic_restart_used = true;
            self.state = RendererState::Restarting;
            FailureAction::RestartAndReplay
        }
    }

    pub fn explicit_retry(&mut self) -> ProtocolResult<()> {
        if self.state != RendererState::Unavailable {
            return Err(ProtocolError::State(
                "explicit retry is only valid from Unavailable".into(),
            ));
        }
        if self.active.is_none() {
            return Err(ProtocolError::State(
                "explicit retry requires an active source".into(),
            ));
        }
        self.explicit_retry_active = true;
        self.state = RendererState::Restarting;
        Ok(())
    }
}

fn ensure_monotonic(current: RevisionSnapshot, next: RevisionSnapshot) -> ProtocolResult<()> {
    if current.source_id != next.source_id
        || current.source_revision != next.source_revision
        || next.source_analysis_revision < current.source_analysis_revision
        || next.ai_revision < current.ai_revision
        || next.geometry_revision < current.geometry_revision
        || next.curve_revision < current.curve_revision
        || next.schema_revision != current.schema_revision
        || next.aot_revision != current.aot_revision
        || next.params_revision < current.params_revision
        || next.generation <= current.generation
    {
        return Err(ProtocolError::Stale(format!(
            "current={current:?}, next={next:?}"
        )));
    }
    Ok(())
}
