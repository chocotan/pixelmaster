//! Only the serial preview thread begins and finishes a numbered render.
//! Source changes, queued cancellation and token attachment share one gate.
use crate::i18n::tr;
use anyhow::{ensure, Result};
use pm_sdk::CancellationToken;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc, Mutex,
};

#[derive(Default)]
struct RenderGate {
    interest: CancellationToken,
    next_seq: u64,
    cancelled_up_to: u64,
    running: Option<Running>,
}

struct Running {
    seq: u64,
    token: Option<CancellationToken>,
    cancel_done: Option<mpsc::Receiver<()>>,
}

/// The SDK token belongs to the session. Its cancel() may terminate an active
/// ORT invocation, so the caller signals outside the foreground gate.
struct CancelSignal {
    token: CancellationToken,
    done: mpsc::Sender<()>,
}

impl CancelSignal {
    fn send(self) {
        self.token.cancel();
        let _ = self.done.send(());
    }
}

impl Running {
    fn request_cancel(&mut self) -> Option<CancelSignal> {
        if self.cancel_done.is_some() {
            return None;
        }
        // A cancellation before session creation is handled by attach_session.
        let token = self.token.clone()?;
        let (done, wait) = mpsc::channel();
        self.cancel_done = Some(wait);
        Some(CancelSignal { token, done })
    }

    fn release(self) {
        // Only the preview thread waits, without holding the foreground gate.
        // Keep the renderer exclusively owned until the old cancellation returns,
        // so neither a direct submission nor the next command can inherit it.
        if let Some(wait) = self.cancel_done {
            let _ = wait.recv();
        }
        if let Some(token) = self.token {
            token.reset();
        }
    }
}

#[derive(Default)]
pub(super) struct Foreground {
    source: AtomicU64,
    gate: Mutex<RenderGate>,
}

impl Foreground {
    pub(super) fn select_source(&self, source: u64) -> Option<u64> {
        let (old, interest, cancel) = {
            let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            let old = self.source.swap(source, Ordering::AcqRel);
            if old == 0 || old == source {
                return None;
            }
            // Snapshot the old queue before a request for the new source can
            // obtain a sequence number. Never re-read next_seq after cancelling.
            gate.cancelled_up_to = gate.next_seq;
            let cancel = gate.running.as_mut().and_then(Running::request_cancel);
            (old, std::mem::take(&mut gate.interest), cancel)
        };
        if let Some(cancel) = cancel {
            cancel.send();
        }
        interest.cancel();
        Some(old)
    }

    pub(super) fn current(&self) -> u64 {
        self.source.load(Ordering::Acquire)
    }

    pub(super) fn interest(&self, source: u64) -> Result<CancellationToken> {
        let gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(self.current() == source, "{}", tr("照片已切换"));
        Ok(gate.interest.clone())
    }

    pub(super) fn next_render_seq(&self) -> u64 {
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.next_seq = gate.next_seq.wrapping_add(1).max(1);
        gate.next_seq
    }

    pub(super) fn cancel_render(&self, seq: u64) {
        let cancel = {
            let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            if seq == 0 || seq > gate.next_seq {
                return;
            }
            gate.cancelled_up_to = gate.cancelled_up_to.max(seq);
            gate.running
                .as_mut()
                .filter(|r| r.seq == seq)
                .and_then(Running::request_cancel)
        };
        if let Some(cancel) = cancel {
            cancel.send();
        }
    }

    pub(super) fn begin_render(&self, seq: u64, source: u64) -> bool {
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if self.current() != source
            || seq <= gate.cancelled_up_to
            || seq > gate.next_seq
            || gate.running.is_some()
        {
            return false;
        }
        gate.running = Some(Running {
            seq,
            token: None,
            cancel_done: None,
        });
        true
    }

    /// Bind exactly once per frame, whether the session was prewarmed or lazy.
    pub(super) fn attach_session(&self, seq: u64, token: CancellationToken) -> bool {
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if seq <= gate.cancelled_up_to {
            return false;
        }
        let Some(running) = gate
            .running
            .as_mut()
            .filter(|r| r.seq == seq && r.token.is_none())
        else {
            return false;
        };
        running.token = Some(token);
        true
    }

    pub(super) fn render_current(&self, seq: u64) -> bool {
        let gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        seq > gate.cancelled_up_to && gate.running.as_ref().is_some_and(|r| r.seq == seq)
    }

    pub(super) fn finish_render(&self, seq: u64) -> bool {
        let (running, current) = {
            let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            let Some(running) = gate.running.take_if(|r| r.seq == seq) else {
                return false;
            };
            (running, seq > gate.cancelled_up_to)
        };
        running.release();
        current
    }
}
