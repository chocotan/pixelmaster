use super::{AiTicket, Transactions};
use anyhow::{ensure, Result};
use pm_render_contract::{AiDiscardReason, AiTransaction};
use std::sync::{Arc, Mutex};

/// Non-forgeable whole-operation identity, owned by the existing bridge registry.
#[derive(Clone, Debug)]
pub struct PrivateAiJob {
    epoch: AiTransaction,
    state: Arc<Mutex<Option<AiDiscardReason>>>,
}
impl PrivateAiJob {
    pub(crate) fn invalidate(&self) {
        *self.state.lock().unwrap_or_else(|p| p.into_inner()) = Some(AiDiscardReason::Cancelled);
    }
}
#[derive(Clone, Debug)]
pub struct PrivateBatchReceipt {
    job: PrivateAiJob,
    checkpoints: u64,
    tickets: u64,
}
impl PrivateBatchReceipt {
    pub fn checkpoints(&self) -> u64 {
        self.checkpoints
    }
    pub fn tickets(&self) -> u64 {
        self.tickets
    }
}
pub(super) struct PrivateState {
    pub(super) token: PrivateAiJob,
    batch: Vec<AiTicket>,
    checkpoints: u64,
    tickets: u64,
}
fn same_epoch(a: &AiTransaction, b: &AiTransaction) -> bool {
    (
        a.model,
        a.source_id,
        a.source_revision,
        a.source_analysis_revision,
        a.tensor_revision,
        a.ai_revision,
        a.auxiliary_revision,
    ) == (
        b.model,
        b.source_id,
        b.source_revision,
        b.source_analysis_revision,
        b.tensor_revision,
        b.ai_revision,
        b.auxiliary_revision,
    )
}
impl Transactions {
    pub fn begin_private_job(&mut self, epoch: AiTransaction) -> Result<PrivateAiJob> {
        epoch.validate()?;
        ensure!(
            self.source.matches(&epoch) && epoch.ai_revision >= self.newest_ai,
            "private job source/AI epoch stale"
        );
        if let Some(job) = self
            .private
            .as_ref()
            .filter(|s| {
                s.token
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_some()
            })
            .map(|s| s.token.clone())
        {
            self.discard_private(&job, AiDiscardReason::Cancelled)?;
        }
        ensure!(self.private.is_none(), "private AI job already active");
        self.advance_ai(epoch.ai_revision);
        let token = PrivateAiJob {
            epoch,
            state: Arc::new(Mutex::new(None)),
        };
        self.private = Some(PrivateState {
            token: token.clone(),
            batch: vec![],
            checkpoints: 0,
            tickets: 0,
        });
        Ok(token)
    }
    pub fn check_private_job(&self, job: &PrivateAiJob) -> Result<()> {
        ensure!(
            job.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_none(),
            "private job discarded"
        );
        ensure!(
            self.private
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(&s.token.state, &job.state))
                && self.source.matches(&job.epoch)
                && self.newest_ai == job.epoch.ai_revision,
            "private job superseded/source changed"
        );
        Ok(())
    }
    pub fn begin_private_ticket(
        &mut self,
        job: &PrivateAiJob,
        t: AiTransaction,
    ) -> Result<AiTicket> {
        self.check_private_job(job)?;
        ensure!(same_epoch(&job.epoch, &t), "private batch epoch differs");
        let ticket = self.begin(t)?;
        self.private.as_mut().unwrap().batch.push(ticket.clone());
        Ok(ticket)
    }
    pub fn checkpoint_private(
        &mut self,
        job: &PrivateAiJob,
        tickets: &[AiTicket],
    ) -> Result<PrivateBatchReceipt> {
        self.check_private_job(job)?;
        let state = self.private.as_ref().unwrap();
        ensure!(
            !tickets.is_empty() && tickets.len() == state.batch.len(),
            "incomplete private batch"
        );
        for (a, b) in tickets.iter().zip(&state.batch) {
            self.check(a)?;
            ensure!(
                Arc::ptr_eq(&a.state, &b.state),
                "private batch ticket differs"
            );
        }
        let checkpoints = state
            .checkpoints
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("checkpoint overflow"))?;
        let count = state
            .tickets
            .checked_add(tickets.len() as u64)
            .ok_or_else(|| anyhow::anyhow!("receipt overflow"))?;
        for ticket in tickets {
            self.finish(ticket)?;
        }
        let state = self.private.as_mut().unwrap();
        state.batch.clear();
        state.checkpoints = checkpoints;
        state.tickets = count;
        Ok(PrivateBatchReceipt {
            job: job.clone(),
            checkpoints,
            tickets: count,
        })
    }
    pub fn check_private_receipt(&self, job: &PrivateAiJob, r: &PrivateBatchReceipt) -> Result<()> {
        self.check_private_job(job)?;
        let s = self.private.as_ref().unwrap();
        ensure!(
            Arc::ptr_eq(&job.state, &r.job.state)
                && s.batch.is_empty()
                && r.checkpoints > 0
                && r.checkpoints == s.checkpoints
                && r.tickets == s.tickets,
            "private receipt incomplete/stale/foreign"
        );
        Ok(())
    }
    pub fn discard_private(&mut self, job: &PrivateAiJob, reason: AiDiscardReason) -> Result<()> {
        ensure!(
            self.private
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(&s.token.state, &job.state)),
            "foreign private job"
        );
        let s = self.private.take().unwrap();
        *s.token.state.lock().unwrap_or_else(|p| p.into_inner()) = Some(reason);
        for ticket in s.batch {
            let _ = self.cancel(&ticket, reason);
        }
        Ok(())
    }
}
