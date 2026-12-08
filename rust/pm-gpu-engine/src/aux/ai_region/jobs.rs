use super::{AiTicket, HostTensorBridge, PrivateAiJob, PrivateBatchReceipt};
use anyhow::Result;
use pm_render_contract::{AiDiscardReason, AiTransaction};

impl HostTensorBridge {
    /// One private operation per source bridge; ordinary AI tickets keep their contract.
    /// V2 parent-owned cleaned evidence publication; allocates no NN ticket or
    /// checkpoint and does not revive a retired v1 receipt. Parent must own its
    /// non-forgeable SourceLineage and hold its publication lock across callback.
    pub fn with_source_lineage<R>(&self, epoch:&AiTransaction, publish:impl FnOnce()->Result<R>)->Result<R> {
        let state=self.transactions.lock().unwrap_or_else(|p|p.into_inner());
        state.check_source_lineage(epoch)?;
        publish()
    }
    pub fn begin_private_job(&self, epoch: AiTransaction) -> Result<PrivateAiJob> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .begin_private_job(epoch)
    }
    pub fn check_private_job(&self, job: &PrivateAiJob) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .check_private_job(job)
    }
    pub fn begin_private_ticket(&self, job: &PrivateAiJob, t: AiTransaction) -> Result<AiTicket> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .begin_private_ticket(job, t)
    }
    /// Caller drains GPU work/error scopes and guards all external epochs first.
    /// Checkpoint retires exactly this complete private batch, without accepting pixels.
    pub fn checkpoint_private(
        &self,
        job: &PrivateAiJob,
        tickets: &[AiTicket],
    ) -> Result<PrivateBatchReceipt> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .checkpoint_private(job, tickets)
    }
    pub fn check_private_receipt(
        &self,
        job: &PrivateAiJob,
        receipt: &PrivateBatchReceipt,
    ) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .check_private_receipt(job, receipt)
    }
    pub fn discard_private(&self, job: &PrivateAiJob) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .discard_private(job, AiDiscardReason::Cancelled)
    }
    /// Acquire the parent's publication lock BEFORE entering this method. The callback
    /// rechecks metadata/crop/tensor/aux/device/cancel and installs atomically, or returns
    /// Err without changing accepted data. Never reenter this bridge from the callback.
    /// The bridge lock spans the decision, so source replacement cannot race acceptance.
    pub fn publish_private<R>(
        &self,
        job: &PrivateAiJob,
        receipt: &PrivateBatchReceipt,
        publish: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        let mut state = self.transactions.lock().unwrap_or_else(|p| p.into_inner());
        let result = state
            .check_private_receipt(job, receipt)
            .and_then(|()| publish());
        let _ = state.discard_private(job, AiDiscardReason::Superseded);
        result
    }
}
