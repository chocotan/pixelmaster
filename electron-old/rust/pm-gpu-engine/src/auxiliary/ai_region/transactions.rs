mod private;
use anyhow::{ensure, Result};
use pm_render_contract::{AiDiscardReason, AiTransaction};
use private::PrivateState;
pub use private::{PrivateAiJob, PrivateBatchReceipt};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceEpoch {
    pub source_id: u64,
    pub source_revision: u64,
    pub source_analysis_revision: u64,
}
impl SourceEpoch {
    fn matches(self, t: &AiTransaction) -> bool {
        (
            self.source_id,
            self.source_revision,
            self.source_analysis_revision,
        ) == (t.source_id, t.source_revision, t.source_analysis_revision)
    }
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.source_id > 0 && self.source_revision > 0 && self.source_analysis_revision > 0,
            "AI source epoch identities must be nonzero"
        );
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct AiTicket {
    transaction: AiTransaction,
    state: Arc<Mutex<Option<AiDiscardReason>>>,
}
impl AiTicket {
    pub fn transaction(&self) -> &AiTransaction {
        &self.transaction
    }
    pub fn check(&self) -> std::result::Result<(), AiDiscardReason> {
        match *self.state.lock().unwrap_or_else(|p| p.into_inner()) {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }
    fn discard(&self, reason: AiDiscardReason) {
        *self.state.lock().unwrap_or_else(|p| p.into_inner()) = Some(reason);
    }
}
/// Metadata only. HostTensorBridge serializes access; no lock is held during GPU/model work.
pub(super) struct Transactions {
    source: SourceEpoch,
    newest_ai: u64,
    finished: VecDeque<u64>,
    active: HashMap<u64, AiTicket>,
    private: Option<PrivateState>,
}
impl Transactions {
    pub fn new(source: SourceEpoch) -> Result<Self> {
        source.validate()?;
        Ok(Self {
            source,
            newest_ai: 0,
            finished: VecDeque::new(),
            active: HashMap::new(),
            private: None,
        })
    }
    pub fn check_source_lineage(&self, epoch:&AiTransaction)->Result<()> {
        epoch.validate()?;
        ensure!(self.source.matches(epoch) && self.newest_ai==epoch.ai_revision,
            "parent RAW lineage source/analysis/AI epoch superseded");
        Ok(())
    }
    pub fn replace_source(&mut self, source: SourceEpoch) -> Result<()> {
        source.validate()?;
        if let Some(job) = self.private.as_ref().map(|s| s.token.clone()) {
            self.discard_private(&job, AiDiscardReason::SourceReplaced)?;
        }
        for ticket in self.active.values() {
            ticket.discard(AiDiscardReason::SourceReplaced);
        }
        let ids = self.active.keys().copied().collect::<Vec<_>>();
        self.active.clear();
        for id in ids {
            self.remember(id);
        }
        self.source = source;
        self.newest_ai = 0;
        Ok(())
    }
    pub fn begin(&mut self, t: AiTransaction) -> Result<AiTicket> {
        t.validate()?;
        ensure!(
            self.source.matches(&t),
            "AI transaction source/analysis revision is stale"
        );
        ensure!(
            t.ai_revision >= self.newest_ai,
            "AI revision was superseded"
        );
        ensure!(
            !self.active.contains_key(&t.request_id) && !self.finished.contains(&t.request_id),
            "AI request ID was already used"
        );
        let retained = self
            .active
            .values()
            .filter(|v| v.transaction.ai_revision >= t.ai_revision)
            .count();
        ensure!(retained < 8, "AI in-flight table is full");
        self.advance_ai(t.ai_revision);
        let ticket = AiTicket {
            transaction: t,
            state: Arc::new(Mutex::new(None)),
        };
        self.active
            .insert(ticket.transaction.request_id, ticket.clone());
        Ok(ticket)
    }
    fn advance_ai(&mut self, revision: u64) {
        if revision > self.newest_ai {
            if let Some(job) = self.private.as_ref().map(|s| s.token.clone()) {
                let _ = self.discard_private(&job, AiDiscardReason::Superseded);
            }
        }
        let ids: Vec<_> = self
            .active
            .iter()
            .filter_map(|(id, ticket)| (ticket.transaction.ai_revision < revision).then_some(*id))
            .collect();
        for id in ids {
            self.active
                .remove(&id)
                .unwrap()
                .discard(AiDiscardReason::Superseded);
            self.remember(id);
        }
        self.newest_ai = revision;
    }
    fn remember(&mut self, id: u64) {
        self.finished.push_back(id);
        while self.finished.len() > 64 {
            self.finished.pop_front();
        }
    }
    pub fn check(&self, ticket: &AiTicket) -> Result<()> {
        ticket
            .check()
            .map_err(|r| anyhow::anyhow!("AI transaction discarded: {r:?}"))?;
        let active = self.active.get(&ticket.transaction.request_id);
        ensure!(
            active.is_some_and(
                |a| Arc::ptr_eq(&a.state, &ticket.state) && a.transaction == ticket.transaction
            ),
            "AI ticket is no longer live in this bridge"
        );
        ensure!(
            self.source.matches(&ticket.transaction),
            "AI source epoch changed"
        );
        Ok(())
    }
    pub fn cancel(&mut self, ticket: &AiTicket, reason: AiDiscardReason) -> Result<()> {
        self.check(ticket)?;
        ticket.discard(reason);
        self.active.remove(&ticket.transaction.request_id);
        self.remember(ticket.transaction.request_id);
        Ok(())
    }
    pub fn finish(&mut self, ticket: &AiTicket) -> Result<()> {
        self.check(ticket)?;
        self.active.remove(&ticket.transaction.request_id);
        self.remember(ticket.transaction.request_id);
        // A completed ticket cannot start more work or be published twice.
        ticket.discard(AiDiscardReason::Superseded);
        Ok(())
    }
}
