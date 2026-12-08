//! SDK snapshots compose backend-atomic state while the caller exclusively owns Session.
use crate::*;
use std::{collections::hash_map::DefaultHasher, fmt::Write, hash::Hasher};

// A content key is an identity, not a revision counter or a full transaction witness.
struct ContentKey(DefaultHasher);
impl std::fmt::Write for ContentKey {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}
pub(crate) fn content_key(value: &impl std::fmt::Debug) -> String {
    let mut key = ContentKey(DefaultHasher::new());
    write!(&mut key, "{value:?}").expect("hash writer cannot fail");
    format!("{:016x}", key.0.finish())
}

#[cfg(test)]
thread_local! { static ANALYSIS_PAYLOAD_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(crate) fn analysis_payload_walks() -> usize {
    ANALYSIS_PAYLOAD_WALKS.with(|count| count.get())
}
pub(crate) fn analysis_payload_key(analysis: &PhotoAnalysis) -> String {
    #[cfg(test)]
    ANALYSIS_PAYLOAD_WALKS.with(|count| count.set(count.get() + 1));
    content_key(analysis)
}

/// Retains the exact immutable analysis handle as well as the public scoped readout.
/// No ticket registry: verification compares against this Session's existing owners.
pub struct RevisionWitness {
    pub snapshot: SessionRevisionSnapshot,
    analysis: Option<PhotoAnalysisHandle>,
}
impl Session {
    /// No source returns None without creating a GPU, worker, model or analysis.
    /// Capture after prepare; verify immediately before publication/encoding/commit.
    pub fn revision_snapshot(&self) -> Result<Option<SessionRevisionSnapshot>> {
        if self.doc.decoded.is_none() {
            return Ok(None);
        }
        let backend = self
            .engine
            .as_ref()
            .map(|e| e.revision_snapshot())
            .transpose()?
            .flatten();
        Ok(Some(SessionRevisionSnapshot {
            backend,
            sdk: self.sdk_owned_snapshot(),
        }))
    }
    fn sdk_owned_snapshot(&self) -> SdkOwnedSnapshot {
        SdkOwnedSnapshot {
            scope: "sdk-session-owned".into(),
            source_path: self.doc.path.clone(),
            source_stamp: self.doc.source_stamp,
            analysis_payload_key: self.doc.analysis_payload_key.clone(),
            retouch_revision: self.retouch_revision.load(Ordering::Acquire),
            manual_repair_revision: self.tools.repair.revision(),
            manual_liquify_revision: self.tools.liquify.revision(),
            retouch: self.retouch.published_snapshot(),
            #[cfg(feature = "wgpu-backend")]
            raw: self.sync.raw_owned.accepted_snapshot(),
            #[cfg(not(feature = "wgpu-backend"))]
            raw: None,
        }
    }
    pub fn capture_revision_witness(&self) -> Result<Option<RevisionWitness>> {
        Ok(self.revision_snapshot()?.map(|snapshot| RevisionWitness {
            snapshot,
            analysis: self.doc.analysis.clone(),
        }))
    }
    pub fn verify_revision_witness(&self, witness: &RevisionWitness) -> Result<()> {
        self.verify_sdk_revision_witness(witness)?;
        anyhow::ensure!(
            self.revision_snapshot()?.as_ref() == Some(&witness.snapshot),
            "stale backend/source/SDK-owned revision witness"
        );
        Ok(())
    }
    /// Safe while BackendState/Inner/bridge are already held: reads SDK owners only.
    /// Backend must compare its captured native witness under its own existing lock.
    pub fn verify_sdk_revision_witness(&self, witness: &RevisionWitness) -> Result<()> {
        let same_analysis = match (&witness.analysis, &self.doc.analysis) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        anyhow::ensure!(
            same_analysis && self.sdk_owned_snapshot() == witness.snapshot.sdk,
            "stale SDK-owned revision witness"
        );
        Ok(())
    }
}
