//! A native graph or inseparable graph pair owns one slot. Keep the guard
//! through inference and output extraction. The operation owns cancellation
//! and device retries.
use super::standalone::{StandaloneTarget, TargetKey};
use anyhow::{ensure, Result};
use ort::session::Session;
use pm_cache::FileStamp;
use std::fmt::Display;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

pub(crate) struct ManagedOrtSession<M = (), K = [u8; 32], S = Session> {
    slot: Mutex<Option<Resident<M, K, S>>>,
}

pub(crate) type TargetSession<F = [u8; 32], S = Session> = ManagedOrtSession<(), (F, TargetKey), S>;

pub(crate) struct Resident<M, K, S> {
    key: K,
    provider: &'static str,
    pub(crate) session: S,
    pub(crate) metadata: M,
}

type Lease<'a, M, K, S = Session> = MutexGuard<'a, Option<Resident<M, K, S>>>;
type TargetLease<'a, F = [u8; 32], S = Session> = Lease<'a, (), (F, TargetKey), S>;

impl<M, K, S> ManagedOrtSession<M, K, S> {
    pub(crate) const fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    fn lock(&self, tag: impl Display) -> Result<Lease<'_, M, K, S>> {
        self.slot
            .lock()
            .map_err(|_| anyhow::anyhow!("{tag} lock poisoned"))
    }

    pub(crate) fn provider(&self) -> Option<&'static str> {
        self.slot
            .lock()
            .ok()?
            .as_ref()
            .map(|resident| resident.provider)
    }

    /// Wait for the active run, then drop the session under its own lock.
    pub(crate) fn unload_idle(&self) -> bool {
        if let Ok(mut guard) = self.slot.lock() {
            return guard.take().is_some();
        }
        false
    }

    /// Skip an active run and release detached graphs outside the lock.
    pub(crate) fn try_unload_idle(&self) -> bool {
        self.slot
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .is_some()
    }
}

impl<M> ManagedOrtSession<M> {
    /// Dedicated sessions keep the previous instance until the replacement
    /// and its model-specific metadata have both been validated.
    pub(crate) fn acquire(
        &self,
        path: &Path,
        tag: impl Display,
        load: impl FnOnce() -> Result<(Session, &'static str, M)>,
    ) -> Result<Lease<'_, M, [u8; 32]>> {
        let stamp = FileStamp::from_path(path)?.digest();
        let mut slot = self.lock(format_args!("{tag} session"))?;
        if slot.as_ref().is_none_or(|entry| entry.key != stamp) {
            let (session, provider, metadata) = load()?;
            *slot = Some(Resident {
                key: stamp,
                provider,
                session,
                metadata,
            });
        }
        Ok(slot)
    }
}

impl<F: PartialEq, S> TargetSession<F, S> {
    /// Explicit targets include the provider, device, generation and policy.
    /// Discard stale graphs first. Publish only after all files are rechecked
    /// under the same lock and the same immutable target.
    pub(crate) fn acquire_files_on(
        &self,
        tag: impl Display,
        target: &StandaloneTarget,
        capture: impl Fn() -> Result<F>,
        load: impl FnOnce(&F, &StandaloneTarget) -> Result<S>,
        changed: &'static str,
    ) -> Result<TargetLease<'_, F, S>> {
        let mut slot = self.lock(tag)?;
        let files = capture()?;
        if slot.as_ref().is_none_or(|entry| {
            let (resident_files, resident_target) = &entry.key;
            resident_files != &files || resident_target != &target.key
        }) {
            *slot = None;
            let session = load(&files, target)?;
            ensure!(capture()? == files, "{changed}");
            *slot = Some(Resident {
                key: (files, target.key.clone()),
                provider: target.key.label(),
                session,
                metadata: (),
            });
        }
        Ok(slot)
    }
}

impl TargetSession {
    pub(crate) fn acquire_on(
        &self,
        path: &Path,
        tag: &str,
        target: &StandaloneTarget,
        validate: impl FnOnce(&Session) -> Result<()>,
    ) -> Result<TargetLease<'_>> {
        self.acquire_files_on(
            format_args!("{tag} session"),
            target,
            || Ok(FileStamp::from_path(path)?.digest()),
            |_, target| {
                let session = target.load(path)?;
                validate(&session)?;
                Ok(session)
            },
            "model changed during load",
        )
    }
}

/// The legacy aggregate label reports the first resident role in definition order.
pub(crate) fn first_provider_label<M, K>(slots: &[ManagedOrtSession<M, K>]) -> &'static str {
    slots
        .iter()
        .find_map(ManagedOrtSession::provider)
        .unwrap_or("CPU")
}

pub(crate) fn unload_idle_sessions<M, K>(slots: &[ManagedOrtSession<M, K>]) -> usize {
    slots.iter().filter(|session| session.unload_idle()).count()
}
