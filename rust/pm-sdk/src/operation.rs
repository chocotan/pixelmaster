//! Cancellation belongs to the submitted request, including while it waits for Session.
use anyhow::{ensure, Result};
use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};

#[derive(Clone, Debug)]
pub struct OperationStamp {
    generation: u64,
    cancelled: bool,
    owner: Arc<AtomicU64>,
}
impl OperationStamp {
    pub fn cancellation_generation(&self) -> u64 {
        self.generation
    }
    pub fn was_cancelled(&self) -> bool {
        self.cancelled
    }
}

#[derive(Debug)]
pub struct SdkCancellation {
    pub operation_generation: u64,
    pub current_generation: u64,
}
impl fmt::Display for SdkCancellation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SDK operation cancelled (generation {} -> {})",
            self.operation_generation, self.current_generation
        )
    }
}
impl std::error::Error for SdkCancellation {}

struct ActiveOperation {
    stamp: OperationStamp,
    // Legacy NN/ROI APIs read this bool. Reset never clears an active request's flag.
    flag: Arc<AtomicBool>,
    inference: pm_ai::inference_cancellation::InferenceCancellation,
}
#[derive(Clone, Default)]
pub struct CancellationToken(
    pub(crate) Arc<AtomicBool>,
    Arc<AtomicU64>,
    Arc<Mutex<Option<ActiveOperation>>>,
);
impl CancellationToken {
    pub fn cancel(&self) {
        let active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        self.0.store(true, Ordering::Release);
        let _ = self
            .1
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
        if let Some(active) = active.as_ref() {
            active.flag.store(true, Ordering::Release);
            active.inference.cancel();
        }
    }
    pub fn reset(&self) {
        let _active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        if self.1.load(Ordering::Acquire) != u64::MAX {
            self.0.store(false, Ordering::Release);
        }
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    /// Capture at submission, before waiting for the Session mutex.
    pub fn capture(&self) -> OperationStamp {
        let _active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        self.capture_locked()
    }
    fn capture_locked(&self) -> OperationStamp {
        let generation = self.1.load(Ordering::Acquire);
        OperationStamp {
            generation,
            cancelled: self.is_cancelled(),
            owner: self.1.clone(),
        }
    }
    pub fn check_stamp(&self, stamp: &OperationStamp) -> Result<()> {
        let _active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        self.check_stamp_locked(stamp)
    }
    /// Check and publish under the same cancellation lock. The closure must not reenter this token.
    /// Session/backend owners keep their existing version locks; cancellation takes no such locks.
    pub fn with_current_operation_commit<T>(
        &self,
        stamp: &OperationStamp,
        publish: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(active) = active.as_ref() {
            self.check_stamp_locked(&active.stamp)?;
        }
        self.check_stamp_locked(stamp)?;
        publish()
    }
    pub(crate) fn commit_with_interest<T>(
        &self,
        stamp: &OperationStamp,
        interest: Option<&(Self, OperationStamp)>,
        publish: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let Some((other, other_stamp)) = interest else {
            return self.with_current_operation_commit(stamp, publish);
        };
        // An SDK client can supply the same token twice or reverse their order.
        match Arc::as_ptr(&self.2).cmp(&Arc::as_ptr(&other.2)) {
            std::cmp::Ordering::Equal => self.with_current_operation_commit(stamp, || {
                self.check_stamp_locked(other_stamp)?;
                publish()
            }),
            std::cmp::Ordering::Less => self.with_current_operation_commit(stamp, || {
                other.with_current_operation_commit(other_stamp, publish)
            }),
            std::cmp::Ordering::Greater => other.with_current_operation_commit(other_stamp, || {
                self.with_current_operation_commit(stamp, publish)
            }),
        }
    }
    fn check_stamp_locked(&self, stamp: &OperationStamp) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.1, &stamp.owner),
            "operation stamp belongs to another session"
        );
        let current = self.1.load(Ordering::Acquire);
        if stamp.cancelled || current != stamp.generation || self.is_cancelled() {
            return Err(SdkCancellation {
                operation_generation: stamp.generation,
                current_generation: current,
            }
            .into());
        }
        Ok(())
    }
    pub(crate) fn check(&self) -> Result<()> {
        let stamp = self.operation_stamp();
        self.check_stamp(&stamp)
    }
    pub(crate) fn operation_stamp(&self) -> OperationStamp {
        self.2
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|a| a.stamp.clone())
            .unwrap_or_else(|| self.capture_locked())
    }
    pub(crate) fn operation_flag(&self) -> Arc<AtomicBool> {
        self.2
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|a| a.flag.clone())
            .unwrap_or_else(|| self.0.clone())
    }
    pub(crate) fn enter(&self, submitted: Option<OperationStamp>) -> Result<OperationLease> {
        let mut active = self.2.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(current) = active.as_ref() {
            self.check_stamp_locked(&current.stamp)?;
            if let Some(stamp) = submitted {
                self.check_stamp_locked(&stamp)?;
            }
            return Ok(OperationLease {
                token: self.clone(),
                outer: false,
                _inference_scope: None,
            });
        }
        let stamp = submitted.unwrap_or_else(|| self.capture_locked());
        self.check_stamp_locked(&stamp)?;
        let inference = pm_ai::inference_cancellation::InferenceCancellation::default();
        let scope = inference.enter();
        *active = Some(ActiveOperation {
            stamp,
            flag: Arc::new(AtomicBool::new(false)),
            inference,
        });
        Ok(OperationLease {
            token: self.clone(),
            outer: true,
            _inference_scope: Some(scope),
        })
    }
}
pub(crate) struct OperationLease {
    token: CancellationToken,
    outer: bool,
    _inference_scope: Option<pm_ai::inference_cancellation::InferenceScope>,
}
impl Drop for OperationLease {
    fn drop(&mut self) {
        if self.outer {
            *self.token.2.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queued_and_nested_operations_do_not_revive_after_reset() {
        let token = CancellationToken::default();
        let queued = token.capture();
        let outer = token.enter(None).unwrap();
        let old_bool = token.operation_flag();
        token.cancel();
        token.reset();
        assert!(!token.is_cancelled());
        assert!(old_bool.load(Ordering::Acquire));
        assert!(token.check().unwrap_err().is::<SdkCancellation>());
        assert!(token.enter(None).is_err());
        drop(outer);
        assert!(token.enter(Some(queued)).is_err());
        let future = token.enter(None).unwrap();
        token.check().unwrap();
        assert!(!token.operation_flag().load(Ordering::Acquire));
        drop(future);
    }
    #[test]
    fn barrier_cancel_reset_preserves_old_bool_and_accepts_future_stamp() {
        use std::sync::Barrier;
        let token = CancellationToken::default();
        let queued = token.capture();
        let old = token.enter(None).unwrap();
        let old_bool = token.operation_flag();
        let cancelled = Arc::new(Barrier::new(2));
        let reset_done = Arc::new(Barrier::new(2));
        let a = token.clone();
        let first = cancelled.clone();
        let canceller = std::thread::spawn(move || {
            a.cancel();
            first.wait();
        });
        let b = token.clone();
        let first = cancelled.clone();
        let second = reset_done.clone();
        let resetter = std::thread::spawn(move || {
            first.wait();
            b.reset();
            let future = b.capture();
            second.wait();
            future
        });
        reset_done.wait();
        assert!(old_bool.load(Ordering::Acquire));
        assert!(token
            .check_stamp(&queued)
            .unwrap_err()
            .is::<SdkCancellation>());
        assert!(token.check().is_err());
        canceller.join().unwrap();
        let future = resetter.join().unwrap();
        assert_eq!(
            future.cancellation_generation(),
            queued.cancellation_generation() + 1
        );
        token.check_stamp(&future).unwrap();
        drop(old);
        let _new = token.enter(Some(future)).unwrap();
        assert!(!token.operation_flag().load(Ordering::Acquire));
        token.check().unwrap();
    }

    #[test]
    fn cancelled_submissions_and_foreign_stamps_are_rejected() {
        let token = CancellationToken::default();
        token.cancel();
        let cancelled = token.capture();
        token.reset();
        assert!(token
            .check_stamp(&cancelled)
            .unwrap_err()
            .is::<SdkCancellation>());
        assert!(token
            .check_stamp(&CancellationToken::default().capture())
            .is_err());
        let ordinary = anyhow::anyhow!("a codec said cancel in an unrelated message");
        assert!(!ordinary.is::<SdkCancellation>());
    }
}
