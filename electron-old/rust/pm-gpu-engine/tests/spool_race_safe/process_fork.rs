//! A concurrent fork temporarily owns every open FD until exec, including CLOEXEC name leases.
use std::sync::{RwLock,RwLockReadGuard,RwLockWriteGuard};
static PROCESS_FORK:RwLock<()>=RwLock::new(());
/// Immediate last-FD/reuse assertions must not race an unrelated test's fork-to-exec interval.
pub(crate) fn no_fork()->RwLockReadGuard<'static,()>{PROCESS_FORK.read().unwrap()}
/// Keep the deliberate cross-process tests real while excluding unrelated FD lifetime assertions.
pub(crate) fn spawning()->RwLockWriteGuard<'static,()>{PROCESS_FORK.write().unwrap()}
