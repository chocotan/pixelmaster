//! Resource-budget policy adapted from LightCraft b70ae174:
//! crates/engine/src/memory.rs and crates/ui-egui/src/render.rs.
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors (MIT).
//! See docs/technical/licenses/algorithm-MIT.txt.
//! Shared metadata policy only; image processing remains in Halide.

use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

// Keep active GPU caches warm for 3 minutes between edits (matches darktable/Lightroom)
// instead of wiping source/mips/masks every 3 seconds of pause.
pub const IDLE_TRIM: Duration = Duration::from_secs(180);
pub const MIN_BUDGET: usize = 64 << 20;
pub const DEFAULT_CAP: usize = 3 << 29;

/// Upstream: RAM / 4, clamped to 256 MiB..1.5 GiB. Preserve the
/// LIGHTCRAFT_MEMORY_MB override and accept the application's own name too.
pub fn default_budget() -> usize {
    if let Some(bytes) = std::env::var("PIXELMASTER_MEMORY_MB")
        .or_else(|_| std::env::var("LIGHTCRAFT_MEMORY_MB"))
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|m| *m >= 64)
        .and_then(|m| m.checked_mul(1 << 20))
    {
        return bytes;
    }
    total_ram().map_or(DEFAULT_CAP, |ram| (ram / 4).clamp(256 << 20, DEFAULT_CAP))
}

pub fn total_ram() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: usize = s
            .lines()
            .find(|l| l.starts_with("MemTotal:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        kb.checked_mul(1024)
    }
    #[cfg(any(target_os = "macos", target_os = "freebsd"))]
    {
        let (path, key) = if cfg!(target_os = "macos") {
            ("/usr/sbin/sysctl", "hw.memsize")
        } else {
            ("/sbin/sysctl", "hw.physmem")
        };
        let out = std::process::Command::new(path)
            .args(["-n", key])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            ..Default::default()
        };
        // SAFETY: the initialized buffer has the size and alignment advertised to Win32.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 || status.total_phys == 0 {
            return None;
        }
        usize::try_from(status.total_phys).ok()
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos", target_os = "freebsd")))]
    {
        None
    }
}

pub fn budget() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(default_budget)
}
pub fn cache_share(budget: usize) -> usize {
    budget / 2
}
pub fn decode_share(budget: usize) -> usize {
    budget / 4
}
pub fn pool_share(budget: usize) -> usize {
    budget / 8
}
pub fn stage_share(budget: usize) -> usize {
    budget / 4
}
/// LightCraft media.rs::rendered_budget, for encoded/rendered thumbnail LRU.
pub fn rendered_budget(share: usize) -> usize {
    (128 << 20).min(share / 4)
}

/// LightCraft's weighted semaphore. One oversized job may always proceed;
/// foreground work is counted without waiting, background decodes wait.
pub struct WorkGate {
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}
pub struct Permit<'a> {
    gate: &'a WorkGate,
    bytes: usize,
}
impl WorkGate {
    pub fn new(limit: usize) -> Self {
        Self {
            state: Mutex::new((0, limit)),
            cv: Condvar::new(),
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, (usize, usize)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn usage(&self) -> (usize, usize) {
        *self.lock()
    }
    pub fn acquire(&self, bytes: usize) -> Permit<'_> {
        let mut g = self.lock();
        while g.0 > 0 && g.0.saturating_add(bytes) > g.1 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.0 = g.0.saturating_add(bytes);
        Permit { gate: self, bytes }
    }
    pub fn acquire_urgent(&self, bytes: usize) -> Permit<'_> {
        let mut g = self.lock();
        g.0 = g.0.saturating_add(bytes);
        Permit { gate: self, bytes }
    }
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut g = self.gate.lock();
        g.0 = g.0.saturating_sub(self.bytes);
        drop(g);
        self.gate.cv.notify_all();
    }
}
pub fn work_gate() -> &'static WorkGate {
    static GATE: OnceLock<WorkGate> = OnceLock::new();
    GATE.get_or_init(|| WorkGate::new(decode_share(budget())))
}
thread_local! {static BACKGROUND:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
pub fn is_background() -> bool {
    BACKGROUND.with(|b| b.get())
}
pub fn in_background<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BACKGROUND.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(BACKGROUND.with(|b| b.replace(true)));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn foreground_permit_blocks_background_until_release() {
        let gate = std::sync::Arc::new(WorkGate::new(10));
        let permit = gate.acquire_urgent(15);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_gate = gate.clone();
        let worker = std::thread::spawn(move || {
            let _permit = worker_gate.acquire(20);
            tx.send(()).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
        drop(permit);
        rx.recv_timeout(Duration::from_secs(1)).unwrap();
        worker.join().unwrap();
        assert_eq!(gate.usage().0, 0);
    }
}
