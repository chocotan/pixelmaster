//! Strategy pattern for GPU VRAM & host-RAM retouch cache budgets.
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramTier {
    Low6GB,
    Standard12GB,
    High24GB,
}

/// Strategy governing ONNX resident session caps and per-photo L2 host-RAM LRU sizing.
pub trait VramBudgetStrategy: Send + Sync {
    fn tier(&self) -> VramTier;
    fn name(&self) -> &'static str;
    /// Maximum ONNX retouch sessions kept resident in GPU VRAM simultaneously.
    fn max_resident_retouch_sessions(&self) -> usize;
    /// Host ORT sessions have a separate cap; GPU VRAM overrides never enlarge it.
    fn max_resident_cpu_retouch_sessions(&self) -> usize { 4 }
    /// Number of ONNX sessions retained when switching photos on the filmstrip.
    fn trim_on_photo_switch_keep(&self) -> usize;
    /// Number of recently edited photos whose host-RAM L2 retouch caches are kept warm.
    fn photo_l2_lru_capacity(&self) -> usize;
}

pub struct LowVram6GB;
impl VramBudgetStrategy for LowVram6GB {
    fn tier(&self) -> VramTier {
        VramTier::Low6GB
    }
    fn name(&self) -> &'static str {
        "low_6gb"
    }
    fn max_resident_retouch_sessions(&self) -> usize {
        8
    }
    fn trim_on_photo_switch_keep(&self) -> usize {
        4
    }
    fn photo_l2_lru_capacity(&self) -> usize {
        2
    }
}

pub struct StandardVram12GB;
impl VramBudgetStrategy for StandardVram12GB {
    fn tier(&self) -> VramTier {
        VramTier::Standard12GB
    }
    fn name(&self) -> &'static str {
        "standard_12gb"
    }
    fn max_resident_retouch_sessions(&self) -> usize {
        22
    }
    fn trim_on_photo_switch_keep(&self) -> usize {
        12
    }
    fn photo_l2_lru_capacity(&self) -> usize {
        4
    }
}

pub struct HighVram24GB;
impl VramBudgetStrategy for HighVram24GB {
    fn tier(&self) -> VramTier {
        VramTier::High24GB
    }
    fn name(&self) -> &'static str {
        "high_24gb"
    }
    fn max_resident_retouch_sessions(&self) -> usize {
        32
    }
    fn trim_on_photo_switch_keep(&self) -> usize {
        20
    }
    fn photo_l2_lru_capacity(&self) -> usize {
        6
    }
}

struct EnvOverrideStrategy {
    inner: Arc<dyn VramBudgetStrategy>,
    max_sessions: usize,
}

impl VramBudgetStrategy for EnvOverrideStrategy {
    fn tier(&self) -> VramTier {
        self.inner.tier()
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn max_resident_retouch_sessions(&self) -> usize {
        self.max_sessions
    }
    fn trim_on_photo_switch_keep(&self) -> usize {
        self.inner.trim_on_photo_switch_keep().min(self.max_sessions)
    }
    fn photo_l2_lru_capacity(&self) -> usize {
        self.inner.photo_l2_lru_capacity()
    }
}

pub fn strategy_for_tier(tier: VramTier) -> Arc<dyn VramBudgetStrategy> {
    match tier {
        VramTier::Low6GB => Arc::new(LowVram6GB),
        VramTier::Standard12GB => Arc::new(StandardVram12GB),
        VramTier::High24GB => Arc::new(HighVram24GB),
    }
}

/// Resolve the active VRAM budget strategy from `PM_VRAM_TIER` (`low` | `standard` | `high`)
/// and optional `PM_RETOUCH_MAX_SESSIONS` override (defaults to `Standard12GB` = 22 sessions).
pub fn default_vram_strategy() -> Arc<dyn VramBudgetStrategy> {
    let tier = match std::env::var("PM_VRAM_TIER")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("low" | "6gb" | "8gb") => VramTier::Low6GB,
        Some("high" | "24gb" | "32gb") => VramTier::High24GB,
        _ => VramTier::Standard12GB,
    };
    let base = strategy_for_tier(tier);
    if let Some(override_max) = std::env::var("PM_RETOUCH_MAX_SESSIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1 && n <= 64)
    {
        return Arc::new(EnvOverrideStrategy {
            inner: base,
            max_sessions: override_max,
        });
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_strategies_order_budgets_monotonically() {
        let low = strategy_for_tier(VramTier::Low6GB);
        let std = strategy_for_tier(VramTier::Standard12GB);
        let high = strategy_for_tier(VramTier::High24GB);
        assert_eq!(low.max_resident_retouch_sessions(), 8);
        assert_eq!(std.max_resident_retouch_sessions(), 22);
        assert_eq!(std.max_resident_cpu_retouch_sessions(),4);
        assert_eq!(high.max_resident_cpu_retouch_sessions(),4);
        assert!(low.max_resident_retouch_sessions() < std.max_resident_retouch_sessions());
        assert!(std.max_resident_retouch_sessions() < high.max_resident_retouch_sessions());
        assert!(low.photo_l2_lru_capacity() <= std.photo_l2_lru_capacity());
        assert!(std.photo_l2_lru_capacity() <= high.photo_l2_lru_capacity());
    }
}
