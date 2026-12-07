//! Interceptor / Chain-of-Responsibility pattern for render lifecycle governance
//! (cancellation gating, slow-frame metrics, error telemetry).
use crate::CancellationToken;
use anyhow::Result;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderKind {
    Preview,
    Region,
    Export,
}

#[derive(Debug, Clone)]
pub struct RenderContext {
    pub kind: RenderKind,
    pub requested_width: u32,
    pub requested_height: u32,
    pub interactive: bool,
    pub neutral: bool,
    pub retouch_active: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderOutcome {
    pub width: u32,
    pub height: u32,
    pub gpu_ms: f64,
    pub total_ms: f64,
}

pub trait RenderInterceptor: Send + Sync {
    fn name(&self) -> &'static str;
    fn before_render(&self, _ctx: &RenderContext) -> Result<()> {
        Ok(())
    }
    fn after_render(&self, _ctx: &RenderContext, _outcome: &RenderOutcome) {}
    fn on_error(&self, _ctx: &RenderContext, _err: &anyhow::Error) {}
}

/// Aborts render entry immediately if the session cancellation token is set.
pub struct CancelGuardInterceptor {
    token: CancellationToken,
}

impl CancelGuardInterceptor {
    pub fn new(token: CancellationToken) -> Self {
        Self { token }
    }
}

impl RenderInterceptor for CancelGuardInterceptor {
    fn name(&self) -> &'static str {
        "cancel_guard"
    }
    fn before_render(&self, _ctx: &RenderContext) -> Result<()> {
        if self.token.is_cancelled() {
            anyhow::bail!("SDK operation cancelled");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderMetricsSnapshot {
    pub total_renders: u64,
    pub slow_renders: u64,
    pub failed_renders: u64,
    pub max_total_ms_x100: u64,
}

/// Lock-free atomic metrics interceptor tracking total renders, slow frames, and failures.
pub struct SlowFrameMetricsInterceptor {
    total_renders: AtomicU64,
    slow_renders: AtomicU64,
    failed_renders: AtomicU64,
    max_total_ms_x100: AtomicU64,
    slow_interactive_ms: f64,
    slow_settled_ms: f64,
}

impl SlowFrameMetricsInterceptor {
    pub fn new(slow_interactive_ms: f64, slow_settled_ms: f64) -> Self {
        Self {
            total_renders: AtomicU64::new(0),
            slow_renders: AtomicU64::new(0),
            failed_renders: AtomicU64::new(0),
            max_total_ms_x100: AtomicU64::new(0),
            slow_interactive_ms,
            slow_settled_ms,
        }
    }

    pub fn snapshot(&self) -> RenderMetricsSnapshot {
        RenderMetricsSnapshot {
            total_renders: self.total_renders.load(Ordering::Relaxed),
            slow_renders: self.slow_renders.load(Ordering::Relaxed),
            failed_renders: self.failed_renders.load(Ordering::Relaxed),
            max_total_ms_x100: self.max_total_ms_x100.load(Ordering::Relaxed),
        }
    }
}

impl Default for SlowFrameMetricsInterceptor {
    fn default() -> Self {
        Self::new(35.0, 150.0)
    }
}

impl RenderInterceptor for SlowFrameMetricsInterceptor {
    fn name(&self) -> &'static str {
        "slow_frame_metrics"
    }
    fn after_render(&self, ctx: &RenderContext, outcome: &RenderOutcome) {
        self.total_renders.fetch_add(1, Ordering::Relaxed);
        let threshold = if ctx.interactive {
            self.slow_interactive_ms
        } else {
            self.slow_settled_ms
        };
        if outcome.total_ms >= threshold {
            self.slow_renders.fetch_add(1, Ordering::Relaxed);
        }
        let scaled = (outcome.total_ms * 100.0).max(0.0) as u64;
        self.max_total_ms_x100.fetch_max(scaled, Ordering::Relaxed);
    }
    fn on_error(&self, _ctx: &RenderContext, _err: &anyhow::Error) {
        self.failed_renders.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct InterceptorChain {
    interceptors: Vec<Arc<dyn RenderInterceptor>>,
}

impl InterceptorChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, interceptor: Arc<dyn RenderInterceptor>) {
        self.interceptors.push(interceptor);
    }

    pub fn run_before(&self, ctx: &RenderContext) -> Result<()> {
        for interceptor in &self.interceptors {
            if let Err(err) = interceptor.before_render(ctx) {
                self.run_error(ctx, &err);
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn run_after(&self, ctx: &RenderContext, outcome: &RenderOutcome) {
        for interceptor in self.interceptors.iter().rev() {
            interceptor.after_render(ctx, outcome);
        }
    }

    pub fn run_error(&self, ctx: &RenderContext, err: &anyhow::Error) {
        for interceptor in self.interceptors.iter().rev() {
            interceptor.on_error(ctx, err);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_guard_short_circuits_and_records_failure() {
        let token = CancellationToken::default();
        let metrics = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut chain = InterceptorChain::new();
        chain.push(metrics.clone());
        chain.push(Arc::new(CancelGuardInterceptor::new(token.clone())));

        let ctx = RenderContext {
            kind: RenderKind::Preview,
            requested_width: 1024,
            requested_height: 1024,
            interactive: true,
            neutral: false,
            retouch_active: false,
        };

        assert!(chain.run_before(&ctx).is_ok());
        chain.run_after(
            &ctx,
            &RenderOutcome {
                width: 1024,
                height: 682,
                gpu_ms: 8.5,
                total_ms: 9.2,
            },
        );
        assert_eq!(metrics.snapshot().total_renders, 1);
        assert_eq!(metrics.snapshot().slow_renders, 0);

        token.cancel();
        assert!(chain.run_before(&ctx).is_err());
        assert_eq!(metrics.snapshot().failed_renders, 1);
    }
}
