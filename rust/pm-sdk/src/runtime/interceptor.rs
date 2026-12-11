//! Interceptor / Chain-of-Responsibility pattern for render lifecycle governance
//! (cancellation gating, slow-frame metrics, error telemetry).
use crate::{CancellationToken, SdkCancellation};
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
    /// Lower values enter first; equal values retain registration order.
    /// Ordering is sampled at registration, not on each render.
    fn order(&self) -> i32 {
        0
    }
    /// Lower values complete first, independently of `order`.
    /// `None` unwinds the main order (including registration ties) in reverse.
    /// Equal explicit values retain registration order; implicit hooks at the
    /// same effective rank (`-order`) run before explicitly ranked hooks.
    fn after_order(&self) -> Option<i32> {
        None
    }
    fn before_render(&self, _ctx: &RenderContext) -> Result<()> {
        Ok(())
    }
    /// Lifecycle notification only; numeric postprocessing belongs in the render body.
    fn after_render(&self, _ctx: &RenderContext, _outcome: &RenderOutcome) {}
    fn on_error(&self, _ctx: &RenderContext, _err: &anyhow::Error) {}
    /// Existing interceptors continue to observe cancellation through `on_error`.
    fn on_cancel(&self, ctx: &RenderContext, err: &anyhow::Error) {
        self.on_error(ctx, err);
    }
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
        self.token.check()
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

#[derive(Clone)]
struct RegisteredInterceptor {
    interceptor: Arc<dyn RenderInterceptor>,
    order: i32,
    after_order: Option<i32>,
    registration: usize,
}

impl RegisteredInterceptor {
    fn after_key(&self) -> (i64, bool, usize) {
        match self.after_order {
            Some(order) => (i64::from(order), true, self.registration),
            None => (
                -i64::from(self.order),
                false,
                usize::MAX - self.registration,
            ),
        }
    }
}

#[derive(Clone, Default)]
struct InterceptorPlan {
    before: Vec<RegisteredInterceptor>,
    after: Vec<usize>,
}

impl InterceptorPlan {
    fn run_after(&self, ctx: &RenderContext, outcome: &RenderOutcome) {
        for &index in &self.after {
            self.before[index].interceptor.after_render(ctx, outcome);
        }
    }

    fn run_error(&self, ctx: &RenderContext, err: &anyhow::Error, entered: usize) {
        let cancelled = err.is::<SdkCancellation>();
        for &index in &self.after {
            if index < entered {
                let interceptor = &self.before[index].interceptor;
                if cancelled {
                    interceptor.on_cancel(ctx, err);
                } else {
                    interceptor.on_error(ctx, err);
                }
            }
        }
    }
}

/// Registration builds an immutable plan shared with in-flight invocations.
/// Successful render entry/completion only clones an Arc; it never sorts or allocates a Vec.
#[derive(Clone, Default)]
pub struct InterceptorChain {
    plan: Arc<InterceptorPlan>,
}

impl InterceptorChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, interceptor: Arc<dyn RenderInterceptor>) {
        let order = interceptor.order();
        let after_order = interceptor.after_order();
        let plan = Arc::make_mut(&mut self.plan);
        let registration = plan.before.len();
        plan.before.push(RegisteredInterceptor {
            interceptor,
            order,
            after_order,
            registration,
        });
        plan.before
            .sort_unstable_by_key(|entry| (entry.order, entry.registration));
        plan.after.clear();
        plan.after.extend(0..plan.before.len());
        plan.after
            .sort_unstable_by_key(|&index| plan.before[index].after_key());
    }

    /// Owned boundary for Session entry points: no borrow of the chain survives
    /// this call, so the render body can freely borrow its Session mutably.
    /// Finish with the original result; errors (including cancellation) are returned unchanged.
    ///
    /// ```ignore
    /// let invocation = self.interceptors.begin(ctx)?;
    /// let result = self.render_preview_with_mode_inner(recipe, options, interactive, skip_histogram);
    /// invocation.finish(result, |frame| RenderOutcome {
    ///     width: frame.width,
    ///     height: frame.height,
    ///     gpu_ms: frame.gpu_ms,
    ///     total_ms: frame.timings.total_native_ms,
    /// })
    /// ```
    pub fn begin(&self, ctx: RenderContext) -> Result<RenderInvocation> {
        self.run_before(&ctx)?;
        Ok(RenderInvocation {
            plan: self.plan.clone(),
            ctx,
            completed: false,
        })
    }

    /// Compatibility API. A failing hook has entered and receives the error;
    /// hooks whose `before_render` was never called receive no notification.
    /// Session entry points should use `begin` / `RenderInvocation::finish` instead
    /// of manually pairing this method with `run_after` or `run_error`.
    pub fn run_before(&self, ctx: &RenderContext) -> Result<()> {
        for (index, entry) in self.plan.before.iter().enumerate() {
            if let Err(err) = entry.interceptor.before_render(ctx) {
                self.plan.run_error(ctx, &err, index + 1);
                return Err(err);
            }
        }
        Ok(())
    }

    /// Compatibility completion for callers that successfully ran all before hooks.
    pub fn run_after(&self, ctx: &RenderContext, outcome: &RenderOutcome) {
        self.plan.run_after(ctx, outcome);
    }

    /// Compatibility failure notification for a fully entered chain. Do not call
    /// again after `run_before` fails: that method already closed its entered prefix.
    pub fn run_error(&self, ctx: &RenderContext, err: &anyhow::Error) {
        self.plan.run_error(ctx, err, self.plan.before.len());
    }
}

/// An owned, single-use render boundary. Dropping it unfinished reports an error;
/// it does not fabricate a successful result or a request cancellation.
#[must_use = "finish the invocation with its render result"]
pub struct RenderInvocation {
    plan: Arc<InterceptorPlan>,
    ctx: RenderContext,
    completed: bool,
}

impl RenderInvocation {
    /// Consumes the boundary so success, error or cancellation is notified once.
    /// The outcome mapper runs only on success, after all numeric rendering work.
    pub fn finish<T>(
        mut self,
        result: Result<T>,
        outcome: impl FnOnce(&T) -> RenderOutcome,
    ) -> Result<T> {
        match &result {
            Ok(value) => {
                let outcome = outcome(value);
                self.completed = true;
                self.plan.run_after(&self.ctx, &outcome);
            }
            Err(err) => {
                self.completed = true;
                self.plan.run_error(&self.ctx, err, self.plan.before.len());
            }
        }
        result
    }
}

impl Drop for RenderInvocation {
    fn drop(&mut self) {
        if !self.completed {
            self.completed = true;
            self.plan.run_error(
                &self.ctx,
                &anyhow::anyhow!("render invocation dropped without completion"),
                self.plan.before.len(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    type Events = Arc<Mutex<Vec<(&'static str, &'static str)>>>;

    struct Probe {
        name: &'static str,
        order: i32,
        after: Option<i32>,
        events: Events,
        reject: bool,
    }

    impl RenderInterceptor for Probe {
        fn name(&self) -> &'static str {
            self.name
        }
        fn order(&self) -> i32 {
            self.order
        }
        fn after_order(&self) -> Option<i32> {
            self.after
        }
        fn before_render(&self, _ctx: &RenderContext) -> Result<()> {
            self.events.lock().unwrap().push((self.name, "before"));
            anyhow::ensure!(!self.reject, "rejected {}", self.name);
            Ok(())
        }
        fn after_render(&self, _ctx: &RenderContext, _outcome: &RenderOutcome) {
            self.events.lock().unwrap().push((self.name, "after"));
        }
        fn on_error(&self, _ctx: &RenderContext, _err: &anyhow::Error) {
            self.events.lock().unwrap().push((self.name, "error"));
        }
        fn on_cancel(&self, _ctx: &RenderContext, _err: &anyhow::Error) {
            self.events.lock().unwrap().push((self.name, "cancel"));
        }
    }

    fn push_probe(
        chain: &mut InterceptorChain,
        events: &Events,
        name: &'static str,
        order: i32,
        after: Option<i32>,
        reject: bool,
    ) {
        chain.push(Arc::new(Probe {
            name,
            order,
            after,
            events: events.clone(),
            reject,
        }));
    }

    fn context() -> RenderContext {
        RenderContext {
            kind: RenderKind::Preview,
            requested_width: 1024,
            requested_height: 1024,
            interactive: true,
            neutral: false,
            retouch_active: false,
        }
    }

    fn outcome() -> RenderOutcome {
        RenderOutcome {
            width: 1024,
            height: 682,
            gpu_ms: 8.5,
            total_ms: 9.2,
        }
    }

    #[test]
    fn independent_after_order_and_equal_explicit_ranks_are_stable() {
        let events = Events::default();
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "a", 20, Some(0), false);
        push_probe(&mut chain, &events, "b", -10, Some(10), false);
        push_probe(&mut chain, &events, "c", 0, Some(0), false);

        for terminal in ["after", "error", "cancel"] {
            events.lock().unwrap().clear();
            let invocation = chain.begin(context()).unwrap();
            let result = match terminal {
                "after" => Ok(42),
                "error" => Err(anyhow::anyhow!("render failed")),
                _ => Err(SdkCancellation {
                    operation_generation: 4,
                    current_generation: 5,
                }
                .into()),
            };
            let result = invocation.finish(result, |_| outcome());
            assert_eq!(result.is_ok(), terminal == "after");
            assert_eq!(
                *events.lock().unwrap(),
                [
                    ("b", "before"),
                    ("c", "before"),
                    ("a", "before"),
                    ("a", terminal),
                    ("c", terminal),
                    ("b", terminal),
                ]
            );
        }
    }

    #[test]
    fn default_after_order_reverses_main_order_and_registration_ties() {
        let events = Events::default();
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "a", 0, None, false);
        push_probe(&mut chain, &events, "b", i32::MIN, None, false);
        push_probe(&mut chain, &events, "c", 0, None, false);
        push_probe(&mut chain, &events, "d", i32::MAX, None, false);

        chain
            .begin(context())
            .unwrap()
            .finish(Ok(()), |_| outcome())
            .unwrap();
        assert_eq!(
            *events.lock().unwrap(),
            [
                ("b", "before"),
                ("a", "before"),
                ("c", "before"),
                ("d", "before"),
                ("d", "after"),
                ("c", "after"),
                ("a", "after"),
                ("b", "after"),
            ]
        );
    }

    #[test]
    fn mixed_after_orders_have_a_deterministic_tie_break() {
        let events = Events::default();
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "explicit", 0, Some(0), false);
        push_probe(&mut chain, &events, "default_a", 0, None, false);
        push_probe(&mut chain, &events, "default_b", 0, None, false);

        chain.run_after(&context(), &outcome());
        assert_eq!(
            *events.lock().unwrap(),
            [
                ("default_b", "after"),
                ("default_a", "after"),
                ("explicit", "after"),
            ]
        );
    }

    #[test]
    fn before_failure_closes_only_the_entered_prefix_in_after_order() {
        for legacy in [false, true] {
            let events = Events::default();
            let mut chain = InterceptorChain::new();
            push_probe(&mut chain, &events, "unvisited", 20, Some(-100), false);
            push_probe(&mut chain, &events, "reject", 10, Some(5), true);
            push_probe(&mut chain, &events, "entered", 0, Some(0), false);

            let err = if legacy {
                chain.run_before(&context()).unwrap_err()
            } else {
                chain.begin(context()).err().unwrap()
            };
            assert_eq!(err.to_string(), "rejected reject");
            assert_eq!(
                *events.lock().unwrap(),
                [
                    ("entered", "before"),
                    ("reject", "before"),
                    ("entered", "error"),
                    ("reject", "error"),
                ]
            );
        }
    }

    #[test]
    fn successful_finish_preserves_value_and_notifies_once() {
        let events = Events::default();
        let metrics = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "probe", 0, None, false);
        chain.push(metrics.clone());
        let value = Box::new(42);
        let address = &*value as *const i32;
        let mut mapped = 0;
        let result = chain
            .begin(context())
            .unwrap()
            .finish(Ok(value), |value| {
                assert_eq!(**value, 42);
                mapped += 1;
                outcome()
            })
            .unwrap();

        assert_eq!(&*result as *const i32, address);
        assert_eq!(mapped, 1);
        assert_eq!(metrics.snapshot().total_renders, 1);
        assert_eq!(metrics.snapshot().failed_renders, 0);
        assert_eq!(
            *events.lock().unwrap(),
            [("probe", "before"), ("probe", "after")]
        );
    }

    #[test]
    fn error_finish_returns_the_original_error_and_skips_outcome_mapper() {
        let events = Events::default();
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "probe", 0, None, false);
        let error =
            anyhow::Error::new(std::io::Error::other("render failed")).context("original context");
        let address = error.root_cause() as *const _;
        let returned = chain
            .begin(context())
            .unwrap()
            .finish::<()>(Err(error), |_| panic!("must not map an error"))
            .unwrap_err();

        assert!(std::ptr::eq(address, returned.root_cause()));
        assert!(returned.is::<std::io::Error>());
        assert_eq!(returned.to_string(), "original context");
        assert_eq!(
            *events.lock().unwrap(),
            [("probe", "before"), ("probe", "error")]
        );
    }

    #[test]
    fn cancellation_finish_is_typed_and_legacy_error_hooks_run_once() {
        let events = Events::default();
        let token = CancellationToken::default();
        let metrics = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "probe", 0, None, false);
        chain.push(metrics.clone());
        let invocation = chain.begin(context()).unwrap();
        token.cancel();
        let error = token.check().unwrap_err().context("during render");
        let returned = invocation
            .finish::<()>(Err(error), |_| panic!("must not map cancellation"))
            .unwrap_err();

        assert!(returned.is::<SdkCancellation>());
        assert_eq!(returned.to_string(), "during render");
        assert_eq!(metrics.snapshot().total_renders, 0);
        assert_eq!(metrics.snapshot().failed_renders, 1);
        assert_eq!(
            *events.lock().unwrap(),
            [("probe", "before"), ("probe", "cancel")]
        );
    }

    #[test]
    fn entry_cancellation_notifies_no_unvisited_hooks() {
        let events = Events::default();
        let token = CancellationToken::default();
        let metrics = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "entered", 0, None, false);
        chain.push(metrics.clone());
        chain.push(Arc::new(CancelGuardInterceptor::new(token.clone())));
        push_probe(&mut chain, &events, "unvisited", 0, None, false);
        token.cancel();

        let error = chain.begin(context()).err().unwrap();
        assert!(error.is::<SdkCancellation>());
        assert_eq!(metrics.snapshot().failed_renders, 1);
        assert_eq!(
            *events.lock().unwrap(),
            [("entered", "before"), ("entered", "cancel")]
        );
    }

    #[test]
    fn dropping_an_unfinished_invocation_reports_failure_once() {
        let events = Events::default();
        let metrics = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "probe", 0, None, false);
        chain.push(metrics.clone());
        drop(chain.begin(context()).unwrap());

        assert_eq!(metrics.snapshot().failed_renders, 1);
        assert_eq!(
            *events.lock().unwrap(),
            [("probe", "before"), ("probe", "error")]
        );
    }

    #[test]
    fn registration_does_not_change_an_active_invocations_plan() {
        let events = Events::default();
        let mut chain = InterceptorChain::new();
        push_probe(&mut chain, &events, "original", 0, None, false);
        let invocation = chain.begin(context()).unwrap();
        push_probe(&mut chain, &events, "new", -1, None, false);
        invocation.finish(Ok(()), |_| outcome()).unwrap();
        assert_eq!(
            *events.lock().unwrap(),
            [("original", "before"), ("original", "after")]
        );
        events.lock().unwrap().clear();
        chain
            .begin(context())
            .unwrap()
            .finish(Ok(()), |_| outcome())
            .unwrap();
        assert_eq!(
            *events.lock().unwrap(),
            [
                ("new", "before"),
                ("original", "before"),
                ("original", "after"),
                ("new", "after"),
            ]
        );
    }

    #[test]
    fn ordering_is_sampled_only_at_registration() {
        struct Ordered(Arc<AtomicU64>);
        impl RenderInterceptor for Ordered {
            fn name(&self) -> &'static str {
                "ordered"
            }
            fn order(&self) -> i32 {
                self.0.fetch_add(1, Ordering::Relaxed);
                0
            }
            fn after_order(&self) -> Option<i32> {
                self.0.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
        let reads = Arc::new(AtomicU64::new(0));
        let mut chain = InterceptorChain::new();
        chain.push(Arc::new(Ordered(reads.clone())));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        for _ in 0..2 {
            chain
                .begin(context())
                .unwrap()
                .finish(Ok(()), |_| outcome())
                .unwrap();
        }
        assert_eq!(reads.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn owned_boundary_allows_mutating_the_session_during_render() {
        struct Session {
            interceptors: InterceptorChain,
            rendered: u32,
        }
        impl Session {
            fn render_inner(&mut self) -> Result<u32> {
                self.rendered += 1;
                Ok(self.rendered)
            }
            fn render(&mut self) -> Result<u32> {
                let invocation = self.interceptors.begin(context())?;
                let result = self.render_inner();
                invocation.finish(result, |_| outcome())
            }
        }
        let mut session = Session {
            interceptors: InterceptorChain::new(),
            rendered: 0,
        };
        assert_eq!(session.render().unwrap(), 1);
    }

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
