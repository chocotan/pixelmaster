//! Consume only contexts prepared for the same source, owners and full preview canvas.
use super::{PrepareAccess, RetouchPreprocessCache};
use crate::{
    retouch::{
        features::{makeup_field, Context},
        View,
    },
    Session,
};
use anyhow::{Context as _, Result};
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use std::sync::Arc;

impl PrepareAccess {
    fn take_context(&self, analysis: &Arc<PhotoAnalysis>) -> Result<Option<Context>> {
        self.checkpoint()?;
        self.cancel.with_current_operation_commit(&self.stamp, || {
            let epoch = self.epoch.lock().unwrap_or_else(|p| p.into_inner());
            anyhow::ensure!(*epoch == self.expected_epoch, "stale prepared Context");
            let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.scope.as_ref() != Some(&self.scope) {
                return Ok(None);
            }
            Ok(state.context.take().map(|(mut context, bytes)| {
                state.stats.resident_bytes -= bytes;
                context.analysis = Arc::clone(analysis);
                context
            }))
        })
    }
}

impl Session {
    /// Consume the exact background Context, including its lazily prepared ROI families.
    #[cfg(test)]
    pub(in crate::retouch) fn retouch_feature_context(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Context> {
        let optical = self.resolve_optical_lut_for_params(params);
        self.retouch_feature_context_with_optical(params, canvas, optical)
    }

    pub(in crate::retouch) fn retouch_feature_context_with_optical(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Result<Context> {
        let started = std::time::Instant::now();
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("局部精修模型需要人像蒙版分析")?;

        let prepared = match self.retouch_prepare_access(params, optical.as_deref(), canvas)? {
            Some(access) => access.take_context(analysis)?,
            None => None,
        };
        let hit = prepared.is_some();
        let context = match prepared {
            Some(mut context) => {
                // The worker has no decoded image. Bind the original pixels after
                // transferring ownership, outside every cancellation or cache lock.
                if context.makeup_protect && self.doc.decoded.is_some() {
                    context.makeup_proxy =
                        makeup_field(analysis, params.face_selection()?, self.doc.decoded.as_deref());
                }
                context
            }
            None => Context::new_with_optical(
                Arc::clone(analysis),
                params,
                canvas,
                optical,
                self.doc.decoded.as_deref(),
            )?,
        };
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!(
                "[retouch_prepare] phase=context foreground_hit={hit} wall_ms={:.6}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(context)
    }

    /// Refresh once per render after lazy Context creation, before feature execution. Region and
    /// different canvas sizes retain their existing path, including regions at origin (0, 0).
    #[cfg(test)]
    pub(in crate::retouch) fn bind_retouch_preprocess(
        &mut self,
        view: View,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<()> {
        let optical = self.resolve_optical_lut_for_params(params);
        self.bind_retouch_preprocess_with_optical(view, params, canvas, optical)
    }

    pub(in crate::retouch) fn bind_retouch_preprocess_with_optical(
        &mut self,
        view: View,
        params: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Result<()> {
        let access = if matches!(view, View::Preview | View::Comparison) {
            self.retouch_prepare_access(params, optical.as_deref(), canvas)?
        } else {
            None
        };
        let Some(cache) = self.retouch.cache_mut(view) else {
            return Ok(());
        };
        let Some(context) = cache.features.as_mut() else {
            return Ok(());
        };
        if cache.origin != [0, 0]
            || context.origin != [0, 0]
            || (cache.base.width, cache.base.height) != canvas
            || context.canvas != canvas
        {
            context.prepare_access = None;
            return Ok(());
        }
        if let Some(access) = &access {
            let same_analysis = access.scope.analysis
                == self
                    .cache_hub
                    .analysis_component_digest_cached(&context.analysis);

            let analysis = self
                .doc
                .analysis
                .as_ref()
                .context("missing preparation analysis")?;
            if context.prepare_geometry != access.scope.geometry || !same_analysis {
                *context = Context::new_with_optical(
                    Arc::clone(analysis),
                    params,
                    canvas,
                    optical,
                    self.doc.decoded.as_deref(),
                )?;
                cache.roi_masks.clear();
                #[cfg(test)]
                {
                    cache.skin_masks = [None, None];
                }
            } else {
                // The same analysis content may have been reinstalled with a new owner.
                context.analysis = Arc::clone(analysis);
            }
            RetouchPreprocessCache::activate_locked(
                &mut access.cache.state.lock().unwrap_or_else(|p| p.into_inner()),
                &access.scope,
            );
        }
        context.prepare_access = access;
        Ok(())
    }
}
