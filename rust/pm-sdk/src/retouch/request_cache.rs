//! Persistent L2 retouch request cache (`requestCache`) for `ExactSettledPreview`.
//!
//! Only `RetouchQualityClass::ExactSettledPreview` payloads read/write `CachePartition::RequestCache`.
//! `InteractiveApprox` stays in-memory only and `NativeExport` never serializes intermediate
//! buffers to disk (`bounded_export` streams end-to-end).

mod codec;
mod identity;
mod store;
mod tiled;
mod writer;

use super::features::CachedFeatureDelta512;
use super::registry::{StageId, COUNT};
use super::View;
use crate::cache_hub::{RequestCachePhase, SessionCacheHub};
use crate::{AdjustParams, Session};
use anyhow::Result;
use codec::sparse_payload_bytes;
use identity::{compute_sparse_roi_manifest_identity, PayloadKind};
use std::sync::Arc;
use std::time::Instant;
use store::get_sparse_feature_deltas;
#[cfg(test)]
pub(crate) use writer::RequestCacheWriteStats;
pub(crate) use writer::SparseDeltaPersistence;

struct CacheWorkTimer {
    hub: Arc<SessionCacheHub>,
    phase: RequestCachePhase,
    started: Instant,
}

impl CacheWorkTimer {
    fn new(hub: &Arc<SessionCacheHub>, phase: RequestCachePhase) -> Self {
        Self {
            hub: Arc::clone(hub),
            phase,
            started: Instant::now(),
        }
    }
}

impl Drop for CacheWorkTimer {
    fn drop(&mut self) {
        self.hub
            .record_request_cache_timing(self.phase, self.started.elapsed().as_secs_f64() * 1000.0);
    }
}

// Cache corruption/quota/IO failure is a recoverable miss; request cancellation is not.
fn recover_cache_error<T>(
    result: Result<T>,
    cancel: &crate::CancellationToken,
) -> Result<Option<T>> {
    cancel.check()?;
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.is::<crate::SdkCancellation>() => Err(error),
        Err(error) => {
            eprintln!("[pm-sdk] requestCache: {error:#}");
            Ok(None)
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PersistentStageCtx<'a> {
    pub params: &'a AdjustParams,
    pub strengths: &'a [f32; COUNT],
    pub canvas: (u32, u32),
    pub full: (u32, u32),
    pub view: View,
    pub interactive: bool,
    pub caller_interactive: bool,
    pub any_features: bool,
    pub dir: Option<&'a std::path::Path>,
}

impl PersistentStageCtx<'_> {
    pub(super) fn native_qyd(&self) -> bool {
        self.strengths[StageId::EyeBag.index()] > 0.0
    }

    pub(super) fn native_hyq(&self) -> bool {
        self.strengths[StageId::EyeDarkCircles.index()] > 0.0 && super::features::Hyq::enabled(self.dir)
    }

    pub(super) fn native_qyg(&self) -> bool {
        self.strengths[StageId::FaceDeoil.index()] > 0.0 && super::features::QygV21::enabled(self.dir)
    }

    pub(super) fn native_eyelid(&self) -> bool {
        self.strengths[StageId::EyelidEnhance.index()] > 0.0 && super::features::EyelidV2::enabled(self.dir)
    }

    pub(super) fn native_sxb(&self) -> bool {
        self.strengths[StageId::DoubleChin.index()] > 0.0 && super::features::SxbV2::enabled(self.dir)
    }

    pub(super) fn native_jw(&self) -> bool {
        self.strengths[StageId::NeckWrinkles.index()] > 0.0 && super::features::JwV6::enabled(self.dir)
    }

    pub(super) fn native_wrinkle323(&self, id: StageId) -> bool {
        super::features::Wrinkle323Zone::from_stage_id(id).is_some()
            && self.strengths[id.index()] > 0.0
            && super::features::Wrinkles323Stage::enabled(self.dir)
    }

    pub(super) fn native_cw(&self) -> bool {
        self.strengths[StageId::LipWrinkles.index()] > 0.0 && super::features::CwV6::enabled(self.dir)
    }
}

impl Session {
    fn sparse_key(
        &self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
    ) -> Option<identity::PersistentRetouchKey> {
        if stage == StageId::EyeBag.index()
            || stage == StageId::ClothesWrinkle.index()
            || stage == StageId::FaceNeutralGrayFlat.index()
            || stage == StageId::FaceNeutralGrayStereo.index()
            || stage == StageId::DoubleChinShadow.index()
            || (stage == StageId::FaceDeoil.index() && ctx.native_qyg())
            || (stage == StageId::EyelidEnhance.index() && ctx.native_eyelid())
            || (stage == StageId::DoubleChin.index() && ctx.native_sxb())
            || (stage == StageId::NeckWrinkles.index() && ctx.native_jw())
            || (StageId::from_index(stage).is_some_and(|id| ctx.native_wrinkle323(id)))
            || (stage == StageId::LipWrinkles.index() && ctx.native_cw())
        {
            return None;
        }
        let edge = StageId::from_index(stage)?.spec().square_edge()?;
        let cache = match ctx.view {
            View::Region { .. } => self.retouch.region_caches.last(),
            view => self.retouch.caches[view.slot()].as_ref(),
        }?;
        let feat = cache.features.as_ref()?;
        self.build_persistent_key(
            ctx,
            stage,
            expected_up,
            "sparse_roi_f32delta",
            PayloadKind::FeatureDelta512,
            compute_sparse_roi_manifest_identity(feat.rois(stage), feat.origin, ctx.canvas, edge),
        )
    }

    pub(super) fn try_load_persistent_feature_delta(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
    ) -> Result<Option<Vec<CachedFeatureDelta512>>> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() {
            return Ok(None);
        }
        let prepared = (|| {
            let store = self.cache_hub.store()?.clone();
            let key = self.sparse_key(ctx, stage, expected_up)?;
            Some((store, key))
        })();
        self.cancel.check()?;
        let Some((store, key)) = prepared else {
            return Ok(None);
        };
        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
        recover_cache_error(
            get_sparse_feature_deltas(
                &self.material_cache(),
                &store,
                &key,
                &|| self.cancel.check(),
                Some(crate::execution::request_observation(self)),
            ),
            &self.cancel,
        )
        .map(Option::flatten)
    }

    pub(super) fn persist_feature_deltas_if_settled(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
        entries: &[CachedFeatureDelta512],
    ) -> Result<()> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() || entries.is_empty() {
            return Ok(());
        }
        let Some(writer) = self.cache_hub.sparse_persistence() else {
            return Ok(());
        };
        if recover_cache_error(
            sparse_payload_bytes(entries).and_then(|bytes| writer.preflight(bytes)),
            &self.cancel,
        )?
        .is_none()
        {
            return Ok(());
        }
        if let Some(key) = self.sparse_key(ctx, stage, expected_up) {
            self.cancel.check()?;
            let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
            recover_cache_error(writer.enqueue(key, entries, &self.cancel), &self.cancel)?;
        }
        self.cancel.check()
    }
}
