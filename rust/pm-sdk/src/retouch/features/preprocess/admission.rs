//! Mask flight ownership and CPU memory accounting. A denied reservation
//! lets a foreground request use its normal uncached builder.
use super::{
    PrepareAccess, PrepareJob, PrepareScope, PrepareState, RetouchPreprocessCache,
    CHECKPOINT_INTERVAL,
};
use crate::retouch::features::{
    mask_cache::build_roi_mask_with_gate, shape_warp_active, CachedRoiMask, Context, Roi,
    RoiMaskKey,
};
use anyhow::Result;
use std::sync::{atomic::Ordering, Arc};

// The same allowance is charged when reserving a mask and when publishing it.
const MASK_METADATA_BYTES: u64 = 256;
// Conservative live morphology arrays plus separable-filter scratch for a 512px mask.
const MASK_WORKSPACE_BYTES: u64 = 32 * 1024 * 1024;
const CONTEXT_OVERHEAD_BYTES: u64 = 64 * 1024;
const MAKEUP_PROXY_BYTES_PER_PIXEL: u64 = 8;
const WARP_CONTEXT_BYTES: u64 = 16 * 1024 * 1024;
const FLOAT_BYTES: u64 = std::mem::size_of::<f32>() as u64;

enum MaskAdmission<'a> {
    Hit(Arc<CachedRoiMask>),
    Build(PrepareFlight<'a>),
    Unavailable,
}

impl PrepareAccess {
    /// Cache short-circuit and miss computation are identical for foreground and background.
    /// A denied speculative allocation returns None; foreground uses its normal uncached builder.
    pub(in crate::retouch::features) fn get_or_prepare(
        &self,
        context: &Context,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        need_gate: bool,
    ) -> Result<Option<Arc<CachedRoiMask>>> {
        self.checkpoint()?;
        let key = RoiMaskKey {
            rect,
            edge,
            slot: roi.slot,
            semantic: roi.semantic,
            iris: roi.iris,
            mode: roi.mode,
        };

        let mut flight = match self.admit_mask(key, need_gate)? {
            MaskAdmission::Hit(mask) => return Ok(Some(mask)),
            MaskAdmission::Unavailable => return Ok(None),
            MaskAdmission::Build(flight) => flight,
        };
        // No cache or document lock is held across morphology or its checkpoints.
        let mut mask =
            build_roi_mask_with_gate(context, roi, rect, edge, need_gate, &|| self.checkpoint())?;
        Arc::get_mut(&mut mask)
            .expect("fresh prepare mask")
            .preprocess_hits = Some(Arc::clone(&self.cache.consumed));
        self.publish_mask(&mut flight, &mask)?;
        Ok(Some(mask))
    }

    fn admit_mask(&self, key: RoiMaskKey, need_gate: bool) -> Result<MaskAdmission<'_>> {
        let RoiMaskKey {
            rect, edge, iris, ..
        } = key;
        let flight_key = (self.scope.clone(), key);
        let roi_bytes =
            u64::from(rect[2].saturating_sub(rect[0])) * u64::from(rect[3].saturating_sub(rect[1]));
        let mask_channels = if iris { 2 } else { 1 };
        let mask_bytes = edge as u64 * edge as u64 * FLOAT_BYTES * mask_channels;
        let gate_bytes = if need_gate { roi_bytes } else { 0 };
        let reserved = MASK_WORKSPACE_BYTES + mask_bytes + gate_bytes + MASK_METADATA_BYTES;
        let mut waited = false;
        loop {
            self.checkpoint()?;
            let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.scope.as_ref() != Some(&self.scope) {
                return Ok(MaskAdmission::Unavailable);
            }
            if let Some(mask) = state
                .masks
                .get(&key)
                .filter(|m| !need_gate || !m.any_nonzero || m.gate_roi.len() as u64 == roi_bytes)
                .cloned()
            {
                state.stats.cache_hits += 1;
                if self.background_generation.is_none() {
                    state.stats.imported_masks += 1;
                    mask.record_preprocess_consumption();
                }
                return Ok(MaskAdmission::Hit(mask));
            }
            if state.inflight.contains(&flight_key) {
                if !waited {
                    state.stats.deduplicated_waits += 1;
                    waited = true;
                }
                let (guard, _) = self
                    .cache
                    .changed
                    .wait_timeout(state, CHECKPOINT_INTERVAL)
                    .unwrap_or_else(|p| p.into_inner());
                drop(guard);
                continue;
            }
            if !self.cache.reserve_locked(&mut state, reserved) {
                return Ok(MaskAdmission::Unavailable);
            }
            state.inflight.insert(flight_key.clone());
            state.stats.cache_misses += 1;

            return Ok(MaskAdmission::Build(PrepareFlight {
                cache: &self.cache,
                key: flight_key,
                reserved,
            }));
        }
    }

    fn publish_mask(
        &self,
        flight: &mut PrepareFlight<'_>,
        mask: &Arc<CachedRoiMask>,
    ) -> Result<()> {
        let key = flight.key.1;
        self.cancel.with_current_operation_commit(&self.stamp, || {
            let epoch = self.epoch.lock().unwrap_or_else(|p| p.into_inner());
            let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
            anyhow::ensure!(
                *epoch == self.expected_epoch,
                "document changed before preparation publication"
            );
            if let Some(generation) = self.background_generation {
                anyhow::ensure!(
                    state.generation == generation,
                    "stale preparation cannot publish"
                );
            }
            // Builder scratch has been freed; transfer its reservation to resident mask ownership.
            state.reserved_bytes -= flight.reserved;
            flight.reserved = 0;
            if state.scope.as_ref() == Some(&self.scope) {
                let previous = state.masks.get(&key).map_or(0, |m| m.owned_bytes());
                let total = state.stats.resident_bytes - previous + mask.owned_bytes();
                anyhow::ensure!(
                    total + state.reserved_bytes <= self.cache.budget_bytes,
                    "prepared masks exceed RAM budget"
                );
                state.stats.resident_bytes = total;
                state.stats.published_masks += 1;
                state.masks.insert(key, Arc::clone(mask));
            }
            Ok(())
        })
    }
}

/// The builder owns this reservation even when a different scope becomes current.
/// Release the flight key and wake waiters on every exit, including builder failures.
pub(super) struct PrepareFlight<'a> {
    pub(super) cache: &'a RetouchPreprocessCache,
    pub(super) key: (PrepareScope, RoiMaskKey),
    pub(super) reserved: u64,
}

impl Drop for PrepareFlight<'_> {
    fn drop(&mut self) {
        let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
        state.reserved_bytes -= self.reserved;
        state.inflight.remove(&self.key);
        self.cache.changed.notify_all();
    }
}

pub(super) struct ContextReservation<'a> {
    cache: &'a RetouchPreprocessCache,
    bytes: u64,
}

impl Drop for ContextReservation<'_> {
    fn drop(&mut self) {
        self.cache
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reserved_bytes -= self.bytes;
    }
}

impl ContextReservation<'_> {
    pub(super) fn publish(
        &mut self,
        job: &PrepareJob,
        context: Context,
        completed: bool,
    ) -> Result<()> {
        job.access
            .cancel
            .with_current_operation_commit(&job.access.stamp, || {
                let epoch = job.access.epoch.lock().unwrap_or_else(|p| p.into_inner());
                let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
                anyhow::ensure!(
                    *epoch == job.access.expected_epoch
                        && Some(state.generation) == job.access.background_generation
                        && state.scope.as_ref() == Some(&job.access.scope),
                    "stale preparation cannot complete its plan"
                );
                // Transfer the existing CPU owner; the foreground must not scan the bank again.
                let previous = state.context.as_ref().map_or(0, |(_, bytes)| *bytes);
                let context_bytes = self.bytes;
                state.stats.resident_bytes = state.stats.resident_bytes - previous + context_bytes;
                state.reserved_bytes -= self.bytes;
                self.bytes = 0;
                state.context = Some((context, context_bytes));
                state.prepared = completed;
                Ok(())
            })
    }
}

impl RetouchPreprocessCache {
    pub(super) fn reserve_locked(&self, state: &mut PrepareState, bytes: u64) -> bool {
        let total = state
            .stats
            .resident_bytes
            .saturating_add(state.reserved_bytes)
            .saturating_add(bytes);
        if total > self.budget_bytes {
            state.stats.budget_skips += 1;
            return false;
        }
        state.reserved_bytes += bytes;
        state.stats.peak_reserved_bytes = state.stats.peak_reserved_bytes.max(total);
        true
    }

    pub(super) fn reserve_context(&self, job: &PrepareJob) -> Option<ContextReservation<'_>> {
        let (width, height) = job.access.scope.canvas;
        let skin_bytes = u64::from(width) * u64::from(height) * FLOAT_BYTES * 2;
        let makeup_bytes = if job.params.makeup_protect > 0.5 {
            u64::from(job.analysis.proxy_width)
                * u64::from(job.analysis.proxy_height)
                * MAKEUP_PROXY_BYTES_PER_PIXEL
        } else {
            0
        };
        let warp_bytes = if shape_warp_active(&job.params) {
            WARP_CONTEXT_BYTES
        } else {
            0
        };
        let bytes = CONTEXT_OVERHEAD_BYTES + makeup_bytes + warp_bytes + skin_bytes;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        // Leave room for the first mask scratch. Only the Context bytes remain
        // reserved here. Each ROI charges its own scratch until it is ready.
        if state.stats.resident_bytes + state.reserved_bytes + bytes + MASK_WORKSPACE_BYTES
            > self.budget_bytes
        {
            state.stats.budget_skips += 1;
            return None;
        }
        if !self.reserve_locked(&mut state, bytes) {
            return None;
        }
        Some(ContextReservation { cache: self, bytes })
    }
}

impl CachedRoiMask {
    fn owned_bytes(&self) -> u64 {
        (self.mask_512.pixels().len() + self.preserved_512.as_ref().map_or(0, |m| m.pixels().len()))
            as u64
            * FLOAT_BYTES
            + self.gate_roi.capacity() as u64
            + MASK_METADATA_BYTES
    }

    pub(in crate::retouch::features) fn record_preprocess_consumption(&self) {
        if let Some(hits) = &self.preprocess_hits {
            hits.fetch_add(1, Ordering::Relaxed);
        }
    }
}
