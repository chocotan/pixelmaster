use super::*;

impl Session {
    pub(super) fn all_rois_meet_min_side(cache: Option<&Cache>, stage: usize, edge: usize) -> bool {
        let Some(cache) = cache else {
            return false;
        };
        let Some(feat) = cache.features.as_ref() else {
            return false;
        };
        let rois = feat.rois(stage);
        let min_req = ((edge as f32) * 0.70) as u32;
        !rois.is_empty()
            && rois.iter().all(|roi| {
                let [rl, rt, rr, rb] = roi.rect;
                (rr.saturating_sub(rl)).min(rb.saturating_sub(rt)) >= min_req
            })
    }

    pub(super) fn has_all_raw_wrinkles_for_cache(
        raw_map: &HashMap<u64, Vec<f32>>,
        cache: Option<&Cache>,
        stage: usize,
        prefix: u64,
    ) -> bool {
        let Some(cache) = cache else {
            return false;
        };
        let Some(feat) = cache.features.as_ref() else {
            return false;
        };
        let rois = feat.rois(stage);
        if rois.is_empty() {
            return false;
        }
        let ox = cache.origin[0];
        let oy = cache.origin[1];
        let (w, h) = (cache.base.width, cache.base.height);
        rois.iter().enumerate().all(|(roi_idx, roi)| {
            let l = roi.rect[0].saturating_sub(ox);
            let t = roi.rect[1].saturating_sub(oy);
            let r = roi.rect[2].saturating_sub(ox).min(w);
            let b = roi.rect[3].saturating_sub(oy).min(h);
            if r <= l || b <= t {
                true
            } else {
                raw_map.contains_key(&features::wrinkle_roi_key(prefix, roi_idx))
            }
        })
    }

    pub(super) fn insert_cross_scale_delta_if_eligible(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        deltas: &[features::CachedFeatureDelta512],
    ) {
        let PersistentStageCtx {
            view,
            canvas,
            interactive,
            strengths,
            ..
        } = frame.request;
        let stage = stage.index();
        if interactive
            || matches!(view, View::Region { .. })
            || canvas.0.max(canvas.1) < 1600
            || deltas.is_empty()
        {
            return;
        }
        let Some(cgk) = frame.cross_geom_key.as_deref() else {
            return;
        };
        let eligible = self.retouch.caches[view.slot()]
            .as_ref()
            .and_then(|c| c.features.as_ref())
            .is_some_and(|feat| {
                let rois = feat.rois(stage);
                deltas.iter().all(|e| {
                    rois.get(e.roi_idx).is_some_and(|roi| {
                        let [rl, rt, rr, rb] = roi.rect;
                        let min_req = ((e.edge as f32) * 0.70) as u32;
                        (rr.saturating_sub(rl)).min(rb.saturating_sub(rt)) >= min_req
                    })
                })
            });
        if eligible {
            self.retouch.insert_feature_delta(
                feature_delta_key(
                    cgk,
                    strengths,
                    frame.sub.wocan_keep,
                    stage,
                    StageQuality::Exact,
                ),
                deltas.to_vec(),
            );
        }
    }
}
