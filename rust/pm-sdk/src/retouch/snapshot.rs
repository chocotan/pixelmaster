use super::*;
impl RetouchRuntime {
    pub(crate) fn published_snapshot(&self) -> crate::RetouchSnapshot {
        #[cfg(feature = "wgpu-backend")]
        if let Some(accepted) = &self.export_accepted {
            let mut snapshot = accepted.published_snapshot();
            snapshot.models = (0..COUNT).filter_map(|i| {
                let slot=if self.export_shared_models[i] { &self.models[i] } else { &accepted.models[i] };
                slot.lock().unwrap_or_else(|p|p.into_inner()).as_ref().map(model_snapshot)
            }).collect();
            return snapshot;
        }
        let caches: Vec<_> = self
            .caches
            .iter()
            .filter_map(Option::as_ref)
            .chain(self.region_caches.iter())
            .map(|c| {
                (
                    &c.key,
                    &c.geom_key,
                    &c.mask_key,
                    &c.non_face_l1_key,
                    c.origin,
                    c.stages
                        .iter()
                        .map(|s| s.as_ref().map(|s| &s.upstream))
                        .collect::<Vec<_>>(),
                    c.composed_l2.as_deref().map(|(a, b, c, _)| (a, b, c)),
                )
            })
            .collect();
        let mut feature_keys: Vec<_> = self
            .feature_delta_cache
            .keys()
            .map(|key| format!("{key:?}"))
            .collect();
        feature_keys.sort();
        crate::RetouchSnapshot {
            cache_payload_key: crate::snapshot::content_key(&(
                caches,
                feature_keys,
                self.draft_l1_l2_cache
                    .as_ref()
                    .map(|c| (&c.key, c.strengths, c.sub_key, c.keep_tex_q)),
            )),
            models: self
                .models
                .iter()
                .filter_map(|slot| slot.lock().unwrap_or_else(|p|p.into_inner()).as_ref().map(model_snapshot))
                .collect(),
        }
    }
}
fn model_snapshot(model: &RetouchEndpointModel) -> crate::RetouchModelSnapshot {
    let id = model.identity();
    crate::RetouchModelSnapshot {
        id: id.id.into(), weights_sha256: id.model_sha256.into(), report_sha256: id.report_sha256.into(),
        provider: model.execution_provider().map(|p| format!("{p:?}")), session_loaded: model.session_loaded(),
    }
}
