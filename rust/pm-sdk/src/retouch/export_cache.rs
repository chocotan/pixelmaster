//! File jobs retain accepted caches by ownership; loaded sessions are reused without eviction.
use super::*;
impl RetouchRuntime {
    pub(crate) fn is_private_export(&self) -> bool {
        self.export_accepted.is_some()
    }
    pub(crate) fn begin_private_file_cache(&mut self) -> Result<()> {
        anyhow::ensure!(self.export_accepted.is_none(), "retouch file cache scope already active");
        let private = Self::with_strategy(self.vram_strategy.clone());
        let accepted = Box::new(std::mem::replace(self, private));
        for i in 0..COUNT {
            if accepted.models[i].lock().unwrap_or_else(|p|p.into_inner()).as_ref().is_some_and(|m| m.session_loaded()) {
                self.export_shared_models[i] = true;
                self.models[i] = accepted.models[i].clone();
            }
        }
        self.model_lru = accepted.model_lru.clone();
        self.export_accepted = Some(accepted);
        Ok(())
    }
    pub(crate) fn end_private_file_cache(&mut self) {
        if let Some(accepted) = self.export_accepted.take() {
            // Rolls back only export frame/tile/delta caches and restores accepted witness/L2;
            // shared ORT sessions loaded into `Session.retouch_pool` stay pooled across exports.
            *self = *accepted;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_file_caches_retain_the_exact_accepted_allocation() -> Result<()> {
        let mut runtime = RetouchRuntime::default();
        runtime.caches[0] = Some(Cache {
            key: "accepted".into(), geom_key: "geometry".into(), mask_key: "mask".into(), non_face_l1_key: "non-face".into(),
            origin: [0, 0], base_id: next_retouch_buffer_id(), base: Frame { width: 1, height: 1, rgba: vec![91, 73, 55, 255], mip: 0, gpu_ms: 0. },
            stages: std::array::from_fn(|_| None), features: None, #[cfg(test)] skin_masks: [None, None], composed_l2_id: 0, composed_l2: None, composed_l2_prefix: None,
            base_rgb_f32: None, roi_inputs: HashMap::new(), native_hd_roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
        });
        let pointer = runtime.caches[0].as_ref().unwrap().base.rgba.as_ptr();
        let before = runtime.published_snapshot();
        runtime.begin_private_file_cache()?;
        assert!(runtime.caches[0].is_none());
        assert!(runtime.begin_private_file_cache().is_err());
        runtime.region_caches.push(Cache {
            key: "private-region".into(), geom_key: "geometry".into(), mask_key: "mask".into(), non_face_l1_key: "non-face".into(),
            origin: [0, 0], base_id: next_retouch_buffer_id(), base: Frame { width: 1, height: 1, rgba: vec![11, 13, 15, 255], mip: 0, gpu_ms: 0. },
            stages: std::array::from_fn(|_| None), features: None, #[cfg(test)] skin_masks: [None, None], composed_l2_id: 0, composed_l2: None, composed_l2_prefix: None,
            base_rgb_f32: None, roi_inputs: HashMap::new(), native_hd_roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
        });
        assert_eq!(runtime.published_snapshot(), before);
        runtime.end_private_file_cache();
        assert_eq!(runtime.published_snapshot(), before);
        assert_eq!(runtime.caches[0].as_ref().unwrap().base.rgba.as_ptr(), pointer);
        assert!(runtime.region_caches.is_empty());
        Ok(())
    }
}
