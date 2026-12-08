//! File jobs retain accepted caches by ownership; loaded sessions are reused without eviction.
use super::*;
impl RetouchRuntime {
    pub(crate) fn begin_private_file_cache(&mut self) -> Result<()> {
        anyhow::ensure!(self.export_accepted.is_none(), "retouch file cache scope already active");
        let private = Self::with_strategy(self.vram_strategy.clone());
        let mut accepted = Box::new(std::mem::replace(self, private));
        for i in 0..COUNT {
            if accepted.models[i].as_ref().is_some_and(|m| m.session_loaded()) {
                self.export_shared_models[i] = true;
                self.models[i] = accepted.models[i].take();
            }
        }
        self.model_lru = accepted.model_lru.clone();
        self.export_accepted = Some(accepted);
        Ok(())
    }
    pub(crate) fn end_private_file_cache(&mut self) {
        if let Some(mut accepted) = self.export_accepted.take() {
            for i in 0..COUNT {
                if self.export_shared_models[i] { accepted.models[i] = self.models[i].take(); }
            }
            // Drops only the job's private frames/endpoints and newly initialized sessions.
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
            origin: [0, 0], base: Frame { width: 1, height: 1, rgba: vec![91, 73, 55, 255], mip: 0, gpu_ms: 0. },
            stages: std::array::from_fn(|_| None), features: None, skin_masks: [None, None], composed_l2: None,
            base_rgb_f32: None, roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
        });
        let pointer = runtime.caches[0].as_ref().unwrap().base.rgba.as_ptr();
        let before = runtime.published_snapshot();
        runtime.begin_private_file_cache()?;
        assert!(runtime.caches[0].is_none());
        assert!(runtime.begin_private_file_cache().is_err());
        runtime.region_caches.push(Cache {
            key: "private-region".into(), geom_key: "geometry".into(), mask_key: "mask".into(), non_face_l1_key: "non-face".into(),
            origin: [0, 0], base: Frame { width: 1, height: 1, rgba: vec![11, 13, 15, 255], mip: 0, gpu_ms: 0. },
            stages: std::array::from_fn(|_| None), features: None, skin_masks: [None, None], composed_l2: None,
            base_rgb_f32: None, roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
        });
        assert_eq!(runtime.published_snapshot(), before);
        runtime.end_private_file_cache();
        assert_eq!(runtime.published_snapshot(), before);
        assert_eq!(runtime.caches[0].as_ref().unwrap().base.rgba.as_ptr(), pointer);
        assert!(runtime.region_caches.is_empty());
        Ok(())
    }
}
