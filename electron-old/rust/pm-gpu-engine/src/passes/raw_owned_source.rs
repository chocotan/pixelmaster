//! Immutable S0 materials only: retain the original encoding, precision, identity and mips.
use super::*;

pub(crate) struct RetainedSource(SourcePyramid);
impl SourcePyramid {
    pub(crate) fn retain_material(&self) -> RetainedSource {
        RetainedSource(self.clone_material())
    }
    fn clone_material(&self) -> Self {
        Self {
            host: self.host.clone(), width: self.width, height: self.height,
            encoding: self.encoding, identity: self.identity, mips: Vec::new(),
            reader: self.reader.clone(), generation: self.generation,
            linear_mips: self.linear_mips.clone(), alpha_wide: self.alpha_wide,
            raw_host: self.raw_host.clone(), lazy_blend: self.lazy_blend.clone(),
            cached_tone_stats: self.cached_tone_stats.clone(),
            cached_alpha_wide: self.cached_alpha_wide.clone(),
            cached_reduced_sources: self.cached_reduced_sources.clone(),
        }
    }
}
impl RetainedSource {
    pub(crate) fn source(&self) -> SourcePyramid { self.0.clone_material() }
    pub(crate) fn with_host(mut self, host: crate::raw_publication::RawHostReservation) -> Self {
        self.0.raw_host = Some(Arc::new(host));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{SourceDescriptor, SourceReader, SourceWindow};
    use pm_render_contract::ElementType;
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};

    struct Pixels { reads: Arc<AtomicUsize> }
    impl SourceReader for Pixels {
        fn descriptor(&self) -> SourceDescriptor {
            SourceDescriptor { extent: RenderExtent { width: 7, height: 5 }, identity: (71, 9),
                encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32 }
        }
        fn read_window(&mut self, w: SourceWindow, out: &mut [u8]) -> Result<()> {
            ensure!(out.len() == w.byte_len(self.descriptor())?, "test source layout");
            self.reads.fetch_add(1, Ordering::Relaxed);
            for pixel in out.chunks_exact_mut(16) {
                for (v, bytes) in [0.1234567f32, 70000., 0.25, 0.375].into_iter().zip(pixel.chunks_exact_mut(4)) {
                    bytes.copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok(())
        }
    }
    #[test]
    fn original_and_accepted_source_materials_keep_distinct_precision_identity_and_alpha() -> Result<()> {
        let raw: Vec<_> = (0..35).flat_map(|i| [i as f32 / 37., 0.25, 0.71, 0.375]
            .into_iter().flat_map(|v| f16::from_f32(v).to_le_bytes())).collect();
        let original = SourcePyramid::new(7, 5, &raw, SourceEncoding::LinearSrgb)?;
        let retained = original.retain_material();
        let restored = retained.source();
        assert_eq!(original.content_identity(), restored.content_identity());
        assert!(Arc::ptr_eq(&original.host, &restored.host));
        assert!(!restored.is_f32());
        for (w, h) in [(7, 5), (3, 2), (1, 1)] {
            let a = original.linear_preview_source(w, h)?;
            let b = restored.linear_preview_source(w, h)?;
            assert_eq!((a.format, a.mip, &*a.bytes), (b.format, b.mip, &*b.bytes));
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let reader: SharedSourceReader = Arc::new(Mutex::new(Box::new(Pixels { reads: reads.clone() })));
        let accepted = SourcePyramid::from_f32_reader(reader, original.identity)?;
        let calls = reads.load(Ordering::Relaxed);
        let material = accepted.retain_material();
        let replay = material.source();
        assert_eq!(accepted.content_identity(), replay.content_identity());
        assert!(replay.is_f32());
        for (w, h) in [(7, 5), (3, 2), (1, 1)] {
            let a = accepted.linear_preview_source_f32(w, h)?;
            let b = replay.linear_preview_source_f32(w, h)?;
            assert_eq!((a.format, a.mip, &*a.bytes), (b.format, b.mip, &*b.bytes));
            assert!(Arc::ptr_eq(&a.bytes, &b.bytes));
        }
        assert_eq!(reads.load(Ordering::Relaxed), calls, "accepted replay reread the RGB source");
        assert_ne!(accepted.content_identity(), original.content_identity());
        assert_eq!(replay.try_pixel(0, 0)?, [0.1234567, 70000., 0.25, 0.375]);
        Ok(())
    }
}
