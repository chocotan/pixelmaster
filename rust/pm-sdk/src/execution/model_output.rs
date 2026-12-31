//! Content-addressed ordinary masked model outputs, sharing the application's material budget.
use super::*;
use crate::runtime::model_manager::ModelKey;
use pm_ai::retouch_endpoint::{SourceMask, SourceRgb};
use sha2::{Digest, Sha256};
use std::{sync::Arc, time::Duration};

pub(crate) struct ModelRgbInput<'a> {
    pub rgb: &'a SourceRgb,
    pub mask: &'a SourceMask,
    pub preserved: Option<&'a SourceMask>,
    pub rect: [u32; 4],
}

pub(crate) struct ModelOutputRequest(pub(super) ArtifactRequest);
impl ModelOutputRequest {
    pub fn new(
        model: &ModelKey,
        geometry: ContentDigest,
        items: &[ModelRgbInput<'_>],
    ) -> Result<Self, MaterialError> {
        let Some(first) = items.first() else {
            return Err(MaterialError::ContractMismatch("empty model RGB batch"));
        };
        let extent = [first.rgb.width() as u32, first.rgb.height() as u32];
        if items.len() > 4 || extent.contains(&0) || extent.iter().any(|&v| v > 512) {
            return Err(MaterialError::ContractMismatch("model RGB batch extent"));
        }
        let mut hash = Sha256::new();
        hash.update(geometry);
        hash.update((items.len() as u64).to_le_bytes());
        for item in items {
            if [item.rgb.width() as u32, item.rgb.height() as u32] != extent
                || item.mask.width() != item.rgb.width()
                || item.mask.height() != item.rgb.height()
                || item.preserved.is_some_and(|p| p.width() != item.rgb.width() || p.height() != item.rgb.height())
            {
                return Err(MaterialError::ContractMismatch("model RGB input layout"));
            }
            for dim in extent { hash.update(dim.to_le_bytes()); }
            for coord in item.rect { hash.update(coord.to_le_bytes()); }
            // Full f32 bits from existing buffers: equal inputs imply identical NCHW packing,
            // edge RGB padding and zero mask padding. Never sample or clone whole input arrays.
            for values in [Some(item.rgb.pixels()), Some(item.mask.pixels()), item.preserved.map(SourceMask::pixels)] {
                hash.update([u8::from(values.is_some())]);
                if let Some(values) = values {
                    hash.update((values.len() as u64).to_le_bytes());
                    let mut buf = [0u8; 4096];
                    for chunk in values.chunks(1024) {
                        for (dst, &v) in buf.chunks_exact_mut(4).zip(chunk) {
                            dst.copy_from_slice(&v.to_bits().to_le_bytes());
                        }
                        hash.update(&buf[..chunk.len() * 4]);
                    }
                }
            }
        }
        let input_id: ContentDigest = hash.finalize().into();
        let external = model.external_weights_sha256;
        let key = ArtifactKey::new("retouch/ordinary-model-rgb-delta", 1, &[
            &input_id,
            b"prepare_masked_batch-v1/NCHW/RGBMask4/edgeRGB-zeroMask/preserved-endpoint-minus-source",
            model.preset_key.as_bytes(), &model.actual_model_sha256,
            &[u8::from(external.is_some())], external.as_ref().map_or(&[][..], |v| &v[..]),
            model.runtime_digest.as_bytes(), model.ep.as_bytes(), model.device_uuid.as_bytes(),
            model.tiling_mode.as_bytes(), model.precision.as_bytes(), &model.session_options_hash,
        ]);
        let request = ArtifactRequest {
            key,
            contract: MaterialContract {
                kind: MaterialKind::ModelOutput, version: 1, source_id: input_id,
                coordinates: CoordinateSpace::ModelInput, canvas: extent, origin: [0, 0], extent,
                format: MaterialFormat::RgbF32Batch { batch: items.len() as u8 },
                quality: MaterialQuality::RawModelValues, complete: true,
            },
            location: RequiredLocation::Host,
        };
        request.contract.validate()?;
        Ok(Self(request))
    }
    pub fn key(&self) -> ArtifactKey { self.0.key }
}

pub(crate) struct ModelOutputServices {
    cache: Arc<CacheManager>,
    pub model: ModelKey,
    pub observation: Option<Arc<CacheObservation>>,
}
/// A retained result pins its allocation through the current request's postprocessing.
/// Unadmitted results remain ordinary working outputs and never claim a cache hit.
pub(crate) struct ModelOutputBatch {
    pub material: ModelRgbBatchMaterial,
    pub access: Option<CacheAccess>,
    _lease: Option<MaterialLease<ModelRgbBatchMaterial>>,
}
const ACTUAL_CONTRACT_CHANGED: &str = "actual model output execution contract changed";
impl ModelOutputServices {
    pub fn new(cache: Arc<CacheManager>, model: ModelKey) -> Self { Self { cache, model, observation: None } }

    pub fn acquire(
        &self,
        request: &ModelOutputRequest,
        cancel: &RequestCancellation,
        provider: impl FnOnce(&dyn Fn() -> Result<(), MaterialError>) -> Result<(Vec<Arc<[f32]>>, bool), MaterialError>,
    ) -> Result<ModelOutputBatch, MaterialError> {
        let request = &request.0;
        let mut computed = None;
        let mut provider = Some(provider);
        let result = self.cache.acquire_model_output(request, cancel, self.observation.as_deref(), |production| {
            let (deltas, actual_contract_matches) = shared_inference(production, || {
                provider.take().expect("single model output producer")(&|| production.check_model_production())
            })?;
            let material = ModelRgbBatchMaterial { input_id: request.contract.source_id, deltas: deltas.into() };
            material.validate(&request.contract)?;
            computed = Some(material.clone());
            if !actual_contract_matches {
                return Err(MaterialError::ContractMismatch(ACTUAL_CONTRACT_CHANGED));
            }
            Ok(ProducedMaterial { value: material, contract: request.contract.clone(), producer: "retouch/ordinary-model-rgb" })
        });
        cancel.check()?;
        match result {
            Ok(acquired) => Ok(ModelOutputBatch {
                material: acquired.lease.material().clone(), access: Some(acquired.access), _lease: Some(acquired.lease),
            }),
            Err(MaterialError::QuotaBlocked | MaterialError::ContractMismatch(ACTUAL_CONTRACT_CHANGED)) => {
                // Admission may fail AFTER ORT. Keep that candidate; never infer it twice.
                let material = if let Some(material) = computed { material } else {
                    let (deltas, _) = direct_inference(cancel, || {
                        provider.take().expect("unstarted model output producer")(&|| cancel.check())
                    })?;
                    let material = ModelRgbBatchMaterial { input_id: request.contract.source_id, deltas: deltas.into() };
                    material.validate(&request.contract)?;
                    material
                };
                Ok(ModelOutputBatch { material, access: None, _lease: None })
            }
            Err(error) => Err(error),
        }
    }
}

fn direct_inference<T>(cancel: &RequestCancellation, provider: impl FnOnce() -> Result<T, MaterialError>) -> Result<T, MaterialError> {
    cancel.check()?;
    let result = provider()?;
    cancel.check()?;
    Ok(result)
}

fn shared_inference<T>(production: &ProductionContext, provider: impl FnOnce() -> Result<T, MaterialError>) -> Result<T, MaterialError> {
    production.check_cancelled()?;
    let inference = pm_ai::inference_cancellation::InferenceCancellation::default();
    let _scope = inference.enter();
    std::thread::scope(|scope| {
        let (done, finished) = std::sync::mpsc::channel::<()>();
        scope.spawn(move || {
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = finished.recv_timeout(Duration::from_millis(5)) {
                if production.check_model_production().is_err() { inference.cancel(); break; }
            }
        });
        let result = provider();
        drop(done);
        result
    })
}
