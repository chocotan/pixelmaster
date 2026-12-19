//! Ports delegate missing materials to existing decode/analysis services; no parallel algorithms.
use super::*;
use crate::Session;
use std::sync::Arc;

pub trait SourceProvider {
    fn load(
        &mut self,
        snapshot: &SourceSnapshot,
        production: &ProductionContext,
    ) -> Result<SourceMaterial, MaterialError>;
}
impl<F> SourceProvider for F
where
    F: FnMut(&SourceSnapshot, &ProductionContext) -> Result<SourceMaterial, MaterialError>,
{
    fn load(
        &mut self,
        s: &SourceSnapshot,
        p: &ProductionContext,
    ) -> Result<SourceMaterial, MaterialError> {
        self(s, p)
    }
}
pub trait AnalysisProvider {
    fn analyze(
        &mut self,
        request: &AnalysisRequest,
        source: &MaterialLease<SourceMaterial>,
        production: &ProductionContext,
    ) -> Result<AnalysisMaterial, MaterialError>;
}
impl<F> AnalysisProvider for F
where
    F: FnMut(
        &AnalysisRequest,
        &MaterialLease<SourceMaterial>,
        &ProductionContext,
    ) -> Result<AnalysisMaterial, MaterialError>,
{
    fn analyze(
        &mut self,
        r: &AnalysisRequest,
        s: &MaterialLease<SourceMaterial>,
        p: &ProductionContext,
    ) -> Result<AnalysisMaterial, MaterialError> {
        self(r, s, p)
    }
}

impl SourceSnapshot {
    pub fn verify_file_stamp(&self) -> Result<(), MaterialError> {
        let metadata =
            std::fs::metadata(&self.path).map_err(|e| MaterialError::Unavailable(e.to_string()))?;
        let modified = metadata
            .modified()
            .map_err(|e| MaterialError::Unavailable(e.to_string()))?;
        if (metadata.len(), modified) != self.stamp {
            return Err(MaterialError::Unavailable(
                "source changed; reopen and verify its content identity".into(),
            ));
        }
        Ok(())
    }
    /// No pixel copy or file hashing. Caller supplies the already verified decoder contract.
    pub fn from_session(
        session: &Session,
        verified_source_id: ContentDigest,
        decoder_id: ContentDigest,
    ) -> anyhow::Result<Self> {
        let image = session
            .doc
            .decoded
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no decoded source"))?;
        anyhow::ensure!(
            session.doc.source_sha256 == Some(verified_source_id),
            "source digest differs from the installed Session source"
        );
        let snapshot = Self {
            path: session
                .doc
                .path
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no source path"))?,
            stamp: session
                .doc
                .source_stamp
                .ok_or_else(|| anyhow::anyhow!("no source stamp"))?,
            verified_source_id,
            decoder_id,
            extent: [image.width, image.height],
            encoding: image.encoding,
        };
        snapshot.verify_file_stamp()?;
        Ok(snapshot)
    }
}

pub struct SessionSourceAdapter<P> {
    installed: Option<SourceMaterial>,
    fallback: P,
}
impl<P: SourceProvider> SessionSourceAdapter<P> {
    /// Capture once when installing a photo; reuse the adapter or its SourceMaterial.
    pub fn new(
        session: &Session,
        snapshot: &SourceSnapshot,
        fallback: P,
    ) -> Result<Self, MaterialError> {
        snapshot.verify_file_stamp()?;
        let installed = if session.doc.path.as_ref() == Some(&snapshot.path)
            && session.doc.source_stamp == Some(snapshot.stamp)
            && session.doc.source_sha256 == Some(snapshot.verified_source_id)
        {
            session.doc.decoded.as_ref().map(|decoded| SourceMaterial {
                source_id: snapshot.verified_source_id,
                decoder_id: snapshot.decoder_id,
                decoded: decoded.clone(),
                raw_metadata: session.doc.raw_color_meta.clone().map(Arc::new),
            })
        } else {
            None
        };
        Ok(Self::from_installed(installed, fallback))
    }
    /// Cheap per-request binding of an already verified, immutable Session snapshot.
    pub fn from_installed(installed: Option<SourceMaterial>, fallback: P) -> Self {
        Self {
            installed,
            fallback,
        }
    }
}
impl<P: SourceProvider> SourceProvider for SessionSourceAdapter<P> {
    fn load(
        &mut self,
        snapshot: &SourceSnapshot,
        p: &ProductionContext,
    ) -> Result<SourceMaterial, MaterialError> {
        p.check_cancelled()?;
        snapshot.verify_file_stamp()?;
        let output = match &self.installed {
            Some(value)
                if value.source_id == snapshot.verified_source_id
                    && value.decoder_id == snapshot.decoder_id =>
            {
                value.clone()
            }
            _ => self.fallback.load(snapshot, p)?,
        };
        snapshot.verify_file_stamp()?;
        Ok(output)
    }
}

/// Verified once by the installing analysis service. The weak version binds the summary
/// to that exact immutable Arc without retaining buffers or rehashing them per render.
#[derive(Clone)]
pub struct InstalledAnalysisContract {
    source_id: ContentDigest,
    request: AnalysisRequest,
    content_digest: ContentDigest,
    resident_bytes: u64,
    version: std::sync::Weak<pm_ai::analyzer::PhotoAnalysis>,
}
impl InstalledAnalysisContract {
    pub fn new(
        source_id: ContentDigest,
        request: AnalysisRequest,
        content_digest: ContentDigest,
        resident_bytes: u64,
        analysis: &Arc<pm_ai::analyzer::PhotoAnalysis>,
    ) -> Result<Self, MaterialError> {
        if request.quality != MaterialQuality::Exact {
            return Err(MaterialError::ContractMismatch(
                "installed native analysis is exact",
            ));
        }
        Ok(Self {
            source_id,
            request,
            content_digest,
            resident_bytes,
            version: Arc::downgrade(analysis),
        })
    }
    pub fn source_id(&self) -> ContentDigest {
        self.source_id
    }
    pub fn request(&self) -> &AnalysisRequest {
        &self.request
    }
    pub fn bind(
        &self,
        source_id: ContentDigest,
        analysis: Arc<pm_ai::analyzer::PhotoAnalysis>,
    ) -> Result<AnalysisMaterial, MaterialError> {
        if source_id != self.source_id
            || !std::sync::Weak::ptr_eq(&self.version, &Arc::downgrade(&analysis))
        {
            return Err(MaterialError::ContractMismatch(
                "installed analysis source/version",
            ));
        }
        Ok(AnalysisMaterial {
            source_id,
            model_id: self.request.model_id,
            preprocess_id: self.request.preprocess_id,
            quality: self.request.quality,
            content_digest: self.content_digest,
            resident_bytes: self.resident_bytes,
            analysis,
        })
    }
}

pub struct SessionAnalysisAdapter<P> {
    installed: Option<AnalysisMaterial>,
    fallback: P,
}
impl<P: AnalysisProvider> SessionAnalysisAdapter<P> {
    /// Installation-time convenience. Render requests should use from_installed instead.
    /// `verified_installed_contract` describes the analysis at installation time, never
    /// the current requested model identity. A different request goes to the fallback.
    pub fn new(
        session: &Session,
        verified_installed_contract: &AnalysisRequest,
        fallback: P,
    ) -> Result<Self, MaterialError> {
        let contract = match (&session.doc.analysis, session.doc.source_sha256) {
            (Some(analysis), Some(source_id)) => Some(InstalledAnalysisContract::new(
                source_id,
                verified_installed_contract.clone(),
                session.cache_hub.analysis_component_digest_cached(analysis),
                analysis_resident_bytes(analysis),
                analysis,
            )?),
            _ => None,
        };
        Self::from_installed(session, contract.as_ref(), fallback)
    }
    /// Reuses cacheHub's verified digest/accounting; no payload traversal or serialization.
    pub fn from_installed(
        session: &Session,
        contract: Option<&InstalledAnalysisContract>,
        fallback: P,
    ) -> Result<Self, MaterialError> {
        let installed = if let Some(contract) = contract {
            let analysis = session
                .doc
                .analysis
                .as_ref()
                .ok_or(MaterialError::ContractMismatch(
                    "installed analysis missing",
                ))?;
            if session.doc.source_sha256 != Some(contract.source_id)
                || !std::sync::Weak::ptr_eq(&contract.version, &Arc::downgrade(analysis))
            {
                return Err(MaterialError::ContractMismatch(
                    "installed analysis source/version",
                ));
            }
            Some(AnalysisMaterial {
                source_id: contract.source_id,
                model_id: contract.request.model_id,
                preprocess_id: contract.request.preprocess_id,
                quality: contract.request.quality,
                content_digest: contract.content_digest,
                resident_bytes: contract.resident_bytes,
                analysis: analysis.clone(),
            })
        } else {
            None
        };
        Ok(Self {
            installed,
            fallback,
        })
    }
}
impl<P: AnalysisProvider> AnalysisProvider for SessionAnalysisAdapter<P> {
    fn analyze(
        &mut self,
        request: &AnalysisRequest,
        source: &MaterialLease<SourceMaterial>,
        p: &ProductionContext,
    ) -> Result<AnalysisMaterial, MaterialError> {
        p.check_cancelled()?;
        match &self.installed {
            Some(value)
                if value.source_id == source.material().source_id
                    && value.model_id == request.model_id
                    && value.preprocess_id == request.preprocess_id
                    && request.quality == MaterialQuality::Exact =>
            {
                Ok(value.clone())
            }
            _ => self.fallback.analyze(request, source, p),
        }
    }
}

/// Capacity accounting touches metadata only, not pixel/flow contents or serializers.
/// Called when adapting a newly installed analysis, never from CacheManager's hit path.
pub fn analysis_resident_bytes(a: &pm_ai::analyzer::PhotoAnalysis) -> u64 {
    fn vec_bytes<T>(v: &Vec<T>) -> usize {
        v.capacity().saturating_mul(std::mem::size_of::<T>())
    }
    let mut bytes = std::mem::size_of_val(a)
        + a.context.model.capacity()
        + a.context.source_key.as_ref().map_or(0, String::capacity)
        + vec_bytes(&a.context.faces)
        + vec_bytes(&a.context.poses)
        + vec_bytes(&a.context.identity_ledger)
        + a.face_mask_rgba.as_ref().map_or(0, Vec::capacity)
        + a.local_tone_bank.as_ref().map_or(0, Vec::capacity)
        + a.hat_mask.as_ref().map_or(0, Vec::capacity)
        + a.fine_masks.iter().flatten().map(|m| m.data.capacity()).sum::<usize>()
        + vec_bytes(&a.retouch_patches)
        + vec_bytes(&a.body_shaping_materials);
    for face in &a.context.faces {
        bytes += vec_bytes(&face.landmarks) + face.landmarks_194.as_ref().map_or(0, vec_bytes);
        bytes += face.visibility_142.as_ref().map_or(0, vec_bytes);
    }
    for record in &a.context.identity_ledger {
        if let Some(face) = &record.observation.face {
            bytes += vec_bytes(&face.landmarks);
        }
    }
    for patch in &a.retouch_patches {
        bytes += patch.rgba.capacity();
    }
    for preview in a.person_previews.iter().flatten() {
        bytes += preview.capacity();
    }
    for flows in [&a.face_flows, &a.face_smooth_flows, &a.body_slim_flows] {
        bytes += vec_bytes(flows);
        for flow in flows.iter().flatten() {
            bytes += vec_bytes(&flow.primary_xy) + vec_bytes(&flow.subtle_xy);
        }
    }
    for material in &a.body_shaping_materials {
        if let Some(fields) = &material.base_fields {
            for field in fields {
                bytes += vec_bytes(&field.interleaved_xy);
            }
        }
        bytes += vec_bytes(&material.feedback_scopes);
        for scope in &material.feedback_scopes {
            bytes += vec_bytes(&scope.key.pose_indices)
                + vec_bytes(&scope.key.condition_codes)
                + scope.key.source_rgb_sha256.capacity()
                + scope.stage_rgb_sha256.capacity()
                + vec_bytes(&scope.field.interleaved_xy);
        }
        if let Some(mask) = &material.local_mask {
            bytes += mask.encoded_labels.capacity();
        }
    }
    bytes as u64
}
