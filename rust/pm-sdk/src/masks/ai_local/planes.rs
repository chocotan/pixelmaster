//! Source-local alpha registry. Plane numbers are reusable addresses, not content identities.
use super::{CustomMaskDocument, CustomMaskGeometry, RasterMaskOrigin};
use crate::session_state::SourceVersion;
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use pm_ai::{depth::DepthMap, sam2::Sam2Embeddings, scene_seg::SceneSegOutput};
use pm_render_contract::{pack_custom_raster_planes, MAX_CUSTOM_RASTER_PLANES};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub(super) struct RasterPlane {
    pub(super) id: u16,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) alpha: Arc<[u8]>,
    pub(super) origin: Option<RasterMaskOrigin>,
    pub(super) prompt: Option<[u8; 32]>,
    pub(super) source: Option<SourceVersion>,
    digest: [u8; 32],
}

impl RasterPlane {
    pub(super) fn new(
        source: Option<SourceVersion>,
        [width, height]: [u32; 2],
        alpha: Vec<u8>,
        origin: Option<RasterMaskOrigin>,
        prompt: Option<[u8; 32]>,
    ) -> Result<Self> {
        ensure!(
            width > 0
                && height > 0
                && (width as usize).checked_mul(height as usize) == Some(alpha.len()),
            "invalid raster mask plane dimensions {width}x{height} (len {})",
            alpha.len()
        );
        // Hash once at registration, outside the state lock. Subsequent edits only copy handles.
        let digest = pm_cache::sha256_bytes(&serde_json::to_vec(&(
            source.map(|s| s.sha256),
            width,
            height,
            origin,
            prompt,
            pm_cache::sha256_bytes(&alpha),
        ))?);
        Ok(Self {
            id: 0,
            width,
            height,
            alpha: alpha.into(),
            origin,
            prompt,
            source,
            digest,
        })
    }
}

/// Snapshot only the planes referenced by this document, in stable slot order.
pub(crate) struct RasterSelection {
    planes: Vec<RasterPlane>,
    pub(crate) revision: u64,
    pub(crate) digest: Option<[u8; 32]>,
}

impl RasterSelection {
    pub(crate) fn pack(&self) -> Result<Vec<u8>> {
        let refs: Vec<_> = self
            .planes
            .iter()
            .map(|p| (p.id, p.width, p.height, p.alpha.as_ref()))
            .collect();
        Ok(pack_custom_raster_planes(&refs)?)
    }

    pub(crate) fn matches(&self, state: &LocalAiMaskState) -> bool {
        state.revision == self.revision
    }
}

/// Immutable identity of the last successful upload. A client may stage new
/// pixels at an existing address while the backend still displays its old value.
struct InstalledRasters {
    source: (u64, u64),
    digest: [u8; 32],
    ids: Vec<u16>,
}

#[derive(Default)]
pub(crate) struct LocalAiMaskState {
    planes: Vec<RasterPlane>,
    pub(super) guide_rgb: Option<RgbImage>,
    pub(super) depth_map: Option<DepthMap>,
    pub(super) sam2_emb: Option<Sam2Embeddings>,
    pub(super) scene_seg_out: Option<SceneSegOutput>,
    pub(super) cached_subject: Option<(u16, bool, bool)>,
    pub(super) cached_background: Option<u16>,
    pub(super) cached_sky: Option<u16>,
    pub(super) revision: u64,
    /// Serialize document publication and diagnostics without holding the plane lock during GPU work.
    pub(crate) publication: Arc<Mutex<()>>,
    installed: Option<InstalledRasters>,
    retry_upload: bool,
}

impl LocalAiMaskState {
    pub fn clear(&mut self) {
        *self = Self {
            revision: self.revision.wrapping_add(1),
            ..Self::default()
        };
    }

    /// A fresh analysis invalidates the old person-derived mattes, not SAM prompts or scene classes.
    pub fn invalidate_analysis_derived(&mut self) {
        self.cached_subject = None;
        self.cached_background = None;
        self.cached_sky = None;
        let old = self.planes.len();
        self.planes.retain(|p| {
            !matches!(
                p.origin,
                Some(
                    RasterMaskOrigin::Subject
                        | RasterMaskOrigin::Background
                        | RasterMaskOrigin::Sky
                )
            )
        });
        if old != self.planes.len() {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub(super) fn get_plane(&self, id: u16) -> Option<&RasterPlane> {
        self.planes.iter().find(|p| p.id == id)
    }

    fn recyclable(&self, plane: &RasterPlane) -> bool {
        // Raw client-supplied planes have no prompt or semantic recipe to disambiguate
        // an old reference after reuse. Never silently turn an old address into new pixels.
        !self
            .installed
            .as_ref()
            .is_some_and(|s| s.ids.contains(&plane.id))
            && (plane.prompt.is_some()
                || plane
                    .origin
                    .is_some_and(RasterMaskOrigin::is_recomputable_on_sync))
    }

    pub(super) fn smart_id(&self, source: Option<SourceVersion>, prompt: [u8; 32]) -> Option<u16> {
        self.planes
            .iter()
            .find(|p| {
                p.source == source
                    && p.origin == Some(RasterMaskOrigin::SmartObject)
                    && p.prompt == Some(prompt)
            })
            .map(|p| p.id)
    }

    pub(super) fn register_plane(
        &mut self,
        mut plane: RasterPlane,
        requested: Option<u16>,
    ) -> Result<u16> {
        let single = plane.origin.filter(|o| o.is_recomputable_on_sync());
        let existing = single.and_then(|origin| {
            self.planes
                .iter()
                .find(|p| p.origin == Some(origin))
                .map(|p| p.id)
        });
        let id = requested
            .or(existing)
            .or_else(|| {
                (0..MAX_CUSTOM_RASTER_PLANES as u16).find(|&id| self.get_plane(id).is_none())
            })
            .or_else(|| {
                self.planes
                    .iter()
                    .find(|p| self.recyclable(p))
                    .map(|p| p.id)
            })
            .context("custom raster plane pool has no safely reusable slot")?;
        ensure!(
            usize::from(id) < MAX_CUSTOM_RASTER_PLANES,
            "invalid raster plane {id}"
        );
        if let Some(index) = self.planes.iter().position(|p| p.id == id) {
            if self.planes[index].digest == plane.digest
                && self.planes[index].source == plane.source
            {
                return Ok(id);
            }
            self.planes.remove(index);
            if self
                .cached_subject
                .is_some_and(|(subject, ..)| subject == id)
            {
                self.cached_subject = None;
                self.cached_background = None;
            }
            if self.cached_background == Some(id) {
                self.cached_background = None;
            }
            if self.cached_sky == Some(id) {
                self.cached_sky = None;
            }
        }
        plane.id = id;
        self.planes.push(plane);
        self.revision = self.revision.wrapping_add(1);
        Ok(id)
    }

    pub(crate) fn select(
        &self,
        source: Option<SourceVersion>,
        doc: &CustomMaskDocument,
    ) -> Result<RasterSelection> {
        let mut planes = Vec::new();
        for (index, slot) in doc.slots.iter().enumerate() {
            for component in &slot.components {
                let CustomMaskGeometry::Raster {
                    plane_id,
                    semantic_origin,
                    ..
                } = component.geometry
                else {
                    continue;
                };
                let plane = self.get_plane(plane_id).with_context(|| {
                    format!(
                        "mask {} references missing raster plane {plane_id}",
                        index + 1
                    )
                })?;
                ensure!(
                    plane.source == source && plane.origin == semantic_origin,
                    "mask {} references an incompatible raster plane {plane_id}",
                    index + 1
                );
                if !planes.iter().any(|p: &RasterPlane| p.id == plane_id) {
                    planes.push(plane.clone());
                }
            }
        }
        planes.sort_unstable_by_key(|p| p.id);
        let digest = if planes.is_empty() {
            None
        } else {
            let keys: Vec<_> = planes.iter().map(|p| (p.id, p.digest)).collect();
            Some(pm_cache::sha256_bytes(&serde_json::to_vec(&keys)?))
        };
        Ok(RasterSelection {
            planes,
            revision: self.revision,
            digest,
        })
    }

    pub(crate) fn needs_upload(&self, source: (u64, u64), selection: &RasterSelection) -> bool {
        selection.digest.is_some_and(|digest| {
            self.retry_upload
                || self
                    .installed
                    .as_ref()
                    .is_none_or(|current| current.source != source || current.digest != digest)
        })
    }

    pub(crate) fn installed_digest(&self, source: (u64, u64)) -> Result<Option<[u8; 32]>> {
        let Some(installed) = &self.installed else {
            return Ok(None);
        };
        ensure!(installed.source == source, "custom mask source changed");
        Ok(Some(installed.digest))
    }

    pub(crate) fn require_reupload(&mut self) {
        self.retry_upload = true;
    }

    pub(crate) fn acknowledge(&mut self, source: (u64, u64), selection: &RasterSelection) {
        self.installed = selection.digest.map(|digest| InstalledRasters {
            source,
            digest,
            ids: selection.planes.iter().map(|plane| plane.id).collect(),
        });
        self.retry_upload = false;
    }
}
