use super::uniforms::Slot;
use crate::aux::local_controls::MaskMetadata;
use anyhow::{ensure, Result};
use pm_render_contract::{
    CustomMaskGeometry, CustomMaskRequest, CUSTOM_MASK_SLOTS, MAX_CUSTOM_MASK_PRIMITIVES,
};

/// Pack `(plane_id, width, height, alpha_u8)` planes into the self-describing u32 storage
/// buffer consumed by `aux_custom_mask.wgsl` (`@binding(6) raster_planes`):
/// `[count, 0, (plane_id, w, h, byte_offset) * count, u8_alpha_payload...]` (4-byte aligned).
pub fn pack_raster_planes(planes: &[(u16, u32, u32, &[u8])]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let count = u32::try_from(planes.len()).map_err(|_| anyhow::anyhow!("too many raster planes"))?;
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let header_bytes = (2usize + planes.len() * 4) * 4;
    let mut payload_offset = header_bytes;
    let mut offsets = Vec::with_capacity(planes.len());
    for &(plane_id, w, h, alpha) in planes {
        let expected = (w as usize)
            .checked_mul(h as usize)
            .ok_or_else(|| anyhow::anyhow!("raster plane dimension overflow"))?;
        ensure!(
            w > 0 && h > 0 && alpha.len() == expected,
            "raster plane {plane_id} length mismatch ({} != {w}x{h})",
            alpha.len()
        );
        let off_u32 = u32::try_from(payload_offset)
            .map_err(|_| anyhow::anyhow!("raster plane byte offset overflow"))?;
        offsets.push(off_u32);
        payload_offset = payload_offset
            .checked_add(alpha.len().div_ceil(4) * 4)
            .ok_or_else(|| anyhow::anyhow!("raster plane pool size overflow"))?;
    }
    for (&(plane_id, w, h, _), &off) in planes.iter().zip(&offsets) {
        out.extend_from_slice(&u32::from(plane_id).to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &(_, _, _, alpha) in planes {
        out.extend_from_slice(alpha);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    Ok(out)
}

/// Identity for the bank only. Diagnostic overlays must also be keyed by their
/// slot/transform; they can be regenerated directly from a resident bank.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MaskKey {
    pub source_id: u64,
    pub source_revision: u64,
    pub mask_revision: u64,
    /// Semantic bank version must be part of cache invalidation.
    pub semantic_revision: u64,
    /// Raster plane pool version must invalidate cached banks using `CustomMaskGeometry::Raster`.
    pub raster_revision: u64,
    pub controls_hash: u64,
}
pub struct PreparedMask {
    pub(crate) request: CustomMaskRequest,
    pub(crate) records: Vec<[f32; 16]>,
    pub(crate) slots: [Slot; CUSTOM_MASK_SLOTS],
    pub(crate) key: MaskKey,
    pub(crate) ranges: bool,
}
impl PreparedMask {
    pub fn new(request: &CustomMaskRequest, semantic_revision: u64) -> Result<Self> {
        Self::new_with_raster(request, semantic_revision, 0)
    }
    pub fn new_with_raster(
        request: &CustomMaskRequest,
        semantic_revision: u64,
        raster_revision: u64,
    ) -> Result<Self> {
        request.validate()?;
        ensure!(
            !request.document.requires_semantics() || semantic_revision != 0,
            "semantic custom mask requires a versioned AI analysis bank"
        );
        let controls = request.document.pack_controls()?;
        ensure!(
            controls.records.len() <= MAX_CUSTOM_MASK_PRIMITIVES,
            "mask primitive capacity exceeded"
        );
        let slots = std::array::from_fn(|i| {
            let s = controls.slots[i];
            Slot {
                bounds: [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32],
                controls: [s[4], 0.0, 0.0, 0.0],
            }
        });
        let mut hash = 0xcbf29ce484222325u64;
        for byte in bytemuck::cast_slice::<_, u8>(&controls.records)
            .iter()
            .chain(bytemuck::cast_slice::<_, u8>(&slots))
        {
            hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
        }
        let key = MaskKey {
            source_id: request.source_id,
            source_revision: request.source_revision,
            mask_revision: request.mask_revision,
            semantic_revision,
            raster_revision: if request.document.requires_raster_planes() {
                raster_revision
            } else {
                0
            },
            controls_hash: hash,
        };
        let ranges = request
            .document
            .slots
            .iter()
            .flat_map(|s| &s.components)
            .any(|c| {
                matches!(
                    c.geometry,
                    CustomMaskGeometry::LuminanceRange { .. }
                        | CustomMaskGeometry::ColorRange { .. }
                )
            });
        Ok(Self {
            request: request.clone(),
            records: controls.records,
            slots,
            key,
            ranges,
        })
    }
    pub fn key(&self) -> MaskKey {
        self.key
    }
    pub fn request(&self) -> &CustomMaskRequest {
        &self.request
    }
    pub fn metadata(&self) -> MaskMetadata {
        let e = self.request.proxy_extent();
        let channels = self
            .request
            .document
            .active_channel_count(self.request.diagnostic_slot) as u32;
        MaskMetadata {
            width: e.width,
            height: e.height,
            channels,
        }
    }
    pub fn source_extent(&self) -> (u32, u32) {
        let e = self.metadata();
        if self.ranges {
            (e.width, e.height)
        } else {
            (1, 1)
        }
    }
    pub fn resource_plan(&self, semantics: Option<MaskMetadata>) -> Result<ResourcePlan> {
        self.resource_plan_with_length(semantics, None)
    }
    pub(crate) fn resource_plan_with_length(&self, semantics: Option<MaskMetadata>, actual: Option<u64>) -> Result<ResourcePlan> {
        ensure!(
            !self.request.document.requires_semantics() || semantics.is_some(),
            "semantic custom mask requires AI analysis; load the analysis mask bank first"
        );
        let semantic_bytes = if let Some(m) = semantics {
            ensure!(
                m.is_semantic(),
                "semantic masks require an owner bank"
            );
            if m.channels == 69 { actual.ok_or_else(|| anyhow::anyhow!("missing sparse payload length"))?.div_ceil(4)*4 } else { m.packed_byte_len()? }
        } else {
            4
        };
        let (w, h) = self.source_extent();
        let source_bytes = u64::from(w) * u64::from(h) * 16;
        let overlay_bytes = self
            .request
            .overlay_descriptor()?
            .map_or(0, |d| u64::from(d.width) * u64::from(d.height) * 4);
        let scratch_bytes = self.records.len() as u64 * 64
            + (CUSTOM_MASK_SLOTS as u64) * std::mem::size_of::<Slot>() as u64
            + 32
            + 8
            + if self.request.diagnostic_slot.is_some() {
                48
            } else {
                0
            }
            + if semantics.is_none() { 4 } else { 0 };
        let bank_bytes = self.metadata().packed_byte_len()?;
        // AI is counted once as resident input; absent AI uses the scratch dummy.
        let total_bytes = source_bytes
            + overlay_bytes
            + bank_bytes
            + scratch_bytes
            + if semantics.is_some() {
                semantic_bytes
            } else {
                0
            };
        Ok(ResourcePlan {
            bank_bytes,
            source_bytes,
            overlay_bytes,
            semantic_bytes,
            scratch_bytes,
            total_bytes,
        })
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ResourcePlan {
    pub bank_bytes: u64,
    pub source_bytes: u64,
    pub overlay_bytes: u64,
    pub semantic_bytes: u64,
    pub scratch_bytes: u64,
    /// Live input/output + transient buffers; excludes externally budgeted readback.
    pub total_bytes: u64,
}
