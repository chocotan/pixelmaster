use super::uniforms::Slot;
use crate::aux::local_controls::MaskMetadata;
use anyhow::{ensure, Result};
use pm_render_contract::{CustomMaskGeometry, CustomMaskRequest, MAX_CUSTOM_MASK_PRIMITIVES};

/// Identity for the bank only. Diagnostic overlays must also be keyed by their
/// slot/transform; they can be regenerated directly from a resident bank.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MaskKey {
    pub source_id: u64,
    pub source_revision: u64,
    pub mask_revision: u64,
    /// Semantic bank version must be part of cache invalidation.
    pub semantic_revision: u64,
    pub controls_hash: u64,
}
pub struct PreparedMask {
    pub(crate) request: CustomMaskRequest,
    pub(crate) records: Vec<[f32; 16]>,
    pub(crate) slots: [Slot; 8],
    pub(crate) key: MaskKey,
    pub(crate) ranges: bool,
}
impl PreparedMask {
    pub fn new(request: &CustomMaskRequest, semantic_revision: u64) -> Result<Self> {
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
        MaskMetadata {
            width: e.width,
            height: e.height,
            channels: 8,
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
            + 256
            + 32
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
