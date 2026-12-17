use anyhow::{ensure, Context, Result};
use pm_render_contract::{
    AiArtifactDescriptor, AiTransaction, ElementType, MappingDescriptor, TensorBundleDescriptor,
    TensorDirection, TensorSlotDescriptor, MAX_TENSOR_SLOTS, TENSOR_ALIGNMENT,
};
use std::sync::Arc;

/// Physical storage is native f32, with descriptor offsets measured in bytes.
/// Descriptors retain the existing 64-byte slot-offset contract; no pointer casts are needed.
#[derive(Clone, Debug)]
pub struct OwnedTensorBundle {
    descriptor: TensorBundleDescriptor,
    values: Arc<[f32]>,
}
pub struct TensorValues {
    pub slot: u16,
    pub shape: Vec<u32>,
    pub values: Vec<f32>,
}
impl OwnedTensorBundle {
    pub fn new(
        transaction: &AiTransaction,
        direction: TensorDirection,
        descriptor: TensorBundleDescriptor,
        values: Arc<[f32]>,
    ) -> Result<Self> {
        transaction.validate()?;
        transaction.validate_bundle(&descriptor, direction)?;
        ensure!(
            descriptor
                .slots
                .iter()
                .all(|s| s.element_type == ElementType::F32),
            "owned AI bridge currently requires f32 tensors"
        );
        ensure!(
            descriptor.byte_len == (values.len() as u64) * 4,
            "owned tensor data length differs from its validated descriptor"
        );
        if direction == TensorDirection::Input {
            validate_input_shape(transaction, &descriptor)?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "prepared input contains non-finite values"
            );
        }
        Ok(Self { descriptor, values })
    }
    /// An executor can transfer ONNX outputs without constructing a shared mapping.
    pub fn pack(
        transaction: &AiTransaction,
        direction: TensorDirection,
        tensors: Vec<TensorValues>,
    ) -> Result<Self> {
        transaction.validate()?;
        ensure!(
            !tensors.is_empty() && tensors.len() <= MAX_TENSOR_SLOTS,
            "invalid owned slot count"
        );
        let mut slots = Vec::with_capacity(tensors.len());
        let mut byte_len = 0u64;
        for tensor in &tensors {
            let offset = byte_len
                .checked_add(TENSOR_ALIGNMENT - 1)
                .context("tensor alignment overflow")?
                / TENSOR_ALIGNMENT
                * TENSOR_ALIGNMENT;
            let length = (tensor.values.len() as u64)
                .checked_mul(4)
                .context("tensor size overflow")?;
            slots.push(TensorSlotDescriptor {
                model: transaction.model,
                direction,
                request_id: transaction.request_id,
                slot: tensor.slot,
                element_type: ElementType::F32,
                rank: u8::try_from(tensor.shape.len())?,
                shape: tensor.shape.clone(),
                offset,
                length,
                source_id: transaction.source_id,
                source_revision: transaction.source_revision,
                revision: transaction.tensor_revision,
            });
            byte_len = offset.checked_add(length).context("tensor end overflow")?;
        }
        let descriptor = TensorBundleDescriptor {
            byte_len,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
            slots,
        };
        // Validate the complete bundle BEFORE sizing or copying any payload.
        transaction.validate_bundle(&descriptor, direction)?;
        if direction == TensorDirection::Input {
            validate_input_shape(transaction, &descriptor)?;
            ensure!(
                tensors
                    .iter()
                    .all(|t| t.values.iter().all(|v| v.is_finite())),
                "prepared input contains non-finite values"
            );
        }
        let mut payload = Vec::with_capacity(descriptor.byte_len_usize()? / 4);
        for (tensor, slot) in tensors.into_iter().zip(&descriptor.slots) {
            payload.resize(usize::try_from(slot.offset / 4)?, 0.0);
            payload.extend(tensor.values);
        }
        Self::new(transaction, direction, descriptor, payload.into())
    }
    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub fn shared_values(&self) -> Arc<[f32]> {
        self.values.clone()
    }
    pub fn slot(&self, slot: u16) -> Result<(&TensorSlotDescriptor, &[f32])> {
        let d = self
            .descriptor
            .slots
            .iter()
            .find(|s| s.slot == slot)
            .context("missing owned tensor slot")?;
        let start = usize::try_from(d.offset / 4)?;
        let end = usize::try_from((d.offset + d.length) / 4)?;
        Ok((d, &self.values[start..end]))
    }
    pub fn nchw(&self, slot: u16) -> Result<([u32; 4], &[f32])> {
        let (d, values) = self.slot(slot)?;
        ensure!(
            d.rank == 4 && d.shape[0] == 1,
            "tensor is not single-batch NCHW"
        );
        Ok((d.shape.as_slice().try_into()?, values))
    }
}
fn validate_input_shape(t: &AiTransaction, descriptor: &TensorBundleDescriptor) -> Result<()> {
    let (w, h) = t.model.input_extent();
    ensure!(
        descriptor.slots.len() == usize::from(t.model.input_slots()),
        "prepared input slot count differs from model contract"
    );
    for slot in &descriptor.slots {
        let c = if slot.slot == 1 && t.model == pm_render_contract::TensorModel::Lama {
            1
        } else if slot.slot == 0 {
            if t.model == pm_render_contract::TensorModel::RawNindBayer {
                4
            } else {
                3
            }
        } else {
            anyhow::bail!("prepared input has an unexpected model slot")
        };
        ensure!(
            slot.shape == [1, c, h, w],
            "prepared input differs from model NCHW contract: expected [1,{c},{h},{w}], received {:?}", slot.shape
        );
    }
    Ok(())
}
#[derive(Clone, Debug)]
pub enum OwnedArtifactPayload {
    Tensor(OwnedTensorBundle),
    Pixels {
        descriptor: MappingDescriptor,
        bytes: Arc<[u8]>,
    },
}
#[derive(Clone, Debug)]
pub struct OwnedAiArtifact {
    pub descriptor: AiArtifactDescriptor,
    pub payload: OwnedArtifactPayload,
}
impl OwnedAiArtifact {
    pub fn validate(&self) -> Result<()> {
        self.descriptor.validate()?;
        match (&self.descriptor.payload, &self.payload) {
            (
                pm_render_contract::AiArtifactPayloadDescriptor::Tensor { bundle },
                OwnedArtifactPayload::Tensor(t),
            ) => {
                ensure!(
                    bundle == t.descriptor(),
                    "artifact tensor metadata differs from payload"
                );
                ensure!(
                    t.values().iter().all(|v| v.is_finite()),
                    "published tensor contains non-finite values"
                );
            }
            (
                pm_render_contract::AiArtifactPayloadDescriptor::Mapping { mapping },
                OwnedArtifactPayload::Pixels { descriptor, bytes },
            ) => ensure!(
                mapping == descriptor && bytes.len() as u64 == mapping.byte_len,
                "artifact pixel metadata differs from payload"
            ),
            _ => anyhow::bail!("artifact storage kind differs from payload"),
        }
        Ok(())
    }
}
