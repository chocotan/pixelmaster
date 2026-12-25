use super::{
    pipeline::{check_buffer, groups, upload_uniform},
    resources::{read_f32, storage},
    uniform::Uniform,
    AiRegionPass, OwnedAiArtifact, OwnedArtifactPayload, OwnedTensorBundle, ResourcePlan,
};
use anyhow::{ensure, Result};
use pm_render_contract::{
    AiArtifactDescriptor, AiArtifactKind, AiArtifactPayloadDescriptor, AiTransaction, ElementType,
    MappingDescriptor, MappingRole, TensorDirection, TensorModel,
};
use wgpu::util::DeviceExt;

#[derive(Clone, Debug)]
pub struct PostprocessPlan {
    pub(super) transaction: AiTransaction,
    pub(super) input: pm_render_contract::TensorBundleDescriptor,
    pub(super) output: Option<MappingDescriptor>,
    uniform: Uniform,
    plan: ResourcePlan,
}
impl PostprocessPlan {
    pub fn new(transaction: AiTransaction, output: &OwnedTensorBundle) -> Result<Self> {
        Self::build(transaction, output, false)
    }
    /// Development-only hard morphology; separate from current Body29 semantics.
    pub fn native_aot(transaction: AiTransaction, output: &OwnedTensorBundle) -> Result<Self> {
        Self::build(transaction, output, true)
    }
    fn build(
        transaction: AiTransaction,
        output: &OwnedTensorBundle,
        native_aot: bool,
    ) -> Result<Self> {
        transaction.validate()?;
        transaction.validate_bundle(output.descriptor(), TensorDirection::Output)?;
        ensure!(
            transaction.model != TensorModel::RawNindBayer,
            "RawNIND finish belongs to raw_denoise"
        );
        let mut u = Uniform::default();
        let body_native = transaction.model == TensorModel::BodyParser && !native_aot;
        u.params[0] = u32::from(body_native);
        if body_native {
            ensure!(
                output.nchw(0)?.0 == [1, 29, 512, 384],
                "BodyParser logits must be [1,29,512,384]"
            );
            ensure!(
                output.values().iter().all(|v| v.is_finite()),
                "BodyParser logits contain non-finite values"
            );
        }
        let pixels = match transaction.model {
            TensorModel::FaceParser | TensorModel::BodyParser | TensorModel::Lama => {
                ensure!(
                    output.descriptor().slots.len() == 1 && output.descriptor().slots[0].slot == 0,
                    "pixel postprocessing requires slot 0 only"
                );
                let ([batch, c, h, w], _) = output.nchw(0)?;
                ensure!(
                    w <= 16384 && h <= 16384 && u64::from(w) * u64::from(h) <= 100_000_000,
                    "logits exceed native extent bounds"
                );
                if transaction.model == TensorModel::Lama {
                    ensure!(
                        [c, h, w] == [3, 512, 512],
                        "LaMa prediction must be [1,3,512,512]"
                    );
                } else if transaction.model == TensorModel::FaceParser {
                    ensure!(batch == 1 && matches!(c, 22 | 26), "FaceParser requires 22 or 26 channels");
                    ensure!(output.values().iter().all(|v| v.is_finite()), "non-finite FaceParser logits");
                } else {
                    ensure!(
                        (2..=256).contains(&c),
                        "parser class count exceeds native bounds"
                    );
                }
                let (ow, oh, channels) = if transaction.model == TensorModel::FaceParser {
                    (w, h, 4)
                } else {
                    (
                        transaction.transform.output_width,
                        transaction.transform.output_height,
                        if transaction.model == TensorModel::Lama {
                            4
                        } else {
                            1
                        },
                    )
                };
                // The shader reads source.z classes. The resource plan still covers the entire tensor.
                let classes = if transaction.model == TensorModel::FaceParser { 22 } else { c };
                u.source = [w, h, classes, 0];
                u.output = [ow, oh, channels, 0];
                Some(MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::U8,
                    ow,
                    oh,
                    channels as u16,
                    transaction.source_id,
                    transaction.ai_revision,
                )?)
            }
            _ => None,
        };
        let bytes = output.descriptor().byte_len;
        let plan = if let Some(d) = pixels {
            let small = u64::from(u.source[0]) * u64::from(u.source[1]) * 4;
            let dst = u64::from(d.width) * u64::from(d.height) * 4;
            // Upload + classes + small mask + chroma + final; readback and both host copies.
            let scratch = if body_native { dst } else { small };
            ResourcePlan::new(
                bytes + small + scratch + 16 + dst,
                dst,
                2 * dst + 2 * d.byte_len,
            )?
        } else {
            ensure!(
                bytes <= 100_000_000,
                "raw AI artifact exceeds native byte envelope"
            );
            u.params[2] = u32::try_from(bytes / 4)?;
            u.params[3] = u.params[2].div_ceil(64).min(65535);
            ResourcePlan::new(bytes * 2, bytes, bytes * 2)?
        };
        Ok(Self {
            transaction,
            input: output.descriptor().clone(),
            output: pixels,
            uniform: u,
            plan,
        })
    }
    pub fn resource_plan(&self) -> &ResourcePlan {
        &self.plan
    }
    pub fn output_descriptor(&self) -> Option<MappingDescriptor> {
        self.output
    }
}
impl AiRegionPass {
    /// `original` is the selected crop at output extent for current Body29, at logits
    /// extent for the AOT prototype, or the repaired ROI at output extent for LaMa.
    /// `mask` stores one validated U8 mask sample per u32 and carries auxiliary_revision.
    pub fn postprocess(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &PostprocessPlan,
        tensors: &OwnedTensorBundle,
        original: Option<(&wgpu::Buffer, MappingDescriptor)>,
        mask: Option<(&wgpu::Buffer, MappingDescriptor)>,
        reserved_bytes: u64,
    ) -> Result<OwnedAiArtifact> {
        let t = &plan.transaction;
        t.validate_bundle(tensors.descriptor(), TensorDirection::Output)?;
        ensure!(
            tensors.descriptor() == &plan.input,
            "postprocess plan differs from output bundle"
        );
        let u = &plan.uniform;
        let small = u64::from(u.source[0]) * u64::from(u.source[1]) * 4;
        let dst = u64::from(u.output[0]) * u64::from(u.output[1]) * 4;
        let model = t.model;
        if model == TensorModel::BodyParser || model == TensorModel::Lama {
            let (buffer, d) =
                original.ok_or_else(|| anyhow::anyhow!("postprocess original required"))?;
            let extent = if model == TensorModel::Lama || u.params[0] == 1 {
                [u.output[0], u.output[1]]
            } else {
                [u.source[0], u.source[1]]
            };
            check_image(d, t, extent, 4, t.source_revision)?;
            check_buffer(buffer, d.byte_len)?;
        }
        if model == TensorModel::Lama {
            let (buffer, d) =
                mask.ok_or_else(|| anyhow::anyhow!("LaMa postprocess mask required"))?;
            check_image(d, t, [u.output[0], u.output[1]], 1, t.auxiliary_revision)?;
            check_buffer(buffer, d.byte_len * 4)?;
        }
        let mut sizes = vec![plan.input.byte_len];
        if plan.output.is_some() {
            sizes.extend([small, dst, 16]);
        }
        if let Some((buffer, _)) = original {
            sizes.push(buffer.size());
        }
        if let Some((buffer, _)) = mask {
            sizes.push(buffer.size());
        }
        plan.plan.check(device, reserved_bytes, &sizes)?;
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("owned ONNX output upload"),
            contents: bytemuck::cast_slice(tensors.values()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uniform = upload_uniform(device, u);
        let mut encoder = device.create_command_encoder(&Default::default());
        let payload = if let Some(d) = plan.output {
            let classes = storage(device, small, "AI argmax classes");
            let small_mask = storage(
                device,
                if u.params[0] == 1 { dst } else { small },
                "AI morphology mask",
            );
            let reference = storage(device, 16, "AI chroma metadata");
            let result = storage(device, dst, "AI processed pixels");
            if model == TensorModel::Lama {
                self.lama.encode(
                    device,
                    &mut encoder,
                    &[
                        (0, &uniform),
                        (1, original.unwrap().0),
                        (2, &input),
                        (3, mask.unwrap().0),
                        (4, &result),
                    ],
                    groups(d.width, d.height),
                );
            } else {
                self.argmax.encode(
                    device,
                    &mut encoder,
                    &[(0, &uniform), (1, &input), (2, &classes)],
                    groups(u.source[0], u.source[1]),
                );
                if model == TensorModel::FaceParser {
                    self.semantic.encode(
                        device,
                        &mut encoder,
                        &[(0, &uniform), (2, &classes), (3, &result)],
                        groups(d.width, d.height),
                    );
                } else if u.params[0] == 1 {
                    let rgba = original.unwrap().0;
                    self.body_chroma.encode(
                        device,
                        &mut encoder,
                        &[(0, &uniform), (1, &classes), (2, rgba), (3, &reference)],
                        [1, 1, 1],
                    );
                    self.body_semantic.encode(
                        device,
                        &mut encoder,
                        &[(0, &uniform), (6, &input), (4, &small_mask)],
                        groups(d.width, d.height),
                    );
                    self.body_finish.encode(
                        device,
                        &mut encoder,
                        &[
                            (0, &uniform),
                            (2, rgba),
                            (3, &reference),
                            (4, &small_mask),
                            (5, &result),
                        ],
                        groups(d.width, d.height),
                    );
                } else {
                    let rgba = original.unwrap().0;
                    self.chroma.encode(
                        device,
                        &mut encoder,
                        &[(0, &uniform), (1, &classes), (2, rgba), (3, &reference)],
                        [1, 1, 1],
                    );
                    self.morphology.encode(
                        device,
                        &mut encoder,
                        &[
                            (0, &uniform),
                            (1, &classes),
                            (2, rgba),
                            (3, &reference),
                            (4, &small_mask),
                        ],
                        groups(u.source[0], u.source[1]),
                    );
                    self.resample.encode(
                        device,
                        &mut encoder,
                        &[(0, &uniform), (4, &small_mask), (5, &result)],
                        groups(d.width, d.height),
                    );
                }
            }
            queue.submit([encoder.finish()]);
            OwnedArtifactPayload::Pixels {
                descriptor: d,
                bytes: self.read_pixels(device, queue, &result, d.channels)?.into(),
            }
        } else {
            let result = storage(device, plan.input.byte_len, "finite owned AI tensors");
            let count = u.params[2].div_ceil(64);
            let gx = u.params[3];
            let gy = count.div_ceil(gx);
            ensure!(
                gy <= device.limits().max_compute_workgroups_per_dimension,
                "AI finite dispatch exceeds device bounds"
            );
            self.finite.encode(
                device,
                &mut encoder,
                &[(0, &uniform), (1, &input), (3, &result)],
                [gx, gy, 1],
            );
            queue.submit([encoder.finish()]);
            OwnedArtifactPayload::Tensor(OwnedTensorBundle::new(
                t,
                TensorDirection::Output,
                plan.input.clone(),
                read_f32(device, queue, &result)?.into(),
            )?)
        };
        let descriptor = AiArtifactDescriptor {
            kind: AiArtifactKind::for_model(model),
            transaction: t.clone(),
            payload: match &payload {
                OwnedArtifactPayload::Tensor(b) => AiArtifactPayloadDescriptor::Tensor {
                    bundle: b.descriptor().clone(),
                },
                OwnedArtifactPayload::Pixels { descriptor, .. } => {
                    AiArtifactPayloadDescriptor::Mapping {
                        mapping: *descriptor,
                    }
                }
            },
        };
        let artifact = OwnedAiArtifact {
            descriptor,
            payload,
        };
        artifact.validate()?;
        Ok(artifact)
    }
}
pub(super) fn check_image(
    d: MappingDescriptor,
    t: &AiTransaction,
    extent: [u32; 2],
    channels: u16,
    revision: u64,
) -> Result<()> {
    d.validate()?;
    ensure!(
        d.element_type == ElementType::U8
            && d.channels == channels
            && [d.width, d.height] == extent
            && d.row_stride_bytes == u64::from(d.width) * u64::from(channels)
            && d.source_id == t.source_id
            && d.revision == revision,
        "AI image/mask source, revision, extent or layout differs from transaction"
    );
    Ok(())
}
