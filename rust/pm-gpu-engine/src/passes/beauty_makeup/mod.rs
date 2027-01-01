//! Independent S6 plugin with explicit legacy-linear or native display-sRGB boundaries.
mod contour;
mod cosmetics;
mod domain;
mod eyes;
mod eye_mesh;
mod eyelight_assets;
mod luts;
mod pipeline;
mod resources;
mod teeth;
mod tile;
mod validation;
pub use crate::uniforms::makeup::{ActiveFace, MakeupParams};
use crate::{
    aux::local_controls::PackedMask,
    graph::node::{NodeId, RenderPassNode},
    lut_registry::LutRegistry,
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
pub use domain::{MakeupBoundary, MakeupCacheKey, MakeupDomain, NativeDisplaySrgbF32Pass};
pub use pipeline::{
    production_shader_from_components, production_shader_source, shader_source, SHADER_COMPONENTS,
    SHARED_ABI_WGSL,
};
use pm_render_contract::gpu_abi::MakeupSlotMask;
use pm_render_contract::semantics::PERSON_SLOTS;
pub use resources::{MakeupResourcePlan, MakeupResources};
pub use tile::*;

pub use contour::FacePose;
/// Diagnostic views of the production math; outputs are unquantized gamma RGBA32F.
#[derive(Clone, Copy, Debug)]
pub enum MakeupCheckpoint {
    BeforeEyeRed,
    AfterEyeRed,
}
/// S6 uses no source statistics; this explicit type prevents substituting S4 stats.
#[derive(Clone, Copy, Debug, Default)]
pub struct MakeupStats;
#[derive(Clone, Copy)]
pub struct MakeupMasks<'a> {
    /// Original-source RGBA8, already selected by the SDK's activeFace producer.
    pub face: PackedMask<'a>,
    /// Original-source dense or sparse semantics; never regenerated here.
    pub semantics: Option<PackedMask<'a>>,
    pub active_face: ActiveFace,
    /// Only a producer-verified empty bank permits an active zero-dispatch bypass.
    pub has_coverage: bool,
}
#[derive(Clone, Copy, Default)]
pub struct MakeupInputs<'a, const N: usize = PERSON_SLOTS> {
    pub masks: Option<MakeupMasks<'a>>,
    /// S1 RGBA32Float normalized full-source centers, after all geometry.
    pub geometry: Option<&'a wgpu::Texture>,
    /// None explicitly requests the production semantic fallback for eyelids.
    pub poses: Option<[FacePose; N]>,
    /// Per-eye `200x200` catchlight masks (source-normalized ROIs); `None` disables catchlights.
    pub eye_highlight: Option<&'a pm_render_contract::eye_highlight::EyeHighlightBank>,
    pub statistics: MakeupStats,
    /// Covers source, face/semantic masks, S1 geometry and SDK face selection revisions.
    pub revision_hash: u64,
}
fn pack_inputs(
    packed: &mut crate::uniforms::makeup::MakeupUniform,
    inputs: MakeupInputs<'_>,
    selected_slot_mask: u64,
) {
    let masks = inputs.masks.expect("validated S6 masks");
    let info = |m: PackedMask<'_>| [m.metadata.width, m.metadata.height, m.metadata.channels, 1];
    packed.face_mask = info(masks.face);
    if let Some(s) = masks.semantics {
        packed.semantic_mask = info(s);
    }
    let selection = MakeupSlotMask::from_uniform_u64(selected_slot_mask);
    packed.flags[2..].copy_from_slice(&selection.uniform_words());
    if let Some(poses) = inputs.poses {
        for (rows, pose) in packed.pose.chunks_exact_mut(2).zip(poses) {
            rows[0][..3].copy_from_slice(&pose.source_to_template[0]);
            rows[0][3] = f32::from(pose.valid);
            rows[1][..3].copy_from_slice(&pose.source_to_template[1]);
        }
    }
    eyes::pack_highlight(packed, inputs.eye_highlight);
}

pub struct MakeupPass {
    eyelight_cache: eyelight_assets::Cache,
    pipelines: pipeline::Pipelines,
    domain: MakeupDomain,
    device_address: Option<usize>,
}
pub struct MakeupNode<'a> {
    eyelight: Option<eye_mesh::Bindings>,
    pass: &'a MakeupPass,
    packed: crate::uniforms::makeup::MakeupUniform,
    inputs: MakeupInputs<'a>,
    resources: Option<MakeupResources<'a>>,
    luts: Option<luts::Bindings<'a>>,
    identity: bool,
}
impl MakeupPass {
    pub fn new(context: &GpuContext) -> Result<Self> {
        Self::with_boundary(context, MakeupBoundary::LegacyLinearF16)
    }
    /// Input/output RGB is already bounded native display-sRGB, alpha stays straight.
    /// F32 storage alone never selects this boundary; headroom is a separate sidecar.
    pub fn new_native_display_srgb_f32(
        context: &GpuContext,
    ) -> Result<NativeDisplaySrgbF32Pass<'_>> {
        Ok(NativeDisplaySrgbF32Pass {
            inner: Self::with_boundary(context, MakeupBoundary::NativeDisplaySrgbF32)?,
            _context: context,
        })
    }
    fn with_boundary(context: &GpuContext, boundary: MakeupBoundary) -> Result<Self> {
        Ok(Self {
            eyelight_cache: Default::default(),
            pipelines: pipeline::Pipelines::new(context, boundary)?,
            domain: boundary.domain(),
            device_address: (boundary.domain() == MakeupDomain::NativeDisplaySrgb)
                .then_some(&context.device as *const wgpu::Device as usize),
        })
    }
    pub fn domain(&self) -> MakeupDomain {
        self.domain
    }
    pub(super) fn accepts_device(&self, device: &wgpu::Device) -> bool {
        self.device_address
            .is_none_or(|address| address == device as *const wgpu::Device as usize)
    }
    /// All texture leases come from `MakeupResourcePlan`; retain node and registry
    /// borrow until queue submission, then recycle resources through the same pool.
    pub fn prepare<'a>(
        &'a self,
        context: &GpuContext,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        params: &MakeupParams,
        inputs: MakeupInputs<'a, { pm_render_contract::semantics::DENSE_SLOTS }>,
        resources: Option<MakeupResources<'a>>,
    ) -> Result<MakeupNode<'a>> {
        self.prepare_with_slot_mask(
            context,
            pool,
            registry,
            params,
            MakeupInputs {
                poses: inputs.poses.map(|page| std::array::from_fn(|i| page.get(i).copied().unwrap_or_default())),
                masks: inputs.masks,
                geometry: inputs.geometry,
                eye_highlight: inputs.eye_highlight,
                statistics: inputs.statistics,
                revision_hash: inputs.revision_hash,
            },
            resources,
            MakeupSlotMask::UNIFORM_ALL,
            None,
        )
    }
    pub(crate) fn prepare_with_slot_mask<'a>(
        &'a self,
        context: &GpuContext,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        params: &MakeupParams,
        inputs: MakeupInputs<'a>,
        resources: Option<MakeupResources<'a>>,
        selected_slot_mask: u64,
        bank: Option<&pm_render_contract::eye_material::EyelightBank>,
    ) -> Result<MakeupNode<'a>> {
        let mut inputs = inputs;
        if params.eye_bright <= 0. && params.silkworm <= 0.1 {
            inputs.eye_highlight = None;
        }
        context.check()?;
        ensure!(
            self.accepts_device(&context.device),
            "S6 factory belongs to a different device"
        );
        params.validate()?;
        if let Some(m) = inputs.masks {
            ensure!(
                m.active_face == params.active_face,
                "S6 activeFace differs from mask producer"
            );
        }
        let identity = params.is_identity() || (!params.eyelight.active() && inputs.masks.is_some_and(|m| !m.has_coverage));
        let mut packed = params.pack();
        // The graph parameter key must distinguish equal controls in different domains.
        packed.flags[1] = u32::from(self.domain == MakeupDomain::NativeDisplaySrgb);
        let luts = if identity {
            None
        } else {
            validation::inputs(&context.device, params, inputs)?;
            let resources = resources
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("S6 missing planned resources"))?;
            resources.validate(params)?;
            pack_inputs(&mut packed, inputs, selected_slot_mask);
            let bindings = luts::prepare(context, pool, registry, params)?;
            packed.lut_offsets = bindings.offsets;
            Some(bindings)
        };
        let eyelight = if identity { None } else {
            Some(eye_mesh::Bindings::prepare(context, pool, &self.eyelight_cache, params.eyelight, &mut packed, bank, params.active_face)?)
        };
        Ok(MakeupNode {
            eyelight,
            pass: self,
            packed,
            inputs,
            resources,
            luts,
            identity,
        })
    }
}
impl MakeupNode<'_> {
    pub(crate) fn set_sclera_radius(&mut self, radius: u32) {
        // The face mask's presence word is 1 for ordinary full-image and
        // tile-factory inputs. A graph ROI can supply the exact radius (2..12).
        if radius > 0 && !self.identity {
            self.packed.face_mask[3] = radius;
        }
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        let include_masks = self.packed.eyes[0] > 0.;
        let include_silkworm = self.packed.face[1] > 0.001;
        let eye_bytes = self.inputs.eye_highlight.map_or(16, |bank| {
            let m = if include_masks { bank.masks().len() } else { 0 };
            let s = if include_silkworm {
                bank.silkworm_curves().len() * pm_render_contract::eye_highlight::SILKWORM_CURVE_BYTES
            } else {
                0
            };
            (m + s).max(16) as u64
        });
        std::mem::size_of_val(&self.packed) as u64 + eye_bytes
    }

    /// Caller supplies a budgeted RGBA32F texture; does not submit or mutate the registry.
    pub fn encode_checkpoint(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        checkpoint: MakeupCheckpoint,
    ) -> Result<()> {
        ensure!(
            !self.identity,
            "identity S6 has no materialized checkpoints"
        );
        self.pass
            .pipelines
            .encode_checkpoint(device, encoder, input, output, self, checkpoint)
    }
}
impl RenderPassNode for MakeupNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::BeautyMakeup
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(&self.packed)
    }
    fn sidecar_hash(&self) -> u64 {
        self.inputs.revision_hash
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        if self.identity {
            return Ok(());
        }
        self.pass
            .pipelines
            .encode(device, encoder, input, output, self)
    }
}
