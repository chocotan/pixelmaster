use super::super::{arithmetic::{correction_shader_from_components, NativeArithmetic},resource_plan::MaskCoverage, BeautyDispatch};
use super::{
    CorrectionByteState, CorrectionImage as I, CorrectionInputs, CorrectionKey, CorrectionParams,
    CorrectionPlan, CorrectionResources,
};
use anyhow::Result;
use wgpu::util::DeviceExt;
const ENTRIES: [&str; 8] = [
    "prepare",
    "triangular",
    "hessian",
    "blemish",
    "pouch_box",
    "pouch",
    "finish16",
    "finish32",
];
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    degrees: [f32; 4],
    blur: [u32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
pub(super) const UNIFORM_BYTES: u64 = std::mem::size_of::<Uniform>() as u64;
pub struct CorrectionPass {
    pipelines: [wgpu::ComputePipeline; 8],
    arithmetic: NativeArithmetic,
}
impl CorrectionPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_arithmetic(device, NativeArithmetic::HostFma)
    }
    pub fn shader_source(arithmetic: NativeArithmetic) -> Result<String> {
        Self::shader_source_from_components(include_str!("../../../shaders/s3_correction.wgsl"), arithmetic)
    }
    pub fn shader_source_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
        Ok(crate::passes::precision::nearest_even_fp16(
            &correction_shader_from_components(base, arithmetic)?, "linear16",
        ))
    }
    pub fn with_arithmetic(device: &wgpu::Device, arithmetic: NativeArithmetic) -> Result<Self> {
        Self::with_arithmetic_cached(device, arithmetic, None)
    }
    pub fn with_arithmetic_cached(
        device: &wgpu::Device,
        arithmetic: NativeArithmetic,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let code = Self::shader_source(arithmetic)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 native correction"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let pipelines = ENTRIES.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 correction pipeline validation failed: {e}");
        }
        Ok(Self { pipelines, arithmetic })
    }
    pub fn arithmetic(&self) -> NativeArithmetic { self.arithmetic }
    /// Standalone diagnostic wrapper. Identity aliases input; no copy or allocation.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &CorrectionParams,
        inputs: &CorrectionInputs<'_>,
        resources: Option<&CorrectionResources<'_>>,
    ) -> Result<BeautyDispatch> {
        let plan = CorrectionPlan::linear(
            input.width(),
            input.height(),
            params,
            inputs.beauty.coverage,
        )?;
        if plan.is_identity() {
            return Ok(BeautyDispatch::Bypassed);
        }
        let external = super::validate::linear(device, input, output, inputs)?;
        let r = resources.ok_or_else(|| {
            anyhow::anyhow!("S3 correction missing caller-reserved image/uniform plan")
        })?;
        r.validate(device, &plan, inputs.key, &external)?;
        let get = |id| r.get(&plan, id);
        let textures = vec![
            (0, input),
            (1, inputs.beauty.face_mask.unwrap()),
            (2, inputs.beauty.source_fields.unwrap()),
            (3, inputs.inpaint.unwrap().occupancy),
            (11, get(I::Source)),
            (12, get(I::Masks)),
        ];
        self.dispatch(device, encoder, 0, params, &plan, [0; 4], &textures);
        for blur in &plan.blurs {
            self.dispatch(
                device,
                encoder,
                1,
                params,
                &plan,
                blur.controls,
                &[(4, get(blur.source)), (11, get(blur.output))],
            );
        }
        let corrected = if params.is_identity() {
            I::Source
        } else {
            I::Corrected
        };
        if !params.is_identity() {
            self.operators(
                device,
                encoder,
                params,
                &plan,
                &r.byte_state(&plan)?,
                get(corrected),
                r,
                None,
            );
        }
        let index = if output.format() == wgpu::TextureFormat::Rgba16Float {
            6
        } else {
            7
        };
        self.dispatch(
            device,
            encoder,
            index,
            params,
            &plan,
            [0; 4],
            &[
                (0, input),
                (1, inputs.beauty.face_mask.unwrap()),
                (2, inputs.beauty.source_fields.unwrap()),
                (9, get(corrected)),
                (if index == 6 { 13 } else { 14 }, output),
            ],
        );
        Ok(BeautyDispatch::Encoded {
            dispatches: plan.dispatch_count(),
        })
    }
    /// Factory entry: original references -> post-pouch integer byte attachment.
    /// No SDR decode, F16 conversion, alpha write or HDR restoration occurs here.
    pub fn encode_byte(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        state: &CorrectionByteState<'_>,
        current_key: CorrectionKey,
        output: &wgpu::Texture,
        params: &CorrectionParams,
        coverage: MaskCoverage,
        resources: Option<&CorrectionResources<'_>>,
    ) -> Result<BeautyDispatch> {
        self.encode_byte_cached(device,encoder,state,current_key,output,params,coverage,resources,None)
    }
    /// Reuse pure source-dependent Hessian/pouch features while changing correction strengths.
    pub fn encode_byte_cached(
        &self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,state:&CorrectionByteState<'_>,
        current_key:CorrectionKey,output:&wgpu::Texture,params:&CorrectionParams,coverage:MaskCoverage,
        resources:Option<&CorrectionResources<'_>>,reference_features:Option<[&wgpu::Texture;2]>,
    )->Result<BeautyDispatch> {
        let plan = CorrectionPlan::byte(
            current_key.canvas[0],
            current_key.canvas[1],
            params,
            coverage,
        )?;
        if plan.is_identity() {
            return Ok(BeautyDispatch::Bypassed);
        }
        let external = super::validate::byte(device, state, current_key, output)?;
        let r = resources.ok_or_else(|| {
            anyhow::anyhow!("S3 correction byte entry missing caller-reserved scratch")
        })?;
        r.validate(device, &plan, current_key, &external)?;
        self.operators(device, encoder, params, &plan, state, output, r, reference_features);
        Ok(BeautyDispatch::Encoded {
            dispatches: plan.dispatch_count(),
        })
    }
    /// Encodes the two parameter-independent reference operators exactly once per source key.
    pub fn encode_reference_features(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,state:&CorrectionByteState<'_>,targets:[&wgpu::Texture;2])->Result<()> {
        let params=CorrectionParams {degrees:[100.,100.,0.,0.]};
        let plan=CorrectionPlan::byte(state.key.canvas[0],state.key.canvas[1],&params,MaskCoverage::Present)?;
        self.dispatch(device,encoder,2,&params,&plan,[0;4],&[(4,state.source),(11,targets[0])]);
        self.dispatch(device,encoder,4,&params,&plan,[0;4],&[(7,state.coarse),(11,targets[1])]);
        Ok(())
    }
    fn operators(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        p: &CorrectionParams,
        plan: &CorrectionPlan,
        state: &CorrectionByteState<'_>,
        output: &wgpu::Texture,
        r: &CorrectionResources<'_>,
        reference_features: Option<[&wgpu::Texture;2]>,
    ) {
        let get = |id| r.get(plan, id);
        let current = if p.blemish() {
            let h = reference_features.map_or_else(||get(I::Hessian),|r|r[0]);
            let target = if p.pouch() { get(I::Blemish) } else { output };
            if reference_features.is_none() { self.dispatch(
                device,
                encoder,
                2,
                p,
                plan,
                [0; 4],
                &[(4, state.source), (11, h)],
            ); }
            self.dispatch(
                device,
                encoder,
                3,
                p,
                plan,
                [0; 4],
                &[
                    (4, state.source),
                    (5, state.masks),
                    (6, state.fine),
                    (7, state.coarse),
                    (8, h),
                    (11, target),
                ],
            );
            target
        } else {
            state.source
        };
        if p.pouch() {
            let reference = reference_features.map_or_else(||get(I::PouchBox),|r|r[1]);
            if reference_features.is_none() { self.dispatch(
                device,
                encoder,
                4,
                p,
                plan,
                [0; 4],
                &[(7, state.coarse), (11, reference)],
            ); }
            self.dispatch(
                device,
                encoder,
                5,
                p,
                plan,
                [0; 4],
                &[
                    (5, state.masks),
                    (6, state.fine),
                    (9, current),
                    (10, reference),
                    (11, output),
                ],
            );
        }
    }
    fn dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        index: usize,
        controls: &CorrectionParams,
        plan: &CorrectionPlan,
        blur: [u32; 4],
        textures: &[(u32, &wgpu::Texture)],
    ) {
        let uniform = Uniform {
            size: [plan.width, plan.height, 0, 0],
            degrees: controls.degrees.map(|v| v.max(0.) / 100.),
            blur,
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 correction typed parameters"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views: Vec<_> = textures
            .iter()
            .map(|(binding, t)| (*binding, t.create_view(&Default::default())))
            .collect();
        let mut entries: Vec<_> = views
            .iter()
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 15,
            resource: buffer.as_entire_binding(),
        });
        let pipeline = &self.pipelines[index];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(ENTRIES[index]),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(ENTRIES[index]),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(plan.width.div_ceil(8), plan.height.div_ceil(8), 1);
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_and_complete_shader_validate() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 48);
        assert!(std::mem::size_of::<super::CorrectionParams>() < 512);
        let source = include_str!("../../../shaders/s3_correction.wgsl");
        for code in [
            source.to_owned(),
            crate::passes::precision::nearest_even_fp16(source, "linear16"),
        ] {
            let m = naga::front::wgsl::parse_str(&code)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap();
        }
    }
}
