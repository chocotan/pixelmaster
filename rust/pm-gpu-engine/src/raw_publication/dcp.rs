//! Read-only prepared profile assets and a full F32 DCP transform. No image CPU evaluator.
use anyhow::{ensure, Context, Result};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Exact original/profile preparation identity. Model/runtime/RAW metadata are additionally
/// pinned by RawImagePlan; auxiliary revisions deliberately do not belong to this key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DcpKey {
    pub profile_sha256: [u8; 32],
    pub prepared_revision: u64,
    pub source: (u64, u64),
    pub crop: [u32; 4],
    pub wb_kelvin_bits: u32,
    pub wb_tint_bits: u32,
    pub profile_amount_bits: u32,
}
#[derive(Clone, Debug, PartialEq)]
pub struct DcpTable {
    pub dimensions: [u32; 3],
    pub srgb_value: bool,
    pub data: Vec<[f32; 3]>,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    input: [[f32; 4]; 3],
    output: [[f32; 4]; 3],
    hue: [u32; 4],
    look: [u32; 4],
    flags: [u32; 4],
    scalars: [f32; 4],
}
unsafe impl bytemuck::Zeroable for Params {}
unsafe impl bytemuck::Pod for Params {}
/// Immutable typed-storage payload, not a uniform LUT. Sharing never clones an image.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedDcp {
    key: DcpKey,
    params: Params,
    payload: Vec<f32>,
}
impl PreparedDcp {
    pub fn from_components(key: DcpKey, input: [[f32; 3]; 3], output: [[f32; 3]; 3],
        hue: Option<DcpTable>, look: Option<DcpTable>, curve: Option<Vec<f32>>,
        exposure: f32, linear_source: bool) -> Result<Arc<Self>> {
        let amount = f32::from_bits(key.profile_amount_bits);
        ensure!(key.profile_sha256 != [0; 32] && key.prepared_revision > 0 && key.source.0 > 0
            && key.source.1 > 0 && key.crop[2] > 0 && key.crop[3] > 0
            && f32::from_bits(key.wb_kelvin_bits).is_finite() && f32::from_bits(key.wb_tint_bits).is_finite()
            && amount.is_finite() && (0.0..=200.0).contains(&amount)
            && exposure.is_finite() && exposure > 0.0
            && input.iter().flatten().chain(output.iter().flatten()).all(|x|x.is_finite()),
            "invalid prepared DCP identity/matrix/strength");
        let rows = |m: [[f32;3];3]| m.map(|r|[r[0],r[1],r[2],0.0]);
        let mut params = Params{input:rows(input),output:rows(output),hue:[0;4],look:[0;4],
            flags:[0,0,0,u32::from(linear_source)],scalars:[exposure,(amount/100.0).clamp(0.0,2.0),0.0,0.0]};
        let mut payload=Vec::new();
        for (index,table) in [hue,look].into_iter().enumerate() {
            if let Some(table)=table {
                let n=table.dimensions.iter().try_fold(1usize,|a,b|a.checked_mul(*b as usize)).context("DCP table size overflow")?;
                ensure!(table.dimensions.iter().all(|d|*d>0&&*d<=4096) && n==table.data.len()
                    && table.data.iter().flatten().all(|v|v.is_finite()),"invalid DCP typed table");
                let dims=[table.dimensions[0],table.dimensions[1],table.dimensions[2],u32::try_from(payload.len())?];
                if index==0 {params.hue=dims;}else {params.look=dims;}
                params.flags[index]=1+u32::from(table.srgb_value);
                payload.extend(table.data.into_iter().flatten());
            }
        }
        if let Some(curve)=curve {
            ensure!(curve.len()==4096&&curve.iter().all(|v|v.is_finite()),"DCP tone curve requires 4096 finite entries");
            params.flags[2]=u32::try_from(payload.len())?.checked_add(1).context("DCP tone offset overflow")?;
            payload.extend(curve);
        }
        if payload.is_empty(){payload.push(0.0);}
        ensure!(payload.len()<=u32::MAX as usize,"DCP payload exceeds typed addressing");
        Ok(Arc::new(Self{key,params,payload}))
    }
    pub fn key(&self)->&DcpKey {&self.key}
    pub fn payload_bytes(&self)->u64 {self.payload.len() as u64*4}
    pub fn host_bytes(&self)->u64 {self.payload.capacity() as u64*4+std::mem::size_of::<Self>() as u64}
    /// Payload plus queue upload staging and the small per-dispatch uniform/staging.
    pub fn gpu_bytes(&self)->u64 {self.payload_bytes()*2+2*std::mem::size_of::<Params>() as u64}
    pub fn payload(&self)->&[f32] {&self.payload}
    pub fn uniform_bytes(&self)->&[u8] {bytemuck::bytes_of(&self.params)}
}
pub const SHADER_COMPONENTS: &[&str]=&["aux_raw_dcp.wgsl"];
pub fn actual_shader_source()->String {
    shader_source_from_components(include_str!("../shaders/aux_raw_dcp.wgsl")).expect("embedded DCP shader")
}
/// Pure composition hook used by the parent's Naga/uniform budget audit.
pub fn shader_source_from_components(source:&str)->Result<String> {
    ensure!(source.contains("fn dcp_apply")&&source.contains("fn main"),"incomplete DCP shader component");
    Ok(source.to_owned())
}
/// Caller must reserve PreparedDcp::gpu_bytes in its existing ONE pool before new.
pub struct DcpPass { pipeline:wgpu::ComputePipeline, payload:wgpu::Buffer, profile:Arc<PreparedDcp> }
impl DcpPass {
    pub fn new(device:&wgpu::Device,queue:&wgpu::Queue,profile:Arc<PreparedDcp>)->Result<Self> {
        Self::new_cached(device, queue, profile, None)
    }

    pub fn new_cached(device:&wgpu::Device,queue:&wgpu::Queue,profile:Arc<PreparedDcp>,cache:Option<&wgpu::PipelineCache>)->Result<Self> {
        ensure!(profile.payload_bytes()<=u64::from(device.limits().max_storage_buffer_binding_size),"DCP payload exceeds device typed storage limit");
        let source=actual_shader_source();
        let module=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("complete RAW DCP"),source:wgpu::ShaderSource::Wgsl(source.into())});
        let pipeline=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:Some("complete RAW DCP"),layout:None,module:&module,
            entry_point:Some("main"),compilation_options:Default::default(),cache});
        let payload=device.create_buffer(&wgpu::BufferDescriptor{label:Some("budgeted DCP typed storage"),size:profile.payload_bytes(),
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        queue.write_buffer(&payload,0,bytemuck::cast_slice(&profile.payload));
        Ok(Self{pipeline,payload,profile})
    }
    /// Full profile in-place, retaining F32 highlights and alpha. No f16 intermediate.
    pub fn apply(&self,device:&wgpu::Device,queue:&wgpu::Queue,pixels:&wgpu::Buffer,count:u32)->Result<()> {
        ensure!(count>0&&count<=16_777_216&&count.div_ceil(64)<=device.limits().max_compute_workgroups_per_dimension
            && u64::from(count)*16<=pixels.size(),"invalid DCP F32 buffer extent");
        let mut params=self.profile.params;params.scalars[2]=count as f32;
        let uniform=device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:Some("DCP 160-byte uniform"),contents:bytemuck::bytes_of(&params),usage:wgpu::BufferUsages::UNIFORM});
        let buffers=[&uniform,&self.payload,pixels];
        let entries:Vec<_>=buffers.iter().enumerate().map(|(i,b)|wgpu::BindGroupEntry{binding:i as u32,resource:b.as_entire_binding()}).collect();
        let bindings=device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("DCP typed bindings"),layout:&self.pipeline.get_bind_group_layout(0),entries:&entries});
        let mut encoder=device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("DCP before RAW blend"),timestamp_writes:None});
            pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,&bindings,&[]);pass.dispatch_workgroups(count.div_ceil(64),1,1);}
        queue.submit([encoder.finish()]);Ok(())
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn actual_source_and_uniform_contract()->Result<()> {
        assert!(std::mem::size_of::<Params>()<=512);
        let source=actual_shader_source();assert_eq!(source,shader_source_from_components(&source)?);
        let module=naga::front::wgsl::parse_str(&source).map_err(|e|anyhow::anyhow!(e.emit_to_string(&source)))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module)?;Ok(())
    }
}
