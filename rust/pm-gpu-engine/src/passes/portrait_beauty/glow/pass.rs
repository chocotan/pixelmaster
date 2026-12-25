use super::{GlowParams,GlowInputs,GlowPlan,GlowResources};
use super::super::{SurfacePass,BeautyDispatch,surface_plan::SurfaceResources};
use anyhow::{ensure,Result};
use wgpu::util::DeviceExt;
const NAMES:[&str;4]=["dominant_rows","dominant_finish","luma_horizontal","finish"];
#[repr(C,align(16))]
#[derive(Clone,Copy)]
struct Uniform {size:[u32;4],controls:[f32;4]}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
pub struct GlowPass {surface:SurfacePass,pipelines:[wgpu::ComputePipeline;4]}
impl GlowPass {
    pub fn new(device:&wgpu::Device)->Result<Self> { Self::new_cached(device,None) }
    pub fn new_cached(device:&wgpu::Device,cache:Option<&wgpu::PipelineCache>)->Result<Self> {
        let surface=SurfacePass::with_arithmetic_cached(device,crate::passes::portrait_beauty::NativeArithmetic::HostFma,cache)?;device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("S3 water glow"),source:wgpu::ShaderSource::Wgsl(crate::passes::precision::nearest_even_fp16(include_str!("../../../shaders/s3_glow.wgsl"),"linear_out").into())});
        let pipelines=NAMES.map(|name|device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(name),layout:None,module:&module,entry_point:Some(name),compilation_options:Default::default(),cache}));
        if let Some(error)=pollster::block_on(device.pop_error_scope()) {anyhow::bail!("S3 water glow pipeline validation failed: {error}");}Ok(Self {surface,pipelines})
    }
    pub fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,p:&GlowParams,inputs:&GlowInputs<'_>,resources:Option<&GlowResources<'_>>)->Result<BeautyDispatch> {
        let plan=GlowPlan::new(input.width(),input.height(),p,inputs.beauty.coverage)?;if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        inputs.beauty.validate(input.width(),input.height())?;
        ensure!(input!=output&&input.format()==inputs.source_precision.format()&&output.format()==wgpu::TextureFormat::Rgba16Float&&output.width()==input.width()&&output.height()==input.height()&&input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)&&output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),"S3 glow typed input/output mismatch");
        let r=resources.ok_or_else(||anyhow::anyhow!("S3 glow missing caller-budgeted resources"))?;r.validate(&plan)?;
        ensure!(r.images.iter().all(|t|*t!=input&&*t!=output&&Some(*t)!=inputs.beauty.face_mask&&Some(*t)!=inputs.beauty.source_fields),"S3 glow scratch aliases external source/output");
        let refs=r.references(&plan);
        if p.glow[0]==0. {let (table,revision)=r.high_lut.unwrap();return self.surface.encode(device,encoder,input,output,&p.surface,&inputs.beauty,Some(&SurfaceResources {images:refs.images,high_lut:table,high_lut_revision:revision}));}
        let before=if let Some(current)=plan.current {let (table,revision)=r.high_lut.unwrap();self.surface.encode_byte(device,encoder,input,r.images[current],&p.early(),&inputs.beauty,Some(&SurfaceResources {images:refs.images,high_lut:table,high_lut_revision:revision}))?} else {self.surface.encode_references(device,encoder,input,&inputs.beauty,Some(&refs))?};
        use super::super::surface_plan::SurfaceImage::*;
        for index in 0..4 {
            let textures:Vec<(u32,&wgpu::Texture)>=match index {
                0=>vec![(1,refs.get(Masks)),(2,refs.get(Regional)),(9,r.images[plan.rows.unwrap()])],
                1=>vec![(5,r.images[plan.rows.unwrap()]),(10,r.images[plan.dominant.unwrap()])],
                2=>vec![(0,r.current(&plan)),(1,refs.get(Masks)),(8,r.images[plan.luma.unwrap()])],
                _=>vec![(0,r.current(&plan)),(1,refs.get(Masks)),(2,refs.get(Regional)),(3,refs.get(Wide)),(4,r.images[plan.luma.unwrap()]),(6,r.images[plan.dominant.unwrap()]),(7,input),(11,output),(13,refs.get(Coarse))],
            };
            let views:Vec<_>=textures.iter().map(|(b,t)|(*b,t.create_view(&Default::default()))).collect();let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry {binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();
            let u=Uniform {size:[input.width(),input.height(),0,0],controls:[p.glow[0]*0.01,p.surface.effects[3]*0.01,0.,0.]};let uniform=device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 water glow controls"),contents:bytemuck::bytes_of(&u),usage:wgpu::BufferUsages::UNIFORM});if index!=1 {entries.push(wgpu::BindGroupEntry {binding:12,resource:uniform.as_entire_binding()});}
            let bind=device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some(NAMES[index]),layout:&self.pipelines[index].get_bind_group_layout(0),entries:&entries});let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some(NAMES[index]),timestamp_writes:None});pass.set_pipeline(&self.pipelines[index]);pass.set_bind_group(0,&bind,&[]);
            let extent=match index {0=>[2,12],1=>[2,1],_=>[input.width().div_ceil(8),input.height().div_ceil(8)]};pass.dispatch_workgroups(extent[0],extent[1],1);
        }
        let count=match before {BeautyDispatch::Encoded {dispatches}=>dispatches,BeautyDispatch::Bypassed=>0};Ok(BeautyDispatch::Encoded {dispatches:count+4})
    }
}
#[cfg(test)] mod tests {#[test] fn uniform_size() {assert_eq!(std::mem::size_of::<super::Uniform>(),32);}}
