use super::{arithmetic::{surface_shader_from_components,NativeArithmetic},surface_dispatch::{self,ENTRIES},surface_plan::{SurfacePlan,SurfaceResources,SurfaceReferenceResources},BeautyDispatch,BeautyInputs};
use crate::uniforms::beauty::surface::SurfaceParams;
use anyhow::{ensure,Result};
/// Early S3 surface math; caller owns six physical Rgba8Uint image leases.
pub struct SurfacePass {pipelines:[wgpu::ComputePipeline;6],arithmetic:NativeArithmetic}
impl SurfacePass {
    pub fn new(device:&wgpu::Device)->Result<Self> {Self::with_arithmetic_cached(device,NativeArithmetic::HostFma,None)}
    pub fn shader_source(arithmetic:NativeArithmetic)->Result<String> {
        Self::shader_source_from_components(include_str!("../../shaders/s3_surface.wgsl"),arithmetic)
    }
    pub fn shader_source_from_components(base:&str,arithmetic:NativeArithmetic)->Result<String> {
        Ok(crate::passes::precision::nearest_even_fp16(&surface_shader_from_components(base,arithmetic)?,"linear_out"))
    }
    pub fn with_arithmetic(device:&wgpu::Device,arithmetic:NativeArithmetic)->Result<Self> {
        Self::with_arithmetic_cached(device,arithmetic,None)
    }
    pub fn with_arithmetic_cached(device:&wgpu::Device,arithmetic:NativeArithmetic,cache:Option<&wgpu::PipelineCache>)->Result<Self> {
        let source=Self::shader_source(arithmetic)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("S3 early skin surface"),source:wgpu::ShaderSource::Wgsl(source.into())});
        let pipelines=ENTRIES.map(|entry|device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(entry),layout:None,module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache}));
        if let Some(error)=pollster::block_on(device.pop_error_scope()) {anyhow::bail!("S3 surface pipeline validation failed: {error}");}Ok(Self {pipelines,arithmetic})
    }
    pub fn arithmetic(&self)->NativeArithmetic {self.arithmetic}
    pub fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,params:&SurfaceParams,inputs:&BeautyInputs<'_>,resources:Option<&SurfaceResources<'_>>)->Result<BeautyDispatch> {
        let plan=SurfacePlan::new(input.width(),input.height(),params,inputs.coverage)?;
        if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        inputs.validate(plan.width,plan.height)?;ensure!(input!=output,"S3 surface active input/output cannot alias");
        for image in [input,output] {ensure!((image.width(),image.height(),image.format())==(plan.width,plan.height,wgpu::TextureFormat::Rgba16Float),"S3 surface boundaries must be linear RGBA16Float");}
        ensure!(input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)&&output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),"S3 surface input/output usage mismatch");
        let images=resources.ok_or_else(||anyhow::anyhow!("S3 surface missing planned temporary images"))?;images.validate(&plan)?;
        validate_external(&images.images,input,Some(output),inputs)?;
        surface_dispatch::encode(&self.pipelines,device,encoder,input,Some(output),params.effects.map(|x|x/100.),inputs,&images.images,Some(images.high_lut),&plan)?;
        Ok(BeautyDispatch::Encoded {dispatches:plan.stages.len() as u8})
    }
    /// Byte-domain composition boundary: no linear conversion or HDR restoration.
    pub fn encode_byte(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,params:&SurfaceParams,inputs:&BeautyInputs<'_>,resources:Option<&SurfaceResources<'_>>)->Result<BeautyDispatch> {
        let mut plan=SurfacePlan::new(input.width(),input.height(),params,inputs.coverage)?;
        if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        inputs.validate(plan.width,plan.height)?;
        ensure!(matches!(input.format(),wgpu::TextureFormat::Rgba16Float|wgpu::TextureFormat::Rgba32Float)&&input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)&&output.format()==wgpu::TextureFormat::Rgba8Uint&&output.width()==plan.width&&output.height()==plan.height&&output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),"S3 surface byte boundary mismatch");
        let images=resources.ok_or_else(||anyhow::anyhow!("S3 surface byte output missing resources"))?;images.validate(&plan)?;validate_external(&images.images,input,Some(output),inputs)?;
        plan.stages.last_mut().unwrap().entry="finish_byte";
        surface_dispatch::encode(&self.pipelines,device,encoder,input,Some(output),params.effects.map(|x|x/100.),inputs,&images.images,Some(images.high_lut),&plan)?;
        Ok(BeautyDispatch::Encoded {dispatches:plan.stages.len() as u8})
    }
    /// Byte-exact original-source references, without a smoothing control, linear
    /// output, LUT allocation, or HDR restoration. Consumers own their lifetimes.
    pub fn encode_references(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,inputs:&BeautyInputs<'_>,resources:Option<&SurfaceReferenceResources<'_>>)->Result<BeautyDispatch> {
        let plan=SurfacePlan::references(input.width(),input.height(),inputs.coverage)?;
        if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        inputs.validate(plan.width,plan.height)?;
        ensure!(matches!(input.format(),wgpu::TextureFormat::Rgba16Float|wgpu::TextureFormat::Rgba32Float)&&input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),"S3 references require linear RGBA16/32 source");
        let images=resources.ok_or_else(||anyhow::anyhow!("S3 references missing planned temporary images"))?;images.validate(&plan)?;validate_external(&images.images,input,None,inputs)?;
        surface_dispatch::encode(&self.pipelines,device,encoder,input,None,[0.;4],inputs,&images.images,None,&plan)?;
        Ok(BeautyDispatch::Encoded {dispatches:plan.stages.len() as u8})
    }
}
fn validate_external(images:&[&wgpu::Texture;8],input:&wgpu::Texture,output:Option<&wgpu::Texture>,inputs:&BeautyInputs<'_>)->Result<()> {
    for image in images {ensure!(*image!=input&&Some(*image)!=output&&Some(*image)!=inputs.face_mask&&Some(*image)!=inputs.source_fields,"S3 surface scratch aliases external texture");}Ok(())
}
