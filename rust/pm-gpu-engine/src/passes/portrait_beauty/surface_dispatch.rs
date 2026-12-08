use super::{surface_plan::{SurfaceImage,SurfacePlan},BeautyInputs};
use anyhow::Result;
use wgpu::util::DeviceExt;
pub(super) const ENTRIES:[&str;6]=["prepare","triangular","skin_reference","skin_wide","finish","finish_byte"];
#[repr(C,align(16))]
#[derive(Clone,Copy)]
struct Uniform {size:[u32;4],effects:[f32;4],blur:[u32;4],mixing:[f32;4]}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
#[allow(clippy::too_many_arguments)]
pub(super) fn encode(pipelines:&[wgpu::ComputePipeline;6],device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:Option<&wgpu::Texture>,effects:[f32;4],inputs:&BeautyInputs<'_>,images:&[&wgpu::Texture;8],table:Option<&wgpu::Buffer>,plan:&SurfacePlan)->Result<()> {
    use SurfaceImage::*;let get=|id:SurfaceImage|images[id as usize];
    for stage in &plan.stages {
        let index=ENTRIES.iter().position(|name|*name==stage.entry).unwrap();let amount=effects[0];let a=if amount<=0.3 {amount/0.3*0.5} else {0.5+(amount-0.3)/(1.0f32-0.3)*0.5};let gain=1.+(2.*effects[1]-1.)*0.65;
        let u=Uniform {size:[plan.width,plan.height,0,0],effects,blur:stage.blur,mixing:[a,gain,0.,0.]};
        let uniform=device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 surface parameters"),contents:bytemuck::bytes_of(&u),usage:wgpu::BufferUsages::UNIFORM});
        let mut textures:Vec<(u32,&wgpu::Texture)>=match stage.entry {
            "prepare"=>vec![(0,input),(1,inputs.face_mask.unwrap()),(2,inputs.source_fields.unwrap()),(11,get(Masks))],
            "triangular"=>vec![(3,get(stage.source.unwrap()))],
            "skin_reference"=>vec![(5,get(Masks)),(7,get(Coarse))],
            "skin_wide"=>vec![(5,get(Masks)),(8,get(Regional))],
            "finish_byte"=>vec![(4,get(Source)),(5,get(Masks)),(6,get(Fine)),(7,get(Coarse)),(8,get(Regional)),(9,get(Wide)),(10,output.unwrap())],
            _=>vec![(0,input),(4,get(Source)),(5,get(Masks)),(6,get(Fine)),(7,get(Coarse)),(8,get(Regional)),(9,get(Wide)),(12,output.unwrap())],
        };
        if let Some(id)=stage.output {textures.push((10,get(id)));}
        let views:Vec<_>=textures.iter().map(|(b,t)|(*b,t.create_view(&Default::default()))).collect();
        let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry {binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.push(wgpu::BindGroupEntry {binding:13,resource:uniform.as_entire_binding()});
        if matches!(stage.entry,"finish"|"finish_byte") {entries.push(wgpu::BindGroupEntry {binding:14,resource:table.unwrap().as_entire_binding()});}
        let bind=device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some(stage.entry),layout:&pipelines[index].get_bind_group_layout(0),entries:&entries});
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some(stage.entry),timestamp_writes:None});pass.set_pipeline(&pipelines[index]);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(plan.width.div_ceil(8),plan.height.div_ceil(8),1);
    }
    Ok(())
}
#[cfg(test)] mod tests {#[test] fn uniform_size() {assert_eq!(std::mem::size_of::<super::Uniform>(),64);}}
