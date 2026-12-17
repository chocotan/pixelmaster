use super::GlowParams;
use super::super::{resource_plan::MaskCoverage,surface_plan::{SurfacePlan,SurfaceImage,SurfaceReferenceResources}};
use crate::texture_pool::TextureKey;
use anyhow::{ensure,Result};
#[derive(Clone,Debug)]
pub struct GlowPlan {pub references:SurfacePlan,pub keys:Vec<TextureKey>,pub luma:Option<usize>,pub current:Option<usize>,pub rows:Option<usize>,pub dominant:Option<usize>}
impl GlowPlan {
    pub fn new(w:u32,h:u32,p:&GlowParams,coverage:MaskCoverage)->Result<Self> {
        p.validate()?;let active=!p.is_identity()&&coverage!=MaskCoverage::Empty;let early=p.early();
        let references=if !active {SurfacePlan::references(w,h,MaskCoverage::Empty)?} else if p.glow[0]==0. {SurfacePlan::new(w,h,&p.surface,coverage)?} else if !early.is_identity() {SurfacePlan::new(w,h,&early,coverage)?} else {SurfacePlan::references(w,h,coverage)?};
        let mut out=Self {keys:references.allocation_keys(),references,luma:None,current:None,rows:None,dominant:None};
        if active&&p.glow[0]>0. {let key=TextureKey {width:w,height:h,format:wgpu::TextureFormat::Rgba8Uint};out.luma=Some(out.keys.len());out.keys.push(key);if !early.is_identity() {out.current=Some(out.keys.len());out.keys.push(key);}
            out.rows=Some(out.keys.len());out.keys.push(TextureKey {width:2,height:12,format:wgpu::TextureFormat::Rgba32Float});out.dominant=Some(out.keys.len());out.keys.push(TextureKey {width:2,height:1,format:wgpu::TextureFormat::Rgba32Float});
        }Ok(out)
    }
    pub fn is_identity(&self)->bool {self.keys.is_empty()}
    pub fn temporary_bytes(&self)->u64 {self.keys.iter().map(|k|u64::from(k.width)*u64::from(k.height)*if k.format==wgpu::TextureFormat::Rgba32Float {16} else {4}).sum()}
    pub fn asset_bytes(&self)->u64 {self.references.asset_bytes()}
    /// Local references/luma dependency only. Dominant colour is a GLOBAL 12x12
    /// prepass; applying this plan independently per ROI would change the image.
    pub fn source_halo(&self)->u32 {self.references.images.iter().map(|i|i.halo).max().unwrap_or(0)}
    pub fn requires_global_reduction(&self)->bool {self.dominant.is_some()}
}
pub struct GlowResources<'a> {pub images:Vec<&'a wgpu::Texture>,pub high_lut:Option<(&'a wgpu::Buffer,u64)>}
impl<'a> GlowResources<'a> {
    pub(super) fn references(&self,p:&GlowPlan)->SurfaceReferenceResources<'a> {SurfaceReferenceResources {images:std::array::from_fn(|i|self.images[p.references.allocation_slot(p.references.images[i].id)])}}
    pub fn validate(&self,p:&GlowPlan)->Result<()> {
        ensure!(self.images.len()==p.keys.len(),"S3 glow physical texture count mismatch");
        for (image,key) in self.images.iter().zip(&p.keys) {ensure!((image.width(),image.height(),image.format())==(key.width,key.height,key.format)&&image.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING),"S3 glow caller resource format/extent/usage mismatch");}
        for a in 0..self.images.len() {for b in a+1..self.images.len() {ensure!(self.images[a]!=self.images[b],"S3 glow physical resources alias");}}
        if p.asset_bytes()>0 {let (table,revision)=self.high_lut.ok_or_else(||anyhow::anyhow!("S3 glow early surface requires explicit high-frequency LUT"))?;ensure!(revision>0&&table.size()==p.asset_bytes()&&table.usage().contains(wgpu::BufferUsages::STORAGE),"S3 glow invalid high-frequency LUT");}
        if !p.is_identity() {self.references(p).validate(&p.references)?;}Ok(())
    }
    pub(super) fn current<'b>(&'b self,p:&GlowPlan)->&'a wgpu::Texture {self.images[p.current.unwrap_or(p.references.allocation_slot(SurfaceImage::Source))]}
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn plans_budget_real_resources_and_global_dependency() {let p=GlowParams {glow:[100.,0.,0.,0.],..Default::default()};let plan=GlowPlan::new(127,67,&p,MaskCoverage::Present).unwrap();assert_eq!(plan.temporary_bytes(),127*67*28+416);assert_eq!(plan.asset_bytes(),0);assert!(plan.requires_global_reduction());assert_eq!(plan.source_halo(),28);assert!(GlowPlan::new(127,67,&p,MaskCoverage::Empty).unwrap().is_identity());}
}
