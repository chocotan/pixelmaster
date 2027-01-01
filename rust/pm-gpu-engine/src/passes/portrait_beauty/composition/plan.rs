use super::*;
use super::super::hlf_math::FaceHlfPlan;
use super::stages::{Operation, TextureRef};
use crate::texture_pool::TextureKey;
use anyhow::{ensure,Result};
#[derive(Clone,Debug)]
pub struct ImageLifetime {
    pub name: &'static str,
    pub key: TextureKey,
    pub first_dispatch: usize,
    pub last_dispatch: usize,
    pub physical_slot: usize,
}
#[derive(Clone,Debug)]
pub struct InternalStage {
    pub name: &'static str,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}
#[derive(Clone,Debug)]
pub struct CompositionPlan {
    pub size: [u32;2],
    pub canvas: [u32;2],
    pub skin_planes: Vec<pm_render_contract::SkinPlane>,
    pub skin_revision: u64,
    pub stages: Vec<InternalStage>,
    pub images: Vec<ImageLifetime>,
    pub allocation_keys: Vec<TextureKey>,
    pub moisture: super::super::moisture::MoisturePlan,
    pub(super) operations: Vec<Operation>,
    pub(super) params: BeautyParams,
    pub(super) face_hlf: FaceHlfPlan,
    pub(super) refs: [usize;8],
    pub(super) final_byte: usize,
    pub(super) uniform_bytes: u64,
    pub(super) high_lut: bool,
}
impl CompositionPlan {
    pub fn new(width:u32,height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage)->Result<Self> {
        Self::build(width,height,width,height,p,coverage,false,FaceHlfPlan::LegacyFullFrame)
    }
    pub fn new_for_canvas(width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage)->Result<Self> {
        Self::build(width,height,canvas_width,canvas_height,p,coverage,false,FaceHlfPlan::LegacyFullFrame)
    }
    pub fn new_for_canvas_with_hlf(width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage,face_hlf:FaceHlfPlan)->Result<Self> {
        Self::build(width,height,canvas_width,canvas_height,p,coverage,false,face_hlf)
    }
    /// Core retains all reference levels so later slider branches never rebuild the pyramid.
    pub fn with_cached_references(width:u32,height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage)->Result<Self> {
        Self::build(width,height,width,height,p,coverage,true,FaceHlfPlan::LegacyFullFrame)
    }
    pub fn with_cached_references_for_canvas(width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage)->Result<Self> {
        Self::build(width,height,canvas_width,canvas_height,p,coverage,true,FaceHlfPlan::LegacyFullFrame)
    }
    pub fn with_cached_references_for_canvas_hlf(width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage,face_hlf:FaceHlfPlan)->Result<Self> {
        Self::build(width,height,canvas_width,canvas_height,p,coverage,true,face_hlf)
    }
    fn build(width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,coverage:super::super::resource_plan::MaskCoverage,force_references:bool,face_hlf:FaceHlfPlan)->Result<Self> {
        Self::with_skin_texture(width,height,canvas_width,canvas_height,p,coverage,force_references,face_hlf,[0;2],None,&[None;pm_render_contract::semantics::PERSON_SLOTS],None)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn with_skin_texture(
        width:u32,height:u32,canvas_width:u32,canvas_height:u32,p:&BeautyParams,
        coverage:super::super::resource_plan::MaskCoverage,force_references:bool,face_hlf:FaceHlfPlan,
        origin:[u32;2],bank:Option<&pm_render_contract::SkinTextureBank>,
        overrides:&pm_render_contract::SkinTextureOverrides,crop_affine:Option<[f32;6]>,
    )->Result<Self> {
        p.validate()?;
        ensure!(p.face_hl[3]==0. && p.body_hl[3]==0. && p.unify[3]==0. && p.moisturize[2..]==[0.,0.],"S3 composition reserved control lanes must be zero");
        ensure!(width>0 && height>0 && canvas_width>0 && canvas_height>0,"S3 composition empty canvas");
        let amount=super::super::moisture::MoistureParams {face_amount:p.moisturize[0].max(0.),body_amount:p.moisturize[1].max(0.),reserved:[0.;2]};
        let domain=skin_texture::SkinTextureDomain {canvas:[canvas_width,canvas_height],origin,extent:[width,height],crop_affine};
        let skin=skin_texture::resolve(domain,p,bank,overrides)?;
        let mut other=skin_texture::without_skin(*p);
        // A computed empty atlas is authoritative. Falling back to raw
        // parser bytes here revives background noise and off-window owners.
        let empty_moisture = amount.body_amount > 0.01 && matches!(
            &face_hlf, FaceHlfPlan::PerFaceRoi { regions, body_planned: true, .. } if regions.is_empty()
        );
        if empty_moisture {
            other.moisturize[..2].fill(0.);
        }
        let empty_hlf=is_hlf_only_params(&other) && !hlf_has_work(&other,&face_hlf);
        let active=!skin.is_empty() || (coverage!=super::super::resource_plan::MaskCoverage::Empty && native_enabled(&other) && !empty_hlf);
        let moisture=super::super::moisture::MoisturePlan::for_canvas(
            [width,height], [canvas_width,canvas_height], origin, crop_affine, &amount,
            if active && !empty_moisture {coverage} else {super::super::resource_plan::MaskCoverage::Empty},
        )?;
        let mut out=Self {size:[width,height],canvas:[canvas_width,canvas_height],stages:vec![],images:vec![],allocation_keys:vec![],moisture,operations:vec![],params:*p,face_hlf,refs:[0;8],final_byte:0,uniform_bytes:0,high_lut:false,skin_planes:vec![],skin_revision:0};
        if !active {return Ok(out);}
        ensure!(width.max(height)<=16384 && u64::from(width)*u64::from(height)<=100_000_000,"S3 composition exceeds full-source envelope");
        super::stages::build(&mut out,force_references,&skin)?;
        out.alias();
        Ok(out)
    }
    /// Immutable production DAG metadata; bounded executors must consume this topology.
    pub fn operations(&self)->&[Operation] {&self.operations}
    pub fn params(&self)->&BeautyParams {&self.params}
    pub fn halo(&self)->u32 {super::super::blur::hlf_halo_for_plan(self.canvas[0],self.canvas[1],&self.params,&self.face_hlf)}
    /// The top plane also carries the facial outline and fine organ exclusions.
    fn face_guard_planes(&self) -> u32 {
        match &self.face_hlf {
            FaceHlfPlan::PerFaceRoi { regions, body_planned, .. } if !regions.is_empty() => 1 + u32::from(*body_planned),
            _ => 0,
        }
    }
    pub(crate) fn unification_guard_planes(&self) -> u32 {
        if self.params.unify[0] > 0. { self.face_guard_planes() } else { 0 }
    }
    pub(crate) fn uses_moisture_guard(&self) -> bool {
        let planes = self.face_guard_planes();
        !self.moisture.is_identity() && ((self.params.moisturize[0] > 0.01 && planes > 0)
            || (self.params.moisturize[1] > 0.01 && planes == 2))
    }
    pub fn uses_hlf_mask(&self)->bool {self.uses_moisture_guard() || self.unification_guard_planes() > 0 || self.operations.iter().any(|o|matches!(o,Operation::Compute(c) if c.textures.iter().any(|(_,r)|matches!(r,TextureRef::HlfMask))))}
    pub fn is_hlf_only(&self)->bool {self.skin_planes.is_empty() && is_hlf_only_params(&skin_texture::without_skin(self.params))}
    pub fn needs_hlf_lut(&self)->bool {self.operations.iter().any(|o|matches!(o,Operation::Compute(c) if c.table))}
    pub fn references(&self)->[usize;8] {self.refs}
    pub fn is_identity(&self)->bool {self.stages.is_empty()}
    pub fn requires_full_canvas(&self)->bool {!self.is_identity()}
    pub fn requires_global_reduction(&self)->bool {self.operations.iter().any(|o|matches!(o,Operation::Compute(c) if matches!(c.entry,"dominant_rows"|"mean_rows")))}
    pub fn temporary_bytes(&self)->u64 {
        self.allocation_keys.iter().map(|k| {
            let bpp=match k.format {
                wgpu::TextureFormat::Rgba32Float|wgpu::TextureFormat::Rgba32Uint=>16u64,
                wgpu::TextureFormat::Rgba16Float=>8u64,
                _=>4u64,
            };
            u64::from(k.width)*u64::from(k.height)*bpp
        }).sum::<u64>()+self.moisture.temporary_bytes()
    }
    pub fn uniform_bytes(&self)->u64 {self.uniform_bytes}
    pub fn asset_bytes(&self)->u64 {if self.is_identity() {return 0;} self.skin_planes.iter().map(skin_texture::upload_bytes).sum::<u64>()+(if self.high_lut {65536} else {0})+self.moisture.asset_bytes()+if self.needs_hlf_lut() {super::super::hlf_math::LUT_BYTES} else {0}}
    pub fn reserved_bytes(&self)->u64 {self.temporary_bytes()+self.uniform_bytes()+self.asset_bytes()}
    pub fn final_byte_image(&self)->Option<usize> {(!self.is_identity()).then_some(self.final_byte)}
    pub fn dispatch_count(&self)->usize {self.stages.len()}
    pub(super) fn image(&mut self,name:&'static str,format:wgpu::TextureFormat,size:[u32;2])->usize {
        let id=self.images.len();self.images.push(ImageLifetime {name,key:TextureKey {width:size[0],height:size[1],format},first_dispatch:usize::MAX,last_dispatch:0,physical_slot:0});id
    }
    pub(super) fn byte(&mut self,name:&'static str)->usize {self.image(name,wgpu::TextureFormat::Rgba8Uint,self.size)}
    pub(super) fn record(&mut self,name:&'static str,reads:&[usize],writes:&[usize]) {
        let index=self.stages.len();
        for &id in reads.iter().chain(writes) {let image=&mut self.images[id];image.first_dispatch=image.first_dispatch.min(index);image.last_dispatch=index;}
        self.stages.push(InternalStage {name,reads:reads.to_vec(),writes:writes.to_vec()});
    }
    pub(super) fn compute(&mut self,module:&'static str,entry:&'static str,textures:Vec<(u32,TextureRef)>,uniform_binding:u32,uniform:Vec<u8>,table:bool,workgroups:[u32;2]) {
        let reads:Vec<_>=textures.iter().filter_map(|(_,r)|if let TextureRef::Image(i)=r {Some(*i)} else {None}).collect();
        let writes:Vec<_>=textures.iter().filter_map(|(_,r)|if let TextureRef::Write(i)=r {Some(*i)} else {None}).collect();
        self.record(entry,&reads,&writes);self.uniform_bytes+=uniform.len() as u64;
        self.operations.push(Operation::Compute(super::stages::Compute {module,entry,textures,uniform_binding,uniform,table,workgroups,data:vec![]}));
    }
    fn alias(&mut self) {
        let mut order:Vec<_>=(0..self.images.len()).filter(|i|self.images[*i].first_dispatch!=usize::MAX).collect();order.sort_by_key(|i|self.images[*i].first_dispatch);
        let mut ends=Vec::new();
        for id in order {
            let i=&mut self.images[id];
            let slot=self.allocation_keys.iter().enumerate().position(|(s,k)|*k==i.key && ends[s]<i.first_dispatch).unwrap_or_else(|| {self.allocation_keys.push(i.key);ends.push(0);self.allocation_keys.len()-1});
            i.physical_slot=slot;ends[slot]=i.last_dispatch;
        }
    }
}
