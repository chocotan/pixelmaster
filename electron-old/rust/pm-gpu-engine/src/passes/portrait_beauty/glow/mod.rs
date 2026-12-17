//! Surface→water-glow→deoil in native byte order; not the complete S3 factory.
mod plan;mod pass;mod node;
pub use plan::{GlowPlan,GlowResources};
pub use pass::GlowPass;
pub use node::GlowNode;
use super::{BeautyInputs,moisture::SourcePrecision};
use crate::uniforms::beauty::{BeautyParams,surface::SurfaceParams};
use anyhow::{ensure,Result};
#[repr(C,align(16))]
#[derive(Clone,Copy,Debug)]
pub struct GlowParams {pub surface:SurfaceParams,pub glow:[f32;4]}
unsafe impl bytemuck::Zeroable for GlowParams {}
unsafe impl bytemuck::Pod for GlowParams {}
impl Default for GlowParams {fn default()->Self {Self {surface:SurfaceParams::default(),glow:[0.;4]}}}
impl GlowParams {
    pub fn validate(&self)->Result<()> {self.surface.validate()?;ensure!(self.glow[0].is_finite()&&(0. ..=100.).contains(&self.glow[0])&&self.glow[1..].iter().all(|v|*v==0.),"S3 glow control/reserved fields invalid");Ok(())}
    pub fn is_identity(&self)->bool {self.glow[0]==0.&&self.surface.is_identity()}
    pub(super) fn early(&self)->SurfaceParams {let mut p=self.surface;p.effects[3]=0.;p}
}
impl TryFrom<&BeautyParams> for GlowParams {
    type Error=anyhow::Error;
    fn try_from(p:&BeautyParams)->Result<Self> {p.validate()?;ensure!([p.face_hl[0],p.body_hl[0],p.repair[0],p.repair[1],p.repair[3],p.unify[0],p.unify[1],p.unify[2],p.moisturize[0],p.moisturize[1]].iter().all(|v|*v==0.),"S3 glow group consumes only skin_smooth/keep_texture/stereoscopic/skin_glow/deoil; other active operators need the ordered S3 factory");let out=Self {surface:SurfaceParams {effects:[p.smooth[0],p.smooth[1],p.smooth[2],p.repair[2]]},glow:[p.smooth[3],0.,0.,0.]};out.validate()?;Ok(out)}
}
#[derive(Clone,Copy)]
pub struct GlowInputs<'a> {pub beauty:BeautyInputs<'a>,pub source_precision:SourcePrecision}
