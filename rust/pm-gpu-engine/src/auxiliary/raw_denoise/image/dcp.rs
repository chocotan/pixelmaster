use super::super::{finite,RawDenoisePass,RawJobKey,RawResources};
use crate::raw_publication::dcp::DcpPass;
use anyhow::{ensure,Result};
impl RawDenoisePass {
    /// Retained cleaned is pre-DCP F32 linear sRGB, after Halide-equivalent WB/camera
    /// development. Apply the profile exactly once before blending with profiled original.
    pub fn blend_profiled_cleaned<'a>(
        &self,device:&wgpu::Device,queue:&wgpu::Queue,r:&'a mut RawResources,
        key:RawJobKey,cleaned:&[f32],original:&[f32],amount:f32,profile:Option<&DcpPass>,
    )->Result<&'a wgpu::Buffer> {
        r.check_key(key)?;
        finite(cleaned,(r.prepared.plan.cleaned_bytes/4)as usize,"retained pre-DCP cleaned F32")?;
        finite(original,(r.prepared.plan.base_bytes/4)as usize,"profiled original F32")?;
        ensure!(amount.is_finite()&&(0.0..=1.0).contains(&amount),"invalid profiled RAW amount");
        queue.write_buffer(&r.cleaned,0,bytemuck::cast_slice(cleaned));
        r.developed=true;
        if let Some(profile)=profile {
            pm_render_contract::raw_timing::measure(pm_render_contract::raw_timing::RawPhase::DcpEncode, ||
                profile.apply(device,queue,r.cleaned(key)?,u32::try_from(cleaned.len()/4)?))?;
        }
        self.blend(device,queue,r,key,original,amount)
    }
}
