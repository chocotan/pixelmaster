use super::*;
use anyhow::Result;
const W:u32=64;
const H:u32=32;

#[test]
fn output_packing_keeps_sdr_once_and_hdr_rendition_isolated() -> Result<()> {
    let p=AdjustParams {hdr_enabled:true,hdr_max_ev:3.,exposure:0.5,sdr_brightness:30.,
        sdr_contrast:25.,sdr_clarity:21.,..Default::default()};
    let source=wgpu_params::GpuSourceInfo {width:W,height:H,encoding:crate::SourceEncoding::GammaSrgb,
        as_shot_wb:None,exposure_bias:0.};
    let sdr=wgpu_params::pack_with_geometry(&p,source,W,H,false)?;
    let hdr=wgpu_params::pack_with_geometry_for_output(&p,source,W,H,false,
        pm_gpu_engine::export::ExportFormat::HdrRgba32Float)?;
    assert_eq!(sdr.tone.basic[0],0.8);assert_eq!(sdr.tone.basic[1],25.);assert_eq!(sdr.tone.detail[1],21.);
    assert_eq!(hdr.tone.basic[0],0.5);assert_eq!(hdr.tone.basic[1],0.);assert_eq!(hdr.tone.detail[1],0.);
    Ok(())
}
