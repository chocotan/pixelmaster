use anyhow::{bail, ensure, Result};
use pm_render_contract::{AiTransaction,BayerMetadata,ReadOnlyMapping};
#[cfg(feature="halide-aot")]
use std::ffi::{c_char,c_void,CStr};

pub struct BayerCache {
    #[cfg_attr(not(feature = "halide-aot"), allow(dead_code))]
    pub metadata:BayerMetadata,
    pub tiles:Vec<[u32;2]>,
    pub mapping:ReadOnlyMapping,
    revision:Option<u64>,
    next:usize,
    #[cfg(feature="halide-aot")]
    handle:*mut c_void,
}
#[cfg(feature="halide-aot")]
unsafe impl Send for BayerCache {}
#[cfg(feature="halide-aot")]
extern "C" {
    fn pm_denoise_create(bytes:*const u8,len:usize,w:u32,h:u32,calibration:*const f32,pattern:*const u32,pw:u32,ph:u32,handle:*mut *mut c_void,error:*mut c_char,cap:usize)->i32;
    fn pm_denoise_destroy(handle:*mut c_void);
    fn pm_denoise_discard(handle:*mut c_void);
    fn pm_denoise_prepare_host(handle:*mut c_void,x:i32,y:i32,first:i32,output:*mut f32,error:*mut c_char,cap:usize)->i32;
    fn pm_denoise_finish_host(handle:*mut c_void,prediction:*const f32,tile:*const i32,crop:*const u32,flip:u32,output:*mut f32,error:*mut c_char,cap:usize)->i32;
    fn pm_denoise_publish(handle:*mut c_void,source:*mut c_void,error:*mut c_char,cap:usize)->i32;
}
#[cfg(feature="halide-aot")]
fn check(status:i32,error:&[c_char;512])->Result<()> {
    if status!=0 { bail!("{}",unsafe{CStr::from_ptr(error.as_ptr())}.to_string_lossy()); } Ok(())
}
impl BayerCache {
    pub fn build(mapping:ReadOnlyMapping,metadata:BayerMetadata)->Result<Self> {
        let d=mapping.descriptor(); metadata.validate(d)?;
        #[cfg(not(feature="halide-aot"))] { let _=(mapping,metadata); bail!("Bayer denoise requires Halide AOT"); }
        #[cfg(feature="halide-aot")] {
            let mut calibration=vec![f32::from(metadata.red_offset[0]),f32::from(metadata.red_offset[1])];
            calibration.extend(metadata.cfa_channels.iter().flatten().map(|v| f32::from(*v)));
            calibration.push(metadata.black as f32);
            calibration.extend(metadata.channel_black.map(|v| v as f32)); calibration.push(metadata.white_level as f32);
            calibration.extend(metadata.daylight_wb); calibration.extend(metadata.rgb_cam.iter().flatten());
            let mut handle=std::ptr::null_mut(); let mut error=[0;512];
            check(unsafe{pm_denoise_create(mapping.as_slice().as_ptr(),mapping.as_slice().len(),d.width,d.height,calibration.as_ptr(),metadata.black_pattern.as_ptr(),metadata.black_pattern_width,metadata.black_pattern_height,&mut handle,error.as_mut_ptr(),error.len())},&error)?;
            Ok(Self{tiles:metadata.tiles(d.width,d.height),metadata,mapping,revision:None,next:0,handle})
        }
    }
    fn index(&self,t:&AiTransaction)->Result<usize> {
        let i=usize::try_from(t.transform.identity-1)?;
        let [x,y]=*self.tiles.get(i).ok_or_else(||anyhow::anyhow!("Bayer tile index exceeds grid"))?;
        let d=self.mapping.descriptor();
        ensure!(t.transform.output_width==d.width && t.transform.output_height==d.height
            && t.transform.source_from_output==[1.0,0.0,(x*2) as f32,0.0,1.0,(y*2) as f32],"Bayer tile transform differs from canonical grid");
        Ok(i)
    }
    pub fn discard(&mut self) {
        self.revision=None; self.next=0;
        #[cfg(feature="halide-aot")] unsafe{pm_denoise_discard(self.handle)};
    }
    pub fn prepare(&mut self,t:&AiTransaction)->Result<Vec<f32>> {
        let i=self.index(t)?;
        if self.revision!=Some(t.ai_revision) { ensure!(i==0,"denoise job must start at tile zero"); self.discard(); self.revision=Some(t.ai_revision); }
        ensure!(i==self.next,"denoise tiles must be prepared and accumulated in grid order");
        #[cfg(not(feature="halide-aot"))] bail!("Bayer denoise requires Halide AOT");
        #[cfg(feature="halide-aot")] { let [x,y]=self.tiles[i]; let mut values=vec![0.0;4*512*512]; let mut error=[0;512];
            check(unsafe{pm_denoise_prepare_host(self.handle,x as i32,y as i32,i32::from(i==0),values.as_mut_ptr(),error.as_mut_ptr(),error.len())},&error)?; Ok(values) }
    }
    pub fn finish(&mut self,t:&AiTransaction,prediction:&[f32])->Result<Vec<f32>> {
        let i=self.index(t)?; ensure!(self.revision==Some(t.ai_revision) && self.next==i,"stale Bayer tile output");
        ensure!(prediction.len()==3*1024*1024,"RawNIND output must be [1,3,1024,1024]");
        #[cfg(not(feature="halide-aot"))] bail!("Bayer denoise requires Halide AOT");
        #[cfg(feature="halide-aot")] { let [x,y]=self.tiles[i]; let last=self.tiles.last().unwrap();
            let tile=[x as i32,y as i32,i32::from(x>0),i32::from(x<last[0]),i32::from(y>0),i32::from(y<last[1]),i32::from(i+1==self.tiles.len())];
            let mut values=vec![0.0;prediction.len()]; let mut error=[0;512];
            check(unsafe{pm_denoise_finish_host(self.handle,prediction.as_ptr(),tile.as_ptr(),self.metadata.crop.as_ptr(),u32::from(self.metadata.orientation),values.as_mut_ptr(),error.as_mut_ptr(),error.len())},&error)?;
            self.next+=1; Ok(values) }
    }
    #[cfg(feature="halide-aot")]
    pub fn publish_if_complete(&mut self,source:*mut c_void)->Result<()> {
        if self.next==self.tiles.len() { let mut error=[0;512]; check(unsafe{pm_denoise_publish(self.handle,source,error.as_mut_ptr(),error.len())},&error)?; self.revision=None; self.next=0; } Ok(())
    }
}
#[cfg(feature="halide-aot")]
impl Drop for BayerCache { fn drop(&mut self) { unsafe{pm_denoise_destroy(self.handle)}; } }
