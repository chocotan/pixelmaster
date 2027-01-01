//! Bounded F32 source backing; full-resolution pixels stay in the owned reader.
use super::*;
use crate::export::{SourceReader, SourceWindow};
use anyhow::{anyhow, Context};
use pm_render_contract::ElementType;
use std::sync::Mutex;

pub type SharedSourceReader = Arc<Mutex<Box<dyn SourceReader + Send>>>;

impl SourcePyramid {
    pub fn from_f32_reader(reader: SharedSourceReader, identity: (u64, u64)) -> Result<Self> {
        let timing = pm_render_contract::raw_timing::RawTimer::start(pm_render_contract::raw_timing::RawPhase::SourceBuild);
        let descriptor = reader.lock().map_err(|_| anyhow!("source reader poisoned"))?.descriptor();
        descriptor.validate()?;
        ensure!(descriptor.element_type == ElementType::F32 && descriptor.encoding == SourceEncoding::LinearSrgb,
            "RAW publication requires native linear RGBA F32 reader");
        ensure!(identity.0 > 0 && identity.1 > 0, "invalid parent source identity");
        let mut source = Self {
            host: Arc::from([]), width: descriptor.extent.width, height: descriptor.extent.height,
            encoding: descriptor.encoding, identity, mips: Vec::new(),
            reader: Some((reader, descriptor)), generation: NEXT_SOURCE.fetch_add(1, Ordering::Relaxed),
            linear_mips: Vec::new(), alpha_wide: false, raw_host: None, lazy_blend: None,
            cached_tone_stats: Arc::new(std::sync::Mutex::new(None)),
            cached_alpha_wide: Arc::new(OnceLock::new()),
            cached_reduced_sources: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        let (mut w, mut h, mut level) = (source.width, source.height, 0);
        while w.max(h) > MAX_PROXY_DIMENSION { w=w.div_ceil(2); h=h.div_ceil(2); level+=1; }
        let (mut pixels, alpha_wide) = source.read_level(level)?;
        source.alpha_wide = alpha_wide;
        loop {
            let bytes: Vec<u8> = pixels.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            source.linear_mips.push(SourceUpload { bytes: bytes.into(), width:w, height:h, mip:level,
                encoding:SourceEncoding::LinearSrgb, format:wgpu::TextureFormat::Rgba32Float });
            if w == 1 && h == 1 { break; }
            (pixels,w,h)=downsample(&pixels,w,h); level+=1;
        }
        timing.finish(true);
        Ok(source)
    }
    pub(crate) fn from_lazy_blended(
        reader: SharedSourceReader,
        identity: (u64, u64),
        proxy: Arc<crate::raw_publication::LazyBlendProxy>,
    ) -> Result<Self> {
        let timing = pm_render_contract::raw_timing::RawTimer::start(pm_render_contract::raw_timing::RawPhase::SourceBuild);
        let descriptor = reader.lock().map_err(|_| anyhow!("source reader poisoned"))?.descriptor();
        descriptor.validate()?;
        ensure!(descriptor.element_type == ElementType::F32 && descriptor.encoding == SourceEncoding::LinearSrgb,
            "RAW publication requires native linear RGBA F32 reader");
        ensure!(identity.0 > 0 && identity.1 > 0, "invalid parent source identity");
        let alpha_wide = proxy.alpha_wide();
        let source = Self {
            host: Arc::from([]), width: descriptor.extent.width, height: descriptor.extent.height,
            encoding: descriptor.encoding, identity, mips: Vec::new(),
            reader: Some((reader, descriptor)), generation: NEXT_SOURCE.fetch_add(1, Ordering::Relaxed),
            linear_mips: Vec::new(), alpha_wide, raw_host: None, lazy_blend: Some(proxy),
            cached_tone_stats: Arc::new(std::sync::Mutex::new(None)),
            cached_alpha_wide: Arc::new(OnceLock::new()),
            cached_reduced_sources: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        timing.finish(true);
        Ok(source)
    }
    pub fn content_identity(&self) -> (u64,u64,u64) { (self.identity.0,self.identity.1,self.generation) }
    pub fn is_f32(&self) -> bool { self.reader.is_some() }
    pub(crate) fn alpha_is_wide(&self) -> bool {
        self.alpha_wide
            || *self.cached_alpha_wide.get_or_init(|| {
                self.host.chunks_exact(8).any(|p| u16::from_le_bytes([p[6], p[7]]) != 0x3c00)
            })
    }
    pub(crate) fn reader_backing(&self) -> Option<SharedSourceReader> { self.reader.as_ref().map(|r|r.0.clone()) }
    pub fn try_pixel(&self, x:u32, y:u32) -> Result<[f32;4]> {
        ensure!(x < self.width && y < self.height, "source pixel outside extent");
        if let Some((reader, descriptor)) = &self.reader {
            let mut reader=reader.lock().map_err(|_|anyhow!("source reader poisoned"))?;
            ensure!(reader.descriptor()==*descriptor,"source reader descriptor changed");
            let mut bytes=[0;16];
            reader.read_window(SourceWindow{origin:[x,y],extent:RenderExtent{width:1,height:1}}, &mut bytes)?;
            ensure!(reader.descriptor()==*descriptor,"source reader descriptor changed");
            let pixel=std::array::from_fn(|c|f32::from_le_bytes(bytes[c*4..c*4+4].try_into().unwrap()));
            ensure!(pixel.iter().all(|v|v.is_finite()),"nonfinite F32 source");
            Ok(pixel)
        } else { Ok(self.pixel(x,y)) }
    }
    pub(crate) fn reader_level(&self, level:u32) -> Result<SourceUpload> {
        if let Some(mip)=self.linear_mips.iter().find(|m|m.mip==level) { return Ok(mip.clone()); }
        if let Some(proxy) = &self.lazy_blend {
            if let Some(upload) = proxy.blend_mip(level) {
                return Ok(upload);
            }
        }
        ensure!(self.is_f32(), "source mip exceeds bounded GPU proxy; use a source window");
        let (pixels,_) = self.read_level(level)?;
        let width=self.width.div_ceil(1<<level); let height=self.height.div_ceil(1<<level);
        Ok(SourceUpload { bytes:pixels.iter().flatten().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>().into(),
            width,height,mip:level,encoding:SourceEncoding::LinearSrgb,format:wgpu::TextureFormat::Rgba32Float })
    }
    fn read_level(&self, level:u32) -> Result<(Vec<[f32;4]>,bool)> {
        let (shared, descriptor)=self.reader.as_ref().context("F32 source reader missing")?;
        let (w,h)=(self.width.div_ceil(1<<level),self.height.div_ceil(1<<level));
        // Reject before any full-source allocation; full resolution stays on disk.
        ensure!(u64::from(w)*u64::from(h)<=u64::from(MAX_PROXY_DIMENSION).pow(2),
            "F32 upload exceeds bounded source proxy; use a smaller preview or a source window");
        let mut output=Vec::new(); output.try_reserve_exact(w as usize*h as usize)?;
        let mut reducer=Rows::new(level);
        let mut reader=shared.lock().map_err(|_|anyhow!("source reader poisoned"))?;
        let mut bytes=Vec::new(); bytes.try_reserve_exact(self.width as usize*16)?; bytes.resize(self.width as usize*16,0);
        let mut alpha=false;
        for y in 0..self.height {
            ensure!(reader.descriptor()==*descriptor,"source reader descriptor changed");
            reader.read_window(SourceWindow{origin:[0,y],extent:RenderExtent{width:self.width,height:1}}, &mut bytes)?;
            let mut row=Vec::new(); row.try_reserve_exact(self.width as usize)?;
            for p in bytes.chunks_exact(16) {
                let p:[f32;4]=std::array::from_fn(|c|f32::from_le_bytes(p[c*4..c*4+4].try_into().unwrap()));
                ensure!(p.iter().all(|v|v.is_finite()),"nonfinite F32 source");
                alpha |= p[3] != 1.; row.push(p);
            }
            reducer.push(row,&mut output)?;
        }
        ensure!(reader.descriptor()==*descriptor,"source reader descriptor changed");
        reducer.finish(&mut output)?;
        ensure!(output.len()==w as usize*h as usize,"incomplete bounded source mip");
        Ok((output,alpha))
    }
    pub(crate) fn tone_statistics(&self) -> Result<[f32;3]> {
        if let Some(cached) = *self.cached_tone_stats.lock().unwrap_or_else(|p| p.into_inner()) {
            return Ok(cached);
        }
        let stats = if let Some(proxy) = &self.lazy_blend {
            proxy.tone_statistics()?
        } else if self.is_f32() {
            crate::source_statistics::source_tone_statistics_reader(self.width,self.height,|x,y|self.try_pixel(x,y))?
        } else {
            crate::source_statistics::source_tone_statistics(self.width,self.height,&self.host,self.encoding)?
        };
        *self.cached_tone_stats.lock().unwrap_or_else(|p| p.into_inner()) = Some(stats);
        Ok(stats)
    }
}

/// Stream one mip level at a time, retaining only the unpaired row at each level.
/// Odd extents repeat their last column and row, just as in `downsample`.
pub(in crate::passes) struct Rows {
    pending: Option<Vec<[f32; 4]>>,
    child: Option<Box<Rows>>,
}

impl Rows {
    pub(in crate::passes) fn new(level: u32) -> Self {
        Self {
            pending: None,
            child: (level > 0).then(|| Box::new(Self::new(level - 1))),
        }
    }

    pub(in crate::passes) fn push(
        &mut self,
        row: Vec<[f32; 4]>,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<()> {
        let Some(child) = &mut self.child else {
            out.extend(row);
            return Ok(());
        };
        if let Some(top) = self.pending.take() {
            child.push(Self::pair(&top, &row)?, out)
        } else {
            self.pending = Some(row);
            Ok(())
        }
    }

    fn pair(top: &[[f32; 4]], bottom: &[[f32; 4]]) -> Result<Vec<[f32; 4]>> {
        let mut row = Vec::new();
        row.try_reserve_exact(top.len().div_ceil(2))?;
        for x in (0..top.len()).step_by(2) {
            let next = (x + 1).min(top.len() - 1);
            row.push(average([top[x], top[next], bottom[x], bottom[next]]));
        }
        Ok(row)
    }

    pub(in crate::passes) fn finish(&mut self, out: &mut Vec<[f32; 4]>) -> Result<()> {
        if let Some(child) = &mut self.child {
            if let Some(top) = self.pending.take() {
                child.push(Self::pair(&top, &top)?, out)?;
            }
            child.finish(out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "s0_source_reader_raw_timing_tests.rs"]
mod raw_timing_tests;
#[cfg(test)] mod tests {
    use super::*;
    use crate::export::SourceDescriptor;
    struct Pixels {values:Vec<f32>,d:SourceDescriptor}
    impl SourceReader for Pixels {
        fn descriptor(&self)->SourceDescriptor {self.d}
        fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
            ensure!(out.len()==w.byte_len(self.d)?,"test window");
            let row=w.extent.width as usize*16;
            for(y,dest)in out.chunks_exact_mut(row).enumerate(){let q=((w.origin[1]as usize+y)*self.d.extent.width as usize+w.origin[0]as usize)*4;
                dest.copy_from_slice(bytemuck::cast_slice(&self.values[q..q+row/4]));}Ok(())
        }
    }
    fn reader(values:Vec<f32>)->SharedSourceReader {
        Arc::new(Mutex::new(Box::new(Pixels{values,d:SourceDescriptor{extent:RenderExtent{width:5,height:3},identity:(71,9),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32}})))
    }
    #[test] fn f32_source_keeps_original_precision_and_native_odd_mips() ->Result<()> {
        let pixels:Vec<[f32;4]>=(0..15).map(|i|[i as f32+0.1234567,70000.,0.031234567,i as f32/16.]).collect();
        let source=SourcePyramid::from_f32_reader(reader(pixels.iter().flatten().copied().collect()),(2,1))?;
        assert!(source.host.is_empty());assert_eq!(source.try_pixel(4,2)?,pixels[14]);
        let mut expected=pixels;let(mut w,mut h)=(5,3);
        for level in 0..4 {let upload=source.reader_level(level)?;
            assert_eq!((upload.width,upload.height,upload.format),(w,h,wgpu::TextureFormat::Rgba32Float));
            assert_eq!(&*upload.bytes,bytemuck::cast_slice::<[f32;4],u8>(&expected));
            (expected,w,h)=downsample(&expected,w,h);
        }
        assert!(source.alpha_is_wide());Ok(())
    }
    #[test] fn nonfinite_f32_reader_is_rejected_without_a_source() {
        let mut values=vec![1.;5*3*4];values[9]=f32::NAN;
        assert!(SourcePyramid::from_f32_reader(reader(values),(2,1)).is_err());
    }
}
