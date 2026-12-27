//! Parent replay writer; no RAW image-private IO is accessed or modified.
#[cfg(all(test,target_os="linux"))]
#[path="spool_cpu_tests.rs"]
mod cpu_tests;
#[cfg(all(test,target_os="linux"))]
#[path="../../tests/spool_race_safe/raw_publication.rs"]
mod race_tests;
use super::{quota::DiskReservation,*};
use std::sync::atomic::{AtomicBool,Ordering};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::io::{Read,Seek,SeekFrom,Write};
use crate::aux::raw_denoise::image::RawDiskLease;

pub(super) struct ParentSpool {
    backing:Option<crate::private_spool::Backing>,quota:Option<Arc<DiskReservation>>,descriptor:SourceDescriptor,
    next:u64,edge:u32,sealed:bool,modified:Option<std::time::SystemTime>,discarded:AtomicBool,
}
impl ParentSpool {
    pub fn new(quota:Arc<DiskReservation>,descriptor:SourceDescriptor,edge:u32)->Result<Self> {
        descriptor.validate()?;
        ensure!(descriptor.element_type==ElementType::F32 && edge>0 && edge<=1024,"parent spool requires bounded RGBA F32");
        let backing=crate::private_spool::Backing::create(quota.path())?;
        let result=Self{backing:Some(backing),quota:Some(quota),descriptor,next:0,edge,sealed:false,modified:None,discarded:AtomicBool::new(false)};
        #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))]
        result.quota.as_ref().unwrap().bind_name_lease(result.backing.as_ref().unwrap().name_lease())?;
        result.quota.as_ref().unwrap().bind_file(&result.backing.as_ref().unwrap().file)?;
        result.backing.as_ref().unwrap().file.set_len(descriptor.extent.pixels()*16)?;
        result.check()?;Ok(result)
    }
    fn owns_path(&self)->bool {
        self.backing.as_ref().is_some_and(|b|b.check().is_ok())
    }
    fn check(&self)->Result<()> {
        let valid=!self.discarded.load(Ordering::Acquire) && self.owns_path()
            && self.backing.as_ref().and_then(|b|b.file.metadata().ok()).is_some_and(|m|
                m.len()==self.descriptor.extent.pixels()*16 && (!self.sealed || m.modified().ok()==self.modified));
        if !valid {self.discarded.store(true,Ordering::Release);}
        ensure!(valid,"parent RAW spool discarded/identity/length changed");Ok(())
    }
    pub fn write(&mut self,w:SourceWindow,pixels:&[f32])->Result<()> {
        self.check()?;let e=self.descriptor.extent;
        let columns=u64::from(e.width.div_ceil(self.edge));
        let x=(self.next%columns)as u32*self.edge;let y=(self.next/columns)as u32*self.edge;
        ensure!(!self.sealed && y<e.height && w.origin==[x,y]
            && w.extent==RenderExtent{width:self.edge.min(e.width-x),height:self.edge.min(e.height-y)},"parent spool coverage skipped/overlapped");
        ensure!(pixels.len()*4==w.byte_len(self.descriptor)? && pixels.iter().all(|v|v.is_finite()),"invalid parent F32 payload");
        let bytes=bytemuck::cast_slice(pixels);
        // Full-width windows have no inter-row gaps; other windows keep their original stride.
        let row=if w.extent.width==e.width {bytes.len()}else{w.extent.width as usize*16};
        let file=&self.backing.as_ref().unwrap().file;
        for (dy,values) in bytes.chunks_exact(row).enumerate() {
            let offset=((u64::from(y)+dy as u64)*u64::from(e.width)+u64::from(x))*16;
            #[cfg(unix)]
            file.write_all_at(values,offset)?;
            #[cfg(not(unix))]
            {let mut file=file;file.seek(SeekFrom::Start(offset))?;file.write_all(values)?;}
        }
        self.next+=1;self.check()
    }
    pub fn seal(&mut self)->Result<()> {
        self.check()?;let e=self.descriptor.extent;
        ensure!(!self.sealed && self.next==u64::from(e.width.div_ceil(self.edge))*u64::from(e.height.div_ceil(self.edge)),"incomplete/already sealed parent spool");
        self.backing.as_ref().unwrap().file.sync_all()?;
        self.modified=Some(self.backing.as_ref().unwrap().file.metadata()?.modified()?);
        self.sealed=true;self.check()
    }
}
impl SourceReader for ParentSpool {
    fn descriptor(&self)->SourceDescriptor {self.descriptor}
    fn read_window(&mut self,w:SourceWindow,dest:&mut[u8])->Result<()> {
        self.check()?;ensure!(self.sealed && dest.len()==w.byte_len(self.descriptor)?,"invalid parent spool read");
        let row=if w.extent.width==self.descriptor.extent.width {dest.len()}else{w.extent.width as usize*16};
        let file=&self.backing.as_ref().unwrap().file;
        for (dy,out) in dest.chunks_exact_mut(row).enumerate() {
            let offset=((u64::from(w.origin[1])+dy as u64)*u64::from(self.descriptor.extent.width)+u64::from(w.origin[0]))*16;
            #[cfg(unix)]
            file.read_exact_at(out,offset)?;
            #[cfg(not(unix))]
            {let mut file=file;file.seek(SeekFrom::Start(offset))?;file.read_exact(out)?;}
        }
        self.check()
    }
}
impl Drop for ParentSpool {
    fn drop(&mut self) {
        if let Some(backing)=&self.backing {backing.cleanup();}
        drop(self.backing.take());drop(self.quota.take());
    }
}

pub(super) struct CleanedEvidence {
    pub candidate:Option<RawImageCandidate>,
    pub quota:Option<Arc<DiskReservation>>,
}
impl Drop for CleanedEvidence {
    fn drop(&mut self) {drop(self.candidate.take());drop(self.quota.take());}
}
pub(super) struct ReplayReader {
    pub replay:Option<RawImageReplay>,
    pub published:Option<crate::aux::raw_denoise::image::F32Spool>,
    pub quota:Option<Arc<DiskReservation>>,
    pub descriptor:SourceDescriptor,
    // Retain lineage and host accounting until the reader is dropped.
    pub _lineage:Arc<LineageEvidence>,
    pub _host:Option<budget::RawHostReservation>,
}
impl SourceReader for ReplayReader {
    fn descriptor(&self)->SourceDescriptor {self.descriptor}
    fn read_window(&mut self,w:SourceWindow,dest:&mut[u8])->Result<()> {
        if let Some(replay)=&mut self.replay {replay.pixels().read_window(w,dest)}
        else {self.published.as_mut().context("RAW reader not published")?.read_window(w,dest)}
    }
}
impl Drop for ReplayReader {
    fn drop(&mut self) {drop(self.replay.take());drop(self.published.take());drop(self.quota.take());}
}
pub(super) struct SharedReplay(pub Arc<Mutex<ReplayReader>>);
impl SourceReader for SharedReplay {
    fn descriptor(&self)->SourceDescriptor {self.0.lock().unwrap_or_else(|p|p.into_inner()).descriptor()}
    fn read_window(&mut self,w:SourceWindow,dest:&mut[u8])->Result<()> {
        self.0.lock().map_err(|_|anyhow!("RAW replay reader poisoned"))?.read_window(w,dest)
    }
}
pub(super) struct AmountReader {
    pub spool:ParentSpool,
    pub _lineage:Arc<LineageEvidence>,
    pub _host:budget::RawHostReservation,
}
impl SourceReader for AmountReader {
    fn descriptor(&self)->SourceDescriptor {self.spool.descriptor()}
    fn read_window(&mut self,w:SourceWindow,dest:&mut[u8])->Result<()> {self.spool.read_window(w,dest)}
}
