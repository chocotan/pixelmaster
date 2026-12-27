use super::Reservation;
use crate::export::{portrait_checkpoint::{CheckpointLedger,CheckpointMemory},moisture_consumer::VerifiedReader,
    SourceDescriptor,SourceReader,SourceWindow,TilePlan};
use anyhow::{ensure,Context,Result};
use std::{fs::{File,OpenOptions},io::{Read,Seek,SeekFrom,Write},path::{Path,PathBuf},sync::{Arc,Mutex,atomic::{AtomicU64,Ordering}}};
use pm_render_contract::{ElementType,RenderExtent};
pub(super) fn bytes_per_pixel(d:SourceDescriptor)->Result<u64>{Ok(match d.element_type {ElementType::U8=>4,ElementType::F16=>8,ElementType::F32=>16,_=>anyhow::bail!("typed raster requires RGBA U8/F16/F32")})}
fn byte_len(w:SourceWindow,d:SourceDescriptor)->Result<usize>{w.validate(d.extent)?;Ok(usize::try_from(w.extent.pixels().checked_mul(bytes_per_pixel(d)?).context("raster window overflow")?)?)}
static NEXT:AtomicU64=AtomicU64::new(1);
pub(super) fn private_path(directory:&Path,suffix:&str)->PathBuf{directory.join(format!(".pixelmaster-{}-{}.{suffix}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)))}
/// Named files are used ONLY by the same-directory atomic encoder target.
pub(super) fn create_private(path:&Path)->Result<File>{let mut o=OpenOptions::new();o.read(true).write(true).create_new(true);
    #[cfg(unix)]{use std::os::unix::fs::OpenOptionsExt;o.mode(0o600);}
    #[cfg(target_os = "windows")] {
        use std::os::windows::fs::OpenOptionsExt;
        const GENERIC_READ_WRITE_DELETE: u32 = 0xc001_0000;
        o.access_mode(GENERIC_READ_WRITE_DELETE).share_mode(0);
    }
    Ok(o.open(path).with_context(||format!("create private export {}",path.display()))?)}
pub(super) fn owns_path(file:&File,path:&Path)->bool{
    #[cfg(unix)]{use std::os::unix::fs::MetadataExt;match(file.metadata(),std::fs::symlink_metadata(path)){(Ok(f),Ok(p))=>p.is_file()&&f.nlink()==1&&f.dev()==p.dev()&&f.ino()==p.ino(),_=>false}}
    #[cfg(target_os = "windows")]{
        std::fs::symlink_metadata(path).is_ok_and(|p| p.is_file())
            && crate::private_spool::windows_link_count(file).ok() == Some(1)
            && crate::private_spool::windows_file_id_for_handle(file).ok()
                .zip(crate::private_spool::windows_file_id_for_path(path).ok())
                .is_some_and(|(a, b)| a == b)
    }
    #[cfg(not(any(unix, target_os = "windows")))]{let _=(file,path);false}
}
pub(super) fn release_owned_file(file:File,path:&Path)->bool{
    #[cfg(unix)]{
        use std::os::unix::fs::MetadataExt;
        let released = if file.metadata().is_ok_and(|m|m.nlink()==0) { true }
            else { owns_path(&file,path)&&std::fs::remove_file(path).is_ok()&&file.metadata().is_ok_and(|m|m.nlink()==0) };
        drop(file);
        released
    }
    #[cfg(target_os = "windows")]{
        let _ = path;
        // Never follow a pathname after dropping the exclusive DELETE-capable handle.
        const FILE_DISPOSITION_INFO: i32 = 4;
        let released = crate::private_spool::windows_link_count(&file).ok() == Some(1)
            && set_file_info(&file, FILE_DISPOSITION_INFO, &[1]).is_ok();
        drop(file);
        released
    }
    #[cfg(not(any(unix, target_os = "windows")))]{let _=(file,path);false}
}
#[cfg(target_os = "windows")]
fn set_file_info(file: &File, class: i32, info: &[u8]) -> std::io::Result<()> {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetFileInformationByHandle(file: RawHandle, class: i32, info: *const u8, len: u32) -> i32;
    }
    let len = u32::try_from(info.len()).map_err(std::io::Error::other)?;
    // SAFETY: the synchronous call borrows the live handle and class-specific buffer.
    if unsafe { SetFileInformationByHandle(file.as_raw_handle(), class, info.as_ptr(), len) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
#[cfg(target_os = "windows")]
pub(super) fn rename_private(file: &File, target: &Path, replace: bool) -> Result<()> {
    use std::{mem::{offset_of, size_of}, os::windows::ffi::OsStrExt};
    const FILE_RENAME_INFO: i32 = 3;
    #[repr(C)]
    struct RenameInfo { replace: u32, root: usize, length: u32, name: [u16; 1] }
    let name: Vec<u16> = target.as_os_str().encode_wide().collect();
    ensure!(target.is_absolute() && !name.contains(&0), "invalid absolute export destination");
    let bytes: &[u8] = bytemuck::cast_slice(&name);
    let len = u32::try_from(bytes.len())?;
    // FILE_RENAME_INFO has an aligned variable tail; length excludes the trailing NUL.
    let mut words = vec![0usize; (size_of::<RenameInfo>() + bytes.len()).div_ceil(size_of::<usize>())];
    let info: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    info[0] = u8::from(replace);
    let start = offset_of!(RenameInfo, name);
    info[offset_of!(RenameInfo, length)..start].copy_from_slice(&len.to_ne_bytes());
    info[start..start + bytes.len()].copy_from_slice(bytes);
    Ok(set_file_info(file, FILE_RENAME_INFO, info)?)
}
#[cfg(unix)]
type SealedStamp = (i64, i64, i64, i64);
#[cfg(not(unix))]
type SealedStamp = std::time::SystemTime;
fn file_stamp(file: &File) -> Result<SealedStamp> {
    let m = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok((m.mtime(), m.mtime_nsec(), m.ctime(), m.ctime_nsec()))
    }
    #[cfg(not(unix))]
    {
        Ok(m.modified()?)
    }
}
enum Storage {Private(crate::private_spool::Backing),Original(File)}
impl Storage {
    fn file(&self)->&File {match self{Self::Private(b)=>&b.file,Self::Original(f)=>f}}
    fn file_mut(&mut self)->&mut File {match self{Self::Private(b)=>&mut b.file,Self::Original(f)=>f}}
    fn check(&self,path:&Path)->Result<()> {match self {Self::Private(b)=>b.check()?,Self::Original(f)=>ensure!(owns_path(f,path),"original typed file identity/links changed")};Ok(())}
    fn cleanup(&self)->bool {match self{Self::Private(b)=>b.cleanup(),Self::Original(_)=>true}}
}
struct Backing {storage:Mutex<Option<Storage>>,path:PathBuf,descriptor:SourceDescriptor,reservation:Option<Reservation>,sealed_stamp:Mutex<Option<SealedStamp>>}
impl Backing {
    fn check(&self,storage:&Storage)->Result<()> {
        storage.check(&self.path)?;let file=storage.file();ensure!(file.metadata()?.len()==self.descriptor.extent.pixels()*bytes_per_pixel(self.descriptor)?,"typed raster length changed");
        if let Some(s)=*self.sealed_stamp.lock().map_err(|_|anyhow::anyhow!("raster stamp poisoned"))?{ensure!(s==file_stamp(file)?,"sealed raster content/stat changed");}
        Ok(())
    }
}
impl Drop for Backing {
    fn drop(&mut self){let storage=self.storage.get_mut().unwrap_or_else(|p|p.into_inner()).take();let released=storage.as_ref().is_some_and(Storage::cleanup);
        // Close the complete anonymous backing (FD AND exclusive guard lease) before quota.
        drop(storage);if !released{if let Some(r)=self.reservation.as_mut(){r.cleanup_failed();}}drop(self.reservation.take());}
}
pub struct TypedRaster {
    backing: Arc<Backing>, plan: TilePlan, next: u64, sealed: bool, failed: bool,
    strip: Option<(Vec<u8>, Reservation)>,
}
impl TypedRaster {
    pub fn create(directory:&Path,descriptor:SourceDescriptor,plan:TilePlan,ledger:Arc<dyn CheckpointLedger>)->Result<Self>{
        RenderExtent::source(descriptor.extent.width,descriptor.extent.height)?;
        ensure!(descriptor.identity.0>0&&descriptor.identity.1>0,"typed raster requires actual producer identity");
        ensure!(cfg!(any(unix, target_os = "windows")) && cfg!(target_endian = "little"), "private typed raster requires verified private spool backing and little endian");
        ensure!(directory.is_dir()&&descriptor.extent==plan.output_extent(),"typed raster/plan extent differs");
        let bytes=descriptor.extent.pixels().checked_mul(bytes_per_pixel(descriptor)?).context("raster length overflow")?;
        let reservation=Reservation::new(ledger,CheckpointMemory {spool_bytes:bytes,..Default::default()})?;let path=private_path(directory,"raster");
        let storage=Storage::Private(crate::private_spool::Backing::create(&path)?);
        let backing=Arc::new(Backing {storage:Mutex::new(Some(storage)),path,descriptor,reservation:Some(reservation),sealed_stamp:Mutex::new(None)});
        let result=Self{backing,plan,next:0,sealed:false,failed:false,strip:None};
        {let lock=result.backing.storage.lock().map_err(|_|anyhow::anyhow!("raster lock poisoned"))?;let storage=lock.as_ref().context("closed raster")?;storage.file().set_len(bytes)?;result.backing.check(storage)?;}Ok(result)
    }
    pub fn descriptor(&self)->SourceDescriptor{self.backing.descriptor}
    pub fn ledger(&self)->&Arc<dyn CheckpointLedger>{self.backing.reservation.as_ref().unwrap().ledger()}
    pub fn plan(&self)->TilePlan{self.plan}
    pub fn write_next(&mut self,w:SourceWindow,bytes:&[u8])->Result<()>{ensure!(!self.failed&&!self.sealed,"typed raster already failed/sealed");let result=self.write(w,bytes);if result.is_err(){self.failed=true;}result}
    fn write(&mut self,w:SourceWindow,bytes:&[u8])->Result<()>{
        let t=self.plan.tile(self.next)?;let roi=self.plan.roi_origin();ensure!(w.origin==[t.region.origin_x-roi[0],t.region.origin_y-roi[1]]&&w.extent==t.region.extent&&bytes.len()==byte_len(w,self.descriptor())?,"typed coverage skipped/overlapped or payload differs");
        ensure!(match self.descriptor().element_type {ElementType::F32=>bytes.chunks_exact(4).all(|b|f32::from_le_bytes(b.try_into().unwrap()).is_finite()),ElementType::F16=>bytes.chunks_exact(2).all(|b|half::f16::from_le_bytes(b.try_into().unwrap()).is_finite()),_=>true},"nonfinite typed raster");
        let bpp=bytes_per_pixel(self.descriptor())?;let row=usize::try_from(u64::from(w.extent.width)*bpp)?;
        let mut lock=self.backing.storage.lock().map_err(|_|anyhow::anyhow!("raster lock poisoned"))?;let storage=lock.as_mut().context("closed raster")?;self.backing.check(storage)?;
        let full_w=self.descriptor().extent.width;
        let file=storage.file_mut();
        if w.origin[0]==0 && w.extent.width==full_w {
            file.seek(SeekFrom::Start(u64::from(w.origin[1])*u64::from(full_w)*bpp))?;
            file.write_all(bytes)?;
        } else {
            // TilePlan visits a whole horizontal band left to right. Never buffer a partial
            // band unless its entire allocation fits the caller's existing host budget.
            let stride = usize::try_from(u64::from(full_w) * bpp)?;
            let len = stride.checked_mul(w.extent.height as usize).context("raster strip overflow")?;
            if w.origin[0] == 0 && self.descriptor().element_type == ElementType::U8 && len <= 16 << 20 {
                if let Ok(lease) = Reservation::new(self.ledger().clone(), CheckpointMemory {
                    host_bytes: len as u64, ..Default::default()
                }) {
                    let mut buf = Vec::new();
                    if buf.try_reserve_exact(len).is_ok() {
                        buf.resize(len, 0);
                        self.strip = Some((buf, lease));
                    }
                }
            }
            if let Some((strip, _)) = &mut self.strip {
                let x = usize::try_from(u64::from(w.origin[0]) * bpp)?;
                for (dst, src) in strip.chunks_exact_mut(stride).zip(bytes.chunks_exact(row)) {
                    dst[x..x + row].copy_from_slice(src);
                }
                if x + row == stride {
                    file.seek(SeekFrom::Start(u64::from(w.origin[1]) * stride as u64))?;
                    file.write_all(strip)?;
                    self.strip = None;
                }
            } else {
                for (y, b) in bytes.chunks_exact(row).enumerate() {
                    file.seek(SeekFrom::Start(((u64::from(w.origin[1]) + y as u64) * u64::from(full_w) + u64::from(w.origin[0])) * bpp))?;
                    file.write_all(b)?;
                }
            }
        }
        self.backing.check(storage)?;self.next+=1;Ok(())
    }
    pub fn seal(&mut self)->Result<RasterReader>{ensure!(!self.failed&&self.strip.is_none()&&self.next==self.plan.tile_count(),"typed raster incomplete/failed");
        let lock=self.backing.storage.lock().map_err(|_|anyhow::anyhow!("raster lock poisoned"))?;let storage=lock.as_ref().context("closed raster")?;self.backing.check(storage)?;
        *self.backing.sealed_stamp.lock().map_err(|_|anyhow::anyhow!("raster stamp poisoned"))?=Some(file_stamp(storage.file())?);
        self.sealed=true;Ok(RasterReader {backing:self.backing.clone()})
    }
}
#[derive(Clone)]pub struct RasterReader {backing:Arc<Backing>}
impl RasterReader {
    /// Existing immutable original: scoped FD/read quota, never deletion ownership.
    pub fn open_original(path:&Path,descriptor:SourceDescriptor,ledger:Arc<dyn CheckpointLedger>)->Result<Self>{descriptor.validate()?;
        ensure!(cfg!(any(unix, target_os = "windows"))&&cfg!(target_endian="little"),"typed original requires verified file identity and little endian");let path=path.canonicalize()?;let file=File::open(&path)?;
        ensure!(owns_path(&file,&path),"original must be an unaliased regular file");let bytes=descriptor.extent.pixels().checked_mul(bytes_per_pixel(descriptor)?).context("original length overflow")?;ensure!(file.metadata()?.len()==bytes,"original length differs");
        let stamp=file_stamp(&file)?;
        let reservation=Reservation::new(ledger,CheckpointMemory {spool_bytes:bytes,..Default::default()})?;
        let reader=Self{backing:Arc::new(Backing{storage:Mutex::new(Some(Storage::Original(file))),path,descriptor,reservation:Some(reservation),sealed_stamp:Mutex::new(Some(stamp))})};reader.verify()?;Ok(reader)
    }
    /// A guard name only for anonymous rasters; never a pathname to private pixels.
    pub fn guard_path(&self)->&Path{&self.backing.path}
    pub fn verify(&self)->Result<()>{let lock=self.backing.storage.lock().map_err(|_|anyhow::anyhow!("raster lock poisoned"))?;self.backing.check(lock.as_ref().context("closed raster")?)}
    pub fn ledger(&self)->&Arc<dyn CheckpointLedger>{self.backing.reservation.as_ref().unwrap().ledger()}
}
impl VerifiedReader for RasterReader{fn verify(&self)->Result<()>{self.verify()}}
impl SourceReader for RasterReader{
    fn descriptor(&self)->SourceDescriptor{self.backing.descriptor}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()>{ensure!(out.len()==byte_len(w,self.descriptor())?,"typed read layout differs");let bpp=bytes_per_pixel(self.descriptor())?;let row=usize::try_from(u64::from(w.extent.width)*bpp)?;
        let mut lock=self.backing.storage.lock().map_err(|_|anyhow::anyhow!("raster lock poisoned"))?;let storage=lock.as_mut().context("closed raster")?;self.backing.check(storage)?;
        let full_w=self.descriptor().extent.width;
        let file=storage.file_mut();
        if w.origin[0]==0 && w.extent.width==full_w {
            file.seek(SeekFrom::Start(u64::from(w.origin[1])*u64::from(full_w)*bpp))?;
            file.read_exact(out)?;
        } else {
            for(y,b)in out.chunks_exact_mut(row).enumerate(){file.seek(SeekFrom::Start(((u64::from(w.origin[1])+y as u64)*u64::from(full_w)+u64::from(w.origin[0]))*bpp))?;file.read_exact(b)?;}
        }
        self.backing.check(storage)
    }
}
