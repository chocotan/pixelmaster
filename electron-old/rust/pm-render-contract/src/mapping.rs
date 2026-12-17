use crate::{ProtocolError, ProtocolResult, RenderExtent, MAX_SOURCE_DIMENSION, MAX_SOURCE_PIXELS};
#[cfg(target_os = "linux")]
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(target_os = "linux")]
use rustix::fs::{
    fcntl_add_seals, fcntl_get_seals, fstat, ftruncate, memfd_create, MemfdFlags, SealFlags,
};
#[cfg(target_os = "linux")]
use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};
use serde::{Deserialize, Serialize};
#[cfg(target_os = "linux")]
use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::Write;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;

pub const MAX_MAPPING_BYTES: u64 = 4_800_000_000;
#[cfg(target_os = "linux")]
const REQUIRED_SEALS: SealFlags = SealFlags::GROW
    .union(SealFlags::SHRINK)
    .union(SealFlags::WRITE)
    .union(SealFlags::SEAL);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MappingRole {
    Source,
    Sidecar,
    AiTensor,
    Frame,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ElementType {
    U8,
    U16,
    F16,
    F32,
}

impl ElementType {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16|Self::U16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MappingDescriptor {
    pub role: MappingRole,
    pub element_type: ElementType,
    pub width: u32,
    pub height: u32,
    pub channels: u16,
    pub row_stride_bytes: u64,
    pub byte_len: u64,
    pub source_id: u64,
    pub revision: u64,
}

impl MappingDescriptor {
    pub fn tight(
        role: MappingRole,
        element_type: ElementType,
        width: u32,
        height: u32,
        channels: u16,
        source_id: u64,
        revision: u64,
    ) -> ProtocolResult<Self> {
        let row_stride_bytes = u64::from(width)
            .checked_mul(u64::from(channels))
            .and_then(|value| value.checked_mul(element_type.bytes()))
            .ok_or_else(|| ProtocolError::InvalidMapping("row stride overflow".into()))?;
        let byte_len = row_stride_bytes
            .checked_mul(u64::from(height))
            .ok_or_else(|| ProtocolError::InvalidMapping("mapping byte length overflow".into()))?;
        let descriptor = Self {
            role,
            element_type,
            width,
            height,
            channels,
            row_stride_bytes,
            byte_len,
            source_id,
            revision,
        };
        descriptor.validate()?;
        Ok(descriptor)
    }

    pub fn validate(self) -> ProtocolResult<()> {
        if self.width == 0 || self.height == 0 || self.channels == 0 || self.channels > 256 {
            return Err(ProtocolError::InvalidMapping(
                "dimensions and channels must be bounded and non-zero".into(),
            ));
        }
        if self.source_id == 0 || self.revision == 0 {
            return Err(ProtocolError::InvalidMapping(
                "source and revision identifiers must be non-zero".into(),
            ));
        }
        let minimum_stride = u64::from(self.width)
            .checked_mul(u64::from(self.channels))
            .and_then(|value| value.checked_mul(self.element_type.bytes()))
            .ok_or_else(|| ProtocolError::InvalidMapping("row stride overflow".into()))?;
        if self.row_stride_bytes < minimum_stride
            || !self
                .row_stride_bytes
                .is_multiple_of(self.element_type.bytes())
        {
            return Err(ProtocolError::InvalidMapping(
                "row stride is too small or misaligned for the element type".into(),
            ));
        }
        let expected_len = self
            .row_stride_bytes
            .checked_mul(u64::from(self.height))
            .ok_or_else(|| ProtocolError::InvalidMapping("mapping byte length overflow".into()))?;
        if self.byte_len != expected_len || self.byte_len == 0 || self.byte_len > MAX_MAPPING_BYTES
        {
            return Err(ProtocolError::InvalidMapping(
                "declared mapping length is not exact or exceeds the envelope".into(),
            ));
        }

        match self.role {
            MappingRole::Source => {
                if self.element_type != ElementType::F16 || self.channels != 4 {
                    return Err(ProtocolError::InvalidMapping(
                        "source layout must be interleaved RGBA-f16".into(),
                    ));
                }
                if self.row_stride_bytes != minimum_stride {
                    return Err(ProtocolError::InvalidMapping(
                        "source layout must be contiguous interleaved RGBA-f16".into(),
                    ));
                }
                validate_source_extent(self.width, self.height)?;
            }
            MappingRole::Frame => {
                if !matches!(self.element_type,ElementType::U8|ElementType::F32) || self.channels != 4 {
                    return Err(ProtocolError::InvalidMapping(
                        "frame layout must be RGBA8 or linear RGBA-f32".into(),
                    ));
                }
                if self.row_stride_bytes != minimum_stride {
                    return Err(ProtocolError::InvalidMapping(
                        "frame layout must be contiguous packed RGBA8".into(),
                    ));
                }
                RenderExtent::preview(self.width, self.height)
                    .map_err(|error| ProtocolError::InvalidMapping(error.to_string()))?;
                if self.element_type==ElementType::F32 && (self.width>1024 || self.height>1024) {
                    return Err(ProtocolError::InvalidMapping("float frame exceeds 1024 tile edge".into()));
                }
            }
            MappingRole::Sidecar | MappingRole::AiTensor => {
                validate_source_extent(self.width, self.height)?;
            }
        }
        Ok(())
    }

    pub fn byte_len_usize(self) -> ProtocolResult<usize> {
        usize::try_from(self.byte_len)
            .map_err(|_| ProtocolError::InvalidMapping("mapping does not fit usize".into()))
    }
}

fn validate_source_extent(width: u32, height: u32) -> ProtocolResult<()> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| ProtocolError::InvalidMapping("source pixel count overflow".into()))?;
    if width > MAX_SOURCE_DIMENSION || height > MAX_SOURCE_DIMENSION || pixels > MAX_SOURCE_PIXELS {
        return Err(ProtocolError::InvalidMapping(
            "mapping exceeds the source envelope".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MappingIdentity {
    pub device: u64,
    pub inode: u64,
}

#[cfg(target_os = "linux")]
pub fn mapping_identity(fd: BorrowedFd<'_>) -> ProtocolResult<MappingIdentity> {
    let stat = fstat(fd)?;
    Ok(MappingIdentity {
        device: stat.st_dev,
        inode: stat.st_ino,
    })
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct SealedMemfd {
    descriptor: MappingDescriptor,
    fd: OwnedFd,
}

#[cfg(target_os = "linux")]
impl SealedMemfd {
    /// Adopt a checked sealed worker result without copying its pixels.
    pub fn from_received(fd:OwnedFd,descriptor:MappingDescriptor)->ProtocolResult<Self> {
        Ok(Self {fd:validate_received_fd(fd,descriptor)?,descriptor})
    }
    pub fn create(name: &str, descriptor: MappingDescriptor, data: &[u8]) -> ProtocolResult<Self> {
        descriptor.validate()?;
        if data.len() != descriptor.byte_len_usize()? {
            return Err(ProtocolError::InvalidMapping(
                "payload length does not match its descriptor".into(),
            ));
        }
        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
        let mut file = File::from(fd);
        file.write_all(data)?;
        file.flush()?;
        fcntl_add_seals(file.as_fd(), REQUIRED_SEALS)?;
        let fd = OwnedFd::from(file);
        validate_fd(&fd, descriptor)?;
        Ok(Self { descriptor, fd })
    }

    pub fn create_with<E, F>(name: &str, descriptor: MappingDescriptor, fill: F) -> Result<Self, E>
    where
        E: From<ProtocolError>,
        F: FnOnce(&mut [u8]) -> Result<(), E>,
    {
        descriptor.validate().map_err(E::from)?;
        let len = descriptor.byte_len_usize().map_err(E::from)?;
        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
            .map_err(ProtocolError::from)
            .map_err(E::from)?;
        ftruncate(&fd, descriptor.byte_len)
            .map_err(ProtocolError::from)
            .map_err(E::from)?;
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &fd,
                0,
            )
            .map_err(ProtocolError::from)
            .map_err(E::from)?
        };
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| E::from(ProtocolError::InvalidMapping("mmap returned null".into())))?;
        let fill_result = fill(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) });
        let unmap_result = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), len) }
            .map_err(ProtocolError::from)
            .map_err(E::from);
        fill_result?;
        unmap_result?;
        fcntl_add_seals(&fd, REQUIRED_SEALS)
            .map_err(ProtocolError::from)
            .map_err(E::from)?;
        validate_fd(&fd, descriptor).map_err(E::from)?;
        Ok(Self { descriptor, fd })
    }

    pub fn descriptor(&self) -> MappingDescriptor {
        self.descriptor
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub fn duplicate_fd(&self) -> ProtocolResult<OwnedFd> {
        Ok(rustix::io::dup(&self.fd)?)
    }

    pub fn into_fd(self) -> OwnedFd {
        self.fd
    }
}

#[cfg(target_os = "linux")]
pub fn validate_received_fd(fd: OwnedFd, descriptor: MappingDescriptor) -> ProtocolResult<OwnedFd> {
    descriptor.validate()?;
    validate_fd(&fd, descriptor)?;
    Ok(fd)
}

#[cfg(target_os = "linux")]
fn validate_fd(fd: &OwnedFd, descriptor: MappingDescriptor) -> ProtocolResult<()> {
    let seals = fcntl_get_seals(fd)?;
    if !seals.contains(REQUIRED_SEALS) {
        return Err(ProtocolError::InvalidMapping(format!(
            "memfd lacks required immutable seals: {seals:?}"
        )));
    }
    let stat = fstat(fd)?;
    let actual_len = u64::try_from(stat.st_size)
        .map_err(|_| ProtocolError::InvalidMapping("negative memfd size".into()))?;
    if actual_len != descriptor.byte_len {
        return Err(ProtocolError::InvalidMapping(format!(
            "memfd size mismatch: expected {}, received {actual_len}",
            descriptor.byte_len
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct ReadOnlyMapping {
    descriptor: MappingDescriptor,
    fd: OwnedFd,
    ptr: NonNull<u8>,
    len: usize,
}

#[cfg(target_os = "linux")]
impl ReadOnlyMapping {
    pub fn from_received(fd: OwnedFd, descriptor: MappingDescriptor) -> ProtocolResult<Self> {
        let fd = validate_received_fd(fd, descriptor)?;
        let len = descriptor.byte_len_usize()?;
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::SHARED,
                &fd,
                0,
            )?
        };
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| ProtocolError::InvalidMapping("mmap returned null".into()))?;
        Ok(Self {
            descriptor,
            fd,
            ptr,
            len,
        })
    }

    pub fn descriptor(&self) -> MappingDescriptor {
        self.descriptor
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(target_os = "linux")]
impl Drop for ReadOnlyMapping {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast::<c_void>(), self.len);
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod non_linux {
    use super::{MappingDescriptor, MappingIdentity};
    use crate::{ProtocolError, ProtocolResult, SharedHandle, SharedHandleRef};
    use memmap2::{Mmap, MmapMut};
    use std::io::Write;

    pub fn mapping_identity(handle: SharedHandleRef<'_>) -> ProtocolResult<MappingIdentity> {
        let (device, inode) = handle.identity_pair();
        Ok(MappingIdentity { device, inode })
    }

    fn validate_handle(handle: &SharedHandle, descriptor: MappingDescriptor) -> ProtocolResult<()> {
        let actual_len = handle.file_len()?;
        if actual_len != descriptor.byte_len {
            return Err(ProtocolError::InvalidMapping(format!(
                "shared mapping size mismatch: expected {}, received {actual_len}",
                descriptor.byte_len
            )));
        }
        Ok(())
    }

    pub fn validate_received_fd(
        fd: SharedHandle,
        descriptor: MappingDescriptor,
    ) -> ProtocolResult<SharedHandle> {
        descriptor.validate()?;
        validate_handle(&fd, descriptor)?;
        Ok(fd)
    }

    #[derive(Debug)]
    pub struct SealedMemfd {
        descriptor: MappingDescriptor,
        handle: SharedHandle,
    }

    impl SealedMemfd {
        pub fn from_received(
            fd: SharedHandle,
            descriptor: MappingDescriptor,
        ) -> ProtocolResult<Self> {
            Ok(Self {
                handle: validate_received_fd(fd, descriptor)?,
                descriptor,
            })
        }

        pub fn create(
            name: &str,
            descriptor: MappingDescriptor,
            data: &[u8],
        ) -> ProtocolResult<Self> {
            descriptor.validate()?;
            if data.len() != descriptor.byte_len_usize()? {
                return Err(ProtocolError::InvalidMapping(
                    "payload length does not match its descriptor".into(),
                ));
            }
            let (path, mut file) = SharedHandle::create_file(name, descriptor.byte_len)?;
            file.write_all(data)?;
            file.flush()?;
            drop(file);
            let ro = std::fs::File::open(&path)?;
            let handle = SharedHandle::from_created(path, ro);
            validate_handle(&handle, descriptor)?;
            Ok(Self { descriptor, handle })
        }

        pub fn create_with<E, F>(
            name: &str,
            descriptor: MappingDescriptor,
            fill: F,
        ) -> Result<Self, E>
        where
            E: From<ProtocolError>,
            F: FnOnce(&mut [u8]) -> Result<(), E>,
        {
            descriptor.validate().map_err(E::from)?;
            let _len = descriptor.byte_len_usize().map_err(E::from)?;
            let (path, file) =
                SharedHandle::create_file(name, descriptor.byte_len).map_err(E::from)?;
            let mut mmap = unsafe { MmapMut::map_mut(&file) }
                .map_err(ProtocolError::from)
                .map_err(E::from)?;
            fill(&mut mmap[..])?;
            mmap.flush().map_err(ProtocolError::from).map_err(E::from)?;
            drop(mmap);
            drop(file);
            let ro = std::fs::File::open(&path)
                .map_err(ProtocolError::from)
                .map_err(E::from)?;
            let handle = SharedHandle::from_created(path, ro);
            validate_handle(&handle, descriptor).map_err(E::from)?;
            Ok(Self { descriptor, handle })
        }

        pub fn descriptor(&self) -> MappingDescriptor {
            self.descriptor
        }

        pub fn as_fd(&self) -> SharedHandleRef<'_> {
            self.handle.as_fd()
        }

        pub fn duplicate_fd(&self) -> ProtocolResult<SharedHandle> {
            self.handle.duplicate()
        }

        pub fn into_fd(self) -> SharedHandle {
            self.handle
        }
    }

    #[derive(Debug)]
    pub struct ReadOnlyMapping {
        descriptor: MappingDescriptor,
        // Drop Mmap before SharedHandle so Windows closes the file mapping before closing/unlinking.
        mmap: Mmap,
        handle: SharedHandle,
    }

    impl ReadOnlyMapping {
        pub fn from_received(
            fd: SharedHandle,
            descriptor: MappingDescriptor,
        ) -> ProtocolResult<Self> {
            let mut handle = validate_received_fd(fd, descriptor)?;
            let mmap = unsafe { Mmap::map(handle.file())? };
            if descriptor.role == super::MappingRole::Frame {
                handle.mark_delete_on_drop();
            }
            Ok(Self {
                descriptor,
                mmap,
                handle,
            })
        }

        pub fn descriptor(&self) -> MappingDescriptor {
            self.descriptor
        }

        pub fn as_slice(&self) -> &[u8] {
            &self.mmap[..]
        }

        pub fn as_fd(&self) -> SharedHandleRef<'_> {
            self.handle.as_fd()
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use non_linux::{mapping_identity, validate_received_fd, ReadOnlyMapping, SealedMemfd};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_with_seals_exact_filled_bytes() {
        let descriptor =
            MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 2, 1, 4, 7, 9).unwrap();
        let sealed =
            SealedMemfd::create_with::<ProtocolError, _>("pm-filled-frame", descriptor, |bytes| {
                bytes.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
                Ok(())
            })
            .unwrap();
        let mapping =
            ReadOnlyMapping::from_received(sealed.duplicate_fd().unwrap(), descriptor).unwrap();
        assert_eq!(mapping.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        #[cfg(target_os = "linux")]
        assert!(ftruncate(sealed.as_fd(), 1).is_err());
    }
}
