//! Immutable, file-backed tensor storage on Linux.
use super::TensorBundleDescriptor;
use crate::{ProtocolError, ProtocolResult};
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
use rustix::fs::{fcntl_add_seals, fcntl_get_seals, fstat, memfd_create, MemfdFlags, SealFlags};
use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};
use std::{fs::File, io::Write, ptr::NonNull};

const REQUIRED_SEALS: SealFlags = SealFlags::GROW
    .union(SealFlags::SHRINK)
    .union(SealFlags::WRITE)
    .union(SealFlags::SEAL);

fn validate_tensor_fd(fd: &OwnedFd, expected: u64) -> ProtocolResult<()> {
    if !fcntl_get_seals(fd)?.contains(REQUIRED_SEALS) {
        return Err(ProtocolError::InvalidMapping(
            "tensor memfd lacks required immutable seals".into(),
        ));
    }
    let actual = u64::try_from(fstat(fd)?.st_size)
        .map_err(|_| ProtocolError::InvalidMapping("negative tensor memfd size".into()))?;
    if actual != expected {
        return Err(ProtocolError::InvalidMapping(format!(
            "tensor memfd size mismatch: expected {expected}, received {actual}"
        )));
    }
    Ok(())
}

#[derive(Debug)]
pub struct SealedTensorBundle {
    descriptor: TensorBundleDescriptor,
    fd: OwnedFd,
}

impl SealedTensorBundle {
    pub fn create(
        name: &str,
        descriptor: TensorBundleDescriptor,
        data: &[u8],
    ) -> ProtocolResult<Self> {
        descriptor.validate()?;
        if data.len() != descriptor.byte_len_usize()? {
            return Err(ProtocolError::InvalidMapping(
                "tensor payload length does not match its descriptor".into(),
            ));
        }
        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
        let mut file = File::from(fd);
        file.write_all(data)?;
        file.flush()?;
        fcntl_add_seals(&file, REQUIRED_SEALS)?;
        let fd = OwnedFd::from(file);
        validate_tensor_fd(&fd, descriptor.byte_len)?;
        Ok(Self { descriptor, fd })
    }

    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub fn into_fd(self) -> OwnedFd {
        self.fd
    }

    pub fn map_read_only(&self) -> ProtocolResult<ReadOnlyTensorBundle> {
        let dup = self.fd.try_clone()?;
        ReadOnlyTensorBundle::from_received(dup, self.descriptor.clone())
    }
}

#[derive(Debug)]
pub struct ReadOnlyTensorBundle {
    descriptor: TensorBundleDescriptor,
    fd: OwnedFd,
    ptr: NonNull<u8>,
    len: usize,
}

impl ReadOnlyTensorBundle {
    pub fn from_received(fd: OwnedFd, descriptor: TensorBundleDescriptor) -> ProtocolResult<Self> {
        descriptor.validate()?;
        validate_tensor_fd(&fd, descriptor.byte_len)?;
        let len = descriptor.byte_len_usize()?;
        if len > isize::MAX as usize {
            return Err(ProtocolError::InvalidMapping(
                "mapping exceeds slice limits".into(),
            ));
        }
        // SAFETY: The sealed fd has exactly len bytes and cannot be resized or written.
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
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            // SAFETY: Release the successful mapping even at address zero.
            let _ = unsafe { munmap(raw, len) };
            return Err(ProtocolError::InvalidMapping("mmap returned null".into()));
        };
        Ok(Self {
            descriptor,
            fd,
            ptr,
            len,
        })
    }

    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: The borrow keeps the immutable mapping alive for the slice.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

impl Drop for ReadOnlyTensorBundle {
    fn drop(&mut self) {
        // SAFETY: This bundle owns the exact range and releases it once.
        let _ = unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}
