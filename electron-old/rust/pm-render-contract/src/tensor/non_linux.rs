use super::TensorBundleDescriptor;
use crate::{ProtocolError, ProtocolResult, SharedHandle, SharedHandleRef};
use memmap2::Mmap;
use std::io::Write;

fn validate_tensor_handle(
    handle: &SharedHandle,
    descriptor: &TensorBundleDescriptor,
) -> ProtocolResult<()> {
    let actual_len = handle.file_len()?;
    if actual_len != descriptor.byte_len {
        return Err(ProtocolError::InvalidMapping(format!(
            "tensor shared mapping size mismatch: expected {}, received {actual_len}",
            descriptor.byte_len
        )));
    }
    Ok(())
}

#[derive(Debug)]
pub struct SealedTensorBundle {
    descriptor: TensorBundleDescriptor,
    handle: SharedHandle,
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
        let (path, mut file) = SharedHandle::create_file(name, descriptor.byte_len)?;
        file.write_all(data)?;
        file.flush()?;
        drop(file);
        let ro = std::fs::File::open(&path)?;
        let handle = SharedHandle::from_created(path, ro);
        validate_tensor_handle(&handle, &descriptor)?;
        Ok(Self { descriptor, handle })
    }

    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }

    pub fn as_fd(&self) -> SharedHandleRef<'_> {
        self.handle.as_fd()
    }

    pub fn into_fd(self) -> SharedHandle {
        self.handle
    }

    pub fn map_read_only(&self) -> ProtocolResult<ReadOnlyTensorBundle> {
        let dup = self.handle.duplicate()?;
        validate_tensor_handle(&dup, &self.descriptor)?;
        let mmap = unsafe { Mmap::map(dup.file())? };
        Ok(ReadOnlyTensorBundle {
            descriptor: self.descriptor.clone(),
            mmap,
            handle: dup,
        })
    }
}

#[derive(Debug)]
pub struct ReadOnlyTensorBundle {
    descriptor: TensorBundleDescriptor,
    mmap: Mmap,
    handle: SharedHandle,
}

impl ReadOnlyTensorBundle {
    pub fn from_received(
        mut fd: SharedHandle,
        descriptor: TensorBundleDescriptor,
    ) -> ProtocolResult<Self> {
        descriptor.validate()?;
        validate_tensor_handle(&fd, &descriptor)?;
        let mmap = unsafe { Mmap::map(fd.file())? };
        fd.mark_delete_on_drop();
        Ok(Self {
            descriptor,
            mmap,
            handle: fd,
        })
    }

    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.mmap[..]
    }

    pub fn as_fd(&self) -> SharedHandleRef<'_> {
        self.handle.as_fd()
    }
}
