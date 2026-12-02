use crate::{ElementType, ProtocolError, ProtocolResult, MAX_MAPPING_BYTES};
#[cfg(target_os = "linux")]
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(target_os = "linux")]
use rustix::fs::{fcntl_add_seals, fcntl_get_seals, fstat, memfd_create, MemfdFlags, SealFlags};
#[cfg(target_os = "linux")]
use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
#[cfg(target_os = "linux")]
use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::Write;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;

pub const TENSOR_ALIGNMENT: u64 = 64;
pub const MAX_TENSOR_SLOTS: usize = 32;
const MAX_TENSOR_RANK: usize = 8;
#[cfg(target_os = "linux")]
const REQUIRED_SEALS: SealFlags = SealFlags::GROW
    .union(SealFlags::SHRINK)
    .union(SealFlags::WRITE)
    .union(SealFlags::SEAL);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorModel {
    Scrfd,
    Landmark,
    Pose,
    FaceParser,
    BodyParser,
    Lama,
    RawNindBayer,
}

impl TensorModel {
    pub const fn input_extent(self) -> (u32, u32) {
        match self {
            Self::Scrfd | Self::Pose => (640, 640),
            Self::Landmark => (192, 192),
            Self::FaceParser | Self::BodyParser | Self::Lama | Self::RawNindBayer => (512, 512),
        }
    }

    pub const fn input_slots(self) -> u16 {
        if matches!(self, Self::Lama) {
            2
        } else {
            1
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AiArtifactKind {
    DetectionTensors,
    LandmarkTensors,
    PoseTensors,
    FaceSemanticMask,
    BodySkinMask,
    InpaintPatch,
    DenoiseCameraRgb,
}

impl AiArtifactKind {
    pub const fn for_model(model: TensorModel) -> Self {
        match model {
            TensorModel::Scrfd => Self::DetectionTensors,
            TensorModel::Landmark => Self::LandmarkTensors,
            TensorModel::Pose => Self::PoseTensors,
            TensorModel::FaceParser => Self::FaceSemanticMask,
            TensorModel::BodyParser => Self::BodySkinMask,
            TensorModel::Lama => Self::InpaintPatch,
            TensorModel::RawNindBayer => Self::DenoiseCameraRgb,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AiDiscardReason {
    Cancelled,
    Superseded,
    SourceReplaced,
    WorkerRestarted,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AiTransform {
    pub identity: u64,
    pub output_width: u32,
    pub output_height: u32,
    /// Row-major affine mapping from output pixel coordinates to source coordinates.
    pub source_from_output: [f32; 6],
}

impl AiTransform {
    pub fn validate(&self) -> ProtocolResult<()> {
        if self.identity == 0 || self.output_width == 0 || self.output_height == 0 {
            return Err(ProtocolError::InvalidPacket(
                "AI transform identity and output extent must be non-zero".into(),
            ));
        }
        if self.output_width > 16_384
            || self.output_height > 16_384
            || u64::from(self.output_width) * u64::from(self.output_height) > 100_000_000
            || self
                .source_from_output
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err(ProtocolError::InvalidPacket(
                "AI transform exceeds its bounded finite contract".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AiTransaction {
    pub model: TensorModel,
    pub request_id: u64,
    pub source_id: u64,
    pub source_revision: u64,
    pub source_analysis_revision: u64,
    pub tensor_revision: u64,
    pub ai_revision: u64,
    pub auxiliary_revision: u64,
    pub transform: AiTransform,
}

impl AiTransaction {
    pub fn validate(&self) -> ProtocolResult<()> {
        if self.request_id == 0
            || self.source_id == 0
            || self.source_revision == 0
            || self.source_analysis_revision == 0
            || self.tensor_revision == 0
            || self.ai_revision == 0
            || self.auxiliary_revision == 0
        {
            return Err(ProtocolError::InvalidPacket(
                "AI transaction identities and revisions must be non-zero".into(),
            ));
        }
        self.transform.validate()
    }

    pub fn validate_bundle(
        &self,
        descriptor: &TensorBundleDescriptor,
        direction: TensorDirection,
    ) -> ProtocolResult<()> {
        descriptor.validate()?;
        if descriptor.source_id != self.source_id
            || descriptor.source_revision != self.source_revision
            || descriptor.revision != self.tensor_revision
            || descriptor.slots.iter().any(|slot| {
                slot.model != self.model
                    || slot.direction != direction
                    || slot.request_id != self.request_id
            })
        {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle does not match its AI transaction".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "storage", rename_all = "kebab-case", deny_unknown_fields)]
pub enum AiArtifactPayloadDescriptor {
    Mapping { mapping: crate::MappingDescriptor },
    Tensor { bundle: TensorBundleDescriptor },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AiArtifactDescriptor {
    pub kind: AiArtifactKind,
    pub transaction: AiTransaction,
    pub payload: AiArtifactPayloadDescriptor,
}

impl AiArtifactDescriptor {
    pub fn validate(&self) -> ProtocolResult<()> {
        self.transaction.validate()?;
        if self.kind != AiArtifactKind::for_model(self.transaction.model) {
            return Err(ProtocolError::InvalidMapping(
                "AI artifact kind does not match its transaction".into(),
            ));
        }
        match (&self.payload, self.transaction.model) {
            (
                AiArtifactPayloadDescriptor::Tensor { bundle },
                TensorModel::Scrfd | TensorModel::Landmark | TensorModel::Pose | TensorModel::RawNindBayer,
            ) => self
                .transaction
                .validate_bundle(bundle, TensorDirection::Output),
            (
                AiArtifactPayloadDescriptor::Mapping { mapping },
                TensorModel::FaceParser | TensorModel::BodyParser | TensorModel::Lama,
            ) => {
                mapping.validate()?;
                if mapping.role != crate::MappingRole::Sidecar
                    || mapping.source_id != self.transaction.source_id
                    || mapping.revision != self.transaction.ai_revision
                {
                    return Err(ProtocolError::InvalidMapping(
                        "AI mapping artifact does not match its transaction".into(),
                    ));
                }
                Ok(())
            }
            _ => Err(ProtocolError::InvalidMapping(
                "AI artifact storage does not match its model".into(),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorDirection {
    Input,
    Output,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSlotDescriptor {
    pub model: TensorModel,
    pub direction: TensorDirection,
    pub request_id: u64,
    pub slot: u16,
    pub element_type: ElementType,
    pub rank: u8,
    pub shape: Vec<u32>,
    pub offset: u64,
    pub length: u64,
    pub source_id: u64,
    pub source_revision: u64,
    pub revision: u64,
}

impl TensorSlotDescriptor {
    pub fn validate(&self) -> ProtocolResult<()> {
        if self.request_id == 0
            || self.source_id == 0
            || self.source_revision == 0
            || self.revision == 0
        {
            return Err(ProtocolError::InvalidMapping(
                "tensor request and revision identities must be non-zero".into(),
            ));
        }
        let rank = usize::from(self.rank);
        if rank == 0 || rank > MAX_TENSOR_RANK || self.shape.len() != rank {
            return Err(ProtocolError::InvalidMapping(
                "tensor rank does not match its bounded shape".into(),
            ));
        }
        if !matches!(self.element_type, ElementType::F16 | ElementType::F32) {
            return Err(ProtocolError::InvalidMapping(
                "model tensors must contain f16 or f32 elements".into(),
            ));
        }
        let elements = self.shape.iter().try_fold(1u64, |total, dimension| {
            if *dimension == 0 {
                return Err(ProtocolError::InvalidMapping(
                    "tensor dimensions must be non-zero".into(),
                ));
            }
            total
                .checked_mul(u64::from(*dimension))
                .ok_or_else(|| ProtocolError::InvalidMapping("tensor shape overflow".into()))
        })?;
        let expected = elements
            .checked_mul(self.element_type.bytes())
            .ok_or_else(|| ProtocolError::InvalidMapping("tensor byte length overflow".into()))?;
        if self.length != expected || self.length == 0 {
            return Err(ProtocolError::InvalidMapping(
                "tensor length does not match shape and element type".into(),
            ));
        }
        if !self.offset.is_multiple_of(TENSOR_ALIGNMENT) {
            return Err(ProtocolError::InvalidMapping(
                "tensor slot offset is not 64-byte aligned".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorBundleDescriptor {
    pub byte_len: u64,
    pub source_id: u64,
    pub source_revision: u64,
    pub revision: u64,
    pub slots: Vec<TensorSlotDescriptor>,
}

impl TensorBundleDescriptor {
    pub fn validate(&self) -> ProtocolResult<()> {
        if self.byte_len == 0 || self.byte_len > MAX_MAPPING_BYTES {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle length is empty or exceeds the mapping envelope".into(),
            ));
        }
        if self.source_id == 0 || self.source_revision == 0 || self.revision == 0 {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle revision identity must be non-zero".into(),
            ));
        }
        if self.slots.is_empty() || self.slots.len() > MAX_TENSOR_SLOTS {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle slot count is outside the bounded envelope".into(),
            ));
        }
        let mut ranges = Vec::with_capacity(self.slots.len());
        let mut identities = HashSet::with_capacity(self.slots.len());
        for slot in &self.slots {
            slot.validate()?;
            if slot.source_id != self.source_id
                || slot.source_revision != self.source_revision
                || slot.revision != self.revision
            {
                return Err(ProtocolError::InvalidMapping(
                    "tensor slot identity does not match its bundle".into(),
                ));
            }
            if !identities.insert((slot.model, slot.direction, slot.request_id, slot.slot)) {
                return Err(ProtocolError::InvalidMapping(
                    "tensor bundle contains a duplicate model/request/slot identity".into(),
                ));
            }
            let end = slot
                .offset
                .checked_add(slot.length)
                .ok_or_else(|| ProtocolError::InvalidMapping("tensor range overflow".into()))?;
            if end > self.byte_len {
                return Err(ProtocolError::InvalidMapping(
                    "tensor range exceeds its bundle".into(),
                ));
            }
            ranges.push((slot.offset, end));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle slots overlap".into(),
            ));
        }
        if ranges.last().map(|range| range.1) != Some(self.byte_len) {
            return Err(ProtocolError::InvalidMapping(
                "tensor bundle length must end at the final tensor slot".into(),
            ));
        }
        Ok(())
    }

    pub fn byte_len_usize(&self) -> ProtocolResult<usize> {
        usize::try_from(self.byte_len)
            .map_err(|_| ProtocolError::InvalidMapping("tensor bundle does not fit usize".into()))
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct SealedTensorBundle {
    descriptor: TensorBundleDescriptor,
    fd: OwnedFd,
}

#[cfg(target_os = "linux")]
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
        fcntl_add_seals(file.as_fd(), REQUIRED_SEALS)?;
        let fd = OwnedFd::from(file);
        validate_tensor_fd(&fd, &descriptor)?;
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
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct ReadOnlyTensorBundle {
    descriptor: TensorBundleDescriptor,
    fd: OwnedFd,
    ptr: NonNull<u8>,
    len: usize,
}

#[cfg(target_os = "linux")]
impl ReadOnlyTensorBundle {
    pub fn from_received(fd: OwnedFd, descriptor: TensorBundleDescriptor) -> ProtocolResult<Self> {
        descriptor.validate()?;
        validate_tensor_fd(&fd, &descriptor)?;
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

    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(target_os = "linux")]
impl Drop for ReadOnlyTensorBundle {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast::<c_void>(), self.len);
        }
    }
}

#[cfg(target_os = "linux")]
fn validate_tensor_fd(fd: &OwnedFd, descriptor: &TensorBundleDescriptor) -> ProtocolResult<()> {
    let seals = fcntl_get_seals(fd)?;
    if !seals.contains(REQUIRED_SEALS) {
        return Err(ProtocolError::InvalidMapping(
            "tensor memfd lacks required immutable seals".into(),
        ));
    }
    let actual_len = u64::try_from(fstat(fd)?.st_size)
        .map_err(|_| ProtocolError::InvalidMapping("negative tensor memfd size".into()))?;
    if actual_len != descriptor.byte_len {
        return Err(ProtocolError::InvalidMapping(format!(
            "tensor memfd size mismatch: expected {}, received {actual_len}",
            descriptor.byte_len
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
mod non_linux {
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
}

#[cfg(not(target_os = "linux"))]
pub use non_linux::{ReadOnlyTensorBundle, SealedTensorBundle};
