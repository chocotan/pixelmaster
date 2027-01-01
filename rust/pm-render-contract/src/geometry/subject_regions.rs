//! Spatial reconstruction permissions for the composed inverse warp.
//! These live on the destination lattice in full-source orientation, before
//! crop and optical projection. They do not encode any slider or amplitude.
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SubjectSampling {
    /// Preserve the existing inverse mapping, including any unrelated edit.
    #[default]
    Mapped,
    /// The silhouette can only recede. Do not stretch already visible background.
    Receding,
    /// The silhouette may expand or translate in either direction.
    Silhouette,
}

/// Empty means no spatial override of the legacy reconstruction mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SubjectRegions {
    size: [u32; 2],
    cells: Arc<[SubjectSampling]>,
}

impl SubjectRegions {
    pub fn new(size: [u32; 2], cells: Vec<SubjectSampling>) -> Result<Self, &'static str> {
        if size.contains(&0) || u64::from(size[0]) * u64::from(size[1]) != cells.len() as u64 {
            return Err("invalid subject sampling lattice");
        }
        if cells.iter().all(|&cell| cell == SubjectSampling::Mapped) {
            return Ok(Self::default());
        }
        Ok(Self {
            size,
            cells: cells.into(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn cells(&self) -> &[SubjectSampling] {
        &self.cells
    }
}
