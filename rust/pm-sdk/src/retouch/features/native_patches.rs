//! Materials with a signed RGB delta per native face rectangle.
use super::{project_native, project_native_rgb_f32};
use crate::CancellationToken;
use anyhow::Result;
use pm_engine::Frame;

/// Both projection paths consume the same applied, ordered patches. Special
/// float, mip and overlap projectors keep their own sampling contracts.
pub(in crate::retouch) trait NativePatches {
    fn full_extent(&self) -> [u32; 2];
    fn patches(&self) -> Result<impl Iterator<Item = ([u32; 4], &[i16])>>;

    fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        let [w, h] = self.full_extent();
        project_native((w, h), self.patches()?, frame, canvas, origin, cancel)
    }

    fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        let [w, h] = self.full_extent();
        project_native_rgb_f32(
            (w, h),
            self.patches()?,
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
