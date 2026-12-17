use super::*;
use crate::export::SourceDescriptor;
use pm_render_contract::raw_timing::RawRequestScope;

struct Pixels([f32; 4]);
impl SourceReader for Pixels {
    fn descriptor(&self) -> SourceDescriptor {
        SourceDescriptor { extent: RenderExtent { width: 1, height: 1 }, identity: (1, 1),
            encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32 }
    }
    fn read_window(&mut self, window: SourceWindow, out: &mut [u8]) -> Result<()> {
        ensure!(window.origin == [0, 0] && window.extent.pixels() == 1 && out.len() == 16, "unexpected source window");
        out.copy_from_slice(bytemuck::cast_slice(&self.0));
        Ok(())
    }
}
#[test]
fn source_rebuild_measures_real_reader_work_without_running_a_model() -> Result<()> {
    let scope = RawRequestScope::start();
    let pixel = [0.1234567, 70000.0, 0.031234567, 0.375];
    let reader: SharedSourceReader = Arc::new(Mutex::new(Box::new(Pixels(pixel))));
    let source = SourcePyramid::from_f32_reader(reader, (2, 1))?;
    assert_eq!(source.try_pixel(0, 0)?, pixel);
    let timing = scope.finish(true);
    assert_eq!((timing.source_build.attempts, timing.source_build.completed), (1, 1));
    assert!(timing.source_build.wall_ms > 0.0 && timing.source_build.wall_ms <= timing.wall_ms);
    assert_eq!(timing.ort_run_ms(), 0.0);

    let scope = RawRequestScope::start();
    let invalid: SharedSourceReader = Arc::new(Mutex::new(Box::new(Pixels([f32::NAN; 4]))));
    assert!(SourcePyramid::from_f32_reader(invalid, (2, 1)).is_err());
    let timing = scope.finish(false);
    assert!(!timing.success);
    assert_eq!((timing.source_build.attempts, timing.source_build.completed), (1, 0));
    Ok(())
}
