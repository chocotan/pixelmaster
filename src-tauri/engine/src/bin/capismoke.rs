//! Development C-ABI smoke: spawn engine, decode the pinned RAW, render one
//! frame. Not part of the qualified pipeline.
use pm_engine::capi::{PmAdjustments, PmEngine, PmFrame, PmSource};
use std::ffi::CString;
use std::path::PathBuf;

fn main() {
    unsafe {
        let exe = std::env::current_exe().unwrap();
        let dir: PathBuf = exe.parent().unwrap().to_path_buf();
        let worker_dir = CString::new(dir.to_str().unwrap()).unwrap();
        let engine = pm_engine_create(worker_dir.as_ptr());
        assert!(!engine.is_null(), "engine create failed");
        eprintln!("engine spawn ok");
        let raw = CString::new("example-arw/DSC08947.ARW").unwrap();
        let source: *mut PmSource = pm_source_open(engine, raw.as_ptr());
        assert!(!source.is_null(), "source open failed");
        let retained = pm_source_retain(source);
        assert!(!retained.is_null(), "source retain failed");
        pm_source_free(source);
        eprintln!("source decode/retain ok");
        assert_eq!(pm_engine_load_source(engine, retained), 0);
        let frame: *mut PmFrame = pm_engine_render(engine, 512, 768, std::ptr::null());
        assert!(!frame.is_null(), "render failed");
        let f = &*frame;
        eprintln!(
            "frame {}x{} mip={} gpu={:.1}ms px=({:3},{:3},{:3})",
            f.width,
            f.height,
            f.mip,
            f.gpu_ms,
            *f.rgba,
            *f.rgba.add(1),
            *f.rgba.add(2)
        );
        pm_frame_free(frame);
        pm_source_free(retained);
        pm_engine_free(engine);
        eprintln!("capi smoke PASS");
    }
}

unsafe extern "C" {
    // redeclared for the bin: the lib exports these symbols.
    fn pm_engine_create(dir: *const std::ffi::c_char) -> *mut PmEngine;
    fn pm_source_open(engine: *mut PmEngine, path: *const std::ffi::c_char) -> *mut PmSource;
    fn pm_source_retain(source: *mut PmSource) -> *mut PmSource;
    fn pm_engine_load_source(engine: *mut PmEngine, source: *mut PmSource) -> i32;
    fn pm_engine_render(
        engine: *mut PmEngine,
        width: u32,
        height: u32,
        adjustments: *const PmAdjustments,
    ) -> *mut PmFrame;
    fn pm_frame_free(frame: *mut PmFrame);
    fn pm_source_free(source: *mut PmSource);
    fn pm_engine_free(engine: *mut PmEngine);
}
