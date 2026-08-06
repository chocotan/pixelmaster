//! Safe-ish wrapper over system LibRaw (bindgen C API).
//!
//! One instance per decode call — LibRaw instances are not thread-safe,
//! but independent instances decode concurrently without issue.
//!
//! Pipeline: open_file -> set params (camera WB, 16-bit sRGB, AHD) ->
//! unpack -> dcraw_process -> make_mem_image (interleaved RGB u16).

use anyhow::{bail, Context, Result};
use std::ffi::CString;
use std::path::Path;

#[allow(non_camel_case_types, non_upper_case_globals, dead_code)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/libraw_bindings.rs"));
}

/// Try to extract the embedded JPEG preview from a RAW file (fast, no demosaic).
pub fn extract_thumb_jpeg(path: &Path) -> Option<Vec<u8>> {
    let c = CString::new(path.to_str()?).ok()?;
    unsafe {
        let h = ffi::libraw_init(0);
        if h.is_null() {
            return None;
        }
        let out = (|| -> Option<Vec<u8>> {
            if ffi::libraw_open_file(h, c.as_ptr()) != 0 {
                return None;
            }
            if ffi::libraw_unpack_thumb(h) != 0 {
                return None;
            }
            let mut err: std::ffi::c_int = 0;
            let img = ffi::libraw_dcraw_make_mem_thumb(h, &mut err);
            if img.is_null() || err != 0 {
                return None;
            }
            let im = &*img;
            let res = if im.type_ == 1 {
                // LIBRAW_IMAGE_JPEG
                Some(std::slice::from_raw_parts(im.data.as_ptr(), im.data_size as usize).to_vec())
            } else {
                None
            };
            ffi::libraw_dcraw_clear_mem(img);
            res
        })();
        ffi::libraw_close(h);
        out
    }
}

pub struct DevelopedRaw {
    pub width: u32,
    pub height: u32,
    /// interleaved RGB, 16-bit, sRGB gamma
    pub rgb16: Vec<u16>,
    pub make: String,
    pub model: String,
}

fn err_str(ret: std::ffi::c_int) -> String {
    unsafe { std::ffi::CStr::from_ptr(ffi::libraw_strerror(ret)) }
        .to_string_lossy()
        .into_owned()
}

fn c_str(bytes: &[std::ffi::c_char]) -> String {
    let v: Vec<u8> = bytes.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&v).trim().to_string()
}

pub fn develop(path: &Path) -> Result<DevelopedRaw> {
    let cpath = CString::new(path.as_os_str().to_string_lossy().as_bytes())?;
    unsafe {
        let data = ffi::libraw_init(0);
        if data.is_null() {
            bail!("libraw_init failed");
        }
        let result = (|| {
            let ret = ffi::libraw_open_file(data, cpath.as_ptr());
            if ret != 0 {
                bail!("libraw_open_file: {}", err_str(ret));
            }

            let params = &mut (*data).params;
            params.use_camera_wb = 1;
            params.output_bps = 16;
            params.output_color = 1; // sRGB
            params.user_qual = 3; // AHD demosaic
            params.no_auto_bright = 0;

            let ret = ffi::libraw_unpack(data);
            if ret != 0 {
                bail!("libraw_unpack: {}", err_str(ret));
            }
            let ret = ffi::libraw_dcraw_process(data);
            if ret != 0 {
                bail!("libraw_dcraw_process: {}", err_str(ret));
            }

            let mut err: std::ffi::c_int = 0;
            let img = ffi::libraw_dcraw_make_mem_image(data, &mut err);
            if img.is_null() || err != 0 {
                bail!("libraw_dcraw_make_mem_image failed (err={err})");
            }
            let img = &*img;
            if img.bits != 16 || img.colors != 3 {
                bail!("unexpected mem_image format: bits={} colors={}", img.bits, img.colors);
            }
            let n = img.data_size as usize / 2;
            let rgb16 = std::slice::from_raw_parts(img.data.as_ptr() as *const u16, n).to_vec();
            let make = c_str(&(*data).idata.make);
            let model = c_str(&(*data).idata.model);
            Ok(DevelopedRaw {
                width: img.width as u32,
                height: img.height as u32,
                rgb16,
                make,
                model,
            })
        })();
        ffi::libraw_close(data);
        result
    }
    .with_context(|| format!("LibRaw develop failed: {}", path.display()))
}
