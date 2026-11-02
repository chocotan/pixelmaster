//! Stateless Qt geometry bridge; pixels continue through the existing Halide crop.
use crate::crop::{
    drag_crop, source_delta_to_crop, CropAspect, CropHandle, CropSettings, SourceSize,
};
use std::ffi::{c_char, CStr};

fn geometry(
    json: &[u8],
    source: SourceSize,
    action: i32,
    handle: i32,
    dx: f64,
    dy: f64,
) -> Result<serde_json::Value, String> {
    if json.len() > 65536 {
        return Err("裁剪 JSON 过大".into());
    }
    let crop: serde_json::Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let start = crate::parameter_document::typed_params(&serde_json::json!({"crop":crop}))
        .map_err(|e| e.to_string())?.crop;
    let crop = match action {
        0 => {
            start.frame(source)?;
            start
        }
        1 => start.constrained(source)?,
        2 => start.rotate_quarter(true, source)?,
        3 => start.rotate_quarter(false, source)?,
        4 => {
            start.frame(source)?;
            if !dx.is_finite() || !dy.is_finite() {
                return Err("无效拖动坐标".into());
            }
            let handle = match handle {
                0 => CropHandle::Move,
                1 => CropHandle::NorthWest,
                2 => CropHandle::North,
                3 => CropHandle::NorthEast,
                4 => CropHandle::East,
                5 => CropHandle::SouthEast,
                6 => CropHandle::South,
                7 => CropHandle::SouthWest,
                8 => CropHandle::West,
                _ => return Err("无效裁剪控制点".into()),
            };
            drag_crop(
                start,
                handle,
                source_delta_to_crop([dx, dy], source, start.straighten),
                source,
            )?
        }
        _ => return Err("无效裁剪操作".into()),
    };
    let frame = crop.frame(source)?;
    // Handle identity follows rect axes, regardless of output turns or flips.
    let physical = CropSettings {
        quarter_turns: 0,
        flip_h: false,
        flip_v: false,
        aspect: CropAspect::Free,
        ..crop
    }
    .frame(source)?;
    let handles: Vec<[f64; 2]> = [
        [0., 0.],
        [0.5, 0.],
        [1., 0.],
        [1., 0.5],
        [1., 1.],
        [0.5, 1.],
        [0., 1.],
        [0., 0.5],
    ]
    .into_iter()
    .map(|p| {
        let q = physical.output_to_source(p);
        [q[0] / source.width as f64, q[1] / source.height as f64]
    })
    .collect();
    let (width, height) = frame.native_size();
    Ok(serde_json::json!({"crop":crop, "affine":frame.affine,
        "nativeSize":[width,height], "handles":handles}))
}

/// # Safety
/// JSON must point to readable NUL-terminated UTF-8; response must point to
/// `capacity` writable bytes. Buffers must not overlap. No retained pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pm_crop_geometry_json(
    crop_json: *const c_char,
    source_width: u32,
    source_height: u32,
    action: i32,
    handle: i32,
    dx: f64,
    dy: f64,
    response: *mut c_char,
    capacity: usize,
) -> i32 {
    if response.is_null() {
        return -1;
    }
    if capacity < 8192 {
        return -2;
    }
    let result = if crop_json.is_null() {
        Err("缺少裁剪 JSON".into())
    } else {
        geometry(
            unsafe { CStr::from_ptr(crop_json) }.to_bytes(),
            SourceSize {
                width: source_width,
                height: source_height,
            },
            action,
            handle,
            dx,
            dy,
        )
    };
    let (status, value) = match result {
        Ok(value) => (0, value),
        Err(error) => (-1, serde_json::json!({"error":error})),
    };
    let bytes = value.to_string().into_bytes();
    if bytes.len() + 1 > capacity {
        return -2;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), response.cast::<u8>(), bytes.len());
        response.add(bytes.len()).write(0);
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> SourceSize {
        SourceSize {
            width: 600,
            height: 400,
        }
    }
    fn call(crop: CropSettings, action: i32, handle: i32, dx: f64, dy: f64) -> serde_json::Value {
        geometry(
            &serde_json::to_vec(&crop).unwrap(),
            source(),
            action,
            handle,
            dx,
            dy,
        )
        .unwrap()
    }
    #[test]
    fn geometry_roundtrip_and_output_turns() {
        let crop = CropSettings {
            rect: crate::crop::CropRect {
                x: 0.2,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            },
            straighten: 12.,
            flip_h: true,
            ..Default::default()
        };
        let value = call(crop, 0, 0, 0., 0.);
        assert_eq!(value["nativeSize"], serde_json::json!([300, 200]));
        let rotated = call(crop, 2, 0, 0., 0.);
        assert_eq!(rotated["nativeSize"], serde_json::json!([200, 300]));
        assert_eq!(value["handles"], rotated["handles"]);
        let flipped = call(
            CropSettings {
                flip_h: false,
                flip_v: true,
                ..crop
            },
            0,
            0,
            0.,
            0.,
        );
        assert_eq!(value["handles"], flipped["handles"]);
        assert_ne!(value["affine"], flipped["affine"]);
    }
    #[test]
    fn drag_uses_source_delta_in_straighten_frame() {
        let crop = CropSettings {
            rect: crate::crop::CropRect {
                x: 0.25,
                y: 0.25,
                width: 0.3,
                height: 0.3,
            },
            straighten: 30.,
            ..Default::default()
        };
        let value = call(crop, 4, 0, 0.01, 0.);
        let moved: CropSettings = serde_json::from_value(value["crop"].clone()).unwrap();
        let delta = source_delta_to_crop([0.01, 0.], source(), 30.);
        assert!((moved.rect.x - crop.rect.x - delta[0]).abs() < 1e-9);
        assert!((moved.rect.y - crop.rect.y - delta[1]).abs() < 1e-9);
        assert!(moved.within_image(source()));
    }
    #[test]
    fn invalid_inputs_and_buffers_are_rejected() {
        assert!(geometry(
            b"{}",
            SourceSize {
                width: 0,
                height: 400
            },
            0,
            0,
            0.,
            0.
        )
        .is_err());
        assert!(geometry(b"{}", source(), 4, 9, 0., 0.).is_err());
        assert!(geometry(b"{}", source(), 4, 0, f64::NAN, 0.).is_err());
        let mut buffer = [0i8; 8192];
        unsafe {
            assert_eq!(
                pm_crop_geometry_json(
                    std::ptr::null(),
                    600,
                    400,
                    0,
                    0,
                    0.,
                    0.,
                    buffer.as_mut_ptr(),
                    1
                ),
                -2
            );
            assert_eq!(
                pm_crop_geometry_json(
                    std::ptr::null(),
                    600,
                    400,
                    0,
                    0,
                    0.,
                    0.,
                    buffer.as_mut_ptr(),
                    8192
                ),
                -1
            );
        }
        assert!(unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_str()
            .unwrap()
            .contains("error"));
    }
    #[test]
    fn encoded_exif_dimensions_are_oriented_once() {
        for exif in 1..=8 {
            let oriented = SourceSize::from_encoded(600, 400, exif).unwrap();
            let value = geometry(b"{}", oriented, 0, 0, 0., 0.).unwrap();
            let expected = if exif < 5 { [600, 400] } else { [400, 600] };
            assert_eq!(value["nativeSize"], serde_json::json!(expected));
        }
    }
}
