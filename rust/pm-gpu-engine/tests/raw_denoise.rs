use pm_gpu_engine::{aux::raw_denoise, uniforms::raw_denoise as raw_uniform};
#[path = "raw_denoise/cases.rs"]
mod cases;
#[path = "raw_denoise/gpu.rs"]
mod gpu;
use raw_denoise::*;
#[test]
fn metadata_contract_rejects_stride_cfa_crop_black_nan_and_invalid_roi() {
    let c = cases::cases().remove(0);
    let valid = || PreparedRaw::new(c.descriptor, &c.metadata, c.roi);
    assert!(valid().is_ok());
    let mut d = c.descriptor;
    d.row_stride_bytes += 2;
    d.byte_len = d.row_stride_bytes * u64::from(d.height);
    assert!(PreparedRaw::new(d, &c.metadata, c.roi).is_err());
    let mut m = c.metadata.clone();
    m.cfa_channels[0][0] = 2;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.white_level = m.black;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.daylight_wb[0] = f32::NAN;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.rgb_cam[1][2] = f32::INFINITY;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.crop[2] = c.descriptor.width + 1;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.black_pattern.pop();
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    m = c.metadata.clone();
    m.orientation = 8;
    assert!(PreparedRaw::new(c.descriptor, &m, c.roi).is_err());
    assert!(PreparedRaw::new(c.descriptor, &c.metadata, [0, 0, 1025, 1]).is_err());
    assert!(PreparedRaw::new(c.descriptor, &c.metadata, [0, 0, 0, 1]).is_err());
}
#[test]
fn resource_peak_depends_on_roi_not_sensor_and_covers_every_owned_buffer() {
    let c = cases::cases().remove(0);
    let small = PreparedRaw::new(c.descriptor, &c.metadata, [0, 0, 16, 16]).unwrap();
    let mut d = c.descriptor;
    d.width = 10000;
    d.height = 10000;
    d.row_stride_bytes = 20000;
    d.byte_len = 200000000;
    let mut m = c.metadata.clone();
    m.crop = [0, 0, 10000, 10000];
    let big = PreparedRaw::new(d, &m, [6000, 7000, 16, 16]).unwrap();
    let p = big.resource_plan();
    assert_eq!(p.total_bytes, small.resource_plan().total_bytes);
    assert_eq!(
        p.total_bytes,
        p.raw_bytes
            + p.pattern_bytes
            + p.input_bytes
            + p.prediction_bytes
            + p.finished_bytes
            + p.accumulator_bytes
            + p.base_bytes
            + p.cleaned_bytes
            + p.blended_bytes
            + p.scratch_bytes
    );
    let max = PreparedRaw::new(d, &m, [0, 0, 1024, 1024]).unwrap();
    assert!(
        max.resource_plan().total_bytes + max.resource_plan().readback_bytes < 128 * 1024 * 1024
    );
    assert!(big.tile_indices().len() <= 9);
    assert_eq!(std::mem::size_of::<raw_uniform::RawDenoiseUniform>(), 192);
}
#[test]
fn standalone_raw_shaders_are_exactly_the_declared_components() {
    for (name, source) in SHADER_COMPONENTS.iter().zip(shader_sources()) {
        let disk = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/shaders")
                .join(name),
        )
        .unwrap();
        assert_eq!(source, disk);
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
