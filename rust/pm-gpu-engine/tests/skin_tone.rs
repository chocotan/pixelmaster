use graph::node::RenderPassNode;
use pm_gpu_engine::passes::skin_tone;
pub use pm_gpu_engine::uniforms::skin;
use pm_gpu_engine::{aux, graph, lut_registry, texture_pool, GpuContext};
use skin_tone::*;
mod skin_tone_tests {
    pub mod bins;
    pub mod fixtures;
    pub mod formats;
    pub mod gpu;
    pub mod precision;
    pub mod statistics;
}
use std::{path::PathBuf, process::Command};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn skin_assets_and_uniform_layout_are_pinned_to_current_production() {
    use sha2::{Digest, Sha256};
    let mut count = 0;
    for id in lut_registry::ALL_LUTS {
        let meta = id.metadata();
        if !meta.name.starts_with("skin-") {
            continue;
        }
        assert_eq!(id.source().len(), meta.source_bytes);
        assert_eq!(
            format!("{:x}", Sha256::digest(id.source())),
            meta.sha256,
            "{}",
            meta.name
        );
        count += 1;
    }
    assert_eq!(count, 15);
    assert_eq!(std::mem::size_of::<skin::SkinToneUniform>(), 224);
    assert_eq!(std::mem::align_of::<skin::SkinToneUniform>(), 4);
    assert_eq!(std::mem::offset_of!(skin::SkinToneUniform, curve_rows), 208);
}

#[test]
fn typed_controls_identity_thresholds_and_required_statistics() {
    assert!(SkinToneParams::default().is_identity());
    let mut p = SkinToneParams {
        whiten: 0.1,
        ..Default::default()
    };
    assert!(p.is_identity());
    p.whiten = 0.1001;
    assert!(!p.is_identity());
    p.whiten = f32::NAN;
    assert!(p.validate().is_err());
    p.whiten = 101.;
    assert!(p.validate().is_err());
    p.whiten = 0.;
    p.temperature = -100.;
    assert!(p.validate().is_ok());
    assert!(!p.is_identity());
    assert!(SkinPreset::try_from(9).is_err());
    for value in [f32::NAN, f32::INFINITY, -1., 256.] {
        assert!(SkinToneStats::new(value).is_err());
    }
    let p = SkinToneParams {
        translucency: 50.,
        ..Default::default()
    };
    assert!(p.needs_stats());
    assert!(p.pack(None).is_err());
}

#[test]
fn translucency_bins_follow_degree_table_and_scene_mean_knots() {
    assert_eq!(skin::translucency(0., 160.), (0, 18, [0., 0., 0.]));
    assert_eq!(skin::translucency(50., 160.), (1, 11, [1., 0., 25.]));
    assert_eq!(skin::translucency(90., 160.), (2, 5, [2., 0., 49.]));
    assert_eq!(skin::translucency(100., 160.), (2, 3, [2., -5., 55.]));
    assert_eq!(skin::translucency(100., 180.), (2, 3, [2., -5., 50.]));
    assert_eq!(skin::translucency(100., 255.), (2, 3, [2., -5., 44.]));
    assert_eq!(skin::translucency(100., 0.), skin::translucency(100., 160.));
    for degree in 0..=100 {
        let (b, c, hsl) = skin::translucency(degree as f32, 130.);
        assert!(b <= 2 && (3..=18).contains(&c));
        assert!(hsl.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn native_f32_reassociation_precedes_integer_translucency_floor() {
    for (degree, mean, expected) in [
        (75.0, 140.0, 42.0),
        (57.5, 160.0, 30.0),
        (19.0, 180.0, 9.0),
        (49.0, 188.0, 23.0),
    ] {
        assert_eq!(skin::translucency(degree, mean).2[2], expected);
    }
}

#[test]
fn shader_is_a_complete_valid_module_with_zero_lut_entrypoint() {
    let source = include_str!("../src/shaders/s4_skin_tone.wgsl");
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 2);
}
