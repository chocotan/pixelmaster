pub use pm_gpu_engine::aux;
use pm_gpu_engine::aux::custom_mask;
mod custom_mask_cases;
use custom_mask::*;
use pm_render_contract::{
    CustomMaskComponent, CustomMaskGeometry, CustomMaskOperation, MAX_CUSTOM_MASK_COMPONENTS,
    MAX_CUSTOM_MASK_POINTS, MAX_CUSTOM_MASK_PRIMITIVES,
};

#[test]
fn shaders_validate_actual_production_modules_and_uniform_sizes() {
    for (name, source) in SHADER_COMPONENTS.iter().zip(shader_sources()) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/shaders")
            .join(name);
        assert_eq!(source, std::fs::read_to_string(path).unwrap());
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(module.entry_points[0].workgroup_size, [8, 8, 1]);
        for (_, variable) in module
            .global_variables
            .iter()
            .filter(|(_, v)| v.space == naga::AddressSpace::Uniform)
        {
            match module.types[variable.ty].inner {
                naga::TypeInner::Struct { span, .. } => assert!(span <= 512),
                _ => panic!("uniform is not an explicit struct"),
            }
        }
    }
}
#[test]
fn contract_limits_resource_plans_keys_and_missing_semantics() {
    for c in custom_mask_cases::cases() {
        let p = PreparedMask::new(&c.request, u64::from(c.semantics.is_some())).unwrap();
        let semantics = c
            .semantics
            .as_ref()
            .map(|(w, h, _)| aux::local_controls::MaskMetadata {
                width: *w,
                height: *h,
                channels: 68,
            });
        let plan = p.resource_plan(semantics).unwrap();
        assert_eq!(plan.bank_bytes, p.metadata().byte_len().unwrap());
        assert!(
            plan.scratch_bytes <= MAX_CUSTOM_MASK_PRIMITIVES as u64 * 64 + 256 + 32 + 48 + 4
        );
        if c.request.document.requires_semantics() {
            assert!(PreparedMask::new(&c.request, 0).is_err());
            assert!(p.resource_plan(None).is_err());
        }
        let mut changed = c.request.clone();
        changed.document.slots[7].invert = !changed.document.slots[7].invert;
        let q = PreparedMask::new(&changed, 1).unwrap();
        assert_ne!(p.key().controls_hash, q.key().controls_hash);
        assert_ne!(p.key(), PreparedMask::new(&c.request, 2).unwrap().key());
    }
    let mut c = custom_mask_cases::cases().remove(0);
    c.request.document.slots[0].components = vec![CustomMaskComponent {
        operation: CustomMaskOperation::Add,
        geometry: CustomMaskGeometry::Brush {
            points: vec![[0.5, 0.5]; MAX_CUSTOM_MASK_POINTS + 1],
            radius: 0.1,
            feather: 0.5,
            density: 1.0,
        },
    }];
    assert!(PreparedMask::new(&c.request, 0).is_err());
    c.request.document.slots[0].components =
        vec![c.request.document.slots[0].components[0].clone(); MAX_CUSTOM_MASK_COMPONENTS + 1];
    assert!(PreparedMask::new(&c.request, 0).is_err());
    c.request.document.slots[0].components.clear();
    c.request.document.slots[0].amount = f32::NAN;
    assert!(PreparedMask::new(&c.request, 0).is_err());
    c.request.document.slots[0].amount = 1.0;
    c.request.document.slots[0].components = vec![CustomMaskComponent {
        operation: CustomMaskOperation::Add,
        geometry: CustomMaskGeometry::LuminanceRange {
            lower: 0.0,
            upper: 1.0,
            feather: 0.0,
            density: 1.0,
        },
    }];
    c.request.source_width = 10000;
    c.request.source_height = 10000;
    let p = PreparedMask::new(&c.request, 0).unwrap();
    assert_eq!(p.source_extent(), (1024, 1024));
    assert_eq!(
        p.resource_plan(None).unwrap().source_bytes,
        16 * 1024 * 1024
    );
    assert!(gather_source(&p, &[], c.encoding).is_err());
}
#[test]
fn gather_uses_original_nearest_samples_not_average_mips() {
    for c in custom_mask_cases::cases()
        .into_iter()
        .filter(|c| c.name.starts_with("original-gather"))
    {
        let p = PreparedMask::new(&c.request, 0).unwrap();
        let gathered = gather_source(&p, &c.source, c.encoding).unwrap();
        let (w, h) = p.source_extent();
        for (x, y) in [(0, 0), (1, 1), (511, 35), (w - 1, h - 1)] {
            let ix = (((x as f32 + 0.5) * c.request.source_width as f32 / w as f32).floor() as u32)
                .min(c.request.source_width - 1);
            let iy = (((y as f32 + 0.5) * c.request.source_height as f32 / h as f32).floor()
                as u32)
                .min(c.request.source_height - 1);
            let offset = ((iy * c.request.source_width + ix) * 8) as usize;
            let raw = half::f16::from_le_bytes([c.source[offset], c.source[offset + 1]]).to_f32();
            let expected = if c.encoding == pm_render_contract::SourceEncoding::GammaSrgb {
                if raw <= 0.04045 {
                    raw / 12.92
                } else {
                    ((raw + 0.055) / 1.055).powf(2.4)
                }
            } else {
                raw
            };
            assert!((gathered[(y * w + x) as usize][0] - expected).abs() <= 0.0001);
        }
    }
}
