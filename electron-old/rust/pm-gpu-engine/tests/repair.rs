use pm_gpu_engine::aux::repair;
#[path = "repair/cases.rs"]
mod cases;
#[path = "repair/composition.rs"]
mod composition;
#[path = "repair/gpu.rs"]
mod gpu;
#[path = "repair/source_reader.rs"]
mod source_reader;
use cases::{operation, EPOCH};
use pm_render_contract::{build_inpaint_bundle, InpaintBundlePatch};
use repair::*;

#[test]
fn prepared_reuses_domain_validation_and_rejects_stale_geometry() {
    let op = operation();
    let prepared = PreparedRepair::new(EPOCH, [96, 80], RepairTask::Patch(op.clone())).unwrap();
    assert_eq!(prepared.epoch(), EPOCH);
    assert_eq!(prepared.output_extent(), [38, 34]);
    assert_eq!(std::mem::size_of::<uniforms::RepairParams>(), 128);
    assert!(PreparedRepair::new(
        RepairEpoch {
            inpaint_revision: 10,
            ..EPOCH
        },
        [96, 80],
        RepairTask::Patch(op.clone())
    )
    .is_err());
    let mut bad = op.clone();
    bad.radius = f32::NAN;
    assert!(PreparedRepair::new(EPOCH, [96, 80], RepairTask::Patch(bad)).is_err());
    let mut bad = op;
    bad.rect = [95, 0, 2, 2];
    assert!(PreparedRepair::new(EPOCH, [96, 80], RepairTask::Patch(bad)).is_err());
}
#[test]
fn atlas_later_rect_wins_even_when_transparent_and_source_alpha_is_not_coverage() {
    let rgba = vec![[0.25, 0.5, 0.75, 1.0]; 96 * 80];
    let source = LinearSource::new(EPOCH, 96, 80, &rgba).unwrap();
    let opaque = [255, 0, 0, 255].repeat(8 * 8);
    let transparent = [0, 0, 0, 0].repeat(4 * 4);
    let built = build_inpaint_bundle(
        96,
        80,
        EPOCH.source_revision,
        &[
            InpaintBundlePatch {
                source_rect: [1, 1, 8, 8],
                rgba: &opaque,
            },
            InpaintBundlePatch {
                source_rect: [3, 3, 4, 4],
                rgba: &transparent,
            },
        ],
    )
    .unwrap();
    let descriptor = built
        .mapping_descriptor(EPOCH.source_id, EPOCH.inpaint_revision)
        .unwrap();
    let accepted = AcceptedRepairs::new(EPOCH, descriptor, &built.bytes).unwrap();
    let p = PreparedRepair::new(EPOCH, [96, 80], RepairTask::Preview([0, 0, 10, 10])).unwrap();
    let samples = gather(
        &p,
        &source,
        Some(&accepted),
        None,
        p.resource_plan().total_bytes,
    )
    .unwrap();
    assert_eq!(samples[0].base, [0.25, 0.5, 0.75, 0.0]);
    assert_eq!(samples[2 * 10 + 2].base, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(samples[4 * 10 + 4].base, [0.25, 0.5, 0.75, 0.0]);
    assert!(gather(
        &p,
        &source,
        Some(&accepted),
        None,
        p.resource_plan().total_bytes - 1
    )
    .is_err());
    let stale = LinearSource::new(
        RepairEpoch {
            source_revision: 8,
            ..EPOCH
        },
        96,
        80,
        &rgba,
    )
    .unwrap();
    assert!(gather(&p, &stale, Some(&accepted), None, MAX_TRACKED_BYTES).is_err());
}
#[test]
fn all_fixture_plans_fit_and_no_work_mutates_source_or_epoch() {
    for c in cases::cases() {
        let p = PreparedRepair::new(EPOCH, [c.width, c.height], c.task.clone()).unwrap();
        let source = LinearSource::new(EPOCH, c.width, c.height, &c.source).unwrap();
        let before = c.source.clone();
        let gathered = gather(&p, &source, None, c.display.as_deref(), MAX_TRACKED_BYTES).unwrap();
        assert_eq!(gathered.len() as u64 * 32, p.resource_plan().gather_bytes);
        assert_eq!(source.epoch(), EPOCH);
        assert_eq!(c.source, before);
    }
    // Native preview can be huge, but this plugin must reject before allocation.
    assert!(
        PreparedRepair::new(EPOCH, [4096, 8192], RepairTask::Preview([0, 0, 4096, 6000])).is_err()
    );
}
#[test]
fn maximum_task_plans_and_composition_grants_preserve_epochs() {
    let diagnostic = pm_render_contract::RemoveDiagnostic {
        source_id: EPOCH.source_id,
        source_revision: EPOCH.source_revision,
        inpaint_revision: EPOCH.inpaint_revision,
        width: 2048,
        height: 2048,
        sensitivity: 100,
        visualize: true,
    };
    let prepared = PreparedRepair::new(EPOCH, [96, 80], RepairTask::Visualize(diagnostic)).unwrap();
    let plan = prepared.resource_plan();
    assert_eq!(plan.total_bytes, 369098888);
    assert_eq!(
        plan.total_bytes,
        plan.buffers().iter().sum::<u64>() + plan.readback_bytes + plan.uniform_bytes
    );
    assert_eq!(plan.gather_bytes, 128 * 1024 * 1024);
    assert!(plan.validate_allowance(plan.total_bytes - 1).is_err());
    assert!(plan.validate_allowance(MAX_TRACKED_BYTES + 1).is_err());
    let cleared = RepairEpoch {
        inpaint_revision: EPOCH.inpaint_revision + 1,
        ..EPOCH
    };
    let bundle = build_inpaint_bundle(96, 80, EPOCH.source_revision, &[]).unwrap();
    let descriptor = bundle
        .mapping_descriptor(cleared.source_id, cleared.inpaint_revision)
        .unwrap();
    let accepted = AcceptedRepairs::new(cleared, descriptor, &bundle.bytes).unwrap();
    assert!(AcceptedRepairs::new(EPOCH, descriptor, &bundle.bytes).is_err());
    let composition = PreparedComposition::new(&accepted, [2048, 2048], 35.0).unwrap();
    assert_eq!(composition.resource_plan().total_bytes, 218104912);
    let larger = PreparedComposition::new(&accepted, [3072, 3072], 35.0).unwrap();
    let required = larger.resource_plan().total_bytes;
    assert!(required > MAX_TRACKED_BYTES);
    let mut short = pm_gpu_engine::texture_pool::TexturePool::new(required - 1);
    assert!(short.reserve_external(required).is_err());
    assert_eq!(short.allocated_bytes(), 0);
    let mut exact = pm_gpu_engine::texture_pool::TexturePool::new(required);
    let charge = exact.reserve_external(required).unwrap();
    assert_eq!(exact.allocated_bytes(), required);
    drop(charge);
    assert_eq!(exact.allocated_bytes(), 0);
    let rgba = vec![[0.25, 0.5, 0.75, 1.0]; 96 * 80];
    let source = LinearSource::new(cleared, 96, 80, &rgba).unwrap();
    let old = PreparedRepair::new(EPOCH, [96, 80], RepairTask::Preview([0, 0, 2, 2])).unwrap();
    assert!(gather(&old, &source, Some(&accepted), None, MAX_TRACKED_BYTES).is_err());
    let current =
        PreparedRepair::new(cleared, [96, 80], RepairTask::Preview([0, 0, 2, 2])).unwrap();
    let gathered = gather(&current, &source, Some(&accepted), None, MAX_TRACKED_BYTES).unwrap();
    assert!(gathered
        .iter()
        .all(|pixel| pixel.base == [0.25, 0.5, 0.75, 0.0]));
    assert_eq!(source.epoch(), cleared);
}
#[test]
fn public_shader_sources_are_exact_standalone_components() {
    for (name, source) in SHADER_COMPONENTS.iter().zip(shader_sources()) {
        assert_eq!(
            std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("src/shaders")
                    .join(name)
            )
            .unwrap(),
            source
        );
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert!(source.lines().count() < 350);
    }
}
