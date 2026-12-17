//! Main public API check; actual 100MP execution is a separate product gate.
use engine::{export::moisture_pyramid::*, texture_pool::DEFAULT_TEXTURE_BUDGET};
use pm_gpu_engine as engine;
#[allow(dead_code)]
#[path = "moisture_pyramid/support.rs"]
mod support;

#[test]
fn registered_pyramid_source_and_bounded_100mp_plan() {
    let source = actual_shader_source().unwrap();
    assert_eq!(
        source,
        shader_source_from_components(
            &engine::passes::portrait_beauty::moisture::byte_shader_sources()[0],
        )
        .unwrap(),
    );
    assert!(shader_source_from_components("not production source").is_err());
    assert_eq!(std::mem::size_of::<NativeYuv>(), 8);
    let plan = support::plan(support::epoch(10_000, 10_000), 512);
    let memory = plan.memory_plan().unwrap();
    assert!(memory.texture_bytes + memory.buffer_bytes < DEFAULT_TEXTURE_BUDGET);
    assert_eq!(plan.stages()[0].extent.width, 10_048);
    assert!(plan.stages()[0].extent.pixels() * 8 > DEFAULT_TEXTURE_BUDGET);
    assert!(memory.spool_bytes > 1_000_000_000);
    assert!(memory.host_bytes < 32 * 1024 * 1024);
}
