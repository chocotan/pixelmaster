use crate::{
    aux::repair::RepairEpoch, texture_pool::TexturePool, SourceEncoding, WgpuRenderEngine,
};
#[test]
#[ignore = "GPU; exact coexisting old/new atlas and source budget rollback through public repair APIs"]
fn accepted_atlas_budget_rollback_trim_replay_and_source_failure() {
    let engine = WgpuRenderEngine::new().unwrap();
    engine.inner.lock().unwrap().pool = TexturePool::new(32 * 1024);
    let source: Vec<_> = (0..8 * 8)
        .flat_map(|_| {
            [0.1, 0.2, 0.3, 0.5]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine
        .load_source(8, 8, &source, SourceEncoding::LinearSrgb)
        .unwrap();
    let epoch = |engine: &WgpuRenderEngine| {
        let (source_id, source_revision, inpaint_revision) = engine.repair_state().unwrap();
        RepairEpoch {
            source_id,
            source_revision,
            inpaint_revision,
        }
    };
    let original = epoch(&engine);
    assert_eq!(original.inpaint_revision, 0);
    assert!(engine
        .inner
        .lock()
        .unwrap()
        .sidecars
        .repair_host()
        .is_none());
    let patch = vec![([0, 0, 8, 8], [210, 70, 33, 255].repeat(64), true)];
    engine.replace_inpaint_patches(original, &patch).unwrap();
    let accepted = epoch(&engine);
    let bytes = engine.resident_gpu_bytes().unwrap();
    let old = engine.repaired_source_preview([0, 0, 8, 8]).unwrap();
    assert!(old.chunks_exact(4).all(|p| p[3] == 255));
    let error = engine
        .replace_inpaint_patches(
            accepted,
            &[([0, 0, 8, 8], [30, 170, 80, 255].repeat(64), true)],
        )
        .unwrap_err();
    assert!(error.to_string().contains("budget"), "{error}");
    assert_eq!(epoch(&engine), accepted);
    assert_eq!(engine.inpaint_patches_snapshot().unwrap(), patch);
    assert_eq!(engine.resident_gpu_bytes().unwrap(), bytes);
    assert_eq!(engine.repaired_source_preview([0, 0, 8, 8]).unwrap(), old);
    assert!(engine.replace_inpaint_patches(original, &patch).is_err());
    let candidate: Vec<_> = (0..64 * 64)
        .flat_map(|_| {
            [0.7, 0.4, 0.2, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    assert!(engine
        .load_source(64, 64, &candidate, SourceEncoding::LinearSrgb)
        .is_err());
    assert_eq!(epoch(&engine), accepted);
    assert_eq!(engine.inpaint_patches_snapshot().unwrap(), patch);
    let diagnostic = pm_render_contract::RemoveDiagnostic {
        source_id: accepted.source_id,
        source_revision: accepted.source_revision,
        inpaint_revision: accepted.inpaint_revision,
        width: 2048,
        height: 2048,
        sensitivity: 88,
        visualize: false,
    };
    assert!(engine.remove_diagnostics(&diagnostic, None).is_err());
    assert_eq!(epoch(&engine), accepted);
    assert_eq!(engine.inpaint_patches_snapshot().unwrap(), patch);
    engine.trim_vram(true).unwrap();
    assert_eq!(engine.repaired_source_preview([0, 0, 8, 8]).unwrap(), old);
    let current = epoch(&engine);
    engine.replace_inpaint_patches(current, &[]).unwrap();
    assert!(engine
        .repaired_source_preview([0, 0, 8, 8])
        .unwrap()
        .chunks_exact(4)
        .all(|p| p[3] == 0));
    engine
        .replace_inpaint_patches(epoch(&engine), &patch)
        .unwrap();
    assert_eq!(engine.repaired_source_preview([0, 0, 8, 8]).unwrap(), old);
    assert!(engine.resident_gpu_bytes().unwrap() <= 32 * 1024);
    assert!(engine.peak_gpu_bytes().unwrap() <= 32 * 1024);
}
#[test]
#[ignore = "GPU; real device-loss callback must leave accepted source/repair publication unchanged"]
fn lost_device_preserves_host_document_and_rejects_new_publication() {
    let engine = WgpuRenderEngine::new().unwrap();
    let source: Vec<_> = (0..8 * 8)
        .flat_map(|_| {
            [0.1, 0.2, 0.3, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine
        .load_source(8, 8, &source, SourceEncoding::LinearSrgb)
        .unwrap();
    let (source_id, source_revision, inpaint_revision) = engine.repair_state().unwrap();
    let first = RepairEpoch {
        source_id,
        source_revision,
        inpaint_revision,
    };
    let patch = vec![([0, 0, 8, 8], [70, 140, 190, 255].repeat(64), true)];
    engine.replace_inpaint_patches(first, &patch).unwrap();
    let saved = engine.repair_state().unwrap();
    engine.context.device.destroy();
    engine.context.device.poll(wgpu::Maintain::Wait);
    assert!(engine.context.check().is_err());
    let epoch = RepairEpoch {
        source_id: saved.0,
        source_revision: saved.1,
        inpaint_revision: saved.2,
    };
    assert!(engine.replace_inpaint_patches(epoch, &[]).is_err());
    assert!(engine
        .load_source(8, 8, &source, SourceEncoding::LinearSrgb)
        .is_err());
    assert_eq!(engine.repair_state().unwrap(), saved);
    assert_eq!(engine.inpaint_patches_snapshot().unwrap(), patch);
}
