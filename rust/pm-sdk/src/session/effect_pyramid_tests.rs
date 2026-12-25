use super::*;

#[test]
fn auxiliary_state_blocks_publication_without_blocking_the_render_path() {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8/effect-cache");
    fs::create_dir_all(&root).unwrap();
    let directory = tempfile::tempdir_in(root).unwrap();
    session.cache_hub = Arc::new(cache_hub::SessionCacheHub::new(Some(directory.path())));
    session.doc.source_sha256 = Some([3; 32]);
    let recipe = Recipe::default();
    session.doc.has_unkeyed_auxiliary_state = true;
    session.publish_effect_pyramid_async(&recipe, 7, 256, 256, &vec![0; 256 * 256 * 4]);
    assert!(session.last_pyramid_digest.is_none());
    session.doc.has_unkeyed_auxiliary_state = false;
    session.doc.remove_ops_digest = [4; 32];
    session.publish_effect_pyramid_async(&recipe, 7, 256, 256, &[]);
    assert!(session.last_pyramid_digest.is_none());
    session.doc.remove_ops_digest = [0; 32];
    *session.doc.custom_masks_digest.lock().unwrap() = [5; 32];
    session.publish_effect_pyramid_async(&recipe, 7, 256, 256, &[]);
    assert!(session.last_pyramid_digest.is_none());
}
