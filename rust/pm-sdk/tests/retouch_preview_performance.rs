use pm_sdk::{Backend, PreviewOptions, Recipe, SdkConfig, Session};
use std::{path::PathBuf, time::Instant};

#[test]
#[ignore = "requires local retouch artifacts, a compatible wgpu device, ORT and PM_RETOUCH_PERFORMANCE_OUTPUT"]
fn large_source_previews_reuse_small_endpoints_across_sliders_and_comparison() -> anyhow::Result<()>
{
    let root = PathBuf::from(std::env::var("PM_RETOUCH_PERFORMANCE_OUTPUT")?);
    std::fs::create_dir_all(&root)?;
    let mut config = SdkConfig::from_environment()?;
    config.backend = Backend::Cpu;
    config.cache_dir = None;
    let mut session = Session::new(config)?;
    let photo = PathBuf::from(std::env::var("PM_RETOUCH_TEST_IMAGE")?);
    session.open(&photo)?;
    let options = PreviewOptions {
        max_width: 2048,
        max_height: 2048,
        neutral_compare: false,
    };
    let mut recipe = Recipe::default();
    recipe.params.exposure = 0.25;
    recipe.local_curves.insert(0, recipe.curves.clone());
    recipe.local_curves.insert(2, recipe.curves.clone());
    let zero = session.render_preview(&recipe, options)?;
    assert_eq!(
        zero.width.max(zero.height),
        2048,
        "large fixture should fill the requested preview edge"
    );
    recipe.params.retouch_textured_smooth = 43.0;
    recipe.params.retouch_neutral_gray = 57.0;
    recipe.params.retouch_blemish = 37.0;
    let start = Instant::now();
    let first = session.render_preview(&recipe, options)?;
    let cold_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((first.width, first.height), (zero.width, zero.height));
    let executions = |session: &Session| {
        session
            .last_execution_contract()
            .stage_providers
            .iter()
            .filter(|r| {
                r.stage_id.starts_with("Retouch/")
                    && !matches!(
                        r.execution_provider.as_str(),
                        "Cached" | "NoOp" | "Identity"
                    )
            })
            .map(|r| r.stage_id.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        executions(&session),
        [
            "Retouch/FaceBlemish",
            "Retouch/FaceTexturedSmooth",
            "Retouch/FaceNeutralGrayFlat"
        ]
    );
    let repeat = session.render_preview(&recipe, options)?;
    assert_eq!(repeat.rgba, first.rgba);
    assert!(
        executions(&session).is_empty(),
        "a cached preview must not report the previous frame's model executions"
    );
    let start = Instant::now();
    let mut timings = Vec::new();
    for i in 0..8 {
        // A fresh JSON parse reproduces the NAPI HashMap initialization on every request.
        let mut next: Recipe = serde_json::from_str(&serde_json::to_string(&recipe)?)?;
        next.params.retouch_neutral_gray = 10.0 + i as f32 * 10.0;
        let t = Instant::now();
        let frame = session.render_preview(&next, options)?;
        timings.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            executions(&session),
            Vec::<String>::new(),
            "slider {i} evicted endpoints"
        );
        assert_eq!((frame.width, frame.height), (first.width, first.height));
        let before = session.render_preview(
            &next,
            PreviewOptions {
                neutral_compare: true,
                ..options
            },
        )?;
        assert_eq!((before.width, before.height), (first.width, first.height));
        assert!(
            executions(&session).is_empty(),
            "neutral comparison ran inference"
        );
    }
    let slider_and_compare_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut off = recipe.clone();
    off.params.retouch_textured_smooth = 0.0;
    off.params.retouch_neutral_gray = 0.0;
    off.params.retouch_blemish = 0.0;
    assert_eq!(session.render_preview(&off, options)?.rgba, zero.rgba);
    let start = Instant::now();
    let region = session.render_region(&recipe, 128, 144, 256, 272, false)?;
    let region_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((region.width, region.height), (256, 272));
    let region_events = executions(&session).len();
    let start = Instant::now();
    session.render_preview(&recipe, options)?;
    let after_region_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        executions(&session).is_empty(),
        "region evicted preview endpoints"
    );
    let mut upstream = recipe.clone();
    upstream.params.retouch_textured_smooth += 1.0;
    session.render_preview(&upstream, options)?;
    assert_eq!(
        executions(&session),
        ["Retouch/FaceNeutralGrayFlat"],
        "changing textured strength reruns only downstream neutral gray"
    );
    upstream.params.retouch_blemish += 1.0;
    session.render_preview(&upstream, options)?;
    assert_eq!(
        executions(&session),
        ["Retouch/FaceTexturedSmooth", "Retouch/FaceNeutralGrayFlat"],
        "changing blemish strength reruns textured and neutral gray, not blemish itself"
    );
    timings.sort_by(f64::total_cmp);
    std::fs::write(
        root.join("preview-performance.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "status":"passed","photo":photo,"preview_width":first.width,"preview_height":first.height,
            "cold_three_models_ms":cold_ms,"cached_slider_median_ms":timings[timings.len()/2],
            "eight_slider_and_compare_ms":slider_and_compare_ms,"region_ms":region_ms,
            "preview_after_region_ms":after_region_ms,"preview_inferences_before_region":3,
            "region_inferences":region_events,"cascade_order":["blemish","textured","neutral_gray"],"upstream_cache_tests":true
        }))?,
    )?;
    Ok(())
}
