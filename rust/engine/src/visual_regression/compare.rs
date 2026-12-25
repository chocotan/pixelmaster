use super::*;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualBaselineManifest {
    pub schema_version: u32,
    pub suite: String,
    pub backend: String,
    pub input_sha256: String,
    pub preset_manifest_sha256: String,
    pub width: u32,
    pub height: u32,
    pub authority: VisualAuthorityIdentity,
    pub approval: VisualApproval,
    pub frames: BTreeMap<String, BaselineFrame>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualApproval {
    pub reason: String,
    pub approved_unix_seconds: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineFrame {
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct GoldenMetrics {
    pub changed_pixels: u64,
    pub max_absolute_error: u8,
    pub mae: f64,
    pub rmse: f64,
    pub p95_absolute_error: f64,
    pub p99_absolute_error: f64,
    pub ssim: f64,
    pub delta_e_p95: f64,
    pub delta_e_max: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GoldenResult {
    pub case: String,
    pub passed: bool,
    pub metrics: GoldenMetrics,
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AssertionResult {
    pub id: String,
    pub kind: String,
    pub passed: bool,
    pub score: f64,
    pub threshold_min: Option<f64>,
    pub threshold_max: Option<f64>,
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct VisualReport {
    pub schema_version: u32,
    pub suite: String,
    pub backend: String,
    pub passed: bool,
    pub authority_drift: Vec<String>,
    pub golden: Vec<GoldenResult>,
    pub assertions: Vec<AssertionResult>,
}

#[derive(Clone)]
pub(super) struct LoadedFrame {
    pub(super) image: RgbImage,
}

pub(super) fn load_baseline_manifest(baseline_dir: &Path) -> Result<VisualBaselineManifest> {
    if !validate_directory_if_exists(baseline_dir, "approved baseline directory")? {
        bail!(
            "approved baseline directory is missing: {}",
            baseline_dir.display()
        );
    }
    let manifest_path = baseline_dir.join("baseline-manifest.json");
    validate_regular_file(&manifest_path, "approved baseline manifest")?;
    let baseline: VisualBaselineManifest = serde_json::from_slice(
        &fs::read(&manifest_path)
            .with_context(|| format!("read approved baseline {}", manifest_path.display()))?,
    )
    .context("parse approved baseline manifest")?;
    if baseline.schema_version != VISUAL_BASELINE_SCHEMA_VERSION {
        bail!("approved baseline schema mismatch");
    }
    validate_identifier("baseline suite", &baseline.suite)?;
    validate_identifier("baseline backend", &baseline.backend)?;
    validate_sha256("baseline input_sha256", &baseline.input_sha256)?;
    validate_sha256(
        "baseline preset_manifest_sha256",
        &baseline.preset_manifest_sha256,
    )?;
    validate_authority(&baseline.authority)?;
    if baseline.approval.reason.trim().is_empty() {
        bail!("approved baseline reason must not be empty");
    }
    if baseline.frames.is_empty() {
        bail!("approved baseline contains no frames");
    }
    for (case, frame) in &baseline.frames {
        validate_baseline_filename(case, &frame.file)?;
        validate_sha256("baseline frame sha256", &frame.sha256)?;
        let path = baseline_dir.join(&frame.file);
        validate_regular_file(&path, "approved baseline frame")?;
        if sha256_file(&path)? != frame.sha256 {
            bail!("approved baseline frame hash mismatch: {case}");
        }
    }
    Ok(baseline)
}

pub fn compare_visual_run(
    suite_path: &Path,
    actual_dir: &Path,
    baseline_dir: &Path,
    report_dir: &Path,
    backend: &str,
) -> Result<VisualReport> {
    let loaded = load_visual_suite(suite_path)?;
    let session = load_render_session(actual_dir)?;
    validate_session(&loaded, &session, backend)?;
    let baseline = load_baseline_manifest(baseline_dir)?;
    validate_baseline_binding(&loaded, &session, &baseline, backend)?;
    create_private_dir_new(report_dir)?;

    let actual_frames = load_actual_frames(actual_dir, &session, &loaded.suite)?;
    let assertions = evaluate_assertions(&loaded.suite, &actual_frames)?;
    write_failed_exact_assertion_artifacts(&loaded.suite, &actual_frames, &assertions, report_dir)?;
    let mut golden = Vec::new();
    for case in loaded.suite.cases.iter().filter(|case| case.golden) {
        let actual = actual_frames
            .get(&case.id)
            .with_context(|| format!("missing actual frame {}", case.id))?;
        let baseline_frame = baseline
            .frames
            .get(&case.id)
            .with_context(|| format!("missing baseline frame {}", case.id))?;
        let baseline_path = baseline_dir.join(&baseline_frame.file);
        let reference = load_rgb_bound(
            &baseline_path,
            &baseline_frame.sha256,
            "approved baseline frame",
        )?;
        ensure_same_dimensions(&actual.image, &reference)?;
        let metrics = golden_metrics(&reference, &actual.image)?;
        let thresholds = case.thresholds.unwrap_or(loaded.suite.golden);
        let failures = golden_failures(&metrics, thresholds);
        if !failures.is_empty() {
            write_failure_artifacts(report_dir, &case.id, &reference, &actual.image)?;
        }
        golden.push(GoldenResult {
            case: case.id.clone(),
            passed: failures.is_empty(),
            metrics,
            failures,
        });
    }
    let authority_drift = authority_drift(&baseline.authority, &session.authority);
    let passed =
        golden.iter().all(|result| result.passed) && assertions.iter().all(|result| result.passed);
    let report = VisualReport {
        schema_version: VISUAL_REPORT_SCHEMA_VERSION,
        suite: loaded.suite.suite,
        backend: backend.to_owned(),
        passed,
        authority_drift,
        golden,
        assertions,
    };
    publish_report(report_dir, &report)?;
    if !report.passed {
        bail!(
            "visual regression failed; report_dir={}",
            report_dir.display()
        );
    }
    Ok(report)
}

pub struct ApproveOptions<'a> {
    pub suite_path: &'a Path,
    pub actual_dir: &'a Path,
    pub baseline_dir: &'a Path,
    pub report_dir: &'a Path,
    pub backend: &'a str,
    pub reason: &'a str,
    pub replace: bool,
    pub rebind: bool,
}

pub fn approve_visual_run(options: ApproveOptions<'_>) -> Result<VisualReport> {
    if options.reason.trim().is_empty() {
        bail!("visual baseline approval reason must not be empty");
    }
    let loaded = load_visual_suite(options.suite_path)?;
    let session = load_render_session(options.actual_dir)?;
    validate_session(&loaded, &session, options.backend)?;
    let actual_frames = load_actual_frames(options.actual_dir, &session, &loaded.suite)?;
    let assertions = evaluate_assertions(&loaded.suite, &actual_frames)?;
    let passed = assertions.iter().all(|result| result.passed);
    create_private_dir_new(options.report_dir)?;
    write_failed_exact_assertion_artifacts(
        &loaded.suite,
        &actual_frames,
        &assertions,
        options.report_dir,
    )?;
    let report = VisualReport {
        schema_version: VISUAL_REPORT_SCHEMA_VERSION,
        suite: loaded.suite.suite.clone(),
        backend: options.backend.to_owned(),
        passed,
        authority_drift: Vec::new(),
        golden: Vec::new(),
        assertions,
    };
    publish_report(options.report_dir, &report)?;
    if !passed {
        bail!(
            "visual behavior assertions failed; baseline approval refused; report_dir={}",
            options.report_dir.display()
        );
    }

    let target_exists =
        validate_directory_if_exists(options.baseline_dir, "approved baseline directory")?;
    validate_approval_replacement(target_exists, options.replace)?;

    let new_manifest = baseline_manifest(&loaded, &session, options.reason, &actual_frames)?;
    if target_exists {
        let old = load_baseline_manifest(options.baseline_dir)?;
        if baseline_rebind_required(&old, &new_manifest) && !options.rebind {
            bail!("baseline authority or binding changed; pass --rebind explicitly");
        }
    }
    install_baseline_atomically(
        options.baseline_dir,
        options.actual_dir,
        &session,
        &new_manifest,
        target_exists,
    )?;
    Ok(report)
}

pub(super) fn validate_approval_replacement(target_exists: bool, replace: bool) -> Result<()> {
    if target_exists && !replace {
        bail!("approved baseline already exists; pass --replace explicitly");
    }
    if !target_exists && replace {
        bail!("--replace requires an existing approved baseline");
    }
    Ok(())
}

pub(super) fn validate_session(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    backend: &str,
) -> Result<()> {
    validate_identifier("backend", backend)?;
    if session.suite != loaded.suite.suite
        || session.backend != backend
        || session.input_sha256 != loaded.suite.input_sha256
        || session.preset_manifest_sha256 != loaded.sha256
        || session.width != loaded.suite.render_width
    {
        bail!("visual render session does not match suite/backend binding");
    }
    if session.height == 0 {
        bail!("visual render session height is zero");
    }
    if session.frames.len() != loaded.suite.cases.len() {
        bail!("visual render session frame count mismatch");
    }
    for case in &loaded.suite.cases {
        if !session.frames.contains_key(&case.id) {
            bail!("visual render session is missing case {}", case.id);
        }
    }
    Ok(())
}

pub(super) fn validate_baseline_binding(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    baseline: &VisualBaselineManifest,
    backend: &str,
) -> Result<()> {
    if baseline.schema_version != VISUAL_BASELINE_SCHEMA_VERSION
        || baseline.suite != loaded.suite.suite
        || baseline.backend != backend
        || baseline.input_sha256 != session.input_sha256
        || baseline.preset_manifest_sha256 != loaded.sha256
        || baseline.width != session.width
        || baseline.height != session.height
    {
        bail!("approved baseline binding does not match current visual run");
    }
    validate_authority(&baseline.authority)?;
    let expected = loaded
        .suite
        .cases
        .iter()
        .filter(|case| case.golden)
        .map(|case| case.id.as_str())
        .collect::<BTreeSet<_>>();
    let actual = baseline
        .frames
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if expected != actual {
        bail!("approved baseline frame set does not match golden cases");
    }
    Ok(())
}

pub(super) fn baseline_rebind_required(old: &VisualBaselineManifest, new: &VisualBaselineManifest) -> bool {
    old.schema_version != new.schema_version
        || old.suite != new.suite
        || old.backend != new.backend
        || old.input_sha256 != new.input_sha256
        || old.preset_manifest_sha256 != new.preset_manifest_sha256
        || old.width != new.width
        || old.height != new.height
        || old.authority != new.authority
}

pub(super) fn baseline_manifest(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    reason: &str,
    actual_frames: &BTreeMap<String, LoadedFrame>,
) -> Result<VisualBaselineManifest> {
    let mut frames = BTreeMap::new();
    for case in loaded.suite.cases.iter().filter(|case| case.golden) {
        let source_frame = session
            .frames
            .get(&case.id)
            .with_context(|| format!("missing rendered frame {}", case.id))?;
        validate_render_filename(&case.id, &source_frame.file)?;
        let _ = actual_frames
            .get(&case.id)
            .with_context(|| format!("missing loaded frame {}", case.id))?;
        frames.insert(
            case.id.clone(),
            BaselineFrame {
                file: format!("{}.png", case.id),
                sha256: String::new(),
            },
        );
    }
    Ok(VisualBaselineManifest {
        schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
        suite: loaded.suite.suite.clone(),
        backend: session.backend.clone(),
        input_sha256: session.input_sha256.clone(),
        preset_manifest_sha256: session.preset_manifest_sha256.clone(),
        width: session.width,
        height: session.height,
        authority: session.authority.clone(),
        approval: VisualApproval {
            reason: reason.trim().to_owned(),
            approved_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .context("system clock precedes UNIX epoch")?
                .as_secs(),
        },
        frames,
    })
}

pub(super) fn install_baseline_atomically(
    target: &Path,
    actual_dir: &Path,
    session: &VisualRenderSession,
    manifest_template: &VisualBaselineManifest,
    replace: bool,
) -> Result<()> {
    let parent = target
        .parent()
        .context("baseline directory has no parent")?;
    create_private_dir_all(parent)?;
    let name = target
        .file_name()
        .and_then(|value| value.to_str())
        .context("baseline directory name is invalid")?;
    let temporary = parent.join(format!(".{name}.{}.tmp", std::process::id()));
    let backup = parent.join(format!(".{name}.{}.old", std::process::id()));
    if temporary.exists() || backup.exists() {
        bail!("stale visual baseline transaction path exists");
    }
    create_private_dir_new(&temporary)?;
    let result = (|| -> Result<()> {
        let mut manifest = manifest_template.clone();
        for (case, baseline_frame) in &mut manifest.frames {
            let actual_frame = session
                .frames
                .get(case)
                .with_context(|| format!("missing rendered frame {case}"))?;
            validate_render_frame(actual_dir, case, actual_frame)?;
            validate_baseline_filename(case, &baseline_frame.file)?;
            let source = actual_dir.join(&actual_frame.file);
            let destination = temporary.join(&baseline_frame.file);
            let bytes = fs::read(&source).with_context(|| {
                format!(
                    "read approved frame {} for private baseline",
                    source.display()
                )
            })?;
            if sha256_bytes(&bytes) != actual_frame.sha256 {
                bail!("rendered visual frame changed before approval copy: {case}");
            }
            fs::write(&destination, bytes).with_context(|| {
                format!(
                    "copy approved frame {} to private baseline",
                    source.display()
                )
            })?;
            set_private_file(&destination)?;
            baseline_frame.sha256 = sha256_file(&destination)?;
            if baseline_frame.sha256 != actual_frame.sha256 {
                bail!("approved baseline copy hash mismatch: {case}");
            }
        }
        atomic_write_json(&temporary.join("baseline-manifest.json"), &manifest)?;
        if replace {
            fs::rename(target, &backup).context("move existing baseline aside")?;
        }
        if let Err(error) = fs::rename(&temporary, target) {
            if replace {
                let _ = fs::rename(&backup, target);
            }
            return Err(error).context("publish visual baseline directory");
        }
        if replace {
            fs::remove_dir_all(&backup).context("remove replaced baseline backup")?;
        }
        Ok(())
    })();
    if temporary.exists() {
        let _ = fs::remove_dir_all(&temporary);
    }
    result
}

pub(super) fn authority_drift(
    baseline: &VisualAuthorityIdentity,
    current: &VisualAuthorityIdentity,
) -> Vec<String> {
    let mut drift = Vec::new();
    if baseline.performance_schema_version != current.performance_schema_version {
        drift.push("performance-schema-version".to_owned());
    }
    if baseline.harness_executable_sha256 != current.harness_executable_sha256 {
        drift.push("harness-executable-sha256".to_owned());
    }
    if baseline.worker_sha256 != current.worker_sha256 {
        drift.push("worker-sha256".to_owned());
    }
    if baseline.deterministic_aot_manifest_sha256 != current.deterministic_aot_manifest_sha256 {
        drift.push("aot-manifest-sha256".to_owned());
    }
    if baseline.target_request != current.target_request {
        drift.push("target-request".to_owned());
    }
    if baseline.schedule_revision != current.schedule_revision {
        drift.push("schedule-revision".to_owned());
    }
    if baseline.source_manifest_sha256 != current.source_manifest_sha256 {
        drift.push("source-manifest-sha256".to_owned());
    }
    if baseline.source_hashes != current.source_hashes {
        drift.push("source-hashes".to_owned());
    }
    drift
}

pub(super) fn load_actual_frames(
    actual_dir: &Path,
    session: &VisualRenderSession,
    suite: &VisualSuite,
) -> Result<BTreeMap<String, LoadedFrame>> {
    let mut frames = BTreeMap::new();
    for case in &suite.cases {
        let frame = session
            .frames
            .get(&case.id)
            .with_context(|| format!("missing rendered frame mapping {}", case.id))?;
        validate_render_filename(&case.id, &frame.file)?;
        validate_sha256("rendered frame sha256", &frame.sha256)?;
        let path = actual_dir.join(&frame.file);
        validate_regular_file(&path, "rendered visual frame")?;
        let image = load_rgb_bound(&path, &frame.sha256, "rendered visual frame")?;
        if image.width() != session.width || image.height() != session.height {
            bail!(
                "rendered frame dimensions do not match session: {}",
                case.id
            );
        }
        frames.insert(case.id.clone(), LoadedFrame { image });
    }
    Ok(frames)
}

pub(super) fn load_rgb_bound(path: &Path, expected_sha256: &str, label: &str) -> Result<RgbImage> {
    let bytes = fs::read(path).with_context(|| format!("read bound {label} {}", path.display()))?;
    if sha256_bytes(&bytes) != expected_sha256 {
        bail!("{label} hash changed before decode: {}", path.display());
    }
    if image::guess_format(&bytes).context("detect bound visual image format")?
        != image::ImageFormat::Png
    {
        bail!(
            "{label} must contain lossless PNG bytes: {}",
            path.display()
        );
    }
    Ok(
        image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .with_context(|| format!("decode lossless {label} {}", path.display()))?
            .to_rgb8(),
    )
}

pub(super) fn ensure_same_dimensions(a: &RgbImage, b: &RgbImage) -> Result<()> {
    if a.dimensions() != b.dimensions() {
        bail!("visual frame dimensions differ; resampling is forbidden");
    }
    Ok(())
}

pub(super) fn golden_metrics(reference: &RgbImage, actual: &RgbImage) -> Result<GoldenMetrics> {
    ensure_same_dimensions(reference, actual)?;
    let pixels = u64::from(reference.width()) * u64::from(reference.height());
    if pixels == 0 {
        bail!("visual frame is empty");
    }
    let mut changed_pixels = 0u64;
    let mut max_absolute_error = 0u8;
    let mut absolute = Vec::with_capacity((pixels * 3) as usize);
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let mut delta_e = Vec::with_capacity(pixels as usize);
    for (left, right) in reference.pixels().zip(actual.pixels()) {
        let mut changed = false;
        for channel in 0..3 {
            let difference = left[channel].abs_diff(right[channel]);
            changed |= difference != 0;
            max_absolute_error = max_absolute_error.max(difference);
            absolute.push(f64::from(difference));
            sum_abs += f64::from(difference);
            sum_sq += f64::from(difference) * f64::from(difference);
        }
        changed_pixels += u64::from(changed);
        delta_e.push(ciede2000(rgb8_to_lab(*left), rgb8_to_lab(*right)));
    }
    absolute.sort_by(f64::total_cmp);
    delta_e.sort_by(f64::total_cmp);
    let channel_count = absolute.len() as f64;
    Ok(GoldenMetrics {
        changed_pixels,
        max_absolute_error,
        mae: sum_abs / channel_count,
        rmse: (sum_sq / channel_count).sqrt(),
        p95_absolute_error: percentile(&absolute, 0.95)?,
        p99_absolute_error: percentile(&absolute, 0.99)?,
        ssim: ssim_8x8(reference, actual)?,
        delta_e_p95: percentile(&delta_e, 0.95)?,
        delta_e_max: *delta_e.last().context("DeltaE sample set is empty")?,
    })
}

pub(super) fn golden_failures(metrics: &GoldenMetrics, thresholds: GoldenThresholds) -> Vec<String> {
    let mut failures = Vec::new();
    if metrics.max_absolute_error > thresholds.max_absolute_error {
        failures.push(format!(
            "max absolute error {} exceeds {}",
            metrics.max_absolute_error, thresholds.max_absolute_error
        ));
    }
    if metrics.rmse > thresholds.max_rmse {
        failures.push(format!(
            "RMSE {:.6} exceeds {:.6}",
            metrics.rmse, thresholds.max_rmse
        ));
    }
    if metrics.ssim < thresholds.min_ssim {
        failures.push(format!(
            "SSIM {:.9} is below {:.9}",
            metrics.ssim, thresholds.min_ssim
        ));
    }
    if metrics.delta_e_p95 > thresholds.max_delta_e_p95 {
        failures.push(format!(
            "DeltaE2000 p95 {:.6} exceeds {:.6}",
            metrics.delta_e_p95, thresholds.max_delta_e_p95
        ));
    }
    failures
}

