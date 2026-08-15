//! U8 long-session qualification for the Halide-only product facade.
//!
//! The normal workspace suite skips this test. The U8 gate enables it with
//! `PM_HALIDE_RUN_LONG_SESSION=1` and requires a private report path below
//! `PM_BUILD_ROOT`.

use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use pm_render_contract::RendererState;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PHOTO_COUNT: u32 = 50;
const UPDATES_PER_PHOTO: u32 = 10;
const WORKER_GROWTH_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
const WORKER_FINAL_GROWTH_LIMIT_BYTES: u64 = 64 * 1024 * 1024;
const WORKER_FD_GROWTH_LIMIT: u64 = 64;
const WORKER_FINAL_FD_GROWTH_LIMIT: u64 = 16;
const PARENT_GROWTH_LIMIT_BYTES: u64 = 128 * 1024 * 1024;
const PARENT_FD_GROWTH_LIMIT: u64 = 64;
const PARENT_FINAL_FD_GROWTH_LIMIT: u64 = 16;

#[derive(Clone, Copy, Debug, Serialize)]
struct ProcessSample {
    rss_bytes: u64,
    fd_count: u64,
}

#[derive(Debug, Serialize)]
struct LongSessionReport {
    schema_version: u32,
    initial_source_recovery_passed: bool,
    photo_count: u32,
    update_count: u32,
    render_count: u32,
    deterministic_replay_count: u32,
    source_identity_count: usize,
    final_source_id: u64,
    final_source_revision: u64,
    final_generation: u64,
    final_params_revision: u64,
    worker_pid_count: usize,
    worker_restart_count: usize,
    initial_worker: ProcessSample,
    maximum_sampled_worker: ProcessSample,
    final_worker: ProcessSample,
    initial_parent: ProcessSample,
    maximum_sampled_parent: ProcessSample,
    final_parent: ProcessSample,
    maximum_sampled_worker_rss_growth_bytes: u64,
    final_worker_rss_growth_bytes: u64,
    maximum_sampled_worker_fd_growth: u64,
    final_worker_fd_growth: u64,
    maximum_sampled_parent_rss_growth_bytes: u64,
    maximum_sampled_parent_fd_growth: u64,
    final_parent_fd_growth: u64,
    distinct_final_frame_sha256_count: usize,
    final_frame_sha256: String,
    deterministic_replay_sha256: String,
    elapsed_ms: f64,
    gate_passed: bool,
}

fn worker_path() -> PathBuf {
    let path = std::env::var_os("PM_HALIDE_WORKER")
        .map(PathBuf::from)
        .expect("PM_HALIDE_WORKER is required for the U8 long-session gate");
    assert!(
        path.is_file(),
        "Halide worker is missing: {}",
        path.display()
    );
    path
}

fn publish_test_wrapper(temporary: &Path, path: &Path, body: &str, label: &str) {
    let mut file = fs::File::create(temporary)
        .unwrap_or_else(|error| panic!("create {label} wrapper: {error}"));
    file.write_all(body.as_bytes())
        .unwrap_or_else(|error| panic!("write {label} wrapper: {error}"));
    file.sync_all()
        .unwrap_or_else(|error| panic!("sync {label} wrapper: {error}"));
    drop(file);
    let mut permissions = fs::metadata(temporary)
        .unwrap_or_else(|error| panic!("inspect {label} wrapper: {error}"))
        .permissions();
    permissions.set_mode(0o700);
    fs::set_permissions(temporary, permissions)
        .unwrap_or_else(|error| panic!("chmod {label} wrapper: {error}"));
    fs::rename(temporary, path).unwrap_or_else(|error| panic!("publish {label} wrapper: {error}"));
    std::thread::sleep(std::time::Duration::from_millis(5));
}

fn synthetic_source(photo: u32, width: u32, height: u32) -> DecodedImage {
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let spatial = (x * 3 + y * 5 + photo * 7) as f32
                / (width * 3 + height * 5 + PHOTO_COUNT * 7) as f32;
            let phase = photo as f32 / PHOTO_COUNT as f32;
            for value in [
                0.04 + 0.62 * spatial,
                0.08 + 0.48 * (1.0 - spatial) + 0.08 * phase,
                0.12 + 0.36 * spatial + 0.12 * phase,
                1.0,
            ] {
                pixels.extend_from_slice(
                    &half::f16::from_f32(value.clamp(0.0, 1.0))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "u8-long-session-synthetic".into(),
        exif: ExifInfo::default(),
    }
}

fn seeded_params(photo: u32, update: u32) -> AdjustParams {
    let seed = u64::from(photo) * u64::from(UPDATES_PER_PHOTO) + u64::from(update) + 1;
    let signed = |modulus: u64| -> f32 {
        let center = (modulus / 2) as i64;
        ((seed.wrapping_mul(1_103_515_245).wrapping_add(12_345) % modulus) as i64 - center) as f32
    };
    AdjustParams {
        exposure: signed(81) / 20.0,
        contrast: signed(101),
        saturation: signed(81),
        vibrance: signed(81),
        highlights: signed(101),
        shadows: signed(101),
        texture: signed(81),
        clarity: signed(81),
        dehaze: signed(61),
        sharpen: (seed % 121) as f32,
        noise_reduction: (seed.wrapping_mul(7) % 81) as f32,
        color_noise: (seed.wrapping_mul(11) % 81) as f32,
        grain_amount: (seed.wrapping_mul(13) % 31) as f32,
        grain_size: 0.5 + (seed.wrapping_mul(17) % 30) as f32 / 10.0,
        vignette: -((seed.wrapping_mul(19) % 61) as f32),
        vignette_mid: (seed.wrapping_mul(23) % 101) as f32,
        ..AdjustParams::default()
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn process_sample(pid: u32) -> ProcessSample {
    let status = fs::read_to_string(format!("/proc/{pid}/status"))
        .unwrap_or_else(|error| panic!("read /proc/{pid}/status: {error}"));
    let rss_kib = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("VmRSS missing for pid {pid}"));
    let fd_count = fs::read_dir(format!("/proc/{pid}/fd"))
        .unwrap_or_else(|error| panic!("read /proc/{pid}/fd: {error}"))
        .count() as u64;
    ProcessSample {
        rss_bytes: rss_kib * 1024,
        fd_count,
    }
}

fn max_sample(maximum: &mut ProcessSample, sample: ProcessSample) {
    maximum.rss_bytes = maximum.rss_bytes.max(sample.rss_bytes);
    maximum.fd_count = maximum.fd_count.max(sample.fd_count);
}

fn test_temp_root() -> PathBuf {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    fs::create_dir_all(&root).expect("create long-session temp root");
    root
}

fn report_path() -> PathBuf {
    let path = std::env::var_os("PM_HALIDE_LONG_SESSION_REPORT")
        .map(PathBuf::from)
        .expect("PM_HALIDE_LONG_SESSION_REPORT is required");
    let build_root = std::env::var_os("PM_BUILD_ROOT")
        .map(PathBuf::from)
        .expect("PM_BUILD_ROOT is required");
    assert!(
        path.starts_with(&build_root) && path != build_root,
        "long-session report must stay below PM_BUILD_ROOT"
    );
    path
}

fn verify_initial_source_transport_recovery(worker: &Path) {
    let token = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos()
    );
    let temp = test_temp_root();
    let wrapper = temp.join(format!("pm-product-long-session-retry-{token}.sh"));
    let wrapper_tmp = temp.join(format!("pm-product-long-session-retry-{token}.tmp"));
    let count = temp.join(format!("pm-product-long-session-retry-{token}.count"));
    let quoted_worker = worker.display().to_string().replace('\'', "'\\''");
    let quoted_count = count.display().to_string().replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper_tmp,
        &wrapper,
        &format!(
            "#!/bin/sh\nif [ \"${{1:-}}\" = probe ]; then exec '{quoted_worker}' \"$@\"; fi\ncount=0\nif [ -r '{quoted_count}' ]; then count=$(cat '{quoted_count}'); fi\ncount=$((count + 1))\n(umask 077; printf '%s\\n' \"$count\" > '{quoted_count}')\nif [ \"$count\" -eq 2 ] || [ \"$count\" -eq 3 ]; then exit 1; fi\nexec '{quoted_worker}' \"$@\"\n"
        ),
        "recovery",
    );

    {
        let engine = ProductHalideEngine::spawn(&wrapper).expect("spawn recovery product engine");
        let initial_pid = engine.worker_pid().expect("initial recovery worker pid");
        assert_eq!(unsafe { libc::kill(initial_pid as i32, libc::SIGKILL) }, 0);
        let source = synthetic_source(0, 64, 48);
        engine
            .load_source(&source)
            .expect_err("exhausted initial transport retry must return an error");
        assert_eq!(engine.source_identity(), None);
        assert_eq!(
            engine.renderer_state().expect("unavailable renderer state"),
            RendererState::Unavailable
        );
        engine
            .load_source(&synthetic_source(1, 64, 48))
            .expect_err("another source must wait for pending initial recovery");
        engine
            .explicit_retry_renderer()
            .expect_err("failed explicit retry must preserve pending source");
        assert_eq!(engine.source_identity(), None);
        assert_eq!(
            engine
                .renderer_state()
                .expect("still unavailable renderer state"),
            RendererState::Unavailable
        );
        engine
            .explicit_retry_renderer()
            .expect("second explicit renderer retry must publish retained source");
        assert_eq!(engine.source_identity(), Some((1, 1)));
        assert_eq!(
            engine.renderer_state().expect("ready renderer state"),
            RendererState::Ready
        );
        let frame = engine
            .render_rgba(63, 47, &AdjustParams::default())
            .expect("recovered source must render");
        assert!(frame.rgba.iter().any(|byte| *byte != 0));
        engine
            .load_source(&synthetic_source(1, 64, 48))
            .expect("source after recovery must use the next identity");
        assert_eq!(engine.source_identity(), Some((2, 1)));
    }

    assert_eq!(
        fs::read_to_string(&count)
            .expect("read recovery launch count")
            .trim(),
        "4"
    );
    let _ = fs::remove_file(&wrapper);
    let _ = fs::remove_file(&wrapper_tmp);
    let _ = fs::remove_file(&count);
}

#[test]
fn rejected_sidecar_revision_does_not_poison_explicit_retry() {
    if std::env::var_os("PM_HALIDE_RUN_SIDECAR_RECOVERY").as_deref()
        != Some(std::ffi::OsStr::new("1"))
    {
        eprintln!("skipping focused sidecar recovery gate");
        return;
    }

    let worker = worker_path();
    let token = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos()
    );
    let temp = test_temp_root();
    let wrapper = temp.join(format!("pm-product-sidecar-retry-{token}.sh"));
    let wrapper_tmp = temp.join(format!("pm-product-sidecar-retry-{token}.tmp"));
    let count = temp.join(format!("pm-product-sidecar-retry-{token}.count"));
    let quoted_worker = worker.display().to_string().replace('\'', "'\\''");
    let quoted_count = count.display().to_string().replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper_tmp,
        &wrapper,
        &format!(
            "#!/bin/sh\nif [ \"${{1:-}}\" = probe ]; then exec '{quoted_worker}' \"$@\"; fi\ncount=0\nif [ -r '{quoted_count}' ]; then count=$(cat '{quoted_count}'); fi\ncount=$((count + 1))\ntmp='{quoted_count}.tmp.$$'\n(umask 077; printf '%s\\n' \"$count\" > \"$tmp\")\nmv -f \"$tmp\" '{quoted_count}'\nif [ \"$count\" -le 2 ]; then export PM_HALIDE_TEST_RENDER_FAILURES=1; else unset PM_HALIDE_TEST_RENDER_FAILURES; fi\nexec '{quoted_worker}' \"$@\"\n"
        ),
        "sidecar recovery",
    );

    {
        let engine = ProductHalideEngine::spawn(&wrapper).expect("spawn sidecar recovery engine");
        engine
            .load_source(&synthetic_source(0, 64, 48))
            .expect("load focused recovery source");
        let failed_render = engine.render_rgba(63, 47, &AdjustParams::default());
        assert!(
            failed_render.is_err(),
            "two injected render failures must make the renderer unavailable"
        );
        assert_eq!(
            engine.renderer_state().expect("terminal renderer state"),
            RendererState::Unavailable
        );
        engine
            .clear_face_mask()
            .expect_err("sidecar upload while unavailable must be rejected");
        assert_eq!(
            engine
                .active_snapshot()
                .expect("active snapshot after sidecar rejection")
                .expect("loaded source snapshot")
                .sidecars
                .face_mask,
            0,
            "a rejected sidecar revision must not become accepted"
        );

        engine
            .explicit_retry_renderer()
            .expect("explicit retry must replay the accepted cache set");
        let frame = engine
            .render_rgba(63, 47, &AdjustParams::default())
            .expect("adjusted render after explicit retry");
        assert!(frame.rgba.iter().any(|byte| *byte != 0));
        assert_eq!(
            engine
                .active_snapshot()
                .expect("active recovery snapshot")
                .expect("published recovery frame")
                .sidecars
                .face_mask,
            0
        );
    }

    assert_eq!(
        fs::read_to_string(&count)
            .expect("read sidecar recovery launch count")
            .trim(),
        "3"
    );
    let _ = fs::remove_file(&wrapper);
    let _ = fs::remove_file(&wrapper_tmp);
    let _ = fs::remove_file(&count);
}

#[test]
fn product_halide_survives_fifty_photos_and_five_hundred_seeded_updates() {
    if std::env::var_os("PM_HALIDE_RUN_LONG_SESSION").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        eprintln!("skipping U8 long-session gate; set PM_HALIDE_RUN_LONG_SESSION=1");
        return;
    }

    let started = Instant::now();
    let worker = worker_path();
    verify_initial_source_transport_recovery(&worker);
    let engine = ProductHalideEngine::spawn(worker).expect("spawn product Halide engine");
    let parent_pid = std::process::id();
    let mut worker_pids = BTreeSet::new();
    let mut source_identities = HashSet::new();
    let mut final_frame_hashes = HashSet::new();
    let mut initial_worker = None;
    let mut maximum_sampled_worker = ProcessSample {
        rss_bytes: 0,
        fd_count: 0,
    };
    let initial_parent = process_sample(parent_pid);
    let mut maximum_sampled_parent = initial_parent;
    let mut final_params = AdjustParams::default();
    let mut final_frame_sha256 = String::new();

    // A rejected source must not consume or publish a product source identity.
    let mut invalid = synthetic_source(0, 64, 48);
    invalid.pixels_f16.pop();
    engine
        .load_source(&invalid)
        .expect_err("invalid source must fail before product publication");
    assert_eq!(engine.source_identity(), None);
    assert_eq!(
        engine.active_snapshot().expect("empty active snapshot"),
        None
    );

    for photo in 0..PHOTO_COUNT {
        let source = synthetic_source(photo, 64, 48);
        engine.load_source(&source).expect("replace product source");
        let identity = engine
            .source_identity()
            .expect("active product source identity");
        assert_eq!(identity.1, 1, "each new photo starts at source revision 1");
        assert!(
            source_identities.insert(identity),
            "source identity must be unique per photo"
        );

        for update in 0..UPDATES_PER_PHOTO {
            let params = seeded_params(photo, update);
            let frame = engine
                .render_rgba(63, 47, &params)
                .expect("seeded adjusted preview");
            assert_eq!((frame.width, frame.height), (63, 47));
            assert_eq!(frame.rgba.len(), 63 * 47 * 4);
            assert!(frame.rgba.iter().any(|byte| *byte != 0));

            let snapshot = engine
                .active_snapshot()
                .expect("active snapshot query")
                .expect("accepted frame snapshot");
            assert_eq!((snapshot.source_id, snapshot.source_revision), identity);
            assert_eq!(
                engine.renderer_state().expect("renderer state"),
                RendererState::Ready
            );

            let worker_pid = engine.worker_pid().expect("worker pid");
            worker_pids.insert(worker_pid);
            let worker = process_sample(worker_pid);
            let parent = process_sample(parent_pid);
            initial_worker.get_or_insert(worker);
            max_sample(&mut maximum_sampled_worker, worker);
            max_sample(&mut maximum_sampled_parent, parent);

            if update + 1 == UPDATES_PER_PHOTO {
                final_frame_sha256 = sha256(&frame.rgba);
                assert!(final_frame_hashes.insert(final_frame_sha256.clone()));
                final_params = params;
            }
        }
    }

    let replay = engine
        .render_rgba(63, 47, &final_params)
        .expect("deterministic replay render");
    let deterministic_replay_sha256 = sha256(&replay.rgba);
    assert_eq!(deterministic_replay_sha256, final_frame_sha256);
    assert_eq!(source_identities.len(), PHOTO_COUNT as usize);
    assert_eq!(final_frame_hashes.len(), PHOTO_COUNT as usize);

    let final_snapshot = engine
        .active_snapshot()
        .expect("final snapshot query")
        .expect("final accepted snapshot");
    let final_identity = engine.source_identity().expect("final source identity");
    assert_eq!(
        (final_snapshot.source_id, final_snapshot.source_revision),
        final_identity
    );
    assert_eq!(
        engine.renderer_state().expect("final renderer state"),
        RendererState::Ready
    );

    let final_worker_pid = engine.worker_pid().expect("final worker pid");
    worker_pids.insert(final_worker_pid);
    let final_worker = process_sample(final_worker_pid);
    let final_parent = process_sample(parent_pid);
    max_sample(&mut maximum_sampled_worker, final_worker);
    max_sample(&mut maximum_sampled_parent, final_parent);
    let initial_worker = initial_worker.expect("at least one worker sample");
    let maximum_sampled_worker_rss_growth_bytes = maximum_sampled_worker
        .rss_bytes
        .saturating_sub(initial_worker.rss_bytes);
    let final_worker_rss_growth_bytes = final_worker
        .rss_bytes
        .saturating_sub(initial_worker.rss_bytes);
    let maximum_sampled_worker_fd_growth = maximum_sampled_worker
        .fd_count
        .saturating_sub(initial_worker.fd_count);
    let final_worker_fd_growth = final_worker
        .fd_count
        .saturating_sub(initial_worker.fd_count);
    let maximum_sampled_parent_rss_growth_bytes = maximum_sampled_parent
        .rss_bytes
        .saturating_sub(initial_parent.rss_bytes);
    let maximum_sampled_parent_fd_growth = maximum_sampled_parent
        .fd_count
        .saturating_sub(initial_parent.fd_count);
    let final_parent_fd_growth = final_parent
        .fd_count
        .saturating_sub(initial_parent.fd_count);

    assert_eq!(
        worker_pids.len(),
        1,
        "long session must not churn the worker"
    );
    assert!(maximum_sampled_worker_rss_growth_bytes <= WORKER_GROWTH_LIMIT_BYTES);
    assert!(final_worker_rss_growth_bytes <= WORKER_FINAL_GROWTH_LIMIT_BYTES);
    assert!(maximum_sampled_worker_fd_growth <= WORKER_FD_GROWTH_LIMIT);
    assert!(final_worker_fd_growth <= WORKER_FINAL_FD_GROWTH_LIMIT);
    assert!(maximum_sampled_parent_rss_growth_bytes <= PARENT_GROWTH_LIMIT_BYTES);
    assert!(maximum_sampled_parent_fd_growth <= PARENT_FD_GROWTH_LIMIT);
    assert!(final_parent_fd_growth <= PARENT_FINAL_FD_GROWTH_LIMIT);

    let report = LongSessionReport {
        schema_version: 1,
        initial_source_recovery_passed: true,
        photo_count: PHOTO_COUNT,
        update_count: PHOTO_COUNT * UPDATES_PER_PHOTO,
        render_count: PHOTO_COUNT * UPDATES_PER_PHOTO + 1,
        deterministic_replay_count: 1,
        source_identity_count: source_identities.len(),
        final_source_id: final_identity.0,
        final_source_revision: final_identity.1,
        final_generation: final_snapshot.generation,
        final_params_revision: final_snapshot.params_revision,
        worker_pid_count: worker_pids.len(),
        worker_restart_count: worker_pids.len().saturating_sub(1),
        initial_worker,
        maximum_sampled_worker,
        final_worker,
        initial_parent,
        maximum_sampled_parent,
        final_parent,
        maximum_sampled_worker_rss_growth_bytes,
        final_worker_rss_growth_bytes,
        maximum_sampled_worker_fd_growth,
        final_worker_fd_growth,
        maximum_sampled_parent_rss_growth_bytes,
        maximum_sampled_parent_fd_growth,
        final_parent_fd_growth,
        distinct_final_frame_sha256_count: final_frame_hashes.len(),
        final_frame_sha256,
        deterministic_replay_sha256,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        gate_passed: true,
    };
    let path = report_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create long-session report directory");
    }
    fs::write(
        &path,
        serde_json::to_vec_pretty(&report).expect("serialize long-session report"),
    )
    .expect("write long-session report");
}
