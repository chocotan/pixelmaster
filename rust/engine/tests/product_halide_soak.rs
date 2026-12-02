//! Opt-in real 10-minute qualification; ordinary cargo suites explicitly SKIP.
use anyhow::{bail, ensure, Context, Result};
use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const FULL_SECONDS: u64 = 10 * 60;
const MIB: u64 = 1024 * 1024;
const W: u32 = 768;
const H: u32 = 1024;
const CASES: u8 = 8;
const LABELS: [&str; 8] = [
    "portrait", "params", "local", "face", "warp", "repair", "hdr", "zero",
];

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn file_hash(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn same(actual: &str, expected: &str, label: &str) -> Result<()> {
    ensure!(
        actual == expected,
        "{label}: frame/identity SHA256 mismatch"
    );
    Ok(())
}
fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension("json.tmp");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(&serde_json::to_vec_pretty(value)?)?;
    file.sync_all()?;
    fs::rename(temporary, path)?;
    fs::File::open(path.parent().context("report parent")?)?.sync_all()?;
    Ok(())
}

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize)]
struct Sample {
    rss_bytes: u64,
    fd_count: u64,
    cpu_ticks: u64,
    gpu_mib: Option<u64>,
}
fn sample(pid: u32, gpu_required: bool) -> Result<Sample> {
    let status = fs::read_to_string(format!("/proc/{pid}/status"))?;
    let rss = status
        .lines()
        .find_map(|s| s.strip_prefix("VmRSS:"))
        .and_then(|s| s.split_whitespace().next())
        .context("VmRSS missing")?
        .parse::<u64>()?
        * 1024;
    let stat = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let fields: Vec<_> = stat
        .rsplit_once(')')
        .context("proc stat")?
        .1
        .split_whitespace()
        .collect();
    let mut result = Sample {
        rss_bytes: rss,
        fd_count: fs::read_dir(format!("/proc/{pid}/fd"))?.count() as u64,
        cpu_ticks: fields[11].parse::<u64>()? + fields[12].parse::<u64>()?,
        gpu_mib: None,
    };
    // Query compute processes, then select this worker PID; never use whole-device memory.
    if gpu_required {
        let output = Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()?;
        ensure!(output.status.success(), "nvidia-smi per-PID query failed");
        let text = String::from_utf8(output.stdout)?;
        for row in text.lines() {
            let Some((p, memory)) = row.split_once(',') else {
                continue;
            };
            if p.trim().parse::<u32>().ok() == Some(pid) {
                result.gpu_mib = Some(
                    result.gpu_mib.unwrap_or(0)
                        + memory
                            .trim()
                            .parse::<u64>()
                            .context("GPU per-PID memory unavailable")?,
                );
            }
        }
        ensure!(
            result.gpu_mib.is_some(),
            "CUDA worker PID missing from nvidia-smi"
        );
    }
    Ok(result)
}
fn maximum(a: &mut Sample, b: Sample) {
    a.rss_bytes = a.rss_bytes.max(b.rss_bytes);
    a.fd_count = a.fd_count.max(b.fd_count);
    a.cpu_ticks = a.cpu_ticks.max(b.cpu_ticks);
    if let Some(gpu) = b.gpu_mib {
        a.gpu_mib = Some(a.gpu_mib.unwrap_or(0).max(gpu));
    }
}
fn bounds(base: Sample, now: Sample, worker: bool, stable: bool) -> Result<()> {
    let rss_limit = if worker {
        if stable {
            64
        } else {
            256
        }
    } else {
        128
    } * MIB;
    let fd_limit = if stable { 16 } else { 64 };
    ensure!(
        now.rss_bytes.saturating_sub(base.rss_bytes) <= rss_limit,
        "RSS growth exceeds {rss_limit} bytes (worker={worker}, stable={stable})"
    );
    ensure!(
        now.fd_count.saturating_sub(base.fd_count) <= fd_limit,
        "FD growth exceeds {fd_limit} (worker={worker}, stable={stable})"
    );
    if worker {
        if let (Some(b), Some(n)) = (base.gpu_mib, now.gpu_mib) {
            ensure!(
                n.saturating_sub(b) <= if stable { 64 } else { 256 },
                "per-PID GPU memory growth exceeded"
            );
        }
    }
    Ok(())
}

struct Fixture {
    source: DecodedImage,
    face: Vec<u8>,
    local: Vec<u8>,
    source_sha: String,
    case: u8,
}
impl Fixture {
    fn new(source: u8) -> Self {
        let mut pixels = Vec::with_capacity((W * H * 8) as usize);
        let mut face = vec![0; (W * H * 4) as usize];
        let mut local = vec![0; (W * H * 68) as usize];
        for y in 0..H {
            for x in 0..W {
                // Artificial textured fixture only; no user photos, models or external resources.
                let texture = if (x / 3 + y / 3) % 2 == 0 {
                    -0.035
                } else {
                    0.035
                };
                let spot = if (200..320).contains(&x) && (240..400).contains(&y) {
                    -0.13
                } else {
                    0.0
                };
                for v in [
                    0.52 + texture + spot + f32::from(source) * 0.025,
                    0.34 + texture + spot,
                    0.27 + texture + spot,
                    1.0,
                ] {
                    pixels.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
                if (90..680).contains(&x) && (90..850).contains(&y) {
                    face[((y * W + x) * 4) as usize] = 255;
                }
                local[((y * W + x) * 68) as usize] = 255;
            }
        }
        let source_sha = digest(&pixels);
        Self {
            source: DecodedImage {
                width: W,
                height: H,
                pixels_f16: pixels,
                encoding: SourceEncoding::GammaSrgb,
                as_shot_wb: None,
                format: "soak-artificial-v1".into(),
                exif: ExifInfo::default(),
            },
            face,
            local,
            source_sha,
            case: 0,
        }
    }
    fn install(&self, e: &ProductHalideEngine) -> Result<()> {
        e.load_source(&self.source)
    }
    fn state(&mut self, e: &ProductHalideEngine, case: u8) -> Result<AdjustParams> {
        self.case = case;
        let mut p = AdjustParams {
            skin_smooth: 85.0,
            lt_mask: 1.0,
            lt_semantic: 0.0,
            lt_exposure: 0.3,
            lt_dehaze: 25.0,
            ..AdjustParams::default()
        };
        if case >= 1 {
            p.skin_smooth = 35.0;
            p.keep_texture = 75.0;
            p.dehaze = 15.0;
        }
        for pixel in self.local.chunks_exact_mut(68) {
            pixel[0] = if case >= 2 { 0 } else { 255 };
        }
        for y in 0..H {
            for x in 0..W {
                self.face[((y * W + x) * 4) as usize] = if (90..680).contains(&x)
                    && (90..850).contains(&y)
                    && (case < 3 || x < W / 2)
                {
                    255
                } else {
                    0
                };
            }
        }
        e.set_face_mask_rgba(W, H, &self.face)?;
        e.set_local_mask_bank(W, H, 68, &self.local)?;
        let mut anchors = [[0.0; 4]; 64];
        let mut index = 0;
        for x in [0.35, 0.45] {
            for y in [0.4, 0.5, 0.6] {
                anchors[index] = [x, y, x + if x < 0.4 { -0.007 } else { 0.007 }, y];
                index += 1;
            }
        }
        e.set_geometry_anchors(if (4..7).contains(&case) {
            std::slice::from_ref(&anchors)
        } else {
            &[]
        })?;
        let patch = [95, 25, 120, 255].repeat(8 * 8);
        if (5..7).contains(&case) {
            e.set_inpaint_patches(&[([220, 260, 8, 8], &patch)])?;
            p.blemish = 90.0;
        } else {
            e.set_inpaint_patches(&[])?;
        }
        p.hdr_enabled = case == 6;
        if case == 7 {
            p = AdjustParams::default();
        }
        Ok(p)
    }
    fn key(&self, p: &AdjustParams) -> Result<String> {
        Ok(digest(&serde_json::to_vec(&(
            self.source_sha.as_str(),
            self.case,
            p,
            digest(&self.face),
            digest(&self.local),
        ))?))
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Hashes {
    preview: String,
    export: String,
    hdr: Option<String>,
}
fn frames(e: &ProductHalideEngine, p: &AdjustParams, edge: u32) -> Result<Hashes> {
    let preview = e.render_rgba(640, 960, p)?;
    ensure!(preview.rgba.len() == 640 * 960 * 4, "preview extent");
    let export = e.export_rgba_with_tile_edge(p, edge)?;
    ensure!((export.width, export.height) == (W, H), "export extent");
    let hdr = if p.hdr_enabled {
        let frame = e.export_hdr_rgba(p)?;
        let mut hash = Sha256::new();
        for value in &frame.rgba {
            hash.update(value.to_bits().to_le_bytes());
        }
        Some(format!("{:x}", hash.finalize()))
    } else {
        None
    };
    Ok(Hashes {
        preview: digest(&preview.rgba),
        export: digest(&export.rgba),
        hdr,
    })
}
fn identity(e: &ProductHalideEngine, expected: (u64, u64), pid: u32) -> Result<()> {
    ensure!(
        e.worker_pid()? == pid,
        "worker restarted: any PID change fails (maintenance reason unavailable in public facade)"
    );
    ensure!(
        e.source_identity() == Some(expected),
        "source identity changed unexpectedly"
    );
    let snap = e.active_snapshot()?.context("active snapshot missing")?;
    snap.validate()?;
    ensure!(
        (snap.source_id, snap.source_revision) == expected,
        "snapshot source identity mismatch"
    );
    ensure!(
        e.renderer_state()? == pm_render_contract::RendererState::Ready,
        "renderer not ready"
    );
    Ok(())
}
#[derive(Serialize)]
struct Report {
    schema_version: u32,
    status: String,
    gate_passed: bool,
    short_check_passed: bool,
    error: Option<String>,
    started_unix_seconds: u64,
    elapsed_seconds: f64,
    requested_seconds: u64,
    interval_seconds: u64,
    worker_path: PathBuf,
    manifest_path: PathBuf,
    worker_sha256: String,
    manifest_sha256: String,
    harness_sha256: String,
    worker_pid: u32,
    worker_restart_count: u64,
    parent_pid: u32,
    gpu_required: bool,
    backend_identity: Option<pm_render_contract::GpuIdentity>,
    rounds: u64,
    warmup_cases: u64,
    warmup_idle_resume_checks: u64,
    fresh_oracle_sessions: u64,
    source_switches: u64,
    source_identity: Option<(u64, u64)>,
    source_sha256: String,
    last_case: String,
    hashes: Option<Hashes>,
    reference_count: usize,
    reference_limit: usize,
    mapping_history_limit: u64,
    mapping_history_upper_bound: u64,
    projected_mapping_history_upper_bound: u64,
    qualification_elapsed_seconds: f64,
    state_case_counts: [u64; 8],
    idle_resume_checks: u64,
    baseline_worker: Sample,
    baseline_parent: Sample,
    latest_worker: Sample,
    latest_parent: Sample,
    peak_worker: Sample,
    peak_parent: Sample,
    hourly_checks: u64,
    max_round_gap_seconds: f64,
    completed_minutes: u64,
    minute_rounds: u64,
}
impl Report {
    fn publish(&mut self, evidence: &Path, start: Instant) -> Result<()> {
        self.elapsed_seconds = start.elapsed().as_secs_f64();
        atomic_json(&evidence.join("heartbeat.json"), self)?;
        atomic_json(&evidence.join("report.json"), self)
    }
    fn measure(&mut self, stable: bool) -> Result<()> {
        self.latest_worker = sample(self.worker_pid, self.gpu_required)?;
        self.latest_parent = sample(self.parent_pid, false)?;
        maximum(&mut self.peak_worker, self.latest_worker);
        maximum(&mut self.peak_parent, self.latest_parent);
        bounds(self.baseline_worker, self.latest_worker, true, stable)?;
        bounds(self.baseline_parent, self.latest_parent, false, stable)
    }
}
fn continuous_clock(elapsed: f64, wall_elapsed: f64) -> bool {
    (elapsed - wall_elapsed).abs() <= 5.0
}
fn qualifies(requested: u64, elapsed: f64, rounds: u64) -> bool {
    requested >= FULL_SECONDS
        && elapsed >= FULL_SECONDS as f64
        && elapsed >= requested as f64
        && rounds >= requested / 60 * 2
}
fn validate_files(r: &Report) -> Result<()> {
    same(
        &file_hash(Path::new("/proc/self/exe"))?,
        &r.harness_sha256,
        "running harness",
    )?;
    same(&file_hash(&r.worker_path)?, &r.worker_sha256, "worker")?;
    same(
        &file_hash(&r.manifest_path)?,
        &r.manifest_sha256,
        "final manifest",
    )?;
    let output = Command::new(&r.worker_path)
        .arg("aot-build-identity")
        .output()?;
    ensure!(output.status.success(), "worker AOT identity query failed");
    let identity: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    same(
        identity["deterministic_manifest_sha256"]
            .as_str()
            .context("worker embedded AOT manifest SHA missing")?,
        &r.manifest_sha256,
        "worker embedded AOT manifest",
    )
}
// A fresh engine is used once per source at warmup and hourly, never every round.
fn oracle(
    worker: &Path,
    refs: &mut BTreeMap<String, Hashes>,
    initial: bool,
    report: &mut Report,
) -> Result<()> {
    for source in 0..2 {
        let e = ProductHalideEngine::spawn(worker)?;
        let pid = e.worker_pid()?;
        let mut fixture = Fixture::new(source);
        fixture.install(&e)?;
        let expected = e.source_identity().context("oracle source identity")?;
        let neutral = frames(&e, &AdjustParams::default(), 1024)?;
        let mut previous = None;
        for case in 0..CASES {
            let p = fixture.state(&e, case)?;
            let key = fixture.key(&p)?;
            let result = frames(&e, &p, 1024)?;
            if case == 7 {
                ensure!(
                    result == neutral,
                    "exact zero does not match pristine default engine"
                );
            }
            if (4..=5).contains(&case) {
                ensure!(
                    previous.as_ref() != Some(&result),
                    "fixture has no observable {} effect source={source}",
                    LABELS[case as usize]
                );
            }
            previous = Some(result.clone());
            identity(&e, expected, pid)?;
            if initial {
                ensure!(
                    refs.len() < 16 && !refs.contains_key(&key),
                    "oracle key bound/collision"
                );
                refs.insert(key, result);
            } else {
                ensure!(
                    refs.get(&key) == Some(&result),
                    "hourly fresh-engine mismatch source={source} case={case}"
                );
            }
        }
        report.fresh_oracle_sessions += 1;
    }
    Ok(())
}
fn run(r: &mut Report, evidence: &Path, start: Instant, short: bool) -> Result<()> {
    validate_files(r)?;
    let worker = r.worker_path.clone();
    let e = ProductHalideEngine::spawn(&worker)?;
    r.worker_pid = e.worker_pid()?;
    r.gpu_required = e.backend_identity().backend == "cuda";
    r.backend_identity = Some(e.backend_identity().clone());
    let mut refs = BTreeMap::new();
    oracle(&worker, &mut refs, true, r)?;
    r.reference_count = refs.len();
    let mut fixture = Fixture::new(0);
    fixture.install(&e)?;
    let mut expected = e.source_identity().context("source identity")?;
    let mut warmup_worker = Sample::default();
    let mut warmup_parent = Sample::default();
    // Bound growth against all warm states, since zero strength leaves sidecar pages untouched.
    for source in 0..2 {
        if source == 1 {
            fixture = Fixture::new(1);
            fixture.install(&e)?;
            expected = e.source_identity().context("warm source")?;
        }
        for case in 0..CASES {
            let p = fixture.state(&e, case)?;
            let actual = frames(&e, &p, 511)?;
            ensure!(
                refs.get(&fixture.key(&p)?) == Some(&actual),
                "warmup mismatch source={source} case={case}"
            );
            identity(&e, expected, r.worker_pid)?;
            r.warmup_cases += 1;
            maximum(&mut warmup_worker, sample(r.worker_pid, r.gpu_required)?);
            maximum(&mut warmup_parent, sample(r.parent_pid, false)?);
            if case == 0 || case == 7 {
                std::thread::sleep(Duration::from_secs(4));
                ensure!(
                    frames(&e, &p, 511)? == actual,
                    "warmup idle-trim resume mismatch source={source} case={case}"
                );
                identity(&e, expected, r.worker_pid)?;
                r.warmup_idle_resume_checks += 1;
                maximum(&mut warmup_worker, sample(r.worker_pid, r.gpu_required)?);
                maximum(&mut warmup_parent, sample(r.parent_pid, false)?);
            }
        }
    }
    // Check the fixture has observable portrait, parameter and mask effects.
    let distinct: std::collections::BTreeSet<_> = refs.values().map(|v| &v.export).collect();
    ensure!(
        distinct.len() >= 8,
        "fixture does not exercise changed pixels"
    );
    r.baseline_worker = warmup_worker;
    r.baseline_parent = warmup_parent;
    r.peak_worker = r.baseline_worker;
    r.peak_parent = r.baseline_parent;
    r.mapping_history_upper_bound = 256; // Conservative warmup/source/implicit-sidecar reserve.
    let active = Instant::now();
    let mut next_hour = Duration::from_secs(3600);
    let mut last_round = active;
    let mut minute = 0;
    let mut in_minute = 0;
    r.status = "running".into();
    r.publish(evidence, start)?;
    loop {
        let case = (r.rounds % u64::from(CASES)) as u8;
        if case == 0 {
            fixture = Fixture::new(((r.rounds / u64::from(CASES)) % 2) as u8);
            fixture.install(&e)?;
            expected = e.source_identity().context("round source")?;
            r.source_switches += 1;
            r.mapping_history_upper_bound += 2;
        }
        r.mapping_history_upper_bound += 8; // Four uploads, reserve two identities per upload.
        ensure!(
            r.mapping_history_upper_bound < r.mapping_history_limit,
            "mapping-history budget exhausted; no maintenance restart is authorized"
        );
        let p = fixture.state(&e, case)?;
        let key = fixture.key(&p)?;
        let actual = frames(&e, &p, if r.rounds % 2 == 0 { 511 } else { 383 })?;
        ensure!(
            refs.get(&key) == Some(&actual),
            "persistent/fresh mismatch round={} case={case}",
            r.rounds
        );
        identity(&e, expected, r.worker_pid)?;
        r.measure(false)?;
        // No requests during this actual wallclock sleep: the service trims after 3 seconds.
        std::thread::sleep(Duration::from_secs(r.interval_seconds));
        r.measure(false)?;
        let resumed = frames(&e, &p, 511)?;
        ensure!(
            resumed == actual,
            "idle-trim resume/repeated-frame mismatch"
        );
        identity(&e, expected, r.worker_pid)?;
        r.idle_resume_checks += 1;
        r.rounds += 1;
        r.state_case_counts[case as usize] += 1;
        r.source_identity = Some(expected);
        r.source_sha256 = fixture.source_sha.clone();
        r.last_case = LABELS[case as usize].into();
        r.hashes = Some(actual);
        let now = Instant::now();
        let wall_elapsed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64()
            - r.started_unix_seconds as f64;
        ensure!(
            continuous_clock(start.elapsed().as_secs_f64(), wall_elapsed),
            "wallclock discontinuity or machine suspend breaks continuous qualification"
        );
        r.max_round_gap_seconds = r
            .max_round_gap_seconds
            .max(now.duration_since(last_round).as_secs_f64());
        last_round = now;
        let current_minute = active.elapsed().as_secs() / 60;
        if current_minute > minute {
            ensure!(
                current_minute == minute + 1 && in_minute >= 2,
                "fewer than two completed real-operation rounds in minute {minute}"
            );
            minute = current_minute;
            in_minute = 0;
            r.completed_minutes = minute;
        }
        in_minute += 1;
        r.minute_rounds = in_minute;
        r.measure(false)?;
        if active.elapsed() >= next_hour {
            validate_files(r)?;
            same(
                &digest(&fixture.source.pixels_f16),
                &fixture.source_sha,
                "hourly immutable source",
            )?;
            identity(&e, expected, r.worker_pid)?;
            r.measure(true)?;
            oracle(&worker, &mut refs, false, r)?;
            r.hourly_checks += 1;
            next_hour += Duration::from_secs(3600);
        }
        r.qualification_elapsed_seconds = active.elapsed().as_secs_f64();
        r.publish(evidence, start)?;
        // Exactly one line per completed minute; worker stderr is disabled by the driver.
        if current_minute > 0 && in_minute == 1 {
            eprintln!(
                "soak minute={current_minute} rounds={} worker={} rss={} fd={}",
                r.rounds, r.worker_pid, r.latest_worker.rss_bytes, r.latest_worker.fd_count
            );
        }
        if (short && r.rounds >= 3) || (!short && active.elapsed().as_secs() >= r.requested_seconds)
        {
            break;
        }
    }
    validate_files(r)?;
    same(
        &digest(&fixture.source.pixels_f16),
        &fixture.source_sha,
        "final immutable source",
    )?;
    identity(&e, expected, r.worker_pid)?;
    r.measure(true)?;
    r.qualification_elapsed_seconds = active.elapsed().as_secs_f64();
    r.gate_passed = !short
        && qualifies(
            r.requested_seconds,
            r.qualification_elapsed_seconds,
            r.rounds,
        );
    r.short_check_passed = !r.gate_passed;
    r.status = if r.gate_passed {
        "PASS_10MIN"
    } else {
        "SHORT_CHECK_ONLY"
    }
    .into();
    Ok(())
}
fn number(name: &str, default: u64) -> Result<u64> {
    std::env::var(name).map_or(Ok(default), |s| Ok(s.parse()?))
}
#[test]
fn elapsed_product_worker_soak() -> Result<()> {
    if std::env::var("PM_HALIDE_RUN_SOAK").as_deref() != Ok("1") {
        eprintln!("SKIP real 10-minute Halide soak: set PM_HALIDE_RUN_SOAK=1 explicitly");
        return Ok(());
    }
    let start = Instant::now();
    let evidence = fs::canonicalize(std::env::var("PM_HALIDE_SOAK_REPORT_DIR")?)?;
    let root = fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/evidence/soak-v41"),
    )?;
    ensure!(
        evidence.starts_with(&root) && evidence != root,
        "evidence must be a private run directory below build/evidence/soak-v41"
    );
    fs::set_permissions(&evidence, fs::Permissions::from_mode(0o700))?;
    let worker = fs::canonicalize(std::env::var("PM_HALIDE_WORKER")?)?;
    let manifest = fs::canonicalize(std::env::var("PM_HALIDE_SOAK_MANIFEST")?)?;
    let seconds = number("PM_HALIDE_SOAK_SECONDS", FULL_SECONDS)?;
    let interval = number("PM_HALIDE_SOAK_INTERVAL_SECONDS", 24)?;
    ensure!(
        (10..=30).contains(&interval),
        "soak rest must be 10..30 actual seconds"
    );
    let short = seconds < FULL_SECONDS;
    let max_rounds = if short { 3 } else { seconds / interval + 2 };
    let projected_mappings = 256 + max_rounds * 8 + max_rounds.div_ceil(8) * 2;
    ensure!(projected_mappings < 65_536, "duration/interval would exhaust incoming mapping history ({projected_mappings}); increase rest or reduce duration");
    let gpu = worker
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.contains("cuda"));
    let mut r = Report {
        schema_version: 1,
        status: "initializing".into(),
        gate_passed: false,
        short_check_passed: false,
        error: None,
        started_unix_seconds: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        elapsed_seconds: 0.0,
        requested_seconds: seconds,
        interval_seconds: interval,
        worker_sha256: file_hash(&worker)?,
        manifest_sha256: file_hash(&manifest)?,
        harness_sha256: file_hash(Path::new("/proc/self/exe"))?,
        worker_path: worker,
        manifest_path: manifest,
        worker_pid: 0,
        worker_restart_count: 0,
        parent_pid: std::process::id(),
        gpu_required: gpu,
        backend_identity: None,
        rounds: 0,
        warmup_cases: 0,
        warmup_idle_resume_checks: 0,
        fresh_oracle_sessions: 0,
        source_switches: 0,
        source_identity: None,
        source_sha256: String::new(),
        last_case: String::new(),
        hashes: None,
        reference_count: 0,
        reference_limit: 16,
        mapping_history_limit: 65_536,
        mapping_history_upper_bound: 0,
        projected_mapping_history_upper_bound: projected_mappings,
        qualification_elapsed_seconds: 0.0,
        state_case_counts: [0; 8],
        idle_resume_checks: 0,
        baseline_worker: Sample::default(),
        baseline_parent: Sample::default(),
        latest_worker: Sample::default(),
        latest_parent: Sample::default(),
        peak_worker: Sample::default(),
        peak_parent: Sample::default(),
        hourly_checks: 0,
        max_round_gap_seconds: 0.0,
        completed_minutes: 0,
        minute_rounds: 0,
    };
    r.publish(&evidence, start)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(&mut r, &evidence, start, short)
    }));
    let error = match result {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(format!("{e:#}")),
        Err(_) => Some("harness panic".into()),
    };
    if let Some(error) = error {
        r.status = "FAIL".into();
        r.worker_restart_count = u64::from(error.contains("worker restarted"));
        r.error = Some(error);
        r.gate_passed = false;
        r.short_check_passed = false;
        r.publish(&evidence, start)?;
        bail!("soak failed: {}", r.error.as_deref().unwrap());
    }
    r.publish(&evidence, start)?;
    Ok(())
}
#[test]
fn soak_driver_selfcheck() {
    assert!(same("bad", "expected", "injected corrupt hash").is_err());
    assert!(continuous_clock(60.0, 60.9));
    assert!(!continuous_clock(60.0, 120.0));
    assert!(!continuous_clock(60.0, 0.0));
    assert!(!qualifies(30, 600.0, 20000));
    assert!(!qualifies(FULL_SECONDS, 599.0, 20000));
    assert!(!qualifies(FULL_SECONDS, 600.0, 19));
    assert!(qualifies(FULL_SECONDS, 600.0, 20));
    assert!(!qualifies(900, 900.0, 29));
    let base = Sample {
        rss_bytes: 100 * MIB,
        fd_count: 20,
        gpu_mib: Some(100),
        ..Sample::default()
    };
    assert!(bounds(
        base,
        Sample {
            rss_bytes: base.rss_bytes + 257 * MIB,
            ..base
        },
        true,
        false
    )
    .is_err());
    assert!(bounds(
        base,
        Sample {
            fd_count: 85,
            ..base
        },
        true,
        false
    )
    .is_err());
    assert!(bounds(
        base,
        Sample {
            gpu_mib: Some(165),
            ..base
        },
        true,
        true
    )
    .is_err());
    assert!(bounds(base, base, true, true).is_ok());
    let rounds = FULL_SECONDS / 24 + 2;
    assert!(256 + rounds * 8 + rounds.div_ceil(8) * 2 < 65_536);
    let rounds = FULL_SECONDS / 10 + 2;
    assert!(256 + rounds * 8 + rounds.div_ceil(8) * 2 < 65_536);
    let rounds: u64 = 65_536 / 8;
    assert!(256 + rounds * 8 + rounds.div_ceil(8) * 2 >= 65_536);
}
