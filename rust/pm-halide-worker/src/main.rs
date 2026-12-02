use pm_halide_worker::runtime;

use anyhow::{bail, Context, Result};
use pm_render_contract::{
    CandidateCase, ProtocolSocket, RenderExtent, WorkerResponse, CONTRACT_VERSION,
};
use std::env;
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::thread;
use std::time::{Duration, Instant};

fn main() {
    if let Err(error) = run() {
        eprintln!("pm-halide-worker: {error:#}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let backend = option_env!("PM_HALIDE_BACKEND").unwrap_or("stub");
    if backend != "cpu" && backend != "stub" && env::var_os("HL_GPU_DEVICE").is_none() {
        env::set_var("HL_GPU_DEVICE", "0");
    }
    let arguments: Vec<String> = env::args().skip(1).collect();
    let command = arguments.first().map(String::as_str).unwrap_or("help");
    match command {
        "probe" => {
            require_no_extra(&arguments, 1)?;
            let identity = runtime::probe()?;
            print_json(&WorkerResponse::Probe {
                contract_version: CONTRACT_VERSION,
                identity,
            })
        }
        "render" => render_command(&arguments[1..]),
        "render-source" => render_source_command(&arguments[1..]),
        "serve" => serve_command(&arguments[1..]),
        "hang" => {
            let milliseconds = option(&arguments[1..], "--milliseconds")?
                .unwrap_or("30000")
                .parse::<u64>()
                .context("invalid --milliseconds")?;
            thread::sleep(Duration::from_millis(milliseconds));
            Ok(())
        }
        "aot-build-dir" => aot_build_dir(),
        "aot-build-identity" => aot_build_identity(),
        "help" | "--help" | "-h" => {
            println!(
                "pm-halide-worker <probe|render|render-source|serve|hang|aot-build-dir|aot-build-identity>\n\
                 render options: --width N --height N --case NAME --exposure F --samples N\n\
                 render-source options: --width N --height N --source-rgb-f32 PATH --samples N\n\
                 serve options: --fd N"
            );
            Ok(())
        }
        other => bail!("unknown command: {other}"),
    }
}

fn render_command(arguments: &[String]) -> Result<()> {
    let command_started = Instant::now();
    let width = required_option(arguments, "--width")?
        .parse::<u32>()
        .context("invalid --width")?;
    let height = required_option(arguments, "--height")?
        .parse::<u32>()
        .context("invalid --height")?;
    let case = option(arguments, "--case")?
        .unwrap_or("ramp")
        .parse::<CandidateCase>()?;
    let exposure = option(arguments, "--exposure")?
        .unwrap_or("0")
        .parse::<f32>()
        .context("invalid --exposure")?;
    let samples = option(arguments, "--samples")?
        .unwrap_or("30")
        .parse::<u32>()
        .context("invalid --samples")?;
    if !exposure.is_finite() {
        bail!("--exposure must be finite");
    }
    let extent = RenderExtent::preview(width, height)?;
    let mut metrics = runtime::render(extent, case, exposure, samples)?;
    metrics.command_wall_ms = command_started.elapsed().as_secs_f64() * 1000.0;
    print_json(&WorkerResponse::Render {
        contract_version: CONTRACT_VERSION,
        metrics,
    })
}

fn serve_command(arguments: &[String]) -> Result<()> {
    #[cfg(target_os = "linux")]
    let socket = {
        let raw_fd = required_option(arguments, "--fd")?
            .parse::<i32>()
            .context("invalid --fd")?;
        if raw_fd < 3 {
            bail!("protocol fd must be at least 3");
        }
        if unsafe { libc::fcntl(raw_fd, libc::F_GETFD) } < 0 {
            return Err(std::io::Error::last_os_error()).context("--fd is not open");
        }
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(raw_fd) };
        ProtocolSocket::from_owned_fd(fd)
    };
    #[cfg(not(target_os = "linux"))]
    let socket = {
        use std::io::Write;
        let addr = required_option(arguments, "--addr")?;
        let token = env::var("PM_PROTOCOL_TOKEN")
            .context("missing PM_PROTOCOL_TOKEN for serve --addr")?;
        if token.len() != 32 {
            bail!("PM_PROTOCOL_TOKEN must be 32 ASCII hex bytes");
        }
        let mut stream = std::net::TcpStream::connect(addr)
            .with_context(|| format!("connect to parent protocol socket at {addr}"))?;
        let _ = stream.set_nodelay(true);
        stream
            .write_all(token.as_bytes())
            .context("send protocol auth token")?;
        stream.flush().context("flush protocol auth token")?;
        ProtocolSocket::from_tcp_stream(stream)
    };
    if cfg!(debug_assertions) {
        let mapping_capacity = env::var_os("PM_HALIDE_TEST_MAPPING_CAPACITY")
            .map(|capacity| {
                capacity
                    .to_str()
                    .context("PM_HALIDE_TEST_MAPPING_CAPACITY is not UTF-8")?
                    .parse::<usize>()
                    .context("invalid PM_HALIDE_TEST_MAPPING_CAPACITY")
            })
            .transpose()?;
        let render_failures = env::var_os("PM_HALIDE_TEST_RENDER_FAILURES")
            .map(|failures| {
                failures
                    .to_str()
                    .context("PM_HALIDE_TEST_RENDER_FAILURES is not UTF-8")?
                    .parse::<usize>()
                    .context("invalid PM_HALIDE_TEST_RENDER_FAILURES")
            })
            .transpose()?;
        let request_delay = env::var_os("PM_HALIDE_TEST_REQUEST_DELAY_MS")
            .map(|milliseconds| {
                milliseconds
                    .to_str()
                    .context("PM_HALIDE_TEST_REQUEST_DELAY_MS is not UTF-8")?
                    .parse::<u64>()
                    .map(Duration::from_millis)
                    .context("invalid PM_HALIDE_TEST_REQUEST_DELAY_MS")
            })
            .transpose()?;
        if mapping_capacity.is_some() || render_failures.is_some() || request_delay.is_some() {
            pm_halide_worker::service::serve_with_test_configuration(
                socket,
                mapping_capacity,
                render_failures.unwrap_or(0),
                request_delay.unwrap_or(Duration::ZERO),
            )?;
            return Ok(());
        }
    }
    pm_halide_worker::service::serve(socket)?;
    Ok(())
}

fn render_source_command(arguments: &[String]) -> Result<()> {
    let command_started = Instant::now();
    let width = required_option(arguments, "--width")?
        .parse::<u32>()
        .context("invalid --width")?;
    let height = required_option(arguments, "--height")?
        .parse::<u32>()
        .context("invalid --height")?;
    let samples = option(arguments, "--samples")?
        .unwrap_or("5")
        .parse::<u32>()
        .context("invalid --samples")?;
    let source_path = required_option(arguments, "--source-rgb-f32")?;
    let extent = RenderExtent::preview(width, height)?;
    let bytes = std::fs::read(source_path).context("failed to read private RGB-f32 source")?;
    if bytes.len() % std::mem::size_of::<f32>() != 0 {
        bail!("private RGB-f32 source has a partial float");
    }
    let source_rgb: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect();
    drop(bytes);
    let mut metrics = runtime::render_external(extent, &source_rgb, samples)?;
    metrics.command_wall_ms = command_started.elapsed().as_secs_f64() * 1000.0;
    print_json(&WorkerResponse::Render {
        contract_version: CONTRACT_VERSION,
        metrics,
    })
}

fn required_option<'a>(arguments: &'a [String], name: &str) -> Result<&'a str> {
    option(arguments, name)?.with_context(|| format!("missing {name}"))
}

fn option<'a>(arguments: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let mut values = arguments.iter();
    while let Some(argument) = values.next() {
        if argument == name {
            return values
                .next()
                .map(String::as_str)
                .map(Some)
                .with_context(|| format!("missing value after {name}"));
        }
    }
    Ok(None)
}

fn require_no_extra(arguments: &[String], expected: usize) -> Result<()> {
    if arguments.len() == expected {
        Ok(())
    } else {
        bail!("unexpected arguments after {}", arguments[0])
    }
}

fn print_json(value: &WorkerResponse) -> Result<()> {
    println!("{}", serde_json::to_string(value)?);
    Ok(())
}

#[cfg(feature = "halide-aot")]
fn aot_build_identity() -> Result<()> {
    println!(
        "{}",
        serde_json::json!({
            "schema_version": 3,
            "backend": env!("PM_HALIDE_BACKEND"),
            "target_request": env!("PM_HALIDE_TARGET"),
            "aot_build_dir": env!("PM_HALIDE_AOT_BUILD_DIR"),
            "deterministic_manifest_sha256": env!("PM_HALIDE_AOT_MANIFEST_SHA256"),
            "artifacts": {
                "tone_color_preview_object_sha256": env!("PM_HALIDE_U5_PREVIEW_OBJECT_SHA256"),
                "tone_color_export_object_sha256": env!("PM_HALIDE_U5_EXPORT_OBJECT_SHA256"),
                "tone_color_preview_device_code_sha256": env!("PM_HALIDE_U5_PREVIEW_DEVICE_CODE_SHA256"),
                "tone_color_export_device_code_sha256": env!("PM_HALIDE_U5_EXPORT_DEVICE_CODE_SHA256"),
                "linked_archive_sha256": env!("PM_HALIDE_LINKED_ARCHIVE_SHA256"),
            }
        })
    );
    Ok(())
}

#[cfg(not(feature = "halide-aot"))]
fn aot_build_identity() -> Result<()> {
    bail!("pm-halide-worker was built without the development-only halide-aot feature")
}

#[cfg(feature = "halide-aot")]
fn aot_build_dir() -> Result<()> {
    println!("{}", env!("PM_HALIDE_AOT_BUILD_DIR"));
    Ok(())
}

#[cfg(not(feature = "halide-aot"))]
fn aot_build_dir() -> Result<()> {
    bail!("pm-halide-worker was built without the development-only halide-aot feature")
}
