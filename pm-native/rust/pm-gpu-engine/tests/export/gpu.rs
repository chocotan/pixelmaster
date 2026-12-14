#[path = "callback_renderer.rs"]
mod callback_renderer;
use crate::export::*;
use crate::streaming::{descriptor, parameters, snapshot};
use anyhow::{ensure, Result};
use callback_renderer::CallbackRenderer;
use pm_gpu_engine::GpuContext;
use pm_render_contract::{ElementType, RenderExtent};
use std::{fs, path::PathBuf, process::Command};

struct BytesSink {
    width: u32,
    bpp: usize,
    bytes: Vec<u8>,
}
impl TileSink for BytesSink {
    fn write_tile(&mut self, r: &TileRequest<'_>, output: &RenderedTile) -> Result<()> {
        let bytes = match &output.pixels {
            TilePixels::Rgba8(v) => v.clone(),
            TilePixels::Rgba32Float(v) => v.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        };
        let row = r.tile.region.extent.width as usize * self.bpp;
        for (y, data) in bytes.chunks_exact(row).enumerate() {
            let offset = ((r.tile.region.origin_y as usize + y) * self.width as usize
                + r.tile.region.origin_x as usize)
                * self.bpp;
            self.bytes[offset..offset + row].copy_from_slice(data);
        }
        Ok(())
    }
}

fn run(
    ctx: &GpuContext,
    source: SourceDescriptor,
    bytes: &[u8],
    affine: [f32; 6],
    size: [u32; 2],
    edge: u32,
    hdr: bool,
    ev: f32,
) -> Result<(BytesSink, ExportReport, u64)> {
    let mut reader = SliceSource::new(
        source,
        bytes,
        source.extent.width as usize * source.bytes_per_pixel()? as usize,
    )?;
    let plan = TilePlan::new(RenderExtent::source(size[0], size[1])?, edge, Halo::new(7)?)?;
    let job = ExportJob::new(
        plan,
        source,
        snapshot(),
        parameters(hdr, ev),
        384 << 20,
        1 << 30,
    )?;
    let mut renderer = CallbackRenderer::new(ctx, affine);
    let bpp = job.output().format().bytes_per_pixel() as usize;
    let mut sink = BytesSink {
        width: size[0],
        bpp,
        bytes: vec![0; size[0] as usize * size[1] as usize * bpp],
    };
    let report = job.execute(
        &mut reader,
        &AffineSource::new(affine, Sampling::Bilinear)?,
        &mut renderer,
        &mut sink,
    )?;
    ensure!(
        report.peak_tracked_gpu_bytes == renderer.observed_peak,
        "reported GPU peak differs from actual resource inventory"
    );
    Ok((sink, report, renderer.observed_peak))
}

#[test]
fn callback_shader_variants_validate_without_hidden_fragments() {
    for format in ["rgba8unorm", "rgba32float"] {
        let shader = include_str!("callback.wgsl").replace("OUTPUT_FORMAT", format);
        let module = naga::front::wgsl::parse_str(&shader).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
#[ignore = "real GPU + native CPU JIT reference; run ml/tools/verify_export.sh with PM_GPU_INDEX=0, single-threaded"]
fn real_gpu_callback_tiles_match_whole_frame_and_native_cpu_reference() -> Result<()> {
    ensure!(
        std::env::var("PM_GPU_INDEX").as_deref() == Ok("0"),
        "GPU export probe requires PM_GPU_INDEX=0"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = root.join("ml/qa/wgpu-phase3/export");
    let reference = out.join(crate::reference_fixture::name("export-reference"));
    ensure!(
        reference.is_file(),
        "build native reference with ml/tools/verify_export.sh"
    );
    fs::create_dir_all(&out)?;
    let ctx = GpuContext::new()?;
    let cases = [
        (
            "outside-source",
            [107, 79],
            [165., 7., -12., -5., 131., -17.],
        ),
        ("neutral", [127, 91], [127., 0., 0., 0., 91., 0.]),
        ("rotate", [91, 127], [0., -127., 127., 91., 0., 0.]),
        ("flip-crop", [91, 67], [-91., 0., 108., 0., 67., 9.]),
    ];
    let mut rows = Vec::new();
    for (name, size, affine) in cases {
        for f16_input in [false, true] {
            for (hdr, ev) in [(false, 0.), (true, 3.)] {
                let label = format!(
                    "{name}-{}-{}",
                    if f16_input { "f16" } else { "f32" },
                    if hdr { "hdr" } else { "sdr" }
                );
                let mut source = descriptor([127, 91]);
                source.element_type = if f16_input {
                    ElementType::F16
                } else {
                    ElementType::F32
                };
                let values: Vec<f32> = (0..127 * 91)
                    .flat_map(|i| {
                        let x = i % 127;
                        let y = i / 127;
                        let scale = if hdr { 12.0 } else { 1.0 };
                        [
                            ((x * 13 + y * 3) % 251) as f32 / 250. * scale,
                            ((x * 2 + y * 7) % 239) as f32 / 238. * scale,
                            (x + y) as f32 / 216. * scale,
                            ((x + y * 3) % 17) as f32 / 16.,
                        ]
                    })
                    .map(|v| {
                        if f16_input {
                            half::f16::from_f32(v).to_f32()
                        } else {
                            v
                        }
                    })
                    .collect();
                let native_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let input_bytes: Vec<u8> = if f16_input {
                    values
                        .iter()
                        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                        .collect()
                } else {
                    native_bytes.clone()
                };
                let path = out.join(format!("{label}.input.rgba32"));
                fs::write(&path, native_bytes)?;
                let (full, _, _) = run(&ctx, source, &input_bytes, affine, size, 2048, hdr, ev)?;
                let (tiled, report, observed) =
                    run(&ctx, source, &input_bytes, affine, size, 31, hdr, ev)?;
                ensure!(
                    full.bytes == tiled.bytes,
                    "{label}: tile seams differ from same GPU whole-frame callback"
                );
                let reference_path = out.join(format!("{label}.reference"));
                let status = Command::new(&reference)
                    .arg(&path)
                    .args(["127", "91"])
                    .args(size.map(|v| v.to_string()))
                    .args(affine.map(|v| v.to_string()))
                    .arg(if hdr { "1" } else { "0" })
                    .arg(ev.to_string())
                    .arg(&reference_path)
                    .env("HL_NUM_THREADS", "4")
                    .status()?;
                ensure!(status.success(), "native reference failed for {label}");
                let reference = fs::read(&reference_path)?;
                ensure!(
                    reference.len() == tiled.bytes.len(),
                    "reference length mismatch"
                );
                let (max_error, psnr, alpha_error) = if hdr {
                    let floats = |bytes: &[u8]| {
                        bytes
                            .chunks_exact(4)
                            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                            .collect::<Vec<_>>()
                    };
                    let a = floats(&reference);
                    let b = floats(&tiled.bytes);
                    let max = a
                        .iter()
                        .zip(&b)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    let alpha = a
                        .chunks_exact(4)
                        .zip(b.chunks_exact(4))
                        .map(|(a, b)| (a[3] - b[3]).abs())
                        .fold(0f32, f32::max);
                    // Fixed scene-linear bound for this Float tail probe; never substitute an SDR metric.
                    ensure!(
                        max <= 0.00002 && alpha <= 0.000002,
                        "{label}: Float tail error {max}, alpha {alpha}"
                    );
                    (f64::from(max), 0., f64::from(alpha))
                } else {
                    let mut max = 0u8;
                    let mut sum = 0f64;
                    let mut count = 0;
                    let mut alpha = 0u8;
                    for (i, (a, b)) in reference.iter().zip(&tiled.bytes).enumerate() {
                        if i % 4 == 3 {
                            alpha = alpha.max(a.abs_diff(*b));
                        } else {
                            let d = a.abs_diff(*b);
                            max = max.max(d);
                            sum += f64::from(d).powi(2);
                            count += 1;
                        }
                    }
                    let psnr = if sum == 0. {
                        999.
                    } else {
                        10. * (255f64.powi(2) / (sum / count as f64)).log10()
                    };
                    let gate = if name == "neutral" { 65. } else { 54. };
                    ensure!(
                        max <= 1 && psnr >= gate && alpha <= 1,
                        "{label}: SDR max {max}, PSNR {psnr}, alpha {alpha}"
                    );
                    (f64::from(max), psnr, f64::from(alpha))
                };
                fs::write(out.join(format!("{label}.gpu")), &tiled.bytes)?;
                rows.push(format!("{{\"case\":\"{label}\",\"width\":{},\"height\":{},\"hdr\":{hdr},\"max_error\":{max_error},\"rgb_psnr_db\":{psnr},\"alpha_max_error\":{alpha_error},\"tile_seam_mismatches\":0,\"tiles\":{},\"tracked_gpu_peak_bytes\":{observed}}}", size[0], size[1], report.tiles_written));
            }
        }
    }
    let identity = format!("{:?}", ctx.identity)
        .replace('"', "'")
        .replace('\\', "/");
    fs::write(out.join("gpu-report.json"), format!("{{\"scope\":\"real GPU test callback: affine S1 + native SDR pack/Float final tail; NOT full product export/HDR tone pipeline\",\"gpu\":\"{identity}\",\"full_100mp_gpu_export_verified\":false,\"cases\":[{}]}}\n", rows.join(",\n")))?;
    println!("16 real GPU callback / native CPU component reference cases passed; exact tile seams; 100MP is planning-only");
    Ok(())
}
