//! Consumes actual NativeSourceCache RenderAdjusted fixtures, never the CPU oracle.
#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{
    passes::{
        s2_denoise_dehaze::{guide_scratch_extents, DenoiseDehazePass, GuideScratch},
        s7_color_finish::ColorPass,
    },
    uniforms::color::{ColorParams, ColorSidecars, PointColor},
    GpuContext,
};
use pm_render_contract::RenderParameterBlock;
use std::{fs, path::Path};

fn texture(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("native S7 parity"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, t: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * bpp),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
fn read(ctx: &GpuContext, mut encoder: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<u8> {
    let stride = (t.width() * 4).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("native S7 readback"),
        size: u64::from(stride) * u64::from(t.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let out = mapped
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..t.width() as usize * 4].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    out
}
fn pack(block: &RenderParameterBlock, w: u32, h: u32) -> ColorParams {
    let get = |i| block.get(i);
    let mut p = ColorParams {
        controls: [get(15), get(16), get(1750), get(1751)],
        finish: [get(164), get(165), get(1719), get(172)],
        vignette: [get(166), get(167), get(1716), get(1717)],
        vignette_extra: [get(1718), get(1715), 0., 0.],
        grade_control: [get(1631), get(1632), get(1633), get(1610)],
        calibration_sat: [get(40), get(42), get(44), 0.],
        config: [u32::from(get(17) > 0.5), get(1634).round() as u32, 0, 0],
        canvas: [w as f32, h as f32, 0., 0.],
        parametric: [get(1720), get(1721), get(1722), get(1723)],
        parametric_splits: [get(1724), get(1725), get(1726), 0.],
        ..Default::default()
    };
    for i in 0..8 {
        for c in 0..3 {
            p.hsl[i][c] = get(45 + i * 3 + c);
        }
        p.bw_mix[i / 4][i % 4] = get(1611 + i);
    }
    for i in 0..4 {
        for c in 0..3 {
            p.grading[i][c] = get(1619 + i * 3 + c);
        }
    }
    for i in 0..p.config[1] as usize {
        let b = 1635 + i * 10;
        p.points[i] = PointColor {
            sample: [get(b), get(b + 1), get(b + 2), get(b + 6)],
            adjustment: [get(b + 3), get(b + 4), get(b + 5), 0.],
            widths: [get(b + 7), get(b + 8), get(b + 9), 0.],
        };
    }
    p
}
fn sha_file(path: &Path) -> String {
    let result = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap();
    assert!(result.status.success(), "cannot hash {}", path.display());
    String::from_utf8(result.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned()
}
fn ppm(path: &Path, rgba: &[u8], w: u32, h: u32) {
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in rgba.chunks_exact(4) {
        bytes.extend_from_slice(&p[..3]);
    }
    fs::write(path, bytes).unwrap();
}
#[test]
#[ignore = "requires explicitly selected GPU and native fixtures from pm-engine wgpu_color_parity"]
fn gpu_s7_matches_native_production_reference() {
    let dir = std::env::var_os("PM_WGPU_QA_OUTPUT").map(std::path::PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/color-native"));
    let report = dir.join("report.json");
    if report.exists() {
        fs::remove_file(&report).unwrap();
    }
    let index = fs::read_to_string(dir.join("cases.tsv"))
        .expect("first run cargo run -p pm-engine --features wgpu-backend --bin wgpu_color_parity");
    let reference = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
    assert!(
        reference.contains(&sha_file(&dir.join("source.f16"))),
        "native source hash no longer matches reference provenance"
    );
    assert!(index.lines().count() >= 20, "native gate needs >=20 cases");
    let rows: Vec<_> = index
        .lines()
        .map(|line| {
            let v: Vec<_> = line.split('\t').collect();
            assert_eq!(v.len(), 3);
            (
                v[0],
                v[1].parse::<u32>().unwrap(),
                v[2].parse::<u32>().unwrap(),
            )
        })
        .collect();
    let (w, h) = (rows[0].1, rows[0].2);
    assert!(w.max(h) <= 512);
    let source = fs::read(dir.join("source.f16")).unwrap();
    assert_eq!(source.len(), (w * h * 8) as usize);
    let source_f32: Vec<f32> = source
        .chunks_exact(2)
        .map(|v| half::f16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).to_f32())
        .collect();
    let ctx = GpuContext::new().unwrap();
    let color = ColorPass::new(&ctx.device).unwrap();
    let detail = DenoiseDehazePass::new(&ctx.device);
    let input = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let source32 = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let guide = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let scratch = guide_scratch_extents(w, h)
        .unwrap()
        .map(|(w, h)| texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float));
    let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm);
    upload(&ctx, &input, &source, 8);
    upload(&ctx, &source32, bytemuck::cast_slice(&source_f32), 16);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    detail
        .encode_guide(
            &ctx.device,
            &mut encoder,
            &source32,
            &guide,
            &GuideScratch {
                horizontal_stats: &scratch[0],
                coefficients: &scratch[1],
                horizontal_coefficients: &scratch[2],
            },
        )
        .unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    let mut results = Vec::new();
    let mut failures = Vec::new();
    for (name, width, height) in rows {
        assert_eq!((width, height), (w, h));
        for suffix in ["params", "curve", "halide.rgba"] {
            assert!(
                reference.contains(&sha_file(&dir.join(format!("{name}.{suffix}")))),
                "{name} {suffix} no longer matches native reference provenance"
            );
        }
        let block = RenderParameterBlock::from_canonical_bytes(
            &fs::read(dir.join(format!("{name}.params"))).unwrap(),
        )
        .unwrap();
        let p = pack(&block, w, h);
        assert_eq!(p.finish[3], 0., "RAW defaults were injected");
        let curve = fs::read(dir.join(format!("{name}.curve"))).unwrap();
        let values: Vec<_> = curve
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let side = ColorSidecars {
            curves: values
                .chunks_exact(4)
                .map(|v| v.try_into().unwrap())
                .collect(),
            ..Default::default()
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        color
            .encode(
                &ctx.device,
                &mut encoder,
                &input,
                &guide,
                &output,
                &p,
                &side,
            )
            .unwrap();
        let actual = read(&ctx, encoder, &output);
        let expected = fs::read(dir.join(format!("{name}.halide.rgba"))).unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut max = 0u8;
        let mut alpha = 0u8;
        let mut square = 0u64;
        let mut changed = 0;
        let mut diff = Vec::with_capacity(actual.len());
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            let d = a.abs_diff(*b);
            max = max.max(d);
            if i % 4 == 3 {
                alpha = alpha.max(d);
                diff.push(255);
            } else {
                square += u64::from(d) * u64::from(d);
                changed += usize::from(d != 0);
                diff.push(d.saturating_mul(16));
            }
        }
        let psnr = if square == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (square as f64 / (w * h * 3) as f64)).log10()
        };
        let passed = max <= 1 && alpha == 0 && psnr >= 54.;
        if !passed {
            failures.push(name.to_owned());
        }
        eprintln!("native S7 {name}: max={max}, alpha={alpha}, psnr={psnr:.3}, changed={changed}");
        fs::write(dir.join(format!("{name}.wgpu.rgba")), &actual).unwrap();
        ppm(&dir.join(format!("{name}-halide.ppm")), &expected, w, h);
        ppm(&dir.join(format!("{name}-wgpu.ppm")), &actual, w, h);
        ppm(&dir.join(format!("{name}-diff-x16.ppm")), &diff, w, h);
        results.push(format!("{{\"case\":\"{name}\",\"max_delta_lsb\":{max},\"max_alpha_delta_lsb\":{alpha},\"psnr_db\":{},\"changed_rgb_samples\":{changed},\"passed\":{passed}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()}));
    }
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shader_sha = sha_file(&crate_dir.join("src/shaders/s7_color_finish.wgsl"));
    let asset_sha = sha_file(&crate_dir.join("assets/native-ei-ek.f32le"));
    let test_sha = sha_file(&std::env::current_exe().unwrap());
    let record=format!("{{\"scope\":\"S7 GPU against native production RenderAdjusted with neutral upstream stages; not Product facade end-to-end\",\"gpu\":\"{}\",\"shader_sha256\":\"{shader_sha}\",\"ei_ek_sha256\":\"{asset_sha}\",\"test_binary_sha256\":\"{test_sha}\",\"max_delta_lsb\":1,\"min_psnr_db\":54,\"reference\":{reference},\"results\":[{}]}}",ctx.identity.name,results.join(","));
    fs::write(report, record).unwrap();
    ctx.check().unwrap();
    assert!(failures.is_empty(), "native S7 mismatches: {failures:?}");
}
