use half::f16;
use pm_gpu_engine::{
    passes::s5_tone_local::{ToneAux, TonePass},
    uniforms::tone::ToneParams,
    GpuContext,
};

#[test]
fn s5_shader_validates_independently() {
    let source = include_str!("../src/shaders/s5_tone_local.wgsl");
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}

fn texture(
    ctx: &GpuContext,
    width: u32,
    height: u32,
    layers: u32,
    format: wgpu::TextureFormat,
    storage: bool,
) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S5 test fixture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING
            | if storage {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::empty()
            },
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, t: &wgpu::Texture, floats: &[f32]) {
    let bytes: Vec<u8> = if t.format() == wgpu::TextureFormat::Rgba16Float {
        floats
            .iter()
            .flat_map(|f| f16::from_f32(*f).to_le_bytes())
            .collect()
    } else {
        bytemuck::cast_slice(floats).to_vec()
    };
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(
                t.width()
                    * if t.format() == wgpu::TextureFormat::Rgba16Float {
                        8
                    } else {
                        16
                    },
            ),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
fn read(ctx: &GpuContext, mut encoder: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<f32> {
    let padded = (t.width() * 8).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S5 test readback"),
        size: u64::from(padded * t.height()),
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
                bytes_per_row: Some(padded),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range();
    let values = data
        .chunks_exact(padded as usize)
        .flat_map(|row| {
            row[..t.width() as usize * 8]
                .chunks_exact(2)
                .map(|v| f16::from_le_bytes([v[0], v[1]]).to_f32())
        })
        .collect();
    drop(data);
    buffer.unmap();
    ctx.check().unwrap();
    values
}
fn gamma_byte(v: f32) -> u8 {
    let s = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[test]
#[ignore = "requires selected GPU"]
fn s5_rejects_missing_aux_and_preserves_alpha() {
    let ctx = GpuContext::new().unwrap();
    let pass = TonePass::new(&ctx.device);
    assert_eq!(pass.resident_gpu_bytes(), TonePass::IMMUTABLE_ASSET_BYTES);
    assert_eq!(pass.resident_gpu_bytes(), 2056);
    let input = texture(&ctx, 4, 1, 1, wgpu::TextureFormat::Rgba16Float, false);
    let output = texture(&ctx, 4, 1, 1, wgpu::TextureFormat::Rgba16Float, true);
    let source: Vec<f32> = [0.0, 0.18, 0.5, 1.0]
        .into_iter()
        .flat_map(|v| [v, v, v, v])
        .collect();
    upload(&ctx, &input, &source);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(
        &ctx.device,
        &mut encoder,
        &input,
        &output,
        &ToneParams::default(),
    )
    .unwrap();
    let result = read(&ctx, encoder, &output);
    for (actual, expected) in result.chunks_exact(4).zip(source.chunks_exact(4)) {
        assert_eq!(actual[3], f16::from_f32(expected[3]).to_f32());
        for c in 0..3 {
            assert!(gamma_byte(actual[c]).abs_diff(gamma_byte(expected[c])) <= 1);
        }
    }
    let mut p = ToneParams::default();
    p.basic[2] = 50.0;
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(pass
        .encode(&ctx.device, &mut encoder, &input, &output, &p)
        .is_err());
    p.basic[2] = 0.0;
    p.source[2] = 1.0;
    assert!(pass
        .encode(&ctx.device, &mut encoder, &input, &output, &p)
        .is_err());
}

fn cases() -> Vec<ToneParams> {
    let neutral = ToneParams {
        statistics: [-8.0, -3.0, -0.25, 1.0],
        ..Default::default()
    };
    let mut cases = vec![neutral];
    for ev in [-5.0, -1.0, 0.7, 2.5, 5.0] {
        let mut p = neutral;
        p.basic[0] = ev;
        cases.push(p);
    }
    for (c, h, s, w, b, br) in [
        (80.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (-80.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, -100.0, 100.0, 0.0, 0.0, 0.0),
        (0.0, 80.0, -80.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 100.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, -100.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 100.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, -100.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 80.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, -80.0),
        (30.0, -45.0, 60.0, 25.0, -30.0, 15.0),
    ] {
        let mut p = neutral;
        p.basic = [0.0, c, h, s];
        p.endpoints = [w, b, br, 0.0];
        cases.push(p);
    }
    let mut p = neutral;
    p.white_balance = [3200.0, 0.0, 12.0, 0.0];
    p.source[0] = 1.0;
    cases.push(p);
    let mut p = neutral;
    p.white_balance[3] = 1.0;
    p.wb_matrix = [
        [1.05, -0.03, -0.02, 0.0],
        [-0.01, 1.04, -0.03, 0.0],
        [0.01, -0.03, 1.02, 0.0],
    ];
    p.basic[0] = 0.8;
    cases.push(p);
    let mut p = neutral;
    p.calibration = [
        [1.04, -0.02, -0.02, 1.0],
        [-0.03, 1.05, -0.02, 0.0],
        [0.01, -0.03, 1.02, 0.0],
    ];
    cases.push(p);
    for (texture, clarity, sharp) in [(65.0, 0.0, 0.0), (0.0, -65.0, 0.0), (0.0, 50.0, 80.0)] {
        let mut p = neutral;
        p.detail = [texture, clarity, sharp, 0.0];
        p.sharpen = [1.5, 60.0, 30.0, 0.0];
        cases.push(p);
    }
    let mut p = neutral;
    p.basic = [0.6, 15.0, -20.0, 35.0];
    p.detail = [20.0, 25.0, 40.0, 35.0];
    p.source[3] = 1.0;
    cases.push(p);
    cases
}

#[test]
#[ignore = "requires GPU and PM_TONE_REFERENCE pointing to compiled ml/tools/probe_s5_tone.cpp"]
fn s5_matches_actual_halide_math_for_tone_wb_calibration_raw_and_detail() {
    let reference =
        std::env::var("PM_TONE_REFERENCE").expect("build ml/tools/probe_s5_tone.cpp first");
    let dir = std::env::var_os("PM_TONE_OUTPUT").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/tone"));
    std::fs::create_dir_all(&dir).unwrap();
    let report_path = dir.join("report.json");
    if report_path.exists() {
        std::fs::remove_file(&report_path).unwrap();
    }
    let (w, h) = (65u32, 17u32);
    let n = (w * h) as usize;
    let mut src = Vec::new();
    let mut detail = Vec::new();
    let mut support = Vec::new();
    for i in 0..n {
        let x = (i % w as usize) as f32 / (w - 1) as f32;
        let y = (i / w as usize) as f32 / (h - 1) as f32;
        let v = if i % 17 == 0 { 0.00001 } else { x * x };
        let rgb = [
            v,
            0.7 * v + 0.01 * y,
            (1.0 - x) * 0.55 + y * 0.03,
            (i % 5) as f32 / 4.0,
        ]
        .map(|v| f16::from_f32(v).to_f32());
        src.extend(rgb);
        let l = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        detail.extend([
            l,
            l * (0.98 + 0.03 * y),
            l * (0.96 + 0.06 * x),
            l * (0.93 + 0.11 * y),
        ]);
        support.extend([0.003 + 0.07 * x, y * 0.6, 0.0, 0.0]);
    }
    let cases = cases();
    for (index, p) in cases.iter().enumerate() {
        let local: [f32; 12] = if index == cases.len() - 1 {
            [
                0.25, 12.0, 8.0, -15.0, 20.0, -8.0, -10.0, 12.0, -8.0, 0.0, 15.0, 5.0,
            ]
        } else {
            [0.0; 12]
        };
        let mut bytes = Vec::new();
        bytes.extend(w.to_le_bytes());
        bytes.extend(h.to_le_bytes());
        bytes.extend(bytemuck::bytes_of(p));
        bytes.extend(bytemuck::cast_slice(&src));
        bytes.extend(bytemuck::cast_slice(&detail));
        bytes.extend(bytemuck::cast_slice(&support));
        bytes.extend(bytemuck::cast_slice(&local));
        std::fs::write(dir.join(format!("case-{index}.input")), bytes).unwrap();
    }
    assert!(std::process::Command::new(reference)
        .arg(&dir)
        .arg(cases.len().to_string())
        .status()
        .unwrap()
        .success());
    let ctx = GpuContext::new().unwrap();
    let pass = TonePass::new(&ctx.device);
    let input = texture(&ctx, w, h, 1, wgpu::TextureFormat::Rgba16Float, false);
    upload(&ctx, &input, &src);
    let d = texture(&ctx, w, h, 1, wgpu::TextureFormat::Rgba32Float, false);
    upload(&ctx, &d, &detail);
    let s = texture(&ctx, w, h, 1, wgpu::TextureFormat::Rgba32Float, false);
    upload(&ctx, &s, &support);
    let l = texture(&ctx, 1, 1, 3, wgpu::TextureFormat::Rgba32Float, false);
    let output = texture(&ctx, w, h, 1, wgpu::TextureFormat::Rgba16Float, true);
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    for (index, p) in cases.iter().enumerate() {
        let local: [f32; 12] = if index == cases.len() - 1 {
            [
                0.25, 12.0, 8.0, -15.0, 20.0, -8.0, -10.0, 12.0, -8.0, 0.0, 15.0, 5.0,
            ]
        } else {
            [0.0; 12]
        };
        upload(&ctx, &l, &local);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode_with_aux(
            &ctx.device,
            &mut encoder,
            &input,
            &output,
            p,
            ToneAux {
                detail: Some(&d),
                support: Some(&s),
                local_controls: Some(&l),
                local_coordinates: None,
            },
        )
        .unwrap();
        let actual = read(&ctx, encoder, &output);
        if index + 1 < cases.len() {
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            pass.encode_with_aux(
                &ctx.device,
                &mut encoder,
                &input,
                &output,
                p,
                ToneAux {
                    detail: Some(&d),
                    support: Some(&s),
                    local_controls: None,
                    local_coordinates: None,
                },
            )
            .unwrap();
            assert_eq!(
                read(&ctx, encoder, &output), actual,
                "S5 case {index}: removing zero local controls changed specialization output"
            );
        }
        std::fs::write(
            dir.join(format!("case-{index}.wgpu.f32")),
            bytemuck::cast_slice(&actual),
        )
        .unwrap();
        let raw = std::fs::read(dir.join(format!("case-{index}.halide.f32"))).unwrap();
        let expected: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(expected.len(), actual.len());
        let mut square = 0.0f64;
        let mut max = 0u8;
        for i in 0..actual.len() {
            if i % 4 == 3 {
                assert_eq!(actual[i], src[i]);
                continue;
            }
            let delta = gamma_byte(actual[i]).abs_diff(gamma_byte(expected[i]));
            max = max.max(delta);
            square += (delta as f64).powi(2);
        }
        let mse = square / (n * 3) as f64;
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0f64.powi(2) / mse).log10()
        };
        eprintln!("S5 case {index}: max {max}, PSNR {psnr:.4}");
        reports.push(format!(
            "{{\"case\":{index},\"max_lsb\":{max},\"psnr_db\":{}}}",
            if psnr.is_finite() {
                psnr.to_string()
            } else {
                "null".into()
            }
        ));
        if max > 1 || psnr < 54.0 {
            failures.push(index);
        }
    }
    std::fs::write(
        dir.join("report.json"),
        format!(
            "{{\"adapter\":{:?},\"cases\":[{}],\"failures\":{:?}}}",
            ctx.identity.name,
            reports.join(","),
            failures
        ),
    )
    .unwrap();
    assert!(failures.is_empty(), "S5 Halide parity failed: {failures:?}");
}
