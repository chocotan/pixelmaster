use half::f16;
use pm_gpu_engine::{
    passes::s2_denoise_dehaze::{self as s2, DenoiseDehazePass, GuideScratch},
    uniforms::denoise::DenoiseParams,
    GpuContext,
};

#[test]
fn uniform_layout_mapping_and_resource_domains() {
    assert_eq!(std::mem::size_of::<DenoiseParams>(), 48);
    let mut values = [0.0; 1920];
    for (i, index) in [147, 150, 1727, 1728, 1729, 1730, 145, 170].into_iter().enumerate() {
        values[index] = (i + 1) as f32;
    }
    let p = DenoiseParams::from_halide(&values, [4, 4]);
    assert_eq!(
        &bytemuck::cast_slice::<_, f32>(std::slice::from_ref(&p))[..8],
        &[1., 2., 3., 4., 5., 6., 7., 8.]
    );
    assert_eq!(
        s2::guide_scratch_extents(13, 9).unwrap(),
        [(21, 25), (21, 17), (13, 17)]
    );
    assert!(s2::guide_scratch_extents(513, 9).is_err());
    assert!(s2::guide_scratch_extents(0, 9).is_err());
    values[147] = f32::NAN;
    values[170] = 65505.0;
    assert_eq!(DenoiseParams::from_halide(&values, [4, 4]).luminance_amount, 0.0);
    assert_eq!(DenoiseParams::from_halide(&values, [4, 4]).tone_high_ev, 0.0);
    let mut invalid = p;
    invalid.dehaze = f32::INFINITY;
    assert!(invalid.validate().is_err());
}

#[test]
fn s2_shaders_validate_and_expose_all_four_guide_stages() {
    for (source, entries) in [
        (
            include_str!("../src/shaders/s2_detail_guide.wgsl"),
            vec!["box_h", "coefficients", "coefficients_h", "guide"],
        ),
        (include_str!("../src/shaders/s2_denoise_dehaze.wgsl"), vec!["main"]),
    ] {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
        assert_eq!(
            module.entry_points.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            entries
        );
        assert!(module.entry_points.iter().all(|e| e.workgroup_size == [8, 8, 1]));
    }
}

fn texture(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S2 test texture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, tex: &wgpu::Texture, bytes: &[u8], bytes_per_pixel: u32) {
    ctx.queue.write_texture(
        tex.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(tex.width() * bytes_per_pixel),
            rows_per_image: Some(tex.height()),
        },
        tex.size(),
    );
}
fn read(ctx: &GpuContext, tex: &wgpu::Texture, bytes_per_pixel: u32) -> Vec<u8> {
    let row = tex.width() * bytes_per_pixel;
    let stride = row.div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S2 test readback"),
        size: u64::from(stride * tex.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        tex.size(),
    );
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let bytes = mapped
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..row as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    ctx.check().unwrap();
    bytes
}
fn finite(v: f32) -> f32 {
    if v.is_finite() && v.abs() <= 65504.0 {
        v
    } else {
        0.0
    }
}
fn luma(v: [f32; 3]) -> f32 {
    v[0] * 0.2126 + v[1] * 0.7152 + v[2] * 0.0722
}
fn unit(v: f32) -> f32 {
    let t = v.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}
fn gamma(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
fn get(pixels: &[[f32; 4]], w: u32, h: u32, x: i32, y: i32) -> [f32; 3] {
    let p = pixels[(y.clamp(0, h as i32 - 1) as u32 * w + x.clamp(0, w as i32 - 1) as u32) as usize];
    [p[0], p[1], p[2]]
}

// Independent scalar evaluation of the Halide graph, including its unbounded
// intermediate domains. In particular, no statistics are repeated at image edges.
fn guide_reference(pixels: &[[f32; 4]], w: u32, h: u32) -> Vec<[f32; 4]> {
    let base = |x: i32, y: i32| {
        let mut dark = 1.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let p = get(pixels, w, h, x + dx, y + dy);
                dark = dark.min(finite(p[0].min(p[1].min(p[2]))).clamp(0.0, 1.0));
            }
        }
        let y = finite(luma(get(pixels, w, h, x, y))).clamp(0.0, 1.0);
        [dark, y, y * y, y * dark]
    };
    let mut horizontal = Vec::new();
    for y in -8..h as i32 + 8 {
        for x in -4..w as i32 + 4 {
            let mut s = [0.0; 4];
            for dx in -4..=4 {
                let v = base(x + dx, y);
                s.iter_mut().zip(v).for_each(|(sum, value)| *sum += value);
            }
            horizontal.push(s.map(|v| v * (1.0 / 9.0)));
        }
    }
    let mut coefficients = Vec::new();
    for y in -4..h as i32 + 4 {
        for x in -4..w as i32 + 4 {
            let mut m = [0.0; 4];
            for dy in -4..=4 {
                let v = horizontal[((y + dy + 8) as u32 * (w + 8) + (x + 4) as u32) as usize];
                m.iter_mut().zip(v).for_each(|(sum, value)| *sum += value);
            }
            m = m.map(|v| v * (1.0 / 9.0));
            let a = (m[3] - m[1] * m[0]) / ((m[2] - m[1] * m[1]).max(0.0) + 0.015);
            coefficients.push([a, m[0] - a * m[1]]);
        }
    }
    let mut horizontal_ab = Vec::new();
    for y in -4..h as i32 + 4 {
        for x in 0..w as i32 {
            let mut s = [0.0; 2];
            for dx in -4..=4 {
                let v = coefficients[((y + 4) as u32 * (w + 8) + (x + dx + 4) as u32) as usize];
                s.iter_mut().zip(v).for_each(|(sum, value)| *sum += value);
            }
            horizontal_ab.push(s.map(|v| v * (1.0 / 9.0)));
        }
    }
    let mut result = Vec::new();
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut s = [0.0; 2];
            for dy in -4..=4 {
                let v = horizontal_ab[((y + dy + 4) as u32 * w + x as u32) as usize];
                s.iter_mut().zip(v).for_each(|(sum, value)| *sum += value);
            }
            s = s.map(|v| v * (1.0 / 9.0));
            let raw = finite(luma(get(pixels, w, h, x, y)));
            let dark = (s[0] * raw.clamp(0.0, 1.0) + s[1]).clamp(0.0, 1.0);
            result.push([dark, raw.max(0.0), 0.0, 0.0]);
        }
    }
    result
}

fn sample_guide(pixels: &[[f32; 4]], w: u32, h: u32, uv: [f32; 2]) -> f32 {
    let x = uv[0] * w as f32 - 0.5;
    let y = uv[1] * h as f32 - 0.5;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let load =
        |x: i32, y: i32| pixels[(y.clamp(0, h as i32 - 1) as u32 * w + x.clamp(0, w as i32 - 1) as u32) as usize][0];
    mix(
        mix(load(ix, iy), load(ix + 1, iy), x - x.floor()),
        mix(load(ix, iy + 1), load(ix + 1, iy + 1), x - x.floor()),
        y - y.floor(),
    )
    .clamp(0.0, 1.0)
}

fn denoise_reference(
    pixels: &[[f32; 4]],
    w: u32,
    h: u32,
    x: i32,
    y: i32,
    dark: f32,
    local: f32,
    p: &DenoiseParams,
) -> [f32; 3] {
    let center = get(pixels, w, h, x, y);
    let yc = luma(center);
    let near = [
        get(pixels, w, h, x - 1, y),
        get(pixels, w, h, x + 1, y),
        get(pixels, w, h, x, y - 1),
        get(pixels, w, h, x, y + 1),
    ];
    let far = [
        get(pixels, w, h, x - 4, y),
        get(pixels, w, h, x + 4, y),
        get(pixels, w, h, x, y - 4),
        get(pixels, w, h, x, y + 4),
    ];
    let fine = (yc * 4.0 + near.iter().map(|v| luma(*v)).sum::<f32>()) * 0.125;
    let edge = (yc - fine).abs();
    let gate = 1.0 - unit((edge - 0.012) / (0.080 * (1.5 - (p.luminance_detail / 100.0).clamp(0.0, 1.0))));
    let ymix = (p.luminance_amount / 100.0).clamp(0.0, 1.0)
        * 0.85
        * gate
        * (1.0 - (p.luminance_contrast / 100.0).clamp(0.0, 1.0) * unit(edge / 0.080));
    let filtered_y = mix(yc, fine, ymix);
    let spread = ((p.color_smoothness - 50.0) / 50.0).clamp(0.0, 1.0);
    let reference: [f32; 3] = std::array::from_fn(|c| {
        mix(
            near.iter().map(|v| v[c]).sum::<f32>() * 0.25,
            far.iter().map(|v| v[c]).sum::<f32>() * 0.25,
            spread,
        )
    });
    let ry = mix(
        near.iter().map(|v| luma(*v)).sum::<f32>() * 0.25,
        far.iter().map(|v| luma(*v)).sum::<f32>() * 0.25,
        spread,
    );
    std::array::from_fn(|c| {
        let chroma = center[c] - yc;
        let rchroma = reference[c] - ry;
        let base = (p.chroma_amount / 100.0).clamp(0.0, 1.0) * 0.90 * (0.5 + (p.color_smoothness / 100.0).min(0.5));
        let cmix =
            (base * (1.0 + (0.5 - p.color_detail / 100.0) * unit((chroma - rchroma).abs() / 0.10))).clamp(0.0, 1.0);
        let v = finite(filtered_y + mix(chroma, rchroma, cmix)).max(0.0);
        let amount = (p.dehaze + local).clamp(-100.0, 100.0) / 100.0;
        if amount.abs() <= 1e-5 || v > 1.0 {
            return v;
        }
        let air = gamma(2.0f32.powf(p.tone_high_ev.clamp(-8.0, 4.0))).clamp(0.72, 0.96);
        let t = if amount > 0.0 {
            (1.0 - 0.72 * amount * gamma(dark)).max(0.25)
        } else {
            1.0 / (1.0 - ((-amount) * 0.55 * (0.35 + 0.65 * gamma(dark))).clamp(0.0, 0.75)).max(0.25)
        };
        linear(((gamma(v.clamp(0.0, 1.0)) - air) / t.max(0.25) + air).clamp(0.0, 1.0))
    })
}

#[test]
#[ignore = "requires selected GPU; PM_GPU_INDEX=N cargo test -p pm-gpu-engine --test denoise -- --ignored"]
fn gpu_guide_matches_unbounded_reference_and_denoise_preserves_halide_behavior() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("S2 adapter: {:?}", ctx.identity);
    let pass = DenoiseDehazePass::new(&ctx.device);
    for (w, h) in [(1, 1), (1, 7), (13, 9), (19, 3)] {
        let pixels: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                let v = ((i * 37 + i / w * 11) % 101) as f32 / 100.0;
                let rgb = if i % 13 == 0 {
                    [2.0, 0.002, 0.7]
                } else if i % 11 == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [v * 0.8 + 0.1, v * 0.7 + 0.2, v * 0.4 + 0.3]
                };
                [rgb[0], rgb[1], rgb[2], (i % 5) as f32 / 4.0].map(|v| f16::from_f32(v).to_f32())
            })
            .collect();
        let source = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        upload(&ctx, &source, bytemuck::cast_slice(&pixels), 16);
        let guide = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let scratch = s2::guide_scratch_extents(w, h)
            .unwrap()
            .map(|(w, h)| texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float));
        let scratch = GuideScratch {
            horizontal_stats: &scratch[0],
            coefficients: &scratch[1],
            horizontal_coefficients: &scratch[2],
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(pass.encode_guide(&ctx.device, &mut encoder, &source, &source, &scratch).is_err());
        pass.encode_guide(&ctx.device, &mut encoder, &source, &guide, &scratch)
            .unwrap();
        ctx.queue.submit([encoder.finish()]);
        let actual_guide: Vec<[f32; 4]> = bytemuck::cast_slice(&read(&ctx, &guide, 16)).to_vec();
        let reference_guide = guide_reference(&pixels, w, h);
        for (i, (a, b)) in actual_guide.iter().zip(&reference_guide).enumerate() {
            for c in 0..2 {
                assert!(
                    (a[c] - b[c]).abs() < 3e-6,
                    "guide {w}x{h} pixel {i}/{c}: {a:?} != {b:?}"
                );
            }
        }
        if let Ok(probe) = std::env::var("PM_S2_HALIDE_GUIDE_PROBE") {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/denoise");
            std::fs::create_dir_all(&dir).unwrap();
            let input = dir.join(format!("guide-{w}x{h}-input.f32"));
            let output = dir.join(format!("guide-{w}x{h}-halide.f32"));
            std::fs::write(&input, bytemuck::cast_slice(&pixels)).unwrap();
            assert!(std::process::Command::new(probe)
                .args([
                    w.to_string(),
                    h.to_string(),
                    input.display().to_string(),
                    output.display().to_string()
                ])
                .status()
                .unwrap()
                .success());
            let native = std::fs::read(output).unwrap();
            let native: &[f32] = bytemuck::cast_slice(&native);
            assert_eq!(native.len(), (w * h * 2) as usize);
            let mut max = 0.0f32;
            for (a, b) in actual_guide.iter().flat_map(|p| [p[0], p[1]]).zip(native) {
                max = max.max((a - b).abs());
            }
            assert!(max < 3e-6, "native guide {w}x{h} max difference {max}");
            std::fs::write(
                dir.join(format!("guide-{w}x{h}-wgpu.f32")),
                bytemuck::cast_slice(&actual_guide),
            )
            .unwrap();
            eprintln!("Halide AOT guide parity {w}x{h}: max abs {max}");
        }
        let input = texture(&ctx.device, w + 8, h + 8, wgpu::TextureFormat::Rgba16Float);
        let mut halo = Vec::new();
        for y in -4..h as i32 + 4 {
            for x in -4..w as i32 + 4 {
                let p = pixels[(y.clamp(0, h as i32 - 1) as u32 * w + x.clamp(0, w as i32 - 1) as u32) as usize];
                halo.extend(p.into_iter().flat_map(|v| f16::from_f32(v).to_le_bytes()));
            }
        }
        upload(&ctx, &input, &halo, 8);
        let fields = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        let mut p = DenoiseParams::from_halide(&[0.0; 1920], [4, 4]);
        p.luminance_detail = 50.0;
        p.color_detail = 50.0;
        p.color_smoothness = 50.0;
        p.tone_high_ev = -1.0;
        for (case, (nr, cn, detail, contrast, smooth, dehaze)) in [
            (0., 0., 50., 0., 50., 0.),
            (100., 0., 0., 0., 50., 0.),
            (100., 0., 100., 100., 50., 0.),
            (0., 100., 50., 0., 0., 0.),
            (0., 100., 0., 0., 100., 0.),
            (100., 100., 100., 50., 75., 0.),
            (0., 0., 50., 0., 50., 100.),
            (0., 0., 50., 0., 50., -100.),
            (60., 70., 30., 40., 90., 50.),
            (0., 0., 50., 0., 50., 0.),
        ]
        .into_iter()
        .enumerate()
        {
            p.luminance_amount = nr;
            p.chroma_amount = cn;
            p.luminance_detail = detail;
            p.color_detail = detail;
            p.luminance_contrast = contrast;
            p.color_smoothness = smooth;
            p.dehaze = dehaze;
            let coords: Vec<[f32; 4]> = (0..w * h)
                .map(|i| {
                    if case >= 8 {
                        [
                            if i % 17 == 0 {
                                -0.25
                            } else {
                                (w - 1 - i % w) as f32 / w as f32 + 0.75 / w as f32
                            },
                            (h - 1 - i / w) as f32 / h as f32 + 0.25 / h as f32,
                            (i as i32 % 3 - 1) as f32 * 75.0,
                            0.,
                        ]
                    } else {
                        [
                            (i % w) as f32 / w as f32 + 0.5 / w as f32,
                            (i / w) as f32 / h as f32 + 0.5 / h as f32,
                            0.,
                            0.,
                        ]
                    }
                })
                .collect();
            upload(&ctx, &fields, bytemuck::cast_slice(&coords), 16);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            pass.encode(&ctx.device, &mut encoder, &input, &guide, &fields, &output, &p)
                .unwrap();
            ctx.queue.submit([encoder.finish()]);
            let bytes = read(&ctx, &output, 8);
            let mut max_error = 0.0f32;
            for (i, pixel) in bytes.chunks_exact(8).enumerate() {
                let dark = sample_guide(&reference_guide, w, h, [coords[i][0], coords[i][1]]);
                let expected = denoise_reference(
                    &pixels,
                    w,
                    h,
                    (i as u32 % w) as i32,
                    (i as u32 / w) as i32,
                    dark,
                    coords[i][2],
                    &p,
                );
                for c in 0..3 {
                    let actual = f16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]]).to_f32();
                    let target = f16::from_f32(expected[c]).to_f32();
                    let error = (actual - target).abs();
                    max_error = max_error.max(error);
                    // Storage image f32->f16 conversion can round toward zero;
                    // allow one representable half step, including HDR (>1).
                    let target_bits = f16::from_f32(expected[c]).to_bits();
                    let actual_bits = u16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]]);
                    assert!(
                        actual_bits.abs_diff(target_bits) <= 1 || error < 2e-6,
                        "{w}x{h} {p:?} pixel {i}/{c}: {actual} != {target}, error {error}"
                    );
                }
                assert_eq!(f16::from_le_bytes([pixel[6], pixel[7]]).to_f32(), pixels[i][3]);
            }
            eprintln!("S2 {w}x{h} NR={nr} CN={cn} dehaze={dehaze}: max f16 abs {max_error}");
        }
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let bad = DenoiseParams {
            input_origin: [0, 0],
            ..p
        };
        assert!(pass
            .encode(&ctx.device, &mut encoder, &input, &guide, &fields, &output, &bad)
            .is_err());
    }
}
