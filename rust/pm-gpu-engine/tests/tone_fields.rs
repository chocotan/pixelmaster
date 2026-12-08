use half::f16;
use pm_gpu_engine::{
    passes::tone_fields::ToneFieldsPass, source_statistics::source_tone_statistics, GpuContext, SourceEncoding,
};

#[test]
fn tone_field_shader_has_valid_portable_bindings_and_workgroups() {
    let source = include_str!("../src/shaders/tone_fields.wgsl");
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [8, 8, 1]);
    let mut bindings: Vec<_> = module
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect();
    bindings.sort_unstable();
    assert_eq!(bindings, (0..7).map(|b| (0, b)).collect::<Vec<_>>());
}

fn texture(ctx: &GpuContext, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tone field fixture"),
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
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, texture: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(
        texture.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * bpp),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}
fn read(ctx: &GpuContext, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    let stride = (texture.width() * 16).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tone field test readback"),
        size: u64::from(stride * texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let output = mapped
        .chunks_exact(stride as usize)
        .flat_map(|row| {
            row[..texture.width() as usize * 16]
                .chunks_exact(16)
                .map(|p| std::array::from_fn(|c| f32::from_le_bytes(p[c * 4..c * 4 + 4].try_into().unwrap())))
        })
        .collect();
    drop(mapped);
    buffer.unmap();
    ctx.check().unwrap();
    output
}
fn luma(rgb: [f32; 4]) -> f32 {
    rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}
fn guide_sample(guide: &[[f32; 4]], w: u32, h: u32, uv: [f32; 2], offset: [i32; 2]) -> f32 {
    let x = uv[0] * w as f32 - 0.5 + offset[0] as f32;
    let y = uv[1] * h as f32 - 0.5 + offset[1] as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let load =
        |x: i32, y: i32| guide[(y.clamp(0, h as i32 - 1) as u32 * w + x.clamp(0, w as i32 - 1) as u32) as usize][1];
    mix(
        mix(load(ix, iy), load(ix + 1, iy), x - x.floor()),
        mix(load(ix, iy + 1), load(ix + 1, iy + 1), x - x.floor()),
        y - y.floor(),
    )
}

#[test]
#[ignore = "requires selected GPU; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn gpu_tone_fields_use_original_halo_source_coordinates_and_guide_pixel_taps() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("Tone fields adapter: {:?}", ctx.identity);
    let pass = ToneFieldsPass::new(&ctx.device);
    let (gw, gh) = (17, 11);
    let guide_values: Vec<[f32; 4]> = (0..gw * gh)
        .map(|i| {
            let (x, y) = ((i % gw) as f32, (i / gw) as f32);
            [0.03125, 0.02 * x * x + 0.03 * y * y + 0.007 * x * y, 0.0, 0.0]
        })
        .collect();
    let guide = texture(&ctx, gw, gh, wgpu::TextureFormat::Rgba32Float);
    upload(&ctx, &guide, bytemuck::cast_slice(&guide_values), 16);
    for (w, h) in [(1, 1), (9, 3), (13, 9)] {
        let (iw, ih) = (w + 8, h + 8);
        let halo_values: Vec<[f32; 4]> = (0..iw * ih)
            .map(|i| {
                let v = ((i * 13 + i / iw * 23) % 137) as f32 / 64.0;
                [v, v * 0.43 + 0.05, v * 0.13 + 0.015, 1.0].map(|v| f16::from_f32(v).to_f32())
            })
            .collect();
        let halo_bytes: Vec<u8> = halo_values
            .iter()
            .flatten()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect();
        let halo = texture(&ctx, iw, ih, wgpu::TextureFormat::Rgba16Float);
        upload(&ctx, &halo, &halo_bytes, 8);
        let coords: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                [
                    if i % 5 == 0 {
                        -0.13
                    } else {
                        (w - i % w) as f32 / w as f32 + 0.3
                    },
                    (i / w) as f32 / h as f32 + 0.17,
                    -78.0,
                    1.0,
                ]
            })
            .collect();
        let geometry = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        upload(&ctx, &geometry, bytemuck::cast_slice(&coords), 16);
        let repairs: Vec<[f32; 4]> = (0..w * h).map(|i| [(i % 7) as f32 / 8.0, 1.0, 1.0, 1.0]).collect();
        let repair = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        upload(&ctx, &repair, bytemuck::cast_slice(&repairs), 16);
        let detail = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        let support = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        for repair_active in [false, true] {
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            pass.encode(
                &ctx.device,
                &mut encoder,
                &halo,
                &geometry,
                &guide,
                &detail,
                &support,
                [4, 4],
                repair_active.then_some(&repair),
            )
            .unwrap();
            ctx.queue.submit([encoder.finish()]);
            let (d, s) = (read(&ctx, &detail), read(&ctx, &support));
            if !repair_active {
                let detail_only = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                pass.encode_with_optional_support(&ctx.device, &mut encoder, &halo,
                    &geometry, &guide, &detail_only, None, [4, 4], None).unwrap();
                ctx.queue.submit([encoder.finish()]);
                assert_eq!(read(&ctx, &detail_only), d,
                    "omitting unused support must preserve every detail bit");
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                assert!(pass.encode_with_optional_support(&ctx.device, &mut encoder, &halo,
                    &geometry, &guide, &detail_only, None, [4, 4], Some(&repair)).is_err());
            }
            let mut max_error = 0.0f32;
            for i in 0..(w * h) as usize {
                let x = (i as u32 % w) + 4;
                let y = (i as u32 / w) + 4;
                let at = |x: u32, y: u32| luma(halo_values[(y * iw + x) as usize]);
                let (center, left, right, up, down) =
                    (at(x, y), at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1));
                let uv = [coords[i][0], coords[i][1]];
                let gl = guide_sample(&guide_values, gw, gh, uv, [0, 0]);
                let mut base = gl * 4.0;
                for offset in [[-3, 0], [3, 0], [0, -3], [0, 3], [-6, 0], [6, 0], [0, -6], [0, 6]] {
                    base += guide_sample(&guide_values, gw, gh, uv, offset);
                }
                let expected = [center, (center * 4.0 + left + right + up + down) / 8.0, gl, base / 12.0];
                let expected_support = [
                    (right - left).abs() + (down - up).abs(),
                    if repair_active { repairs[i][0] } else { 0.0 },
                    0.0,
                    0.0,
                ];
                for c in 0..4 {
                    max_error = max_error.max((d[i][c] - expected[c]).abs());
                    assert!(
                        (d[i][c] - expected[c]).abs() < 4e-6,
                        "{w}x{h} detail {i}/{c}: {:?} != {expected:?}",
                        d[i]
                    );
                    assert!(
                        (s[i][c] - expected_support[c]).abs() < 4e-6,
                        "{w}x{h} support {i}/{c}: {:?} != {expected_support:?}",
                        s[i]
                    );
                }
            }
            eprintln!("Tone fields {w}x{h} repair={repair_active}: max absolute error={max_error}");
        }
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &halo,
                &geometry,
                &guide,
                &detail,
                &detail,
                [4, 4],
                None
            )
            .is_err());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &halo,
                &geometry,
                &guide,
                &detail,
                &support,
                [0, 4],
                None
            )
            .is_err());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &halo,
                &geometry,
                &guide,
                &geometry,
                &support,
                [4, 4],
                None
            )
            .is_err());
    }
}

#[test]
#[ignore = "requires prebuilt CPU AOT probe; set PM_TONE_STATISTICS_PROBE"]
fn source_statistics_match_native_source_build_analysis_and_histogram() {
    let probe =
        std::env::var("PM_TONE_STATISTICS_PROBE").expect("set PM_TONE_STATISTICS_PROBE to the prelinked diagnostic");
    let dir = std::env::var_os("PM_TONE_FIELDS_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/fields"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut fixtures = Vec::new();
    for (w, h) in [(1, 1), (1, 7), (13, 9), (65, 67), (257, 31)] {
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let values = if i % 13 == 0 {
                    [f32::NAN, f32::INFINITY, -1.0, f32::NAN]
                } else {
                    let v = ((i * 73 + i / w * 19) % 1024) as f32 / 1023.0;
                    [
                        v * 0.8,
                        v * v,
                        if i % 17 == 0 { 8.0 } else { 0.3 + v * 0.5 },
                        (i % 3) as f32 / 2.0,
                    ]
                };
                values.into_iter().flat_map(|v| f16::from_f32(v).to_le_bytes())
            })
            .collect();
        fixtures.push((format!("pattern-{w}x{h}"), w, h, pixels));
    }
    // Across 16 fixtures, cover every possible half bit pattern in grayscale.
    for block in 0..16u32 {
        let bytes: Vec<u8> = (0..4096u32)
            .flat_map(|i| {
                let bits = (block * 4096 + i) as u16;
                [bits, bits, bits, 0x3c00].into_iter().flat_map(u16::to_le_bytes)
            })
            .collect();
        fixtures.push((format!("half-patterns-{block}"), 64, 64, bytes));
    }
    let mut report =
        String::from("fixture,encoding,host_low,host_median,host_high,native_low,native_median,native_high,max_abs\n");
    for (name, w, h, bytes) in fixtures {
        let input = dir.join(format!("{name}.f16"));
        std::fs::write(&input, &bytes).unwrap();
        for encoding in [SourceEncoding::LinearSrgb, SourceEncoding::GammaSrgb] {
            let label = if encoding == SourceEncoding::GammaSrgb {
                "gamma"
            } else {
                "linear"
            };
            let output = dir.join(format!("{name}-{label}-native.f32"));
            assert!(std::process::Command::new(&probe)
                .args([
                    w.to_string(),
                    h.to_string(),
                    label.into(),
                    input.display().to_string(),
                    output.display().to_string()
                ])
                .status()
                .unwrap()
                .success());
            let native = std::fs::read(output).unwrap();
            assert_eq!(native.len(), 12);
            let native: [f32; 3] =
                std::array::from_fn(|c| f32::from_le_bytes(native[c * 4..c * 4 + 4].try_into().unwrap()));
            let host = source_tone_statistics(w, h, &bytes, encoding).unwrap();
            let max = host
                .iter()
                .zip(native)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            report.push_str(&format!(
                "{name},{label},{},{},{},{},{},{},{max}\n",
                host[0], host[1], host[2], native[0], native[1], native[2]
            ));
            std::fs::write(dir.join("statistics.csv"), &report).unwrap();
            assert_eq!(
                host.map(f32::to_bits),
                native.map(f32::to_bits),
                "{name} {label}: host {host:?}, native {native:?}, max {max}"
            );
            eprintln!("Native statistics {name} {label}: {host:?}, max absolute error={max}");
        }
    }
}
