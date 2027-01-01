#[path = "color/reference.rs"]
mod reference;

use pm_gpu_engine::{
    passes::s7_color_finish::ColorPass,
    uniforms::color::{self, ColorParams, ColorSidecars},
    GpuContext,
};

#[test]
fn shader_validates_and_uniform_layout_matches() {
    let source = include_str!("../src/shaders/s7_color_finish.wgsl");
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let size = module
        .types
        .iter()
        .find_map(|(_, ty)| {
            if ty.name.as_deref() == Some("Params") {
                if let naga::TypeInner::Struct { span, .. } = ty.inner {
                    return Some(span);
                }
            }
            None
        })
        .unwrap();
    assert_eq!(size as usize, std::mem::size_of::<ColorParams>());
    assert_eq!(size % 16, 0);
    assert_eq!(std::mem::align_of::<ColorParams>(), 16);
}
#[test]
fn sidecars_validate_and_parametric_curves_remain_monotone() {
    let mut p = ColorParams::default();
    assert!(p.validate().is_ok());
    assert!(ColorSidecars::default().validate().is_ok());
    for controls in [
        [100., -100., 100., -100.],
        [-100., 100., -100., 100.],
        [0.; 4],
    ] {
        p.parametric = controls;
        let lut = color::parametric_lut(&p);
        assert_eq!(lut[0], 0.);
        assert_eq!(lut[1023], 1.);
        assert!(lut.windows(2).all(|w| w[0] <= w[1]));
    }
    p.config[1] = 9;
    assert!(p.validate().is_err());
    p.config[1] = 0;
    p.hsl[3][2] = f32::NAN;
    assert!(p.validate().is_err());
    assert!(ColorSidecars {
        curves: vec![[0.; 4]],
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(ColorSidecars {
        curves: vec![[f32::INFINITY; 4]; 2],
        ..Default::default()
    }
    .validate()
    .is_err());
}
fn texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    storage: bool,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S7 test"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | if storage {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::TEXTURE_BINDING
            },
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, t: &wgpu::Texture, rgba: &[[f32; 4]]) {
    let half_data: Vec<u16> = rgba
        .iter()
        .flatten()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    let (data, stride) = if t.format() == wgpu::TextureFormat::Rgba16Float {
        (bytemuck::cast_slice(&half_data), 8)
    } else {
        (bytemuck::cast_slice(rgba), 16)
    };
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * stride),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
fn render(
    ctx: &GpuContext,
    pass: &ColorPass,
    input: &wgpu::Texture,
    guide: &wgpu::Texture,
    p: &ColorParams,
    side: &ColorSidecars,
) -> Vec<u8> {
    render_with_map(ctx, pass, input, guide, None, p, side)
}
fn render_with_map(
    ctx: &GpuContext,
    pass: &ColorPass,
    input: &wgpu::Texture,
    guide: &wgpu::Texture,
    map: Option<&wgpu::Texture>,
    p: &ColorParams,
    side: &ColorSidecars,
) -> Vec<u8> {
    let out = texture(
        &ctx.device,
        input.width(),
        input.height(),
        wgpu::TextureFormat::Rgba8Unorm,
        true,
    );
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode_with_guide_coordinates(&ctx.device, &mut encoder, input, guide, map, &out, p, side)
        .unwrap();
    let stride = (input.width() * 4).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S7 test readback"),
        size: u64::from(stride) * u64::from(input.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(input.height()),
            },
        },
        out.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let mut result = Vec::new();
    for row in mapped.chunks_exact(stride as usize) {
        result.extend_from_slice(&row[..input.width() as usize * 4]);
    }
    drop(mapped);
    buffer.unmap();
    result
}
fn decode(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn byte(x: f32) -> u8 {
    (x.clamp(0., 1.) * 255. + 0.5).floor() as u8
}
fn hash(x: i32, y: i32) -> f32 {
    let mut h =
        (x as u32).wrapping_mul(0x9e3779b1) ^ (y as u32).wrapping_mul(0x85ebca77) ^ 0x68bc21eb;
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    (h & 0xffffff) as f32 / 16777215.
}
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn noise(x: u32, y: u32, lum: f32, p: &ColorParams) -> f32 {
    let size = p.finish[1].clamp(0.2, 4.);
    let cell = 0.65 + size * 0.75;
    let gx = x as f32 / cell;
    let gy = y as f32 / cell;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let coarse = mix(
        mix(hash(ix, iy), hash(ix + 1, iy), smooth(gx.fract())),
        mix(hash(ix, iy + 1), hash(ix + 1, iy + 1), smooth(gx.fract())),
        smooth(gy.fract()),
    ) - 0.5;
    let fine = hash(x as i32 + 17, y as i32 + 31) - 0.5;
    let rough = p.finish[2];
    let n = mix(coarse, coarse * 0.60 + fine * 0.65, rough) * (0.85 + rough * 0.30);
    n * (p.finish[0] / 100.) * 0.42 * (0.25 + 2.1 * lum * (1. - lum) - 0.35 * lum).max(0.08)
}
#[path = "color/smoke.rs"]
mod smoke;

#[test]
#[ignore = "requires explicitly selected GPU"]
fn gpu_all_color_controls_match_scalar_reference() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/color");
    std::fs::create_dir_all(&dir).unwrap();
    match std::fs::remove_file(dir.join("report.json")) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => panic!("cannot remove old S7 report: {error}"),
    }
    let ctx = GpuContext::new().unwrap();
    let pass = ColorPass::new(&ctx.device).unwrap();
    let (w, h) = (47, 23);
    let size = [w, h];
    let guide_size = [13, 9];
    let input = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float, false);
    let guide = texture(
        &ctx.device,
        guide_size[0],
        guide_size[1],
        wgpu::TextureFormat::Rgba32Float,
        false,
    );
    let coords = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float, false);
    let linear: Vec<_> = (0..w * h)
        .map(|i| {
            let mut v = [
                ((i * 17) % 257) as f32 / 256.,
                ((i * 37 + 23) % 257) as f32 / 256.,
                ((i * 71 + 47) % 257) as f32 / 256.,
                (i % 13) as f32 / 12.,
            ];
            if i % 11 == 0 {
                v[1] = v[0];
                v[2] = v[0];
            }
            for c in 0..3 {
                v[c] = decode(v[c]);
            }
            v.map(|x| half::f16::from_f32(x).to_f32())
        })
        .collect();
    let guides: Vec<_> = (0..guide_size[0] * guide_size[1])
        .map(|i| [0., ((i * 19 + 3) % 127) as f32 / 126., 0., 1.])
        .collect();
    let coordinates: Vec<_> = (0..w * h)
        .map(|i| {
            [
                (i % w) as f32 * 0.27 - 0.3 + ((i / w) as f32 * 0.3).sin() * 1.3,
                (i / w) as f32 * 0.31 + 0.4 + ((i % w) as f32 * 0.4).sin() * 0.9,
                0.,
                0.,
            ]
        })
        .collect();
    let normalized: Vec<_> = coordinates
        .iter()
        .map(|v| {
            [
                (v[0] + 0.5) / guide_size[0] as f32,
                (v[1] + 0.5) / guide_size[1] as f32,
                0.,
                0.,
            ]
        })
        .collect();
    upload(&ctx, &input, &linear);
    upload(&ctx, &guide, &guides);
    upload(&ctx, &coords, &coordinates);
    let base = ColorParams {
        canvas: [w as f32, h as f32, 0., 0.],
        ..Default::default()
    };
    let mut cases = vec![("identity".to_owned(), base)];
    for control in 0..4 {
        for sign in [-1., 1.] {
            let mut p = base;
            p.controls[control] = sign * 73.;
            cases.push((format!("control-{control}-{sign}"), p));
        }
    }
    for sector in 0..8 {
        for component in 0..3 {
            for sign in [-1., 1.] {
                let mut p = base;
                p.hsl[sector][component] = sign * 81.;
                cases.push((format!("hsl-{sector}-{component}-{sign}"), p));
            }
        }
    }
    for channel in 0..3 {
        for sign in [-1., 1.] {
            let mut p = base;
            p.calibration_sat[channel] = sign * 79.;
            cases.push((format!("calibration-{channel}-{sign}"), p));
        }
    }
    for wheel in 0..4 {
        for channel in 0..3 {
            let mut p = base;
            p.grade_control = [1., 0.63, -0.28, 0.];
            p.grading[wheel][channel] = 0.07;
            cases.push((format!("grading-{wheel}-{channel}"), p));
        }
    }
    for band in 0..8 {
        let mut p = base;
        p.grade_control[3] = 1.;
        p.bw_mix[band / 4][band % 4] = -0.73;
        cases.push((format!("bw-{band}"), p));
    }
    for component in 0..4 {
        let mut p = base;
        p.config[1] = 2;
        for point in &mut p.points[..2] {
            *point = color::PointColor {
                sample: [0.55, 0.12, 0.8, 0.],
                adjustment: [0.; 4],
                widths: [2., 0.5, 0.6, 0.],
            };
        }
        p.points[0].adjustment[component.min(2)] = 0.23;
        if component == 3 {
            p.points[0].adjustment = [0.; 4];
            p.points[0].sample[3] = -0.6;
        }
        p.points[1].sample[2] = -2.2;
        p.points[1].adjustment = [-0.12, 0.08, -0.04, 0.];
        cases.push((format!("point-{component}"), p));
    }
    for style in 0..3 {
        for sign in [-1., 1.] {
            for round in [-0.7, 0.6] {
                let mut p = base;
                p.vignette = [sign * 87., 35., 0.72, round];
                p.vignette_extra = [0.65, style as f32, 0., 0.];
                cases.push((format!("vignette-{style}-{sign}-{round}"), p));
            }
        }
    }
    for rough in [0., 0.5, 1.] {
        for size in [0.2, 1., 4.] {
            let mut p = base;
            p.finish = [72., size, rough, 0.];
            p.canvas[2] = 113.;
            p.canvas[3] = 37.;
            cases.push((format!("grain-{rough}-{size}"), p));
        }
    }
    let mut raw = base;
    raw.finish[3] = 1.;
    cases.push(("raw-chroma".into(), raw));
    for channel in 0..4 {
        let mut p = base;
        p.config[0] = 1;
        p.parametric[channel] = 81.;
        cases.push((format!("parametric-{channel}"), p));
    }
    let mut glow = base;
    glow.controls[3] = 85.;
    cases.push(("glow-guide-map".into(), glow));
    glow.guide_options[1] = 1.;
    cases.push(("glow-guide-map-normalized".into(), glow));
    let mut combo = base;
    combo.controls = [21., -32., 17., 43.];
    combo.hsl[3] = [-24., 18., 39., 0.];
    combo.calibration_sat = [14., -32., 9., 0.];
    combo.grade_control = [1., 0.78, 0.31, 0.];
    combo.grading[1] = [0.02, -0.01, 0.04, 0.];
    combo.vignette = [-48., 52., 0.63, -0.19];
    combo.finish = [29., 2.3, 0.73, 1.];
    combo.parametric = [17., -23., 31., -11.];
    combo.config[0] = 1;
    cases.push(("combined".into(), combo));
    let side = ColorSidecars {
        curves: (0..1024)
            .map(|i| {
                let x = i as f32 / 1023.;
                [x.powf(0.93), x.powf(1.12), x.powf(0.86), x.powf(1.07)]
            })
            .collect(),
        ..Default::default()
    };
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    let mut pixel_map_output: Option<Vec<u8>> = None;
    for (name, p) in &cases {
        let map_values = if name == "glow-guide-map-normalized" {
            Some(normalized.as_slice())
        } else if name == "glow-guide-map" {
            Some(coordinates.as_slice())
        } else {
            None
        };
        if let Some(values) = map_values {
            upload(&ctx, &coords, values);
        }
        let map = map_values.map(|_| &coords);
        let actual = render_with_map(&ctx, &pass, &input, &guide, map, p, &side);
        if name == "glow-guide-map" {
            pixel_map_output = Some(actual.clone());
        }
        if name == "glow-guide-map-normalized" {
            assert!(
                actual
                    .iter()
                    .zip(pixel_map_output.as_ref().unwrap())
                    .all(|(a, b)| a.abs_diff(*b) <= 1),
                "normalized guide map differs from equivalent pixel map"
            );
        }
        let expected = reference::render(&linear, size, &guides, guide_size, map_values, p, &side);
        let mut max = 0i16;
        let mut squared = 0u64;
        let mut count = 0u64;
        for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
            let d = (*a as i16 - *b as i16).abs();
            max = max.max(d);
            if index % 4 != 3 {
                squared += (d * d) as u64;
                count += 1;
            } else {
                assert_eq!(a, b, "alpha {name}");
            }
        }
        let psnr = if squared == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (squared as f64 / count as f64)).log10()
        };
        eprintln!("S7 {name}: max={max} psnr={psnr:.3}");
        reports.push(format!(
            "{{\"case\":\"{name}\",\"max_delta\":{max},\"psnr_db\":{}}}",
            if psnr.is_finite() {
                format!("{psnr:.6}")
            } else {
                "null".into()
            }
        ));
        if max > 1 || psnr < 54. {
            failures.push(name.clone());
        }
        if name == "combined" || max > 1 {
            let ppm = |pixels: &[u8]| {
                let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
                for p in pixels.chunks_exact(4) {
                    bytes.extend_from_slice(&p[..3]);
                }
                bytes
            };
            std::fs::write(dir.join(format!("{name}-gpu.ppm")), ppm(&actual)).unwrap();
            std::fs::write(dir.join(format!("{name}-cpu.ppm")), ppm(&expected)).unwrap();
        }
    }
    std::fs::write(dir.join("report.json"),format!("{{\"reference\":\"independent scalar CPU color formulas\",\"adapter\":\"{}\",\"width\":{w},\"height\":{h},\"cases\":[{}]}}",ctx.identity.name,reports.join(","))).unwrap();
    ctx.check().unwrap();
    assert!(failures.is_empty(), "S7 numerical failures: {failures:?}");
}
