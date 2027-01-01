use pm_gpu_engine::{
    passes::s1_geometry::{GeometryPass, GeometryTexture},
    uniforms::geometry::GeometryParams,
    GpuContext,
};
use half::f16;
use std::hash::{Hash, Hasher};

fn hash(p: &GeometryParams) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    p.hash(&mut h);
    h.finish()
}

#[test]
fn geometry_validation_and_every_field_invalidation() {
    let p = GeometryParams {
        full_size: [61, 47],
        canvas_size: [41, 35],
        ..Default::default()
    };
    assert!(p.validate([41, 35]).is_ok());
    assert!(p.validate([42, 35]).is_err());
    assert!(p.validate([0, 35]).is_err());
    let mut negative_zero = p;
    negative_zero.long_legs = -0.0;
    assert_eq!(p, negative_zero);
    assert_eq!(hash(&p), hash(&negative_zero));
    let mut mutations = vec![];
    for axis in 0..2 {
        let mut q = p;
        q.full_size[axis] += 1;
        mutations.push(q);
        let mut q = p;
        q.canvas_size[axis] += 1;
        mutations.push(q);
        let mut q = p;
        q.tile_origin[axis] += 1;
        mutations.push(q);
    }
    for i in 0..6 {
        let mut q = p;
        let mut a = [61., 0., 0., 0., 47., 0.];
        a[i] += 0.25;
        q.crop_affine = Some(a);
        mutations.push(q);
    }
    for i in 0..8 {
        let mut q = p;
        match i {
            0 => q.distortion = 1.,
            1 => q.keystone_vertical = 1.,
            2 => q.keystone_horizontal = 1.,
            3 => q.long_legs = 1.,
            4 => q.portrait_blur = 1.,
            5 => q.color_dispersion = 1.,
            6 => q.chromatic_aberration = 1.,
            _ => q.radial_blur = 1.,
        }
        mutations.push(q);
    }
    for q in mutations {
        assert_ne!(hash(&p), hash(&q), "{q:?}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut q = p;
        q.long_legs = bad;
        assert!(q.validate([1, 1]).is_err());
        let mut q = p;
        q.crop_affine = Some([61., 0., bad, 0., 47., 0.]);
        assert!(q.validate([1, 1]).is_err());
    }
    let mut q = p;
    q.crop_affine = Some([1., 2., 0., 2., 4., 0.]);
    assert!(q.validate([1, 1]).is_err());
    q = p;
    q.full_size[0] = 0;
    assert!(q.validate([1, 1]).is_err());
    q = p;
    q.tile_origin[0] = u32::MAX;
    assert!(q.validate([1, 1]).is_err());
}

#[test]
fn geometry_shader_validates() {
    let src = include_str!("../src/shaders/s1_geometry.wgsl");
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap();
}

fn smooth(v: f64) -> f64 {
    let t = v.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn reference_coord(p: &GeometryParams, x: u32, y: u32) -> ([f64; 2], f64) {
    let [w, h] = p.full_size.map(f64::from);
    let a = p.crop_affine.unwrap_or([w as f32, 0., 0., 0., h as f32, 0.]).map(f64::from);
    let u = (x as f64 + p.tile_origin[0] as f64 + 0.5) / p.canvas_size[0] as f64;
    let v = (y as f64 + p.tile_origin[1] as f64 + 0.5) / p.canvas_size[1] as f64;
    let mut b = [a[0] * u + a[1] * v + a[2] - 0.5, a[3] * u + a[4] * v + a[5] - 0.5];
    let kd = (p.distortion as f64 / 100.).clamp(-1., 1.);
    let kv = (p.keystone_vertical as f64 / 100.).clamp(-1., 1.) * 0.35;
    let kh = (p.keystone_horizontal as f64 / 100.).clamp(-1., 1.) * 0.35;
    let mut coverage = 1.;
    if kd.abs() > 1e-4 || kv.abs() > 1e-4 || kh.abs() > 1e-4 {
        let n = [(b[0] + 0.5) / w * 2. - 1., (b[1] + 0.5) / h * 2. - 1.];
        let divisor = (1. - kv * n[1] - kh * n[0]).max(0.2);
        let scale = 1. / (1. + 0.35 * (kv.abs() + kh.abs()));
        let pk = n.map(|v| v * scale / divisor);
        let aspect = w / h;
        let r2 = ((pk[0] * aspect.max(1.)).powi(2) + (pk[1] * (1. / aspect).max(1.)).powi(2)) / ((1. + (aspect * aspect).max(1. / (aspect * aspect))) * 0.5).max(1.);
        let r2 = r2.clamp(0., 2.);
        let radius = (1. + 0.35 * (-kd).max(0.) * r2)
            / ((1. + 0.35 * kd.max(0.) * r2) * (1. + 0.25 * (-kd).max(0.)));
        let uv = pk.map(|v| (v * radius + 1.) * 0.5);
        let fx = 1.5 / w;
        let fy = 1.5 / h;
        coverage = smooth((uv[0] + fx) / fx) * smooth((1. + fx - uv[0]) / fx) * smooth((uv[1] + fy) / fy) * smooth((1. + fy - uv[1]) / fy);
        b = [uv[0] * w - 0.5, uv[1] * h - 0.5];
    }
    let leg = (p.long_legs as f64 / 100.).clamp(-1., 1.);
    if leg.abs() > 1e-4 {
        let v = ((b[1] + 0.5) / h).clamp(0., 1.);
        let lo = 0.48 + 0.045 * leg;
        let hi = 0.92 - 0.030 * leg;
        let mid = (hi - lo) / (0.92 - 0.48);
        let start = lo / 0.48;
        let end = (1. - hi) / (1. - 0.92);
        let more = end - mid - 0.25 * (mid - start);
        let less = mid - start - 0.25 * more;
        let ref_less = (0.65 * 0.5 * less) / 0.92;
        let cubic = |v: f64| (v * v - 1.) * v;
        let mapped = if v < 0.48 {
            let r = v / 0.48;
            r * lo + (0.48 * 0.48 / 0.65) * cubic(r) * ref_less
        } else if v > 0.92 {
            let pad = 1. - 0.92;
            let r = (v - 0.92) / pad;
            (1. - r) * hi + r + (pad * pad / 0.65) * cubic(1. - r) * more
        } else {
            let seg = 0.92 - 0.48;
            let r = (v - 0.48) / seg;
            (1. - r) * lo + r * hi + (seg * seg / 0.65) * (cubic(1. - r) * ref_less + cubic(r) * more)
        };
        b[1] += (mapped.clamp(0., 1.) - v) * h;
    }
    (b, coverage)
}

fn sample(pixels: &[[f64; 4]], size: [u32; 2], p: [f64; 2], cubic: bool) -> [f64; 4] {
    let [ix, iy] = p.map(|v| v.floor() as i32);
    let [tx, ty] = p.map(|v| v - v.floor());
    let get = |x: i32, y: i32, c: usize| pixels[(y.clamp(0, size[1] as i32 - 1) as u32 * size[0] + x.clamp(0, size[0] as i32 - 1) as u32) as usize][c];
    let weights = |t: f64| {
        [
            t * (-0.5 + t * (1. - 0.5 * t)),
            1. + t * t * (-2.5 + 1.5 * t),
            t * (0.5 + t * (2. - 1.5 * t)),
            t * t * (-0.5 + 0.5 * t),
        ]
    };
    std::array::from_fn(|c| {
        if cubic {
            let wx = weights(tx);
            let wy = weights(ty);
            let mut sum = 0.;
            for row in 0..4 {
                for col in 0..4 {
                    sum += get(ix + col - 1, iy + row - 1, c) * wx[col as usize] * wy[row as usize];
                }
            }
            sum.max(0.)
        } else {
            let top = get(ix, iy, c) * (1. - tx) + get(ix + 1, iy, c) * tx;
            let bot = get(ix, iy + 1, c) * (1. - tx) + get(ix + 1, iy + 1, c) * tx;
            top * (1. - ty) + bot * ty
        }
    })
}

fn reference_pixel(p: &GeometryParams, pixels: &[[f64; 4]], size: [u32; 2], xy: [u32; 2], flow: bool, mask: bool) -> [f64; 4] {
    let (mut full, mut coverage) = reference_coord(p, xy[0], xy[1]);
    if flow {
        let gx = ((full[0] + 0.5) * 2. / p.full_size[0] as f64 - 0.5).clamp(0., 1.);
        let gy = ((full[1] + 0.5) * 3. / p.full_size[1] as f64 - 0.5).clamp(0., 2.);
        full[0] += 0.75 + 0.75 * gx;
        full[1] += -0.5 + 0.75 * gy;
        if p.distortion.abs() > 0.01 {
            // This fixture always displaces by at least 0.75 px. With distortion,
            // feather the final sample against the sensor edges, not its origin.
            coverage = 1.;
            for (coord, extent) in full.into_iter().zip(p.full_size) {
                let distance = (coord + 0.5).min(extent as f64 - coord - 0.5);
                coverage *= smooth(1. + distance / 1.5);
            }
        }
    }
    let s = [
        (full[0] + 0.5) * size[0] as f64 / p.full_size[0] as f64 - 0.5,
        (full[1] + 0.5) * size[1] as f64 / p.full_size[1] as f64 - 0.5,
    ];
    let base = sample(pixels, size, s, flow);
    let src_min = size[0].min(size[1]) as f64;
    let d = [(s[0] + 0.5) / size[0] as f64 - 0.5, (s[1] + 0.5) / size[1] as f64 - 0.5];
    let radius = d[0].hypot(d[1]);
    let pb = (p.portrait_blur as f64 / 100.).clamp(0., 1.);
    let cd = (p.color_dispersion as f64 / 100.).clamp(0., 1.);
    let ca = (p.chromatic_aberration as f64 / 100.).clamp(-1., 1.);
    let rb = (p.radial_blur as f64 / 100.).clamp(0., 1.);
    let mut bg = smooth((radius - 0.22) / 0.38);
    let mut has_semantic = false;
    if mask {
        let mx = ((full[0] + 0.5) * 2. / p.full_size[0] as f64).floor().clamp(0., 1.) as usize;
        let my = ((full[1] + 0.5) * 2. / p.full_size[1] as f64).floor().clamp(0., 1.) as usize;
        let (person, hint) = [(0., 1.), (1., 0.), (128. / 255., 1.), (64. / 255., 0.)][my * 2 + mx];
        if person > 0.01 || hint > 0.01 {
            has_semantic = true;
            bg = 1. - person;
        }
    }
    let bg_at_mip = |mp: [f64; 2]| -> f64 {
        if !has_semantic {
            return 1.0;
        }
        let pm = [0.0, 1.0, 128.0 / 255.0, 64.0 / 255.0];
        let at = |ix: i32, iy: i32| pm[(iy.clamp(0, 1) * 2 + ix.clamp(0, 1)) as usize];
        let px = (mp[0] + 0.5) * 2.0 / size[0] as f64 - 0.5;
        let py = (mp[1] + 0.5) * 2.0 / size[1] as f64 - 0.5;
        let lx = px.floor() as i32;
        let ly = py.floor() as i32;
        let tx = px - px.floor();
        let ty = py - py.floor();
        let top = at(lx, ly) * (1.0 - tx) + at(lx + 1, ly) * tx;
        let bot = at(lx, ly + 1) * (1.0 - tx) + at(lx + 1, ly + 1) * tx;
        1.0 - (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0)
    };
    let bokeh = pb * 0.014 * src_min * bg;
    let radial = d.map(|v| v * rb * 0.14 * (radius - 0.08).max(0.) * src_min);
    let mut result = base;
    for c in 0..3 {
        let shift = match c {
            0 => -cd * 0.025 + ca * 0.008,
            2 => cd * 0.025 - ca * 0.008,
            _ => 0.,
        };
        let mut eff = s;
        let mut disp = base[c];
        if shift.abs() > 1e-6 {
            eff = [s[0] + d[0] * src_min * shift, s[1] + d[1] * src_min * shift];
            disp = sample(pixels, size, eff, false)[c];
        }
        let radial_value = (disp
            + [0.333333, 0.666667, 1.]
                .into_iter()
                .map(|t| sample(pixels, size, [eff[0] - radial[0] * t, eff[1] - radial[1] * t], false)[c])
                .sum::<f64>())
            * 0.25;
        let portrait = if bokeh > 0.25 {
            let w0 = bg_at_mip(eff);
            let mut sum_v = disp * w0;
            let mut sum_w = w0;
            let r1 = bokeh * 0.5;
            for i in 0..8 {
                let ang = i as f64 * std::f64::consts::FRAC_PI_4;
                let q = [eff[0] + ang.cos() * r1, eff[1] + ang.sin() * r1];
                let w = bg_at_mip(q);
                sum_v += sample(pixels, size, q, false)[c] * w;
                sum_w += w;
            }
            for i in 0..12 {
                let ang = i as f64 * std::f64::consts::FRAC_PI_6 + 0.2617993878;
                let q = [eff[0] + ang.cos() * bokeh, eff[1] + ang.sin() * bokeh];
                let w = bg_at_mip(q);
                sum_v += sample(pixels, size, q, false)[c] * w;
                sum_w += w;
            }
            if sum_w > 1e-4 { sum_v / sum_w } else { disp }
        } else {
            disp
        };
        let blurred = if rb > 0.001 && pb > 0.001 {
            (portrait * pb + radial_value * rb) / (pb + rb).max(1e-4)
        } else if rb > 0.001 {
            radial_value
        } else if pb > 0.001 {
            portrait
        } else {
            disp
        };
        result[c] = blurred * coverage;
    }
    result
}

fn texture(ctx: &GpuContext, size: [u32; 2], format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("geometry test"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | if format == wgpu::TextureFormat::Rgba16Float {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::empty()
            },
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, tex: &wgpu::Texture, bytes: &[u8], bytes_per_pixel: u32) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(tex.width() * bytes_per_pixel),
            rows_per_image: Some(tex.height()),
        },
        tex.size(),
    );
}
fn render(
    ctx: &GpuContext,
    pass: &GeometryPass,
    input: &wgpu::Texture,
    params: &GeometryParams,
    out_size: [u32; 2],
    warp: Option<GeometryTexture<'_>>,
    mask: Option<GeometryTexture<'_>>,
) -> Vec<[f64; 4]> {
    let output = texture(ctx, out_size, wgpu::TextureFormat::Rgba16Float);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(&ctx.device, &mut encoder, input, &output, params, warp, mask).unwrap();
    let pitch = (out_size[0] * 8).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (pitch * out_size[1]) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &output,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(out_size[1]),
            },
        },
        output.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let pixels = mapped
        .chunks_exact(pitch as usize)
        .flat_map(|row| {
            row[..out_size[0] as usize * 8]
                .chunks_exact(8)
                .map(|pixel| std::array::from_fn(|c| f16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]]).to_f64()))
        })
        .collect();
    drop(mapped);
    buffer.unmap();
    ctx.check().unwrap();
    pixels
}

#[test]
#[ignore = "requires an explicitly selected GPU; PM_GPU_INDEX=N cargo test --test geometry -- --ignored"]
fn gpu_geometry_matches_independent_f64_reference() {
    let ctx = GpuContext::new().unwrap();
    let pass = GeometryPass::new(&ctx.device);
    let size = [37, 29];
    let pixels: Vec<[f64; 4]> = (0..size[0] * size[1])
        .map(|i| {
            let x = (i % size[0]) as f64 / 36.;
            let y = (i / size[0]) as f64 / 28.;
            [x, y, if i % 7 == 0 { 1.5 } else { 0.25 }, ((i % 5) as f64) / 4.].map(|v| f16::from_f64(v).to_f64())
        })
        .collect();
    let bytes: Vec<u8> = pixels.iter().flatten().flat_map(|v| f16::from_f64(*v).to_le_bytes()).collect();
    let input = texture(&ctx, size, wgpu::TextureFormat::Rgba16Float);
    upload(&ctx, &input, &bytes, 8);
    let base = GeometryParams {
        full_size: [74, 58],
        canvas_size: [41, 35],
        ..Default::default()
    };
    let warp_tex = texture(&ctx, [2, 3], wgpu::TextureFormat::Rg32Float);
    let warp_bytes: Vec<u8> = (0..6)
        .flat_map(|i| [0.75f32 + 0.75 * (i % 2) as f32, -0.5 + 0.75 * (i / 2) as f32].into_iter().flat_map(f32::to_le_bytes))
        .collect();
    upload(&ctx, &warp_tex, &warp_bytes, 8);
    let warp = GeometryTexture { texture: &warp_tex, revision: 1 };
    let mut cases = vec![(base, [41, 35], false)];
    let mut p = base;
    p.crop_affine = Some([0., 74., 0., -58., 0., 58.]);
    cases.push((p, [41, 35], false));
    let mut p = base;
    p.crop_affine = Some([37., 0., 18.5, 0., 29., 14.5]);
    cases.push((p, [41, 35], false));
    let mut p = base;
    p.crop_affine = Some([80., 12., -9., -8., 65., 2.]);
    cases.push((p, [41, 35], false));
    let mut p = base;
    p.tile_origin = [7, 9];
    cases.push((p, [17, 13], false));
    for strength in [-100., -0.02, 0., 0.02, 100.] {
        let mut p = base;
        p.distortion = strength;
        cases.push((p, [41, 35], false));
        let mut p = base;
        p.keystone_vertical = strength;
        p.keystone_horizontal = -strength;
        cases.push((p, [41, 35], false));
        let mut p = base;
        p.long_legs = strength;
        cases.push((p, [41, 35], false));
    }
    cases.push((base, [41, 35], true));
    let mut p = base;
    p.distortion = -57.;
    p.keystone_vertical = 32.;
    p.keystone_horizontal = -71.;
    p.long_legs = 85.;
    cases.push((p, [41, 35], true));
    for (p, out_size, flow) in cases {
        let actual = render(&ctx, &pass, &input, &p, out_size, flow.then_some(warp), None);
        let mut max = 0.0f64;
        for y in 0..out_size[1] {
            for x in 0..out_size[0] {
                let expected = reference_pixel(&p, &pixels, size, [x, y], flow, false);
                for c in 0..4 {
                    max = max.max((actual[(y * out_size[0] + x) as usize][c] - expected[c]).abs());
                }
            }
        }
        assert!(max < 0.0011, "{p:?} flow={flow}: max error={max}");
    }
    let mask_tex = texture(&ctx, [2, 2], wgpu::TextureFormat::Rgba8Unorm);
    upload(&ctx, &mask_tex, &[0, 255, 0, 255, 255, 0, 0, 255, 128, 255, 0, 255, 64, 0, 0, 255], 4);
    let mask = GeometryTexture { texture: &mask_tex, revision: 1 };
    let mut effect_cases = vec![];
    for strength in [0.05, 0.2, 50., 100., 150.] {
        for effects in [
            [strength, 0., 0., 0., 0., 0.],
            [0., strength, 0., 0., 0., 0.],
            [0., 0., -strength, 0., 0., 0.],
            [0., 0., 0., strength, 0., 0.],
            [strength, strength, -strength, strength, 40., -65.],
        ] {
            effect_cases.push(GeometryParams {
                portrait_blur: effects[0],
                color_dispersion: effects[1],
                chromatic_aberration: effects[2],
                radial_blur: effects[3],
                long_legs: effects[4],
                distortion: effects[5],
                ..base
            });
        }
    }
    for p in effect_cases {
        for flow in [false, true] {
            for masked in [false, true] {
                let actual = render(&ctx, &pass, &input, &p, [41, 35], flow.then_some(warp), masked.then_some(mask));
                let mut max = 0.0f64;
                for y in 0..35 {
                    for x in 0..41 {
                        let expected = reference_pixel(&p, &pixels, size, [x, y], flow, masked);
                        for c in 0..4 {
                            max = max.max((actual[(y * 41 + x) as usize][c] - expected[c]).abs());
                        }
                    }
                }
                assert!(max < 0.0011, "effects {p:?} flow={flow} masked={masked}: max error={max}");
            }
        }
    }
    let singleton = texture(&ctx, [1, 1], wgpu::TextureFormat::Rgba16Float);
    let exceptional: Vec<u8> = [f32::NAN, f32::INFINITY, -0.5, 0.25].into_iter().flat_map(|v| f16::from_f32(v).to_le_bytes()).collect();
    upload(&ctx, &singleton, &exceptional, 8);
    let p = GeometryParams {
        full_size: [1, 1],
        canvas_size: [3, 5],
        crop_affine: Some([-3., 0., 2., 0., 4., -2.]),
        ..Default::default()
    };
    let actual = render(&ctx, &pass, &singleton, &p, [3, 5], None, None);
    assert!(actual.iter().all(|pixel| *pixel == [0., 0., -0.5, 0.25]));
    // Every external revision, source identity and output shape must invalidate the key.
    let key = GeometryPass::cache_key(&base, 1, size, [41, 35], Some(warp), None);
    assert_ne!(key, GeometryPass::cache_key(&base, 2, size, [41, 35], Some(warp), None));
    assert_ne!(key, GeometryPass::cache_key(&base, 1, [36, 29], [41, 35], Some(warp), None));
    assert_ne!(key, GeometryPass::cache_key(&base, 1, size, [40, 35], Some(warp), None));
    assert_ne!(key, GeometryPass::cache_key(&base, 1, size, [41, 35], Some(GeometryTexture { revision: 2, ..warp }), None));
    assert_ne!(key, GeometryPass::cache_key(&base, 1, size, [41, 35], None, None));
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(pass.encode(&ctx.device, &mut encoder, &input, &input, &base, None, None).is_err());
}
