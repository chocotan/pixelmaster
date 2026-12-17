use half::f16;
use pm_gpu_engine::{
    passes::s1_geometry::{GeometryPass, GeometryTexture},
    uniforms::geometry::GeometryParams,
    GpuContext,
};

#[test]
fn halo_validates_core_and_hashes_auxiliary_outputs() {
    let p = GeometryParams {
        full_size: [64, 48],
        canvas_size: [8, 6],
        ..Default::default()
    };
    assert_eq!(p.validate_with_halo([16, 14], 4).unwrap(), [8, 6]);
    for (size, halo) in [([8, 8], 4), ([7, 14], 4), ([17, 14], 4), ([16, 14], u32::MAX)] {
        assert!(p.validate_with_halo(size, halo).is_err());
    }
    let key = |halo, fields| GeometryPass::cache_key_with_fields(&p, 1, [64, 48], [16, 14], None, None, halo, fields);
    assert_ne!(key(0, false), key(4, false));
    assert_ne!(key(4, false), key(4, true));
}

fn texture(ctx: &GpuContext, size: [u32; 2], format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S1 halo test"),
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
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | if format == wgpu::TextureFormat::Rg32Float {
                wgpu::TextureUsages::empty()
            } else {
                wgpu::TextureUsages::STORAGE_BINDING
            },
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, tex: &wgpu::Texture, bytes: &[u8], stride: u32) {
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
            bytes_per_row: Some(tex.width() * stride),
            rows_per_image: Some(tex.height()),
        },
        tex.size(),
    );
}
fn source(ctx: &GpuContext) -> wgpu::Texture {
    let tex = texture(ctx, [64, 48], wgpu::TextureFormat::Rgba16Float);
    let bytes: Vec<u8> = (0..64 * 48)
        .flat_map(|i| {
            [(i % 64) as f32 / 64. + 0.5 / 64., (i / 64) as f32 / 64. + 0.5 / 64., 0.25, 0.75]
                .into_iter()
                .flat_map(|v| f16::from_f32(v).to_le_bytes())
        })
        .collect();
    upload(ctx, &tex, &bytes, 8);
    tex
}
// Generic test readback supports both graph fp16 pixels and fp32 coordinate fields.
fn read(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<u8> {
    let stride = if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 16 };
    let row = tex.width() * stride;
    let padded = row.div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("halo test readback"),
        size: u64::from(padded) * u64::from(tex.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(tex.height()),
            },
        },
        tex.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let bytes = mapped
        .chunks_exact(padded as usize)
        .flat_map(|r| r[..row as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    ctx.check().unwrap();
    bytes
}
fn render(
    ctx: &GpuContext,
    pass: &GeometryPass,
    src: &wgpu::Texture,
    p: &GeometryParams,
    core: [u32; 2],
    halo: u32,
    warp: Option<GeometryTexture<'_>>,
) -> (Vec<u8>, Vec<[f32; 4]>) {
    let output = texture(ctx, core.map(|v| v + 2 * halo), wgpu::TextureFormat::Rgba16Float);
    let fields = texture(ctx, core, wgpu::TextureFormat::Rgba32Float);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode_with_fields(&ctx.device, &mut encoder, src, &output, p, warp, None, halo, Some(&fields))
        .unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    let fields = read(ctx, &fields)
        .chunks_exact(16)
        .map(|p| std::array::from_fn(|c| f32::from_le_bytes(p[c * 4..c * 4 + 4].try_into().unwrap())))
        .collect();
    (read(ctx, &output), fields)
}

fn reference_uv(p: &GeometryParams, xy: [u32; 2], grid: &[[f32; 2]; 6]) -> [f64; 3] {
    let [w, h] = p.full_size.map(f64::from);
    let [cw, ch] = p.canvas_size.map(f64::from);
    let u = (xy[0] as f64 + p.tile_origin[0] as f64 + 0.5) / cw;
    let v = (xy[1] as f64 + p.tile_origin[1] as f64 + 0.5) / ch;
    let a = p.crop_affine.unwrap_or([w as f32, 0., 0., 0., h as f32, 0.]).map(f64::from);
    let mut center = [a[0] * u + a[1] * v + a[2], a[3] * u + a[4] * v + a[5]];
    let kd = (p.distortion as f64 / 100.).clamp(-1., 1.);
    let kv = (p.keystone_vertical as f64 / 100.).clamp(-1., 1.) * 0.35;
    let kh = (p.keystone_horizontal as f64 / 100.).clamp(-1., 1.) * 0.35;
    let mut bounds = 1.;
    if kd.abs() > 1e-4 || kv.abs() > 1e-4 || kh.abs() > 1e-4 {
        let n = [center[0] / w * 2. - 1., center[1] / h * 2. - 1.];
        let scale = 1. / (1. + 0.35 * (kv.abs() + kh.abs()));
        let denom = (1. - kv * n[1] - kh * n[0]).max(0.2);
        let pk = n.map(|v| v * scale / denom);
        let aspect = w / h;
        let r2 = ((pk[0] * aspect.max(1.)).powi(2) + (pk[1] * (1. / aspect).max(1.)).powi(2))
            / ((1. + (aspect * aspect).max(1. / (aspect * aspect))) * 0.5).max(1.);
        let r2 = r2.clamp(0., 2.);
        let radius = (1. + 0.35 * (-kd).max(0.) * r2)
            / ((1. + 0.35 * kd.max(0.) * r2) * (1. + 0.25 * (-kd).max(0.)));
        let uv = pk.map(|v| (v * radius + 1.) * 0.5);
        let smooth = |x: f64| {
            let t = x.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        bounds = smooth((uv[0] + 1.5 / w) / (1.5 / w))
            * smooth((1. + 1.5 / w - uv[0]) / (1.5 / w))
            * smooth((uv[1] + 1.5 / h) / (1.5 / h))
            * smooth((1. + 1.5 / h - uv[1]) / (1.5 / h));
        center = [uv[0] * w, uv[1] * h];
    }
    let leg = (p.long_legs as f64 / 100.).clamp(-1., 1.);
    if leg.abs() > 1e-4 {
        let v = (center[1] / h).clamp(0., 1.);
        let lo = 0.48 + 0.045 * leg;
        let hi = 0.92 - 0.030 * leg;
        let mid = (hi - lo) / (0.92 - 0.48);
        let start = lo / 0.48;
        let end = (1. - hi) / (1. - 0.92);
        let more = end - mid - 0.25 * (mid - start);
        let less = mid - start - 0.25 * more;
        let ref_less = 0.65 * 0.5 * less / 0.92;
        let cubic = |x: f64| (x * x - 1.) * x;
        let mapped = if v < 0.48 {
            let r = v / 0.48;
            r * lo + 0.48 * 0.48 / 0.65 * cubic(r) * ref_less
        } else if v > 0.92 {
            let pad = 1. - 0.92;
            let r = (v - 0.92) / pad;
            (1. - r) * hi + r + pad * pad / 0.65 * cubic(1. - r) * more
        } else {
            let seg = 0.92 - 0.48;
            let r = (v - 0.48) / seg;
            (1. - r) * lo + r * hi + seg * seg / 0.65 * (cubic(1. - r) * ref_less + cubic(r) * more)
        };
        center[1] += (mapped.clamp(0., 1.) - v) * h;
    }
    let gx = center[0] * 3. / w - 0.5;
    let gy = center[1] * 2. / h - 0.5;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let tx = gx - gx.floor();
    let ty = gy - gy.floor();
    for c in 0..2 {
        let at = |x: i32, y: i32| grid[(y.clamp(0, 1) * 3 + x.clamp(0, 2)) as usize][c] as f64;
        let top = at(ix, iy) * (1. - tx) + at(ix + 1, iy) * tx;
        let bot = at(ix, iy + 1) * (1. - tx) + at(ix + 1, iy + 1) * tx;
        center[c] += top * (1. - ty) + bot * ty;
    }
    [center[0] / w, center[1] / h, bounds]
}

#[test]
#[ignore = "explicit GPU only; PM_GPU_INDEX=0 cargo test --test geometry_halo -- --ignored --test-threads=1"]
fn gpu_true_halo_core_and_full_source_coordinate_fields() {
    let ctx = GpuContext::new().unwrap();
    let pass = GeometryPass::new(&ctx.device);
    let src = source(&ctx);
    let p = GeometryParams {
        full_size: [64, 48],
        canvas_size: [8, 6],
        crop_affine: Some([16., 0., 20., 0., 12., 14.]),
        ..Default::default()
    };
    let (plain, plain_fields) = render(&ctx, &pass, &src, &p, [8, 6], 0, None);
    let (halo, fields) = render(&ctx, &pass, &src, &p, [8, 6], 4, None);
    assert_eq!(plain_fields, fields);
    for y in 0..6 {
        for x in 0..8 {
            assert_eq!(
                &plain[(y * 8 + x) * 8..(y * 8 + x + 1) * 8],
                &halo[((y + 4) * 16 + x + 4) * 8..((y + 4) * 16 + x + 5) * 8]
            );
        }
    }
    let corner: [f32; 4] = std::array::from_fn(|c| f16::from_le_bytes([halo[c * 2], halo[c * 2 + 1]]).to_f32());
    for (actual, expected) in corner.into_iter().zip([13. / 64., 7. / 64., 0.25, 0.75]) {
        assert!((actual - expected).abs() <= 0.0001, "halo corner {actual} != {expected}");
    }
    assert_ne!(
        &halo[..8],
        &plain[..8],
        "halo must sample outside the crop instead of repeating its edge"
    );
    assert_eq!(fields[0], [21. / 64., 15. / 48., 0., 1.]);
    // Legacy encode has exactly the same result with no auxiliary target or halo.
    let legacy = texture(&ctx, [8, 6], wgpu::TextureFormat::Rgba16Float);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(&ctx.device, &mut encoder, &src, &legacy, &p, None, None).unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    assert_eq!(plain, read(&ctx, &legacy));
    let grid = [[1.25, -2.], [-0.5, 1.5], [3., 0.25], [-2.5, 0.75], [0.25, -1.], [2., 2.5]];
    let warp = texture(&ctx, [3, 2], wgpu::TextureFormat::Rg32Float);
    let bytes: Vec<u8> = grid.iter().flatten().flat_map(|v: &f32| v.to_le_bytes()).collect();
    upload(&ctx, &warp, &bytes, 8);
    let warp = GeometryTexture {
        texture: &warp,
        revision: 17,
    };
    for effects in [false, true] {
        let p = GeometryParams {
            full_size: [64, 48],
            canvas_size: [13, 11],
            tile_origin: [2, 1],
            crop_affine: Some([51., -7., 9., 5., 39., 3.]),
            distortion: if effects { -47. } else { 0. },
            keystone_vertical: if effects { 32. } else { 0. },
            keystone_horizontal: if effects { -28. } else { 0. },
            long_legs: if effects { 74. } else { 0. },
            ..Default::default()
        };
        let (plain, pfields) = render(&ctx, &pass, &src, &p, [9, 8], 0, Some(warp));
        let (halo, fields) = render(&ctx, &pass, &src, &p, [9, 8], 4, Some(warp));
        assert_eq!(pfields, fields);
        for y in 0..8 {
            for x in 0..9 {
                assert_eq!(
                    &plain[(y * 9 + x) * 8..(y * 9 + x + 1) * 8],
                    &halo[((y + 4) * 17 + x + 4) * 8..((y + 4) * 17 + x + 5) * 8]
                );
                let uv = reference_uv(&p, [x as u32, y as u32], &grid);
                let got = fields[y * 9 + x];
                for (c, expected) in [(0, uv[0]), (1, uv[1]), (3, uv[2])] {
                    assert!(
                        (got[c] as f64 - expected).abs() < 3e-6,
                        "{x},{y} effects={effects} field={c}: {} != {expected}",
                        got[c]
                    );
                }
                assert_eq!(got[2], 0.);
            }
        }
    }
    // Rejected outputs are checked before command encoding, avoiding GPU validation failures.
    let invalid_fields = texture(&ctx, [9, 6], wgpu::TextureFormat::Rgba32Float);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(pass
        .encode_with_fields(&ctx.device, &mut encoder, &src, &legacy, &p, None, None, 0, Some(&invalid_fields))
        .is_err());
    ctx.check().unwrap();
}
