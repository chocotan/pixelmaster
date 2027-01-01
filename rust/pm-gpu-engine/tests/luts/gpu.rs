use super::super::*;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
@group(0) @binding(0) var lut: texture_3d<f32>;
@group(0) @binding(1) var lut_sampler: sampler;
@group(0) @binding(2) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&points)) { return; }
    let edge = f32(textureDimensions(lut).x);
    let uvw = (points[id.x].xyz * (edge - 1.0) + 0.5) / edge;
    results[id.x] = textureSampleLevel(lut, lut_sampler, uvw, 0.0);
}
"#;

#[test]
fn lut_sampling_shader_is_complete_valid_wgsl() {
    let module = naga::front::wgsl::parse_str(SHADER).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

fn points() -> Vec<[f32; 4]> {
    let mut points = Vec::new();
    for r in [0.0, 1.0] {
        for g in [0.0, 1.0] {
            for b in [0.0, 1.0] {
                points.push([r, g, b, 1.0]);
            }
        }
    }
    for edge in [33, 64] {
        for i in 0..edge {
            let v = i as f32 / (edge - 1) as f32;
            points.extend([
                [v, 0.0, 1.0, 1.0],
                [0.0, v, 1.0, 1.0],
                [1.0, 0.0, v, 1.0],
                [v, v, v, 1.0],
            ]);
        }
    }
    for value in [
        f32::MIN_POSITIVE,
        1e-7,
        0.5 - 1e-7,
        0.5,
        0.5 + 1e-7,
        1.0 - 1e-7,
    ] {
        points.push([value, 1.0 - value, value, 1.0]);
    }
    let mut seed = 0x1a32_5f78u32;
    for _ in 0..2048 {
        let mut p = [0.0, 0.0, 0.0, 1.0];
        for v in &mut p[..3] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *v = (seed >> 8) as f32 / 16_777_215.0;
        }
        points.push(p);
    }
    points
}

fn sample_gpu(
    context: &GpuContext,
    registry: &LutRegistry,
    id: LutId,
    points: &[[f32; 4]],
) -> Vec<f32> {
    let device = &context.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("LUT test trilinear sampler"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("LUT sampling parity"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(points),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bytes = std::mem::size_of_val(points) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(registry.resident(id).unwrap().view()),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(registry.sampler().unwrap()),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    context.queue.submit(Some(encoder.finish()));
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let values = slice
        .get_mapped_range()
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    readback.unmap();
    context.check().unwrap();
    values
}

// Independent of the production cube decoder and 3D texture coordinates.
// Interpolate directly in the two source-atlas tiles straddling the blue value.
fn sample_atlas(id: LutId, points: &[[f32; 4]]) -> Vec<f32> {
    let atlas = id.source();
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let mut result = Vec::with_capacity(points.len() * 4);
    for &[r, g, b, _] in points {
        let z = b * 63.;
        for c in 0..3 {
            let plane = |slice: usize| {
                let x = ((slice % 8) * 64) as f32 + r * 63.;
                let y = ((slice / 8) * 64) as f32 + g * 63.;
                let texel = |u: f32, v: f32| {
                    f32::from(atlas[(v as usize * 512 + u as usize) * 3 + c]) / 255.
                };
                let row = |v| mix(texel(x.floor(), v), texel(x.ceil(), v), x.fract());
                mix(row(y.floor()), row(y.ceil()), y.fract())
            };
            result.push(mix(
                plane(z.floor() as usize),
                plane(z.ceil() as usize),
                z.fract(),
            ));
        }
        result.push(1.);
    }
    result
}

#[test]
#[ignore = "requires GPU; PM_GPU_INDEX=0 cargo test -p pm-gpu-engine --test luts -- --ignored --test-threads=1"]
fn hardware_trilinear_matches_source_atlas_for_every_lut() {
    let directory = project().join("ml/qa/wgpu-luts");
    std::fs::create_dir_all(&directory).unwrap();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let report_path = directory.join(format!("report-{stamp}.json"));
    let context = GpuContext::new().unwrap();
    let mut registry = LutRegistry::default();
    let mut pool = texture_pool::TexturePool::new(texture_pool::DEFAULT_TEXTURE_BUDGET);
    let points = points();
    let mut reports = Vec::new();
    for id in ALL_LUTS {
        registry.load(&context, &mut pool, id).unwrap();
        let actual = sample_gpu(&context, &registry, id, &points);
        let expected = sample_atlas(id, &points);
        assert_eq!(actual.len(), expected.len());
        let mut max_error = 0.0f32;
        let mut max_lsb = 0i32;
        for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            let error = (a - b).abs();
            let lsb = ((a * 255.0).round() as i32 - (b * 255.0).round() as i32).abs();
            assert!(
                lsb <= 1 || error <= 1e-4,
                "{id:?} sample {} channel {}: {a} vs {b}",
                index / 4,
                index % 4
            );
            max_error = max_error.max(error);
            max_lsb = max_lsb.max(lsb);
            if index % 4 == 3 {
                assert_eq!(*a, 1.0);
            }
        }
        println!(
            "{id:?}: {} samples max_f32={max_error:.8} max_lsb={max_lsb}",
            points.len()
        );
        reports.push(format!(
            "{{\"asset\":\"{}\",\"sha256\":\"{}\",\"edge\":{},\"samples\":{},\"max_f32\":{},\"max_lsb\":{}}}",
            id.metadata().name,
            id.metadata().sha256,
            id.metadata().edge,
            points.len(),
            max_error,
            max_lsb
        ));
        assert!(registry.resident_bytes() <= DEFAULT_LUT_BUDGET);
        assert_eq!(pool.allocated_bytes(), registry.resident_bytes());
    }
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    let report = format!("{{\"adapter\":\"{}\",\"gate\":\"rounded U8 difference <=1 LSB or F32 <=1e-4\",\"assets\":[{}]}}\n",
        context.identity.name.replace('"',"'"),reports.join(","));
    std::fs::File::create_new(&report_path)
        .unwrap()
        .write_all(report.as_bytes())
        .unwrap();
    println!("LUT report {}", report_path.display());
}

#[test]
#[ignore = "requires GPU; run single threaded with PM_GPU_INDEX=0"]
fn residency_lru_clear_global_pressure_and_failed_reservation() {
    let context = GpuContext::new().unwrap();
    let ids = [LutId::SkinWhiten, LutId::SkinRuddy, LutId::SkinCold];
    let mib = 1024 * 1024;
    let mut registry = LutRegistry::new(2 * mib).unwrap();
    let mut pool = texture_pool::TexturePool::new(4 * mib);
    pool.reserve_staging(64 * 1024).unwrap();
    pool.reserve_sidecars(128 * 1024).unwrap();
    registry.load(&context, &mut pool, ids[0]).unwrap();
    registry.load(&context, &mut pool, ids[1]).unwrap();
    registry.load(&context, &mut pool, ids[0]).unwrap();
    registry.load(&context, &mut pool, ids[2]).unwrap();
    assert!(registry.contains(ids[0]));
    assert!(!registry.contains(ids[1]));
    assert!(registry.contains(ids[2]));
    assert_eq!(registry.resident_bytes(), 2 * mib);
    assert_eq!(pool.allocated_bytes(), 2 * mib + 192 * 1024);
    let gpu = registry.resident(ids[2]).unwrap();
    assert_eq!(gpu.texture().dimension(), wgpu::TextureDimension::D3);
    assert_eq!(gpu.texture().format(), wgpu::TextureFormat::Rgba8Unorm);
    assert_eq!(
        gpu.texture().usage(),
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
    );
    registry.trim(&mut pool, mib).unwrap();
    assert_eq!(registry.resident_count(), 1);
    assert!(registry.contains(ids[2]));
    assert_eq!(pool.allocated_bytes(), mib + 192 * 1024);
    registry.clear(&mut pool).unwrap();
    assert_eq!(registry.resident_bytes(), 0);
    assert_eq!(pool.allocated_bytes(), 192 * 1024);
    assert!(registry.sampler().is_none());
    let mut tiny_pool = texture_pool::TexturePool::new(mib);
    tiny_pool.reserve_sidecars(1).unwrap();
    assert!(registry.load(&context, &mut tiny_pool, ids[0]).is_err());
    assert_eq!(registry.resident_bytes(), 0);
    assert_eq!(tiny_pool.allocated_bytes(), 1);
    tiny_pool.reserve_sidecars(0).unwrap();
    registry.load(&context, &mut tiny_pool, ids[0]).unwrap();
    registry.load(&context, &mut tiny_pool, ids[1]).unwrap();
    assert!(!registry.contains(ids[0]));
    assert!(registry.contains(ids[1]));
    assert_eq!(tiny_pool.allocated_bytes(), mib);
    registry.clear(&mut tiny_pool).unwrap();
    context.check().unwrap();
}
