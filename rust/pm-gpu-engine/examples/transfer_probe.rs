//! Diagnostic GPU math trace; no production rendering or thresholds are changed.
use anyhow::Result;
use pm_gpu_engine::GpuContext;
use wgpu::util::DeviceExt;
fn main() -> Result<()> {
    let context = GpuContext::new()?;
    let device = &context.device;
    let shader = format!(
        "{}\n{}",
        include_str!("../src/shaders/s1_basic_sample.wgsl"),
        r#"
@group(0) @binding(3) var<storage, read_write> trace: array<f32>;
@compute @workgroup_size(1)
fn probe() {
    let value = trace[0];
    let linear = gamma_to_linear(vec3<f32>(value));
    let input_linear = vec3<f32>(trace[1]);
    let back = positive_pow_approx(input_linear, 1.0 / 2.4);
    let gamma = linear_to_gamma(input_linear);
    trace[2] = ((value + 0.055) / 1.055);
    trace[3] = linear.x;
    trace[4] = back.x;
    trace[5] = gamma.x;
    trace[6] = linear_to_gamma(linear).x;
    trace[7] = clamp(gamma.x, 0.0, 1.0) * 255.0 + 0.5;
    trace[8] = fma(1.055, back.x, -0.055);
}
"#
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("transfer probe"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut data = [0.0f32; 16];
    data[0] = 0.5;
    data[1] = f32::from_bits(0x3e5b2d9a);
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 3,
            resource: buffer.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffer, 0, &staging, 0, 64);
    context.queue.submit(Some(encoder.finish()));
    let (send, recv) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap();
        });
    device.poll(wgpu::Maintain::Wait);
    recv.recv()??;
    let mapped = staging.slice(..).get_mapped_range();
    let values: &[f32] = bytemuck::cast_slice(&mapped);
    for (index, name) in [
        "input gamma",
        "input linear",
        "gamma base",
        "computed linear",
        "pow(input linear)",
        "gamma(input linear)",
        "gamma(computed linear)",
        "quantized before floor",
        "explicit FMA gamma",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "{name}: {:.12} bits={:08x}",
            values[index],
            values[index].to_bits()
        );
    }
    context.check()?;
    Ok(())
}
