use super::super::*;
use super::{gpu, precision};
use aux::local_controls::{upload_mask, MaskMetadata};

#[test]
#[ignore = "requires GPU; PM_GPU_INDEX=0, single threaded"]
fn public_precision_factory_accepts_linear_f32_and_checks_output_format() {
    let context = GpuContext::new().unwrap();
    let pass = SkinTonePass::new(&context).unwrap();
    let mut registry = lut_registry::LutRegistry::default();
    let mut pool = texture_pool::TexturePool::new(8 * 1024 * 1024);
    let input = gpu::texture(&context, [2, 2], wgpu::TextureFormat::Rgba32Float, false);
    let geometry = gpu::texture(&context, [2, 2], wgpu::TextureFormat::Rgba32Float, false);
    let source = [[0.12345678f32, 0.3456789, 1.2345678, 0.12345678]; 4];
    let coordinates = [
        [0.25f32, 0.25, 0., 1.],
        [0.75, 0.25, 0., 1.],
        [0.25, 0.75, 0., 1.],
        [0.75, 0.75, 0., 1.],
    ];
    gpu::upload(&context, &input, bytemuck::cast_slice(&source), 16);
    gpu::upload(&context, &geometry, bytemuck::cast_slice(&coordinates), 16);
    let face = upload_mask(
        &context.device,
        MaskMetadata {
            width: 2,
            height: 2,
            channels: 4,
        },
        &[255, 0, 255, 0].repeat(4),
        16,
    )
    .unwrap();
    let params = SkinToneParams {
        whiten: 70.,
        ..Default::default()
    };
    let inputs = SkinToneInputs {
        masks: Some(SkinMasks {
            face: face.as_mask(),
            semantics: None,
            active_face: ActiveFace::All,
            has_skin: true,
        }),
        geometry: Some(&geometry),
        ..Default::default()
    };
    assert!(pass
        .prepare_for_format(
            &context,
            &mut pool,
            &mut registry,
            &params,
            inputs,
            wgpu::TextureFormat::Rgba8Unorm
        )
        .is_err());
    let half = gpu::texture(&context, [2, 2], wgpu::TextureFormat::Rgba16Float, true);
    let node = pass
        .prepare_for_format(
            &context,
            &mut pool,
            &mut registry,
            &params,
            inputs,
            wgpu::TextureFormat::Rgba32Float,
        )
        .unwrap();
    let f32_parameters = node.parameters().to_vec();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    assert!(node
        .encode(&context.device, &mut encoder, &input, &half)
        .is_err());
    drop(node);
    let float = precision::render(
        &context,
        &pass,
        &mut pool,
        &mut registry,
        &params,
        inputs,
        &input,
    );
    let bytes = precision::read(&context, &float);
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert_eq!(values[3], source[0][3]);
    assert_ne!(values[3], half::f16::from_f32(source[0][3]).to_f32());
    let node = pass
        .prepare(&context, &mut pool, &mut registry, &params, inputs)
        .unwrap();
    assert_eq!(node.output_format(), wgpu::TextureFormat::Rgba16Float);
    assert_ne!(node.parameters(), f32_parameters);
    node.encode(&context.device, &mut encoder, &input, &half)
        .unwrap();
    context.queue.submit(Some(encoder.finish()));
    drop(node);
    let quantized = gpu::download(&context, &half);
    for (a, b) in quantized[0].iter().zip(&values[..4]) {
        assert_eq!(*a, half::f16::from_f32(*b).to_f32());
    }
    registry.clear(&mut pool).unwrap();
    context.check().unwrap();
}
