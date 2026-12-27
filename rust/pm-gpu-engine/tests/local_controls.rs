use pm_gpu_engine::{
    aux::local_controls::{
        control_extent, upload_mask, LocalControlRecord, LocalControlsPass, MaskMetadata, PackedMask,
    },
    uniforms::local::validate_records,
    GpuContext,
};
use pm_render_contract::RenderPurpose;
#[path = "local_controls/reference.rs"]
mod reference;

#[test]
fn metadata_records_extents_and_positive_lround_match_native_rules() {
    let ai = MaskMetadata {
        width: 1024,
        height: 3,
        channels: 68,
    };
    assert_eq!(std::mem::size_of::<LocalControlRecord>(), 64);
    assert_eq!(
        control_extent((1024, 3), ai, None, RenderPurpose::Preview).unwrap(),
        (512, 2)
    );
    assert_eq!(
        control_extent((0, 0), ai, None, RenderPurpose::Preview).unwrap(),
        (1, 1)
    );
    assert_eq!(
        control_extent((9000, 1), ai, None, RenderPurpose::ExportTile).unwrap(),
        (1024, 1)
    );
    let custom = MaskMetadata {
        width: 4096,
        height: 17,
        channels: 8,
    };
    assert_eq!(
        control_extent((9999, 3), ai, Some(custom), RenderPurpose::ExportTile).unwrap(),
        (2048, 2)
    );
    let one = MaskMetadata {
        width: 1,
        height: 1,
        channels: 1,
    };
    assert_eq!(one.byte_len().unwrap(), 1);
    assert_eq!(one.packed_byte_len().unwrap(), 4);
    assert!(MaskMetadata { width: 0, ..one }.byte_len().is_err());
    assert!(MaskMetadata { channels: 69, ..one }.byte_len().is_err());
    assert!(MaskMetadata {
        width: u32::MAX,
        height: 2,
        ..one
    }
    .byte_len()
    .is_err());
    assert!(control_extent(
        (1, 1),
        ai,
        Some(MaskMetadata { channels: pm_render_contract::CUSTOM_MASK_SLOTS as u32 + 1, ..custom }),
        RenderPurpose::Preview
    )
    .is_err());
    let valid = LocalControlRecord {
        mask: 1,
        semantic: 16,
        values: [1.0; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
    };
    assert!(validate_records(&[valid; pm_render_contract::LOCAL_ADJUSTMENT_RECORDS]).is_ok());
    assert!(validate_records(&[valid; pm_render_contract::LOCAL_ADJUSTMENT_RECORDS + 1]).is_err());
    assert!(validate_records(&[LocalControlRecord { mask: 0, ..valid }]).is_err());
    assert!(validate_records(&[LocalControlRecord { mask: 6 + pm_render_contract::CUSTOM_MASK_SLOTS as u32 + 1, ..valid }]).is_err());
    assert!(validate_records(&[LocalControlRecord { semantic: 17, ..valid }]).is_err());
    assert!(validate_records(&[LocalControlRecord {
        values: [f32::NAN; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
        ..valid
    }])
    .is_err());
}
#[test]
fn reference_retains_partial_coverage_and_normalizes_only_above_one() {
    let cases = reference::cases();
    let low = reference::reference(cases.iter().find(|c| c.name == "coverage-below-one").unwrap()).1;
    assert!((low[0][0] - 64.0 / 255.0).abs() < 1e-7);
    assert_eq!(low[0][12], 64.0 / 255.0);
    let high = reference::reference(cases.iter().find(|c| c.name == "coverage-above-one").unwrap()).1;
    assert!((high[0][0] - 20.0 / 12.0).abs() < 1e-7);
    assert_eq!(high[0][12], 1.0);
    assert_eq!(
        reference::reference(cases.iter().find(|c| c.name == "no-records").unwrap()).1,
        vec![[0.0; 13]]
    );
}
#[test]
fn local_control_shader_validates_packed_record_stride_and_bindings() {
    let source = include_str!("../src/shaders/aux_local_controls.wgsl");
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [8, 8, 1]);
    let record = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("Record"))
        .unwrap()
        .1;
    match &record.inner {
        naga::TypeInner::Struct { span, .. } => assert_eq!(*span, std::mem::size_of::<LocalControlRecord>() as u32),
        _ => panic!("record not a struct"),
    }
    assert_eq!(
        module
            .global_variables
            .iter()
            .filter(|(_, v)| v.binding.is_some())
            .count(),
        6
    );
}
fn texture(ctx: &GpuContext, w: u32, h: u32, layers: u32) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("local control fixture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
fn read(ctx: &GpuContext, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    let stride = (texture.width() * 16).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("local control readback"),
        size: u64::from(stride) * u64::from(texture.height()) * u64::from(texture.depth_or_array_layers()),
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
                rows_per_image: Some(texture.height()),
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

#[test]
#[ignore = "requires selected GPU; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn gpu_controls_match_cpu_and_original_cpp_for_people_custom_edges_and_normalization() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("Local control adapter: {:?}", ctx.identity);
    let pass = LocalControlsPass::new(&ctx.device);
    let dir = std::env::var_os("PM_LOCAL_CONTROLS_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/local-controls")
        });
    std::fs::create_dir_all(&dir).unwrap();
    let mut report = String::from("case,width,height,max_cpu_abs,max_native_abs,native_reference\n");
    for case in reference::cases() {
        let (extent, expected) = reference::reference(&case);
        let (w, h) = extent;
        let ai = upload_mask(&ctx.device, case.ai.metadata, &case.ai.bytes, u64::MAX).unwrap();
        assert_eq!(ai.allocated_bytes(), case.ai.metadata.packed_byte_len().unwrap());
        let custom = case
            .custom
            .as_ref()
            .map(|m| upload_mask(&ctx.device, m.metadata, &m.bytes, u64::MAX).unwrap());
        let controls = texture(&ctx, w, h, 3);
        let weight = texture(&ctx, w, h, 1);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode(
            &ctx.device,
            &mut encoder,
            ai.as_mask(),
            custom.as_ref().map(|m| m.as_mask()),
            &case.records,
            case.target,
            case.purpose,
            &controls,
            &weight,
        )
        .unwrap();
        ctx.queue.submit([encoder.finish()]);
        let pixels = (w * h) as usize;
        let data = read(&ctx, &controls);
        let weights = read(&ctx, &weight);
        let actual: Vec<[f32; 13]> = (0..pixels)
            .map(|i| {
                std::array::from_fn(|c| {
                    if c < 12 {
                        data[(c / 4) * pixels + i][c % 4]
                    } else {
                        weights[i][0]
                    }
                })
            })
            .collect();
        for pixel in &weights {
            assert_eq!(&pixel[1..], &[0.0; 3]);
        }
        let max_cpu = compare(case.name, &actual, &expected);
        let (max_native, native) = if let Ok(probe) = std::env::var("PM_LOCAL_CONTROLS_PROBE") {
            let reference = reference::native(&case, &dir, &probe);
            compare(case.name, &expected, &reference);
            (compare(case.name, &actual, &reference), true)
        } else {
            (0.0, false)
        };
        std::fs::write(
            dir.join(format!("{}-wgpu.f32", case.name)),
            bytemuck::cast_slice(&actual),
        )
        .unwrap();
        report.push_str(&format!("{},{w},{h},{max_cpu},{max_native},{native}\n", case.name));
        std::fs::write(dir.join("report.csv"), &report).unwrap();
        eprintln!(
            "{} {w}x{h}: max CPU={max_cpu}, native={max_native}, native_used={native}",
            case.name
        );
    }
}
fn compare(name: &str, a: &[[f32; 13]], b: &[[f32; 13]]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max = 0.0f32;
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        for c in 0..13 {
            let error = (a[c] - b[c]).abs();
            max = max.max(error);
            assert!(
                a[c].is_finite() && error <= 1e-5 + b[c].abs() * 5e-7,
                "{name} {i}/{c}: {} != {}, error={error}",
                a[c],
                b[c]
            );
        }
    }
    max
}

#[test]
#[ignore = "requires selected GPU; validates rejection before GPU dispatch"]
fn gpu_rejects_bad_masks_records_budgets_and_array_outputs() {
    let ctx = GpuContext::new().unwrap();
    let pass = LocalControlsPass::new(&ctx.device);
    let metadata = MaskMetadata {
        width: 1,
        height: 1,
        channels: 1,
    };
    assert!(upload_mask(&ctx.device, metadata, &[255], 3).is_err());
    assert!(upload_mask(&ctx.device, metadata, &[], u64::MAX).is_err());
    let ai = upload_mask(&ctx.device, metadata, &[255], 4).unwrap();
    let controls = texture(&ctx, 1, 1, pm_gpu_engine::aux::local_controls::LOCAL_CONTROL_LAYERS);
    let weight = texture(&ctx, 1, 1, 1);
    let bad_layers = texture(&ctx, 1, 1, 2);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let valid = LocalControlRecord {
        mask: 1,
        semantic: 0,
        values: [1.0; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
    };
    let run = |encoder: &mut wgpu::CommandEncoder, mask, records: &[LocalControlRecord], output| {
        pass.encode(
            &ctx.device,
            encoder,
            mask,
            None,
            records,
            (1, 1),
            RenderPurpose::Preview,
            output,
            &weight,
        )
    };
    assert!(run(
        &mut encoder,
        PackedMask {
            byte_len: 0,
            ..ai.as_mask()
        },
        &[valid],
        &controls
    )
    .is_err());
    assert!(run(
        &mut encoder,
        PackedMask {
            metadata: MaskMetadata {
                channels: 68,
                ..metadata
            },
            byte_len: 68,
            ..ai.as_mask()
        },
        &[valid],
        &controls
    )
    .is_err());
    assert!(run(&mut encoder, ai.as_mask(), &[valid; pm_render_contract::LOCAL_ADJUSTMENT_RECORDS + 1], &controls).is_err());
    assert!(run(
        &mut encoder,
        ai.as_mask(),
        &[LocalControlRecord {
            values: [f32::INFINITY; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
            ..valid
        }],
        &controls
    )
    .is_err());
    assert!(run(&mut encoder, ai.as_mask(), &[valid], &bad_layers).is_err());
    let wrong_usage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    assert!(run(
        &mut encoder,
        PackedMask {
            buffer: &wrong_usage,
            ..ai.as_mask()
        },
        &[valid],
        &controls
    )
    .is_err());
    let over = MaskMetadata {
        width: ctx.device.limits().max_storage_buffer_binding_size / 68 + 1,
        height: 1,
        channels: 68,
    };
    assert!(run(
        &mut encoder,
        PackedMask {
            metadata: over,
            byte_len: over.byte_len().unwrap(),
            ..ai.as_mask()
        },
        &[valid],
        &controls
    )
    .is_err());
    ctx.check().unwrap();
}
