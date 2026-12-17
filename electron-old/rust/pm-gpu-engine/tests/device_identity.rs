#![cfg(target_os = "linux")]

use pm_gpu_engine::{device_identity, GpuContext};

#[test]
#[ignore = "requires explicitly selected GPU1; parent owns hardware validation"]
fn selected_renderer_physical_uuid_matches_cuda_visible_device() {
    assert_eq!(std::env::var("PM_GPU_INDEX").as_deref(), Ok("1"));
    let context = GpuContext::new().unwrap();
    assert_eq!(context.identity.device_index, 1);
    assert!(device_identity::canonical_uuid(&context.identity.uuid).is_some());
    let visible = device_identity::cuda_visible_uuids().unwrap();
    let explicit = std::env::var("PM_CUDA_DEVICE_ID").ok().map(|s| s.parse::<i32>().unwrap());
    let ordinal = device_identity::cuda_ordinal_for_uuid(&context.identity.uuid, &visible, explicit).unwrap();
    assert!(device_identity::uuid_matches(&context.identity.uuid, &visible[ordinal as usize]));
    println!("renderer UUID={}, backend={}, CUDA visible ordinal={}, matched UUID={}",
        context.identity.uuid, context.identity.backend, ordinal, visible[ordinal as usize]);
    context.check().unwrap();
}
