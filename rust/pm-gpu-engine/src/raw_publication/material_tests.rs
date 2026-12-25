use super::*;
use crate::aux::raw_denoise::{image::ModelIdentity, job::ModelRuntimeMemory};
use pm_render_contract::{AiTransaction, AiTransform, BayerMetadata, MappingDescriptor, MappingRole, SourceEncoding, TensorModel};

fn key(amount: f32) -> Result<RawPublicationKey> {
    let raw = MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 4, 4, 1, 71, 9)?;
    let epoch = ImageEpoch { raw, metadata: BayerMetadata {
        cfa_channels: [[0,1],[3,2]], red_offset: [0,0], black: 0, channel_black: [0;4],
        black_pattern_width: 0, black_pattern_height: 0, black_pattern: vec![], white_level: 4095,
        daylight_wb: [1.;4], rgb_cam: [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]],
        orientation: 0, crop: [0,0,4,4],
    }, model: ModelIdentity { session: 1, weights_sha256: [3;32] },
        transaction: AiTransaction { model: TensorModel::RawNindBayer, request_id: 1,
            source_id: 71, source_revision: 9, source_analysis_revision: 5, tensor_revision: 7,
            ai_revision: 11, auxiliary_revision: 13, transform: AiTransform { identity: 1,
                output_width: 4, output_height: 4, source_from_output: [1.,0.,0.,0.,1.,0.] } } };
    let mut key = RawImagePlan::new(epoch, 512, 64 << 20,
        ModelRuntimeMemory { host_bytes: 1, gpu_bytes: 0 })?.publication_key(amount)?;
    key.dcp = Some(dcp::DcpKey { profile_sha256: [5;32], prepared_revision: 3, source: (71,9),
        crop: [0,0,4,4], wb_kelvin_bits: 6500f32.to_bits(), wb_tint_bits: 7f32.to_bits(),
        profile_amount_bits: 75f32.to_bits() });
    key.producer = Some(RawRuntimeProducer { provider: "CPUExecutionProvider".into(),
        runtime_sha256: [8;32], artifact_dependency_sha256: [9;32], gpu_uuid: None });
    Ok(key)
}

#[test]
fn replay_workspace_reuses_only_identical_mapping_metadata_and_buffer_sizes() -> Result<()> {
    use crate::aux::raw_denoise::PreparedRaw;
    let epoch = key(0.5)?.epoch;
    let first = PreparedRaw::new(epoch.raw, &epoch.metadata, [0,0,2,2])?;
    let moved = PreparedRaw::new(epoch.raw, &epoch.metadata, [2,2,2,2])?;
    assert!(first.replay_compatible(&moved), "moving an equal-sized ROI must reuse its workspace");
    let edge = PreparedRaw::new(epoch.raw, &epoch.metadata, [2,2,1,2])?;
    assert!(!first.replay_compatible(&edge));
    let mut raw = epoch.raw;
    raw.source_id += 1;
    assert!(!first.replay_compatible(&PreparedRaw::new(raw, &epoch.metadata, [0,0,2,2])?));
    let mut metadata = epoch.metadata;
    metadata.rgb_cam[0][0] = 0.75;
    assert!(!first.replay_compatible(&PreparedRaw::new(epoch.raw, &metadata, [0,0,2,2])?));
    Ok(())
}

#[test]
fn zero_fifty_zero_reuses_pristine_identity_and_material_without_requantization() -> Result<()> {
    let pixels: Vec<u8> = (0..16).flat_map(|i| [i as f32/19., 0.271, 0.839, 0.375]
        .into_iter().flat_map(|v| half::f16::from_f32(v).to_le_bytes())).collect();
    let pristine = SourcePyramid::new(4,4,&pixels,SourceEncoding::LinearSrgb)?;
    let host = RawHostBudget::new(128);
    let original = Arc::new(PublishedSource { material: pristine.retain_material().with_host(host.reserve(128)?),
        key: key(0.)? });
    let accepted = Arc::new(PublishedSource { material: pristine.retain_material(),
        key: key(0.5)? });
    // Selecting accepted material never substitutes it for amount zero, even under a DCP key.
    let zero = retained_source(&key(0.)?, &original, Some(&accepted))?.unwrap();
    let fifty = retained_source(&key(0.5)?, &original, Some(&accepted))?.unwrap();
    let reset = retained_source(&key(0.)?, &original, Some(&fifty))?.unwrap();
    assert!(Arc::ptr_eq(&fifty, &accepted));
    assert!(Arc::ptr_eq(&zero, &reset));
    let restored = reset.material.source();
    assert_eq!(restored.content_identity(), pristine.content_identity());
    assert!(!restored.is_f32());
    assert_eq!(&*restored.host, &pixels);
    assert_eq!(restored.try_pixel(3,3)?[3], 0.375);
    drop(original);
    drop(zero);
    assert_eq!(host.used_bytes(),128,"a retained source lost its host lease");
    drop(reset);
    assert_eq!(host.used_bytes(),128,"active source lost its lease");
    drop(restored);
    assert_eq!(host.used_bytes(),0,"close/last source lease leaked its host charge");
    Ok(())
}

#[test]
fn retained_material_invalidates_on_every_raw_dcp_model_runtime_and_amount_change() -> Result<()> {
    let pixels: Vec<_> = [0.1f32,0.2,0.3,1.].into_iter()
        .flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect();
    let source = SourcePyramid::new(1,1,&pixels,SourceEncoding::LinearSrgb)?;
    let original = Arc::new(PublishedSource { material: source.retain_material(), key: key(0.)? });
    let accepted = Arc::new(PublishedSource { material: source.retain_material(), key: key(0.5)? });
    for field in 0..17 {
        let mut changed = key(0.5)?;
        match field {
            0 => changed.epoch.raw.revision += 1,
            1 => changed.epoch.metadata.rgb_cam[0][0] = 0.5,
            2 => changed.epoch.metadata.crop[0] += 1,
            3 => changed.epoch.model.session += 1,
            4 => changed.epoch.model.weights_sha256[0] ^= 1,
            5 => changed.dcp.as_mut().unwrap().profile_sha256[0] ^= 1,
            6 => changed.dcp.as_mut().unwrap().prepared_revision += 1,
            7 => changed.dcp.as_mut().unwrap().profile_amount_bits = 74f32.to_bits(),
            8 => changed.dcp.as_mut().unwrap().wb_kelvin_bits = 5500f32.to_bits(),
            9 => changed.dcp.as_mut().unwrap().wb_tint_bits = 0f32.to_bits(),
            10 => changed.dcp = None,
            11 => changed.producer.as_mut().unwrap().runtime_sha256[0] ^= 1,
            12 => changed.producer.as_mut().unwrap().artifact_dependency_sha256[0] ^= 1,
            13 => changed.runtime_host_bytes += 1,
            14 => changed.runtime_gpu_bytes += 1,
            15 => changed.amount_bits = 0.37f32.to_bits(),
            16 => changed.epoch.transaction.auxiliary_revision += 1,
            _ => unreachable!(),
        }
        assert!(retained_source(&changed,&original,Some(&accepted))?.is_none(),"stale field {field} was reused");
        changed.amount_bits = 0f32.to_bits();
        if field != 15 {
            assert!(retained_source(&changed,&original,Some(&accepted)).is_err(),"stale pristine field {field} was accepted");
        }
    }
    assert!(retained_source(&key(0.5)?,&original,None)?.is_none());
    let mut new_model=key(0.)?;
    new_model.epoch.model.session+=1;
    new_model.epoch.model.weights_sha256[0]^=1;
    new_model.epoch.transaction.ai_revision+=1;
    new_model.dcp.as_mut().unwrap().prepared_revision+=1;
    let rebound=original.rebind_pristine(new_model.clone())?;
    let before=original.material.source();let after=rebound.material.source();
    assert!(Arc::ptr_eq(&before.host,&after.host));
    assert_eq!(before.content_identity(),after.content_identity());
    assert!(accepted.rebind_pristine(new_model.clone()).is_err(),"AI50 became pristine");
    for field in 0..5 {
        let mut changed=new_model.clone();
        match field {
            0=>changed.epoch.raw.source_id+=1,
            1=>changed.epoch.metadata.rgb_cam[0][0]=0.5,
            2=>changed.dcp.as_mut().unwrap().profile_sha256[0]^=1,
            3=>changed.dcp.as_mut().unwrap().profile_amount_bits=100f32.to_bits(),
            4=>changed.dcp=None,
            _=>unreachable!(),
        }
        assert!(original.rebind_pristine(changed).is_err(),"changed pristine field {field} was rebound");
    }
    Ok(())
}
