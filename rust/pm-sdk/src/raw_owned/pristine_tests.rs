use super::*;

fn image() -> Arc<DecodedImage> {
    Arc::new(DecodedImage { width: 3, height: 1,
        pixels_f16: [0x3000u16,0x3400,0x3a00,0x3600, 0x3400,0x3000,0x3b00,0x3c00, 0x3800,0x3600,0x3400,0x3800]
            .into_iter().flat_map(u16::to_le_bytes).collect(),
        encoding: pm_render_contract::SourceEncoding::LinearSrgb,
        as_shot_wb: Some(pm_engine::raw::AsShotWb { kelvin: 6500., tint: 7. }),
        format: "RAW".into(), exif: Default::default(), optical: None })
}
fn read(reader: &SharedSourceReader) -> Result<Vec<u8>> {
    let mut reader = reader.lock().unwrap();
    let extent = reader.descriptor().extent;
    let mut pixels = vec![0; extent.pixels() as usize*16];
    reader.read_window(SourceWindow {origin:[0,0],extent},&mut pixels)?;
    Ok(pixels)
}
#[test]
fn original_and_nonidentity_dcp_use_the_exact_retained_allocation_through_reset_and_close() -> Result<()> {
    let base = image();
    let profile = pm_engine::dcp::DcpProfile {
        name: "nonidentity".into(), camera_model: String::new(), illuminant:[21,0],
        color_matrix:[None,None],forward_matrix:[None,None],hue_sat_map:[None,None],look_table:None,
        tone_curve:Some(vec![[0.,0.],[0.5,0.63],[1.,1.]]),baseline_exposure_offset:0.25,
        ..Default::default()
    };
    let profiled = Arc::new(profile.apply_to_decoded(&base,None,75.));
    assert_ne!(profiled.pixels_f16,base.pixels_f16,"DCP fixture must change real pixels");
    let mut state = State::default();
    for pristine in [base.clone(),profiled.clone()] {
        state.source_loaded(pristine.clone());
        let first = state.original_reader(pristine.clone(),(71,9))?;
        let expected = read(&first)?;
        let reset = state.original_reader(state.original.as_ref().unwrap().clone(),(71,10))?;
        assert_eq!(read(&reset)?,expected);
        assert!(Arc::ptr_eq(state.original.as_ref().unwrap(),&pristine));
        assert_eq!(state.budget.host.used_bytes(),pristine.pixels_f16.len() as u64);
        let values:Vec<f32> = expected.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
        let unprofiled=[0.125f32,0.25,0.75,0.375, 0.25,0.125,0.875,1., 0.5,0.375,0.25,0.5];
        if Arc::ptr_eq(&pristine,&base) { assert_eq!(values,unprofiled); }
        else { assert_ne!(values,unprofiled); }
        assert_eq!([values[3],values[7],values[11]],[0.375,1.,0.5]);
        state.close();
        assert!(state.original.is_none() && state.input.is_none() && state.accepted.is_none() && state.replay.is_empty());
        drop(first);
        assert_eq!(state.budget.host.used_bytes(),pristine.pixels_f16.len() as u64);
        assert_eq!(read(&reset)?,expected,"close invalidated retained original reader");
        drop(reset);
        assert_eq!(state.budget.host.used_bytes(),0);
    }
    Ok(())
}
#[test]
fn model_replacement_cannot_replace_pristine_photo_dcp_or_allocation_identity() -> Result<()> {
    let root=tempdir()?;
    let file=root.path().join("source.raw");
    fs::write(&file,b"source")?;
    let pin=FilePin::capture(&file)?;
    let source=image();
    let pins=Inputs {source:pin.clone(),weights:pin.clone(),runtime:pin.clone(),dcp:Some((pin.clone(),75)),
        decoded:Arc::as_ptr(&source) as usize,original:Arc::as_ptr(&source) as usize,raw_meta:"meta".into()};
    let replacement=root.path().join("model.onnx");
    fs::write(&replacement,b"new model")?;
    let mut model=pins.clone();
    model.weights=FilePin::capture(&replacement)?;
    model.runtime=model.weights.clone();
    assert!(pins.same_development(&model),"model change must reuse real old pristine");
    for field in 0..5 {
        let mut changed=model.clone();
        match field {
            0=>changed.source=changed.weights.clone(),
            1=>changed.dcp.as_mut().unwrap().1=100,
            2=>changed.decoded+=1,
            3=>changed.original+=1,
            4=>changed.raw_meta.push('x'),
            _=>unreachable!(),
        }
        assert!(!pins.same_development(&changed),"changed pristine field {field} was accepted");
    }
    let mut state=State::default();
    state.source_loaded(source.clone());
    let old=state.original_reader(source.clone(),(71,9))?;
    let new=image();
    state.source_loaded(new.clone());
    assert!(Arc::ptr_eq(state.original.as_ref().unwrap(),&new));
    assert!(!Arc::ptr_eq(state.original.as_ref().unwrap(),&source));
    let current=state.original_reader(new,(72,1))?;
    assert_eq!(state.budget.host.used_bytes(),48);
    state.close();
    drop(current);assert_eq!(state.budget.host.used_bytes(),24);
    drop(old);assert_eq!(state.budget.host.used_bytes(),0);
    Ok(())
}
