use super::*;
use crate::{graph::node::NodeId, uniforms::{color::ColorSidecars, local::LocalControlRecord, RenderParams}, SourceEncoding};

#[test]
#[ignore = "real GPU; retained whole-frame texture owner must survive ROI and allocation failure"]
fn accepted_texture_owner_survives_private_roi() -> Result<()> {
    let engine = WgpuRenderEngine::new()?;
    // Interactive pools cap idle storage. This check needs a hard allocation limit.
    engine.inner.lock().unwrap().pool = crate::texture_pool::TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let (w, h) = (32, 24);
    let pixels = [half::f16::from_f32(0.18).to_le_bytes(), half::f16::from_f32(0.1).to_le_bytes(),
        half::f16::from_f32(0.08).to_le_bytes(), half::f16::ONE.to_le_bytes()].concat().repeat((w*h) as usize);
    engine.load_source(w, h, &pixels, SourceEncoding::LinearSrgb)?;
    let mut original_curves = crate::uniforms::local_color::identity_curves();
    for row in &mut original_curves { row[0] *= 0.9; }
    engine.set_local_curve_lut(&original_curves)?;
    let mut params = RenderParams { geometry: crate::uniforms::geometry::GeometryParams {
        full_size: [w,h], canvas_size: [w,h], ..Default::default()
    }, denoise: bytemuck::Zeroable::zeroed(), tone: Default::default(), color: Default::default(), ..Default::default() };
    params.tone.basic[0] = 0.25;
    let curves = ColorSidecars::default();
    let mut values = [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT]; values[0] = 0.15;
    let records = [LocalControlRecord { mask: 2, semantic: 0, values }];
    let local = crate::uniforms::local_color::LocalColorSidecars::default();
    engine.render_adjusted_rgba_with_local_color(&params, &curves, &records, &local)?;
    let accepted = engine.revision_snapshot()?.unwrap();
    assert!(accepted.sidecars.local_data_key.is_some());
    let owner = engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap();
    let budget = engine.inner.lock().unwrap().pool.allocated_bytes();
    engine.begin_private_file_cache()?;
    assert!(engine.begin_private_file_cache().is_err());
    assert_eq!(engine.inner.lock().unwrap().pool.allocated_bytes(), budget);
    let mut neutral = crate::uniforms::local_color::identity_curves();
    neutral[100][1] = 0.37;
    assert!(engine.set_local_curve_lut(&neutral).is_err());
    engine.set_local_curve_lut(&crate::uniforms::local_color::identity_curves())?;
    for roi in [[3,2,13,11], [16,10,12,10]] {
        params.geometry.tile_origin = [roi[0], roi[1]];
        engine.render_adjusted_roi_rgba_with_local_color(&params, &curves, &records, &local, Some(roi))?;
    }
    assert_eq!(engine.revision_snapshot()?.unwrap(), accepted);
    assert_ne!(engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap().1, owner.1);
    engine.end_private_file_cache()?;
    assert_eq!(engine.revision_snapshot()?.unwrap(), accepted);
    assert_eq!(engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap(), owner);
    assert!(engine.end_private_file_cache().is_err());
    engine.begin_private_file_cache()?;
    let pressure = {
        let mut inner = engine.inner.lock().unwrap();
        inner.pool.trim(true);
        let spare = crate::texture_pool::DEFAULT_TEXTURE_BUDGET - inner.pool.allocated_bytes();
        inner.pool.reserve_external(spare)?
    };
    params.geometry.tile_origin = [1,1];
    assert!(engine.render_adjusted_roi_rgba_with_local_color(&params, &curves, &records, &local, Some([1,1,9,7])).is_err());
    drop(pressure);
    engine.end_private_file_cache()?;
    assert_eq!(engine.revision_snapshot()?.unwrap(), accepted);
    assert_eq!(engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap(), owner);
    engine.begin_private_file_cache()?;
    engine.set_local_mask_bank(1,1,1,&[255])?;
    assert_ne!(engine.revision_snapshot()?.unwrap(), accepted);
    assert!(engine.end_private_file_cache().is_err());
    assert_ne!(engine.revision_snapshot()?.unwrap(), accepted);
    Ok(())
}
