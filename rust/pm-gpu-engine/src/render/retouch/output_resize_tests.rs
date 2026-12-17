use crate::passes::retouch_composite::{
    GpuRetouchOp, RetouchAtlasHostSlices, RetouchColorSpace, RetouchPatchDesc,
};
use crate::WgpuRenderEngine;
use anyhow::Result;

#[test]
#[ignore = "requires an explicitly selected GPU; verifies display-only staging with no model inference"]
fn gpu_output_resize_stages_only_final_extent() -> Result<()> {
    let engine = WgpuRenderEngine::new()?;
    eprintln!("display-only staging device={:?}", engine.backend_identity());
    let base: Vec<u8> = (0..257 * 193 * 4).map(|i| (i * 31) as u8).collect();
    let l3: Vec<u8> = (0..193 * 129 * 4).map(|i| (i * 17) as u8).collect();
    let delta = [0.01f32; 4 * 4 * 3];
    let ops = [GpuRetouchOp {
        atlas_key: 0x535447524553495a,
        desc: RetouchPatchDesc::standard([0, 0, 257, 193], [4, 4], 50.0),
        host_slices: Some(RetouchAtlasHostSlices {
            extent: [4, 4],
            delta_f32: &delta,
            mask_f32: None,
            mask_u8: None,
            body_mask_f32: None,
            wocan_mask_f32: None,
            multihead_f32: None,
            high_freq_f32: None,
            use_f32_delta: true,
        }),
    }];
    let expected = crate::staging_ring::bytes_for_extent(127, 91)?;
    for active in [false, true] {
        for live in [None, Some((l3.as_slice(), [193, 129], [17, 13], true))] {
            engine.inner.lock().unwrap().staging.trim();
            let bytes = engine.composite_retouch_sequence_rgba8_for_display(
                [257, 193],
                &base,
                if active { &ops } else { &[] },
                RetouchColorSpace::CanonicalSrgb,
                live,
                [17, 13, 193, 129],
                None,
                Some([127, 91]),
            )?;
            assert_eq!(bytes.len(), 127 * 91 * 4);
            let allocated = engine.inner.lock().unwrap().staging.allocated_bytes();
            eprintln!(
                "display-only staging active={active} L3={} allocation={allocated} expected={expected}",
                live.is_some()
            );
            assert_eq!(
                allocated, expected,
                "only one final-size staging slot may be allocated"
            );
        }
    }
    Ok(())
}
