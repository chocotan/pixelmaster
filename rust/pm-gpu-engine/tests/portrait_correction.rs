use pm_gpu_engine::{
    passes::portrait_beauty::{
        correction::*, moisture::SourcePrecision, resource_plan::MaskCoverage, BeautyDispatch,
        BeautyInputs,
    },
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    uniforms::beauty::BeautyParams,
    GpuContext,
};
#[path = "portrait_correction/support.rs"]
mod support;
use support::*;
#[path = "portrait_correction/validation.rs"]
mod validation;

fn key(w: u32, h: u32, case: u64) -> CorrectionKey {
    CorrectionKey {
        source_id: 1,
        source_revision: 1,
        mask_revision: case + 1,
        geometry_revision: case,
        repair_revision: case + 1,
        canvas: [w, h],
    }
}
fn controls(b: f32, d: f32) -> CorrectionParams {
    CorrectionParams {
        degrees: [b, d, 0., 0.],
    }
}
#[test]
fn typed_and_epoch_contracts() {
    let mut root = BeautyParams::default();
    root.repair[0] = 73.;
    root.repair[1] = 50.;
    assert_eq!(
        CorrectionParams::try_from(&root).unwrap().degrees,
        [73., 50., 0., 0.]
    );
    root.unify[0] = 1.;
    assert!(CorrectionParams::try_from(&root).is_err());
    for v in [f32::NAN, f32::INFINITY, 101., -101.] {
        assert!(controls(v, 0.).validate().is_err());
    }
    let k = key(127, 67, 0);
    for next in [
        CorrectionKey {
            source_revision: 2,
            ..k
        },
        CorrectionKey {
            mask_revision: 2,
            ..k
        },
        CorrectionKey {
            geometry_revision: 1,
            ..k
        },
        CorrectionKey {
            repair_revision: 2,
            ..k
        },
        CorrectionKey {
            canvas: [67, 127],
            ..k
        },
    ] {
        assert!(k.require_key(next).is_err());
    }
    assert!(CorrectionPlan::linear(0, 67, &controls(100., 0.), MaskCoverage::Present).is_err());
    assert!(CorrectionPlan::linear(20000, 67, &controls(100., 0.), MaskCoverage::Present).is_err());
    let empty = CorrectionPlan::byte(127, 67, &controls(100., 100.), MaskCoverage::Empty).unwrap();
    assert!(empty.allocation_keys().is_empty());
    assert_eq!(empty.temporary_bytes() + empty.uniform_bytes(), 0);
}
