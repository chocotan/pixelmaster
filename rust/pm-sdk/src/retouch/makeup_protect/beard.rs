//! Per-owner beard overlays for protected retouch groups and S3 smoothing.

use crate::masks::hlf::FaceHlfScope;
use crate::retouch::role_routing;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use pm_render_contract::semantics::ActiveFace;

pub(crate) fn beard_enabled(p: &AdjustParams) -> bool {
    p.retouch_beard_protect > 0.5
}

/// Only the face smoothing mask receives these exclusions. A missing parser
/// overlay or a role with no applicable owner leaves the published mask alone.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PortraitProtection {
    pub makeup: bool,
    pub face_hlf: FaceHlfScope,
    beard_slots: u64,
}

impl PortraitProtection {
    pub(crate) fn for_s3(analysis: &PhotoAnalysis, p: &AdjustParams, target: ActiveFace) -> Self {
        let mut state = Self {
            makeup: p.makeup_protect > 0.5,
            ..Self::default()
        };
        let policy = role_routing::policy_from_params(p);
        let filter_hlf = p.face_hl_smooth > 0. && policy.is_active();
        let guard_beard = beard_enabled(p)
            && (p.stereo_degrees() != [0.; 2]
                || [
                    p.face_hl_smooth,
                    p.face_moisturize,
                    p.skin_smooth,
                    p.blemish,
                    p.deoil,
                    p.retouch_neutral_gray,
                ]
                .into_iter()
                .any(|v| v > 0.));
        if !filter_hlf && !guard_beard {
            return state;
        }
        let roles = pm_ai::person_role::roles_for_analysis(analysis);
        if filter_hlf {
            state.face_hlf = FaceHlfScope::resolve(analysis, target, &policy, &roles);
        }
        if guard_beard {
            let active = target.index().map(|id| id as i32);
            state.beard_slots = beard_slots(analysis, |id| {
                role_routing::face_selected(&policy, &roles, active, id)
            });
        }
        state
    }

    pub(crate) fn beard_field(self, analysis: &PhotoAnalysis) -> Vec<u8> {
        beard_field(analysis, self.beard_slots)
    }
}

pub(in crate::retouch) fn beard_slots(
    analysis: &PhotoAnalysis,
    selected: impl Fn(i32) -> bool,
) -> u64 {
    const _: () = assert!(pm_render_contract::semantics::PERSON_SLOTS <= u64::BITS as usize);
    let Some(bank) = analysis.bank() else {
        return 0;
    };
    let mut slots = 0u64;
    for (slot, id) in analysis
        .slot_faces()
        .into_iter()
        .take(bank.slots())
        .enumerate()
    {
        if usize::try_from(id).is_ok_and(|idx| idx < analysis.context.faces.len())
            && analysis.fine_masks.beard(slot).is_some()
            && selected(id)
        {
            slots |= 1 << slot;
        }
    }
    slots
}

pub(in crate::retouch) fn beard_field(analysis: &PhotoAnalysis, mut slots: u64) -> Vec<u8> {
    if slots == 0 {
        return Vec::new();
    }
    let (w, h) = (
        analysis.proxy_width as usize,
        analysis.proxy_height as usize,
    );
    let mut proxy = vec![0u8; w * h];
    while slots != 0 {
        let slot = slots.trailing_zeros() as usize;
        slots &= slots - 1;
        let Some((rect, data)) = analysis.fine_masks.beard(slot) else {
            continue;
        };
        let [l, t, r, b] = rect.map(|v| v as usize);
        if r <= l || b <= t || r > w || b > h || data.len() != (r - l) * (b - t) {
            continue;
        }
        for (dy, row) in data.chunks_exact(r - l).enumerate() {
            let start = (t + dy) * w + l;
            for (m, &v) in proxy[start..start + row.len()].iter_mut().zip(row) {
                *m = (*m).max(v);
            }
        }
    }
    proxy
}
