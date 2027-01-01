use super::*;
use crate::retouch::registry::{stage_domains, DomainMask};
use crate::retouch::sync_prebake::{compute_region_stage_closure, ClosureCompleteness};

pub(super) fn compute_region_safe_stage_filter(
    view: View,
    cache: &Cache,
    strengths: &[f32; COUNT],
) -> Option<([bool; COUNT], ClosureCompleteness)> {
    let View::Region {
        x: ox,
        y: oy,
        width: w,
        height: h,
    } = view
    else {
        return None;
    };
    let features = cache.features.as_ref()?;
    let ix1 = ox.saturating_add(w);
    let iy1 = oy.saturating_add(h);

    let mut active_dom = DomainMask::NONE;
    let mut needed_seeds = Vec::new();
    for i in 0..COUNT {
        if strengths[i] == 0.0 {
            continue;
        }
        let overlaps = features
            .rois(i)
            .iter()
            .any(|r| r.rect[2] > ox && r.rect[0] < ix1 && r.rect[3] > oy && r.rect[1] < iy1);
        if overlaps {
            active_dom = active_dom.union(stage_domains(i));
            needed_seeds.push(i);
        }
    }
    if needed_seeds.is_empty() {
        return Some(([false; COUNT], ClosureCompleteness::Partial));
    }
    let closure = compute_region_stage_closure(&needed_seeds, strengths, Some(active_dom));
    Some((closure.stages_to_run, closure.completeness))
}

/// Inclusive nonzero mask support, represented as an exclusive-right/bottom rectangle.
#[cfg(test)]
pub(super) fn skin_support_bounds(mask: &[f32], width: u32, height: u32) -> Option<[u32; 4]> {
    let mut bounds = [width, height, 0, 0];
    for (index, &value) in mask.iter().enumerate() {
        if value <= 0. {
            continue;
        }
        let x = index as u32 % width;
        let y = index as u32 / width;
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x + 1),
            bounds[3].max(y + 1),
        ];
    }
    (bounds[2] > bounds[0] && bounds[3] > bounds[1]).then_some(bounds)
}
