use super::*;
use crate::retouch::registry::{is_tiled_stage, stage_domains, DomainMask};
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
    let active_tiled_count = (0..COUNT)
        .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
        .count() as u32;
    let pad = HALO * active_tiled_count;
    let ix0 = ox.saturating_sub(pad);
    let iy0 = oy.saturating_sub(pad);
    let ix1 = ox.saturating_add(w).saturating_add(pad);
    let iy1 = oy.saturating_add(h).saturating_add(pad);

    let mut active_dom = DomainMask::NONE;
    let mut needed_seeds = Vec::new();
    for i in 0..COUNT {
        if strengths[i] == 0.0 {
            continue;
        }
        if is_tiled_stage(i) {
            active_dom = active_dom.union(stage_domains(i));
            needed_seeds.push(i);
        } else {
            let overlaps = features
                .rois(i)
                .iter()
                .any(|r| r.rect[2] > ix0 && r.rect[0] < ix1 && r.rect[3] > iy0 && r.rect[1] < iy1);
            if overlaps {
                active_dom = active_dom.union(stage_domains(i));
                needed_seeds.push(i);
            }
        }
    }
    if needed_seeds.is_empty() {
        return Some(([false; COUNT], ClosureCompleteness::Partial));
    }
    let closure = compute_region_stage_closure(&needed_seeds, strengths, Some(active_dom));
    Some((closure.stages_to_run, closure.completeness))
}

/// Shared `need_rect` + `future_halo` computation for tiled full-frame endpoints and `RequestCache`.
pub(in crate::retouch) fn compute_tiled_need_rect(
    view: View,
    exec_pos: usize,
    stage: usize,
    x: u32,
    y: u32,
    strengths: &[f32; COUNT],
    cache: &Cache,
    any_features: bool,
) -> (Option<[u32; 4]>, u32) {
    let future_halo = crate::retouch::future_tiled_halo(exec_pos, strengths);
    let mut need_rect = match view {
        View::Region {
            x: ox,
            y: oy,
            width: w,
            height: h,
        } => {
            let (cw, ch) = (cache.base.width, cache.base.height);
            Some([
                (ox - x).saturating_sub(future_halo),
                (oy - y).saturating_sub(future_halo),
                ((ox - x) + w + future_halo).min(cw),
                ((oy - y) + h + future_halo).min(ch),
            ])
        }
        _ => None,
    };
    if matches!(view, View::Preview | View::Comparison) {
        let feature_rects = if any_features {
            cache
                .features
                .as_ref()
                .map(|f| f.rects_for_strengths(strengths))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mask_slot = match STAGE_SPECS[stage].exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            _ => return (need_rect, future_halo),
        };
        if let Some(Pixels::Memory(mask)) = &cache.skin_masks[mask_slot] {
            let mut bounds = skin_support_bounds(mask, cache.base.width, cache.base.height);
            for rect in &feature_rects {
                bounds = Some(match bounds {
                    Some(b) => [
                        b[0].min(rect[0]),
                        b[1].min(rect[1]),
                        b[2].max(rect[2]),
                        b[3].max(rect[3]),
                    ],
                    None => *rect,
                });
            }
            need_rect = Some(
                bounds
                    .map(|b| {
                        [
                            b[0].saturating_sub(future_halo),
                            b[1].saturating_sub(future_halo),
                            (b[2] + future_halo).min(cache.base.width),
                            (b[3] + future_halo).min(cache.base.height),
                        ]
                    })
                    .unwrap_or([0; 4]),
            );
        }
    }
    (need_rect, future_halo)
}

/// Inclusive nonzero mask support, represented as an exclusive-right/bottom rectangle.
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
