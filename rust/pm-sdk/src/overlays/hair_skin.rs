//! Hair color preparation and dye, followed by the skin tone eyedropper pass.

use super::hair_color_mask::{self, Rect, OVERLAP_THRESHOLD};
use super::palettes::{rgb_to_luma_rec601, HAIR_COLOR_TARGETS};
use super::semantic_cache::{
    plane_bilinear_coords, sample_planes_at, sample_planes_masked_at, CachedSemanticBounds,
    CroppedPlane, FrameViewport, SlotSelection,
};
use super::{hair_color, hair_color_catalog::HAIR_V3};
use crate::masks::{sample_bank_bilinear, semantic_bank};
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::{FineSemantic, LocalToneSemantic};
use pm_engine::AdjustParams;
use rayon::prelude::*;
use std::sync::Arc;

const SKIN_PICKER_ROI_HALF: isize = 32;
const SKIN_PICKER_MIN_MASK: f32 = 0.30;
const SKIN_PICKER_MIN_PIXELS: usize = 16;

use pm_render_contract::semantics::Bank;

use super::hair_color_mask::SoftMask;
use anyhow::{ensure, Context, Result};

#[derive(Default)]
pub(super) struct HairPlan {
    layers: Vec<(usize, SoftMask)>,
    mono: bool,
    detail: Vec<f32>,
}

fn combine(instance: u8, hp: u8) -> u8 {
    (f64::from(instance) * f64::from(hp) * f64::from(1.0f32 / 255.)).round_ties_even() as u8
}

/// One-based tint target used by saved V1/V2 recipes. The current catalog
/// develops its own looks and does not share the legacy swatch keys.
pub fn legacy_hair_color_key(params: &AdjustParams) -> Option<u8> {
    const V2_TARGETS: [u8; 13] = [13, 8, 6, 1, 4, 7, 2, 12, 11, 3, 5, 10, 9];
    if !super::valid_hair_color(params) || params.hair_color_preset == 0. {
        return None;
    }
    let key = params.hair_color_preset as u8;
    match params.hair_color_catalog {
        1 => Some(key),
        2 => Some(V2_TARGETS[usize::from(key) - 1]),
        _ => None,
    }
}

fn neighbors(i: usize, w: usize, n: usize) -> impl Iterator<Item = usize> {
    [
        i.wrapping_sub(w),
        i + w,
        if i % w != 0 { i - 1 } else { n },
        if i % w != w - 1 { i + 1 } else { n },
    ]
    .into_iter()
    .filter(move |&j| j < n)
}

// When the body parser uses the full frame, a separate foreground head
// without facial landmarks may end up in the only matched slot. Require
// two distinct high-confidence cores before partitioning the soft support.
fn exclude_unmatched_crown(mask: &mut [u8], analysis: &PhotoAnalysis) {
    let ([face], [pose]) = (
        analysis.context.faces.as_slice(),
        analysis.context.poses.as_slice(),
    ) else {
        return;
    };
    if pose.face_index != Some(0) {
        return;
    }
    let w = analysis.proxy_width as usize;
    let sx = analysis.proxy_width as f32 / analysis.source_width as f32;
    let sy = analysis.proxy_height as f32 / analysis.source_height as f32;
    let [x0, y0, x1, y1] = face.bbox;
    let top = ((pose.bbox[1] * sy) as usize).min(analysis.proxy_height as usize);
    let left = (x0 * sx) as usize;
    let right = (x1 * sx) as usize;
    let middle = ((y0 + y1) * 0.5 * sy) as usize;
    let above = |i: usize| i / w < top && !(left..right).contains(&(i % w));
    let crown = |i: usize| (top..middle).contains(&(i / w)) && (left..right).contains(&(i % w));
    // Core threshold is for finding separate owners only, never a cutoff
    // on the opacity passed on to the color processor.
    const CORE: u8 = 230;
    const MATCHED: u8 = 1;
    const OTHER: u8 = 2;
    const UNCLAIMED: u8 = 3;
    let outside = mask[..top * w]
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v >= CORE && above(i))
        .count();
    if outside == 0 {
        return;
    }
    let anchor = mask
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v >= CORE && crown(i))
        .count();
    if anchor == 0 || outside < anchor {
        return;
    }
    let mut labels = vec![0u8; mask.len()];
    let mut cores = Vec::new();
    let mut frontier = std::collections::VecDeque::new();
    for seed in 0..mask.len() {
        if mask[seed] < CORE || labels[seed] != 0 {
            continue;
        }
        cores.clear();
        cores.push(seed);
        labels[seed] = UNCLAIMED;
        let mut other = 0;
        let mut matched = 0;
        let mut k = 0;
        while let Some(&i) = cores.get(k) {
            k += 1;
            other += usize::from(above(i));
            matched += usize::from(crown(i));
            for j in neighbors(i, w, mask.len()) {
                if labels[j] == 0 && mask[j] >= CORE {
                    labels[j] = UNCLAIMED;
                    cores.push(j);
                }
            }
        }
        let label = if other * 2 > cores.len() && other >= anchor {
            OTHER
        } else if matched * 2 > cores.len() {
            MATCHED
        } else {
            continue;
        };
        for &i in &cores {
            labels[i] = label;
            frontier.push_back(i);
        }
    }
    if ![MATCHED, OTHER]
        .into_iter()
        .all(|label| frontier.iter().any(|&i| labels[i] == label))
    {
        return;
    }
    // Grow both seeds simultaneously along connected hair. Disjoint ends
    // and weak flyaways retain their original soft values by default.
    while let Some(i) = frontier.pop_front() {
        for j in neighbors(i, w, mask.len()) {
            if matches!(labels[j], 0 | UNCLAIMED) && mask[j] != 0 {
                labels[j] = labels[i];
                frontier.push_back(j);
            }
        }
    }
    for (m, owner) in mask.iter_mut().zip(labels) {
        if owner == OTHER {
            *m = 0;
        }
    }
}

fn confirmed_clothing(
    analysis: &PhotoAnalysis,
    fine: &pm_ai::body_parser::FineMasks,
    i: usize,
) -> u8 {
    let w = analysis.proxy_width as usize;
    let x = (i % w) as u32;
    let y = (i / w) as u32;
    let hat = analysis
        .hat_mask
        .as_ref()
        .and_then(|p| p.get(i))
        .copied()
        .unwrap_or(0);
    fine.sample(x, y, FineSemantic::UpperCloth)
        .max(fine.sample(x, y, FineSemantic::LowerCloth))
        .max(hat)
}

// Warm side light can turn a continuous lock into a Clothes component in
// the body parser. Only recover a hair-dominated component at the silhouette.
// A garment island inside the head can be a clip, even with high Hair.
fn resolve_hair_clothing_overlap(
    candidate: &mut [u8],
    clothing: &mut [u8],
    bank: Bank<'_>,
    slot: usize,
    fine: &pm_ai::body_parser::FineMasks,
    analysis: &PhotoAnalysis,
) {
    let w = analysis.proxy_width as usize;
    let hair = LocalToneSemantic::Hair as usize;
    let person = LocalToneSemantic::WholePerson as usize;
    let mut visited = vec![false; candidate.len()];
    let mut component = Vec::new();
    for seed in crate::masks::slot_pixels(bank, w, slot) {
        if candidate[seed] == 0
            || clothing[seed] <= OVERLAP_THRESHOLD
            || visited[seed]
            || bank.slot(seed, slot)[hair] <= clothing[seed]
        {
            continue;
        }
        component.clear();
        component.push(seed);
        visited[seed] = true;
        let mut hits = 0;
        let mut silhouette = false;
        let mut cursor = 0;
        while let Some(&i) = component.get(cursor) {
            cursor += 1;
            hits += usize::from(bank.slot(i, slot)[hair] > clothing[i]);
            silhouette |= bank.background(i) > OVERLAP_THRESHOLD;
            for j in neighbors(i, w, clothing.len()) {
                if !visited[j] && clothing[j] > OVERLAP_THRESHOLD {
                    visited[j] = true;
                    component.push(j);
                }
            }
        }
        if !silhouette || hits * 2 <= component.len() {
            continue;
        }
        for &i in &component {
            let p = bank.slot(i, slot);
            let h = combine(p[person], p[hair]);
            if candidate[i] == 0 || h <= clothing[i] {
                continue;
            }
            let confirmed = confirmed_clothing(analysis, fine, i);
            // Reassign only excess coverage above 255. Do not borrow from
            // the independent hat or upper/lower garment classifications.
            let overlap = clothing[i].saturating_sub(confirmed.max(255 - h));
            clothing[i] -= overlap;
            candidate[i] = h.min(candidate[i].saturating_add(overlap));
        }
    }
}

// Keep the full owner grid until the background comparison has completed. The
// parser clamps Hair to WholePerson, but does not multiply the probabilities.
fn build_plan(
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    bg: Option<&super::ModifyPlane>,
    rgb: &[[u8; 3]],
) -> Result<HairPlan> {
    let (w, h) = (
        analysis.proxy_width as usize,
        analysis.proxy_height as usize,
    );
    let n = w.checked_mul(h).context("hair grid overflow")?;
    ensure!(n > 0 && rgb.len() == n, "stale hair source grid");
    let faces = !analysis.context.faces.is_empty();
    let hair = LocalToneSemantic::Hair as usize;
    let person = LocalToneSemantic::WholePerson as usize;
    let people = table.slot_mask[person];
    let slots = table.slot_mask[hair];
    let owners = analysis.slot_faces();
    let mut hp = vec![0u8; n];
    for slot in 0..bank.slots() {
        if slots & (1u64 << slot) != 0 {
            for i in crate::masks::slot_pixels(bank, w, slot) {
                hp[i] = hp[i].max(bank.slot(i, slot)[hair]);
            }
        }
    }
    let plane = |slot: usize, channel: usize| {
        let mut bytes = vec![0; n];
        for i in crate::masks::slot_pixels(bank, w, slot) {
            bytes[i] = bank.slot(i, slot)[channel];
        }
        bytes
    };
    let mut plan = HairPlan {
        detail: hair_color_mask::clarity_guide(rgb, w),
        ..Default::default()
    };
    if !faces {
        let candidates = (0..bank.slots())
            .filter(|&s| (people | slots) & (1u64 << s) != 0)
            .filter_map(|s| {
                let channel = if people & (1u64 << s) != 0 {
                    person
                } else {
                    hair
                };
                let candidate = plane(s, channel);
                // The frame-wide parser still publishes probabilities when no
                // person was detected. Require the parser's foreground evidence
                // before treating that anonymous plane as a person instance.
                let owner = analysis.person_count > 0
                    || !analysis.context.poses.is_empty()
                    || channel == hair
                    || candidate.iter().any(|&p| p >= 128);
                owner.then_some((s, candidate))
            });
        if let Some((slot, mut selected)) = hair_color_mask::select_no_face(&hp, candidates) {
            if people & (1u64 << slot) != 0 {
                for (m, v) in selected.iter_mut().zip(hp) {
                    // RenderSingleNoFace truncates the f32 product. Only the
                    // face-associated branch rounds to the nearest byte.
                    *m = (f32::from(*m) * (f32::from(v) / 255.)) as u8;
                }
            }
            let frame = Rect { x: 0, y: 0, w, h };
            if let Some(layer) = hair_color_mask::prepare(rgb, frame, selected, false) {
                plan.layers.push((slot, layer));
            }
        }
        return Ok(plan);
    }
    let aligned = bg.map(|p| super::align_bg_to_hp(p, [w, h])).transpose()?;
    ensure!(
        aligned.as_ref().is_none_or(|b| b.len() == n),
        "hair background grid mismatch"
    );
    let Some(crop) = hair_color_mask::outer(&hp, w) else {
        return Ok(plan);
    };
    let guide: Vec<_> = crop.indices(w).map(|i| rgb[i]).collect();
    for slot in 0..bank.slots() {
        let bit = 1u64 << slot;
        if slots & bit == 0
            || owners[slot] < 0
            || owners[slot] as usize >= analysis.context.faces.len()
        {
            continue;
        }
        // Legacy hair-only slots are already owner masks. No separate allNoFace
        // plane is published by this bank; never substitute unrelated semantics.
        let mut candidate = plane(slot, hair);
        let independent = analysis.fine_masks.body_hair_owner(slot);
        let mut clothing = plane(slot, LocalToneSemantic::Clothes as usize);
        if people & bit != 0 {
            for i in crate::masks::slot_pixels(bank, w, slot) {
                candidate[i] = combine(bank.slot(i, slot)[person], candidate[i]);
                if candidate[i] == 0 {
                    continue;
                }
                if let Some(fine) = independent {
                    let x = (i % w) as u32;
                    let y = (i / w) as u32;
                    let [l, t, r, b] = fine.rect;
                    if (l..r).contains(&x) && (t..b).contains(&y) {
                        let owner = fine.sample(x, y, FineSemantic::BodyHairOwner);
                        candidate[i] = candidate[i].min(owner);
                    }
                }
            }
        }
        if let Some(fine) = independent {
            resolve_hair_clothing_overlap(
                &mut candidate,
                &mut clothing,
                bank,
                slot,
                fine,
                analysis,
            );
            exclude_unmatched_crown(&mut candidate, analysis);
        }
        if aligned
            .as_deref()
            .is_some_and(|b| hair_color_mask::skip_background(&candidate, (w, h), (b, w, h)))
        {
            continue;
        }
        let mask = crop.indices(w).map(|i| candidate[i]).collect();
        if let Some(mut layer) = hair_color_mask::prepare(&guide, crop, mask, true) {
            // Restore foreground occluders after the RGB-guided filter. It can
            // otherwise spread dye onto a dark iris, fingers or a hair clip.
            for (i, m) in layer.rect.indices(w).zip(&mut layer.bytes) {
                if *m != 0 {
                    let p = bank.slot(i, slot);
                    // Only the new coverage introduced by edge refinement
                    // needs owner support. The input already contains it once.
                    if people & bit != 0 && *m > candidate[i] {
                        *m = candidate[i] + combine(p[person], *m - candidate[i]);
                    }
                    // The face crop can promote Clothes across independently
                    // confirmed shoulder hair. Do not introduce a cut on the
                    // last row of that crop.
                    let mut cloth = clothing[i];
                    if let Some(fine) = independent.filter(|_| cloth > 255 - candidate[i]) {
                        cloth = cloth
                            .min((255 - candidate[i]).max(confirmed_clothing(analysis, fine, i)));
                    }
                    let protect = p[LocalToneSemantic::AllFace as usize]
                        .max(p[LocalToneSemantic::AllSkin as usize])
                        .max(cloth);
                    *m = m.saturating_sub(protect);
                }
            }
            plan.layers.push((slot, layer));
        }
    }
    plan.mono = !plan.layers.is_empty() && hair_color_mask::monochrome(&guide, crop.w);
    Ok(plan)
}

fn session_plan(
    session: &crate::Session,
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
) -> Result<Arc<HairPlan>> {
    // Editor publication replaces this cache. Each immutable analysis install
    // binds source, owner order and masks. Mapping and selection happen at draw.
    let state = &session.doc.hair;
    let install = session.doc.analysis_install_id;
    let mut cache = state.plan.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((id, plan)) = cache.as_ref() {
        if *id == install {
            return Ok(plan.clone());
        }
    }
    let bg = if !analysis.context.faces.is_empty() && state.enabled() {
        state.background(session.gingiva_snapshot()?.install())?
    } else {
        None
    };
    let decoded = session
        .doc
        .decoded
        .as_deref()
        .context("hair requires installed source")?;
    ensure!(
        (decoded.width, decoded.height) == (analysis.source_width, analysis.source_height),
        "stale hair analysis size"
    );
    // The decoded source is common to partial renders; a tile cannot supply a full guide.
    let proxy = pm_ai::analyzer::analysis_proxy(decoded)?;
    ensure!(
        proxy.dimensions() == (analysis.proxy_width, analysis.proxy_height),
        "stale hair proxy dimensions"
    );
    let plan = Arc::new(build_plan(
        bank,
        analysis,
        table,
        bg,
        proxy.as_raw().as_chunks::<3>().0,
    )?);
    *cache = Some((install, plan.clone()));
    Ok(plan)
}

pub(super) fn apply_hair_color(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
    session: Option<&crate::Session>,
) -> Result<()> {
    let (pw, ph) = (viewport.pw, viewport.ph);
    let stride = viewport.row_bytes() / 4;
    let plan = if let Some(session) = session {
        session_plan(session, bank, analysis, table)?
    } else {
        // Stateless compatibility entry point has only the caller's pre-dye pixels.
        let mut guide = vec![[0u8; 3]; pw * ph];
        for (y, row) in rgba.chunks_exact(viewport.row_bytes()).enumerate() {
            let map = viewport.mapper.row_mapper(viewport.pixel_v(y));
            for (x, px) in row.chunks_exact(4).enumerate() {
                if let Some((u, v)) = map.map_u(viewport.pixel_u(x)) {
                    let i = ((v * ph as f32) as usize).min(ph - 1) * pw
                        + ((u * pw as f32) as usize).min(pw - 1);
                    guide[i].copy_from_slice(&px[..3]);
                }
            }
        }
        Arc::new(build_plan(bank, analysis, table, None, &guide)?)
    };
    let layers: Vec<_> = plan
        .layers
        .iter()
        .filter_map(|(slot, layer)| {
            (selection == SlotSelection::All || selection == SlotSelection::Selected(*slot))
                .then_some(layer)
        })
        .collect();
    if layers.is_empty() {
        return Ok(());
    }
    let id = params.hair_color_preset as usize;
    let look = (params.hair_color_catalog == 3)
        .then(|| hair_color::compile(&HAIR_V3[id - 1]))
        .transpose()?;
    let legacy = legacy_hair_color_key(params).map(|key| {
        let target = HAIR_COLOR_TARGETS[usize::from(key) - 1];
        let [r, g, b] = target.rgb;
        (target, rgb_to_luma_rec601(r, g, b).max(0.06))
    });
    let degree = f64::from(params.hair_color_amount / 100.);
    let faces = !analysis.context.faces.is_empty();
    rgba.par_chunks_exact_mut(stride * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let map = viewport.mapper.row_mapper(viewport.pixel_v(y));
            for (x, dst) in row.chunks_exact_mut(4).enumerate() {
                let Some((u, v)) = map.map_u(viewport.pixel_u(x)) else {
                    continue;
                };
                let (x0, y0, x1, y1, tx, ty) = plane_bilinear_coords(pw, ph, u, v);
                let mut support = 0u8;
                let mut px = [dst[0], dst[1], dst[2]];
                let mut painted = false;
                for layer in &layers {
                    let rect = layer.rect;
                    let sample = |x: usize, y: usize| {
                        let (i, j) = (x.wrapping_sub(rect.x), y.wrapping_sub(rect.y));
                        if i < rect.w && j < rect.h {
                            f32::from(layer.bytes[j * rect.w + i])
                        } else {
                            0.
                        }
                    };
                    let at = |j| sample(x0, j) * (1. - tx) + sample(x1, j) * tx;
                    let soft = (at(y0) * (1. - ty) + at(y1) * ty).round_ties_even() as u8;
                    if soft == 0 {
                        continue;
                    }
                    if faces {
                        support = support.saturating_add(soft);
                    }
                    let amount = (f64::from(soft) * degree).round_ties_even() as u8;
                    if amount == 0 {
                        continue;
                    }
                    painted = true;
                    let src = px.map(|v| v as f32 / 255.);
                    if let Some(look) = &look {
                        let row_detail = |y: usize| {
                            plan.detail[y * pw + x0] * (1. - tx) + plan.detail[y * pw + x1] * tx
                        };
                        let detail = row_detail(y0) * (1. - ty) + row_detail(y1) * ty;
                        let basic = hair_color::prepare_basic(look, src, detail);
                        px = hair_color::apply_local(look, src, basic, amount)
                            .map(|v| (v * 255.).round() as u8);
                        continue;
                    }
                    let (target, target_luma) = legacy.expect("legacy tint");
                    let weight = amount as f32 / 255.;
                    let luma = rgb_to_luma_rec601(src[0], src[1], src[2]);
                    let desired = (luma * (1. + (target.luma_bias - 1.) * 0.45)).clamp(0.02, 0.88);
                    let ratio = (desired / target_luma).clamp(0.18, 1.55);
                    for c in 0..3 {
                        let dye = (target.rgb[c] * ratio).clamp(0., 1.);
                        px[c] = ((src[c] * (1. - weight) + dye * weight) * 255. + 0.5) as u8;
                    }
                }
                if (faces && support == 0) || (!plan.mono && !painted) {
                    continue;
                }
                if plan.mono {
                    px = [hair_color_mask::monochrome_gray(px); 3];
                }
                dst[..3].copy_from_slice(&px);
            }
        });
    Ok(())
}

#[derive(Clone, Copy)]
struct SkinPassConfig {
    slots: u64,
    bounds: (usize, usize, usize, usize),
    target_luma: f32,
    target_cb: f32,
    target_cr: f32,
}

pub(super) fn apply_skin_overlay(
    rgba: &mut [u8],
    bank: pm_render_contract::semantics::Bank<'_>,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
    let picker_amt = (params.skin_picker_amount / 100.0).clamp(0.0, 1.0);
    let skin_cfg = if picker_amt > 1e-3 {
        let sem_face = LocalToneSemantic::FaceSkin as usize;
        let sem_body = LocalToneSemantic::BodySkin as usize;
        let sem_neck = LocalToneSemantic::NeckSkin as usize;
        let (skin_slots, skin_bounds) =
            table.slots_and_bounds(&[sem_face, sem_body, sem_neck], selection);
        skin_bounds.and_then(|[u0, v0, u1, v1]| {
            let bounds = viewport.project_source_box_to_frame(u0, v0, u1, v1);
            (bounds.0 < bounds.1 && bounds.2 < bounds.3).then(|| {
                let tr = (params.skin_picker_r / 255.0).clamp(0.05, 0.98);
                let tg = (params.skin_picker_g / 255.0).clamp(0.05, 0.98);
                let tb = (params.skin_picker_b / 255.0).clamp(0.05, 0.98);
                let target_luma = rgb_to_luma_rec601(tr, tg, tb).max(0.08);
                SkinPassConfig {
                    slots: skin_slots,
                    bounds,
                    target_luma,
                    target_cb: tb - target_luma,
                    target_cr: tr - target_luma,
                }
            })
        })
    } else {
        None
    };

    let Some(cfg) = skin_cfg else { return };
    let skin_planes: Vec<Arc<CroppedPlane>> = {
        let mut v = Vec::with_capacity(12);
        for &sem in &[
            LocalToneSemantic::FaceSkin as usize,
            LocalToneSemantic::BodySkin as usize,
            LocalToneSemantic::NeckSkin as usize,
        ] {
            let sm = table.slot_mask[sem] & cfg.slots;
            if sm != 0 {
                v.extend(table.collect_picker_planes(bank, sem, sm));
            }
        }
        v
    };

    // Large groups can have up to 150 planes. Sample their cropped planes directly.
    let skin_pair = skin_cfg
        .filter(|_| skin_planes.len() <= u16::BITS as usize)
        .map(|cfg| table.skin_union_and_tiles(bank, cfg.slots));
    let skin_masks = skin_pair.as_deref().map(|p| p.0.as_slice());
    let skin_tiles = skin_pair.as_deref().map(|p| p.1.as_slice());
    let (rx0, rx1, uy0, uy1) = cfg.bounds;

    let row_bytes = viewport.row_bytes();
    let pw = viewport.pw;
    let ph = viewport.ph;
    let pw_f = pw as f32;
    let pw_max = (pw - 1) as f32;
    let ph_f = ph as f32;
    let ph_max = (ph - 1) as f32;
    const SPAN_W: usize = 32;
    const STRIP_ROWS: usize = 8;

    rgba[uy0 * row_bytes..uy1 * row_bytes]
        .par_chunks_mut(row_bytes * STRIP_ROWS)
        .enumerate()
        .for_each(|(strip_idx, strip)| {
            let strip_y0 = uy0 + strip_idx * STRIP_ROWS;
            for (dy, row) in strip.chunks_exact_mut(row_bytes).enumerate() {
                let y = strip_y0 + dy;
                let v_out = viewport.pixel_v(y);
                let row_map = viewport.mapper.row_mapper(v_out);
                let zero_v_coords = row_map.zero_disp_v().map(|sv| {
                    let fy = (sv * ph_f - 0.5).clamp(0.0, ph_max);
                    let y0 = fy.floor() as usize;
                    let y1 = (y0 + 1).min(ph - 1);
                    (y0, y1, fy - y0 as f32)
                });
                let apply_skin = |row: &mut [u8],
                                  x: usize,
                                  px0: usize,
                                  py0: usize,
                                  px1: usize,
                                  py1: usize,
                                  tx: f32,
                                  ty: f32| {
                    let s = cfg;
                    let m = if let Some(u_mask) = skin_masks {
                        let r0 = py0 * pw;
                        let r1 = py1 * pw;
                        let bits = u_mask[r0 + px0]
                            | u_mask[r0 + px1]
                            | u_mask[r1 + px0]
                            | u_mask[r1 + px1];
                        if bits == 0 {
                            return;
                        }
                        sample_planes_masked_at(&skin_planes, bits, px0, py0, px1, py1, tx, ty)
                    } else {
                        sample_planes_at(&skin_planes, px0, py0, px1, py1, tx, ty)
                    };
                    if m > 0.01 {
                        let idx = x * 4;
                        let sr = row[idx] as f32 / 255.0;
                        let sg = row[idx + 1] as f32 / 255.0;
                        let sb = row[idx + 2] as f32 / 255.0;
                        let sl = rgb_to_luma_rec601(sr, sg, sb);
                        let w = (m * picker_amt * 0.72).clamp(0.0, 0.85);
                        let out_l = sl + (s.target_luma - sl) * (w * 0.35);
                        let cur_cr = sr - sl;
                        let cur_cb = sb - sl;
                        let new_cr = cur_cr + (s.target_cr - cur_cr) * w;
                        let new_cb = cur_cb + (s.target_cb - cur_cb) * w;
                        let nr = (out_l + new_cr).clamp(0.0, 1.0);
                        let nb = (out_l + new_cb).clamp(0.0, 1.0);
                        let ng = ((out_l - 0.299 * nr - 0.114 * nb) / 0.587).clamp(0.0, 1.0);
                        row[idx] = (nr * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        row[idx + 1] = (ng * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        row[idx + 2] = (nb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                };
                let mut x0 = rx0;
                while x0 < rx1 {
                    let x1 = (x0 + SPAN_W).min(rx1);
                    let (do_skin, zero_disp) = match row_map
                        .span_source_bounds(viewport.pixel_u(x0), viewport.pixel_u(x1 - 1))
                    {
                        Some(None) => {
                            x0 = x1;
                            continue;
                        }
                        Some(Some(([u_min, v_min, u_max, v_max], zd))) => {
                            let ds = skin_tiles.is_none_or(|t| {
                                table.tile_any_nonzero(t, u_min, v_min, u_max, v_max)
                            });
                            (ds, zd)
                        }
                        None => (true, false),
                    };
                    if !do_skin {
                        x0 = x1;
                        continue;
                    }
                    if zero_disp {
                        if let Some((py0, py1, ty)) = zero_v_coords {
                            for x in x0..x1 {
                                let Some(u) = row_map.zero_disp_u(viewport.pixel_u(x)) else {
                                    continue;
                                };
                                let fx = (u * pw_f - 0.5).clamp(0.0, pw_max);
                                let px0 = fx.floor() as usize;
                                let px1 = (px0 + 1).min(pw - 1);
                                let tx = fx - px0 as f32;
                                apply_skin(row, x, px0, py0, px1, py1, tx, ty);
                            }
                        }
                    } else {
                        for x in x0..x1 {
                            let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                                continue;
                            };
                            let (px0, py0, px1, py1, tx, ty) = plane_bilinear_coords(pw, ph, u, v);
                            apply_skin(row, x, px0, py0, px1, py1, tx, ty);
                        }
                    }
                    x0 = x1;
                }
            }
        });
}

/// `#37c` Exact 64×64 ROI `>0.3` nonzero skin-mask color sampler.
/// Samples the median/trimmed-mean RGB strictly over pixels inside the 64×64 patch around `(norm_x, norm_y)`
/// where `FaceSkin | BodySkin | NeckSkin > 0.3`. Returns `None` if fewer than 16 skin pixels exist in the ROI.
pub fn sample_skin_color_64_roi(
    rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    norm_x: f32,
    norm_y: f32,
    analysis: &PhotoAnalysis,
) -> Option<[u8; 3]> {
    let bank = semantic_bank(analysis)?;
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return None;
    }
    let cx = (norm_x.clamp(0.0, 1.0) * fw as f32).round() as isize;
    let cy = (norm_y.clamp(0.0, 1.0) * fh as f32).round() as isize;
    let x0 = (cx - SKIN_PICKER_ROI_HALF).max(0) as usize;
    let x1 = (cx + SKIN_PICKER_ROI_HALF).min(fw as isize) as usize;
    let y0 = (cy - SKIN_PICKER_ROI_HALF).max(0) as usize;
    let y1 = (cy + SKIN_PICKER_ROI_HALF).min(fh as isize) as usize;

    let sem_face = LocalToneSemantic::FaceSkin as usize;
    let sem_body = LocalToneSemantic::BodySkin as usize;
    let sem_neck = LocalToneSemantic::NeckSkin as usize;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut weight_sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) / fh as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / fw as f32;
            let m = sample_bank_bilinear(bank, pw, ph, u, v, sem_face, None)
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_body, None))
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_neck, None));
            if m <= SKIN_PICKER_MIN_MASK {
                continue;
            }
            let idx = (y * fw + x) * 4;
            let w = m as f64;
            sum_r += rgba[idx] as f64 * w;
            sum_g += rgba[idx + 1] as f64 * w;
            sum_b += rgba[idx + 2] as f64 * w;
            weight_sum += w;
            count += 1;
        }
    }
    if count < SKIN_PICKER_MIN_PIXELS || weight_sum <= 1e-6 {
        return None;
    }
    Some([
        (sum_r / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_g / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_b / weight_sum).round().clamp(0.0, 255.0) as u8,
    ])
}
