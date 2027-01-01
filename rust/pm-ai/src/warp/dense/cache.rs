//! Analysis-keyed LRU caches for intermediate face dense warp fields and body inverse grids.

use super::execute;
use super::{DenseWarpField, MAX_FIELD_EDGE};
use crate::analyzer::PhotoAnalysis;
use crate::warp::body_shaping_program::{BodySupportReport, PreparedBodyProgram};
use crate::warp::LiquifyParams;
use anyhow::{ensure, Result};
use pm_cache::SmallLru;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

const CACHE_CAPACITY: usize = 4;

#[derive(Clone, PartialEq, Eq)]
struct FaceDenseCacheKey {
    analysis_id: [u64; 2],
    sw: u32,
    sh: u32,
    max_edge: u32,
    active_face: Option<usize>,
    face_sig_bits: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq)]
struct BodyGridCacheKey {
    analysis_id: [u64; 2],
    sw: u32,
    sh: u32,
    max_edge: u32,
    active_face: Option<usize>,
    body_sig_bits: [u32; 24],
}

pub(super) struct CachedBodyGrid {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) is_identity: bool,
    /// Pre-evaluated `body.inverse_pixel_center([px, py])` for every `(x, y)` cell when non-identity.
    pub(super) sources: Vec<[f32; 2]>,
    pub(super) report: BodySupportReport,
}

fn lru_get<K: PartialEq, V: Clone>(cache: &Mutex<SmallLru<K, V>>, key: &K) -> Option<V> {
    cache
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(key)
        .cloned()
}

fn lru_insert_or_existing<K: PartialEq, V: Clone>(
    cache: &Mutex<SmallLru<K, V>>,
    key: K,
    value: V,
) -> V {
    let (result, evicted, unused) = {
        let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(existing) = guard.get(&key).cloned() {
            (existing, None, Some(value))
        } else {
            let evicted = guard.insert(key, value.clone());
            (value, evicted, None)
        }
    };
    drop(evicted);
    drop(unused);
    result
}

pub(super) fn build_face_only_dense_cached(
    analysis: &PhotoAnalysis,
    analysis_id: [u64; 2],
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Arc<(DenseWarpField, [f32; 4])> {
    if !(liquify.contour_active() || liquify.organ_active()) {
        return Arc::new((
            DenseWarpField::identity(analysis.source_width, analysis.source_height),
            [1.0, 1.0, 0.0, 0.0],
        ));
    }
    let key = FaceDenseCacheKey {
        analysis_id,
        sw: analysis.source_width,
        sh: analysis.source_height,
        max_edge,
        active_face,
        face_sig_bits: liquify.face_sig_bits(),
    };
    static FACE_CACHE: OnceLock<
        Mutex<SmallLru<FaceDenseCacheKey, Arc<(DenseWarpField, [f32; 4])>>>,
    > = OnceLock::new();
    let cache = FACE_CACHE.get_or_init(|| Mutex::new(SmallLru::new(CACHE_CAPACITY)));
    if let Some(hit) = lru_get(cache, &key) {
        return hit;
    }
    let built = Arc::new(execute::build_face_only_dense_with_bounds(
        analysis,
        liquify,
        active_face,
        max_edge,
    ));
    lru_insert_or_existing(cache, key, built)
}

pub(super) fn build_body_grid_cached(
    analysis: &PhotoAnalysis,
    analysis_id: [u64; 2],
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<Arc<CachedBodyGrid>> {
    let key = BodyGridCacheKey {
        analysis_id,
        sw: analysis.source_width,
        sh: analysis.source_height,
        max_edge,
        active_face,
        body_sig_bits: liquify.body_sig_bits(),
    };
    static BODY_CACHE: OnceLock<Mutex<SmallLru<BodyGridCacheKey, Arc<CachedBodyGrid>>>> =
        OnceLock::new();
    let cache = BODY_CACHE.get_or_init(|| Mutex::new(SmallLru::new(CACHE_CAPACITY)));
    if let Some(hit) = lru_get(cache, &key) {
        return Ok(hit);
    }
    let body = PreparedBodyProgram::prepare(analysis, liquify, active_face)?;
    let built = if body.is_identity() {
        Arc::new(CachedBodyGrid {
            width: 1,
            height: 1,
            is_identity: true,
            sources: Vec::new(),
            report: body.report,
        })
    } else {
        let (sw, sh) = (analysis.source_width, analysis.source_height);
        let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
        let scale = (cap as f32 / sw.max(sh) as f32).min(1.0);
        let (width, height) = (
            ((sw as f32 * scale).round() as u32).max(2),
            ((sh as f32 * scale).round() as u32).max(2),
        );
        let mut sources = vec![[0.0f32; 2]; width as usize * height as usize];
        let rows_per_chunk = 16usize;
        sources
            .par_chunks_mut(rows_per_chunk * width as usize)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| -> Result<()> {
                for (local_y, row) in chunk.chunks_mut(width as usize).enumerate() {
                    let y = chunk_index * rows_per_chunk + local_y;
                    let py = (y as f32 + 0.5) * sh as f32 / height as f32 - 0.5;
                    for (x, dst) in row.iter_mut().enumerate() {
                        let px = (x as f32 + 0.5) * sw as f32 / width as f32 - 0.5;
                        let source = body.inverse_pixel_center([px, py])?;
                        ensure!(
                            source[0].is_finite() && source[1].is_finite(),
                            "non-finite composed dense backmap"
                        );
                        *dst = source;
                    }
                }
                Ok(())
            })?;
        if body.has_local_boundary() {
            let mut displacement = Vec::with_capacity(sources.len() * 2);
            for (i, point) in sources.iter().enumerate() {
                let x = (i as u32 % width) as f32;
                let y = (i as u32 / width) as f32;
                displacement.push(point[0] - ((x + 0.5) * sw as f32 / width as f32 - 0.5));
                displacement.push(point[1] - ((y + 0.5) * sh as f32 / height as f32 - 0.5));
            }
            let (step_x, step_y) = (sw as f32 / width as f32, sh as f32 / height as f32);
            constrain_compression(
                &mut displacement,
                width as usize,
                height as usize,
                step_x,
                step_y,
            );
            super::body_field::enforce_fold_free(
                &mut displacement,
                width as usize,
                height as usize,
                step_x,
                step_y,
            );
            for (i, point) in sources.iter_mut().enumerate() {
                let x = (i as u32 % width) as f32;
                let y = (i as u32 / width) as f32;
                *point = [
                    (x + 0.5) * sw as f32 / width as f32 - 0.5 + displacement[2 * i],
                    (y + 0.5) * sh as f32 / height as f32 - 0.5 + displacement[2 * i + 1],
                ];
            }
        }
        Arc::new(CachedBodyGrid {
            width,
            height,
            is_identity: false,
            sources,
            report: body.report,
        })
    };
    Ok(lru_insert_or_existing(cache, key, built))
}

/// Propagate room for the next output sample in each scan direction. This
/// changes only compressive runs approaching a stationary boundary. A single
/// shoulder near a background line must not attenuate the entire picture.
fn constrain_compression(xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32) {
    for (axis, step, stride, lines, samples) in [(0, step_x, 2, h, w), (1, step_y, 2 * w, w, h)] {
        let limit = 0.64 * step;
        for line in 0..lines {
            let start = if axis == 0 {
                line * 2 * w
            } else {
                line * 2 + 1
            };
            for s in 1..samples {
                let i = start + s * stride;
                let prev = xy[i - stride];
                let bound = if prev <= 0. {
                    prev - limit
                } else {
                    -limit * 0.5
                };
                xy[i] = xy[i].max(bound);
            }
            for s in (0..samples - 1).rev() {
                let i = start + s * stride;
                let next = xy[i + stride];
                let bound = if next >= 0. {
                    next + limit
                } else {
                    limit * 0.5
                };
                xy[i] = xy[i].min(bound);
            }
        }
    }
}
