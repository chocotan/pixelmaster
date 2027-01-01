//! Analysis-keyed LRU caches for intermediate face dense warp fields and body inverse grids.

use super::{execute, face_field_dims, source_pixel_center, DenseWarpField};
use crate::analyzer::PhotoAnalysis;
use crate::warp::body_shaping_program::{BodySupportReport, PreparedBodyProgram};
use crate::warp::LiquifyParams;
use anyhow::Result;
use pm_cache::SmallLru;
use pm_render_contract::geometry::{SubjectRegions, SubjectSampling};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

const CACHE_CAPACITY: usize = 4;

/// Face-only and body-only controls have separate signatures but always
/// share the analysis, source frame, target resolution and person contract.
#[derive(PartialEq, Eq)]
struct GridKey<Controls> {
    analysis_id: [u64; 2],
    source: [u32; 2],
    max_edge: u32,
    active_face: Option<usize>,
    controls: Controls,
}

pub(super) struct CachedBodyGrid {
    pub(super) backmap: Option<BodyBackmap>,
    pub(super) report: BodySupportReport,
    regions: SubjectRegions,
}

/// Source-pixel centers of the output lattice and their inverse lookups.
/// Keep the axes used by the solver for subsequent face/body composition.
pub(super) struct BodyBackmap {
    pub(super) x_centers: Vec<f32>,
    pub(super) y_centers: Vec<f32>,
    pub(super) sources: Vec<[f32; 2]>,
}

type GridCache<Controls, Value> = OnceLock<Mutex<SmallLru<GridKey<Controls>, Arc<Value>>>>;
type FaceEntry = (DenseWarpField, [f32; 4]);

pub(super) fn build_face_only_dense_cached(
    analysis: &PhotoAnalysis,
    analysis_id: [u64; 2],
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Arc<FaceEntry> {
    if !(liquify.contour_active() || liquify.organ_active()) {
        return Arc::new((
            DenseWarpField::identity(analysis.source_width, analysis.source_height),
            [1.0, 1.0, 0.0, 0.0],
        ));
    }
    let key = GridKey {
        analysis_id,
        source: [analysis.source_width, analysis.source_height],
        max_edge,
        active_face,
        controls: liquify.face_sig_bits(),
    };
    static FACE_CACHE: GridCache<Vec<u32>, FaceEntry> = OnceLock::new();
    let cache = FACE_CACHE.get_or_init(|| Mutex::new(SmallLru::new(CACHE_CAPACITY)));
    SmallLru::get_or_insert_with(cache, key, || {
        Arc::new(execute::build_face_only_dense_with_bounds(
            analysis,
            liquify,
            active_face,
            max_edge,
        ))
    })
}

/// Reconstruction permissions for a body edit, including the post-surgery
/// layer. The grid key and resolution are identical to the inverse lookup.
pub fn body_subject_regions(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
) -> Result<SubjectRegions> {
    if !liquify.body_active() || liquify.body_bg_protect <= 0.5 {
        return Ok(SubjectRegions::default());
    }
    let grid = build_body_grid_cached(
        analysis,
        super::warp_analysis_identity(analysis),
        liquify,
        active_face,
        super::MAX_FIELD_EDGE,
    )?;
    Ok(grid.regions.clone())
}

pub(super) fn build_body_grid_cached(
    analysis: &PhotoAnalysis,
    analysis_id: [u64; 2],
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<Arc<CachedBodyGrid>> {
    let key = GridKey {
        analysis_id,
        source: [analysis.source_width, analysis.source_height],
        max_edge,
        active_face,
        controls: (
            liquify.body_sig_bits(),
            liquify.shoulder_sides().map(f32::to_bits),
        ),
    };
    type BodyKey = ([u32; 24], [u32; 4]);
    static BODY_CACHE: GridCache<BodyKey, CachedBodyGrid> = OnceLock::new();
    let cache = BODY_CACHE.get_or_init(|| Mutex::new(SmallLru::new(CACHE_CAPACITY)));
    let source = key.source;
    SmallLru::try_get_or_insert_with(cache, key, || {
        let body = PreparedBodyProgram::prepare(analysis, liquify, active_face)?;
        let (backmap, regions) = if body.is_identity() {
            (None, SubjectRegions::default())
        } else {
            let (grid, regions) = BodyBackmap::build(&body, source, max_edge)?;
            (Some(grid), regions)
        };
        Ok(Arc::new(CachedBodyGrid {
            backmap,
            report: body.report,
            regions,
        }))
    })
}

impl BodyBackmap {
    fn build(
        body: &PreparedBodyProgram<'_>,
        [sw, sh]: [u32; 2],
        max_edge: u32,
    ) -> Result<(Self, SubjectRegions)> {
        let (width, height) = face_field_dims(sw, sh, max_edge);
        let x_centers: Vec<_> = (0..width)
            .map(|x| source_pixel_center(x as usize, sw, width))
            .collect();
        let y_centers: Vec<_> = (0..height)
            .map(|y| source_pixel_center(y as usize, sh, height))
            .collect();
        let (w, h) = (x_centers.len(), y_centers.len());
        let mut sources = vec![[0.0; 2]; w * h];
        let local = body.has_local_boundary();
        // Capture actual motion while composing the inverse, including any prior
        // height/leg projection. No extra plane for ordinary geometry requests.
        let project_row = |row: &mut [[f32; 2]],
                           py: f32,
                           mut regions: Option<&mut [SubjectSampling]>|
         -> Result<()> {
            for (x, (dst, &px)) in row.iter_mut().zip(&x_centers).enumerate() {
                let (source, sampling) = body.inverse_with_sampling([px, py])?;
                if let Some(cells) = regions.as_deref_mut() {
                    cells[x] = sampling;
                }
                *dst = if local {
                    [source[0] - px, source[1] - py]
                } else {
                    source
                };
            }
            Ok(())
        };
        let rows = sources
            .par_chunks_exact_mut(w)
            .zip(&y_centers)
            .with_min_len(16);
        let mut regions = Vec::new();
        if body.needs_subject_regions() {
            regions.resize(w * h, SubjectSampling::Mapped);
            rows.zip(regions.par_chunks_exact_mut(w))
                .try_for_each(|((row, &py), cells)| project_row(row, py, Some(cells)))?;
        } else {
            rows.try_for_each(|(row, &py)| project_row(row, py, None))?;
        }
        if local {
            // Reuse the same XY allocation throughout the solve. Publish only
            // absolute source coordinates after both constraints have run.
            let (step_x, step_y) = (sw as f32 / width as f32, sh as f32 / height as f32);
            let xy = sources.as_flattened_mut();
            constrain_compression(xy, w, h, step_x, step_y);
            super::body_field::enforce_fold_free(xy, w, h, step_x, step_y);
            for (policy, delta) in regions.iter_mut().zip(sources.iter()) {
                if *delta == [0.0; 2] {
                    *policy = SubjectSampling::Mapped;
                }
            }
            for (row, &py) in sources.chunks_exact_mut(w).zip(&y_centers) {
                for (point, &px) in row.iter_mut().zip(&x_centers) {
                    *point = [px + point[0], py + point[1]];
                }
            }
        }
        let regions = if regions.is_empty() {
            SubjectRegions::default()
        } else {
            SubjectRegions::new([width, height], regions).map_err(anyhow::Error::msg)?
        };
        Ok((Self {
            x_centers,
            y_centers,
            sources,
        }, regions))
    }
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
