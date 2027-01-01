use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::warp::{BodySupportReport, DenseWarpBuild, DenseWarpField, LiquifyParams};
use pm_render_contract::{geometry::{FaceSurgeryPlan, SubjectRegions}, GpuIdentity};
use std::sync::{Arc, Mutex, OnceLock};
use pm_cache::SmallLru;
use pm_engine::{backend::WarpPublisher, AdjustParams, RenderBackend};

#[derive(Clone, PartialEq, Eq)]
struct WarpFieldCacheKey {
    analysis_key: String,
    source_w: u32,
    source_h: u32,
    max_edge: u32,
    active_face: Option<usize>,
    sig_bits: Vec<u32>,
}

#[cfg(test)]
thread_local! {
    pub(super) static DENSE_WARP_BUILD_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn build_dense_warp_cached(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    max_edge: u32,
) -> Result<Arc<DenseWarpBuild>> {
    cached_mapping(analysis, params, max_edge, false)?.materialize(None::<&dyn WarpPublisher>)
}

fn cached_mapping(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    max_edge: u32,
    published_gingiva: bool,
) -> Result<WarpCacheEntry> {
    let mut resolved = *params;
    resolved.canonicalize_reshape_sides()?;
    let mut liquify = liquify_params_from_adjust(&resolved);
    // With a published gingiva plan, G0 already sampled smile and upper lip.
    // S1 only needs their landmark map. CPU masks still read the original
    // source and require the full mouth mapping.
    let prefix = pm_ai::warp::GingivaPrefix::for_controls(&liquify);
    if prefix.active()
        && pm_ai::warp::gingiva::degrees(
            liquify.gum_reduce,
            liquify.gum_reduce_left,
            liquify.gum_reduce_right,
        )? != [0.0; 2]
        && published_gingiva
    {
        liquify.smile = 0.0;
        liquify.smile_3d = 0.0;
        liquify.upper_lip = 0.0;
        liquify.gingiva_prefix = Some(prefix);
    }
    liquify.gum_reduce = 0.0;
    liquify.gum_reduce_left = 0.0;
    liquify.gum_reduce_right = 0.0;
    let surgery = params.face_small != 0.0;
    let active_face = params.face_selection()?.index();
    if surgery {
        anyhow::ensure!(active_face.is_none_or(|i| i < analysis.context.faces.len()),
            "HeadNarrow: invalid selected face {}", params.active_face);
    }
    let max_edge = if surgery { 768 } else { max_edge };
    let role_policy = crate::retouch::role_routing::policy_from_params(params);
    let selection = pm_ai::warp::dense::WarpSelection::resolve(analysis, active_face, &role_policy);
    let mut sig_bits: Vec<u32> = liquify.as_sig_vec().into_iter().map(f32::to_bits).collect();
    if role_policy.is_active() {
        let rk = crate::retouch::role_routing::role_policy_key(params);
        sig_bits.push(rk as u32);
        sig_bits.push((rk >> 32) as u32);
        if let Some(scales) = selection.role_scales() {
            sig_bits.push(scales.len() as u32);
            for &(index, factor) in scales {
                sig_bits.extend([index as u32, factor.to_bits()]);
            }
        }
    }
    if surgery {
        for face in &analysis.context.faces {
            sig_bits.extend(face.bbox.map(f32::to_bits));
            sig_bits.extend(face.pose_euler.unwrap_or([f32::NAN; 3]).map(f32::to_bits));
            let points = face.landmarks_194.as_deref().unwrap_or(&face.landmarks);
            sig_bits.push(points.len() as u32);
            sig_bits.extend(points.iter().flatten().map(|v| v.to_bits()));
        }
    }
    let key = WarpFieldCacheKey {
        analysis_key: crate::snapshot::analysis_payload_key(analysis),
        source_w: analysis.source_width,
        source_h: analysis.source_height,
        max_edge,
        active_face,
        sig_bits,
    };
    const WARP_CACHE_LIMIT: usize = 6;
    static CACHE: OnceLock<Mutex<SmallLru<WarpFieldCacheKey, WarpCacheEntry>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(WARP_CACHE_LIMIT)));
    // Cache the plan, including when the first consumer is a mask or a support
    // query. A replayed XY buffer alone would lose the native sampling mode.
    SmallLru::try_get_or_insert_with(cache, key, || -> Result<WarpCacheEntry> {
        let subject_regions = || pm_ai::warp::dense::body_subject_regions(analysis, &liquify, active_face);
        if surgery {
            if let Some((plan, report)) = selection.prepare_face_surgery(&liquify)? {
                return Ok(WarpCacheEntry::Surgery(Arc::new(CachedSurgery {
                    plan: Arc::new(plan),
                    report,
                    regions: subject_regions()?,
                    field: Mutex::new(None),
                })));
            }
        }
        #[cfg(test)]
        DENSE_WARP_BUILD_COUNT.with(|count| count.set(count.get() + 1));
        let built = selection.build(&liquify, max_edge)?;
        Ok(WarpCacheEntry::Dense { build: Arc::new(built), regions: subject_regions()? })
    })
}

#[derive(Clone)]
enum WarpCacheEntry {
    Dense { build: Arc<DenseWarpBuild>, regions: SubjectRegions },
    Surgery(Arc<CachedSurgery>),
}

impl WarpCacheEntry {
    /// CPU mask queries reuse or replay the mapped field without publishing
    /// GPU state. A render must rebind the field even on a host-cache hit.
    fn materialize(
        self,
        publish: Option<&(impl WarpPublisher + ?Sized)>,
    ) -> Result<Arc<DenseWarpBuild>> {
        match self {
            Self::Surgery(cached) => cached.materialize(publish),
            Self::Dense { build, regions } => {
                if let Some(engine) = publish {
                    pm_render_contract::span_timing::measure(
                        "prepare.warpUpload", "prepare.geometry", || {
                            let field = &build.field;
                            if field.is_identity() {
                                engine.clear_warp()
                            } else {
                                engine.publish_dense_field([field.width, field.height], &field.xy, &regions)
                            }
                        },
                    )?;
                }
                Ok(build)
            }
        }
    }
}

struct CachedSurgery {
    plan: Arc<FaceSurgeryPlan>,
    report: BodySupportReport,
    regions: SubjectRegions,
    field: Mutex<Option<SurgeryField>>,
}

struct SurgeryField {
    build: Arc<DenseWarpBuild>,
    device: Option<GpuIdentity>,
}

impl CachedSurgery {
    fn materialize(&self, publish: Option<&(impl WarpPublisher + ?Sized)>) -> Result<Arc<DenseWarpBuild>> {
        let snapshot = || self.field.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(engine) = publish {
            // This also rebinds a trimmed device slot. Publication is never
            // skipped on a host hit, and no renderer runs under our locks.
            let (xy, device) = engine.publish_surgery_field(self.plan.clone(), &self.regions)?;
            let [width, height] = self.plan.field_size();
            if let Some(cached) = snapshot().as_ref() {
                if cached.device.as_ref() == Some(device) {
                    return Ok(cached.build.clone());
                }
            }
            let [source_width, source_height] = self.plan.source_size;
            let build = Arc::new(DenseWarpBuild {
                field: DenseWarpField { width, height, source_width, source_height, xy: xy.to_vec() },
                body_support: self.report.clone(),
            });
            let old = snapshot().replace(SurgeryField {
                build: build.clone(),
                device: Some(device.clone()),
            });
            drop(old);
            return Ok(build);
        }
        if let Some(cached) = snapshot().as_ref() {
            return Ok(cached.build.clone());
        }
        let build = Arc::new(pm_ai::warp::dense::replay_face_surgery(&self.plan, self.report.clone())?);
        // A concurrent publication may already have a more precise readback.
        let mut slot = snapshot();
        let result = slot.get_or_insert_with(|| SurgeryField { build: build.clone(), device: None });
        Ok(result.build.clone())
    }
}

#[cfg(test)]
pub(crate) fn body_support_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::BodySupportReport> {
    Ok(build_dense_warp_cached(analysis, params, 768)?
        .body_support
        .clone())
}

#[cfg(test)]
pub(crate) fn build_dense_warp_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::DenseWarpField> {
    Ok(build_dense_warp_cached(analysis, params, 768)?
        .field
        .clone())
}

pub(crate) fn ensure_dense_warp_cached_report(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::BodySupportReport> {
    geometry_report(analysis, params, None::<&dyn WarpPublisher>)
}

pub(crate) fn upload_geometry_anchors(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<pm_ai::warp::BodySupportReport> {
    geometry_report(analysis, params, Some(engine))
}

fn geometry_report(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    publish: Option<&(impl WarpPublisher + ?Sized)>,
) -> Result<BodySupportReport> {
    let built = pm_render_contract::span_timing::measure(
        "prepare.denseWarpBuild",
        "prepare.geometry",
        || cached_mapping(analysis, params, 768, publish.is_some())?.materialize(publish),
    )?;
    Ok(built.body_support.clone())
}

/// Backend uniforms must never reapply a fixed-band body fallback, even without analysis.
#[inline]
pub(crate) fn without_fixed_stretch(params: &AdjustParams) -> AdjustParams {
    let mut out = *params;
    out.long_legs = 0.0;
    out.body_height = 0.0;
    out
}

pub(crate) fn liquify_params_from_adjust(params: &AdjustParams) -> LiquifyParams {
    LiquifyParams {
        gingiva_prefix: None,
        face_slim: params.face_slim,
        face_slim_left: params.face_slim_left,
        face_slim_right: params.face_slim_right,
        face_fluency: params.face_fluency,
        face_small: params.face_small,
        v_face: params.v_face,
        chin_len: params.chin_len,
        chin_sharp: params.chin_sharp,
        eye_size: params.eye_size,
        eye_dist: params.eye_dist,
        eye_dist_left: params.eye_dist_left,
        eye_dist_right: params.eye_dist_right,
        nose_size: params.nose_size,
        mouth_size: params.mouth_size,
        mouth_width: params.mouth_width,
        body_slim: params.body_slim,
        quangu: params.quangu,
        hegu: params.hegu,
        face_width: params.face_width,
        temple: params.temple,
        dianxiaba: params.dianxiaba,
        shouxiaba: params.shouxiaba,
        sym_liquify: params.sym_liquify,
        eye_width: params.eye_width,
        eye_height: params.eye_height,
        eye_tilt: params.eye_tilt,
        eye_corner_in: params.eye_corner_in,
        eye_corner_out: params.eye_corner_out,
        eye_lid_down: params.eye_lid_down,
        nose_len: params.nose_len,
        nose_tip: params.nose_tip,
        nose_wing: params.nose_wing,
        nose_bridge: params.nose_bridge,
        nose_root: params.nose_root,
        mouth_pos: params.mouth_pos,
        upper_lip: params.upper_lip,
        lower_lip: params.lower_lip,
        smile: params.smile,
        brow_height: params.brow_height,
        brow_thick: params.brow_thick,
        brow_len: params.brow_len,
        brow_tilt: params.brow_tilt,
        brow_tail: params.brow_tail,
        hairline: params.hairline,
        hair_crown: params.hair_crown,
        hair_crown_top: params.hair_crown_top,
        hair_volume: params.hair_volume,
        hair_volume_left: params.hair_volume_left,
        hair_volume_right: params.hair_volume_right,
        body_slim_inc: params.body_slim_inc,
        body_height: params.body_height,
        long_legs: params.long_legs,
        little_head: params.little_head,
        neck_len: params.neck_len,
        slim_neck: params.slim_neck,
        swan_neck: params.swan_neck,
        right_shoulder: params.right_shoulder,
        right_shoulder_left: params.right_shoulder_left,
        right_shoulder_right: params.right_shoulder_right,
        slim_arm: params.slim_arm,
        slim_waist: params.slim_waist,
        hips: params.hips,
        thigh: params.thigh,
        calf: params.calf,
        pregnant_protect: params.pregnant_protect,
        body_bg_protect: params.body_bg_protect,
        // Keep submental double-chin removal (`retouch_double_chin` / `retouch_double_chin_fold`) strictly
        // in the AI retouch model (`sxb.onnx`) instead of pushing the chin geometry upward.
        double_chin: 0.0,
        v_face_left: params.v_face_left,
        v_face_right: params.v_face_right,
        temple_left: params.temple_left,
        temple_right: params.temple_right,
        face_width_left: params.face_width_left,
        face_width_right: params.face_width_right,
        quangu_left: params.quangu_left,
        quangu_right: params.quangu_right,
        hegu_left: params.hegu_left,
        hegu_right: params.hegu_right,
        chin_sharp_left: params.chin_sharp_left,
        chin_sharp_right: params.chin_sharp_right,
        short_face: params.short_face,
        chin_tuck: params.chin_tuck,
        philtrum: params.philtrum,
        mid_face: params.mid_face,
        lower_face: params.lower_face,
        forehead_width: params.forehead_width,
        forehead_width_left: params.forehead_width_left,
        forehead_width_right: params.forehead_width_right,
        forehead_height: params.forehead_height,
        forehead_height_left: params.forehead_height_left,
        forehead_height_right: params.forehead_height_right,
        pupil_size: params.pupil_size,
        eye_pos: params.eye_pos,
        nose_shift: params.nose_shift,
        mouth_shift: params.mouth_shift,
        mouth_m: params.mouth_m,
        mouth_tilt: params.mouth_tilt,
        brow_dist: params.brow_dist,
        brow_dist_left: params.brow_dist_left,
        brow_dist_right: params.brow_dist_right,
        brow_shape: params.brow_shape,
        body_fluency: params.body_fluency,
        chest_enlarge: params.chest_enlarge,
        chest_lift: params.chest_lift,
        shoulder_width: params.shoulder_width,
        shoulder_width_left: params.shoulder_width_left,
        shoulder_width_right: params.shoulder_width_right,
        waist_len: params.waist_len,
        upper_body_len: params.upper_body_len,
        long_legs_thigh: params.long_legs_thigh,
        long_legs_calf: params.long_legs_calf,
        eye_size_left: params.eye_size_left,
        eye_size_right: params.eye_size_right,
        pupil_size_left: params.pupil_size_left,
        pupil_size_right: params.pupil_size_right,
        eye_height_left: params.eye_height_left,
        eye_height_right: params.eye_height_right,
        eye_width_left: params.eye_width_left,
        eye_width_right: params.eye_width_right,
        eye_pos_left: params.eye_pos_left,
        eye_pos_right: params.eye_pos_right,
        eye_corner_in_left: params.eye_corner_in_left,
        eye_corner_in_right: params.eye_corner_in_right,
        eye_corner_out_left: params.eye_corner_out_left,
        eye_corner_out_right: params.eye_corner_out_right,
        eye_lid_down_left: params.eye_lid_down_left,
        eye_lid_down_right: params.eye_lid_down_right,
        eye_tilt_left: params.eye_tilt_left,
        eye_tilt_right: params.eye_tilt_right,
        brow_thick_left: params.brow_thick_left,
        brow_thick_right: params.brow_thick_right,
        brow_tilt_left: params.brow_tilt_left,
        brow_tilt_right: params.brow_tilt_right,
        brow_height_left: params.brow_height_left,
        brow_height_right: params.brow_height_right,
        brow_shape_left: params.brow_shape_left,
        brow_shape_right: params.brow_shape_right,
        brow_len_left: params.brow_len_left,
        brow_len_right: params.brow_len_right,
        brow_tail_left: params.brow_tail_left,
        brow_tail_right: params.brow_tail_right,
        gum_reduce: params.gum_reduce,
        gum_reduce_left: params.gum_reduce_left,
        gum_reduce_right: params.gum_reduce_right,
        eye_sym: params.eye_sym,
        eye_sym_hori: params.eye_sym_hori,
        eye_sym_size: params.eye_sym_size,
        eye_sym_ref: params.eye_sym_ref,
        face3d_pitch: params.face3d_pitch,
        face3d_yaw: params.face3d_yaw,
        face3d_roll: params.face3d_roll,
        smile_3d: params.smile_3d,
    }
}
