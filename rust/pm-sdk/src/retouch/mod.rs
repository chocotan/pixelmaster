use super::*;
use pm_ai::retouch_endpoint::{RetouchEndpointModel, RetouchPreset, SourceRgb};
use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};

mod features;
mod render;
mod stages;
#[cfg(test)]
mod tests;

pub(crate) use features::{features_enabled_with_dir, validate_feature_geometry};
pub(crate) use render::{fit_frame, full_preview};
#[cfg(test)]
pub(crate) use render::crop_frame;
use stages::*;

const COUNT: usize = 41;
const PRESETS: [RetouchPreset; COUNT] = [
    RetouchPreset::Blemish,
    RetouchPreset::Textured,
    RetouchPreset::NeutralGray,
    RetouchPreset::Flw,
    RetouchPreset::FaceSkinUnify,
    RetouchPreset::BodyHLSmooth,
    RetouchPreset::BodyNeutralGray,
    RetouchPreset::EyeHxs,
    RetouchPreset::BodyBlemish,
    RetouchPreset::BodyBlemishDeep,
    RetouchPreset::Quzhi,
    RetouchPreset::Ttw,
    RetouchPreset::Yzw,
    RetouchPreset::Hyq,
    RetouchPreset::Qyd,
    RetouchPreset::Qwc,
    RetouchPreset::Cw,
    RetouchPreset::Mow,
    RetouchPreset::Czw,
    RetouchPreset::Qhq,
    RetouchPreset::Qhz,
    RetouchPreset::Jw,
    RetouchPreset::Sxb,
    RetouchPreset::Furu,
    RetouchPreset::Wg,
    RetouchPreset::Lk,
    RetouchPreset::Ycxc,
    RetouchPreset::Ycby,
    RetouchPreset::Qsf,
    RetouchPreset::HairSmooth,
    RetouchPreset::HairGloss,
    RetouchPreset::HairGray,
    RetouchPreset::HairPart,
    RetouchPreset::HairStrand,
    RetouchPreset::HairColPos,
    RetouchPreset::HairColNeg,
    RetouchPreset::ClothesDetail,
    RetouchPreset::ClothesCoarse,
    RetouchPreset::Qyg,
    RetouchPreset::HandVeins,
    RetouchPreset::HandNeutral,
];
const CORE: u32 = 512;
// Keep pooling grids aligned and supply context beyond this fixed U-Net's receptive radius.
const HALO: u32 = 160;
const PREVIEW_EDGE: u32 = 2048;
pub(crate) const REGION_EDGE: u32 = 1536;
const DEFAULT_MAX_RESIDENT_RETOUCH_SESSIONS: usize = 24;

fn coarse_upstream_bucket(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else if v <= 35.0 {
        25.0
    } else if v <= 70.0 {
        50.0
    } else {
        85.0
    }
}

fn feature_upstream_for_view(strengths: &[f32], stage: usize, view: View) -> Vec<f32> {
    if stage < 3 {
        return strengths[..stage.min(strengths.len())].to_vec();
    }
    let base = &strengths[..3.min(strengths.len())];
    if matches!(view, View::Full) {
        return base.to_vec();
    }
    // On interactive Preview / Region views, quantize base-skin upstream strengths into coarse
    // buckets so tweaking textured/neutral-gray sliders does not cascade-rerun 15+ downstream
    // feature ONNX models on every slider increment. Full exports always use exact upstream.
    base.iter().map(|&v| coarse_upstream_bucket(v)).collect()
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FeatureDeltaKey {
    geom_key: String,
    upstream: [i32; 3],
    stage: usize,
}

fn feature_delta_key(geom_key: &str, strengths: &[f32; COUNT], stage: usize) -> FeatureDeltaKey {
    FeatureDeltaKey {
        geom_key: geom_key.to_string(),
        upstream: [
            (coarse_upstream_bucket(strengths[0]) * 100.0).round() as i32,
            (coarse_upstream_bucket(strengths[1]) * 100.0).round() as i32,
            (coarse_upstream_bucket(strengths[2]) * 100.0).round() as i32,
        ],
        stage,
    }
}

fn max_resident_retouch_sessions() -> usize {
    std::env::var("PM_RETOUCH_MAX_SESSIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1 && n <= COUNT)
        .unwrap_or(DEFAULT_MAX_RESIDENT_RETOUCH_SESSIONS)
}

#[derive(Clone, Copy)]
pub(crate) enum View {
    Preview,
    Comparison,
    Full,
    Region {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}
impl View {
    fn slot(self) -> usize {
        match self {
            Self::Preview => 0,
            Self::Full => 1,
            Self::Region { .. } => 2,
            Self::Comparison => 3,
        }
    }
}
fn preview_extent(w: u32, h: u32) -> (u32, u32) {
    let scale = (PREVIEW_EDGE as f64 / w.max(h) as f64).min(1.0);
    (
        ((w as f64 * scale).floor() as u32).max(1),
        ((h as f64 * scale).floor() as u32).max(1),
    )
}

const REGION_CACHE_LIMIT: usize = 16;
const FEATURE_DELTA_CACHE_LIMIT: usize = 64;

pub(crate) struct RetouchRuntime {
    models: [Option<RetouchEndpointModel>; COUNT],
    model_lru: Vec<usize>,
    caches: [Option<Cache>; 4],
    region_caches: Vec<Cache>,
    feature_delta_cache: HashMap<FeatureDeltaKey, Vec<features::CachedFeatureDelta512>>,
    feature_delta_order: std::collections::VecDeque<FeatureDeltaKey>,
}
impl Default for RetouchRuntime {
    fn default() -> Self {
        Self {
            models: std::array::from_fn(|_| None),
            model_lru: Vec::new(),
            caches: std::array::from_fn(|_| None),
            region_caches: Vec::new(),
            feature_delta_cache: HashMap::new(),
            feature_delta_order: std::collections::VecDeque::new(),
        }
    }
}
struct Cache {
    key: String,
    geom_key: String,
    mask_key: String,
    non_face_l1_key: String,
    origin: [u32; 2],
    base: Frame,
    stages: [Option<Stage>; COUNT],
    features: Option<features::Context>,
    skin_masks: [Option<Pixels>; 2],
    composed_l2: Option<([f32; COUNT], u32, Vec<u8>)>,
    /// Materialized `base + stages[0..3]` flat RGB f32 buffer for fast shared ROI cropping & composition.
    skin_base_rgb: Option<(Vec<f32>, Vec<f32>)>,
    /// Shared resized ROI RGB inputs `(rect, edge) -> SourceRgb` valid for `roi_inputs_upstream`.
    roi_inputs_upstream: Vec<f32>,
    roi_inputs: HashMap<([u32; 4], usize), Arc<SourceRgb>>,
    /// Shared ROI semantic masks + pixel gates (geometry/mask invariant within this Cache).
    roi_masks: HashMap<features::RoiMaskKey, Arc<features::CachedRoiMask>>,
}
pub(super) struct SparseDeltaPatch {
    pub(super) rect: [u32; 4],
    pub(super) delta: Vec<f32>,
    pub(super) body_mask: Option<Vec<f32>>,
    /// Pretarsal `卧蚕` protection weight in `[0, 1]` for dynamic `retouch_wocan_keep` preservation.
    pub(super) wocan_mask: Option<Vec<f32>>,
}
enum StageData {
    Full(Pixels),
    Sparse(Vec<SparseDeltaPatch>),
}
struct Stage {
    upstream: Vec<f32>,
    data: StageData,
}
fn stage_upstream(strengths: &[f32], stage: usize) -> &[f32] {
    if stage < 3 {
        &strengths[..stage.min(strengths.len())]
    } else {
        &strengths[..3.min(strengths.len())]
    }
}
// Keep interactive preview & zoomed region maps in RAM; spill giant exports to disk without rounding.
const DELTA_MEMORY_BYTES: usize = 256 * 1024 * 1024;
enum Pixels {
    Memory(Vec<f32>),
    Disk { file: fs::File, len: usize },
}
impl Pixels {
    fn new(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .context("retouch delta extent overflow")?;
        if bytes <= DELTA_MEMORY_BYTES {
            return Ok(Self::Memory(vec![0.0; len]));
        }
        let file = tempfile::tempfile().context("create large retouch endpoint cache")?;
        file.set_len(bytes as u64)
            .context("allocate retouch endpoint cache")?;
        Ok(Self::Disk { file, len })
    }
    fn len(&self) -> usize {
        match self {
            Self::Memory(v) => v.len(),
            Self::Disk { len, .. } => *len,
        }
    }
    fn write(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta write outside extent"
        );
        match self {
            Self::Memory(v) => v[offset..offset + values.len()].copy_from_slice(values),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                file.write_all(&bytes)
                    .context("write retouch endpoint cache")?;
            }
        }
        Ok(())
    }
    fn read(&mut self, offset: usize, values: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta read outside extent"
        );
        match self {
            Self::Memory(v) => values.copy_from_slice(&v[offset..offset + values.len()]),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let mut bytes = vec![0; values.len() * 4];
                file.read_exact(&mut bytes)
                    .context("read retouch endpoint cache")?;
                for (v, b) in values.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(())
    }
}
fn screen_combine(a: f32, b: f32) -> f32 {
    let a = a.clamp(0.0, 100.0);
    let b = b.clamp(0.0, 100.0);
    (100.0 - (100.0 - a) * (100.0 - b) / 100.0).clamp(0.0, 100.0)
}
pub(crate) fn hyq_model_available(dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| pm_ai::model_paths::resolve_retouch_paths(d, "hyq").model.is_file())
}
pub(crate) fn qyg_model_available(dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| pm_ai::model_paths::resolve_retouch_paths(d, "qyg").model.is_file())
}
fn batch_model_available(dir: Option<&Path>, preset: RetouchPreset) -> bool {
    if !preset.is_batch_masked_v3() {
        return true;
    }
    dir.is_none_or(|d| pm_ai::model_paths::resolve_retouch_paths(d, preset.key()).model.is_file())
}
pub(crate) fn degrees(p: &AdjustParams) -> [f32; COUNT] {
    degrees_with_dir(p, None)
}
pub(crate) fn degrees_with_dir(p: &AdjustParams, dir: Option<&Path>) -> [f32; COUNT] {
    let qyd = p.retouch_qyd;
    let qwc = if qyd > 0.0 {
        (qyd * 0.65 * (1.0 - (p.retouch_wocan_keep / 100.0).clamp(0.0, 1.0))).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let sxb = if p.retouch_sxb > 0.0 || p.retouch_sxb_cd > 0.0 || p.retouch_sxb_yy > 0.0 {
        let sub = screen_combine(p.retouch_sxb_cd * 0.7, p.retouch_sxb_yy * 0.85);
        screen_combine(p.retouch_sxb, sub)
    } else {
        0.0
    };
    let qhq = screen_combine(p.retouch_huxu, p.retouch_qhq);
    let qhz = screen_combine(p.retouch_huxu, p.retouch_qhz);
    let hyq = if dir.is_some() && hyq_model_available(dir) {
        p.dark_circle
    } else {
        0.0
    };
    let qyg = if dir.is_some() && qyg_model_available(dir) {
        p.deoil
    } else {
        0.0
    };
    let mut out = [
        p.retouch_blemish,
        p.retouch_textured,
        p.retouch_neutral_gray,
        p.retouch_flw,
        p.retouch_face_skin_unify,
        p.retouch_body_hlsmooth,
        p.retouch_body_neutral_gray,
        p.retouch_eye_hxs,
        p.retouch_body_blemish,
        p.retouch_body_blemish_deep,
        if p.retouch_quzhi > 0.5 { 100.0 } else { 0.0 },
        p.retouch_ttw,
        p.retouch_yzw,
        hyq,
        qyd,
        qwc,
        p.retouch_cw,
        p.retouch_mow,
        p.retouch_czw,
        qhq,
        qhz,
        p.retouch_jw,
        sxb,
        p.retouch_furu,
        p.retouch_wg,
        p.retouch_lk,
        p.retouch_ycxc,
        if p.retouch_ycby > 0.5 { p.retouch_ycby.clamp(0.0, 100.0) } else { 0.0 },
        p.retouch_qsf,
        p.retouch_hair_smooth,
        p.retouch_hair_gloss,
        p.retouch_hair_gray,
        p.retouch_hair_part,
        p.retouch_hair_strand,
        p.retouch_hair_color_unify.max(0.0).clamp(0.0, 100.0),
        (-p.retouch_hair_color_unify).max(0.0).clamp(0.0, 100.0),
        p.retouch_clothes_detail,
        p.retouch_clothes_coarse,
        qyg,
        p.retouch_hand_veins,
        p.retouch_hand_neutral,
    ];
    if dir.is_some() {
        for (i, d) in out.iter_mut().enumerate() {
            if *d > 0.0 && !batch_model_available(dir, PRESETS[i]) {
                *d = 0.0;
            }
        }
    }
    out
}
pub(crate) fn enabled(p: &AdjustParams) -> bool {
    degrees(p).iter().any(|&d| d != 0.0)
}
pub(crate) fn enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    degrees_with_dir(p, dir).iter().any(|&d| d != 0.0)
}
const L2_COMPOSED_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn l1_params(p: &AdjustParams) -> AdjustParams {
    AdjustParams {
        crop: p.crop,
        rotate: p.rotate,
        zoom: p.zoom,
        pan_x: p.pan_x,
        pan_y: p.pan_y,
        distortion: p.distortion,
        chromatic_aberration: p.chromatic_aberration,
        keystone_v: p.keystone_v,
        keystone_h: p.keystone_h,
        active_face: p.active_face,
        face_slim: p.face_slim,
        face_small: p.face_small,
        v_face: p.v_face,
        chin_len: p.chin_len,
        chin_sharp: p.chin_sharp,
        eye_size: p.eye_size,
        eye_dist: p.eye_dist,
        nose_size: p.nose_size,
        mouth_size: p.mouth_size,
        mouth_width: p.mouth_width,
        quangu: p.quangu,
        hegu: p.hegu,
        face_width: p.face_width,
        temple: p.temple,
        dianxiaba: p.dianxiaba,
        shouxiaba: p.shouxiaba,
        eye_width: p.eye_width,
        eye_height: p.eye_height,
        eye_tilt: p.eye_tilt,
        eye_corner_in: p.eye_corner_in,
        eye_corner_out: p.eye_corner_out,
        eye_lid_down: p.eye_lid_down,
        nose_len: p.nose_len,
        nose_tip: p.nose_tip,
        nose_wing: p.nose_wing,
        nose_bridge: p.nose_bridge,
        nose_root: p.nose_root,
        mouth_pos: p.mouth_pos,
        upper_lip: p.upper_lip,
        lower_lip: p.lower_lip,
        brow_height: p.brow_height,
        brow_thick: p.brow_thick,
        brow_len: p.brow_len,
        brow_tilt: p.brow_tilt,
        brow_tail: p.brow_tail,
        hairline: p.hairline,
        hair_crown: p.hair_crown,
        sym_liquify: p.sym_liquify,
        smile: p.smile,
        body_slim: p.body_slim,
        body_slim_inc: p.body_slim_inc,
        body_height: p.body_height,
        little_head: p.little_head,
        neck_len: p.neck_len,
        slim_neck: p.slim_neck,
        swan_neck: p.swan_neck,
        right_shoulder: p.right_shoulder,
        slim_arm: p.slim_arm,
        slim_waist: p.slim_waist,
        hips: p.hips,
        thigh: p.thigh,
        calf: p.calf,
        pregnant_protect: p.pregnant_protect,
        long_legs: p.long_legs,
        retouch_sxb: p.retouch_sxb,
        retouch_sxb_cd: p.retouch_sxb_cd,
        ai_denoise_amount: p.ai_denoise_amount,
        profile_amount: p.profile_amount,
        ..AdjustParams::default()
    }
}
fn without_retouch_model_params(
    mut p: AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
) -> AdjustParams {
    p.retouch_textured = 0.0;
    p.retouch_neutral_gray = 0.0;
    p.retouch_blemish = 0.0;
    p.retouch_flw = 0.0;
    p.retouch_face_skin_unify = 0.0;
    p.retouch_body_hlsmooth = 0.0;
    p.retouch_body_neutral_gray = 0.0;
    p.retouch_eye_hxs = 0.0;
    p.retouch_body_blemish = 0.0;
    p.retouch_body_blemish_deep = 0.0;
    p.retouch_quzhi = 0.0;
    p.makeup_protect = 0.0;
    p.retouch_ttw = 0.0;
    p.retouch_yzw = 0.0;
    p.retouch_qyd = 0.0;
    p.retouch_wocan_keep = 0.0;
    p.retouch_cw = 0.0;
    p.retouch_jw = 0.0;
    // Keep `retouch_sxb` and `retouch_sxb_cd` because they drive L1 submental contour warp.
    p.retouch_sxb_yy = 0.0;
    p.retouch_huxu = 0.0;
    p.retouch_qhq = 0.0;
    p.retouch_qhz = 0.0;
    p.retouch_mow = 0.0;
    p.retouch_czw = 0.0;
    p.retouch_furu = 0.0;
    p.retouch_wg = 0.0;
    p.retouch_lk = 0.0;
    p.retouch_ycxc = 0.0;
    p.retouch_ycby = 0.0;
    p.retouch_qsf = 0.0;
    p.retouch_hair_smooth = 0.0;
    p.retouch_hair_gloss = 0.0;
    p.retouch_hair_gray = 0.0;
    p.retouch_hair_part = 0.0;
    p.retouch_hair_strand = 0.0;
    p.retouch_hair_color_unify = 0.0;
    p.retouch_clothes_detail = 0.0;
    p.retouch_clothes_coarse = 0.0;
    p.retouch_hand_veins = 0.0;
    p.retouch_hand_neutral = 0.0;
    if hyq_active {
        p.dark_circle = 0.0;
    }
    if qyg_active {
        p.deoil = 0.0;
    }
    p
}
fn non_face_l1_params(p: &AdjustParams) -> AdjustParams {
    let mut nf = l1_params(p);
    // Zero face-local contour/feature warp sliders so body/hand/hair/clothes stages can be
    // carried over without re-running ONNX when only face sculpting sliders change.
    nf.face_slim = 0.0;
    nf.face_small = 0.0;
    nf.v_face = 0.0;
    nf.chin_len = 0.0;
    nf.chin_sharp = 0.0;
    nf.eye_size = 0.0;
    nf.eye_dist = 0.0;
    nf.nose_size = 0.0;
    nf.mouth_size = 0.0;
    nf.mouth_width = 0.0;
    nf.quangu = 0.0;
    nf.hegu = 0.0;
    nf.face_width = 0.0;
    nf.temple = 0.0;
    nf.dianxiaba = 0.0;
    nf.shouxiaba = 0.0;
    nf.eye_width = 0.0;
    nf.eye_height = 0.0;
    nf.eye_tilt = 0.0;
    nf.eye_corner_in = 0.0;
    nf.eye_corner_out = 0.0;
    nf.eye_lid_down = 0.0;
    nf.nose_len = 0.0;
    nf.nose_tip = 0.0;
    nf.nose_wing = 0.0;
    nf.nose_bridge = 0.0;
    nf.nose_root = 0.0;
    nf.mouth_pos = 0.0;
    nf.upper_lip = 0.0;
    nf.lower_lip = 0.0;
    nf.brow_height = 0.0;
    nf.brow_thick = 0.0;
    nf.brow_len = 0.0;
    nf.brow_tilt = 0.0;
    nf.brow_tail = 0.0;
    nf.sym_liquify = 0.0;
    nf.smile = 0.0;
    nf.retouch_sxb = 0.0;
    nf.retouch_sxb_cd = 0.0;
    nf
}
fn is_non_face_feature_stage(stage: usize) -> bool {
    matches!(stage, 5 | 6 | 8 | 9 | 23 | 28..=37 | 39 | 40)
}
fn l1_cache_key(params: &AdjustParams, dcp_profile_path: Option<&Path>) -> Result<String> {
    Ok(serde_json::to_string(&(l1_params(params), dcp_profile_path))?)
}
fn recipe_has_l3_grading(
    recipe: &Recipe,
    params: &AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
) -> Result<bool> {
    if !recipe.local_curves.is_empty() || recipe.curves != Recipe::default().curves {
        return Ok(true);
    }
    let l1_json = serde_json::to_vec(&l1_params(params))?;
    let l3_json = serde_json::to_vec(&without_retouch_model_params(*params, hyq_active, qyg_active))?;
    Ok(l1_json != l3_json)
}
impl RetouchRuntime {
    pub(crate) fn clear(&mut self) {
        self.caches = std::array::from_fn(|_| None);
        self.region_caches.clear();
        self.feature_delta_cache.clear();
        self.feature_delta_order.clear();
    }
    fn insert_feature_delta(
        &mut self,
        key: FeatureDeltaKey,
        deltas: Vec<features::CachedFeatureDelta512>,
    ) {
        if !self.feature_delta_cache.contains_key(&key) {
            self.feature_delta_order.push_back(key.clone());
        }
        self.feature_delta_cache.insert(key, deltas);
        while self.feature_delta_cache.len() > FEATURE_DELTA_CACHE_LIMIT {
            if let Some(evict) = self.feature_delta_order.pop_front() {
                self.feature_delta_cache.remove(&evict);
            } else {
                break;
            }
        }
    }
    /// Trim resident GPU retouch sessions down to `max_keep` to coordinate VRAM with heavy tools.
    pub(crate) fn trim_resident_sessions(&mut self, max_keep: usize) {
        while self.model_lru.len() > max_keep {
            let evict = self.model_lru.remove(0);
            if let Some(model) = self.models[evict].as_mut() {
                model.unload_session();
            }
        }
    }
    fn touch_model(&mut self, index: usize) {
        if let Some(pos) = self.model_lru.iter().position(|&i| i == index) {
            self.model_lru.remove(pos);
        }
        self.model_lru.push(index);
        let limit = max_resident_retouch_sessions();
        while self.model_lru.len() > limit {
            let evict = self.model_lru.remove(0);
            if evict != index {
                if let Some(model) = self.models[evict].as_mut() {
                    model.unload_session();
                }
            }
        }
    }
    fn cache_mut(&mut self, view: View) -> Option<&mut Cache> {
        match view {
            View::Region { .. } => self.region_caches.last_mut(),
            _ => self.caches[view.slot()].as_mut(),
        }
    }
}
fn geometry_cache_key(
    params: &AdjustParams,
    revision: u64,
    dcp_profile_path: Option<&Path>,
) -> Result<String> {
    Ok(serde_json::to_string(&(
        revision,
        l1_params(params),
        dcp_profile_path,
    ))?)
}
static SRGB_TO_LIN: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = i as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
});
const LIN_LUT_LEN: usize = 4096;
static LIN_TO_SRGB: std::sync::LazyLock<[u8; LIN_LUT_LEN + 1]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = (i as f32 / LIN_LUT_LEN as f32).clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    })
});
#[inline]
fn lin_to_srgb_u8(v: f32) -> u8 {
    let idx = (v.clamp(0.0, 1.0) * LIN_LUT_LEN as f32 + 0.5) as usize;
    LIN_TO_SRGB[idx.min(LIN_LUT_LEN)]
}
fn transfer_l3_after_l2(
    base_l1: &Frame,
    l2_rgba: &[u8],
    l2_offset: [u32; 2],
    mut live_l3: Frame,
) -> Result<Frame> {
    let out_w = live_l3.width as usize;
    let out_h = live_l3.height as usize;
    let base_w = base_l1.width as usize;
    let ox = l2_offset[0] as usize;
    let oy = l2_offset[1] as usize;
    anyhow::ensure!(
        ox + out_w <= base_w && oy + out_h <= base_l1.height as usize,
        "L3 region exceeds cached L1/L2 extent"
    );
    anyhow::ensure!(
        base_l1.rgba.len() == l2_rgba.len() && live_l3.rgba.len() == out_w * out_h * 4,
        "L1/L2/L3 buffer size mismatch"
    );
    const EPS: f32 = 0.004;
    let srgb_to_lin = &*SRGB_TO_LIN;
    let base_stride = base_w * 4;
    let out_stride = out_w * 4;
    let base_rgba = &base_l1.rgba;
    live_l3
        .rgba
        .par_chunks_exact_mut(out_stride)
        .enumerate()
        .for_each(|(row, g3_row)| {
            let b_start = (oy + row) * base_stride + ox * 4;
            let b1_row = &base_rgba[b_start..b_start + out_stride];
            let r2_row = &l2_rgba[b_start..b_start + out_stride];
            for i in (0..out_stride).step_by(4) {
                let (r1, g1, b1) = (b1_row[i], b1_row[i + 1], b1_row[i + 2]);
                let (r2, g2, b2) = (r2_row[i], r2_row[i + 1], r2_row[i + 2]);
                if r2 == r1 && g2 == g1 && b2 == b1 {
                    continue;
                }
                let (r3, g3, b3) = (g3_row[i], g3_row[i + 1], g3_row[i + 2]);
                if r3 == r1 && g3 == g1 && b3 == b1 {
                    g3_row[i] = r2;
                    g3_row[i + 1] = g2;
                    g3_row[i + 2] = b2;
                    continue;
                }
                let l1r = srgb_to_lin[r1 as usize];
                let l1g = srgb_to_lin[g1 as usize];
                let l1b = srgb_to_lin[b1 as usize];
                let l2r = srgb_to_lin[r2 as usize];
                let l2g = srgb_to_lin[g2 as usize];
                let l2b = srgb_to_lin[b2 as usize];
                let l3r = srgb_to_lin[r3 as usize];
                let l3g = srgb_to_lin[g3 as usize];
                let l3b = srgb_to_lin[b3 as usize];

                let mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                let mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                let mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);

                let mut or = (l2r + EPS) * mr - EPS;
                let mut og = (l2g + EPS) * mg - EPS;
                let mut ob = (l2b + EPS) * mb - EPS;

                let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                if c1 > 0.004 && c3 < c1 * 0.25 {
                    let sat_ratio = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                    let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                    or = y_out + (or - y_out) * sat_ratio;
                    og = y_out + (og - y_out) * sat_ratio;
                    ob = y_out + (ob - y_out) * sat_ratio;
                }

                g3_row[i] = lin_to_srgb_u8(or);
                g3_row[i + 1] = lin_to_srgb_u8(og);
                g3_row[i + 2] = lin_to_srgb_u8(ob);
            }
        });
    Ok(live_l3)
}
fn crop_rgba_slice(rgba: &[u8], full_w: u32, rect: [u32; 4]) -> Vec<u8> {
    let [rx, ry, rw, rh] = rect;
    let row_bytes = rw as usize * 4;
    let full_stride = full_w as usize * 4;
    let mut out = vec![0; row_bytes * rh as usize];
    for row in 0..rh as usize {
        let from = (ry as usize + row) * full_stride + rx as usize * 4;
        let to = row * row_bytes;
        out[to..to + row_bytes].copy_from_slice(&rgba[from..from + row_bytes]);
    }
    out
}
fn ensure_skin_base_rgb(
    cache: &mut Cache,
    base_strengths: &[f32],
    strict_upstream: bool,
) -> Result<bool> {
    let w = cache.base.width as usize;
    let h = cache.base.height as usize;
    let len = w.saturating_mul(h).saturating_mul(3);
    if len == 0 || len.saturating_mul(4) > DELTA_MEMORY_BYTES {
        cache.skin_base_rgb = None;
        return Ok(false);
    }
    if let Some((up, buf)) = &cache.skin_base_rgb {
        if up.as_slice() == base_strengths && buf.len() == len {
            return Ok(true);
        }
    }
    let mut rgb = vec![0.0f32; len];
    let inv = 1.0f32 / 255.0;
    const CHUNK_PX: usize = 8192;
    rgb.par_chunks_mut(CHUNK_PX * 3)
        .zip(cache.base.rgba.par_chunks(CHUNK_PX * 4))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk.chunks_exact_mut(3).zip(src_chunk.chunks_exact(4)) {
                dst[0] = src[0] as f32 * inv;
                dst[1] = src[1] as f32 * inv;
                dst[2] = src[2] as f32 * inv;
            }
        });
    if base_strengths.iter().any(|&d| d != 0.0) {
        let base_n = base_strengths.len().min(3);
        apply_full_stages_inner(
            &mut rgb,
            &mut cache.stages[..base_n],
            &mut cache.skin_masks,
            &base_strengths[..base_n],
            0,
            strict_upstream,
        )?;
    }
    cache.skin_base_rgb = Some((base_strengths.to_vec(), rgb));
    Ok(true)
}
fn ensure_composed_l2(
    cache: &mut Cache,
    strengths: [f32; COUNT],
    wocan_keep: f32,
    feature_upstream: &[f32],
    strict_upstream: bool,
) -> Result<Vec<u8>> {
    let wocan_q = (wocan_keep.clamp(0.0, 1.0) * 1000.0).round() as u32;
    if let Some((cached_strengths, cached_wocan, cached_rgba)) = &cache.composed_l2 {
        if *cached_strengths == strengths
            && *cached_wocan == wocan_q
            && cached_rgba.len() == cache.base.rgba.len()
        {
            return Ok(cached_rgba.clone());
        }
    }
    let has_mem_base = ensure_skin_base_rgb(cache, &strengths[..3], strict_upstream)?;
    let composed = if has_mem_base {
        let mut rgb = cache.skin_base_rgb.as_ref().unwrap().1.clone();
        apply_sparse_stages(
            &mut rgb,
            cache.base.width as usize,
            &cache.stages[3..],
            &strengths[3..],
            wocan_keep,
            feature_upstream,
            strict_upstream,
        )?;
        let mut out = cache.base.rgba.clone();
        const CHUNK_PX: usize = 8192;
        out.par_chunks_mut(CHUNK_PX * 4)
            .zip(rgb.par_chunks(CHUNK_PX * 3))
            .for_each(|(out_chunk, src_chunk)| {
                for (pixel, src) in out_chunk.chunks_exact_mut(4).zip(src_chunk.chunks_exact(3)) {
                    pixel[0] = (src[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[1] = (src[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[2] = (src[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            });
        out
    } else {
        compose_sized(
            &cache.base.rgba,
            cache.base.width as usize,
            &mut cache.stages,
            &mut cache.skin_masks,
            strengths,
            wocan_keep,
        )?
    };
    if composed.len() <= L2_COMPOSED_CACHE_MAX_BYTES {
        cache.composed_l2 = Some((strengths, wocan_q, composed.clone()));
    } else {
        cache.composed_l2 = None;
    }
    Ok(composed)
}
