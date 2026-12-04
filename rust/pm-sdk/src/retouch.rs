use super::*;
use pm_ai::retouch_endpoint::{RetouchEndpointModel, RetouchPreset, SourceRgb};
use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};

#[path = "retouch_features.rs"]
mod features;
pub(crate) use features::{features_enabled, features_enabled_with_dir, validate_feature_geometry};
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
    pub(crate) fn insert_feature_delta(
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
impl Session {
    pub(crate) fn render_retouch_models(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
    ) -> Result<Frame> {
        self.render_retouch_models_with_mode(recipe, params, view, false)
    }
    pub(crate) fn render_retouch_models_with_mode(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
    ) -> Result<Frame> {
        let started = Instant::now();
        self.cancel.check()?;
        let path = self.current_path.as_ref().context("no photo loaded")?;
        if Some(source_stamp(path)?) != self.source_stamp {
            bail!("source changed since open; reopen before retouch");
        }
        let dir = self.config.retouch_models_dir.clone();
        let strengths = degrees_with_dir(params, dir.as_deref());
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        let any_features = strengths[3..].iter().any(|&d| d != 0.0);
        let hyq_active = strengths[13] > 0.0;
        let qyg_active = strengths[38] > 0.0;
        let wocan_keep = (params.retouch_wocan_keep / 100.0).clamp(0.0, 1.0);
        let makeup_protect = params.makeup_protect > 0.5;
        if any_enabled && dir.is_none() {
            bail!("AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports");
        }
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(params)?;
        let canvas = match view {
            View::Preview | View::Comparison => preview_extent(full_w, full_h),
            _ => (full_w, full_h),
        };
        let slot = view.slot();
        let revision = self.retouch_revision.load(Ordering::Acquire);
        let l1_p = l1_params(params);
        let mp_flag = u8::from(makeup_protect);
        let l1_key_str = l1_cache_key(&l1_p, recipe.dcp_profile_path.as_deref())?;
        let non_face_l1_key = format!(
            "{revision}:{mp_flag}:{}",
            l1_cache_key(&non_face_l1_params(params), recipe.dcp_profile_path.as_deref())?
        );
        let (x, y, width, height) = match view {
            View::Full => (0, 0, full_w, full_h),
            View::Preview | View::Comparison => {
                let (w, h) = preview_extent(full_w, full_h);
                (0, 0, w, h)
            }
            View::Region {
                x,
                y,
                width,
                height,
            } => {
                // Only expand by HALO per active whole-image tiled stage so single-stage
                // presets (e.g. blemish only) avoid 3x padding overhead. Feature stages (3..41)
                // project cached 512x512 ROI deltas directly onto this clipped region instead of
                // ballooning the region bbox to cover whole-head/body ROIs.
                let tiled = &strengths[..3];
                let layers = tiled.iter().filter(|&&d| d != 0.0).count() as u32;
                let context = HALO * layers;
                let left = x.saturating_sub(context) / 16 * 16;
                let top = y.saturating_sub(context) / 16 * 16;
                (
                    left,
                    top,
                    (x + width + context).min(full_w) - left,
                    (y + height + context).min(full_h) - top,
                )
            }
        };
        let key = format!("{revision}:{mp_flag}:{x}:{y}:{width}:{height}:{l1_key_str}");
        let geom_key = format!(
            "{mp_flag}:{}",
            geometry_cache_key(&l1_p, revision, recipe.dcp_profile_path.as_deref())?
        );
        let mask_key = format!(
            "{revision}:{mp_flag}:{}:{}:{}:{}:{}:{}:{:?}",
            params.active_face.to_bits(),
            u8::from(features::shape_warp_active(params)),
            x,
            y,
            width,
            height,
            params.crop
        );
        let has_l3 = recipe_has_l3_grading(recipe, params, hyq_active, qyg_active)?;
        let feature_up_ref = feature_upstream_for_view(&strengths, 3, view);
        let stages_ready = |c: &Cache| {
            strengths.iter().enumerate().all(|(i, &d)| {
                if d == 0.0 {
                    return true;
                }
                if interactive && c.stages[i].is_some() {
                    return true;
                }
                let expected = feature_upstream_for_view(&strengths, i, view);
                stage_matches(&c.stages[i], &expected)
            })
        };
        let exact_pos = match view {
            View::Region { .. } => self.retouch.region_caches.iter().position(|c| c.key == key),
            _ => self.retouch.caches[slot]
                .as_ref()
                .filter(|c| c.key == key)
                .map(|_| 0),
        };
        // Fast interactive L1-geometry drag path: while dragging faceSlim/hegu/eyeSize/bodySlim/crop
        // on Preview or zoomed Region with AI retouch active, render the live GPU-warped frame
        // immediately (~15-35ms) instead of blocking the UI by re-running 15+ ONNX models on every
        // drag tick. Only trigger when L1 geometry actually changed from the cached preview/region
        // so panning/zooming into a new Region tile with the same L1 geometry still renders exact AI.
        let l1_geom_changed = match view {
            View::Region { .. } => {
                self.retouch.caches[0]
                    .as_ref()
                    .is_some_and(|c| c.geom_key != geom_key)
                    || self
                        .retouch
                        .region_caches
                        .last()
                        .is_some_and(|c| c.geom_key != geom_key)
            }
            View::Preview | View::Comparison => self.retouch.caches[slot]
                .as_ref()
                .is_some_and(|c| c.key != key),
            View::Full => false,
        };
        if interactive && exact_pos.is_none() && l1_geom_changed {
            let mut l3_p = *params;
            if hyq_active {
                l3_p.dark_circle = 0.0;
            }
            if qyg_active {
                l3_p.deoil = 0.0;
            }
            if has_l3 {
                apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            }
            let mut live = run_with_renderer_retry(self, &l3_p, |engine| match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } => render_base_region(engine, ox, oy, rw, rh, &l3_p),
                _ => engine.render_rgba(width, height, &l3_p),
            })?;
            live.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            return Ok(live);
        }
        // For zoomed Region tiles with feature stages (3..41), prewarm the shared 512x512
        // feature deltas via View::Preview once so region tiles stay tiny and seamless without
        // running multi-megapixel tiled U-Nets across the entire head/body bbox.
        if matches!(view, View::Region { .. }) && any_features {
            let missing_feature_delta = (3..COUNT).any(|i| {
                strengths[i] != 0.0
                    && !self
                        .retouch
                        .feature_delta_cache
                        .contains_key(&feature_delta_key(&geom_key, &strengths, i))
            });
            if missing_feature_delta {
                let _ = self.render_retouch_models_with_mode(recipe, params, View::Preview, false)?;
            }
        }
        if let Some(pos) = exact_pos {
            if matches!(view, View::Region { .. }) && pos + 1 < self.retouch.region_caches.len() {
                let item = self.retouch.region_caches.remove(pos);
                self.retouch.region_caches.push(item);
            }
        } else {
            // For zoomed region sub-rects covered by an existing neutral L1+L2 tile,
            // reuse the containing tile's cached ONNX/L2 output directly (L1/L2 are L3-invariant).
            let contain_idx = match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } => self.retouch.region_caches.iter().rposition(|c| {
                    c.geom_key == geom_key
                        && c.origin[0] <= ox
                        && c.origin[1] <= oy
                        && c.origin[0] + c.base.width >= ox + rw
                        && c.origin[1] + c.base.height >= oy + rh
                        && stages_ready(c)
                }),
                _ => None,
            };
            if let Some(idx) = contain_idx {
                let (cx, cy, l2_rgba, base_l1_w, base_l1_h, base_l1_rgba) = {
                    let cache = &mut self.retouch.region_caches[idx];
                    let l2 = ensure_composed_l2(cache, strengths, wocan_keep, &feature_up_ref, !interactive)?;
                    (
                        cache.origin[0],
                        cache.origin[1],
                        l2,
                        cache.base.width,
                        cache.base.height,
                        cache.base.rgba.clone(),
                    )
                };
                let View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } = view
                else {
                    unreachable!()
                };
                let mut l3_p = *params;
                if hyq_active {
                    l3_p.dark_circle = 0.0;
                }
                if qyg_active {
                    l3_p.deoil = 0.0;
                }
                let mut out = if has_l3 {
                    let live_l3 = run_with_renderer_retry(self, &l3_p, |engine| {
                        render_base_region(engine, ox, oy, rw, rh, &l3_p)
                    })?;
                    self.cancel.check()?;
                    let base_frame = Frame {
                        width: base_l1_w,
                        height: base_l1_h,
                        rgba: base_l1_rgba,
                        gpu_ms: 0.0,
                        mip: 0,
                    };
                    transfer_l3_after_l2(&base_frame, &l2_rgba, [ox - cx, oy - cy], live_l3)?
                } else {
                    Frame {
                        width: rw,
                        height: rh,
                        rgba: crop_rgba_slice(&l2_rgba, base_l1_w, [ox - cx, oy - cy, rw, rh]),
                        gpu_ms: 0.0,
                        mip: 0,
                    }
                };
                out.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
                return Ok(out);
            }
            // Carry over crop/mask-invariant semantic caches (features, skin_masks, roi_masks)
            // across face/body warp slider adjustments so geometry settles skip CPU mask rebuild.
            // When only face-local warp sliders changed (non_face_l1_key matches), also carry over
            // body/hand/hair/clothes feature stages without re-running those ONNX models.
            let carried = if !matches!(view, View::Region { .. }) {
                self.retouch.caches[slot]
                    .take()
                    .filter(|old| old.mask_key == mask_key)
            } else {
                self.retouch
                    .region_caches
                    .iter()
                    .rposition(|old| old.mask_key == mask_key)
                    .map(|idx| self.retouch.region_caches.remove(idx))
            };
            self.notify("render", "retouch-base", 0.1);
            if has_l3 {
                let neutral_curves = Recipe::default().curves;
                let empty_local = HashMap::new();
                apply_curves_if_changed(self, &neutral_curves, &empty_local)?;
            }
            let base = run_with_renderer_retry(self, &l1_p, |engine| match view {
                View::Full => engine.export_rgba(&l1_p),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l1_p),
                View::Region { .. } => render_base_region(engine, x, y, width, height, &l1_p),
            })?;
            self.cancel.check()?;
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let (carried_features, carried_skin_masks, carried_roi_masks) = match carried {
                Some(mut old) => {
                    if old.non_face_l1_key == non_face_l1_key {
                        for i in 3..COUNT {
                            if is_non_face_feature_stage(i) && old.stages[i].is_some() {
                                carried_stages[i] = old.stages[i].take();
                                if matches!(view, View::Preview | View::Comparison) {
                                    let old_dk = feature_delta_key(&old.geom_key, &strengths, i);
                                    if let Some(d) = self.retouch.feature_delta_cache.get(&old_dk).cloned() {
                                        self.retouch.insert_feature_delta(
                                            feature_delta_key(&geom_key, &strengths, i),
                                            d,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    (old.features, old.skin_masks, old.roi_masks)
                }
                None => (None, [None, None], HashMap::new()),
            };
            let entry = Cache {
                key,
                geom_key: geom_key.clone(),
                mask_key,
                non_face_l1_key,
                origin: [x, y],
                base,
                stages: carried_stages,
                features: carried_features,
                skin_masks: carried_skin_masks,
                composed_l2: None,
                skin_base_rgb: None,
                roi_inputs_upstream: Vec::new(),
                roi_inputs: HashMap::new(),
                roi_masks: carried_roi_masks,
            };
            match view {
                View::Region { .. } => {
                    if self.retouch.region_caches.len() >= REGION_CACHE_LIMIT {
                        self.retouch.region_caches.remove(0);
                    }
                    self.retouch.region_caches.push(entry);
                }
                _ => {
                    self.retouch.caches[slot] = Some(entry);
                }
            }
        }
        // Lazily initialize semantic feature context ONLY when this cache lacks one.
        if self.retouch.cache_mut(view).unwrap().features.is_none() {
            let feature_context = if any_features {
                Some(features::Context::new(
                    self.analysis.clone().context("局部精修模型需要人像蒙版分析")?,
                    params,
                    canvas,
                )?)
            } else if any_enabled {
                self.analysis
                    .clone()
                    .and_then(|analysis| features::Context::new(analysis, params, canvas).ok())
            } else {
                None
            };
            if let Some(mut context) = feature_context {
                let cache = self.retouch.cache_mut(view).unwrap();
                context.origin = [x, y];
                cache.features = Some(context);
            }
        }
        {
            let cache = self.retouch.cache_mut(view).unwrap();
            let need_all = (strengths[0] != 0.0 || strengths[1] != 0.0) && cache.skin_masks[0].is_none();
            let need_face = strengths[2] != 0.0 && cache.skin_masks[1].is_none();
            if (need_all || need_face) && cache.features.is_some() {
                let [all_m, face_m] = cache.features.as_ref().unwrap().build_skin_masks(
                    cache.base.width,
                    cache.base.height,
                    params.active_face,
                    need_all,
                    need_face,
                )?;
                if need_all {
                    cache.skin_masks[0] = all_m;
                }
                if need_face {
                    cache.skin_masks[1] = face_m;
                }
            }
        }
        for (i, degree) in strengths.into_iter().enumerate() {
            let expected_up = feature_upstream_for_view(&strengths, i, view);
            if degree == 0.0
                || stage_matches(&self.retouch.cache_mut(view).unwrap().stages[i], &expected_up)
                || (interactive && self.retouch.cache_mut(view).unwrap().stages[i].is_some())
            {
                continue;
            }
            if i >= 3 && matches!(view, View::Region { .. }) {
                let dkey = feature_delta_key(&geom_key, &strengths, i);
                if let Some(cached_deltas) = self.retouch.feature_delta_cache.get(&dkey).cloned() {
                    let cache = self.retouch.region_caches.last_mut().unwrap();
                    cache.stages[i] = None;
                    cache.composed_l2 = None;
                    let patches = features::sparse_deltas_from_cached(
                        cache,
                        i,
                        &cached_deltas,
                        &self.cancel,
                    )?;
                    self.cancel.check()?;
                    cache.stages[i] = Some(Stage {
                        upstream: expected_up.to_vec(),
                        data: StageData::Sparse(patches),
                    });
                    continue;
                }
            }
            self.configure_ai_runtime()?;
            if self.retouch.models[i].is_none() {
                let paths = pm_ai::model_paths::resolve_retouch_paths(
                    dir.as_ref().unwrap(),
                    PRESETS[i].key(),
                );
                self.retouch.models[i] = Some(
                    RetouchEndpointModel::new_accelerated(PRESETS[i], paths)
                    .with_context(|| format!("load retouch model {}", PRESETS[i].key()))?,
                );
            }
            self.ai_remove.unload_heavy_models();
            self.retouch.touch_model(i);
            self.notify("render", PRESETS[i].key(), 0.2 + (i as f32 / COUNT as f32) * 0.7);
            let model = self.retouch.models[i].as_mut().unwrap();
            let cache = match view {
                View::Region { .. } => self.retouch.region_caches.last_mut().unwrap(),
                _ => self.retouch.caches[slot].as_mut().unwrap(),
            };
            cache.stages[i] = None;
            cache.composed_l2 = None;
            if i < 3 {
                cache.skin_base_rgb = None;
            }
            let mut exported_feature_deltas = None;
            let data = if i >= 3 {
                // Materialize shared `base + stages[0..3]` RGB once before running any feature models!
                ensure_skin_base_rgb(cache, &strengths[..3], !interactive)?;
                if cache.roi_inputs_upstream.as_slice() != &strengths[..3] {
                    cache.roi_inputs.clear();
                    cache.roi_inputs_upstream = strengths[..3].to_vec();
                }
                let (patches, cached_512) =
                    features::sparse_deltas(model, cache, i, &strengths, &self.cancel)?;
                if matches!(view, View::Preview | View::Comparison) {
                    exported_feature_deltas = Some(cached_512);
                }
                StageData::Sparse(patches)
            } else {
                StageData::Full(match view {
                        View::Preview | View::Comparison => {
                            let source = stage_input(
                                &cache.base,
                                &mut cache.stages[..i],
                                &mut cache.skin_masks,
                                &strengths[..i],
                                [0, 0, cache.base.width, cache.base.height],
                            )?;
                            Pixels::Memory(model.prepare(&source)?.endpoint().pixels().to_vec())
                        }
                        _ => {
                            let need_rect = match view {
                                View::Region {
                                    x: ox,
                                    y: oy,
                                    width: w,
                                    height: h,
                                } => {
                                    // Reserve HALO only for active downstream whole-image stages.
                                    let remaining = strengths[i + 1..3]
                                        .iter()
                                        .filter(|&&d| d != 0.0)
                                        .count() as u32;
                                    let future_halo = HALO * remaining;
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
                            let future_halo = if i < 2 {
                                let remaining = strengths[i + 1..3]
                                    .iter()
                                    .filter(|&&d| d != 0.0)
                                    .count() as u32;
                                HALO * remaining
                            } else {
                                0
                            };
                            let feature_rects = if any_features && matches!(view, View::Full) {
                                cache
                                    .features
                                    .as_ref()
                                    .map(|f| f.rects_for_strengths(&strengths))
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            tiled_endpoint(
                                model,
                                cache,
                                i,
                                &strengths,
                                need_rect,
                                future_halo,
                                &feature_rects,
                                &self.cancel,
                            )?
                        }
                    })
            };
            self.cancel.check()?;
            if let Some(cached_512) = exported_feature_deltas {
                self.retouch.insert_feature_delta(
                    feature_delta_key(&geom_key, &strengths, i),
                    cached_512,
                );
            }
            let cache = self.retouch.cache_mut(view).unwrap();
            cache.stages[i] = Some(Stage {
                upstream: expected_up.to_vec(),
                data,
            });
        }
        let (cache_origin, base_w, base_h, base_rgba, l2_rgba) = {
            let cache = self.retouch.cache_mut(view).unwrap();
            let l2 = ensure_composed_l2(cache, strengths, wocan_keep, &feature_up_ref, !interactive)?;
            (
                cache.origin,
                cache.base.width,
                cache.base.height,
                if has_l3 {
                    cache.base.rgba.clone()
                } else {
                    Vec::new()
                },
                l2,
            )
        };
        if has_l3 {
            let mut l3_p = *params;
            if hyq_active {
                l3_p.dark_circle = 0.0;
            }
            if qyg_active {
                l3_p.deoil = 0.0;
            }
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let live_l3 = run_with_renderer_retry(self, &l3_p, |engine| match view {
                View::Full => engine.export_rgba(&l3_p),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l3_p),
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => render_base_region(engine, ox, oy, w, h, &l3_p),
            })?;
            self.cancel.check()?;
            let l2_offset = match view {
                View::Region { x: ox, y: oy, .. } => [ox - cache_origin[0], oy - cache_origin[1]],
                _ => [0, 0],
            };
            let base_frame = Frame {
                width: base_w,
                height: base_h,
                rgba: base_rgba,
                gpu_ms: 0.0,
                mip: 0,
            };
            let mut out = transfer_l3_after_l2(&base_frame, &l2_rgba, l2_offset, live_l3)?;
            out.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(out)
        } else {
            let gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => Frame {
                    width: w,
                    height: h,
                    rgba: crop_rgba_slice(&l2_rgba, base_w, [ox - cache_origin[0], oy - cache_origin[1], w, h]),
                    gpu_ms,
                    mip: 0,
                },
                _ => Frame {
                    width: base_w,
                    height: base_h,
                    rgba: l2_rgba,
                    gpu_ms,
                    mip: 0,
                },
            })
        }
    }
}

fn render_base_region(
    engine: &ProductHalideEngine,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if pm_render_contract::RenderExtent::preview(width, height).is_ok() {
        return engine.render_region_rgba(x, y, width, height, params);
    }
    let mut rgba = vec![0; width as usize * height as usize * 4];
    let mut gpu_ms = 0.0;
    for top in (0..height).step_by(1024) {
        for left in (0..width).step_by(1024) {
            let tile = engine.render_region_rgba(
                x + left,
                y + top,
                (width - left).min(1024),
                (height - top).min(1024),
                params,
            )?;
            gpu_ms += tile.gpu_ms;
            for row in 0..tile.height {
                let to = ((top + row) as usize * width as usize + left as usize) * 4;
                let from = row as usize * tile.width as usize * 4;
                rgba[to..to + tile.width as usize * 4]
                    .copy_from_slice(&tile.rgba[from..from + tile.width as usize * 4]);
            }
        }
    }
    Ok(Frame {
        width,
        height,
        rgba,
        gpu_ms,
        mip: 0,
    })
}
fn stage_matches(stage: &Option<Stage>, upstream: &[f32]) -> bool {
    stage.as_ref().is_some_and(|s| s.upstream == upstream)
}
fn mix_stage(source: &mut [f32], endpoint: &[f32], degree: f32) {
    for (s, &e) in source.iter_mut().zip(endpoint) {
        *s = if degree == 100.0 {
            e
        } else {
            (*s + (e - *s) * (degree / 100.0)).clamp(0.0, 1.0)
        };
    }
}
fn apply_full_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages_inner(source, stages, skin_masks, strengths, offset, true)
}
fn apply_full_stages_inner(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
    strict_upstream: bool,
) -> Result<()> {
    let mut disk_endpoint = Vec::new();
    let mut disk_mask = Vec::new();
    for (i, degree) in strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = stages[i]
            .as_mut()
            .context("missing retouch stage endpoint")?;
        if strict_upstream {
            let expected = stage_upstream(strengths, i);
            anyhow::ensure!(
                stage.upstream.as_slice() == expected,
                "stale downstream retouch endpoint"
            );
        }
        let StageData::Full(ep) = &mut stage.data else {
            continue;
        };
        let ep_slice: &[f32] = match ep {
            Pixels::Memory(v) => {
                anyhow::ensure!(
                    offset <= v.len() && source.len() <= v.len() - offset,
                    "retouch delta read outside extent"
                );
                &v[offset..offset + source.len()]
            }
            Pixels::Disk { .. } => {
                disk_endpoint.resize(source.len(), 0.0);
                ep.read(offset, &mut disk_endpoint)?;
                &disk_endpoint
            }
        };
        let deg = degree / 100.0;
        if let Some(mask) = match i {
            0 | 1 => skin_masks[0].as_mut(),
            2 => skin_masks[1].as_mut(),
            _ => None,
        } {
            let mask_off = offset / 3;
            let mask_len = source.len() / 3;
            let m_slice: &[f32] = match mask {
                Pixels::Memory(v) => {
                    anyhow::ensure!(
                        mask_off <= v.len() && mask_len <= v.len() - mask_off,
                        "retouch mask read outside extent"
                    );
                    &v[mask_off..mask_off + mask_len]
                }
                Pixels::Disk { .. } => {
                    disk_mask.resize(mask_len, 0.0);
                    mask.read(mask_off, &mut disk_mask)?;
                    &disk_mask
                }
            };
            const CHUNK_PX: usize = 8192;
            source
                .par_chunks_mut(CHUNK_PX * 3)
                .zip(ep_slice.par_chunks(CHUNK_PX * 3))
                .zip(m_slice.par_chunks(CHUNK_PX))
                .for_each(|((s_chunk, e_chunk), m_chunk)| {
                    for ((s, e), &m) in s_chunk
                        .chunks_exact_mut(3)
                        .zip(e_chunk.chunks_exact(3))
                        .zip(m_chunk)
                    {
                        if m > 0.0 {
                            let ratio = (deg * m).clamp(0.0, 1.0);
                            s[0] = (s[0] + (e[0] - s[0]) * ratio).clamp(0.0, 1.0);
                            s[1] = (s[1] + (e[1] - s[1]) * ratio).clamp(0.0, 1.0);
                            s[2] = (s[2] + (e[2] - s[2]) * ratio).clamp(0.0, 1.0);
                        }
                    }
                });
        } else if degree == 100.0 {
            source.copy_from_slice(ep_slice);
        } else {
            const CHUNK_F: usize = 16384;
            source
                .par_chunks_mut(CHUNK_F)
                .zip(ep_slice.par_chunks(CHUNK_F))
                .for_each(|(s_chunk, e_chunk)| {
                    for (s, &e) in s_chunk.iter_mut().zip(e_chunk) {
                        *s = (*s + (e - *s) * deg).clamp(0.0, 1.0);
                    }
                });
        }
    }
    Ok(())
}
fn apply_sparse_stages(
    rgb: &mut [f32],
    width: usize,
    feature_stages: &[Option<Stage>],
    feature_strengths: &[f32],
    wocan_keep: f32,
    base_upstream: &[f32],
    strict_upstream: bool,
) -> Result<()> {
    let wk = wocan_keep.clamp(0.0, 1.0);
    for (rel_i, degree) in feature_strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = feature_stages[rel_i]
            .as_ref()
            .context("missing retouch stage endpoint")?;
        if strict_upstream {
            anyhow::ensure!(
                stage.upstream.as_slice() == base_upstream,
                "stale downstream retouch endpoint"
            );
        }
        let StageData::Sparse(patches) = &stage.data else {
            continue;
        };
        let deg = degree / 100.0;
        for patch in patches {
            let [l, t, r, b] = patch.rect;
            let pw = (r - l) as usize;
            let ph = (b - t) as usize;
            if pw == 0 || ph == 0 {
                continue;
            }
            let row_stride = width * 3;
            let l_off = l as usize * 3;
            let delta = &patch.delta;
            if let Some(bmask) = &patch.body_mask {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    let m_row = ly * pw;
                    for lx in 0..pw {
                        let m = bmask[m_row + lx];
                        let denom = (2.0 * m).clamp(0.0, 1.0);
                        if denom > 0.0 {
                            let ratio = (2.0 * m * deg).clamp(0.0, 1.0) / denom;
                            let d = lx * 3;
                            let s = src_row + d;
                            dst[d] = (dst[d] + delta[s] * ratio).clamp(0.0, 1.0);
                            dst[d + 1] = (dst[d + 1] + delta[s + 1] * ratio).clamp(0.0, 1.0);
                            dst[d + 2] = (dst[d + 2] + delta[s + 2] * ratio).clamp(0.0, 1.0);
                        }
                    }
                }
            } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    let w_row = ly * pw;
                    for lx in 0..pw {
                        let d = lx * 3;
                        let s = src_row + d;
                        let dr = delta[s];
                        let dg = delta[s + 1];
                        let db = delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let keep_scale = (1.0 - wk * wmask[w_row + lx]).clamp(0.0, 1.0);
                            let eff = deg * keep_scale;
                            if eff > 0.0 {
                                dst[d] = (dst[d] + dr * eff).clamp(0.0, 1.0);
                                dst[d + 1] = (dst[d + 1] + dg * eff).clamp(0.0, 1.0);
                                dst[d + 2] = (dst[d + 2] + db * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            } else {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    for lx in 0..pw {
                        let d = lx * 3;
                        let s = src_row + d;
                        let dr = delta[s];
                        let dg = delta[s + 1];
                        let db = delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            dst[d] = (dst[d] + dr * deg).clamp(0.0, 1.0);
                            dst[d + 1] = (dst[d + 1] + dg * deg).clamp(0.0, 1.0);
                            dst[d + 2] = (dst[d + 2] + db * deg).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
fn apply_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages(source, stages, skin_masks, strengths, offset)
}
fn stage_input(
    base: &Frame,
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    rect: [u32; 4],
) -> Result<SourceRgb> {
    let [left, top, right, bottom] = rect;
    let w = (right - left) as usize;
    let mut rgb = Vec::with_capacity(w * (bottom - top) as usize * 3);
    for y in top..bottom {
        let start = (y as usize * base.width as usize + left as usize) * 4;
        let mut row: Vec<f32> = base.rgba[start..start + w * 4]
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_stages(
            &mut row,
            stages,
            skin_masks,
            strengths,
            (y as usize * base.width as usize + left as usize) * 3,
        )?;
        rgb.extend(row);
    }
    SourceRgb::new(w, (bottom - top) as usize, rgb)
}
fn block_has_active_mask(
    skin_mask: &Option<Pixels>,
    width: usize,
    height: usize,
    origin: [u32; 2],
    x: u32,
    y: u32,
    x_end: u32,
    y_end: u32,
    pad: u32,
    feature_rects: &[[u32; 4]],
) -> bool {
    let bx0 = x.saturating_sub(pad);
    let by0 = y.saturating_sub(pad);
    let bx1 = (x_end + pad).min(width as u32);
    let by1 = (y_end + pad).min(height as u32);
    let gx0 = origin[0] + bx0;
    let gy0 = origin[1] + by0;
    let gx1 = origin[0] + bx1;
    let gy1 = origin[1] + by1;
    if feature_rects
        .iter()
        .any(|r| r[2] > gx0 && r[0] < gx1 && r[3] > gy0 && r[1] < gy1)
    {
        return true;
    }
    let Some(Pixels::Memory(mask)) = skin_mask else {
        return true;
    };
    for py in by0 as usize..by1 as usize {
        let row = &mask[py * width + bx0 as usize..py * width + bx1 as usize];
        if row.iter().any(|&v| v > 0.0) {
            return true;
        }
    }
    false
}
fn tiled_endpoint(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    need_rect: Option<[u32; 4]>,
    future_halo: u32,
    feature_rects: &[[u32; 4]],
    cancel: &CancellationToken,
) -> Result<Pixels> {
    let (width, height) = (cache.base.width, cache.base.height);
    let n = (width as usize)
        .checked_mul(height as usize)
        .context("retouch extent overflow")?;
    anyhow::ensure!(
        cache.base.rgba.len() == n * 4,
        "retouch frame extent mismatch"
    );
    let mut pixels = Pixels::new(n * 3)?;
    let mask_idx = if stage == 2 { 1 } else { 0 };
    // Single-pass fast path for bounded zoomed regions (<= 2048x2048 padded pixels):
    // runs 1 seamless GPU inference pass instead of 9-16 overlapping 832x832 tiles.
    let [nl, nt, nr, nb] = need_rect.unwrap_or([0, 0, width, height]);
    let pad_l = nl.saturating_sub(HALO);
    let pad_t = nt.saturating_sub(HALO);
    let pad_r = (nr + HALO).min(width);
    let pad_b = (nb + HALO).min(height);
    let pad_area = (pad_r.saturating_sub(pad_l) as u64) * (pad_b.saturating_sub(pad_t) as u64);
    if nr > nl && nb > nt && pad_area <= (PREVIEW_EDGE as u64) * (PREVIEW_EDGE as u64) {
        cancel.check()?;
        let active = block_has_active_mask(
            &cache.skin_masks[mask_idx],
            width as usize,
            height as usize,
            cache.origin,
            nl,
            nt,
            nr,
            nb,
            future_halo,
            feature_rects,
        );
        if !active {
            let passthrough = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &mut cache.skin_masks,
                &strengths[..stage],
                [nl, nt, nr, nb],
            )?;
            let len = (nr - nl) as usize;
            let src = passthrough.pixels();
            for py in nt..nb {
                let from = (py - nt) as usize * len * 3;
                pixels.write(
                    (py as usize * width as usize + nl as usize) * 3,
                    &src[from..from + len * 3],
                )?;
            }
            return Ok(pixels);
        }
        let source = stage_input(
            &cache.base,
            &mut cache.stages[..stage],
            &mut cache.skin_masks,
            &strengths[..stage],
            [pad_l, pad_t, pad_r, pad_b],
        )?;
        let prepared = model.prepare(&source)?;
        let endpoint = prepared.endpoint().pixels();
        let tile_width = (pad_r - pad_l) as usize;
        let len = (nr - nl) as usize;
        for py in nt..nb {
            let from = ((py - pad_t) as usize * tile_width + (nl - pad_l) as usize) * 3;
            pixels.write(
                (py as usize * width as usize + nl as usize) * 3,
                &endpoint[from..from + len * 3],
            )?;
        }
        return Ok(pixels);
    }
    for y in (0..height).step_by(CORE as usize) {
        let y_end = (y + CORE).min(height);
        if let Some([_, nt, _, nb]) = need_rect {
            if y_end <= nt || y >= nb {
                continue;
            }
        }
        for x in (0..width).step_by(CORE as usize) {
            let x_end = (x + CORE).min(width);
            if let Some([nl, _, nr, _]) = need_rect {
                if x_end <= nl || x >= nr {
                    continue;
                }
            }
            cancel.check()?;
            let active = block_has_active_mask(
                &cache.skin_masks[mask_idx],
                width as usize,
                height as usize,
                cache.origin,
                x,
                y,
                x_end,
                y_end,
                future_halo,
                feature_rects,
            );
            if !active {
                let passthrough = stage_input(
                    &cache.base,
                    &mut cache.stages[..stage],
                    &mut cache.skin_masks,
                    &strengths[..stage],
                    [x, y, x_end, y_end],
                )?;
                let len = (x_end - x) as usize;
                let src = passthrough.pixels();
                for py in y..y_end {
                    let from = (py - y) as usize * len * 3;
                    pixels.write(
                        (py as usize * width as usize + x as usize) * 3,
                        &src[from..from + len * 3],
                    )?;
                }
                continue;
            }
            let rect @ [left, top, right, _] = tile_bounds(width, height, x, y);
            let source = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &mut cache.skin_masks,
                &strengths[..stage],
                rect,
            )?;
            let prepared = model.prepare(&source)?;
            let endpoint = prepared.endpoint().pixels();
            let tile_width = (right - left) as usize;
            let len = x_end as usize - x as usize;
            for py in y..y_end {
                let from = ((py - top) as usize * tile_width + (x - left) as usize) * 3;
                pixels.write(
                    (py as usize * width as usize + x as usize) * 3,
                    &endpoint[from..from + len * 3],
                )?;
            }
        }
    }
    Ok(pixels)
}
fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
}
fn compose_sized<const N: usize>(
    base: &[u8],
    width: usize,
    stages: &mut [Option<Stage>; N],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: [f32; N],
    wocan_keep: f32,
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid retouch RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    let wk = wocan_keep.clamp(0.0, 1.0);
    let height = (base.len() / 4) / width.max(1);
    let base_n = N.min(3);
    for y in 0..height {
        let row_start = y * width;
        let byte_start = row_start * 4;
        let chunk = &mut out[byte_start..byte_start + width * 4];
        let mut rgb: Vec<f32> = chunk
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_full_stages(
            &mut rgb,
            &mut stages[..base_n],
            skin_masks,
            &strengths[..base_n],
            row_start * 3,
        )?;
        // Also apply any active sparse feature patches intersecting row `y`
        for (rel_i, degree) in strengths[base_n..].iter().copied().enumerate() {
            anyhow::ensure!(
                degree.is_finite() && (0.0..=100.0).contains(&degree),
                "invalid retouch degree"
            );
            if degree == 0.0 {
                continue;
            }
            let stage = stages[base_n + rel_i]
                .as_ref()
                .context("missing retouch stage endpoint")?;
            anyhow::ensure!(
                stage.upstream.as_slice() == &strengths[..base_n],
                "stale downstream retouch endpoint"
            );
            let StageData::Sparse(patches) = &stage.data else {
                continue;
            };
            let deg = degree / 100.0;
            let yu = y as u32;
            for patch in patches {
                let [l, t, r, b] = patch.rect;
                if yu < t || yu >= b {
                    continue;
                }
                let ly = (yu - t) as usize;
                let pw = (r - l) as usize;
                let src_row = ly * pw * 3;
                if let Some(bmask) = &patch.body_mask {
                    let m_row = ly * pw;
                    for lx in 0..pw {
                        let m = bmask[m_row + lx];
                        let denom = (2.0 * m).clamp(0.0, 1.0);
                        if denom > 0.0 {
                            let ratio = (2.0 * m * deg).clamp(0.0, 1.0) / denom;
                            let d = (l as usize + lx) * 3;
                            let s = src_row + lx * 3;
                            rgb[d] = (rgb[d] + patch.delta[s] * ratio).clamp(0.0, 1.0);
                            rgb[d + 1] = (rgb[d + 1] + patch.delta[s + 1] * ratio).clamp(0.0, 1.0);
                            rgb[d + 2] = (rgb[d + 2] + patch.delta[s + 2] * ratio).clamp(0.0, 1.0);
                        }
                    }
                } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
                    let w_row = ly * pw;
                    for lx in 0..pw {
                        let s = src_row + lx * 3;
                        let dr = patch.delta[s];
                        let dg = patch.delta[s + 1];
                        let db = patch.delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let eff = deg * (1.0 - wk * wmask[w_row + lx]).clamp(0.0, 1.0);
                            if eff > 0.0 {
                                let d = (l as usize + lx) * 3;
                                rgb[d] = (rgb[d] + dr * eff).clamp(0.0, 1.0);
                                rgb[d + 1] = (rgb[d + 1] + dg * eff).clamp(0.0, 1.0);
                                rgb[d + 2] = (rgb[d + 2] + db * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                } else {
                    for lx in 0..pw {
                        let s = src_row + lx * 3;
                        let dr = patch.delta[s];
                        let dg = patch.delta[s + 1];
                        let db = patch.delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let d = (l as usize + lx) * 3;
                            rgb[d] = (rgb[d] + dr * deg).clamp(0.0, 1.0);
                            rgb[d + 1] = (rgb[d + 1] + dg * deg).clamp(0.0, 1.0);
                            rgb[d + 2] = (rgb[d + 2] + db * deg).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        for (i, pixel) in chunk.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(out)
}
#[cfg(test)]
fn compose<const N: usize>(
    base: &[u8],
    stages: &mut [Option<Stage>; N],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: [f32; N],
) -> Result<Vec<u8>> {
    compose_sized(base, (base.len() / 4).max(1), stages, skin_masks, strengths, 0.0)
}
pub(crate) fn full_preview(w: u32, h: u32, options: PreviewOptions) -> bool {
    (options.max_width == 0 && options.max_height == 0)
        || (options.max_width >= w && options.max_height >= h)
}
pub(crate) fn fit_frame(frame: Frame, options: PreviewOptions) -> Frame {
    let cap_w = if options.max_width == 0 {
        pm_render_contract::MAX_PREVIEW_WIDTH
    } else {
        options.max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
    };
    let cap_h = if options.max_height == 0 {
        pm_render_contract::MAX_PREVIEW_HEIGHT
    } else {
        options
            .max_height
            .min(pm_render_contract::MAX_PREVIEW_HEIGHT)
    };
    if full_preview(frame.width, frame.height, options) {
        return frame;
    }
    let mut scale = (cap_w as f64 / frame.width as f64)
        .min(cap_h as f64 / frame.height as f64)
        .min(1.0);
    let pixels = frame.width as f64 * frame.height as f64 * scale * scale;
    if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
        scale *= (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
    }
    let (w, h) = (
        ((frame.width as f64 * scale).floor() as u32).max(1),
        ((frame.height as f64 * scale).floor() as u32).max(1),
    );
    if (w, h) == (frame.width, frame.height) {
        return frame;
    }
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let dw = w as usize;
    let dh = h as usize;
    let mut out = vec![0u8; dw * dh * 4];
    let mut x0s = Vec::with_capacity(dw);
    let mut x1s = Vec::with_capacity(dw);
    let mut xws = Vec::with_capacity(dw);
    let max_x = sw.saturating_sub(1);
    for dx in 0..dw {
        let fx = ((dx as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, max_x as f64);
        let ix = fx.floor() as usize;
        x0s.push(ix * 4);
        x1s.push((ix + 1).min(max_x) * 4);
        xws.push(((fx - ix as f64) * 256.0).round() as u32);
    }
    let max_y = sh.saturating_sub(1);
    let src = &frame.rgba;
    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, max_y as f64);
        let iy = fy.floor() as usize;
        let wy = ((fy - iy as f64) * 256.0).round() as u32;
        let iwy = 256 - wy;
        let row0 = iy * sw * 4;
        let row1 = (iy + 1).min(max_y) * sw * 4;
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let wx = xws[dx];
            let iwx = 256 - wx;
            let p00 = row0 + x0s[dx];
            let p10 = row0 + x1s[dx];
            let p01 = row1 + x0s[dx];
            let p11 = row1 + x1s[dx];
            let d = dst_row + dx * 4;
            for c in 0..4 {
                let top = src[p00 + c] as u32 * iwx + src[p10 + c] as u32 * wx;
                let bot = src[p01 + c] as u32 * iwx + src[p11 + c] as u32 * wx;
                out[d + c] = ((top * iwy + bot * wy + 32768) >> 16) as u8;
            }
        }
    }
    Frame {
        width: w,
        height: h,
        rgba: out,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}
#[cfg(test)]
pub(crate) fn crop_frame(frame: &Frame, x: u32, y: u32, w: u32, h: u32) -> Frame {
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for row in y..y + h {
        let start = (row as usize * frame.width as usize + x as usize) * 4;
        rgba.extend_from_slice(&frame.rgba[start..start + w as usize * 4]);
    }
    Frame {
        width: w,
        height: h,
        rgba,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cascade_uses_previous_mixed_result_and_preserves_alpha() {
        let base = vec![100, 120, 140, 17, 10, 20, 30, 255];
        let a = [120, 110, 140, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let b = [90, 115, 150, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let mut stages = [
            Some(Stage {
                upstream: vec![],
                data: StageData::Full(Pixels::Memory(a)),
            }),
            Some(Stage {
                upstream: vec![50.0],
                data: StageData::Full(Pixels::Memory(b)),
            }),
            None,
        ];
        let mut no_masks = [None, None];
        assert_eq!(compose(&base, &mut stages, &mut no_masks, [0.0; 3]).unwrap(), base);
        assert_eq!(
            compose(&base, &mut stages, &mut no_masks, [50.0, 100.0, 0.0]).unwrap(),
            vec![90, 115, 150, 17, 10, 20, 30, 255]
        );
        let frame = Frame {
            width: 2,
            height: 1,
            rgba: base.clone(),
            gpu_ms: 0.0,
            mip: 0,
        };
        let input = stage_input(&frame, &mut stages[..1], &mut no_masks, &[50.0], [0, 0, 2, 1]).unwrap();
        assert!((input.pixels()[0] - 110.0 / 255.0).abs() < 1e-7);
        assert!((input.pixels()[1] - 115.0 / 255.0).abs() < 1e-7);
        assert!(compose(&base, &mut stages, &mut no_masks, [25.0, 100.0, 0.0])
            .unwrap_err()
            .to_string()
            .contains("stale downstream"));
        assert!(compose(&base, &mut stages, &mut no_masks, [0.0, 0.0, 1.0]).is_err());
        assert!(compose(&base, &mut stages, &mut no_masks, [f32::NAN, 0.0, 0.0]).is_err());
    }
    #[test]
    fn stage_cache_tracks_only_earlier_strengths() {
        let first = Some(Stage {
            upstream: vec![],
            data: StageData::Full(Pixels::Memory(vec![0.5; 3])),
        });
        let last = Some(Stage {
            upstream: vec![30.0, 40.0],
            data: StageData::Full(Pixels::Memory(vec![0.5; 3])),
        });
        assert!(stage_matches(&first, &[]));
        assert!(stage_matches(&last, &[30.0, 40.0]));
        assert!(!stage_matches(&last, &[30.0, 41.0]));
        let params = AdjustParams {
            retouch_blemish: 30.0,
            retouch_textured: 40.0,
            retouch_neutral_gray: 50.0,
            ..AdjustParams::default()
        };
        assert_eq!(
            &degrees(&params)[..8],
            &[30.0, 40.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert!(degrees(&params)[8..].iter().all(|&d| d == 0.0));
        assert_eq!(
            &PRESETS[..8],
            &[
                RetouchPreset::Blemish,
                RetouchPreset::Textured,
                RetouchPreset::NeutralGray,
                RetouchPreset::Flw,
                RetouchPreset::FaceSkinUnify,
                RetouchPreset::BodyHLSmooth,
                RetouchPreset::BodyNeutralGray,
                RetouchPreset::EyeHxs,
            ]
        );
        // Verify eye-bag / silkworm-keep & beard screen-blend semantics.
        let eye_beard = AdjustParams {
            retouch_qyd: 80.0,
            retouch_wocan_keep: 100.0,
            retouch_huxu: 50.0,
            retouch_qhq: 50.0,
            retouch_quzhi: 100.0,
            ..AdjustParams::default()
        };
        let d = degrees(&eye_beard);
        assert_eq!(d[10], 100.0); // quzhi switch
        assert_eq!(d[14], 80.0); // qyd
        assert_eq!(d[15], 0.0); // qwc fully suppressed when wocan_keep == 100
        assert!((d[19] - 75.0).abs() < 1e-4); // qhq screen(50, 50) = 75
        assert!((d[20] - 50.0).abs() < 1e-4); // qhz screen(50, 0) = 50
    }
    #[test]
    fn large_endpoint_cache_spills_and_reads_without_precision_loss() {
        let mut disk = Pixels::new(DELTA_MEMORY_BYTES / 4 + 1).unwrap();
        assert!(matches!(disk, Pixels::Disk { .. }));
        let expected = [0.12345679, -0.0000001, 0.0, 1.0];
        disk.write(123, &expected).unwrap();
        let mut actual = [0.0; 4];
        disk.read(123, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(disk.read(disk.len(), &mut actual).is_err());
        assert!(disk.write(disk.len(), &expected).is_err());
    }
    #[test]
    fn preview_work_is_bounded_and_independent_of_the_viewport() {
        assert_eq!(preview_extent(8000, 12000), (1365, 2048));
        assert_eq!(preview_extent(577, 529), (577, 529));
        assert_ne!(View::Preview.slot(), View::Full.slot());
        assert_ne!(View::Preview.slot(), View::Comparison.slot());
        assert_ne!(
            View::Preview.slot(),
            View::Region {
                x: 0,
                y: 0,
                width: 1,
                height: 1
            }
            .slot()
        );
    }
    #[test]
    fn three_tier_l3_transfers_tone_wb_and_bw_over_cached_l2() -> Result<()> {
        let mut cache = Cache {
            key: "k".into(),
            geom_key: "g".into(),
            mask_key: "m".into(),
            non_face_l1_key: "nf".into(),
            origin: [0, 0],
            base: Frame {
                width: 3,
                height: 1,
                // pixel 0: neutral skin-like (160,120,100), pixel 1: untouched (80,90,100), pixel 2: saturated skin (180,100,80)
                rgba: vec![160, 120, 100, 255, 80, 90, 100, 255, 180, 100, 80, 255],
                gpu_ms: 0.0,
                mip: 0,
            },
            stages: std::array::from_fn(|_| None),
            features: None,
            skin_masks: [None, None],
            composed_l2: None,
            skin_base_rgb: None,
            roi_inputs_upstream: Vec::new(),
            roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        };
        // L2 retouch lifts blemish at pixel 0 and brightens pixel 2, leaves pixel 1 untouched
        cache.stages[0] = Some(Stage {
            upstream: vec![],
            data: StageData::Full(Pixels::Memory(vec![
                190.0 / 255.0,
                145.0 / 255.0,
                120.0 / 255.0,
                80.0 / 255.0,
                90.0 / 255.0,
                100.0 / 255.0,
                210.0 / 255.0,
                130.0 / 255.0,
                105.0 / 255.0,
            ])),
        });
        let mut strengths = [0.0f32; COUNT];
        strengths[0] = 100.0;
        let l2 = ensure_composed_l2(&mut cache, strengths, 0.0, &strengths[..3], true)?;
        assert!(cache.composed_l2.is_some());

        // Case 1: L3 darkening (-1.5 EV-ish), pixel 1 stays bit-identical to live_l3; pixel 0 scales proportionally
        let live_dark = Frame {
            width: 3,
            height: 1,
            rgba: vec![80, 60, 50, 255, 42, 48, 55, 255, 180, 100, 80, 255],
            gpu_ms: 0.0,
            mip: 0,
        };
        let out_dark = transfer_l3_after_l2(&cache.base, &l2, [0, 0], live_dark)?;
        assert_eq!(&out_dark.rgba[4..8], &[42, 48, 55, 255]);
        // Retouched pixel 0 must stay brighter than dark live_l3[0] yet darker than L2(190,145,120)
        assert!(out_dark.rgba[0] > 80 && out_dark.rgba[0] < 130);
        // Pixel 2 had L3 == L1 so it stays exact L2
        assert_eq!(&out_dark.rgba[8..12], &[210, 130, 105, 255]);

        // Case 2: L3 monochrome desaturation (R=G=B=110) must not leak colored blotches from L2
        let live_bw = Frame {
            width: 1,
            height: 1,
            rgba: vec![110, 110, 110, 255],
            gpu_ms: 0.0,
            mip: 0,
        };
        let out_bw = transfer_l3_after_l2(&cache.base, &l2, [2, 0], live_bw)?;
        assert_eq!(out_bw.rgba[0], out_bw.rgba[1]);
        assert_eq!(out_bw.rgba[1], out_bw.rgba[2]);
        Ok(())
    }
    #[test]
    fn full_requests_keep_the_same_extent_above_preview_caps() {
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 6000,
                max_height: 4000,
                neutral_compare: false
            }
        ));
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 0,
                max_height: 0,
                neutral_compare: false
            }
        ));
        assert!(!full_preview(6000, 4000, PreviewOptions::default()));
    }
    #[test]
    fn l1_cache_ignores_l3_color_tone_and_curves_but_tracks_geometry() {
        let mut a = Recipe::default();
        let mut b = Recipe::default();
        a.params.retouch_blemish = 100.0;
        b.params.exposure = 1.5;
        b.params.kelvin = 9500.0;
        b.params.shadows = -40.0;
        b.params.saturation = -80.0;
        b.curves[0][1].1 = 0.7;
        b.local_curves.insert(0, b.curves.clone());
        assert_eq!(
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref()).unwrap(),
        );
        assert!(recipe_has_l3_grading(&b, &b.params, false, false).unwrap());
        assert!(!recipe_has_l3_grading(&a, &a.params, false, false).unwrap());

        b.params.face_slim = 25.0;
        assert_ne!(
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref()).unwrap(),
        );
    }
    #[test]
    fn tiles_keep_global_pooling_grid_and_outer_image_edges() {
        for (w, h) in [(1, 1), (513, 529), (1151, 1739)] {
            for y in (0..h).step_by(CORE as usize) {
                for x in (0..w).step_by(CORE as usize) {
                    let [l, t, r, b] = tile_bounds(w, h, x, y);
                    assert_eq!(l % 16, 0);
                    assert_eq!(t % 16, 0);
                    assert!(l <= x && t <= y && r >= (x + CORE).min(w) && b >= (y + CORE).min(h));
                    assert!(r - l <= CORE + 2 * HALO && b - t <= CORE + 2 * HALO);
                }
            }
        }
    }
    #[test]
    fn region_and_fit_use_completed_frame_without_another_model_pass() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: (0..16).collect(),
            gpu_ms: 0.0,
            mip: 0,
        };
        assert_eq!(
            crop_frame(&frame, 1, 0, 1, 2).rgba,
            vec![4, 5, 6, 7, 12, 13, 14, 15]
        );
        let small = fit_frame(
            frame,
            PreviewOptions {
                max_width: 1,
                max_height: 1,
                neutral_compare: false,
            },
        );
        assert_eq!((small.width, small.height, small.rgba.len()), (1, 1, 4));
    }
}
