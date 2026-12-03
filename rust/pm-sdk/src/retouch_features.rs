use super::*;
use anyhow::Context as _;
use pm_ai::{analyzer::PhotoAnalysis, retouch_endpoint::SourceMask};
use pm_engine::crop::{CropFrame, SourceSize};

pub(crate) fn features_enabled(p: &AdjustParams) -> bool {
    degrees(p)[3..].iter().any(|&d| d != 0.0)
}
pub(crate) fn features_enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    degrees_with_dir(p, dir)[3..].iter().any(|&d| d != 0.0)
}
pub(super) fn shape_warp_active(p: &AdjustParams) -> bool {
    crate::masks::liquify_params_from_adjust(p).any_active()
        || p.long_legs != 0.0
        || p.body_height != 0.0
}
pub(crate) fn validate_feature_geometry(_p: &AdjustParams) -> Result<()> {
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MaskMode {
    Standard,
    StrictMole,
    IncludeLips,
    TeethDilated,
    HairDilated(usize),
    HairHalo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RoiMaskKey {
    rect: [u32; 4],
    edge: usize,
    slot: usize,
    semantic: usize,
    iris: bool,
    mode: MaskMode,
}

pub(super) struct CachedRoiMask {
    mask_512: SourceMask,
    preserved_512: Option<SourceMask>,
    any_nonzero: bool,
    /// Per-pixel allow gate (`1` = allowed, `0` = strictly protected) at exact ROI dimensions `(r-l)x(b-t)`.
    gate_roi: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Roi {
    rect: [u32; 4],
    slot: usize,
    semantic: usize,
    iris: bool,
    mode: MaskMode,
}
pub(super) struct Context {
    analysis: Arc<PhotoAnalysis>,
    crop: CropFrame,
    canvas: (u32, u32),
    pub(super) origin: [u32; 2],
    makeup_protect: bool,
    makeup_proxy: Vec<f32>,
    heads: Vec<Roi>,
    quzhi_heads: Vec<Roi>,
    lip_heads: Vec<Roi>,
    teeth_heads: Vec<Roi>,
    full_heads: Vec<Roi>,
    sxb_heads: Vec<Roi>,
    bodies: Vec<Roi>,
    body_blemish_rois: Vec<Roi>,
    upper_bodies: Vec<Roi>,
    hands: Vec<Roi>,
    eyes: Vec<Roi>,
    hairs: Vec<Roi>,
    hair_parts: Vec<Roi>,
    hair_strands: Vec<Roi>,
    hair_halos: Vec<Roi>,
    clothes: Vec<Roi>,
}
impl Context {
    pub(super) fn new(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        validate_feature_geometry(p)?;
        let expected = analysis.proxy_width as usize * analysis.proxy_height as usize * 68;
        anyhow::ensure!(
            expected > 0
                && analysis
                    .local_tone_bank
                    .as_ref()
                    .is_some_and(|b| b.len() == expected),
            "当前局部精修模型需要有效的人像语义蒙版，请重新执行AI分析"
        );
        let crop = p
            .crop
            .frame(SourceSize {
                width: analysis.source_width,
                height: analysis.source_height,
            })
            .map_err(|e| anyhow!(e))?;
        let makeup_protect = p.makeup_protect > 0.5;
        let makeup_proxy = if makeup_protect {
            build_makeup_protect_proxy(&analysis, p.active_face)
        } else {
            Vec::new()
        };
        let mut context = Self {
            analysis,
            crop,
            canvas,
            origin: [0, 0],
            makeup_protect,
            makeup_proxy,
            heads: vec![],
            quzhi_heads: vec![],
            lip_heads: vec![],
            teeth_heads: vec![],
            full_heads: vec![],
            sxb_heads: vec![],
            bodies: vec![],
            body_blemish_rois: vec![],
            upper_bodies: vec![],
            hands: vec![],
            eyes: vec![],
            hairs: vec![],
            hair_parts: vec![],
            hair_strands: vec![],
            hair_halos: vec![],
            clothes: vec![],
        };
        let warp_active = shape_warp_active(p);
        let head_exp = if warp_active { 1.55 } else { 1.4 };
        let full_head_exp = if warp_active { 1.95 } else { 1.8 };
        let hair_exp = if warp_active { 1.45 } else { 1.35 };
        let body_exp = if warp_active { 1.2 } else { 1.1 };
        // Single-pass scan over the semantic bank for all 4 slots and 4 needed classes (1,3,4,5),
        // replacing up to 28 redundant full-bank scans (~2.5 GB -> ~100 MB memory traffic).
        let raw_bounds = context.scan_semantic_bounds();
        let project_raw = |ctx: &Context, slot: usize, cls_idx: usize, exp: f64| -> Option<[u32; 4]> {
            let [l, t, r, b] = raw_bounds[slot][cls_idx];
            if r <= l || b <= t {
                return None;
            }
            let a = &ctx.analysis;
            let (w, h) = (a.proxy_width as f64, a.proxy_height as f64);
            ctx.project(
                [
                    l as f64 * a.source_width as f64 / w,
                    t as f64 * a.source_height as f64 / h,
                    r as f64 * a.source_width as f64 / w,
                    b as f64 * a.source_height as f64 / h,
                ],
                exp,
            )
        };
        for slot in 0..4 {
            let face_id = context.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
            if p.active_face >= 0.0 && face_id != p.active_face as i32 {
                continue;
            }
            if let Some(rect) = project_raw(&context, slot, 1, head_exp) {
                context.heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                context.quzhi_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::StrictMole,
                });
                context.lip_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::IncludeLips,
                });
                context.teeth_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 9,
                    iris: false,
                    mode: MaskMode::TeethDilated,
                });
            }
            if let Some(rect) = project_raw(&context, slot, 1, full_head_exp) {
                context.full_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 2,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            // Dedicated tighter submental ROI for double-chin (`sxb`, stage 22) matching FFHQ crop scale
            // (~1.42x centered slightly below FaceSkin so jawline + under-chin fill the 512x512 network).
            {
                let [l, t, r, b] = raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &context.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let shift_y = (sb - st) * 0.12;
                    let sxb_exp = if warp_active { 1.52 } else { 1.42 };
                    if let Some(rect) = context.project([sl, st + shift_y, sr, sb + shift_y], sxb_exp)
                    {
                        context.sxb_heads.push(Roi {
                            rect,
                            slot,
                            semantic: 2,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            if let Some(rect) = project_raw(&context, slot, 3, hair_exp) {
                context.hairs.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                context.hair_parts.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::HairDilated(4),
                });
                context.hair_strands.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::HairDilated(7),
                });
                context.hair_halos.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::HairHalo,
                });
            }
            if let Some(rect) = project_raw(&context, slot, 0, body_exp) {
                context.clothes.push(Roi {
                    rect,
                    slot,
                    semantic: 1,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let body_rect = project_raw(&context, slot, 2, body_exp);
            if let Some(rect) = body_rect {
                context.bodies.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let body_blemish_rects = context.body_blemish_rois_for_slot(slot);
            if !body_blemish_rects.is_empty() {
                for rect in body_blemish_rects {
                    context.body_blemish_rois.push(Roi {
                        rect,
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            } else if let Some(rect) = body_rect {
                context.body_blemish_rois.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let armpit_rects = context.armpit_rois_for_slot(slot, face_id);
            if !armpit_rects.is_empty() {
                for rect in armpit_rects {
                    context.upper_bodies.push(Roi {
                        rect,
                        slot,
                        semantic: 2,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            } else if let Some(rect) = body_rect {
                // Fallback when no pose shoulders are detected (e.g. tight close-up without head/pose).
                let bh = rect[3].saturating_sub(rect[1]);
                let upper_bottom =
                    (rect[1] + ((bh as f64 * 0.55).ceil() as u32).max(64)).min(rect[3]);
                context.upper_bodies.push(Roi {
                    rect: [rect[0], rect[1], rect[2], upper_bottom],
                    slot,
                    semantic: 2,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let hand_rects = context.hand_rois_for_slot(slot, face_id);
            if !hand_rects.is_empty() {
                for rect in hand_rects {
                    context.hands.push(Roi {
                        rect,
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            } else if let Some(rect) = body_rect {
                context.hands.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            if let Some(regions) = usize::try_from(face_id)
                .ok()
                .and_then(|id| context.analysis.context.faces.get(id))
                .and_then(|f| f.regions)
            {
                for [cx, cy, radius] in [regions.eye_l, regions.eye_r] {
                    if radius <= 0.0 {
                        continue;
                    }
                    // The current 106-landmark eye regions replace training's 68-point eye crop.
                    let r = radius as f64 * 2.0;
                    if let Some(rect) = context.project(
                        [
                            cx as f64 + 0.5 - r,
                            cy as f64 + 0.5 - r,
                            cx as f64 + 0.5 + r,
                            cy as f64 + 0.5 + r,
                        ],
                        1.0,
                    ) {
                        context.eyes.push(Roi {
                            rect,
                            slot,
                            semantic: 15,
                            iris: true,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
        }
        Ok(context)
    }
    pub(super) fn rects(&self, p: &AdjustParams) -> Vec<[u32; 4]> {
        self.rects_for_strengths(&degrees(p))
    }
    pub(super) fn rects_for_strengths(&self, strengths: &[f32; COUNT]) -> Vec<[u32; 4]> {
        (3..COUNT)
            .filter(|&i| strengths[i] != 0.0)
            .flat_map(|i| self.rois(i).iter().map(|roi| roi.rect))
            .collect()
    }
    fn rois(&self, stage: usize) -> &[Roi] {
        match stage {
            3 | 4 | 11 | 12 | 13 | 14 | 15 | 17 | 18 | 19 | 20 | 24 | 25 | 38 => &self.heads,
            10 => &self.quzhi_heads,
            16 => &self.lip_heads,
            26 | 27 => &self.teeth_heads,
            21 => &self.full_heads,
            22 => &self.sxb_heads,
            5 | 6 => &self.bodies,
            8 | 9 => &self.body_blemish_rois,
            23 => &self.upper_bodies,
            39 | 40 => &self.hands,
            7 => &self.eyes,
            28 => &self.hair_halos,
            29 | 30 | 31 | 34 | 35 => &self.hairs,
            32 => &self.hair_parts,
            33 => &self.hair_strands,
            36 | 37 => &self.clothes,
            _ => &[],
        }
    }
    /// Connected-component exposed body-skin ROIs (`BodySkin[4] \ AllFace[12]`) matching
    /// `prepare_exposed_skin_inputs.py` so arms, neck/chest, and legs are inferred at crisp
    /// local resolution rather than crushed inside one full-person bounding box.
    fn body_blemish_rois_for_slot(&self, slot: usize) -> Vec<[u32; 4]> {
        let a = &self.analysis;
        let Some(bank) = a.local_tone_bank.as_deref() else {
            return Vec::new();
        };
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        if pw == 0 || ph == 0 {
            return Vec::new();
        }
        let mut active = vec![false; pw * ph];
        for i in 0..pw * ph {
            let sbase = i * 68 + slot * 17;
            if bank[sbase + 4] > 24 && bank[sbase + 12] <= 24 {
                active[i] = true;
            }
        }
        let min_area = ((pw * ph) / 1500).max(20);
        let mut visited = vec![false; pw * ph];
        let mut queue = Vec::with_capacity(256);
        let mut comps: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for sy in 0..ph {
            for sx in 0..pw {
                let start = sy * pw + sx;
                if !active[start] || visited[start] {
                    continue;
                }
                visited[start] = true;
                queue.clear();
                queue.push((sx, sy));
                let mut head = 0usize;
                let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx + 1, sy + 1);
                while head < queue.len() {
                    let (cx, cy) = queue[head];
                    head += 1;
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx + 1);
                    y1 = y1.max(cy + 1);
                    let ny0 = cy.saturating_sub(1);
                    let ny1 = (cy + 1).min(ph - 1);
                    let nx0 = cx.saturating_sub(1);
                    let nx1 = (cx + 1).min(pw - 1);
                    for ny in ny0..=ny1 {
                        let row = ny * pw;
                        for nx in nx0..=nx1 {
                            let ni = row + nx;
                            if active[ni] && !visited[ni] {
                                visited[ni] = true;
                                queue.push((nx, ny));
                            }
                        }
                    }
                }
                if queue.len() >= min_area {
                    comps.push((queue.len(), x0, y0, x1, y1));
                }
            }
        }
        comps.sort_by(|a, b| b.0.cmp(&a.0));
        let sx_scale = a.source_width as f64 / pw as f64;
        let sy_scale = a.source_height as f64 / ph as f64;
        let src_max = (a.source_width.max(a.source_height) as f64).max(1.0);
        let mut rects = Vec::new();
        for (_, x0, y0, x1, y1) in comps.into_iter().take(4) {
            let sl = x0 as f64 * sx_scale;
            let st = y0 as f64 * sy_scale;
            let sr = x1 as f64 * sx_scale;
            let sb = y1 as f64 * sy_scale;
            let cw = (sr - sl).max(1.0);
            let ch = (sb - st).max(1.0);
            let oversized = cw.max(ch) > 0.42 * src_max || cw / ch > 1.9 || ch / cw > 1.9;
            if oversized && rects.len() <= 4 {
                if cw >= ch {
                    let mid0 = sl + cw * 0.58;
                    let mid1 = sl + cw * 0.42;
                    for sub_box in [[sl, st, mid0, sb], [mid1, st, sr, sb]] {
                        if let Some(rect) = self.project(sub_box, 1.25) {
                            rects.push(rect);
                        }
                    }
                } else {
                    let mid0 = st + ch * 0.58;
                    let mid1 = st + ch * 0.42;
                    for sub_box in [[sl, st, sr, mid0], [sl, mid1, sr, sb]] {
                        if let Some(rect) = self.project(sub_box, 1.25) {
                            rects.push(rect);
                        }
                    }
                }
            } else if let Some(rect) = self.project([sl, st, sr, sb], 1.35) {
                rects.push(rect);
            }
            if rects.len() >= 6 {
                break;
            }
        }
        rects
    }
    /// Pose-wrist-guided square hand/forearm ROIs matching `gen_batch3_pairs.py::detect_hand_crops` 1:1.
    fn hand_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
        let faces = &self.analysis.context.faces;
        let poses = &self.analysis.context.poses;
        if poses.is_empty() {
            return Vec::new();
        }
        let face_idx = usize::try_from(face_id).ok();
        let face_opt = face_idx.and_then(|id| faces.get(id));
        let pose = face_idx
            .and_then(|fid| poses.iter().find(|p| p.face_index == Some(fid)))
            .or_else(|| {
                face_opt
                    .and_then(|f| f.person_id)
                    .and_then(|pid| poses.iter().find(|p| p.person_id == pid))
            })
            .or_else(|| poses.iter().find(|p| p.person_id as usize == slot))
            .or_else(|| (poses.len() == 1 && slot == 0).then(|| &poses[0]));
        let Some(pose) = pose else {
            return Vec::new();
        };
        let kps = &pose.keypoints;
        let w = self.analysis.source_width as f64;
        let h = self.analysis.source_height as f64;
        let mut rects = Vec::new();
        // COCO-17: left (elbow=7, wrist=9), right (elbow=8, wrist=10)
        for (el_i, wr_i) in [(7usize, 9usize), (8usize, 10usize)] {
            let wr = kps[wr_i];
            let el = kps[el_i];
            if wr[2] < 0.35 || !wr[0].is_finite() || !wr[1].is_finite() {
                continue;
            }
            let (wx, wy) = (wr[0] as f64, wr[1] as f64);
            if wx < 0.0 || wy < 0.0 || wx >= w || wy >= h {
                continue;
            }
            let (cx, cy, rad) = if el[2] >= 0.25 && el[0].is_finite() && el[1].is_finite() {
                let vx = wx - el[0] as f64;
                let vy = wy - el[1] as f64;
                let forearm = vx.hypot(vy);
                if forearm < 16.0 {
                    continue;
                }
                (wx + 0.20 * vx, wy + 0.20 * vy, (forearm * 0.78).max(48.0))
            } else {
                (wx, wy, (w.min(h) * 0.14).max(48.0))
            };
            if let Some(rect) = self.project([cx - rad, cy - rad, cx + rad, cy + rad], 1.0) {
                rects.push(rect);
            }
        }
        rects
    }
    fn armpit_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
        let faces = &self.analysis.context.faces;
        let poses = &self.analysis.context.poses;
        if poses.is_empty() {
            return Vec::new();
        }
        let face_idx = usize::try_from(face_id).ok();
        let face_opt = face_idx.and_then(|id| faces.get(id));
        let pose = face_idx
            .and_then(|fid| poses.iter().find(|p| p.face_index == Some(fid)))
            .or_else(|| {
                face_opt
                    .and_then(|f| f.person_id)
                    .and_then(|pid| poses.iter().find(|p| p.person_id == pid))
            })
            .or_else(|| poses.iter().find(|p| p.person_id as usize == slot))
            .or_else(|| (poses.len() == 1 && slot == 0).then(|| &poses[0]));
        let Some(pose) = pose else {
            return Vec::new();
        };
        let kps = &pose.keypoints;
        // COCO-17: 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow, 11=left_hip, 12=right_hip
        let l_sh = kps[5];
        let r_sh = kps[6];
        let l_el = kps[7];
        let r_el = kps[8];
        let l_hip = kps[11];
        let r_hip = kps[12];
        let l_ok = l_sh[2] >= 0.25 && l_sh[0].is_finite() && l_sh[1].is_finite();
        let r_ok = r_sh[2] >= 0.25 && r_sh[0].is_finite() && r_sh[1].is_finite();
        let mut rects = Vec::new();

        if l_ok && r_ok {
            let sh_dx = (r_sh[0] - l_sh[0]) as f64;
            let sh_dy = (r_sh[1] - l_sh[1]) as f64;
            let sh_w = sh_dx.hypot(sh_dy);
            if sh_w < 16.0 {
                return rects;
            }
            let in_x = sh_dx / sh_w;
            let in_y = sh_dy / sh_w;
            // Compute downward torso unit vector from shoulder midpoint to hip midpoint (or orthogonal fallback).
            let sh_mx = (l_sh[0] + r_sh[0]) as f64 * 0.5;
            let sh_my = (l_sh[1] + r_sh[1]) as f64 * 0.5;
            let (down_x, down_y) = {
                let lh_ok = l_hip[2] >= 0.20 && l_hip[0].is_finite() && l_hip[1].is_finite();
                let rh_ok = r_hip[2] >= 0.20 && r_hip[0].is_finite() && r_hip[1].is_finite();
                let hip_mid = match (lh_ok, rh_ok) {
                    (true, true) => Some(((l_hip[0] + r_hip[0]) as f64 * 0.5, (l_hip[1] + r_hip[1]) as f64 * 0.5)),
                    (true, false) => Some((l_hip[0] as f64, l_hip[1] as f64)),
                    (false, true) => Some((r_hip[0] as f64, r_hip[1] as f64)),
                    (false, false) => None,
                };
                if let Some((hx, hy)) = hip_mid {
                    let vx = hx - sh_mx;
                    let vy = hy - sh_my;
                    let len = vx.hypot(vy);
                    if len > 10.0 { (vx / len, vy / len) } else { (0.0, 1.0) }
                } else {
                    // Perpendicular to shoulder line pointing toward +y
                    let (px, py) = (-in_y, in_x);
                    if py >= 0.0 { (px, py) } else { (-px, -py) }
                }
            };
            let radius = sh_w * 0.36;
            // Left & right armpit / accessory-breast centers: slightly below & inward from each shoulder joint.
            let centers = [
                (
                    l_sh[0] as f64 + down_x * sh_w * 0.28 + in_x * sh_w * 0.10,
                    l_sh[1] as f64 + down_y * sh_w * 0.28 + in_y * sh_w * 0.10,
                ),
                (
                    r_sh[0] as f64 + down_x * sh_w * 0.28 - in_x * sh_w * 0.10,
                    r_sh[1] as f64 + down_y * sh_w * 0.28 - in_y * sh_w * 0.10,
                ),
            ];
            for (cx, cy) in centers {
                if let Some(rect) = self.project([cx - radius, cy - radius, cx + radius, cy + radius], 1.0) {
                    rects.push(rect);
                }
            }
        } else if l_ok || r_ok {
            // Side-profile fallback when only one shoulder is visible.
            let (sh, el, hip) = if l_ok { (l_sh, l_el, l_hip) } else { (r_sh, r_el, r_hip) };
            let sh_w = if el[2] >= 0.20 {
                ((el[0] - sh[0]) as f64).hypot((el[1] - sh[1]) as f64) * 1.15
            } else if hip[2] >= 0.20 {
                ((hip[0] - sh[0]) as f64).hypot((hip[1] - sh[1]) as f64) * 0.65
            } else if let Some(f) = face_opt {
                (f.bbox[2] - f.bbox[0]).abs() as f64 * 2.2
            } else {
                0.0
            };
            if sh_w >= 16.0 {
                let radius = sh_w * 0.36;
                let cx = sh[0] as f64;
                let cy = sh[1] as f64 + sh_w * 0.26;
                if let Some(rect) = self.project([cx - radius, cy - radius, cx + radius, cy + radius], 1.0) {
                    rects.push(rect);
                }
            }
        }
        rects
    }

    /// Scan `local_tone_bank` once for all 4 slots and the 4 semantic classes `[1, 3, 4, 5]`
    /// (clothes, face, body, hair) so `Context::new` avoids 24+ full-bank passes.
    fn scan_semantic_bounds(&self) -> [[[usize; 4]; 4]; 4] {
        let a = &self.analysis;
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let mut bounds = [[[w, h, 0, 0]; 4]; 4];
        let Some(bank) = a.local_tone_bank.as_deref() else {
            return bounds;
        };
        const CLASSES: [usize; 4] = [1, 3, 4, 5];
        for y in 0..h {
            let row = y * w * 68;
            for x in 0..w {
                let px = row + x * 68;
                for slot in 0..4 {
                    let sbase = px + slot * 17;
                    for (ci, &sem) in CLASSES.iter().enumerate() {
                        if bank[sbase + sem] > 12 {
                            let b = &mut bounds[slot][ci];
                            if x < b[0] {
                                b[0] = x;
                            }
                            if y < b[1] {
                                b[1] = y;
                            }
                            if x + 1 > b[2] {
                                b[2] = x + 1;
                            }
                            if y + 1 > b[3] {
                                b[3] = y + 1;
                            }
                        }
                    }
                }
            }
        }
        bounds
    }
    fn project(&self, source: [f64; 4], expansion: f64) -> Option<[u32; 4]> {
        let [l, t, r, b] = source;
        let corners = [[l, t], [r, t], [l, b], [r, b]].map(|xy| self.crop.source_to_output(xy));
        let left = corners
            .iter()
            .map(|p| p[0] * self.canvas.0 as f64)
            .fold(f64::INFINITY, f64::min);
        let right = corners
            .iter()
            .map(|p| p[0] * self.canvas.0 as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let top = corners
            .iter()
            .map(|p| p[1] * self.canvas.1 as f64)
            .fold(f64::INFINITY, f64::min);
        let bottom = corners
            .iter()
            .map(|p| p[1] * self.canvas.1 as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let half = (right - left).max(bottom - top) * expansion * 0.5;
        let (cx, cy) = ((left + right) * 0.5, (top + bottom) * 0.5);
        let rect = [
            (cx - half).floor().clamp(0.0, self.canvas.0 as f64) as u32,
            (cy - half).floor().clamp(0.0, self.canvas.1 as f64) as u32,
            (cx + half).ceil().clamp(0.0, self.canvas.0 as f64) as u32,
            (cy + half).ceil().clamp(0.0, self.canvas.1 as f64) as u32,
        ];
        (rect[2] > rect[0] && rect[3] > rect[1]).then_some(rect)
    }
    // x/y are output pixel indices in the full canvas, including region origin.
    fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.crop.output_to_source([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ]);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let bank = a.local_tone_bank.as_deref().unwrap();
        bilinear(
            mx,
            my,
            a.proxy_width as usize,
            a.proxy_height as usize,
            |x, y| {
                bank[(y * a.proxy_width as usize + x) * 68 + slot * 17 + semantic] as f32 / 255.0
            },
        )
    }
    fn protection(&self, x: f64, y: f64, slot: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.crop.output_to_source([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ]);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let bank = a.local_tone_bank.as_deref().unwrap();
        let w = a.proxy_width as usize;
        bilinear(mx, my, w, a.proxy_height as usize, |px, py| {
            let base = (py * w + px) * 68 + slot * 17;
            let mut p = 0u8;
            for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                p = p.max(bank[base + semantic]);
            }
            p as f32 / 255.0
        })
    }
    fn makeup_protection(&self, x: f64, y: f64) -> f32 {
        if !self.makeup_protect || self.makeup_proxy.is_empty() {
            return 0.0;
        }
        let a = &self.analysis;
        let xy = self.crop.output_to_source([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ]);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        bilinear(mx, my, pw, ph, |px, py| self.makeup_proxy[py * pw + px])
    }
    fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
        let mut m = self.mask(x, y, roi.slot, roi.semantic);
        match roi.mode {
            MaskMode::IncludeLips => {
                // Lip wrinkle model (cw) uses face_seg mask that includes lips while excluding background.
                let lips = self.mask(x, y, roi.slot, 8).max(self.mask(x, y, roi.slot, 9));
                m = m.max(lips);
                return m.clamp(0.0, 1.0);
            }
            MaskMode::TeethDilated | MaskMode::HairDilated(_) | MaskMode::HairHalo => {
                return m.clamp(0.0, 1.0);
            }
            MaskMode::Standard | MaskMode::StrictMole => {}
        }
        if (roi.iris && self.mask(x, y, roi.slot, 16) > 0.0)
            || (roi.semantic == 4 && self.mask(x, y, roi.slot, 12) > 0.0)
        {
            0.0
        } else if roi.semantic == 3 || roi.semantic == 2 {
            let prot_raw = self.protection(x, y, roi.slot);
            let prot = if roi.mode == MaskMode::StrictMole {
                (prot_raw * 2.0).clamp(0.0, 1.0)
            } else {
                (prot_raw * 1.35).clamp(0.0, 1.0)
            };
            let mp = if self.makeup_protect {
                self.makeup_protection(x, y)
            } else {
                0.0
            };
            (m * (1.0 - prot) * (1.0 - mp)).clamp(0.0, 1.0)
        } else {
            m
        }
    }
    pub(super) fn build_skin_masks(
        &self,
        w: u32,
        h: u32,
        active_face: f32,
        need_all_skin: bool,
        need_face_skin: bool,
    ) -> Result<[Option<Pixels>; 2]> {
        if !need_all_skin && !need_face_skin {
            return Ok([None, None]);
        }
        let a = &self.analysis;
        let bank = a.local_tone_bank.as_deref().context("missing semantic bank")?;
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        let selected_slot = if active_face >= 0.0 {
            a.slot_faces.iter().position(|face| *face == active_face as i32)
        } else {
            None
        };
        let mut proxy_all = if need_all_skin {
            vec![0.0f32; pw * ph]
        } else {
            Vec::new()
        };
        let mut proxy_face = if need_face_skin {
            vec![0.0f32; pw * ph]
        } else {
            Vec::new()
        };
        for i in 0..pw * ph {
            let base = i * 68;
            let mut all_skin = 0u8;
            let mut face_skin = 0u8;
            let mut prot = 0u8;
            for slot in 0..4 {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let sbase = base + slot * 17;
                let fs = bank[sbase + 3].max(bank[sbase + 13]);
                face_skin = face_skin.max(fs);
                if need_all_skin {
                    all_skin = all_skin.max(fs).max(bank[sbase + 2]).max(bank[sbase + 4]);
                }
                for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                    prot = prot.max(bank[sbase + semantic]);
                }
            }
            let mp = if self.makeup_protect && i < self.makeup_proxy.len() {
                self.makeup_proxy[i]
            } else {
                0.0
            };
            let keep = (1.0 - (prot as f32 / 255.0)) * (1.0 - mp);
            if need_all_skin {
                proxy_all[i] = (all_skin as f32 / 255.0) * keep;
            }
            if need_face_skin {
                proxy_face[i] = (face_skin as f32 / 255.0) * keep;
            }
        }
        let n = w as usize * h as usize;
        let mut out_all = if need_all_skin {
            Some(Pixels::new(n)?)
        } else {
            None
        };
        let mut out_face = if need_face_skin {
            Some(Pixels::new(n)?)
        } else {
            None
        };
        let all_in_mem = matches!(out_all, None | Some(Pixels::Memory(_)));
        let face_in_mem = matches!(out_face, None | Some(Pixels::Memory(_)));
        if all_in_mem && face_in_mem {
            let wu = w as usize;
            let crop = self.crop;
            let canvas = self.canvas;
            let origin = self.origin;
            let src_w = a.source_width as f64;
            let src_h = a.source_height as f64;
            if let Some(Pixels::Memory(ref mut buf)) = out_all {
                buf.par_chunks_exact_mut(wu).enumerate().for_each(|(py, row)| {
                    let cy = (py as u32 + origin[1]) as f64;
                    for px in 0..wu {
                        let cx = (px as u32 + origin[0]) as f64;
                        let xy = crop.output_to_source([
                            (cx + 0.5) / canvas.0 as f64,
                            (cy + 0.5) / canvas.1 as f64,
                        ]);
                        let mx = xy[0] * pw as f64 / src_w - 0.5;
                        let my = xy[1] * ph as f64 / src_h - 0.5;
                        row[px] = bilinear(mx, my, pw, ph, |x, y| proxy_all[y * pw + x]);
                    }
                });
            }
            if let Some(Pixels::Memory(ref mut buf)) = out_face {
                buf.par_chunks_exact_mut(wu).enumerate().for_each(|(py, row)| {
                    let cy = (py as u32 + origin[1]) as f64;
                    for px in 0..wu {
                        let cx = (px as u32 + origin[0]) as f64;
                        let xy = crop.output_to_source([
                            (cx + 0.5) / canvas.0 as f64,
                            (cy + 0.5) / canvas.1 as f64,
                        ]);
                        let mx = xy[0] * pw as f64 / src_w - 0.5;
                        let my = xy[1] * ph as f64 / src_h - 0.5;
                        row[px] = bilinear(mx, my, pw, ph, |x, y| proxy_face[y * pw + x]);
                    }
                });
            }
        } else {
            let mut row_all = if need_all_skin { vec![0.0f32; w as usize] } else { Vec::new() };
            let mut row_face = if need_face_skin { vec![0.0f32; w as usize] } else { Vec::new() };
            for py in 0..h {
                let cy = (py + self.origin[1]) as f64;
                for px in 0..w {
                    let cx = (px + self.origin[0]) as f64;
                    let xy = self.crop.output_to_source([
                        (cx + 0.5) / self.canvas.0 as f64,
                        (cy + 0.5) / self.canvas.1 as f64,
                    ]);
                    let mx = xy[0] * pw as f64 / a.source_width as f64 - 0.5;
                    let my = xy[1] * ph as f64 / a.source_height as f64 - 0.5;
                    if need_all_skin {
                        row_all[px as usize] =
                            bilinear(mx, my, pw, ph, |x, y| proxy_all[y * pw + x]);
                    }
                    if need_face_skin {
                        row_face[px as usize] =
                            bilinear(mx, my, pw, ph, |x, y| proxy_face[y * pw + x]);
                    }
                }
                if let Some(m) = &mut out_all {
                    m.write(py as usize * w as usize, &row_all)?;
                }
                if let Some(m) = &mut out_face {
                    m.write(py as usize * w as usize, &row_face)?;
                }
            }
        }
        Ok([out_all, out_face])
    }
}
fn build_makeup_protect_proxy(analysis: &PhotoAnalysis, active_face: f32) -> Vec<f32> {
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let mut out = vec![0.0f32; pw * ph];
    let Some(bank) = analysis.local_tone_bank.as_deref() else {
        return out;
    };
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };

    // 1. Collect base brows/eyes/lips/liner mask on proxy grid, then dilate by 3px
    //    so eyeliner, mascara, eyebrow pencil, and lip-liner edges stay untouched.
    let mut hard = vec![0.0f32; pw * ph];
    for i in 0..pw * ph {
        let base = i * 68;
        let mut p = 0u8;
        for slot in 0..4 {
            if active_face >= 0.0 && selected_slot != Some(slot) {
                continue;
            }
            let sbase = base + slot * 17;
            for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                p = p.max(bank[sbase + semantic]);
            }
        }
        hard[i] = p as f32 / 255.0;
    }
    let rad = 3isize;
    for y in 0..ph {
        for x in 0..pw {
            let mut m = 0.0f32;
            let y0 = (y as isize - rad).max(0) as usize;
            let y1 = (y as isize + rad).min(ph as isize - 1) as usize;
            let x0 = (x as isize - rad).max(0) as usize;
            let x1 = (x as isize + rad).min(pw as isize - 1) as usize;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    m = m.max(hard[ny * pw + nx]);
                }
            }
            out[y * pw + x] = (m * 0.95).clamp(0.0, 0.95);
        }
    }

    // 2. Upper-eyelid eyeshadow & cheekbone blush ellipses from 106-landmark FaceRegions.
    let sx = pw as f32 / (analysis.source_width.max(1) as f32);
    let sy = ph as f32 / (analysis.source_height.max(1) as f32);
    for (fid, face) in analysis.context.faces.iter().enumerate() {
        if active_face >= 0.0 && fid as i32 != active_face as i32 {
            continue;
        }
        let Some(regions) = face.regions else {
            continue;
        };
        let mut add_ellipse = |cx: f32, cy: f32, rx: f32, ry: f32, peak: f32, falloff: f32| {
            if rx <= 1.0 || ry <= 1.0 {
                return;
            }
            let x0 = ((cx - rx * 1.8).floor() as isize).max(0) as usize;
            let x1 = ((cx + rx * 1.8).ceil() as isize).min(pw as isize - 1) as usize;
            let y0 = ((cy - ry * 1.8).floor() as isize).max(0) as usize;
            let y1 = ((cy + ry * 1.8).ceil() as isize).min(ph as isize - 1) as usize;
            for py in y0..=y1 {
                let dy = (py as f32 + 0.5 - cy) / ry;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5 - cx) / rx;
                    let d2 = dx * dx + dy * dy;
                    if d2 < 3.2 {
                        let w = peak * (-d2 * falloff).exp();
                        let dst = &mut out[py * pw + px];
                        if w > *dst {
                            *dst = w;
                        }
                    }
                }
            }
        };

        let el = regions.eye_l;
        let er = regions.eye_r;
        // Upper eyelid eyeshadow halos directly above left & right eyes.
        for [ex, ey, er_src] in [el, er] {
            if er_src > 0.0 {
                let cx = ex * sx;
                let cy = (ey - 0.55 * er_src) * sy;
                add_ellipse(cx, cy, er_src * 1.45 * sx, er_src * 0.85 * sy, 0.88, 1.4);
            }
        }
        // Cheekbone blush ovals below outer eyes.
        if el[2] > 0.0 && er[2] > 0.0 {
            let inter_eye = ((er[0] - el[0]).hypot(er[1] - el[1])).max(1.0);
            let r_cheek = inter_eye * 0.36;
            let lx = (el[0] - 0.22 * inter_eye) * sx;
            let ly = (el[1] + 0.58 * inter_eye) * sy;
            let rx_c = (er[0] + 0.22 * inter_eye) * sx;
            let ry_c = (er[1] + 0.58 * inter_eye) * sy;
            add_ellipse(lx, ly, r_cheek * sx, r_cheek * 0.85 * sy, 0.72, 1.6);
            add_ellipse(rx_c, ry_c, r_cheek * sx, r_cheek * 0.85 * sy, 0.72, 1.6);
        }
    }
    out
}

fn dilate_blur_2d(src: &[f32], edge: usize, dilate_r: usize, blur_r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; edge * edge];
    let mut dst = src.to_vec();
    if dilate_r > 0 {
        for y in 0..edge {
            let row = y * edge;
            for x in 0..edge {
                let x0 = x.saturating_sub(dilate_r);
                let x1 = (x + dilate_r).min(edge - 1);
                let mut mx = 0.0f32;
                for nx in x0..=x1 {
                    mx = mx.max(dst[row + nx]);
                }
                tmp[row + x] = mx;
            }
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(dilate_r);
            let y1 = (y + dilate_r).min(edge - 1);
            for x in 0..edge {
                let mut mx = 0.0f32;
                for ny in y0..=y1 {
                    mx = mx.max(tmp[ny * edge + x]);
                }
                dst[y * edge + x] = mx;
            }
        }
    }
    if blur_r > 0 {
        for y in 0..edge {
            let row = y * edge;
            for x in 0..edge {
                let x0 = x.saturating_sub(blur_r);
                let x1 = (x + blur_r).min(edge - 1);
                let mut sum = 0.0f32;
                for nx in x0..=x1 {
                    sum += dst[row + nx];
                }
                tmp[row + x] = sum / (x1 - x0 + 1) as f32;
            }
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(blur_r);
            let y1 = (y + blur_r).min(edge - 1);
            let denom = (y1 - y0 + 1) as f32;
            for x in 0..edge {
                let mut sum = 0.0f32;
                for ny in y0..=y1 {
                    sum += tmp[ny * edge + x];
                }
                let v = (sum / denom).clamp(0.0, 1.0);
                dst[y * edge + x] = if v < (1.0 / 255.0) { 0.0 } else { v };
            }
        }
    }
    dst
}

fn bilinear(x: f64, y: f64, w: usize, h: usize, sample: impl Fn(usize, usize) -> f32) -> f32 {
    let (x, y) = (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64));
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let top = sample(ix, iy) * (1.0 - tx) + sample((ix + 1).min(w - 1), iy) * tx;
    let bottom = sample(ix, (iy + 1).min(h - 1)) * (1.0 - tx)
        + sample((ix + 1).min(w - 1), (iy + 1).min(h - 1)) * tx;
    top * (1.0 - ty) + bottom * ty
}
// Fast bilinear resize of ROI directly from materialized `skin_base_rgb` (or streaming fallback for huge >20MP exports).
fn resized_source_cached(
    cache: &mut Cache,
    strengths: &[f32; COUNT],
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<SourceRgb>> {
    if let Some(cached) = cache.roi_inputs.get(&(rect, edge)) {
        return Ok(cached.clone());
    }
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut pixels = vec![0.0f32; edge * edge * 3];

    if let Some((_, full_rgb)) = &cache.skin_base_rgb {
        let full_w = cache.base.width as usize;
        // Precompute x interpolation indices/weights once
        let mut x_idx0 = Vec::with_capacity(edge);
        let mut x_idx1 = Vec::with_capacity(edge);
        let mut x_t = Vec::with_capacity(edge);
        let rw_f = rw as f64;
        let edge_f = edge as f64;
        let max_x = rw - 1;
        for x in 0..edge {
            let fx = ((x as f64 + 0.5) * rw_f / edge_f - 0.5).clamp(0.0, max_x as f64);
            let ix0 = fx.floor() as usize;
            let ix1 = (ix0 + 1).min(max_x);
            x_idx0.push((l as usize + ix0) * 3);
            x_idx1.push((l as usize + ix1) * 3);
            x_t.push((fx - ix0 as f64) as f32);
        }
        let rh_f = rh as f64;
        let max_y = rh - 1;
        pixels
            .par_chunks_exact_mut(edge * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let fy = ((y as f64 + 0.5) * rh_f / edge_f - 0.5).clamp(0.0, max_y as f64);
                let iy0 = fy.floor() as usize;
                let iy1 = (iy0 + 1).min(max_y);
                let ty = (fy - iy0 as f64) as f32;
                let ity = 1.0 - ty;
                let row0 = (t as usize + iy0) * full_w * 3;
                let row1 = (t as usize + iy1) * full_w * 3;
                for x in 0..edge {
                    let tx = x_t[x];
                    let itx = 1.0 - tx;
                    let p00 = row0 + x_idx0[x];
                    let p10 = row0 + x_idx1[x];
                    let p01 = row1 + x_idx0[x];
                    let p11 = row1 + x_idx1[x];
                    let d = x * 3;
                    for c in 0..3 {
                        let top = full_rgb[p00 + c] * itx + full_rgb[p10 + c] * tx;
                        let bot = full_rgb[p01 + c] * itx + full_rgb[p11 + c] * tx;
                        dst_row[d + c] = top * ity + bot * ty;
                    }
                }
            });
    } else {
        // Streaming fallback for giant exports (> DELTA_MEMORY_BYTES)
        let mut out_idx = 0usize;
        for y in 0..edge {
            let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5).clamp(0.0, (rh - 1) as f64);
            let iy = fy.floor() as u32;
            let rows = stage_input(
                &cache.base,
                &mut cache.stages[..3],
                &mut cache.skin_masks,
                &strengths[..3],
                [l, t + iy, r, (t + iy + 2).min(b)],
            )?;
            let row_height = rows.height();
            for x in 0..edge {
                let fx = (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                for c in 0..3 {
                    pixels[out_idx] = bilinear(fx, fy - iy as f64, rw, row_height, |px, py| {
                        rows.pixels()[(py * rw + px) * 3 + c]
                    });
                    out_idx += 1;
                }
            }
        }
    }
    let arc = Arc::new(SourceRgb::new(edge, edge, pixels)?);
    cache.roi_inputs.insert((rect, edge), arc.clone());
    Ok(arc)
}

fn stage_gain(stage: usize) -> f32 {
    match stage {
        3 => 1.10,  // flw (去法令纹, 5-stage 2-pass v4)
        8 => 1.45,  // body_blemish (身体去瑕疵)
        9 => 1.55,  // body_blemish_deep (身体去瑕疵深度)
        10 => 1.15, // quzhi (去痣 v2)
        11 => 1.25, // ttw (去抬头纹)
        12 => 1.25, // yzw (去眼皱纹)
        13 => 0.85, // hyq (去黑眼圈, 5-stage 3-pass v3 + gentle cheek-tone neutralization)
        14 => 1.15, // qyd (去眼袋 v2 + lower tear-trough structural lift)
        17 => 1.55, // mow (去木偶纹)
        22 => 1.20, // sxb (去双下巴 v3, paired with tight submental ROI)
        38 => 0.85, // qyg (面部去油光 v3, calibrated + upper-eyelid soft protection)
        _ => 1.0,
    }
}

/// Project a face's 106 landmarks into the `edge x edge` ROI pixel coordinate frame.
fn face_landmarks_in_roi(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<Vec<[f32; 2]>> {
    let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
    let fid = usize::try_from(face_id).ok()?;
    let face = context.analysis.context.faces.get(fid)?;
    if face.landmarks.len() != 106 {
        return None;
    }
    let [l, t, r, b] = rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let edge_f = edge as f64;
    let ox = (l + context.origin[0]) as f64;
    let oy = (t + context.origin[1]) as f64;
    let mut pts = Vec::with_capacity(106);
    for &[sx, sy] in &face.landmarks {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let out_uv = context.crop.source_to_output([sx as f64, sy as f64]);
        let gx = out_uv[0] * context.canvas.0 as f64;
        let gy = out_uv[1] * context.canvas.1 as f64;
        let rx = ((gx - ox) * edge_f / rw) as f32;
        let ry = ((gy - oy) * edge_f / rh) as f32;
        pts.push([rx, ry]);
    }
    Some(pts)
}

fn fill_smooth_ellipse(
    grid: &mut [f32],
    edge: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    peak: f32,
) {
    if rx <= 0.5 || ry <= 0.5 {
        return;
    }
    let pad = 1.25f32;
    let x0 = ((cx - rx * pad).floor() as isize).max(0) as usize;
    let x1 = ((cx + rx * pad).ceil() as isize).min(edge as isize - 1) as usize;
    let y0 = ((cy - ry * pad).floor() as isize).max(0) as usize;
    let y1 = ((cy + ry * pad).ceil() as isize).min(edge as isize - 1) as usize;
    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - cy) / ry;
        let row = y * edge;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1.22 {
                let w = if d <= 0.85 {
                    peak
                } else {
                    let t = ((1.22 - d) / 0.37).clamp(0.0, 1.0);
                    peak * t * t * (3.0 - 2.0 * t)
                };
                if w > grid[row + x] {
                    grid[row + x] = w;
                }
            }
        }
    }
}

/// Rasterize strict landmark-based exclusion zones for `quzhi` (nostrils, septum, radix,
/// eyes + lashes, eyebrows, and mouth/lips) so dark anatomical features are never erased.
fn rasterize_strict_mole_landmark_protection(lm: &[[f32; 2]], edge: usize) -> Vec<f32> {
    let mut prot = vec![0.0f32; edge * edge];
    if lm.len() != 106 {
        return prot;
    }
    let nose_w = (lm[83][0] - lm[77][0]).hypot(lm[83][1] - lm[77][1]).max(10.0);
    // Left nostril (`78,79`), right nostril (`84,85`), septum (`80`), and radix (`72`).
    let nl = [(lm[78][0] + lm[79][0]) * 0.5, (lm[78][1] + lm[79][1]) * 0.5];
    let nr = [(lm[84][0] + lm[85][0]) * 0.5, (lm[84][1] + lm[85][1]) * 0.5];
    let ns = lm[80];
    let n_rx = (nose_w * 0.30).max(5.0);
    let n_ry = (nose_w * 0.22).max(4.0);
    fill_smooth_ellipse(&mut prot, edge, nl[0], nl[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, nr[0], nr[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, ns[0], ns[1], n_rx * 0.85, n_ry * 0.85, 1.0);
    fill_smooth_ellipse(&mut prot, edge, lm[72][0], lm[72][1], (nose_w * 0.22).max(4.0), (nose_w * 0.22).max(4.0), 1.0);

    // Eyes + eyelashes, eyebrows, and mouth/lips bounding ellipses with generous margin.
    let groups: [(&[usize], f32, f32); 5] = [
        (&[33, 34, 35, 36, 37, 38, 39, 40, 41, 42], 1.32, 1.55), // left eye + lashes
        (&[87, 88, 89, 90, 91, 92, 93, 94, 95, 96], 1.32, 1.55), // right eye + lashes
        (&[43, 44, 45, 46, 47, 48, 49, 50, 51], 1.24, 1.55),     // left brow
        (&[97, 98, 99, 100, 101, 102, 103, 104, 105], 1.24, 1.55), // right brow
        (&[52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71], 1.18, 1.28), // mouth
    ];
    for (idxs, sx, sy) in groups {
        let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &i in idxs {
            x0 = x0.min(lm[i][0]);
            x1 = x1.max(lm[i][0]);
            y0 = y0.min(lm[i][1]);
            y1 = y1.max(lm[i][1]);
        }
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let rx = (0.5 * (x1 - x0) * sx).max(6.0);
        let ry = (0.5 * (y1 - y0) * sy).max(5.0);
        fill_smooth_ellipse(&mut prot, edge, cx, cy, rx, ry, 1.0);
    }
    prot
}

struct UnderEyeZones {
    wocan: Vec<f32>,
    eyebag: Vec<f32>,
    dark_circle: Vec<f32>,
    cheek_ref: Vec<f32>,
}

/// Build anatomically separated under-eye masks in ROI `edge x edge` coordinates:
/// - `wocan`: pretarsal roll directly beneath the lower lash line (`0.03..0.25 * eye_w`)
/// - `eyebag`: structural eye-bag / tear-trough fold below the 卧蚕 (`0.22..0.64 * eye_w`)
/// - `dark_circle`: infraorbital vascular/pigment discoloration crescent (`0.05..0.58 * eye_w`)
/// - `cheek_ref`: clean adjacent upper-cheek skin reference (`0.68..0.98 * eye_w`)
fn build_under_eye_zones_512(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<UnderEyeZones> {
    let lm = face_landmarks_in_roi(context, roi, rect, edge)?;
    let n = edge * edge;
    let mut wocan = vec![0.0f32; n];
    let mut eyebag = vec![0.0f32; n];
    let mut dark_circle = vec![0.0f32; n];
    let mut cheek_ref = vec![0.0f32; n];

    // Left eye: outer=35, lower_mid=33, inner=39, upper_mid=40
    // Right eye: inner=89, lower_mid=87, outer=93, upper_mid=94
    let eyes = [
        (lm[35], lm[33], lm[39], lm[40], true),
        (lm[89], lm[87], lm[93], lm[94], false),
    ];
    for (p_a, p_low, p_b, p_up, is_left) in eyes {
        let (p_left, p_right) = if p_a[0] <= p_b[0] { (p_a, p_b) } else { (p_b, p_a) };
        let vx = p_right[0] - p_left[0];
        let vy = p_right[1] - p_left[1];
        let eye_w = vx.hypot(vy);
        if !eye_w.is_finite() || eye_w < 8.0 {
            continue;
        }
        let ex = [vx / eye_w, vy / eye_w];
        // Downward perpendicular in image coordinates (+y is down)
        let mut ey = [-ex[1], ex[0]];
        if (p_low[0] - p_up[0]) * ey[0] + (p_low[1] - p_up[1]) * ey[1] < 0.0 {
            ey = [-ey[0], -ey[1]];
        }
        let c_mid = [(p_left[0] + p_right[0]) * 0.5, (p_left[1] + p_right[1]) * 0.5];
        let half_w = eye_w * 0.5;
        let low_sag = ((p_low[0] - c_mid[0]) * ey[0] + (p_low[1] - c_mid[1]) * ey[1]).max(0.0);

        let pad = eye_w * 1.25;
        let x0 = ((c_mid[0] - pad).floor() as isize).max(0) as usize;
        let x1 = ((c_mid[0] + pad).ceil() as isize).min(edge as isize - 1) as usize;
        let y0 = ((c_mid[1] - eye_w * 0.3).floor() as isize).max(0) as usize;
        let y1 = ((c_mid[1] + eye_w * 1.35).ceil() as isize).min(edge as isize - 1) as usize;

        for y in y0..=y1 {
            let row = y * edge;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c_mid[0];
                let dy = y as f32 + 0.5 - c_mid[1];
                let u = (dx * ex[0] + dy * ex[1]) / half_w; // [-1, +1] across eye
                if u.abs() > 1.20 {
                    continue;
                }
                let v = dx * ey[0] + dy * ey[1];
                // Lower eyelid curved bowl: sag at u=0, 0 at corners |u|=1
                let y_lid = low_sag * (1.0 - (u * u).min(1.0));
                let d_rel = (v - y_lid) / eye_w;
                if d_rel <= 0.0 || d_rel > 1.05 {
                    continue;
                }
                // Inner tear-trough bias: inner corner is u>0 for left eye, u<0 for right eye
                let inner_side = if is_left { u } else { -u };
                let u_env = |limit: f32| -> f32 {
                    let t = (1.0 - (u / limit).powi(2)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                // 1. Pretarsal `卧蚕` crescent directly below lower lash line
                if u.abs() < 0.94 && d_rel < 0.30 {
                    let g = (-((d_rel - 0.13) / 0.085).powi(2)).exp();
                    let w = (g * u_env(0.94)).clamp(0.0, 1.0);
                    if w > wocan[row + x] {
                        wocan[row + x] = w;
                    }
                }
                // 2. Structural eye-bag / tear-trough bulge BELOW 卧蚕
                if u.abs() < 1.12 && d_rel > 0.16 && d_rel < 0.72 {
                    let center_d = 0.39 - 0.04 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.145).powi(2)).exp();
                    let inner_boost = (1.0 + 0.15 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.15);
                    let w = (g * u_env(1.12) * inner_boost).clamp(0.0, 1.0);
                    if w > eyebag[row + x] {
                        eyebag[row + x] = w;
                    }
                }
                // 3. Vascular / pigment dark-circle crescent (strongest inner + infraorbital)
                if u.abs() < 1.08 && d_rel > 0.03 && d_rel < 0.64 {
                    let center_d = 0.28 - 0.05 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.17).powi(2)).exp();
                    let inner_boost = (1.0 + 0.20 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.2);
                    let w = (g * u_env(1.08) * inner_boost).clamp(0.0, 1.0);
                    if w > dark_circle[row + x] {
                        dark_circle[row + x] = w;
                    }
                }
                // 4. Clean upper-cheek skin reference band directly below tear trough
                if u.abs() < 0.85 && d_rel > 0.66 && d_rel < 0.98 {
                    let w = u_env(0.85);
                    if w > cheek_ref[row + x] {
                        cheek_ref[row + x] = w;
                    }
                }
            }
        }
    }
    Some(UnderEyeZones {
        wocan,
        eyebag,
        dark_circle,
        cheek_ref,
    })
}

fn box_blur_rgb_2d(rgb: &[f32], edge: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; edge * edge * 3];
    let mut dst = vec![0.0f32; edge * edge * 3];
    for y in 0..edge {
        let row = y * edge;
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for x in 0..=init_end {
                sum += rgb[(row + x) * 3 + c];
            }
            for x in 0..edge {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(edge - 1);
                if x > 0 {
                    if x + r < edge {
                        sum += rgb[(row + x + r) * 3 + c];
                    }
                    if x > r {
                        sum -= rgb[(row + x - r - 1) * 3 + c];
                    }
                }
                tmp[(row + x) * 3 + c] = sum / (x1 - x0 + 1) as f32;
            }
        }
    }
    for x in 0..edge {
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for y in 0..=init_end {
                sum += tmp[(y * edge + x) * 3 + c];
            }
            for y in 0..edge {
                let y0 = y.saturating_sub(r);
                let y1 = (y + r).min(edge - 1);
                if y > 0 {
                    if y + r < edge {
                        sum += tmp[((y + r) * edge + x) * 3 + c];
                    }
                    if y > r {
                        sum -= tmp[((y - r - 1) * edge + x) * 3 + c];
                    }
                }
                dst[(y * edge + x) * 3 + c] = sum / (y1 - y0 + 1) as f32;
            }
        }
    }
    dst
}

/// Apply calibrated stage gain plus anatomical safety-belt refinement:
/// - `qyg` (38): soft upper-eyelid darkening protection between eye and brow so bright eyelids stay clean.
/// - `hyq` (13) / `qyd` (14): smooth above-brow safety belt (prevents any residual forehead/hairline spill)
///   + gentle cheek-matched vascular neutralization (`hyq`) / tear-trough lift (`qyd`) + `wocan` protection.
fn refine_stage_delta_512(
    stage: usize,
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    input_px: &[f32],
    mask_px: &[f32],
    delta_512: &mut [f32],
) -> Option<Vec<f32>> {
    let gain = stage_gain(stage);
    if (gain - 1.0).abs() > 1e-4 {
        for (d, &s) in delta_512.iter_mut().zip(input_px.iter()) {
            let scaled = *d * gain;
            *d = (s + scaled).clamp(0.0, 1.0) - s;
        }
    }

    // Soft upper-eyelid darkening protection for `qyg` (stage 38: facial shine removal)
    // so naturally bright/matte eyelids directly below eyebrows are never darkened.
    if stage == 38 {
        if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
            let mut lid_prot = vec![0.0f32; edge * edge];
            let pairs: [(&[usize], &[usize]); 2] = [
                (&[35, 36, 37, 38, 39, 40, 41, 42], &[43, 44, 45, 46, 47, 48, 49, 50, 51]),
                (&[89, 90, 91, 92, 93, 94, 95, 96], &[97, 98, 99, 100, 101, 102, 103, 104, 105]),
            ];
            for (eye_idx, brow_idx) in pairs {
                let (mut ex0, mut ex1, mut ey_top) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY);
                for &i in eye_idx {
                    ex0 = ex0.min(lm[i][0]);
                    ex1 = ex1.max(lm[i][0]);
                    ey_top = ey_top.min(lm[i][1]);
                }
                let mut by_bot = f32::NEG_INFINITY;
                for &i in brow_idx {
                    by_bot = by_bot.max(lm[i][1]);
                }
                let eye_w = (ex1 - ex0).max(8.0);
                let cx = 0.5 * (ex0 + ex1);
                let cy = 0.5 * (ey_top + by_bot.min(ey_top));
                let rx = eye_w * 0.68;
                let ry = ((ey_top - by_bot).abs() * 0.65).max(eye_w * 0.24);
                fill_smooth_ellipse(&mut lid_prot, edge, cx, cy, rx, ry, 0.78);
            }
            for i in 0..edge * edge {
                let w = lid_prot[i];
                if w <= 1e-4 {
                    continue;
                }
                let p = i * 3;
                let dy = 0.299 * delta_512[p] + 0.587 * delta_512[p + 1] + 0.114 * delta_512[p + 2];
                if dy < 0.0 {
                    let keep = 1.0 - w;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
        }
        return None;
    }

    if !matches!(stage, 13 | 14 | 15) {
        return None;
    }

    // Smooth above-brow anatomical safety belt for under-eye models (`hyq` / `qyd` / `qwc`):
    // smoothly tapers any residual neural delta above the eyebrow arch down to 0.0 so forehead
    // and hairline shadows are 100% untouched.
    if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
        let brow_y = [43, 44, 45, 46, 47, 48, 49, 50, 51, 97, 98, 99, 100, 101, 102, 103, 104, 105]
            .iter()
            .map(|&i| lm[i][1])
            .fold(f32::NEG_INFINITY, f32::max);
        let eye_y = 0.5 * (lm[33][1] + lm[87][1]);
        let band = (eye_y - brow_y).abs().max(12.0);
        let y_zero = brow_y;
        let y_full = brow_y + band * 0.65;
        if y_full > y_zero + 1.0 {
            for y in 0..edge {
                let yf = y as f32 + 0.5;
                if yf >= y_full {
                    break;
                }
                let keep = if yf <= y_zero {
                    0.0
                } else {
                    let t = ((yf - y_zero) / (y_full - y_zero)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let row = y * edge * 3;
                for x in 0..edge * 3 {
                    delta_512[row + x] *= keep;
                }
            }
        }
    }

    let zones = build_under_eye_zones_512(context, roi, rect, edge)?;

    if stage == 13 || stage == 14 {
        // Compute current post-ONNX RGB and its low-frequency base so skin pores stay sharp.
        let mut cur_rgb = vec![0.0f32; edge * edge * 3];
        for i in 0..cur_rgb.len() {
            cur_rgb[i] = (input_px[i] + delta_512[i]).clamp(0.0, 1.0);
        }
        let low_rgb = box_blur_rgb_2d(&cur_rgb, edge, 7);

        // Measure clean upper-cheek reference skin RGB from `cheek_ref` pixels.
        let (mut sum_r, mut sum_g, mut sum_b, mut sum_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..edge * edge {
            let w = zones.cheek_ref[i] * mask_px[i];
            if w > 0.25 {
                let wf = w as f64;
                sum_r += low_rgb[i * 3] as f64 * wf;
                sum_g += low_rgb[i * 3 + 1] as f64 * wf;
                sum_b += low_rgb[i * 3 + 2] as f64 * wf;
                sum_w += wf;
            }
        }
        if sum_w > 20.0 {
            let ref_r = (sum_r / sum_w) as f32;
            let ref_g = (sum_g / sum_w) as f32;
            let ref_b = (sum_b / sum_w) as f32;
            let ref_y = (0.299 * ref_r + 0.587 * ref_g + 0.114 * ref_b).max(0.08);
            let ref_rn = ref_r / ref_y;
            let ref_gn = ref_g / ref_y;
            let ref_bn = ref_b / ref_y;

            if stage == 13 {
                // `去黑眼圈` (darkCircle / hyq): gentle cheek-matched vascular neutralization
                // complementing the 5-stage 3-pass neural model.
                for i in 0..edge * edge {
                    let w = zones.dark_circle[i] * mask_px[i];
                    if w <= 1e-4 {
                        continue;
                    }
                    let lr = low_rgb[i * 3];
                    let lg = low_rgb[i * 3 + 1];
                    let lb = low_rgb[i * 3 + 2];
                    let ly = (0.299 * lr + 0.587 * lg + 0.114 * lb).max(0.05);
                    let target_y = ly + (ref_y - ly).clamp(0.0, 0.20) * 0.20;
                    let tr = (target_y * ref_rn).clamp(0.0, 1.0);
                    let tg = (target_y * ref_gn).clamp(0.0, 1.0);
                    let tb = (target_y * ref_bn).clamp(0.0, 1.0);
                    let blend = (w * 0.38).clamp(0.0, 0.45);
                    let add_r = (tr - lr) * blend;
                    let add_g = (tg - lg) * blend;
                    let add_b = (tb - lb) * blend;
                    let p = i * 3;
                    delta_512[p] = (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                    delta_512[p + 1] =
                        (input_px[p + 1] + delta_512[p + 1] + add_g).clamp(0.0, 1.0) - input_px[p + 1];
                    delta_512[p + 2] =
                        (input_px[p + 2] + delta_512[p + 2] + add_b).clamp(0.0, 1.0) - input_px[p + 2];
                }
            } else {
                // `去眼袋` (qyd): structural tear-trough shadow lift & bulge flattening strictly
                // in the lower eye-bag zone (below the pretarsal 卧蚕) while preserving skin texture.
                let wide_rgb = box_blur_rgb_2d(&cur_rgb, edge, 15);
                for i in 0..edge * edge {
                    let w = zones.eyebag[i] * mask_px[i];
                    if w <= 1e-4 {
                        continue;
                    }
                    let lr = low_rgb[i * 3];
                    let lg = low_rgb[i * 3 + 1];
                    let lb = low_rgb[i * 3 + 2];
                    let ly = (0.299 * lr + 0.587 * lg + 0.114 * lb).max(0.05);
                    let wr = wide_rgb[i * 3];
                    let wg = wide_rgb[i * 3 + 1];
                    let wb = wide_rgb[i * 3 + 2];
                    let flat_w = (w * 0.35).clamp(0.0, 0.45);
                    let shadow_lift = (ref_y - ly).clamp(0.0, 0.20) * 0.30 * w;
                    let add_r = (wr - lr) * flat_w + shadow_lift * ref_rn;
                    let add_g = (wg - lg) * flat_w + shadow_lift * ref_gn;
                    let add_b = (wb - lb) * flat_w + shadow_lift * ref_bn;
                    let p = i * 3;
                    delta_512[p] = (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                    delta_512[p + 1] =
                        (input_px[p + 1] + delta_512[p + 1] + add_g).clamp(0.0, 1.0) - input_px[p + 1];
                    delta_512[p + 2] =
                        (input_px[p + 2] + delta_512[p + 2] + add_b).clamp(0.0, 1.0) - input_px[p + 2];
                }
            }
        }
    }

    // Return `wocan_512` protection mask (full weight for `qyd`/`qwc`, gentle 0.55 for `hyq`).
    let w_scale = if stage == 13 { 0.55f32 } else { 1.0f32 };
    if (w_scale - 1.0).abs() > 1e-4 {
        Some(zones.wocan.into_iter().map(|v| v * w_scale).collect())
    } else {
        Some(zones.wocan)
    }
}

fn roi_mask_cached(
    cache: &mut Cache,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<CachedRoiMask>> {
    let key = RoiMaskKey {
        rect,
        edge,
        slot: roi.slot,
        semantic: roi.semantic,
        iris: roi.iris,
        mode: roi.mode,
    };
    if let Some(cached) = cache.roi_masks.get(&key) {
        return Ok(cached.clone());
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let origin = context.origin;
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;

    let need_prot_dilation = matches!(roi.mode, MaskMode::StrictMole)
        || (roi.mode == MaskMode::Standard && (roi.semantic == 3 || roi.semantic == 2));
    let mut mask = Vec::with_capacity(edge * edge);
    let mut raw_skin = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut raw_prot = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut preserved = if roi.iris {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut face_skin_roi = if roi.mode == MaskMode::HairHalo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    for y in 0..edge {
        let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
        for x in 0..edge {
            let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
            if need_prot_dilation {
                let s = context.mask(px, py, roi.slot, roi.semantic);
                let mp = if context.makeup_protect {
                    context.makeup_protection(px, py)
                } else {
                    0.0
                };
                raw_skin.push((s * (1.0 - mp)).clamp(0.0, 1.0));
                raw_prot.push(context.protection(px, py, roi.slot));
            } else {
                mask.push(context.allowed(px, py, roi));
            }
            if roi.mode == MaskMode::HairHalo {
                face_skin_roi.push(context.mask(px, py, roi.slot, 3));
            }
            if roi.iris {
                preserved.push(context.mask(px, py, roi.slot, 16));
            }
        }
    }
    let mask_grid = match roi.mode {
        MaskMode::StrictMole => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 9, 4);
            let lm_prot = face_landmarks_in_roi(context, roi, rect, edge)
                .map(|lm| rasterize_strict_mole_landmark_protection(&lm, edge));
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p_seg = (prot_dil[i] * 2.0).clamp(0.0, 1.0);
                let p_lm = lm_prot.as_ref().map_or(0.0, |v| v[i]);
                let p = p_seg.max(p_lm);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::Standard if need_prot_dilation => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 3, 2);
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p = (prot_dil[i] * 1.35).clamp(0.0, 1.0);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::TeethDilated => dilate_blur_2d(&mask, edge, 5, 4),
        MaskMode::HairDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
        MaskMode::HairHalo => {
            let mut halo = dilate_blur_2d(&mask, edge, 12, 5);
            for (m, &fs) in halo.iter_mut().zip(face_skin_roi.iter()) {
                let v = (*m * (1.0 - (fs * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                *m = if v < (1.0 / 255.0) { 0.0 } else { v };
            }
            halo
        }
        MaskMode::Standard | MaskMode::IncludeLips => mask,
    };
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    let use_grid_gate = need_prot_dilation
        || matches!(
            roi.mode,
            MaskMode::TeethDilated | MaskMode::HairDilated(_) | MaskMode::HairHalo
        );
    let mut gate_roi = vec![0u8; rw * rh];
    if any_nonzero {
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        for ly in 0..rh {
            let fy = (ly as f64 + 0.5) * edge_f / rh_f - 0.5;
            let gy = (t + ly as u32 + origin[1]) as f64;
            let row = ly * rw;
            for lx in 0..rw {
                let allowed = if use_grid_gate {
                    let fx = (lx as f64 + 0.5) * edge_f / rw_f - 0.5;
                    bilinear(fx, fy, edge, edge, |px, py| mask_grid[py * edge + px]) > 0.0
                } else {
                    let gx = (l + lx as u32 + origin[0]) as f64;
                    context.allowed(gx, gy, roi) > 0.0
                };
                if allowed {
                    gate_roi[row + lx] = 1;
                }
            }
        }
    }
    let mask_512 = SourceMask::new(edge, edge, mask_grid)?;
    let preserved_512 = if roi.iris {
        Some(SourceMask::new(edge, edge, preserved)?)
    } else {
        None
    };
    let arc = Arc::new(CachedRoiMask {
        mask_512,
        preserved_512,
        any_nonzero,
        gate_roi,
    });
    cache.roi_masks.insert(key, arc.clone());
    Ok(arc)
}

#[derive(Clone)]
pub(super) struct CachedFeatureDelta512 {
    pub(super) roi_idx: usize,
    pub(super) edge: usize,
    pub(super) delta_512: Vec<f32>,
    pub(super) mask_512: Vec<f32>,
    pub(super) wocan_512: Option<Vec<f32>>,
}

pub(super) fn sparse_deltas(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    cancel: &CancellationToken,
) -> Result<(Vec<SparseDeltaPatch>, Vec<CachedFeatureDelta512>)> {
    let (w, h) = (cache.base.width, cache.base.height);
    let (rois, origin) = {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        (context.rois(stage).to_vec(), context.origin)
    };
    let rois_len = rois.len();
    let do_feather = stage == 23 || ((stage == 8 || stage == 9) && rois_len > 1);
    let edge = if stage == 7 || stage == 23 { 256 } else { 512 };
    let mut patches = Vec::with_capacity(rois_len);
    let mut cached_512 = Vec::with_capacity(rois_len);
    for (roi_idx, roi) in rois.into_iter().enumerate() {
        cancel.check()?;
        let rect = [
            roi.rect[0].saturating_sub(origin[0]),
            roi.rect[1].saturating_sub(origin[1]),
            roi.rect[2].saturating_sub(origin[0]).min(w),
            roi.rect[3].saturating_sub(origin[1]).min(h),
        ];
        let [l, t, r, b] = rect;
        if r <= l || b <= t {
            continue;
        }
        let cached_mask = roi_mask_cached(cache, roi, rect, edge)?;
        if !cached_mask.any_nonzero {
            continue;
        }
        let input = resized_source_cached(cache, strengths, rect, edge)?;
        let prepared = model.prepare_masked(
            &input,
            &cached_mask.mask_512,
            cached_mask.preserved_512.as_ref(),
        )?;
        let mut delta_512: Vec<f32> = prepared
            .endpoint()
            .pixels()
            .iter()
            .zip(input.pixels())
            .map(|(e, s)| e - s)
            .collect();
        let wocan_512 = {
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            refine_stage_delta_512(
                stage,
                context,
                roi,
                rect,
                edge,
                input.pixels(),
                cached_mask.mask_512.pixels(),
                &mut delta_512,
            )
        };

        let rw = (r - l) as usize;
        let rh = (b - t) as usize;
        let mut delta_roi = vec![0.0f32; rw * rh * 3];
        let mut body_mask_roi = if stage == 6 {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mut wocan_mask_roi = if wocan_512.is_some() {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mask_px = cached_mask.mask_512.pixels();
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        let max_e = edge - 1;

        // Precompute x upsampling indices/weights once
        let mut x0s = Vec::with_capacity(rw);
        let mut x1s = Vec::with_capacity(rw);
        let mut xts = Vec::with_capacity(rw);
        for lx in 0..rw {
            let fx = ((lx as f64 + 0.5) * edge_f / rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (rw as f32 * 0.12).max(2.0);
        let bh_f = (rh as f32 * 0.12).max(2.0);

        let gate_roi = &cached_mask.gate_roi;
        let delta_512_ref = &delta_512;
        if let Some(bm) = &mut body_mask_roi {
            delta_roi
                .par_chunks_exact_mut(rw * 3)
                .zip(bm.par_chunks_exact_mut(rw))
                .enumerate()
                .for_each(|(ly, (d_row, bm_row))| {
                    let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let gate_row = ly * rw;
                    for lx in 0..rw {
                        if gate_roi[gate_row + lx] == 0 {
                            continue;
                        }
                        let ix0 = x0s[lx];
                        let ix1 = x1s[lx];
                        let tx = xts[lx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = lx * 3;
                        for c in 0..3 {
                            let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = top * ity + bot * ty;
                        }
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        bm_row[lx] = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                    }
                });
        } else {
            let wocan_512_ref = wocan_512.as_deref();
            if let Some(wm) = &mut wocan_mask_roi {
                let w_src = wocan_512_ref.unwrap();
                delta_roi
                    .par_chunks_exact_mut(rw * 3)
                    .zip(wm.par_chunks_exact_mut(rw))
                    .enumerate()
                    .for_each(|(ly, (d_row, w_row))| {
                        let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        let gate_row = ly * rw;
                        for lx in 0..rw {
                            if gate_roi[gate_row + lx] == 0 {
                                continue;
                            }
                            let ix0 = x0s[lx];
                            let ix1 = x1s[lx];
                            let tx = xts[lx];
                            let itx = 1.0 - tx;
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            let mask_val =
                                (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                            let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                            if alpha <= 0.0 {
                                continue;
                            }
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * alpha;
                            }
                            let w00 = w_src[row0 + ix0];
                            let w10 = w_src[row0 + ix1];
                            let w01 = w_src[row1 + ix0];
                            let w11 = w_src[row1 + ix1];
                            w_row[lx] =
                                ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                                    .clamp(0.0, 1.0);
                        }
                    });
            } else {
                delta_roi
                    .par_chunks_exact_mut(rw * 3)
                    .enumerate()
                    .for_each(|(ly, d_row)| {
                        let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        let gate_row = ly * rw;
                        let wy = if do_feather {
                            let dy = (ly as f32 + 0.5).min((rh - ly) as f32 - 0.5);
                            let t_y = (dy / bh_f).clamp(0.0, 1.0);
                            t_y * t_y * (3.0 - 2.0 * t_y)
                        } else {
                            1.0
                        };
                        for lx in 0..rw {
                            if gate_roi[gate_row + lx] == 0 {
                                continue;
                            }
                            let ix0 = x0s[lx];
                            let ix1 = x1s[lx];
                            let tx = xts[lx];
                            let itx = 1.0 - tx;
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            let mask_val =
                                (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                            let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                            if alpha <= 0.0 {
                                continue;
                            }
                            let feather = if do_feather {
                                let dx = (lx as f32 + 0.5).min((rw - lx) as f32 - 0.5);
                                let t_x = (dx / bw_f).clamp(0.0, 1.0);
                                (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                            } else {
                                1.0
                            };
                            let weight = alpha * feather;
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * weight;
                            }
                        }
                    });
            }
        }
        cached_512.push(CachedFeatureDelta512 {
            roi_idx,
            edge,
            delta_512,
            mask_512: mask_px.to_vec(),
            wocan_512,
        });
        patches.push(SparseDeltaPatch {
            rect,
            delta: delta_roi,
            body_mask: body_mask_roi,
            wocan_mask: wocan_mask_roi,
        });
    }
    Ok((patches, cached_512))
}

/// Project cached 512x512 (or 256x256) feature deltas onto a clipped full-resolution region tile.
/// Samples using full-ROI UV coordinates so adjacent tiles are sub-pixel seamless without
/// expanding the region cache beyond its requested viewport bounds.
pub(super) fn sparse_deltas_from_cached(
    cache: &Cache,
    stage: usize,
    cached_deltas: &[CachedFeatureDelta512],
    cancel: &CancellationToken,
) -> Result<Vec<SparseDeltaPatch>> {
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let rois = context.rois(stage);
    let do_feather = stage == 23 || ((stage == 8 || stage == 9) && rois.len() > 1);
    let origin = context.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    let reg_x0 = origin[0];
    let reg_y0 = origin[1];
    let reg_x1 = reg_x0 + w;
    let reg_y1 = reg_y0 + h;
    let mut patches = Vec::new();
    for entry in cached_deltas {
        cancel.check()?;
        let Some(&roi) = rois.get(entry.roi_idx) else {
            continue;
        };
        let [rl, rt, rr, rb] = roi.rect;
        if rr <= rl || rb <= rt {
            continue;
        }
        let cl = rl.max(reg_x0);
        let ct = rt.max(reg_y0);
        let cr = rr.min(reg_x1);
        let cb = rb.min(reg_y1);
        if cr <= cl || cb <= ct {
            continue;
        }
        let edge = entry.edge;
        let edge_f = edge as f64;
        let max_e = edge.saturating_sub(1);
        let full_rw = (rr - rl) as usize;
        let full_rh = (rb - rt) as usize;
        let full_rw_f = full_rw as f64;
        let full_rh_f = full_rh as f64;
        let cw = (cr - cl) as usize;
        let ch = (cb - ct) as usize;
        let off_x = (cl - rl) as usize;
        let off_y = (ct - rt) as usize;

        let mut x0s = Vec::with_capacity(cw);
        let mut x1s = Vec::with_capacity(cw);
        let mut xts = Vec::with_capacity(cw);
        for dx in 0..cw {
            let full_lx = off_x + dx;
            let fx = ((full_lx as f64 + 0.5) * edge_f / full_rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (full_rw as f32 * 0.12).max(2.0);
        let bh_f = (full_rh as f32 * 0.12).max(2.0);
        let delta_512 = &entry.delta_512;
        let mask_px = &entry.mask_512;

        let mut delta_clip = vec![0.0f32; cw * ch * 3];
        let mut body_mask_clip = if stage == 6 {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut wocan_mask_clip = if entry.wocan_512.is_some() {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        if let Some(bm) = &mut body_mask_clip {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(bm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, bm_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        if mask_val <= 0.0 {
                            continue;
                        }
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = top * ity + bot * ty;
                        }
                        bm_row[dx] = mask_val;
                    }
                });
        } else if let Some(wm) = &mut wocan_mask_clip {
            let w_src = entry.wocan_512.as_deref().unwrap();
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(wm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, w_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * alpha;
                        }
                        let w00 = w_src[row0 + ix0];
                        let w10 = w_src[row0 + ix1];
                        let w01 = w_src[row1 + ix0];
                        let w11 = w_src[row1 + ix1];
                        w_row[dx] =
                            ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                                .clamp(0.0, 1.0);
                    }
                });
        } else {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .enumerate()
                .for_each(|(dy, d_row)| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let d_edge = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (d_edge / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let d_edge = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (d_edge / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let weight = alpha * feather;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * weight;
                        }
                    }
                });
        }
        patches.push(SparseDeltaPatch {
            rect: [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0],
            delta: delta_clip,
            body_mask: body_mask_clip,
            wocan_mask: wocan_mask_clip,
        });
    }
    Ok(patches)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn analysis(w: u32, h: u32) -> Arc<PhotoAnalysis> {
        let mut bank = vec![0; w as usize * h as usize * 68];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &mut bank[(y * w as usize + x) * 68..][..68];
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 8
                    && y < h as usize / 2
                {
                    p[3] = 220;
                    p[12] = 255;
                }
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 2
                    && y < 7 * h as usize / 8
                {
                    p[4] = 190;
                }
                for cx in [w as usize * 3 / 8, w as usize * 5 / 8] {
                    if x.abs_diff(cx) < w as usize / 20
                        && y.abs_diff(h as usize / 3) < h as usize / 40
                    {
                        p[15] = 255;
                    }
                    if x.abs_diff(cx) < w as usize / 80
                        && y.abs_diff(h as usize / 3) < h as usize / 60
                    {
                        p[16] = 255;
                    }
                }
            }
        }
        let face = pm_ai::Face {
            bbox: [
                w as f32 / 4.0,
                h as f32 / 8.0,
                3.0 * w as f32 / 4.0,
                h as f32 / 2.0,
            ],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: vec![],
            skin_tone: [0.5; 3],
            person_id: None,
            instance_id: None,
            regions: Some(pm_ai::FaceRegions {
                eye_l: [w as f32 * 3.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                eye_r: [w as f32 * 5.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                mouth: [0.0; 4],
            }),
        };
        Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: vec![face],
                ..Default::default()
            },
            source_width: w,
            source_height: h,
            proxy_width: w,
            proxy_height: h,
            person_count: 1,
            local_tone_bank: Some(bank),
            face_mask_rgba: None,
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
        })
    }
    #[test]
    fn masks_follow_crop_rotation_flip_and_preserve_iris() -> Result<()> {
        let a = analysis(96, 128);
        let mut p = AdjustParams::default();
        for turn in 0..4 {
            p.crop.quarter_turns = turn;
            for flip in [false, true] {
                p.crop.flip_h = flip;
                let c = Context::new(a.clone(), &p, (384, 512))?;
                let point = c.crop.source_to_output([36.5, 43.5]);
                let (x, y) = (point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5);
                assert!(c.mask(x, y, 0, 15) > 0.0);
                let roi = Roi {
                    rect: [0, 0, 384, 512],
                    slot: 0,
                    semantic: 15,
                    iris: true,
                    mode: MaskMode::Standard,
                };
                assert_eq!(c.allowed(x, y, roi), 0.0);
                let point = c.crop.source_to_output([28.5, 90.5]);
                assert!(c.mask(point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5, 0, 4) > 0.0);
            }
        }
        p.active_face = 1.0;
        let c = Context::new(a, &p, (384, 512))?;
        assert!(c.heads.is_empty() && c.eyes.is_empty() && c.bodies.is_empty());
        Ok(())
    }
    #[test]
    #[ignore = "requires local retouch models, CPU worker and GPU ORT"]
    fn actual_features_sdk_preview_region_export_and_cache() -> Result<()> {
        let output = PathBuf::from(std::env::var("PM_FEATURE_SDK_OUTPUT")?);
        fs::create_dir_all(&output)?;
        let (w, h) = (384, 288);
        let input = image::imageops::resize(
            &image::open(std::env::var("PM_RETOUCH_TEST_IMAGE")?)?.to_rgb8(),
            w,
            h,
            image::imageops::FilterType::Triangle,
        );
        let path = output.join("input.png");
        input.save(&path)?;
        let mut config = SdkConfig::from_environment();
        config.backend = Backend::Cpu;
        config.cache_dir = None;
        let mut session = Session::new(config)?;
        session.open(&path)?;
        let a = analysis(w, h);
        install_analysis(&mut session, a.clone())?;
        let full = PreviewOptions {
            max_width: 0,
            max_height: 0,
            neutral_compare: false,
        };
        let base = session.render_preview(&Recipe::default(), full)?;
        let mut results = vec![];
        for i in 3..COUNT {
            let mut recipe = Recipe::default();
            match i {
                3 => recipe.params.retouch_flw = 100.0,
                4 => recipe.params.retouch_face_skin_unify = 100.0,
                5 => recipe.params.retouch_body_hlsmooth = 100.0,
                6 => recipe.params.retouch_body_neutral_gray = 100.0,
                _ => recipe.params.retouch_eye_hxs = 100.0,
            };
            let start = Instant::now();
            let frame = session.render_preview(&recipe, full)?;
            let cold = start.elapsed().as_secs_f64() * 1000.0;
            let c = Context::new(a.clone(), &recipe.params, (w, h))?;
            let mut changed = 0;
            for y in 0..h {
                for x in 0..w {
                    let offset = (y * w + x) as usize * 4;
                    let allowed = c.rois(i).iter().any(|r| {
                        x >= r.rect[0]
                            && x < r.rect[2]
                            && y >= r.rect[1]
                            && y < r.rect[3]
                            && c.allowed(x as f64, y as f64, *r) > 0.0
                    });
                    if !allowed {
                        assert_eq!(
                            &frame.rgba[offset..offset + 4],
                            &base.rgba[offset..offset + 4],
                            "protected pixel {i}:{x},{y}"
                        );
                    }
                    if frame.rgba[offset..offset + 3] != base.rgba[offset..offset + 3] {
                        changed += 1;
                    }
                }
            }
            if i != 7 {
                assert!(changed > 0, "model {} made no change", PRESETS[i].key());
            }
            let model = session.retouch.models[i].as_ref().unwrap();
            assert_eq!(
                model.execution_provider(),
                Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cuda)
            );
            let start = Instant::now();
            let repeat = session.render_preview(&recipe, full)?;
            assert_eq!(repeat.rgba, frame.rgba);
            let warm = start.elapsed().as_secs_f64() * 1000.0;
            let region = session.render_region(&recipe, 90, 60, 170, 130, false)?;
            assert_eq!(
                region.rgba,
                crop_frame(
                    &Frame {
                        width: w,
                        height: h,
                        rgba: frame.rgba.clone(),
                        gpu_ms: 0.0,
                        mip: 0
                    },
                    90,
                    60,
                    170,
                    130
                )
                .rgba
            );
            let exported = output.join(format!("{}.png", PRESETS[i].key()));
            session.export(
                &recipe,
                ExportOptions {
                    path: exported.clone(),
                    format: "png".into(),
                    quality: 100,
                },
            )?;
            assert_eq!(image::open(exported)?.to_rgba8().into_raw(), frame.rgba);
            results.push(serde_json::json!({"preset":PRESETS[i].key(),"cold_ms":cold,"cached_ms":warm,"changed_pixels":changed,"provider":"Cuda","protected_exact":true,"region_export_exact":true}));
        }
        let mut cascade = Recipe::default();
        cascade.params.retouch_blemish = 30.0;
        cascade.params.retouch_textured = 40.0;
        cascade.params.retouch_neutral_gray = 50.0;
        cascade.params.retouch_flw = 60.0;
        cascade.params.retouch_face_skin_unify = 70.0;
        cascade.params.retouch_body_hlsmooth = 80.0;
        cascade.params.retouch_body_neutral_gray = 90.0;
        cascade.params.retouch_eye_hxs = 100.0;
        let all = session.render_preview(&cascade, full)?;
        for (i, stage) in session.retouch.caches[1]
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .enumerate()
        {
            let degs = degrees(&cascade.params);
            if degs[i] != 0.0 {
                assert!(stage_matches(stage, stage_upstream(&degs, i)));
            }
        }
        cascade.params.retouch_eye_hxs = 50.0;
        let strength_changed = session.render_preview(&cascade, full)?;
        assert_eq!((strength_changed.width, strength_changed.height), (w, h));
        let original = session.render_preview(
            &cascade,
            PreviewOptions {
                neutral_compare: true,
                ..full
            },
        )?;
        assert_eq!(original.rgba, base.rgba);
        let mut rotated = cascade.clone();
        rotated.params.crop.quarter_turns = 1;
        let rotated_frame = session.render_preview(&rotated, full)?;
        let rotated_region = session.render_region(&rotated, 50, 80, 130, 170, false)?;
        assert_eq!(
            rotated_region.rgba,
            crop_frame(
                &Frame {
                    width: rotated_frame.width,
                    height: rotated_frame.height,
                    rgba: rotated_frame.rgba,
                    gpu_ms: 0.0,
                    mip: 0
                },
                50,
                80,
                130,
                170
            )
            .rgba
        );
        image::save_buffer(
            output.join("cascade.png"),
            &all.rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )?;
        fs::write(
            output.join("results.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"models":results,"all_eight_cascade":true,"original_exact":true,"rotated_region_exact":true}),
            )?,
        )?;
        Ok(())
    }
    #[test]
    fn features_accept_crop_and_shape_warp() {
        let mut p = AdjustParams::default();
        p.crop.quarter_turns = 1;
        assert!(validate_feature_geometry(&p).is_ok());
        p.long_legs = 20.0;
        p.face_slim = 35.0;
        assert!(validate_feature_geometry(&p).is_ok());
    }
    #[test]
    fn sdk_body_neutral_mix_uses_cached_condition_and_all_degrees() -> Result<()> {
        let masks = [0.0f32, 0.25, 0.75, 1.0];
        let stages = [Some(Stage {
            upstream: vec![],
            data: StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 4, 1],
                delta: vec![0.6; 12],
                body_mask: Some(masks.to_vec()),
                wocan_mask: None,
            }]),
        })];
        for degree in 0..=100 {
            let mut source = vec![0.2; 12];
            apply_sparse_stages(&mut source, 4, &stages, &[degree as f32], 0.0, &[], true)?;
            for (i, m) in masks.iter().copied().enumerate() {
                let ratio = if m == 0.0 {
                    0.0
                } else {
                    (2.0 * m * degree as f32 / 100.0).min(1.0) / (2.0 * m).min(1.0)
                };
                assert!((source[i * 3] - (0.2 + 0.6 * ratio)).abs() < 1e-6);
            }
        }
        Ok(())
    }
    #[test]
    fn skin_masks_exclude_lips_teeth_eyes_brows_and_background() -> Result<()> {
        let mut a = (*analysis(96, 128)).clone();
        let mut bank = a.local_tone_bank.clone().unwrap();
        let set_pt = |bank: &mut [u8], x: usize, y: usize, ch: usize, val: u8| {
            bank[(y * 96 + x) * 68 + ch] = val;
        };
        // Inside face skin region (x in 25..71, y in 17..63): place brow (6), lips (8), teeth (9).
        // Outside face/body skin: x = 5, y = 5 is background (all skin channels = 0).
        set_pt(&mut bank, 36, 24, 6, 255); // brow overlapping faceSkin
        set_pt(&mut bank, 48, 52, 8, 255); // lips overlapping faceSkin
        set_pt(&mut bank, 52, 52, 9, 255); // teeth overlapping faceSkin
        a.local_tone_bank = Some(bank);
        let a = Arc::new(a);
        let p = AdjustParams::default();
        let c = Context::new(a, &p, (96, 128))?;
        let [all_skin, face_skin] = c.build_skin_masks(96, 128, -1.0, true, true)?;
        let mut all = vec![0.0f32; 96 * 128];
        let mut face = vec![0.0f32; 96 * 128];
        all_skin.unwrap().read(0, &mut all)?;
        face_skin.unwrap().read(0, &mut face)?;
        let idx = |x: usize, y: usize| y * 96 + x;
        // Cheek (pure faceSkin) stays enabled
        assert!(all[idx(48, 30)] > 0.8);
        assert!(face[idx(48, 30)] > 0.8);
        // Body skin enables all_skin (blemish/textured) but excludes face_skin (neutralGray)
        assert!(all[idx(48, 80)] > 0.7);
        assert_eq!(face[idx(48, 80)], 0.0);
        // Brow, eye/iris, lips, teeth, and background are excluded from both masks
        for (x, y) in [(36, 24), (36, 42), (48, 52), (52, 52), (5, 5)] {
            assert_eq!(all[idx(x, y)], 0.0, "all_skin leaked at ({x},{y})");
            assert_eq!(face[idx(x, y)], 0.0, "face_skin leaked at ({x},{y})");
        }
        let face_roi = Roi {
            rect: [0, 0, 96, 128],
            slot: 0,
            semantic: 3,
            iris: false,
            mode: MaskMode::Standard,
        };
        assert_eq!(c.allowed(48.0, 52.0, face_roi), 0.0);
        assert_eq!(c.allowed(52.0, 52.0, face_roi), 0.0);
        assert_eq!(c.allowed(36.0, 24.0, face_roi), 0.0);
        assert!(c.allowed(48.0, 30.0, face_roi) > 0.8);
        Ok(())
    }
    #[test]
    fn armpit_rois_follow_pose_shoulders_for_furu() -> Result<()> {
        let mut a = (*analysis(200, 300)).clone();
        let mut kps = [[0.0f32; 3]; 17];
        kps[5] = [60.0, 120.0, 0.95];  // left shoulder
        kps[6] = [140.0, 120.0, 0.95]; // right shoulder (shoulder_w = 80)
        kps[11] = [70.0, 220.0, 0.90]; // left hip
        kps[12] = [130.0, 220.0, 0.90];// right hip
        a.context.poses.push(pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [40.0, 40.0, 160.0, 280.0],
            score: 0.95,
            keypoints: kps,
            face_index: Some(0),
            reliability: 1.0,
        });
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (200, 300))?;
        let furu_rois = c.rois(23);
        assert_eq!(furu_rois.len(), 2, "expected distinct left & right armpit ROIs");
        // Left armpit centered near (60 + 8 = 68, 120 + 22.4 = 142.4) with radius ~28.8
        let l = furu_rois[0].rect;
        let r = furu_rois[1].rect;
        let lcx = (l[0] + l[2]) as f32 * 0.5;
        let lcy = (l[1] + l[3]) as f32 * 0.5;
        let rcx = (r[0] + r[2]) as f32 * 0.5;
        let rcy = (r[1] + r[3]) as f32 * 0.5;
        assert!((lcx - 68.0).abs() < 3.0 && (lcy - 142.4).abs() < 3.0, "left armpit center ({lcx},{lcy})");
        assert!((rcx - 132.0).abs() < 3.0 && (rcy - 142.4).abs() < 3.0, "right armpit center ({rcx},{rcy})");
        assert!(l[2] - l[0] < 70 && r[2] - r[0] < 70, "armpit ROIs must be tight local crops");
        Ok(())
    }

    #[test]
    fn resampling_preserves_constant_and_pixel_centers() {
        let a = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(bilinear(0.0, 0.0, 2, 2, |x, y| a[y * 2 + x]), 0.0);
        assert_eq!(bilinear(0.5, 0.5, 2, 2, |x, y| a[y * 2 + x]), 1.5);
        assert_eq!(bilinear(-9.0, 9.0, 2, 2, |x, y| a[y * 2 + x]), 2.0);
        assert_eq!(bilinear(0.3, 0.8, 2, 2, |_, _| 0.375), 0.375);
    }

    #[test]
    fn wocan_keep_protects_pretarsal_pixels_while_removing_eyebag() -> Result<()> {
        // 2 pixels: pixel 0 is pretarsal 卧蚕 (wocan=1.0), pixel 1 is lower eye-bag (wocan=0.0)
        let stages = [Some(Stage {
            upstream: vec![],
            data: StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 2, 1],
                delta: vec![0.30; 6],
                body_mask: None,
                wocan_mask: Some(vec![1.0, 0.0]),
            }]),
        })];
        let mut src_no_keep = vec![0.40; 6];
        apply_sparse_stages(&mut src_no_keep, 2, &stages, &[100.0], 0.0, &[], true)?;
        assert!((src_no_keep[0] - 0.70).abs() < 1e-5);
        assert!((src_no_keep[3] - 0.70).abs() < 1e-5);

        let mut src_keep = vec![0.40; 6];
        apply_sparse_stages(&mut src_keep, 2, &stages, &[100.0], 1.0, &[], true)?;
        assert!((src_keep[0] - 0.40).abs() < 1e-5, "wocan pixel must stay preserved");
        assert!((src_keep[3] - 0.70).abs() < 1e-5, "lower eyebag pixel must stay removed");
        Ok(())
    }

    #[test]
    fn body_blemish_extracts_separate_connected_component_rois() -> Result<()> {
        let (w, h) = (160u32, 200u32);
        let mut a = (*analysis(w, h)).clone();
        let mut bank = vec![0u8; w as usize * h as usize * 68];
        // Two separated exposed arms: left (x 10..40, y 70..140) and right (x 120..150, y 70..140)
        for y in 70..140 {
            for x in 10..40 {
                bank[(y * w as usize + x) * 68 + 4] = 220;
            }
            for x in 120..150 {
                bank[(y * w as usize + x) * 68 + 4] = 220;
            }
        }
        a.local_tone_bank = Some(bank);
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (w, h))?;
        let rois = c.rois(8);
        assert!(rois.len() >= 2, "expected separate connected-component body blemish ROIs, got {}", rois.len());
        assert!(rois[0].rect[2] - rois[0].rect[0] < 120, "body blemish ROI should be tight local crop");
        Ok(())
    }

    #[test]
    fn strict_mole_landmark_protection_blocks_nostrils_and_eyes() {
        let mut lm = vec![[128.0f32, 128.0f32]; 106];
        // Nose wings & nostrils
        lm[72] = [128.0, 96.0];
        lm[77] = [110.0, 140.0];
        lm[78] = [118.0, 144.0];
        lm[79] = [122.0, 145.0];
        lm[80] = [128.0, 146.0];
        lm[83] = [146.0, 140.0];
        lm[84] = [134.0, 145.0];
        lm[85] = [138.0, 144.0];
        // Left & right eyes
        for i in 33..43 {
            lm[i] = [92.0 + (i - 33) as f32 * 2.0, 96.0 + ((i % 2) as f32) * 8.0];
        }
        for i in 87..97 {
            lm[i] = [148.0 + (i - 87) as f32 * 2.0, 96.0 + ((i % 2) as f32) * 8.0];
        }
        let prot = rasterize_strict_mole_landmark_protection(&lm, 256);
        // Left & right nostrils must be fully protected
        assert!(prot[144 * 256 + 120] > 0.95, "left nostril must be protected");
        assert!(prot[144 * 256 + 136] > 0.95, "right nostril must be protected");
        // Cheek far from organs must remain unprotected (0.0) so real cheek moles are removed
        assert_eq!(prot[165 * 256 + 70], 0.0, "clean cheek skin must allow mole removal");
    }
}
