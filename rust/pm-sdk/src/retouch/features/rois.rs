use super::*;
use crate::retouch::dsp::bilinear;

impl Context {
    pub(crate) fn is_makeup_protect_enabled(&self) -> bool {
        self.makeup_protect && !self.makeup_proxy.is_empty()
    }

    pub(in crate::retouch) fn rects_for_strengths(&self, strengths: &[f32; COUNT]) -> Vec<[u32; 4]> {
        (0..COUNT)
            .filter(|&i| strengths[i] != 0.0 && !is_tiled_stage(i))
            .flat_map(|i| self.rois(i).iter().map(|roi| roi.rect))
            .collect()
    }

    pub(super) fn rois(&self, stage: usize) -> &[Roi] {
        use StageId as S;
        match StageId::from_index(stage) {
            Some(
                S::BlemishMultiHead
                | S::Flw
                | S::FaceSkinUnify
                | S::Ttw
                | S::Yzw
                | S::Hyq
                | S::Qyd
                | S::Qwc
                | S::Mow
                | S::Czw
                | S::Qhq
                | S::Qhz
                | S::Wg
                | S::Lk
                | S::Qyg
                | S::Bbw
                | S::Ljw
                | S::Zzw
                | S::MakeupRemoval
                | S::Plump,
            ) => &self.heads,
            Some(S::Yjfg) => &self.eye_face_heads,
            Some(S::Sypt) => &self.sypt_heads,
            Some(S::Quzhi) => &self.quzhi_heads,
            Some(S::Cw) => &self.lip_heads,
            Some(S::ToothRepair | S::Ycxc | S::Ycby) => &self.teeth_heads,
            Some(S::Jw) => &self.neck_heads,
            Some(S::ClavicleEnhance) => &self.clavicles,
            Some(S::Sxb | S::JawlineEnhance) => &self.sxb_heads,
            Some(
                S::BodyHlSmooth
                | S::BodyNeutralGray
                | S::BodySkinUnify
                | S::BodyBlemish
                | S::BodyBlemishDeep
                | S::FootVeins
                | S::StretchMarks
                | S::TattooRemove,
            ) => {
                &self.body_blemish_rois
            }
            Some(S::Furu) => &self.upper_bodies,
            Some(S::HandVeins | S::HandNeutral) => &self.hands,
            Some(S::EyeHxs | S::EyeWhiten | S::EyelidGen) => &self.eyes,
            Some(S::Qsf) => &self.hair_halos,
            Some(
                S::HairSmooth
                | S::HairGloss
                | S::HairGray
                | S::HairColPos
                | S::HairColNeg,
            ) => &self.hairs,
            Some(S::HairPart) => &self.hair_parts,
            Some(S::HairStrand) => &self.hair_strands,
            Some(S::ClothesDetail | S::ClothesCoarse) => &self.clothes,
            _ => &[],
        }
    }
    /// Connected-component exposed body-skin ROIs (`BodySkin[4] \ AllFace[12]`) matching
    /// `prepare_exposed_skin_inputs.py` so arms, neck/chest, and legs are inferred at crisp
    /// local resolution rather than crushed inside one full-person bounding box.
    pub(super) fn body_blemish_rois_for_slot(&self, slot: usize) -> Vec<[u32; 4]> {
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
    pub(super) fn hand_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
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
    pub(crate) fn pose_for_slot(&self, slot: usize, face_id: i32) -> Option<&pm_ai::pose::PoseInstance> {
        let faces = &self.analysis.context.faces;
        let poses = &self.analysis.context.poses;
        if poses.is_empty() {
            return None;
        }
        let face_idx = usize::try_from(face_id).ok();
        let face_opt = face_idx.and_then(|id| faces.get(id));
        face_idx
            .and_then(|fid| poses.iter().find(|p| p.face_index == Some(fid)))
            .or_else(|| {
                face_opt
                    .and_then(|f| f.person_id)
                    .and_then(|pid| poses.iter().find(|p| p.person_id == pid))
            })
            .or_else(|| poses.iter().find(|p| p.person_id as usize == slot))
            .or_else(|| (poses.len() == 1 && slot == 0).then(|| &poses[0]))
    }
    pub(super) fn armpit_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
        let Some(pose) = self.pose_for_slot(slot, face_id) else {
            return Vec::new();
        };
        let face_opt = usize::try_from(face_id)
            .ok()
            .and_then(|id| self.analysis.context.faces.get(id));
        let kps = &pose.keypoints;
        // COCO-17: 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow, 11=left_hip, 12=right_hip
        let l_sh = kps[5];
        let r_sh = kps[6];
        let l_el = kps[7];
        let r_el = kps[8];
        let l_hip = kps[11];
        let r_hip = kps[12];
        let kp_ok = |kp: [f32; 3], thr: f32| kp[2] >= thr && kp[0].is_finite() && kp[1].is_finite();
        let l_ok = kp_ok(l_sh, 0.25);
        let r_ok = kp_ok(r_sh, 0.25);
        let lh_ok = kp_ok(l_hip, 0.20);
        let rh_ok = kp_ok(r_hip, 0.20);
        let le_ok = kp_ok(l_el, 0.25);
        let re_ok = kp_ok(r_el, 0.25);
        let mut rects = Vec::new();
        if !l_ok && !r_ok {
            return rects;
        }

        let (sh_mx, sh_my) = match (l_ok, r_ok) {
            (true, true) => ((l_sh[0] + r_sh[0]) as f64 * 0.5, (l_sh[1] + r_sh[1]) as f64 * 0.5),
            (true, false) => (l_sh[0] as f64, l_sh[1] as f64),
            (false, true) => (r_sh[0] as f64, r_sh[1] as f64),
            (false, false) => unreachable!(),
        };
        let hip_mid = match (lh_ok, rh_ok) {
            (true, true) => Some(((l_hip[0] + r_hip[0]) as f64 * 0.5, (l_hip[1] + r_hip[1]) as f64 * 0.5)),
            (true, false) => Some((l_hip[0] as f64, l_hip[1] as f64)),
            (false, true) => Some((r_hip[0] as f64, r_hip[1] as f64)),
            (false, false) => None,
        };
        let sh_dx = if l_ok && r_ok { (r_sh[0] - l_sh[0]) as f64 } else { 0.0 };
        let sh_dy = if l_ok && r_ok { (r_sh[1] - l_sh[1]) as f64 } else { 0.0 };
        let sh_w = sh_dx.hypot(sh_dy);

        // Pose-angle-invariant anatomical torso scale (`ref_scale`) so side-profile poses where
        // 2D `sh_w` collapses near zero still place the armpit ROI cleanly below the shoulder joint
        // instead of shrinking onto the shoulder strap.
        let torso_h = hip_mid.map_or(0.0, |(hx, hy)| (hx - sh_mx).hypot(hy - sh_my));
        let torso_scale = torso_h * 0.66;
        let l_arm = if l_ok && le_ok {
            ((l_el[0] - l_sh[0]) as f64).hypot((l_el[1] - l_sh[1]) as f64)
        } else {
            0.0
        };
        let r_arm = if r_ok && re_ok {
            ((r_el[0] - r_sh[0]) as f64).hypot((r_el[1] - r_sh[1]) as f64)
        } else {
            0.0
        };
        let arm_raw = l_arm.max(r_arm) * 1.15;
        let arm_scale = if torso_scale > 16.0 {
            arm_raw.min(torso_scale * 1.45)
        } else {
            arm_raw
        };
        let face_scale = face_opt.map_or(0.0, |f| (f.bbox[2] - f.bbox[0]).abs() as f64 * 2.1);
        let mut ref_scale = sh_w.max(torso_scale).max(arm_scale);
        if ref_scale < 16.0 {
            ref_scale = face_scale;
        }
        if ref_scale < 16.0 {
            return rects;
        }

        let (down_x, down_y) = if let Some((hx, hy)) = hip_mid {
            let vx = hx - sh_mx;
            let vy = hy - sh_my;
            let len = vx.hypot(vy);
            if len > 10.0 { (vx / len, vy / len) } else { (0.0, 1.0) }
        } else if sh_w > 12.0 {
            let (px, py) = (-sh_dy / sh_w, sh_dx / sh_w);
            if py >= 0.0 { (px, py) } else { (-px, -py) }
        } else {
            (0.0, 1.0)
        };

        // Front / 3/4 pose: emit tight left & right armpit ROIs centered on the armpit crease
        // (`0.34 * ref_scale` below each shoulder, `0.08 * sh_w` inward, `radius = 0.28 * ref_scale`)
        // matching the 256x256 BreastRemoval reference framing while staying clear of neck/collarbone.
        if l_ok && r_ok && sh_w >= ref_scale * 0.42 {
            let in_x = sh_dx / sh_w;
            let in_y = sh_dy / sh_w;
            let radius = ref_scale * 0.28;
            let centers = [
                (
                    l_sh[0] as f64 + down_x * ref_scale * 0.34 + in_x * sh_w * 0.08,
                    l_sh[1] as f64 + down_y * ref_scale * 0.34 + in_y * sh_w * 0.08,
                ),
                (
                    r_sh[0] as f64 + down_x * ref_scale * 0.34 - in_x * sh_w * 0.08,
                    r_sh[1] as f64 + down_y * ref_scale * 0.34 - in_y * sh_w * 0.08,
                ),
            ];
            for (cx, cy) in centers {
                if let Some(rect) = self.project([cx - radius, cy - radius, cx + radius, cy + radius], 1.0) {
                    rects.push(rect);
                }
            }
        } else {
            // Side-profile pose (collapsed `sh_w` or single visible shoulder): emit one centered
            // armpit ROI using `ref_scale` so it lands on the actual armpit fold, not the shoulder strap.
            let radius = ref_scale * 0.30;
            let cx = sh_mx + down_x * ref_scale * 0.36;
            let cy = sh_my + down_y * ref_scale * 0.36;
            if let Some(rect) = self.project([cx - radius, cy - radius, cx + radius, cy + radius], 1.0) {
                rects.push(rect);
            }
        }
        rects
    }

    /// Scan `local_tone_bank` once for all 4 slots and the 4 semantic classes `[1, 3, 4, 5]`
    /// (clothes, face, body, hair) so `Context::new` avoids 24+ full-bank passes.
    pub(super) fn scan_semantic_bounds(&self) -> [[[usize; 4]; 4]; 4] {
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
    pub(super) fn project(&self, source: [f64; 4], expansion: f64) -> Option<[u32; 4]> {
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
    #[inline]
    fn output_to_warped_source(&self, x: f64, y: f64) -> [f64; 2] {
        let xy = self.crop.output_to_source([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ]);
        let sy_s = crate::masks::eval_leg_stretch_y(
            xy[1] as f32,
            self.analysis.source_height.max(1) as f32,
            self.leg_k,
        );
        if let Some(ref wf) = self.warp_field {
            let (dx, dy) = wf.sample_at_source(xy[0] as f32, sy_s);
            [xy[0] + dx as f64, sy_s as f64 + dy as f64]
        } else {
            [xy[0], sy_s as f64]
        }
    }
    // x/y are output pixel indices in the full canvas, including region origin.
    pub(crate) fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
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
    pub(super) fn protection(&self, x: f64, y: f64, slot: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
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
    pub(crate) fn makeup_protection(&self, x: f64, y: f64) -> f32 {
        if !self.makeup_protect || self.makeup_proxy.is_empty() {
            return 0.0;
        }
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        bilinear(mx, my, pw, ph, |px, py| self.makeup_proxy[py * pw + px])
    }
    pub(super) fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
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
            MaskMode::UpperEyelidOnly => {
                // Strictly gate eyelid-tape removal (`Sypt`) to the bilateral upper-eyelid arc
                // above `regions.eye_l` / `regions.eye_r`, excluding sclera/iris/eyes/brows so
                // mouth, beard, nose, and cheeks are guaranteed 0.0000 leakage.
                let face_id = self
                    .analysis
                    .slot_faces
                    .get(roi.slot)
                    .copied()
                    .unwrap_or(-1);
                let Some(regions) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                    .and_then(|f| f.regions)
                else {
                    return 0.0;
                };
                let xy = self.output_to_warped_source(x, y);
                let sx = xy[0] as f32;
                let sy = xy[1] as f32;
                let mut band = 0.0f32;
                for [cx, cy, r] in [regions.eye_l, regions.eye_r] {
                    if r <= 1.0 {
                        continue;
                    }
                    let dx = (sx - cx).abs();
                    let dy = sy - cy;
                    // Smooth horizontal span |dx| <= 1.55*r, vertical span [-1.45*r, +0.18*r]
                    let wx = 1.0 - crate::retouch::dsp::smoothstep(1.25 * r, 1.60 * r, dx);
                    let wy_top = crate::retouch::dsp::smoothstep(-1.50 * r, -1.15 * r, dy);
                    let wy_bot = 1.0 - crate::retouch::dsp::smoothstep(-0.08 * r, 0.20 * r, dy);
                    band = band.max(wx * wy_top * wy_bot);
                }
                if band <= 1e-4 {
                    return 0.0;
                }
                let eye_excl = self
                    .mask(x, y, roi.slot, 7)
                    .max(self.mask(x, y, roi.slot, 15))
                    .max(self.mask(x, y, roi.slot, 16))
                    .max(self.mask(x, y, roi.slot, 6));
                let skin = m.max(self.mask(x, y, roi.slot, 12));
                return (skin * band * (1.0 - (eye_excl * 1.35).clamp(0.0, 1.0))).clamp(0.0, 1.0);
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
    pub(in crate::retouch) fn build_skin_masks(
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
            let origin = self.origin;
            let src_w = a.source_width as f64;
            let src_h = a.source_height as f64;
            if let Some(Pixels::Memory(ref mut buf)) = out_all {
                buf.par_chunks_exact_mut(wu).enumerate().for_each(|(py, row)| {
                    let cy = (py as u32 + origin[1]) as f64;
                    for px in 0..wu {
                        let cx = (px as u32 + origin[0]) as f64;
                        let xy = self.output_to_warped_source(cx, cy);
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
                        let xy = self.output_to_warped_source(cx, cy);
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
                    let xy = self.output_to_warped_source(cx, cy);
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
