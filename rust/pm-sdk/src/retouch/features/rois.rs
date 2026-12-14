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

    pub(in crate::retouch) fn rois(&self, stage: usize) -> &[Roi] {
        use StageId as S;
        match StageId::from_index(stage) {
            Some(
                S::Blemish
                | S::BlemishMultiHead
                | S::FaceSkinUnify
                | S::Hyq
                | S::Qyd
                | S::Qwc
                | S::Qhq
                | S::Qhz
                | S::Wg
                | S::Lk
                | S::Qyg
                | S::MakeupRemoval
                | S::Plump,
            ) => &self.heads,
            Some(
                S::Flw
                | S::Ttw
                | S::Yzw
                | S::Mow
                | S::Czw
                | S::Bbw
                | S::Ljw
                | S::Zzw,
            ) => self.wrinkle_head_rois(),
            Some(S::Yjfg) => Self::derive_from_slice(&self.eye_face_heads, &self.heads, 12, MaskMode::Standard),
            Some(S::Sypt) => Self::derive_from_slice(&self.sypt_heads, &self.heads, 3, MaskMode::UpperEyelidOnly),
            Some(S::Quzhi) => Self::derive_from_slice(&self.quzhi_heads, &self.heads, 3, MaskMode::StrictMole),
            Some(S::Cw) => Self::derive_from_slice(&self.lip_heads, &self.heads, 3, MaskMode::IncludeLips),
            Some(S::ToothRepair | S::Ycxc | S::Ycby) => Self::derive_from_slice(&self.teeth_heads, &self.heads, 9, MaskMode::TeethDilated),
            Some(S::Jw) => Self::derive_from_slice(&self.neck_heads, &self.full_heads, 13, MaskMode::Standard),
            Some(S::ClavicleEnhance) => self.clavicle_rois(),
            Some(S::Sxb | S::JawlineEnhance) => self.sxb_rois(),
            Some(
                S::BodyNeutralGray
                | S::BodySkinUnify
                | S::BodyBlemish
                | S::BodyBlemishDeep
                | S::FootVeins
                | S::StretchMarks
                | S::TattooRemove,
            ) => {
                self.body_blemish_rois()
            }
            Some(S::Furu) => self.upper_body_rois(),
            Some(S::HandVeins | S::HandNeutral) => self.hand_rois(),
            Some(S::EyeHxs) => self.eye_hxs_rois(),
            Some(S::EyeWhiten | S::EyelidGen) => &self.eyes,
            Some(S::Qsf) => &self.hair_halo_rois().1,
            Some(
                S::HairSmooth
                | S::HairGloss
                | S::HairGray
                | S::HairColPos
                | S::HairColNeg,
            ) => &self.hairs,
            Some(S::HairPart) => Self::derive_from_slice(&self.hair_parts, &self.hairs, 5, MaskMode::HairDilated(4)),
            Some(S::HairStrand) => &self.hair_halo_rois().0,
            Some(S::ClothesDetail | S::ClothesCoarse) => self.clothes_rois(),
            _ => &[],
        }
    }

    pub(super) fn project_raw_bound(&self, slot: usize, cls_idx: usize, exp: f64) -> Option<[u32; 4]> {
        let [l, t, r, b] = self.raw_bounds[slot][cls_idx];
        if r <= l || b <= t {
            return None;
        }
        let a = &self.analysis;
        let (w, h) = (a.proxy_width as f64, a.proxy_height as f64);
        self.project(
            [
                l as f64 * a.source_width as f64 / w,
                t as f64 * a.source_height as f64 / h,
                r as f64 * a.source_width as f64 / w,
                b as f64 * a.source_height as f64 / h,
            ],
            exp,
        )
    }

    fn derive_from_slice<'a>(
        cell: &'a std::sync::OnceLock<Vec<Roi>>,
        base: &[Roi],
        semantic: usize,
        mode: MaskMode,
    ) -> &'a [Roi] {
        cell.get_or_init(|| {
            base.iter()
                .map(|r| Roi {
                    semantic,
                    mode,
                    ..*r
                })
                .collect()
        })
    }

    /// Training-aligned face ROI for dedicated facial wrinkle stages (`Flw/Ttw/Yzw/Mow/Czw/Bbw/Ljw/Zzw`).
    /// Keeps face-skin height near the ~0.77-0.80 training framing (`1.26x` base, `1.30x` when warped)
    /// instead of shrinking faces inside the wider `1.40x/1.55x` general head box.
    fn wrinkle_head_rois(&self) -> &[Roi] {
        self.wrinkle_heads.get_or_init(|| {
            let exp = if self.warp_active { 1.30 } else { 1.26 };
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                if let Some(rect) = self.project_raw_bound(slot, 1, exp) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: 3,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    fn sxb_rois(&self) -> &[Roi] {
        self.sxb_heads.get_or_init(|| {
            let mut rois = Vec::new();
            let sxb_exp = if self.warp_active { 1.52 } else { 1.42 };
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let [l, t, r, b] = self.raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &self.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let shift_y = (sb - st) * 0.12;
                    if let Some(rect) = self.project([sl, st + shift_y, sr, sb + shift_y], sxb_exp) {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: 2,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            rois
        })
    }

    fn clavicle_rois(&self) -> &[Roi] {
        self.clavicles.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let [l, t, r, b] = self.raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &self.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let fw = (sr - sl).max(1.0);
                    let fh = (sb - st).max(1.0);
                    let cx = (sl + sr) * 0.5;
                    let side = fw.max(fh) * 2.2;
                    let cy0 = (sb - fh * 0.15).max(0.0);
                    if let Some(rect) = self.project([cx - side * 0.5, cy0, cx + side * 0.5, cy0 + side], 1.0) {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: 4,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            rois
        })
    }

    fn clothes_rois(&self) -> &[Roi] {
        self.clothes.get_or_init(|| {
            let body_exp = if self.warp_active { 1.2 } else { 1.1 };
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                if let Some(rect) = self.project_raw_bound(slot, 0, body_exp) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: 1,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    fn upper_body_rois(&self) -> &[Roi] {
        self.upper_bodies.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let armpit_rects = self.armpit_rois_for_slot(slot, face_id);
                if !armpit_rects.is_empty() {
                    for rect in armpit_rects {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: 4,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                } else if let Some(body) = self.bodies.iter().find(|r| r.slot == slot) {
                    let bh = body.rect[3].saturating_sub(body.rect[1]);
                    let upper_bottom = (body.rect[1] + ((bh as f64 * 0.55).ceil() as u32).max(64))
                        .min(body.rect[3]);
                    rois.push(Roi {
                        rect: [body.rect[0], body.rect[1], body.rect[2], upper_bottom],
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    fn hand_rois(&self) -> &[Roi] {
        self.hands.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let hand_rects = self.hand_rois_for_slot(slot, face_id);
                if !hand_rects.is_empty() {
                    for rect in hand_rects {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: 4,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                } else if let Some(body) = self.bodies.iter().find(|r| r.slot == slot) {
                    rois.push(Roi {
                        rect: body.rect,
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    fn eye_hxs_rois(&self) -> &[Roi] {
        self.eye_hxs_rois.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                if let Some(regions) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                    .and_then(|f| f.regions)
                {
                    for [cx, cy, radius] in [regions.eye_l, regions.eye_r] {
                        if radius <= 0.0 {
                            continue;
                        }
                        let r_hxs = radius as f64 * 2.6;
                        if let Some(rect) = self.project(
                            [
                                cx as f64 + 0.5 - r_hxs,
                                cy as f64 + 0.5 - r_hxs,
                                cx as f64 + 0.5 + r_hxs,
                                cy as f64 + 0.5 + r_hxs,
                            ],
                            1.0,
                        ) {
                            rois.push(Roi {
                                rect,
                                slot,
                                semantic: 15,
                                iris: true,
                                mode: MaskMode::EyeSclera,
                            });
                        }
                    }
                }
            }
            rois
        })
    }
    fn body_blemish_rois(&self) -> &[Roi] {
        self.body_blemish_rois.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) { continue; }
                let rects = self.body_blemish_rois_for_slot(slot);
                if rects.is_empty() {
                    rois.extend(self.bodies.iter().filter(|r| r.slot == slot).copied());
                } else {
                    rois.extend(rects.into_iter().map(|rect| Roi {
                        rect, slot, semantic: 4, iris: false, mode: MaskMode::Standard,
                    }));
                }
            }
            rois
        })
    }

    fn hair_halo_rois(&self) -> &(Vec<Roi>, Vec<Roi>) {
        self.hair_halos.get_or_init(|| {
            let (mut strands, mut halos) = (Vec::new(), Vec::new());
            for slot in 0..4 {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) { continue; }
                for rect in self.qsf_hair_halo_rois_for_slot(slot, face_id, &self.raw_bounds[slot]) {
                    strands.push(Roi { rect, slot, semantic: 5, iris: false, mode: MaskMode::HairPersonHalo });
                    halos.push(Roi { rect, slot, semantic: 5, iris: false, mode: MaskMode::HairHalo });
                }
                if strands.is_empty() {
                    strands.extend(self.hairs.iter().filter(|r| r.slot == slot).map(|r| Roi {
                        mode: MaskMode::HairPersonHalo, ..*r
                    }));
                }
            }
            (strands, halos)
        })
    }

    /// Build `StageId::Qsf` ROIs in source space:
    /// 1. Primary `hair_head` block aligned with `ml/models/qsf/README.md` (`1.45x` face bbox shifted up 5%).
    /// 2. Overlapping source-density outer-silhouette perimeter blocks (`<= 1280px` edge -> `<= 2.5x`
    ///    downscale at 512px) covering hanging hair & crown outside `hair_head`'s safe interior so thin
    ///    flyaway strands stay resolvable on large/tall portraits.
    pub(super) fn qsf_hair_halo_rois_for_slot(
        &self,
        slot: usize,
        face_id: i32,
        slot_bounds: &[[usize; 4]; 4],
    ) -> Vec<[u32; 4]> {
        let [hl, ht, hr, hb] = slot_bounds[3];
        if hr <= hl || hb <= ht {
            return Vec::new();
        }
        let a = &self.analysis;
        let Some(bank) = a.local_tone_bank.as_deref() else {
            return Vec::new();
        };
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        if pw == 0 || ph == 0 {
            return Vec::new();
        }
        let sx = a.source_width as f64 / pw as f64;
        let sy = a.source_height as f64 / ph as f64;
        let src_w = a.source_width as f64;
        let src_h = a.source_height as f64;
        let hair_src = [hl as f64 * sx, ht as f64 * sy, hr as f64 * sx, hb as f64 * sy];

        let face_src: Option<[f64; 4]> = {
            let [fl, ft, fr, fb] = slot_bounds[1];
            if fr > fl && fb > ft {
                Some([fl as f64 * sx, ft as f64 * sy, fr as f64 * sx, fb as f64 * sy])
            } else {
                usize::try_from(face_id)
                    .ok()
                    .and_then(|id| a.context.faces.get(id))
                    .and_then(|f| {
                        let [x0, y0, x1, y1] = f.bbox;
                        (x1 > x0 && y1 > y0 && f.bbox.iter().all(|v| v.is_finite()))
                            .then_some([x0 as f64, y0 as f64, x1 as f64, y1 as f64])
                    })
            }
        };

        let mut rects: Vec<[u32; 4]> = Vec::new();
        let mut head_box_opt: Option<([f64; 4], f64)> = None;
        if let Some([fl, ft, fr, fb]) = face_src {
            let fw = (fr - fl).max(1.0);
            let fh = (fb - ft).max(1.0);
            let cx = 0.5 * (fl + fr);
            let cy = 0.5 * (ft + fb) - fh * 0.05;
            let base_side = fw.max(fh) * 1.45;
            // Expand head box upward cleanly when tall hair/crown flyaway halo rises above 1.45x face bbox.
            let crown_pad = (fw.max(fh) * 0.25).clamp(24.0, 200.0);
            let hair_top = (hair_src[1] - crown_pad).max(0.0);
            let default_top = cy - base_side * 0.5;
            let top = default_top.min(hair_top);
            let bottom = cy + base_side * 0.5;
            let head_side = base_side.max(bottom - top);
            let head_box = [
                cx - head_side * 0.5,
                bottom - head_side,
                cx + head_side * 0.5,
                bottom,
            ];
            if let Some(rect) = self.project(head_box, 1.0) {
                rects.push(rect);
                head_box_opt = Some((head_box, head_side));
            }
        }

        const MAX_TILE_SRC: f64 = 1280.0;
        let base_min = (src_w.max(src_h) * 0.5).clamp(64.0, 1120.0);
        let tile_edge = head_box_opt
            .map_or(base_min, |(_, hs)| hs.max(base_min))
            .min(MAX_TILE_SRC)
            .min(src_w.max(src_h))
            .max(32.0);
        let stride = (tile_edge * 0.68).max(16.0);
        let pad = (tile_edge - stride) * 0.5;

        let safe_head = head_box_opt.and_then(|(hb_src, hs)| {
            if hs > 1400.0 {
                return None;
            }
            let m = hs * 0.10;
            Some([
                if hb_src[0] <= 0.0 { 0.0 } else { hb_src[0] + m },
                if hb_src[1] <= 0.0 { 0.0 } else { hb_src[1] + m },
                if hb_src[2] >= src_w { src_w } else { hb_src[2] - m },
                if hb_src[3] >= src_h { src_h } else { hb_src[3] - m },
            ])
        });

        let halo_px_x = ((tile_edge * 0.05) * pw as f64 / src_w).round().clamp(2.0, 24.0) as isize;
        let halo_px_y = ((tile_edge * 0.05) * ph as f64 / src_h).round().clamp(2.0, 24.0) as isize;
        let grid_x0 = (hair_src[0] - pad).max(0.0);
        let grid_y0 = (hair_src[1] - pad).max(0.0);
        let grid_w = (((hair_src[2] + pad - grid_x0).max(1.0)) / stride).ceil() as usize + 1;
        let grid_h = (((hair_src[3] + pad - grid_y0).max(1.0)) / stride).ceil() as usize + 1;
        let mut active_cells = vec![false; grid_w * grid_h];
        let mut any_uncovered = false;

        let is_solid_core = |px: usize, py: usize| -> bool {
            for (dx, dy) in [
                (-halo_px_x, 0),
                (halo_px_x, 0),
                (0, -halo_px_y),
                (0, halo_px_y),
                (-halo_px_x, -halo_px_y),
                (halo_px_x, -halo_px_y),
                (-halo_px_x, halo_px_y),
                (halo_px_x, halo_px_y),
            ] {
                let nx = (px as isize + dx).clamp(0, pw as isize - 1) as usize;
                let ny = (py as isize + dy).clamp(0, ph as isize - 1) as usize;
                let nbase = (ny * pw + nx) * 68 + slot * 17;
                if bank[nbase + 5] <= 180 || bank[nbase + 3] >= 40 {
                    return false;
                }
            }
            true
        };

        for py in ht..hb {
            let y_src = (py as f64 + 0.5) * sy;
            let row = py * pw * 68;
            for px in hl..hr {
                let sbase = row + px * 68 + slot * 17;
                let hair = bank[sbase + 5];
                if hair <= 12 || bank[sbase + 3] >= 180 {
                    continue;
                }
                if hair > 200 && is_solid_core(px, py) {
                    continue;
                }
                let x_src = (px as f64 + 0.5) * sx;
                if let Some([sl, st, sr, sb]) = safe_head {
                    if x_src >= sl && x_src <= sr && y_src >= st && y_src <= sb {
                        continue;
                    }
                }
                let ci = ((x_src - grid_x0) / stride).floor().clamp(0.0, (grid_w - 1) as f64) as usize;
                let cj = ((y_src - grid_y0) / stride).floor().clamp(0.0, (grid_h - 1) as f64) as usize;
                active_cells[cj * grid_w + ci] = true;
                any_uncovered = true;
            }
        }

        if any_uncovered {
            for cj in 0..grid_h {
                for ci in 0..grid_w {
                    if !active_cells[cj * grid_w + ci] {
                        continue;
                    }
                    let tx0 = (grid_x0 + ci as f64 * stride - pad)
                        .clamp(0.0, (src_w - tile_edge).max(0.0));
                    let ty0 = (grid_y0 + cj as f64 * stride - pad)
                        .clamp(0.0, (src_h - tile_edge).max(0.0));
                    let tx1 = (tx0 + tile_edge).min(src_w);
                    let ty1 = (ty0 + tile_edge).min(src_h);
                    if let Some(rect) = self.project([tx0, ty0, tx1, ty1], 1.0) {
                        if !rects.contains(&rect) {
                            rects.push(rect);
                            if rects.len() >= 25 {
                                return rects;
                            }
                        }
                    }
                }
            }
        }
        rects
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
        for (_, x0, y0, x1, y1) in comps.into_iter().take(8) {
            let sl = x0 as f64 * sx_scale;
            let st = y0 as f64 * sy_scale;
            let sr = x1 as f64 * sx_scale;
            let sb = y1 as f64 * sy_scale;
            let cw = (sr - sl).max(1.0);
            let ch = (sb - st).max(1.0);
            let oversized = cw.max(ch) > 0.42 * src_max || cw / ch > 1.9 || ch / cw > 1.9;
            if oversized && rects.len() <= 8 {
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
            if rects.len() >= 10 {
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
        let bounds = match self.geometry.project_source_rect(source) {
            Ok(bounds) => bounds?,
            Err(error) => {
                *self.projection_error.lock().unwrap() = Some(error.to_string());
                return None;
            }
        };
        let [l, t, r, b] = bounds;
        let left = l * self.canvas.0 as f64;
        let right = r * self.canvas.0 as f64;
        let top = t * self.canvas.1 as f64;
        let bottom = b * self.canvas.1 as f64;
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
    pub(super) fn check_projection(&self) -> Result<()> {
        if let Some(error) = self.projection_error.lock().unwrap().take() {
            anyhow::bail!("当前局部特征无法可靠投影人像几何：{error}");
        }
        Ok(())
    }

    /// Analysis points are source pixel-center indices; ROI coordinates are boundaries.
    pub(crate) fn source_to_output(&self, xy: [f64; 2]) -> Option<[f64; 2]> {
        let p = [xy[0] as f32 + 0.5, xy[1] as f32 + 0.5];
        match self.geometry.source_to_output_norm(p[0], p[1]) {
            Ok((u, v)) => Some([u as f64, v as f64]),
            Err(_) if !self.geometry.source_is_visible(p) => None,
            Err(error) => {
                *self.projection_error.lock().unwrap() = Some(error.to_string());
                None
            }
        }
    }

    pub(super) fn semantic_point(&self, x: f64, y: f64) -> SemanticPoint<'_> {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let mx = (xy[0] * w as f64 / a.source_width as f64 - 0.5).clamp(0.0, (w - 1) as f64);
        let my = (xy[1] * h as f64 / a.source_height as f64 - 0.5).clamp(0.0, (h - 1) as f64);
        let (ix, iy) = (mx.floor() as usize, my.floor() as usize);
        SemanticPoint {
            context: self,
            indices: [iy * w + ix, iy * w + (ix + 1).min(w - 1),
                (iy + 1).min(h - 1) * w + ix, (iy + 1).min(h - 1) * w + (ix + 1).min(w - 1)],
            tx: (mx - ix as f64) as f32,
            ty: (my - iy as f64) as f32,
        }
    }

    #[inline]
    pub(super) fn output_to_warped_source(&self, x: f64, y: f64) -> [f64; 2] {
        self.geometry.output_to_source_boundary([
            (x + 0.5) / self.canvas.0 as f64,
            (y + 0.5) / self.canvas.1 as f64,
        ])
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
        if matches!(roi.mode, MaskMode::Standard | MaskMode::StrictMole) {
            let point = self.semantic_point(x, y);
            let m = point.mask(roi.slot, roi.semantic);
            return if roi.iris && point.mask(roi.slot, 16) > 0.0 {
                0.0
            } else if roi.semantic == 4 {
                let face_excl = (point.mask(roi.slot, 12) * 1.25).clamp(0.0, 1.0);
                (m * (1.0 - face_excl)).clamp(0.0, 1.0)
            } else if roi.semantic == 3 || roi.semantic == 2 {
                let scale = if roi.mode == MaskMode::StrictMole { 2.0 } else { 1.35 };
                let prot = (point.protection(roi.slot) * scale).clamp(0.0, 1.0);
                (m * (1.0 - prot) * (1.0 - point.makeup_protection())).clamp(0.0, 1.0)
            } else { m };
        }
        let mut m = self.mask(x, y, roi.slot, roi.semantic);
        match roi.mode {
            MaskMode::IncludeLips => {
                // Lip wrinkle model (cw) uses face_seg mask that includes lips while excluding background.
                let lips = self.mask(x, y, roi.slot, 8).max(self.mask(x, y, roi.slot, 9));
                m = m.max(lips);
                return m.clamp(0.0, 1.0);
            }
            MaskMode::TeethDilated | MaskMode::HairDilated(_) => {
                return m.clamp(0.0, 1.0);
            }
            MaskMode::HairHalo => {
                let face_excl = self
                    .mask(x, y, roi.slot, 3)
                    .max(self.mask(x, y, roi.slot, 12))
                    .max(self.mask(x, y, roi.slot, 6))
                    .max(self.mask(x, y, roi.slot, 7));
                let clothes_excl = self.mask(x, y, roi.slot, 1);
                let mut other_excl = 0.0f32;
                for s in 0..4 {
                    if s != roi.slot {
                        other_excl = other_excl.max(self.mask(x, y, s, 0));
                    }
                }
                let excl = face_excl.max(clothes_excl).max(other_excl);
                return (m * (1.0 - (excl * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
            }
            MaskMode::HairPersonHalo => {
                let face_excl = self
                    .mask(x, y, roi.slot, 3)
                    .max(self.mask(x, y, roi.slot, 12))
                    .max(self.mask(x, y, roi.slot, 6))
                    .max(self.mask(x, y, roi.slot, 7))
                    .max(self.mask(x, y, roi.slot, 8))
                    .max(self.mask(x, y, roi.slot, 9))
                    .max(self.mask(x, y, roi.slot, 15))
                    .max(self.mask(x, y, roi.slot, 16));
                let mut other_excl = 0.0f32;
                for s in 0..4 {
                    if s != roi.slot {
                        other_excl = other_excl.max(self.mask(x, y, s, 0));
                    }
                }
                let excl = face_excl.max(other_excl);
                return (m * (1.0 - (excl * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
            }
            MaskMode::EyeSclera => {
                let iris = self.mask(x, y, roi.slot, 16);
                let excl = self
                    .mask(x, y, roi.slot, 3)
                    .max(self.mask(x, y, roi.slot, 5))
                    .max(self.mask(x, y, roi.slot, 6))
                    .max(self.mask(x, y, roi.slot, 11));
                return eye_sclera_and_iris_core(m, iris, excl).0;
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
            MaskMode::Standard | MaskMode::StrictMole => unreachable!(),
        }
    }
    /// Background preparation: build both preview skin masks for the context's own geometry so the
    /// first foreground request does not pay the per-pixel warped-source sampling.
    pub(in crate::retouch) fn prebuild_skin_masks(&self, w: u32, h: u32, active_face: f32) -> Result<()> {
        let masks = self.build_skin_masks(w, h, active_face, true, true)?;
        *self.prebuilt_skin.lock().unwrap_or_else(|p| p.into_inner()) = Some(PrebuiltSkinMasks {
            width: w, height: h, active_face_bits: active_face.to_bits(), masks,
        });
        Ok(())
    }

    /// Same result as `build_skin_masks`; reuses a matching background build (origin `[0, 0]` only,
    /// identical canvas size and active face) exactly once, otherwise computes on the foreground.
    pub(in crate::retouch) fn skin_masks_for(
        &self,
        w: u32,
        h: u32,
        active_face: f32,
        need_all_skin: bool,
        need_face_skin: bool,
    ) -> Result<[Option<Pixels>; 2]> {
        if self.origin == [0, 0] {
            let prebuilt = self.prebuilt_skin.lock().unwrap_or_else(|p| p.into_inner()).take();
            if let Some(pre) = prebuilt.filter(|pre| {
                pre.width == w && pre.height == h && pre.active_face_bits == active_face.to_bits()
            }) {
                let [all, face] = pre.masks;
                return Ok([all.filter(|_| need_all_skin), face.filter(|_| need_face_skin)]);
            }
        }
        self.build_skin_masks(w, h, active_face, need_all_skin, need_face_skin)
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
                let buf = std::sync::Arc::get_mut(buf).context("new skin mask must be uniquely owned")?;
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
                let buf = std::sync::Arc::get_mut(buf).context("new skin mask must be uniquely owned")?;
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

pub(super) struct SemanticPoint<'a> {
    context: &'a Context,
    indices: [usize; 4],
    tx: f32,
    ty: f32,
}
impl SemanticPoint<'_> {
    fn interpolate(&self, sample: impl Fn(usize) -> f32) -> f32 {
        let [a, b, c, d] = self.indices;
        let top = sample(a) * (1.0 - self.tx) + sample(b) * self.tx;
        let bottom = sample(c) * (1.0 - self.tx) + sample(d) * self.tx;
        top * (1.0 - self.ty) + bottom * self.ty
    }
    pub(super) fn mask(&self, slot: usize, semantic: usize) -> f32 {
        let bank = self.context.analysis.local_tone_bank.as_deref().unwrap();
        self.interpolate(|p| bank[p * 68 + slot * 17 + semantic] as f32 / 255.0)
    }
    pub(super) fn protection(&self, slot: usize) -> f32 {
        let bank = self.context.analysis.local_tone_bank.as_deref().unwrap();
        self.interpolate(|p| {
            let base = p * 68 + slot * 17;
            [6, 7, 8, 9, 10, 14, 15, 16].into_iter()
                .map(|semantic| bank[base + semantic]).max().unwrap() as f32 / 255.0
        })
    }
    pub(super) fn makeup_protection(&self) -> f32 {
        if self.context.is_makeup_protect_enabled() {
            self.interpolate(|p| self.context.makeup_proxy[p])
        } else { 0.0 }
    }
}

/// Compute `(sclera_gate, iris_core_preserve)` for `StageId::EyeHxs` (`MaskMode::EyeSclera`):
/// - `iris_core_preserve`: `1.0` inside inner iris radius, sharp-but-smooth single transition
///   across the iris margin (`0.45..0.70`), and exact `0.0` on sclera outside the margin.
/// - `sclera_gate`: clean visible sclera coverage inside the eye fissure (`SEM_EYE_WHITE = 15`),
///   excluding lashes/eyelid skin/brows/background and `iris_core_preserve`.
#[inline]
pub(super) fn eye_sclera_and_iris_core(eye_w: f32, iris: f32, excl: f32) -> (f32, f32) {
    let iris_core = crate::retouch::dsp::smoothstep(0.45, 0.70, iris);
    let sclera_boost = crate::retouch::dsp::smoothstep(0.10, 0.42, eye_w);
    let non_lid_keep = 1.0 - crate::retouch::dsp::smoothstep(0.45, 0.78, excl - eye_w * 0.35);
    let raw_gate = (sclera_boost * non_lid_keep * (1.0 - iris_core)).clamp(0.0, 1.0);
    let sclera_gate = if raw_gate < (1.0 / 255.0) { 0.0 } else { raw_gate };
    (sclera_gate, iris_core)
}
