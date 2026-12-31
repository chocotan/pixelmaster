use pm_ai::body_parser::{FineSemantic, LocalToneSemantic as Sem, LOCAL_TONE_PERSON_SLOTS};

use crate::retouch::features::{Context, FootSide, MaskMode, Roi};

const CORE_NEIGHBOR_DIRS: [(isize, isize); 8] = [
    (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1),
];

fn kp_midpoint(a: [f32; 3], a_ok: bool, b: [f32; 3], b_ok: bool) -> Option<(f64, f64)> {
    match (a_ok, b_ok) {
        (true, true) => Some(((a[0] + b[0]) as f64 * 0.5, (a[1] + b[1]) as f64 * 0.5)),
        (true, false) => Some((a[0] as f64, a[1] as f64)),
        (false, true) => Some((b[0] as f64, b[1] as f64)),
        (false, false) => None,
    }
}

#[inline]
fn standard_roi(rect: [u32; 4], slot: usize, semantic: Sem) -> Roi {
    Roi { rect, slot, semantic: semantic as usize, iris: false, mode: MaskMode::Standard }
}

impl Context {
    fn active_slot_face(&self, slot: usize) -> Option<i32> {
        let [l, t, r, b] = self.slots.get(slot)?.rect;
        if l == r || t == b { return None; }
        let face_id = self.slot_faces[slot];
        self.face_selected(face_id).then_some(face_id)
    }

    fn collect_body_slot_rois(
        &self,
        mut rects_for: impl FnMut(usize, i32) -> Vec<[u32; 4]>,
        mut fallback: impl FnMut(usize, &mut Vec<Roi>),
    ) -> Vec<Roi> {
        let mut rois = Vec::new();
        for slot in 0..LOCAL_TONE_PERSON_SLOTS {
            let Some(face_id) = self.active_slot_face(slot) else { continue };
            let rects = rects_for(slot, face_id);
            if !rects.is_empty() {
                rois.extend(rects.into_iter().map(|r| standard_roi(r, slot, Sem::BodySkin)));
            } else {
                fallback(slot, &mut rois);
            }
        }
        rois
    }

    pub(super) fn clothes_rois(&self) -> &[Roi] {
        self.clothes.get_or_init(|| {
            let body_exp = if self.warp_active { 1.2 } else { 1.1 };
            (0..LOCAL_TONE_PERSON_SLOTS)
                .filter(|&slot| self.active_slot_face(slot).is_some())
                .filter_map(|slot| {
                    self.project_raw_bound(slot, 0, body_exp).map(|r| standard_roi(r, slot, Sem::Clothes))
                })
                .collect()
        })
    }

    pub(super) fn upper_body_rois(&self) -> &[Roi] {
        self.upper_bodies.get_or_init(|| {
            self.collect_body_slot_rois(
                |slot, face_id| self.armpit_rois_for_slot(slot, face_id),
                |slot, rois| {
                    if let Some(body) = self.bodies.iter().find(|r| r.slot == slot) {
                        let bh = body.rect[3].saturating_sub(body.rect[1]);
                        let upper_b = (body.rect[1] + ((bh as f64 * 0.55).ceil() as u32).max(64))
                            .min(body.rect[3]);
                        rois.push(standard_roi([body.rect[0], body.rect[1], body.rect[2], upper_b], slot, Sem::BodySkin));
                    }
                },
            )
        })
    }

    pub(super) fn hand_rois(&self) -> &[Roi] {
        self.hands.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else { continue };
                let rects = self.hand_rois_for_slot(slot, face_id);
                if !rects.is_empty() {
                    rois.extend(rects.into_iter().map(|r| standard_roi(r, slot, Sem::BodySkin)));
                } else if self.analysis.context.poses.is_empty() {
                    // Preserve close-up hand-only photos (no skeleton detected), but never fall back
                    // to full body.rect when a valid person skeleton simply has hidden/cropped wrists.
                    if let Some(body) = self.bodies.iter().find(|r| r.slot == slot) {
                        rois.push(standard_roi(body.rect, slot, Sem::BodySkin));
                    }
                }
            }
            rois
        })
    }

    pub(super) fn foot_rois(&self) -> &[Roi] {
        self.feet.get_or_init(|| {
            let a = &self.analysis;
            let sx = a.source_width as f64 / a.proxy_width as f64;
            let sy = a.source_height as f64 / a.proxy_height as f64;
            let mut rois = Vec::new();
            for slot in 0..self.slot_count() {
                if self.active_slot_face(slot).is_none() { continue; }
                // Fine parts work without a pose on close-ups. Never substitute a body rectangle.
                let Some(fine) = a.fine_masks[slot].as_deref() else { continue };
                let [l, t, r, b] = fine.rect;
                let mut bounds = [[r, b, 0, 0]; 2];
                for y in t..b.min(a.proxy_height) {
                    for x in l..r.min(a.proxy_width) {
                        let i = y as usize * a.proxy_width as usize + x as usize;
                        let Some((side, _)) = self.foot_pixel(slot, i) else { continue };
                        let rect = &mut bounds[side as usize];
                        rect[0] = rect[0].min(x);
                        rect[1] = rect[1].min(y);
                        rect[2] = rect[2].max(x + 1);
                        rect[3] = rect[3].max(y + 1);
                    }
                }
                for side in [FootSide::Left, FootSide::Right] {
                    let [l, t, r, b] = bounds[side as usize];
                    if l >= r || t >= b { continue; }
                    let src = [l as f64 * sx, t as f64 * sy, r as f64 * sx, b as f64 * sy];
                    if let Some(rect) = self.project(src, 1.35) {
                        rois.push(Roi {
                            mode: MaskMode::FootLowerLegClean(side),
                            ..standard_roi(rect, slot, Sem::BodySkin)
                        });
                    }
                }
            }
            rois
        })
    }

    pub(super) fn body_blemish_rois(&self) -> &[Roi] {
        self.body_blemish_rois.get_or_init(|| {
            self.collect_body_slot_rois(
                |slot, _| self.body_blemish_rois_for_slot(slot),
                |slot, rois| rois.extend(self.bodies.iter().filter(|r| r.slot == slot).copied()),
            )
        })
    }

    pub(super) fn body_medium_tile_rois(&self) -> &[Roi] {
        self.body_medium_tile_rois.get_or_init(|| {
            self.collect_body_slot_rois(
                |slot, _| self.body_skin_tiled_rois_for_slot(slot, 1536.0),
                |slot, rois| rois.extend(self.bodies.iter().filter(|r| r.slot == slot).copied()),
            )
        })
    }

    fn person_and_body_bounds_src(&self, slot: usize, face_id: i32) -> Option<([f64; 4], [f64; 4])> {
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
        let (sw, sh) = (a.source_width as f64, a.source_height as f64);
        if pw <= 0.0 || ph <= 0.0 || sw <= 0.0 || sh <= 0.0 {
            return None;
        }
        let [bl, bt, br, bb] = self.raw_bounds[slot][2];
        if br <= bl || bb <= bt {
            return None;
        }
        let (sx, sy) = (sw / pw, sh / ph);
        let body_src = [bl as f64 * sx, bt as f64 * sy, br as f64 * sx, bb as f64 * sy];
        let mut person = body_src;
        for &[l, t, r, b] in &self.raw_bounds[slot] {
            if r > l && b > t {
                person[0] = person[0].min(l as f64 * sx);
                person[1] = person[1].min(t as f64 * sy);
                person[2] = person[2].max(r as f64 * sx);
                person[3] = person[3].max(b as f64 * sy);
            }
        }
        if let Some(pose) = self.pose_for_slot(slot, face_id) {
            let [x0, y0, x1, y1] = pose.bbox;
            if x1 > x0 && y1 > y0 && pose.bbox.iter().all(|v| v.is_finite()) {
                person[0] = person[0].min((x0 as f64).clamp(0.0, sw));
                person[1] = person[1].min((y0 as f64).clamp(0.0, sh));
                person[2] = person[2].max((x1 as f64).clamp(0.0, sw));
                person[3] = person[3].max((y1 as f64).clamp(0.0, sh));
            }
        }
        Some((person, body_src))
    }

    fn has_clean_body_skin_in_src(&self, slot: usize, src_rect: [f64; 4]) -> bool {
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        if pw == 0 || ph == 0 || a.source_width == 0 || a.source_height == 0 {
            return false;
        }
        let sx = a.source_width as f64 / pw as f64;
        let sy = a.source_height as f64 / ph as f64;
        let x0 = ((src_rect[0] / sx).floor() as isize).clamp(0, pw as isize) as usize;
        let y0 = ((src_rect[1] / sy).floor() as isize).clamp(0, ph as isize) as usize;
        let x1 = ((src_rect[2] / sx).ceil() as isize).clamp(0, pw as isize) as usize;
        let y1 = ((src_rect[3] / sy).ceil() as isize).clamp(0, ph as isize) as usize;
        if x1 <= x0 || y1 <= y0 {
            return false;
        }
        let (body_ch, neck_ch, face_ch, hair_ch, clothes_ch) = (
            Sem::BodySkin as usize,
            Sem::NeckSkin as usize,
            Sem::AllFace as usize,
            Sem::Hair as usize,
            Sem::Clothes as usize,
        );
        let fine_mask = a.fine_masks[slot].as_deref();
        let [l, t, r, b] = self.slots[slot].rect;
        let mut count = 0usize;
        for y in y0.max(t)..y1.min(b) {
            for x in x0.max(l)..x1.min(r) {
                let px = self.slot_pixel(y * pw + x, slot);
                if px[body_ch] <= 12 {
                    continue;
                }
                let body = px[body_ch] as f32 / 255.0;
                let pure_body = if let Some(fine) = fine_mask {
                    let torso = fine.sample(x as u32, y as u32, FineSemantic::Torso) as f32 / 255.0;
                    let neck = px[neck_ch] as f32 / 255.0;
                    torso.max((body - neck).max(0.0)).min(body)
                } else {
                    body
                };
                if pure_body < 0.05 {
                    continue;
                }
                let clean = pure_body
                    * (1.0 - px[face_ch] as f32 / 255.0)
                    * (1.0 - px[hair_ch] as f32 / 255.0)
                    * (1.0 - px[clothes_ch] as f32 / 255.0);
                if clean >= 0.05 {
                    count += 1;
                    if count >= 8 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Per-person macro square ROIs (1 square for half-body/portrait, up to 2 upper/lower squares
    /// for tall full-body portraits) aligned 1:1 with the 768² `body_neutral_gray` training crop.
    pub(super) fn body_macro_rois(&self) -> &[Roi] {
        self.body_macro_rois.get_or_init(|| {
            let a = &self.analysis;
            let (src_w, src_h) = (a.source_width as f64, a.source_height as f64);
            let mut rois = Vec::new();
            if src_w <= 0.0 || src_h <= 0.0 {
                return rois;
            }
            let min_edge = src_w.min(src_h);
            let make_box = |cx: f64, cy: f64, side: f64| -> [f64; 4] {
                if side <= min_edge {
                    super::projection::clamp_square_to_source(cx, cy, side, src_w, src_h)
                } else {
                    let half = side * 0.5;
                    [
                        (cx - half).max(0.0),
                        (cy - half).max(0.0),
                        (cx + half).min(src_w),
                        (cy + half).min(src_h),
                    ]
                }
            };
            let warp_exp = if self.warp_active { 1.08 } else { 1.0 };
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else {
                    continue;
                };
                let Some((pbox, body_src)) = self.person_and_body_bounds_src(slot, face_id) else {
                    continue;
                };
                let [px0, py0, px1, py1] = pbox;
                let (bw, bh) = ((px1 - px0).max(1.0), (py1 - py0).max(1.0));
                let mut cands: Vec<[f64; 4]> = Vec::with_capacity(2);
                if bh > 1.35 * bw {
                    let side = (bw * 1.25).max(bh * 0.58) * warp_exp;
                    let cx = 0.5 * (px0 + px1);
                    let cy_up = (py0 + 0.34 * bh).min(body_src[1] + 0.5 * side);
                    let cy_lo = (py0 + 0.68 * bh).max(body_src[3] - 0.5 * side);
                    cands.push(make_box(cx, cy_up, side));
                    cands.push(make_box(cx, cy_lo, side));
                } else if bw > 1.35 * bh {
                    let side = (bh * 1.25).max(bw * 0.58) * warp_exp;
                    let cy = 0.5 * (py0 + py1);
                    let cx_l = (px0 + 0.34 * bw).min(body_src[0] + 0.5 * side);
                    let cx_r = (px0 + 0.68 * bw).max(body_src[2] - 0.5 * side);
                    cands.push(make_box(cx_l, cy, side));
                    cands.push(make_box(cx_r, cy, side));
                } else {
                    let cx = 0.5 * (px0 + px1);
                    let cy = 0.5 * (py0 + py1);
                    let side = bw.max(bh) * 1.15 * warp_exp;
                    cands.push(make_box(cx, cy, side));
                }
                let mut slot_rects: Vec<[u32; 4]> = Vec::with_capacity(cands.len());
                for cand in cands {
                    if !self.has_clean_body_skin_in_src(slot, cand) {
                        continue;
                    }
                    if let Some(rect) = self.project_rect(cand) {
                        if !slot_rects.contains(&rect) {
                            slot_rects.push(rect);
                            rois.push(Roi {
                                rect,
                                slot,
                                semantic: Sem::BodySkin as usize,
                                iris: false,
                                mode: MaskMode::BodySkinClean,
                            });
                        }
                    }
                }
            }
            rois
        })
    }

    /// Per-person whole-body ROI aligned 1:1 with the 4-input `body_skin_unify` model,
    /// skipping slots with no clean exposed body skin (e.g., closed-collar turtleneck garments).
    pub(super) fn body_unify_rois(&self) -> &[Roi] {
        self.body_unify_rois.get_or_init(|| {
            let exp = if self.warp_active { 1.2 } else { 1.125 };
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else {
                    continue;
                };
                let Some((pbox, body_src)) = self.person_and_body_bounds_src(slot, face_id) else {
                    continue;
                };
                if !self.has_clean_body_skin_in_src(slot, body_src) {
                    continue;
                }
                let rect = self
                    .project(pbox, exp)
                    .or_else(|| self.bodies.iter().find(|r| r.slot == slot).map(|r| r.rect));
                if let Some(rect) = rect {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: Sem::BodySkin as usize,
                        iris: false,
                        mode: MaskMode::BodySkinClean,
                    });
                }
            }
            rois
        })
    }

    /// Reference face ROI for `StageId::BodySkinUnify`, matching the `1.50x` face crop contract.
    pub(in crate::retouch::features) fn body_skin_unify_ref_roi(&self, slot: usize) -> Option<Roi> {
        let face_id = *self.slot_faces.get(slot)?;
        let rect = usize::try_from(face_id)
            .ok()
            .and_then(|id| self.analysis.context.faces.get(id))
            .and_then(|f| {
                let [x0, y0, x1, y1] = f.bbox;
                (x1 > x0 && y1 > y0 && f.bbox.iter().all(|v| v.is_finite()))
                    .then(|| self.project([x0 as f64, y0 as f64, x1 as f64, y1 as f64], 1.50))
                    .flatten()
            })
            .or_else(|| self.heads.iter().find(|r| r.slot == slot).map(|r| r.rect))?;
        Some(Roi {
            rect,
            slot,
            semantic: Sem::AllFace as usize,
            iris: false,
            mode: MaskMode::FaceRefClean,
        })
    }

    pub(super) fn hair_halo_rois(&self) -> &(Vec<Roi>, Vec<Roi>) {
        self.hair_halos.get_or_init(|| {
            let (mut strands, mut halos) = (Vec::new(), Vec::new());
            let hair_sem = Sem::Hair as usize;
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else { continue };
                for rect in self.qsf_hair_halo_rois_for_slot(slot, face_id, &self.raw_bounds[slot]) {
                    strands.push(Roi { rect, slot, semantic: hair_sem, iris: false, mode: MaskMode::HairPersonHalo });
                    halos.push(Roi { rect, slot, semantic: hair_sem, iris: false, mode: MaskMode::HairHalo });
                }
                if strands.is_empty() {
                    strands.extend(self.hairs.iter().filter(|r| r.slot == slot).map(|r| {
                        Roi { mode: MaskMode::HairPersonHalo, ..*r }
                    }));
                }
            }
            (strands, halos)
        })
    }

    /// Build `StageId::HairFlyaway` ROIs in source space:
    /// 1. Primary `hair_head` block aligned with `ml/models/qsf/README.md` (`1.45x` face bbox shifted up 5%).
    /// 2. Overlapping source-density outer-silhouette perimeter blocks (`<= 1280px` edge -> `<= 2.5x`
    ///    downscale at 512px) covering hanging hair & crown outside `hair_head`'s safe interior so thin
    ///    flyaway strands stay resolvable on large/tall portraits.
    pub(in crate::retouch::features) fn qsf_hair_halo_rois_for_slot(
        &self,
        slot: usize,
        face_id: i32,
        slot_bounds: &[[usize; 4]; 4],
    ) -> Vec<[u32; 4]> {
        let [hl, ht, hr, hb] = slot_bounds[3];
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        if hr <= hl || hb <= ht || pw == 0 || ph == 0 { return Vec::new(); }
        let (src_w, src_h) = (a.source_width as f64, a.source_height as f64);
        let (sx, sy) = (src_w / pw as f64, src_h / ph as f64);
        let hair_src = [hl as f64 * sx, ht as f64 * sy, hr as f64 * sx, hb as f64 * sy];

        let [fl, ft, fr, fb] = slot_bounds[1];
        let face_src = if fr > fl && fb > ft {
            Some([fl as f64 * sx, ft as f64 * sy, fr as f64 * sx, fb as f64 * sy])
        } else {
            usize::try_from(face_id).ok().and_then(|id| a.context.faces.get(id)).and_then(|f| {
                let [x0, y0, x1, y1] = f.bbox;
                (x1 > x0 && y1 > y0 && f.bbox.iter().all(|v| v.is_finite()))
                    .then_some([x0 as f64, y0 as f64, x1 as f64, y1 as f64])
            })
        };

        let mut rects = Vec::new();
        let mut head_box_opt = None;
        if let Some([fl, ft, fr, fb]) = face_src {
            let (fw, fh) = ((fr - fl).max(1.0), (fb - ft).max(1.0));
            let (cx, cy) = (0.5 * (fl + fr), 0.5 * (ft + fb) - fh * 0.05);
            let base_side = fw.max(fh) * 1.45;
            // Expand head box upward cleanly when tall hair/crown flyaway halo rises above 1.45x face bbox.
            let crown_pad = (fw.max(fh) * 0.25).clamp(24.0, 200.0);
            let top = (cy - base_side * 0.5).min((hair_src[1] - crown_pad).max(0.0));
            let bottom = cy + base_side * 0.5;
            let head_side = base_side.max(bottom - top);
            let head_box = [cx - head_side * 0.5, bottom - head_side, cx + head_side * 0.5, bottom];
            if let Some(rect) = self.project(head_box, 1.0) {
                rects.push(rect);
                head_box_opt = Some((head_box, head_side));
            }
        }

        let src_max = src_w.max(src_h).max(1.0);
        let is_preview = self.canvas.0 < a.source_width || self.canvas.1 < a.source_height;
        // Source-locked deterministic tile geometry ensures full coverage without excessive
        // redundant perimeter tiles on preview drags.
        let max_tile_src = 1280.0_f64.min(src_max);
        let base_min = (src_max * 0.5).clamp(64.0, 1120.0);
        let tile_edge = head_box_opt.map_or(base_min, |(_, hs)| hs.max(base_min))
            .min(max_tile_src).min(src_max).max(32.0);
        let stride_factor = if is_preview { 0.80 } else { 0.72 };
        let stride = (tile_edge * stride_factor).max(16.0);
        let pad = (tile_edge - stride) * 0.5;
        let safe_head = head_box_opt.and_then(|(hb_src, hs)| {
            (hs <= 1400.0).then(|| {
                let m = hs * 0.10;
                [
                    if hb_src[0] <= 0.0 { 0.0 } else { hb_src[0] + m },
                    if hb_src[1] <= 0.0 { 0.0 } else { hb_src[1] + m },
                    if hb_src[2] >= src_w { src_w } else { hb_src[2] - m },
                    if hb_src[3] >= src_h { src_h } else { hb_src[3] - m },
                ]
            })
        });

        let halo_px_x = ((tile_edge * 0.05) * pw as f64 / src_w).round().clamp(2.0, 24.0) as isize;
        let halo_px_y = ((tile_edge * 0.05) * ph as f64 / src_h).round().clamp(2.0, 24.0) as isize;
        let (grid_x0, grid_y0) = ((hair_src[0] - pad).max(0.0), (hair_src[1] - pad).max(0.0));
        let grid_w = (((hair_src[2] + pad - grid_x0).max(1.0)) / stride).ceil() as usize + 1;
        let grid_h = (((hair_src[3] + pad - grid_y0).max(1.0)) / stride).ceil() as usize + 1;
        let mut cell_counts = vec![0u32; grid_w * grid_h];
        let mut any_uncovered = false;

        let (hair_ch, face_ch) = (Sem::Hair as usize, Sem::FaceSkin as usize);
        let is_solid_core = |px: usize, py: usize| {
            CORE_NEIGHBOR_DIRS.iter().all(|&(dx, dy)| {
                let nx = (px as isize + dx * halo_px_x).clamp(0, pw as isize - 1) as usize;
                let ny = (py as isize + dy * halo_px_y).clamp(0, ph as isize - 1) as usize;
                let pixel = self.slot_pixel(ny * pw + nx, slot);
                pixel[hair_ch] > 180 && pixel[face_ch] < 40
            })
        };

        for py in ht..hb {
            let y_src = (py as f64 + 0.5) * sy;
            for px in hl..hr {
                let pixel = self.slot_pixel(py * pw + px, slot);
                let hair = pixel[hair_ch];
                if hair <= 12 || pixel[face_ch] >= 180 || (hair > 200 && is_solid_core(px, py)) {
                    continue;
                }
                let x_src = (px as f64 + 0.5) * sx;
                if safe_head.is_some_and(|[sl, st, sr, sb]| x_src >= sl && x_src <= sr && y_src >= st && y_src <= sb) {
                    continue;
                }
                let ci = ((x_src - grid_x0) / stride).floor().clamp(0.0, (grid_w - 1) as f64) as usize;
                let cj = ((y_src - grid_y0) / stride).floor().clamp(0.0, (grid_h - 1) as f64) as usize;
                let cell = &mut cell_counts[cj * grid_w + ci];
                *cell = cell.saturating_add(1);
                any_uncovered = true;
            }
        }

        if any_uncovered {
            // Skip sparse border-noise cells on preview; keep all substantive perimeter tiles.
            let min_cell_px: u32 = if is_preview {
                ((pw * ph) / 40_000).clamp(4, 16) as u32
            } else {
                1
            };
            let max_rects: usize = if is_preview { 12 } else { 25 };
            let mut candidates: Vec<(u32, usize, usize)> = Vec::new();
            for cj in 0..grid_h {
                for ci in 0..grid_w {
                    let cnt = cell_counts[cj * grid_w + ci];
                    if cnt >= min_cell_px {
                        candidates.push((cnt, cj, ci));
                    }
                }
            }
            if is_preview && candidates.len() + rects.len() > max_rects {
                candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            }
            for &(_, cj, ci) in &candidates {
                let tx0 = (grid_x0 + ci as f64 * stride - pad).clamp(0.0, (src_w - tile_edge).max(0.0));
                let ty0 = (grid_y0 + cj as f64 * stride - pad).clamp(0.0, (src_h - tile_edge).max(0.0));
                if let Some(rect) = self.project([tx0, ty0, (tx0 + tile_edge).min(src_w), (ty0 + tile_edge).min(src_h)], 1.0) {
                    if !rects.contains(&rect) {
                        rects.push(rect);
                        if rects.len() >= max_rects { return rects; }
                    }
                }
            }
        }
        rects
    }

    /// Connected-component & scale-bounded exposed body-skin ROIs (`BodySkin \ AllFace`).
    /// Keeps compact limbs as tight `1.35x` crops while tiling oversized torso/leg regions
    /// (`> 1024px` on HD photos or `> 0.42 * src_max` / aspect `> 1.9`) into an overlapping
    /// non-nested 2D skin grid so `512px` body models never suffer 6x-7x downscaling or
    /// coarse-over-fine overlap dilution.
    pub(in crate::retouch::features) fn body_blemish_rois_for_slot(&self, slot: usize) -> Vec<[u32; 4]> {
        self.body_skin_tiled_rois_for_slot(slot, 1024.0)
    }

    pub(in crate::retouch::features) fn body_skin_tiled_rois_for_slot(
        &self,
        slot: usize,
        max_tile_px: f64,
    ) -> Vec<[u32; 4]> {
        const MAX_SLOT_TILES: usize = 10;
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        let [left, top, right, bottom] = self.raw_bounds[slot][2];
        if left >= right || top >= bottom {
            return Vec::new();
        }
        let (body_ch, face_ch) = (Sem::BodySkin as usize, Sem::AllFace as usize);
        let index = |x, y| (y - top) * (right - left) + (x - left);
        let mut active = Vec::with_capacity((right - left) * (bottom - top));
        for y in top..bottom {
            for x in left..right {
                let pixel = self.slot_pixel(y * pw + x, slot);
                active.push(pixel[body_ch] > 24 && pixel[face_ch] <= 24);
            }
        }
        let min_area = ((pw * ph) / 1500).max(20);
        let (mut visited, mut queue, mut comps) = (vec![false; active.len()], Vec::with_capacity(256), Vec::new());
        for sy in top..bottom {
            for sx in left..right {
                let start = index(sx, sy);
                if !active[start] || visited[start] {
                    continue;
                }
                visited[start] = true;
                queue.clear();
                queue.push((sx, sy));
                let (mut head, mut x0, mut y0, mut x1, mut y1) = (0usize, sx, sy, sx + 1, sy + 1);
                while head < queue.len() {
                    let (cx, cy) = queue[head];
                    head += 1;
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx + 1);
                    y1 = y1.max(cy + 1);
                    for ny in cy.saturating_sub(1).max(top)..=(cy + 1).min(bottom - 1) {
                        for nx in cx.saturating_sub(1).max(left)..=(cx + 1).min(right - 1) {
                            let ni = index(nx, ny);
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
        let (src_w, src_h) = (a.source_width as f64, a.source_height as f64);
        let (sx_scale, sy_scale) = (src_w / pw as f64, src_h / ph as f64);
        let src_max = src_w.max(src_h).max(1.0);
        // On high-res photos (> 2048px), cap individual body tiles at 1024px native pixels
        // (~2.0x to 512px model). On smaller photos, retain the existing 0.42 * src_max scale.
        let base_tile = (0.42 * src_max).min(max_tile_px).max(1.0);

        let count_skin_and_centroid = |bx0: f64, by0: f64, bx1: f64, by1: f64| -> (usize, f64, f64, usize) {
            let px0 = ((bx0 / sx_scale).floor() as isize).clamp(0, pw as isize) as usize;
            let py0 = ((by0 / sy_scale).floor() as isize).clamp(0, ph as isize) as usize;
            let px1 = ((bx1 / sx_scale).ceil() as isize).clamp(0, pw as isize) as usize;
            let py1 = ((by1 / sy_scale).ceil() as isize).clamp(0, ph as isize) as usize;
            let cell_px = (px1.saturating_sub(px0) * py1.saturating_sub(py0)).max(1);
            let (mut cnt, mut sx_sum, mut sy_sum) = (0usize, 0.0f64, 0.0f64);
            for py in py0.max(top)..py1.min(bottom) {
                for px in px0.max(left)..px1.min(right) {
                    if active[index(px, py)] {
                        cnt += 1;
                        sx_sum += (px as f64 + 0.5) * sx_scale;
                        sy_sum += (py as f64 + 0.5) * sy_scale;
                    }
                }
            }
            if cnt == 0 {
                (0, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), cell_px)
            } else {
                (cnt, sx_sum / cnt as f64, sy_sum / cnt as f64, cell_px)
            }
        };

        for scale in [1.0f64, 1.30] {
            let tile_cap = base_tile * scale;
            let stride = (tile_cap * 0.80).max(1.0);
            let mut src_candidates: Vec<(usize, [f64; 4], bool)> = Vec::new();
            for &(comp_px, x0, y0, x1, y1) in comps.iter().take(10) {
                let (sl, st, sr, sb) = (
                    x0 as f64 * sx_scale,
                    y0 as f64 * sy_scale,
                    x1 as f64 * sx_scale,
                    y1 as f64 * sy_scale,
                );
                let (cw, ch) = ((sr - sl).max(1.0), (sb - st).max(1.0));
                let span_over = cw.max(ch) > tile_cap;
                let aspect_over = cw / ch > 1.9 || ch / cw > 1.9;
                if span_over {
                    let nx = if cw <= tile_cap {
                        1usize
                    } else {
                        ((cw - tile_cap) / stride).ceil() as usize + 1
                    };
                    let ny = if ch <= tile_cap {
                        1usize
                    } else {
                        ((ch - tile_cap) / stride).ceil() as usize + 1
                    };
                    let span_x = if nx > 1 { (cw - tile_cap).max(0.0) / (nx - 1) as f64 } else { 0.0 };
                    let span_y = if ny > 1 { (ch - tile_cap).max(0.0) / (ny - 1) as f64 } else { 0.0 };
                    for gy in 0..ny {
                        for gx in 0..nx {
                            let bx0 = if nx == 1 {
                                (0.5 * (sl + sr) - 0.5 * tile_cap).clamp(0.0, (src_w - tile_cap).max(0.0))
                            } else {
                                (sl + gx as f64 * span_x).clamp(0.0, (src_w - tile_cap).max(0.0))
                            };
                            let by0 = if ny == 1 {
                                (0.5 * (st + sb) - 0.5 * tile_cap).clamp(0.0, (src_h - tile_cap).max(0.0))
                            } else {
                                (st + gy as f64 * span_y).clamp(0.0, (src_h - tile_cap).max(0.0))
                            };
                            let bx1 = (bx0 + tile_cap).min(src_w);
                            let by1 = (by0 + tile_cap).min(src_h);
                            let (skin_cnt, mx, my, cell_px) = count_skin_and_centroid(bx0, by0, bx1, by1);
                            if skin_cnt < min_area / 2 || (skin_cnt as f64 / cell_px as f64) < 0.035 {
                                continue;
                            }
                            let cx = 0.65 * (0.5 * (bx0 + bx1)) + 0.35 * mx;
                            let cy = 0.65 * (0.5 * (by0 + by1)) + 0.35 * my;
                            let tx0 = (cx - 0.5 * tile_cap).clamp(0.0, (src_w - tile_cap).max(0.0));
                            let ty0 = (cy - 0.5 * tile_cap).clamp(0.0, (src_h - tile_cap).max(0.0));
                            src_candidates.push((
                                skin_cnt,
                                [tx0, ty0, (tx0 + tile_cap).min(src_w), (ty0 + tile_cap).min(src_h)],
                                true,
                            ));
                        }
                    }
                } else if aspect_over {
                    let sub_boxes = if cw >= ch {
                        [[sl, st, sl + cw * 0.58, sb], [sl + cw * 0.42, st, sr, sb]]
                    } else {
                        [[sl, st, sr, st + ch * 0.58], [sl, st + ch * 0.42, sr, sb]]
                    };
                    for sb_box in sub_boxes {
                        let cx = 0.5 * (sb_box[0] + sb_box[2]);
                        let cy = 0.5 * (sb_box[1] + sb_box[3]);
                        let half = (sb_box[2] - sb_box[0]).max(sb_box[3] - sb_box[1]) * 1.25 * 0.5;
                        src_candidates.push((
                            comp_px / 2,
                            [
                                (cx - half).max(0.0),
                                (cy - half).max(0.0),
                                (cx + half).min(src_w),
                                (cy + half).min(src_h),
                            ],
                            false,
                        ));
                    }
                } else {
                    // Compact component: preserve exact tight 1.35x expansion (no artificial bloating).
                    let cx = 0.5 * (sl + sr);
                    let cy = 0.5 * (st + sb);
                    let half = cw.max(ch) * 1.35 * 0.5;
                    src_candidates.push((
                        comp_px,
                        [
                            (cx - half).max(0.0),
                            (cy - half).max(0.0),
                            (cx + half).min(src_w),
                            (cy + half).min(src_h),
                        ],
                        false,
                    ));
                }
            }

            // Deduplicate near-identical tiles and suppress same-slot cross-scale nesting
            // (a small ROI fully nested inside a larger tile causes overlap.rs dilution).
            let mut kept: Vec<(usize, [f64; 4])> = Vec::new();
            for (px, cand, _tiled) in src_candidates {
                let cand_area = ((cand[2] - cand[0]) * (cand[3] - cand[1])).max(1.0);
                let redundant = kept.iter().any(|&(_, prev)| {
                    let ix = (cand[2].min(prev[2]) - cand[0].max(prev[0])).max(0.0);
                    let iy = (cand[3].min(prev[3]) - cand[1].max(prev[1])).max(0.0);
                    let inter = ix * iy;
                    if inter <= 0.0 {
                        return false;
                    }
                    let prev_area = ((prev[2] - prev[0]) * (prev[3] - prev[1])).max(1.0);
                    let containment = inter / cand_area;
                    let iou = inter / (cand_area + prev_area - inter).max(1.0);
                    containment >= 0.80 || iou >= 0.72
                });
                if !redundant {
                    kept.push((px, cand));
                }
            }

            if kept.len() <= MAX_SLOT_TILES || scale > 1.0 {
                if kept.len() > MAX_SLOT_TILES {
                    kept.sort_by(|a, b| b.0.cmp(&a.0));
                    kept.truncate(MAX_SLOT_TILES);
                }
                let mut rects = Vec::with_capacity(kept.len());
                for (_, box_src) in kept {
                    if let Some(rect) = self.project(box_src, 1.0) {
                        if !rects.contains(&rect) {
                            rects.push(rect);
                        }
                    }
                }
                return rects;
            }
        }
        Vec::new()
    }

    /// Pose-wrist-guided square hand/forearm ROIs matching `gen_batch3_pairs.py::detect_hand_crops` 1:1.
    pub(in crate::retouch::features) fn hand_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
        let Some(pose) = self.pose_for_slot(slot, face_id) else { return Vec::new(); };
        let kps = &pose.keypoints;
        let (w, h) = (self.analysis.source_width as f64, self.analysis.source_height as f64);
        let mut rects = Vec::new();
        // COCO-17: left (elbow=7, wrist=9), right (elbow=8, wrist=10)
        for (el_i, wr_i) in [(7usize, 9usize), (8usize, 10usize)] {
            let (wr, el) = (kps[wr_i], kps[el_i]);
            if wr[2] < 0.35 || !wr[0].is_finite() || !wr[1].is_finite() { continue; }
            let (wx, wy) = (wr[0] as f64, wr[1] as f64);
            if wx < 0.0 || wy < 0.0 || wx >= w || wy >= h { continue; }
            let (cx, cy, rad) = if el[2] >= 0.25 && el[0].is_finite() && el[1].is_finite() {
                let (vx, vy) = (wx - el[0] as f64, wy - el[1] as f64);
                let forearm = vx.hypot(vy);
                if forearm < 16.0 { continue; }
                (wx + 0.20 * vx, wy + 0.20 * vy, (forearm * 0.78).max(48.0))
            } else {
                (wx, wy, (w.min(h) * 0.14).max(48.0))
            };
            let sq = super::projection::clamp_square_to_source(cx, cy, rad * 2.0, w, h);
            if let Some(rect) = self.project(sq, 1.0) { rects.push(rect); }
        }
        rects
    }

    pub(in crate::retouch::features) fn armpit_rois_for_slot(&self, slot: usize, face_id: i32) -> Vec<[u32; 4]> {
        let Some(pose) = self.pose_for_slot(slot, face_id) else { return Vec::new(); };
        let face_opt = usize::try_from(face_id).ok().and_then(|id| self.analysis.context.faces.get(id));
        let kps = &pose.keypoints;
        // COCO-17: 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow, 11=left_hip, 12=right_hip
        let (l_sh, r_sh, l_el, r_el, l_hip, r_hip) = (kps[5], kps[6], kps[7], kps[8], kps[11], kps[12]);
        let kp_ok = |kp: [f32; 3], thr: f32| kp[2] >= thr && kp[0].is_finite() && kp[1].is_finite();
        let (l_ok, r_ok) = (kp_ok(l_sh, 0.25), kp_ok(r_sh, 0.25));
        let (lh_ok, rh_ok) = (kp_ok(l_hip, 0.20), kp_ok(r_hip, 0.20));
        let (le_ok, re_ok) = (kp_ok(l_el, 0.25), kp_ok(r_el, 0.25));
        let Some((sh_mx, sh_my)) = kp_midpoint(l_sh, l_ok, r_sh, r_ok) else { return Vec::new(); };
        let hip_mid = kp_midpoint(l_hip, lh_ok, r_hip, rh_ok);
        let (sh_dx, sh_dy) = if l_ok && r_ok {
            ((r_sh[0] - l_sh[0]) as f64, (r_sh[1] - l_sh[1]) as f64)
        } else { (0.0, 0.0) };
        let sh_w = sh_dx.hypot(sh_dy);

        // Pose-angle-invariant anatomical torso scale (`ref_scale`) for both front and side-profile poses.
        let torso_scale = hip_mid.map_or(0.0, |(hx, hy)| (hx - sh_mx).hypot(hy - sh_my)) * 0.66;
        let arm_len = |sh: [f32; 3], el: [f32; 3], ok: bool| {
            if ok { ((el[0] - sh[0]) as f64).hypot((el[1] - sh[1]) as f64) } else { 0.0 }
        };
        let arm_raw = arm_len(l_sh, l_el, l_ok && le_ok).max(arm_len(r_sh, r_el, r_ok && re_ok)) * 1.15;
        let arm_scale = if torso_scale > 16.0 { arm_raw.min(torso_scale * 1.45) } else { arm_raw };
        let face_scale = face_opt.map_or(0.0, |f| (f.bbox[2] - f.bbox[0]).abs() as f64 * 2.1);
        let mut ref_scale = sh_w.max(torso_scale).max(arm_scale);
        if ref_scale < 16.0 { ref_scale = face_scale; }
        if ref_scale < 16.0 { return Vec::new(); }

        let (down_x, down_y) = if let Some((hx, hy)) = hip_mid {
            let (vx, vy) = (hx - sh_mx, hy - sh_my);
            let len = vx.hypot(vy);
            if len > 10.0 { (vx / len, vy / len) } else { (0.0, 1.0) }
        } else if sh_w > 12.0 {
            let (px, py) = (-sh_dy / sh_w, sh_dx / sh_w);
            if py >= 0.0 { (px, py) } else { (-px, -py) }
        } else { (0.0, 1.0) };

        let (src_w, src_h) = (self.analysis.source_width as f64, self.analysis.source_height as f64);
        let mut rects = Vec::new();
        let mut push_sq = |cx: f64, cy: f64, rad: f64| {
            let sq = super::projection::clamp_square_to_source(cx, cy, rad * 2.0, src_w, src_h);
            if let Some(rect) = self.project(sq, 1.0) { rects.push(rect); }
        };
        if l_ok && r_ok && sh_w >= ref_scale * 0.42 {
            // Front / 3/4 pose: emit tight left & right armpit ROIs centered on the armpit crease.
            let (in_x, in_y) = (sh_dx / sh_w, sh_dy / sh_w);
            let radius = ref_scale * 0.28;
            push_sq(l_sh[0] as f64 + down_x * ref_scale * 0.34 + in_x * sh_w * 0.08,
                l_sh[1] as f64 + down_y * ref_scale * 0.34 + in_y * sh_w * 0.08, radius);
            push_sq(r_sh[0] as f64 + down_x * ref_scale * 0.34 - in_x * sh_w * 0.08,
                r_sh[1] as f64 + down_y * ref_scale * 0.34 - in_y * sh_w * 0.08, radius);
        } else {
            // Side-profile pose (collapsed `sh_w` or single visible shoulder): one centered armpit ROI.
            push_sq(sh_mx + down_x * ref_scale * 0.36, sh_my + down_y * ref_scale * 0.36, ref_scale * 0.30);
        }
        rects
    }

    /// Dedicated non-square full-hair ROI for `StageId::HairGloss` matching `gen_hair_gloss_hd10k.py`:
    /// pads the slot's Hair bbox by `0.20 * bw` on all sides, clamps aspect ratio `<= 2.0` by expanding
    /// the short edge symmetrically, and preserves a single ROI per person without shrinking long hair.
    pub(super) fn hair_gloss_rois(&self) -> &[Roi] {
        self.hair_gloss_rois.get_or_init(|| {
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            let warp_pad = if self.warp_active { 0.25 } else { 0.20 };
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                if self.active_slot_face(slot).is_none() {
                    continue;
                }
                // raw_bounds[slot][3] is LocalToneSemantic::Hair
                let [l, t, r, b] = self.raw_bounds[slot][3];
                if r <= l || b <= t || pw <= 0.0 || ph <= 0.0 {
                    continue;
                }
                let x0 = l as f64 * sw / pw;
                let y0 = t as f64 * sh / ph;
                let x1 = r as f64 * sw / pw;
                let y1 = b as f64 * sh / ph;
                let bw = (x1 - x0).max(1.0);
                let pad = warp_pad * bw;
                let mut rx0 = (x0 - pad).max(0.0);
                let mut ry0 = (y0 - pad).max(0.0);
                let mut rx1 = (x1 + pad).min(sw);
                let mut ry1 = (y1 + pad).min(sh);
                let rw = (rx1 - rx0).max(1.0);
                let rh = (ry1 - ry0).max(1.0);
                if rh > 2.0 * rw {
                    let need = 0.5 * (0.5 * rh - rw);
                    rx0 = (rx0 - need).max(0.0);
                    rx1 = (rx1 + need).min(sw);
                } else if rw > 2.0 * rh {
                    let need = 0.5 * (0.5 * rw - rh);
                    ry0 = (ry0 - need).max(0.0);
                    ry1 = (ry1 + need).min(sh);
                }
                if let Some(rect) = self.project_rect([rx0, ry0, rx1, ry1]) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: pm_ai::body_parser::LocalToneSemantic::Hair as usize,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    /// Fraction of proxy pixels inside `src_rect` (`[x0, y0, x1, y1]` in source coordinates)
    /// with exposed body skin (`BodySkin > 100 && AllFace <= 100`) for `slot`.
    #[allow(dead_code)]
    pub(super) fn exposed_body_skin_fraction(&self, slot: usize, src_rect: [f64; 4]) -> f64 {
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        if pw == 0 || ph == 0 || a.source_width == 0 || a.source_height == 0 {
            return 0.0;
        }
        let sx = a.source_width as f64 / pw as f64;
        let sy = a.source_height as f64 / ph as f64;
        let x0 = ((src_rect[0] / sx).floor() as isize).clamp(0, pw as isize) as usize;
        let y0 = ((src_rect[1] / sy).floor() as isize).clamp(0, ph as isize) as usize;
        let x1 = ((src_rect[2] / sx).ceil() as isize).clamp(0, pw as isize) as usize;
        let y1 = ((src_rect[3] / sy).ceil() as isize).clamp(0, ph as isize) as usize;
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        let total = (x1 - x0) * (y1 - y0);
        let (body_ch, face_ch) = (Sem::BodySkin as usize, Sem::AllFace as usize);
        let mut exposed = 0usize;
        let [l, t, r, b] = self.slots[slot].rect;
        for y in y0.max(t)..y1.min(b) {
            for x in x0.max(l)..x1.min(r) {
                let pixel = self.slot_pixel(y * pw + x, slot);
                if pixel[body_ch] > 100 && pixel[face_ch] <= 100 {
                    exposed += 1;
                }
            }
        }
        exposed as f64 / total as f64
    }

    /// Head/crown-aligned square ROI for `StageId::HairPart`, matching
    /// `docs/research/2026-12-18-hair-part-root-cause-and-plan.md`:
    /// `1.45x` face bbox shifted up 5% (`cy = 0.5*(ft+fb) - 0.05*fh`), expanded upward by
    /// `crown_pad` when hair rises higher (same framing as `qsf_hair_halo_rois_for_slot` primary
    /// head box), clamped via `clamp_square_to_source`, with `MaskMode::HairDilated(4)`.
    /// When no face is detected for `slot` (`faces.is_empty()` or missing face bounds), safely
    /// falls back to the slot's `&self.hairs` entry with `MaskMode::HairDilated(4)`.
    pub(super) fn hair_part_rois(&self) -> &[Roi] {
        self.hair_parts.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
            let (src_w, src_h) = (a.source_width as f64, a.source_height as f64);
            if pw <= 0.0 || ph <= 0.0 || src_w <= 0.0 || src_h <= 0.0 {
                return rois;
            }
            let (sx, sy) = (src_w / pw, src_h / ph);
            let hair_sem = Sem::Hair as usize;

            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else {
                    continue;
                };
                let [hl, ht, hr, hb] = self.raw_bounds[slot][3];
                if hr <= hl || hb <= ht {
                    continue;
                }
                let hair_top = ht as f64 * sy;

                let face_src = if a.context.faces.is_empty() {
                    None
                } else {
                    let [fl, ft, fr, fb] = self.raw_bounds[slot][1];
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

                if let Some([fl, ft, fr, fb]) = face_src {
                    let (fw, fh) = ((fr - fl).max(1.0), (fb - ft).max(1.0));
                    let (cx, cy) = (0.5 * (fl + fr), 0.5 * (ft + fb) - fh * 0.05);
                    let base_side = fw.max(fh) * 1.45;
                    let crown_pad = (fw.max(fh) * 0.25).clamp(24.0, 200.0);
                    let top = (cy - base_side * 0.5).min((hair_top - crown_pad).max(0.0));
                    let bottom = cy + base_side * 0.5;
                    let head_side = base_side.max(bottom - top);
                    let head_cy = bottom - head_side * 0.5;
                    let sq = super::projection::clamp_square_to_source(
                        cx, head_cy, head_side, src_w, src_h,
                    );
                    if let Some(rect) = self.project(sq, 1.0) {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: hair_sem,
                            iris: false,
                            mode: MaskMode::HairDilated(5),
                        });
                    }
                } else if let Some(hair) = self.hairs.iter().find(|r| r.slot == slot) {
                    rois.push(Roi {
                        semantic: hair_sem,
                        mode: MaskMode::HairDilated(5),
                        ..*hair
                    });
                }
            }
            rois
        })
    }

    /// Pose-guided torso & upper-thigh square ROIs for `slot`, matching
    /// `ml/scripts/gen_foot_stretch_hd10k.py::extract_torso_thigh_crops` 1:1:
    /// emits up to 2 squares (shoulder `(5,6)` to hip `(11,12)` torso at `0.42/0.58`,
    /// `side = max(280.0, span * 1.15)`; hip `(11,12)` to knee `(13,14)` upper thigh at
    /// `0.52/0.48`, `side = max(280.0, span * 1.18)`), clamped via `clamp_square_to_source`
    /// and gated independently by `BodySkin \ AllFace >= 2%`.
    #[allow(dead_code)]
    pub(in crate::retouch::features) fn torso_thigh_rois_for_slot(
        &self,
        slot: usize,
        face_id: i32,
    ) -> Vec<[u32; 4]> {
        let Some(pose) = self.pose_for_slot(slot, face_id) else {
            return Vec::new();
        };
        let kps = &pose.keypoints;
        let (w, h) = (self.analysis.source_width as f64, self.analysis.source_height as f64);
        if w <= 0.0 || h <= 0.0 {
            return Vec::new();
        }
        let kp_ok = |kp: [f32; 3]| kp[2] >= 0.25 && kp[0].is_finite() && kp[1].is_finite();
        let sh_mid = kp_midpoint(kps[5], kp_ok(kps[5]), kps[6], kp_ok(kps[6]));
        let hp_mid = kp_midpoint(kps[11], kp_ok(kps[11]), kps[12], kp_ok(kps[12]));
        let kn_mid = kp_midpoint(kps[13], kp_ok(kps[13]), kps[14], kp_ok(kps[14]));

        let mut rects = Vec::new();
        let mut push_if_exposed = |cx: f64, cy: f64, side: f64| {
            let sq = super::projection::clamp_square_to_source(cx, cy, side, w, h);
            if self.exposed_body_skin_fraction(slot, sq) >= 0.02 {
                if let Some(rect) = self.project(sq, 1.0) {
                    if !rects.contains(&rect) {
                        rects.push(rect);
                    }
                }
            }
        };

        if let (Some((sx, sy)), Some((hx, hy))) = (sh_mid, hp_mid) {
            let span = (hx - sx).hypot(hy - sy);
            if span >= 40.0 {
                let cx = 0.42 * sx + 0.58 * hx;
                let cy = 0.42 * sy + 0.58 * hy;
                push_if_exposed(cx, cy, (span * 1.15).max(280.0));
            }
        }
        if let (Some((hx, hy)), Some((kx, ky))) = (hp_mid, kn_mid) {
            let span = (kx - hx).hypot(ky - hy);
            if span >= 40.0 {
                let cx = 0.52 * hx + 0.48 * kx;
                let cy = 0.52 * hy + 0.48 * ky;
                push_if_exposed(cx, cy, (span * 1.18).max(280.0));
            }
        }
        rects
    }

    /// Cached torso/upper-thigh ROIs for `StageId::StretchMarks`, matching
    /// `ml/scripts/gen_foot_stretch_hd10k.py::extract_torso_thigh_crops` 1:1.
    /// When `poses` is empty (maternity belly closeup), falls back to `self.bodies` if
    /// `BodySkin \ AllFace >= 8%`.
    #[allow(dead_code)]
    pub(super) fn stretch_mark_rois(&self) -> &[Roi] {
        self.stretch_mark_rois.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            let body_exp = if self.warp_active { 1.2 } else { 1.1 };

            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let Some(face_id) = self.active_slot_face(slot) else {
                    continue;
                };
                let rects = self.torso_thigh_rois_for_slot(slot, face_id);
                if !rects.is_empty() {
                    rois.extend(rects.into_iter().map(|r| standard_roi(r, slot, Sem::BodySkin)));
                } else if a.context.poses.is_empty() {
                    if let Some(body) = self.bodies.iter().find(|r| r.slot == slot) {
                        let [bl, bt, br, bb] = self.raw_bounds[slot][2];
                        if br > bl && bb > bt && pw > 0.0 && ph > 0.0 && sw > 0.0 && sh > 0.0 {
                            let sl = bl as f64 * sw / pw;
                            let st = bt as f64 * sh / ph;
                            let sr = br as f64 * sw / pw;
                            let sb = bb as f64 * sh / ph;
                            let sq = super::projection::clamp_square_to_source(
                                0.5 * (sl + sr),
                                0.5 * (st + sb),
                                (sr - sl).max(sb - st) * body_exp,
                                sw,
                                sh,
                            );
                            if self.exposed_body_skin_fraction(slot, sq) >= 0.08 {
                                rois.push(standard_roi(body.rect, slot, Sem::BodySkin));
                            }
                        }
                    }
                }
            }
            rois
        })
    }
}
