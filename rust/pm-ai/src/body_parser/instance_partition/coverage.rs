//! Distinguish an owner's primary crop from connected garment extensions.
//! The combined maximum also defines the cost surface used by all owners.
use super::*;
use std::collections::VecDeque;

const EMIT_PRIMARY_COV_MIN: f32 = 0.15;
const GARMENT_GROW_COV_MIN: f32 = 0.50;

pub(super) struct Coverage {
    pub(super) union_person: Vec<f32>,
    pub(super) skin_flag: Vec<f32>,
    pub(super) slots: Vec<SlotCoverage>,
}

pub(super) struct SlotCoverage {
    pub(super) primary: Vec<f32>,
    pub(super) in_primary: Vec<bool>,
    pub(super) emits: Vec<bool>,
    pub(super) combined: Vec<f32>,
    pub(super) face_interior: Vec<u8>,
}

struct SceneMaxima {
    union_person: Vec<f32>,
    max_skin: Vec<f32>,
    max_clothes: Vec<f32>,
}

impl Coverage {
    pub(super) fn collect(
        grid: &Grid,
        owners: &[ActiveOwner<'_>],
        garments: &[(usize, ClippedEdges, PersonCrop)],
    ) -> Result<Self> {
        let n = grid.len();
        let mut scene = SceneMaxima {
            union_person: vec![0.0; n],
            max_skin: vec![0.0; n],
            max_clothes: vec![0.0; n],
        };
        let mut slots = Vec::with_capacity(owners.len());
        for owner in owners {
            slots.push(scene.owner_coverage(grid, owner, garments)?);
        }
        let skin_flag = (0..n)
            .map(|p| {
                if scene.max_skin[p] > scene.max_clothes[p] {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        Ok(Self {
            union_person: scene.union_person,
            skin_flag,
            slots,
        })
    }
}

impl SceneMaxima {
    fn owner_coverage(
        &mut self,
        grid: &Grid,
        owner: &ActiveOwner<'_>,
        garments: &[(usize, ClippedEdges, PersonCrop)],
    ) -> Result<SlotCoverage> {
        let n = grid.len();
        let mut primary = vec![0.0; n];
        let mut primary_cloth = vec![0.0; n];
        let mut in_primary = vec![false; n];
        let mut face_interior = vec![0; n];
        self.accumulate_crop(
            grid,
            owner.crop,
            &mut primary,
            &mut primary_cloth,
            Some(&mut in_primary),
        )?;
        if let Some(face) = owner.face {
            self.accumulate_face(grid, face, &mut primary, &mut face_interior);
        }
        let mut combined = primary.clone();
        let mut emits: Vec<_> = primary.iter().map(|&p| p >= EMIT_PRIMARY_COV_MIN).collect();
        for (slot, crossed, extra) in garments {
            if *slot != owner.slot {
                continue;
            }
            let mut person = vec![0.0; n];
            let mut cloth = vec![0.0; n];
            self.accumulate_crop(grid, extra, &mut person, &mut cloth, None)?;
            let metric = if crossed.has_person_clip() {
                &person
            } else {
                &cloth
            };
            let reachable = grid.reachable_garment(
                owner.crop.rect,
                extra.rect,
                *crossed,
                &primary,
                &primary_cloth,
                metric,
            );
            for p in 0..n {
                if reachable[p] {
                    emits[p] = true;
                    combined[p] = combined[p].max(metric[p]);
                }
            }
        }
        Ok(SlotCoverage {
            primary,
            in_primary,
            emits,
            combined,
            face_interior,
        })
    }

    fn accumulate_crop(
        &mut self,
        grid: &Grid,
        crop: &PersonCrop,
        out_person: &mut [f32],
        out_clothes: &mut [f32],
        mut in_rect: Option<&mut [bool]>,
    ) -> Result<()> {
        let Self {
            union_person,
            max_skin,
            max_clothes,
        } = self;
        let (gw, grid_px, grid_py) = (grid.gw, &grid.px, &grid.py);
        let [x0, y0, x1, y1] = crop.rect;
        let cw = x1 - x0;
        let ch = y1 - y0;
        let out_w = crop.out_width as usize;
        let plane = out_w * crop.out_height as usize;

        let mut xs: Vec<(usize, (usize, usize, f32))> = Vec::new();
        for (gx, &px) in grid_px.iter().enumerate() {
            if px >= x0 && px < x1 {
                let tap = crop
                    .geometry
                    .output_axis(px - x0, cw, crop.out_width, false)?;
                xs.push((gx, tap));
            }
        }
        if xs.is_empty() {
            return Ok(());
        }
        for (gy, &py) in grid_py.iter().enumerate() {
            if py < y0 || py >= y1 {
                continue;
            }
            let yt = crop
                .geometry
                .output_axis(py - y0, ch, crop.out_height, true)?;
            let row = gy * gw as usize;
            for &(gx, xt) in &xs {
                let p = row + gx;
                if let Some(flags) = in_rect.as_deref_mut() {
                    flags[p] = true;
                }
                let person_z = bilinear(
                    &crop.task_logits,
                    out_w,
                    plane,
                    goliath29::TASK_PERSON,
                    xt,
                    yt,
                );
                let person = crop
                    .calibration
                    .probability(goliath29::TASK_PERSON, person_z)?;
                let skin_z = bilinear(
                    &crop.task_logits,
                    out_w,
                    plane,
                    goliath29::TASK_BODY_SKIN,
                    xt,
                    yt,
                );
                let skin = crop
                    .calibration
                    .probability(goliath29::TASK_BODY_SKIN, skin_z)?
                    .min(person);
                let cloth_z = bilinear(
                    &crop.task_logits,
                    out_w,
                    plane,
                    goliath29::TASK_CLOTHES,
                    xt,
                    yt,
                );
                let cloth = crop
                    .calibration
                    .probability(goliath29::TASK_CLOTHES, cloth_z)?
                    .min(person);
                if person > out_person[p] {
                    out_person[p] = person;
                }
                if cloth > out_clothes[p] {
                    out_clothes[p] = cloth;
                }
                if person > union_person[p] {
                    union_person[p] = person;
                }
                if skin > max_skin[p] {
                    max_skin[p] = skin;
                }
                if cloth > max_clothes[p] {
                    max_clothes[p] = cloth;
                }
            }
        }
        Ok(())
    }

    fn accumulate_face(
        &mut self,
        grid: &Grid,
        face: &crate::parser::FaceMask,
        out_person: &mut [f32],
        face_interior: &mut [u8],
    ) {
        let Self {
            union_person,
            max_skin,
            ..
        } = self;
        let (gw, grid_px, grid_py) = (grid.gw, &grid.px, &grid.py);
        let [fx0, fy0, side] = face.rect;
        let fx1 = fx0 + side;
        let fy1 = fy0 + side;
        let fw = face.width as usize;
        let fh = face.height as usize;
        for (gy, &py) in grid_py.iter().enumerate() {
            if py < fy0 || py >= fy1 {
                continue;
            }
            let my = (((py - fy0) as u64 * fh as u64) / side.max(1) as u64)
                .min(fh.saturating_sub(1) as u64) as usize;
            let row = gy * gw as usize;
            for (gx, &px) in grid_px.iter().enumerate() {
                if px < fx0 || px >= fx1 {
                    continue;
                }
                let mx = (((px - fx0) as u64 * fw as u64) / side.max(1) as u64)
                    .min(fw.saturating_sub(1) as u64) as usize;
                let parts = face.soft_parts[my * fw + mx];
                let all_face = parts[crate::parser::SOFT_ALL_FACE];
                let face_skin = parts[crate::parser::SOFT_FACE_SKIN] as f32 / 255.0;
                let neck = parts[crate::parser::SOFT_NECK] as f32 / 255.0;
                let hair = parts[crate::parser::SOFT_HAIR] as f32 / 255.0;
                let hat = parts[crate::parser::SOFT_HAT] as f32 / 255.0;
                let cov = (all_face as f32 / 255.0).max(neck).max(hair).max(hat);
                let p = row + gx;
                if cov > out_person[p] {
                    out_person[p] = cov;
                }
                if cov > union_person[p] {
                    union_person[p] = cov;
                }
                let sk = face_skin.max(neck);
                if sk > max_skin[p] {
                    max_skin[p] = sk;
                }
                if all_face > face_interior[p] {
                    face_interior[p] = all_face;
                }
            }
        }
    }
}

impl Grid {
    // Match the connected region that garment::extend_garment can actually emit.
    fn reachable_garment(
        &self,
        orig_rect: [u32; 4],
        extra_rect: [u32; 4],
        crossed: ClippedEdges,
        primary_person: &[f32],
        primary_cloth: &[f32],
        garment_metric: &[f32],
    ) -> Vec<bool> {
        let (gw, gh, grid_px, grid_py) = (self.gw, self.gh, &self.px, &self.py);
        let n = (gw * gh) as usize;
        let mut visited = vec![false; n];
        let [ox0, oy0, ox1, oy1] = orig_rect;
        let [ex0, ey0, ex1, ey1] = extra_rect;
        let has_side_clip = crossed.has_person_clip();
        let start_y = if has_side_clip {
            ey0
        } else {
            oy1.saturating_sub((oy1 - oy0).div_ceil(4))
        };

        // Find grid coordinate bounds corresponding to `orig_rect` clipped borders.
        let gx_in = |gx: u32| grid_px[gx as usize] >= ox0 && grid_px[gx as usize] < ox1;
        let gy_in = |gy: u32| grid_py[gy as usize] >= oy0 && grid_py[gy as usize] < oy1;
        let gx_lo = (0..gw).find(|&gx| gx_in(gx));
        let gx_hi = (0..gw).rev().find(|&gx| gx_in(gx));
        let gy_lo = (0..gh).find(|&gy| gy_in(gy));
        let gy_hi = (0..gh).rev().find(|&gy| gy_in(gy));

        let mut queue = VecDeque::new();
        for gy in 0..gh {
            let py = grid_py[gy as usize];
            if py < start_y || py >= ey1 {
                continue;
            }
            for gx in 0..gw {
                let px = grid_px[gx as usize];
                if px < ex0 || px >= ex1 {
                    continue;
                }
                let p = (gy * gw + gx) as usize;
                if garment_metric[p] < GARMENT_GROW_COV_MIN {
                    continue;
                }
                let on_bottom = crossed.bottom
                    && gy_hi == Some(gy)
                    && gx_in(gx)
                    && primary_cloth[p] >= GARMENT_GROW_COV_MIN;
                let on_top = crossed.top
                    && gy_lo == Some(gy)
                    && gx_in(gx)
                    && primary_person[p] >= GARMENT_GROW_COV_MIN;
                let on_left = crossed.left
                    && gx_lo == Some(gx)
                    && gy_in(gy)
                    && primary_person[p] >= GARMENT_GROW_COV_MIN;
                let on_right = crossed.right
                    && gx_hi == Some(gx)
                    && gy_in(gy)
                    && primary_person[p] >= GARMENT_GROW_COV_MIN;
                if on_bottom || on_top || on_left || on_right {
                    visited[p] = true;
                    queue.push_back((gx, gy));
                }
            }
        }

        while let Some((gx, gy)) = queue.pop_front() {
            for (nx, ny) in [
                (gx.wrapping_sub(1), gy),
                (gx + 1, gy),
                (gx, gy.wrapping_sub(1)),
                (gx, gy + 1),
            ] {
                if nx >= gw || ny >= gh {
                    continue;
                }
                let px = grid_px[nx as usize];
                let py = grid_py[ny as usize];
                if px < ex0 || px >= ex1 || py < start_y || py >= ey1 {
                    continue;
                }
                let q = (ny * gw + nx) as usize;
                if !visited[q] && garment_metric[q] >= GARMENT_GROW_COV_MIN {
                    visited[q] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
        visited
    }
}
