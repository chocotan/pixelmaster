//! Per-owner geodesic costs, bounded reassignment and one-sided seam overlap.
use super::*;
use coverage::Coverage;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const BG_FOREGROUND_THRESHOLD: f32 = 0.20;
const BG_BARRIER_COST: f32 = 2500.0;
const RGB_EDGE_WEIGHT: f32 = 10.0;
const SKIN_CLOTH_WEIGHT: f32 = 2.5;
const WEAK_FG_WEIGHT: f32 = 4.0;
const VALID_REASSIGN_MARGIN: f32 = 120.0;

const NEIGHBORS_8: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    idx: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.idx == other.idx
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl Grid {
    // A diagonal may not skip a gap between the two side-adjacent cells.
    // Both the distance pass and the overlap pass use the same neighbor order.
    fn neighbors<'a>(
        &'a self,
        cell: usize,
        foreground: &'a [f32],
    ) -> impl Iterator<Item = (usize, f32, bool)> + 'a {
        let width = self.gw as usize;
        let x = (cell % width) as i32;
        let y = (cell / width) as i32;
        NEIGHBORS_8.into_iter().filter_map(move |(dx, dy, step)| {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || nx >= self.gw as i32 || ny < 0 || ny >= self.gh as i32 {
                return None;
            }
            let pinch = dx != 0
                && dy != 0
                && foreground[y as usize * width + nx as usize] < BG_FOREGROUND_THRESHOLD
                && foreground[ny as usize * width + x as usize] < BG_FOREGROUND_THRESHOLD;
            Some((ny as usize * width + nx as usize, step, pinch))
        })
    }

    fn distances(&self, coverage: &Coverage, seeds: &[usize], rgb: &[[f32; 3]]) -> Vec<f32> {
        let n = self.len();
        let union_person = &coverage.union_person;
        let skin_flag = &coverage.skin_flag;
        let mut dist = vec![f32::INFINITY; n];
        let mut heap = BinaryHeap::with_capacity(seeds.len().saturating_mul(4).max(256));
        for &s in seeds {
            if dist[s] > 0.0 {
                dist[s] = 0.0;
                heap.push(HeapItem {
                    dist: 0.0,
                    idx: s as u32,
                });
            }
        }
        while let Some(HeapItem { dist: d, idx }) = heap.pop() {
            let u = idx as usize;
            if d > dist[u] {
                continue;
            }
            let rgb_u = rgb[u];
            let skin_u = skin_flag[u];
            for (v, step_len, diag_pinch) in self.neighbors(u, union_person) {
                let fg_v = union_person[v];
                let edge_cost = if fg_v < BG_FOREGROUND_THRESHOLD || diag_pinch {
                    step_len * BG_BARRIER_COST
                } else {
                    let dr = rgb_u[0] - rgb[v][0];
                    let dg = rgb_u[1] - rgb[v][1];
                    let db = rgb_u[2] - rgb[v][2];
                    let rgb_dist = (dr * dr + dg * dg + db * db).sqrt();
                    let skin_diff = (skin_u - skin_flag[v]).abs();
                    step_len
                        * (1.0
                            + RGB_EDGE_WEIGHT * rgb_dist
                            + SKIN_CLOTH_WEIGHT * skin_diff
                            + WEAK_FG_WEIGHT * (1.0 - fg_v))
                };
                let nd = d + edge_cost;
                if nd < dist[v] {
                    dist[v] = nd;
                    heap.push(HeapItem {
                        dist: nd,
                        idx: v as u32,
                    });
                }
            }
        }
        dist
    }

    pub(super) fn assign(
        &self,
        coverage: &Coverage,
        seeds: &[Vec<usize>],
        rgb: &[[f32; 3]],
    ) -> Vec<Vec<f32>> {
        let dists: Vec<Vec<f32>> = seeds
            .par_iter()
            .map(|points| self.distances(coverage, points, rgb))
            .collect();
        let winners = coverage.winners(&dists);
        self.overlap(coverage, &winners)
    }

    fn overlap(&self, coverage: &Coverage, winner: &[u8]) -> Vec<Vec<f32>> {
        let n = self.len();
        let num_active = coverage.slots.len();
        let union_person = &coverage.union_person;
        // At touching foreground boundaries, overlap on one side only. Prefer
        // primary coverage to keep the maximum across owners continuous.
        let mut weights = vec![vec![0.0f32; n]; num_active];
        for p in 0..n {
            let w = winner[p] as usize;
            if w < num_active {
                weights[w][p] = 1.0;
            }
        }
        for p in 0..n {
            let a = winner[p] as usize;
            if a >= num_active || union_person[p] < BG_FOREGROUND_THRESHOLD {
                continue;
            }
            for (q, _, pinch) in self.neighbors(p, union_person) {
                let b = winner[q] as usize;
                if b >= num_active || a >= b || union_person[q] < BG_FOREGROUND_THRESHOLD || pinch {
                    continue;
                }
                let b_strong_on_p = coverage.slots[b].primary[p] >= 0.85 * union_person[p];
                let a_strong_on_q = coverage.slots[a].primary[q] >= 0.85 * union_person[q];
                if b_strong_on_p {
                    weights[b][p] = 1.0;
                } else if a_strong_on_q {
                    weights[a][q] = 1.0;
                } else if coverage.slots[b].combined[p] >= coverage.slots[a].combined[q]
                    && coverage.slots[b].combined[p] >= 0.50 * union_person[p]
                {
                    weights[b][p] = 1.0;
                } else if coverage.slots[a].combined[q] >= 0.50 * union_person[q] {
                    weights[a][q] = 1.0;
                }
            }
        }
        weights
    }
}

impl Coverage {
    fn winners(&self, dists: &[Vec<f32>]) -> Vec<u8> {
        let n = self.union_person.len();
        let num_active = self.slots.len();
        // A closer crop can reject a cell. Only a nearby crop with valid
        // foreground may replace it, preserving the original slot tie-break.
        let mut winner = vec![u8::MAX; n];
        for p in 0..n {
            let mut global_best: Option<(usize, f32)> = None;
            let mut valid_best: Option<(usize, f32)> = None;
            for k in 0..num_active {
                let d = dists[k][p];
                if !d.is_finite() {
                    continue;
                }
                if global_best.is_none_or(|(_, bd)| d < bd) {
                    global_best = Some((k, d));
                }
                if self.slots[k].emits[p] && valid_best.is_none_or(|(_, bd)| d < bd) {
                    valid_best = Some((k, d));
                }
            }
            if let Some((gk, gd)) = global_best {
                if self.slots[gk].emits[p] {
                    winner[p] = gk as u8;
                } else if let Some((vk, vd)) = valid_best {
                    // Never teleport ownership across a background gap or across another person's
                    // entire body via a distant knee/hem contact. Allow reassignment only when
                    // `vk` is within a bounded continuous geodesic margin of `gk` (and on explicit
                    // rejection, require `vk` to predict solid foreground rather than a faint fringe).
                    let vk_crossed_extra_bg = vd >= gd + BG_BARRIER_COST * 0.80;
                    let gk_explicitly_rejected =
                        self.slots[gk].in_primary[p] && self.slots[gk].primary[p] < 0.15;
                    let within_normal_margin =
                        vd < gd + VALID_REASSIGN_MARGIN && vd < gd * 1.8 + 40.0;
                    let within_reject_margin = gk_explicitly_rejected
                        && self.slots[vk].combined[p] >= 0.70
                        && vd < gd + VALID_REASSIGN_MARGIN * 1.8
                        && vd < gd * 2.2 + 60.0;
                    if !vk_crossed_extra_bg && (within_normal_margin || within_reject_margin) {
                        winner[p] = vk as u8;
                    } else {
                        winner[p] = gk as u8;
                    }
                } else {
                    winner[p] = gk as u8;
                }
            }
        }
        winner
    }
}
