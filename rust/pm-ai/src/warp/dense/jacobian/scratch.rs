//! Thread-local bitset and snapshot scratch buffers for Jacobian relaxation.

use std::cell::RefCell;

#[derive(Default)]
pub(super) struct JacobianScratch {
    pub(super) stride: usize,
    pub(super) bad_bits: Vec<u64>,
    pub(super) h7_bits: Vec<u64>,
    pub(super) mark_bits: Vec<u64>,
    pub(super) row_spans: Vec<(usize, usize)>,
    pub(super) snap: Vec<f32>,
    pub(super) mark_stamp: Vec<u32>,
    pub(super) check_stamp: Vec<u32>,
    pub(super) marked: Vec<(usize, usize)>,
    pub(super) to_check: Vec<(usize, usize)>,
    pub(super) border_bad: Vec<(usize, usize)>,
}

pub(super) struct DilationBounds {
    pub(super) rx0: usize,
    pub(super) rx1: usize,
    pub(super) ry0: usize,
    pub(super) ry1: usize,
    pub(super) wk0: usize,
    pub(super) wk1: usize,
}

impl JacobianScratch {
    pub(super) fn prepare(&mut self, w: usize, h: usize, xy_len: usize) {
        let stride = w.div_ceil(64);
        let bit_words = stride * h;
        if self.bad_bits.len() < bit_words {
            self.bad_bits.resize(bit_words, 0);
            self.h7_bits.resize(bit_words, 0);
            self.mark_bits.resize(bit_words, 0);
        }
        self.stride = stride;
        if self.row_spans.len() < h {
            self.row_spans.resize(h, (w, 0));
        }
        if self.snap.len() < xy_len {
            self.snap.resize(xy_len, 0.0);
        }
        self.marked.clear();
        self.to_check.clear();
    }

    pub(super) fn allocate_stamp_range(&mut self, cells: usize, stamp_base: &mut u32) -> u32 {
        if self.mark_stamp.len() < cells {
            self.mark_stamp.resize(cells, 0);
            self.check_stamp.resize(cells, 0);
        }
        if *stamp_base > u32::MAX - 64 {
            self.mark_stamp.fill(0);
            self.check_stamp.fill(0);
            *stamp_base = 0;
        }
        let base = *stamp_base;
        *stamp_base += 45;
        base
    }

    pub(super) fn clear_mark_bits(&mut self, w: usize, bounds: &DilationBounds) {
        for y in bounds.ry0..=bounds.ry1 {
            let row_off = y * self.stride;
            self.mark_bits[row_off + bounds.wk0..=row_off + bounds.wk1].fill(0);
            self.row_spans[y] = (w, 0);
        }
    }

    /// Visit every column `x` marked in `mark_bits` on row `y`.
    #[inline]
    pub(super) fn for_each_marked_in_row(&self, y: usize, mut visit: impl FnMut(usize)) {
        let (a, b) = self.row_spans[y];
        if a > b {
            return;
        }
        let mb_row = &self.mark_bits[y * self.stride..(y + 1) * self.stride];
        for k in (a >> 6)..=(b >> 6) {
            let mut bits = mb_row[k];
            while bits != 0 {
                let x = k * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                visit(x);
            }
        }
    }

    /// Visit every column `cx` on row `cy` that is marked or 4-adjacent to a marked cell.
    #[inline]
    pub(super) fn for_each_near_marked_in_row(
        &self,
        w: usize,
        bounds: &DilationBounds,
        cy: usize,
        mut visit: impl FnMut(usize),
    ) {
        let (cx0, cx1) = (bounds.rx0 - 1, bounds.rx1 + 1);
        let (mut a, mut b) = (w, 0usize);
        for my in cy.saturating_sub(1).max(bounds.ry0)..=(cy + 1).min(bounds.ry1) {
            let (sa, sb) = self.row_spans[my];
            if sa <= sb {
                a = a.min(sa);
                b = b.max(sb);
            }
        }
        if a > b {
            return;
        }
        let stride = self.stride;
        let rk0 = (a.saturating_sub(1).max(cx0) >> 6).max(cx0 >> 6);
        let rk1 = ((b + 1).min(cx1) >> 6).min(cx1 >> 6);
        let (cur_base, up_base, dn_base) = (cy * stride, (cy - 1) * stride, (cy + 1) * stride);
        let has_cur = cy >= bounds.ry0 && cy <= bounds.ry1;
        let has_up = cy > bounds.ry0 && cy - 1 <= bounds.ry1;
        let has_dn = cy + 1 >= bounds.ry0 && cy + 1 <= bounds.ry1;
        for k in rk0..=rk1 {
            let cur = if has_cur { self.mark_bits[cur_base + k] } else { 0 };
            let prev = if has_cur && k > 0 { self.mark_bits[cur_base + k - 1] } else { 0 };
            let next = if has_cur && k + 1 < stride { self.mark_bits[cur_base + k + 1] } else { 0 };
            let up = if has_up { self.mark_bits[up_base + k] } else { 0 };
            let dn = if has_dn { self.mark_bits[dn_base + k] } else { 0 };
            let mut near = (cur | (cur << 1) | (prev >> 63) | (cur >> 1) | (next << 63) | up | dn)
                & word_range_mask(k, cx0, cx1);
            while near != 0 {
                let cx = k * 64 + near.trailing_zeros() as usize;
                near &= near - 1;
                visit(cx);
            }
        }
    }

    /// Returns `true` if `(x, y)` or any 4-neighbor is marked within the checked window.
    #[inline]
    pub(super) fn is_marked_or_4adj(&self, bounds: &DilationBounds, x: usize, y: usize) -> bool {
        if x < bounds.rx0 - 1 || x > bounds.rx1 + 1 || y < bounds.ry0 - 1 || y > bounds.ry1 + 1 {
            return false;
        }
        let at = |xx: usize, yy: usize| {
            (self.mark_bits[yy * self.stride + (xx >> 6)] >> (xx & 63)) & 1 != 0
        };
        at(x, y) || at(x - 1, y) || at(x + 1, y) || at(x, y - 1) || at(x, y + 1)
    }
}

thread_local! {
    static JACOBIAN_SCRATCH: RefCell<(JacobianScratch, u32)> =
        RefCell::new((JacobianScratch::default(), 0));
}

pub(super) fn with_scratch<R>(f: impl FnOnce(&mut JacobianScratch, &mut u32) -> R) -> R {
    JACOBIAN_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (scratch, stamp_base) = &mut *guard;
        f(scratch, stamp_base)
    })
}

#[inline]
pub(super) fn word_range_mask(k: usize, lo_x: usize, hi_x: usize) -> u64 {
    let base = k * 64;
    if hi_x < base || lo_x > base + 63 {
        return 0;
    }
    let s = lo_x.saturating_sub(base);
    let e = (hi_x - base).min(63);
    let lo_m = (!0u64) << s;
    let hi_m = if e == 63 { !0u64 } else { (1u64 << (e + 1)) - 1 };
    lo_m & hi_m
}

/// 7×7 bitset dilation around `bad` cells, recording border cells and tight per-row spans.
pub(super) fn dilate_bad_bitset_7x7(
    scratch: &mut JacobianScratch,
    bad: &[(usize, usize)],
    w: usize,
    h: usize,
) -> DilationBounds {
    let stride = scratch.stride;
    let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, h, 0usize);
    scratch.border_bad.clear();
    for &(x, y) in bad {
        scratch.bad_bits[y * stride + (x >> 6)] |= 1u64 << (x & 63);
        bx0 = bx0.min(x);
        bx1 = bx1.max(x);
        by0 = by0.min(y);
        by1 = by1.max(y);
        if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
            scratch.border_bad.push((x, y));
        }
    }
    let rx0 = (bx0 as i32 - 3).clamp(2, (w - 3) as i32) as usize;
    let rx1 = (bx1 as i32 + 3).clamp(2, (w - 3) as i32) as usize;
    let ry0 = (by0 as i32 - 3).clamp(2, (h - 3) as i32) as usize;
    let ry1 = (by1 as i32 + 3).clamp(2, (h - 3) as i32) as usize;
    let (wk0, wk1, bwk0, bwk1) = (rx0 >> 6, rx1 >> 6, bx0 >> 6, bx1 >> 6);

    for sy in by0..=by1 {
        let row_off = sy * stride;
        for k in wk0..=wk1 {
            let cur = scratch.bad_bits[row_off + k];
            let prev = if k > 0 { scratch.bad_bits[row_off + k - 1] } else { 0 };
            let next = if k + 1 < stride { scratch.bad_bits[row_off + k + 1] } else { 0 };
            let d = (cur
                | (cur << 1) | (prev >> 63)
                | (cur << 2) | (prev >> 62)
                | (cur << 3) | (prev >> 61)
                | (cur >> 1) | (next << 63)
                | (cur >> 2) | (next << 62)
                | (cur >> 3) | (next << 61))
                & word_range_mask(k, rx0, rx1);
            scratch.h7_bits[row_off + k] = d;
        }
        scratch.bad_bits[row_off + bwk0..=row_off + bwk1].fill(0);
    }

    for y in ry0..=ry1 {
        let ky0 = y.saturating_sub(3).max(by0);
        let ky1 = (y + 3).min(by1);
        let dst_off = y * stride;
        let (mut min_x, mut max_x) = (w, 0usize);
        for k in wk0..=wk1 {
            let mut v = 0u64;
            for sy in ky0..=ky1 {
                v |= scratch.h7_bits[sy * stride + k];
            }
            scratch.mark_bits[dst_off + k] = v;
            if v != 0 {
                min_x = min_x.min(k * 64 + v.trailing_zeros() as usize);
                max_x = max_x.max(k * 64 + (63 - v.leading_zeros() as usize));
            }
        }
        scratch.row_spans[y] = (min_x, max_x);
    }
    for sy in by0..=by1 {
        let row_off = sy * stride;
        scratch.h7_bits[row_off + wk0..=row_off + wk1].fill(0);
    }
    DilationBounds { rx0, rx1, ry0, ry1, wk0, wk1 }
}

/// Copy only per-row tight support `[sx0-2..=sx1+2]` for rows adjacent to active marks into `snap`.
pub(super) fn copy_active_spans(
    xy: &[f32],
    snap: &mut [f32],
    row_spans: &[(usize, usize)],
    w: usize,
    bounds: &DilationBounds,
) {
    for sy in (bounds.ry0 - 2)..=(bounds.ry1 + 2) {
        let (mut sx0, mut sx1) = (w, 0usize);
        for my in sy.saturating_sub(2).max(bounds.ry0)..=(sy + 2).min(bounds.ry1) {
            let (a, b) = row_spans[my];
            if a <= b {
                sx0 = sx0.min(a);
                sx1 = sx1.max(b);
            }
        }
        if sx0 <= sx1 {
            let off = (sy * w + (sx0 - 2)) * 2;
            let len = (sx1 + 2 - (sx0 - 2) + 1) * 2;
            snap[off..off + len].copy_from_slice(&xy[off..off + len]);
        }
    }
}
