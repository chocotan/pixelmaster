pub(super) fn enforce_jacobian_safety(xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32) {
    if w < 3 || h < 3 {
        return;
    }
    let inv_2sx = 0.5 / step_x.max(1e-3);
    let inv_2sy = 0.5 / step_y.max(1e-3);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    let trace_on = std::env::var_os("PM_WARP_PREPARE_TRACE").is_some();
    let t_j0 = trace_on.then(std::time::Instant::now);

    use rayon::prelude::*;

    // Pass 0: parallel full-field scan to locate any folding cells (det < 0.30).
    let mut bad: Vec<(usize, usize)> = if (h - 2) * (w - 2) >= 32_768 && n_threads > 1 {
        let rows = h - 2;
        let rows_per = rows.div_ceil(n_threads).max(1);
        let xy_ref: &[f32] = xy;
        (1..h - 1)
            .into_par_iter()
            .with_min_len(rows_per)
            .fold(Vec::new, |mut local, y| {
                let row = y * w;
                let row_u = (y - 1) * w;
                let row_d = (y + 1) * w;
                for x in 1..(w - 1) {
                    let il = (row + x - 1) * 2;
                    let ir = (row + x + 1) * 2;
                    let iu = (row_u + x) * 2;
                    let id = (row_d + x) * 2;
                    let ddx_dx = (xy_ref[ir] - xy_ref[il]) * inv_2sx;
                    let ddx_dy = (xy_ref[id] - xy_ref[iu]) * inv_2sy;
                    let ddy_dx = (xy_ref[ir + 1] - xy_ref[il + 1]) * inv_2sx;
                    let ddy_dy = (xy_ref[id + 1] - xy_ref[iu + 1]) * inv_2sy;
                    let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                    if det < 0.30 {
                        local.push((x, y));
                    }
                }
                local
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    } else {
        let mut local = Vec::new();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let il = (y * w + (x - 1)) * 2;
                let ir = (y * w + (x + 1)) * 2;
                let iu = ((y - 1) * w + x) * 2;
                let id = ((y + 1) * w + x) * 2;
                let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < 0.30 {
                    local.push((x, y));
                }
            }
        }
        local
    };

    if bad.is_empty() {
        return;
    }
    let bad0_len = bad.len();
    let pass0_ms = t_j0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

    // Reuse pre-mapped thread-local bitset + scratch buffers so glibc never mmap/page-faults,
    // dilate 7x7 using 64-px u64 bitmasks in ~0.005ms/pass, copy only active row spans, and run
    // bit-exact 5x5 smoothing + neighbor det checks via rayon with coarse row chunks.
    struct JacobianScratch {
        stride: usize,
        bad_bits: Vec<u64>,
        h7_bits: Vec<u64>,
        mark_bits: Vec<u64>,
        row_spans: Vec<(usize, usize)>,
        snap: Vec<f32>,
        mark_stamp: Vec<u32>,
        check_stamp: Vec<u32>,
        marked: Vec<(usize, usize)>,
        to_check: Vec<(usize, usize)>,
        border_bad: Vec<(usize, usize)>,
    }
    thread_local! {
        static JACOBIAN_SCRATCH: std::cell::RefCell<(JacobianScratch, u32)> = std::cell::RefCell::new((JacobianScratch {
            stride: 0,
            bad_bits: Vec::new(),
            h7_bits: Vec::new(),
            mark_bits: Vec::new(),
            row_spans: Vec::new(),
            snap: Vec::new(),
            mark_stamp: Vec::new(),
            check_stamp: Vec::new(),
            marked: Vec::new(),
            to_check: Vec::new(),
            border_bad: Vec::new(),
        }, 0));
    }

    #[inline]
    fn word_range_mask(k: usize, lo_x: usize, hi_x: usize) -> u64 {
        let base = k * 64;
        let end = base + 63;
        if hi_x < base || lo_x > end {
            return 0;
        }
        let s = lo_x.saturating_sub(base);
        let e = (hi_x - base).min(63);
        let lo_m = (!0u64) << s;
        let hi_m = if e == 63 { !0u64 } else { (1u64 << (e + 1)) - 1 };
        lo_m & hi_m
    }

    JACOBIAN_SCRATCH.with(|cell| {
        let mut cell_ref = cell.borrow_mut();
        let (s, stamp_base) = &mut *cell_ref;
        let cells = w * h;
        let stride = w.div_ceil(64);
        let bit_words = stride * h;
        if s.bad_bits.len() < bit_words {
            s.bad_bits.resize(bit_words, 0);
            s.h7_bits.resize(bit_words, 0);
            s.mark_bits.resize(bit_words, 0);
        }
        s.stride = stride;
        if s.row_spans.len() < h {
            s.row_spans.resize(h, (w, 0));
        }
        if s.snap.len() < xy.len() {
            s.snap.resize(xy.len(), 0.0);
        }
        let base_stamp = *stamp_base;
        let need_fallback = !(w >= 16 && h >= 16 && n_threads > 1 && bad.len() > 128);
        if need_fallback {
            if s.mark_stamp.len() < cells {
                s.mark_stamp.resize(cells, 0);
                s.check_stamp.resize(cells, 0);
                *stamp_base = 0;
            }
            if *stamp_base > u32::MAX - 64 {
                s.mark_stamp[..cells].fill(0);
                s.check_stamp[..cells].fill(0);
                *stamp_base = 0;
            }
            *stamp_base += 45;
        }
        let JacobianScratch {
            bad_bits,
            h7_bits,
            mark_bits,
            row_spans,
            snap,
            mark_stamp,
            check_stamp,
            marked,
            to_check,
            border_bad,
            ..
        } = s;
        marked.clear();
        to_check.clear();

        if need_fallback {
            if snap.len() < xy.len() {
                snap.resize(xy.len(), 0.0);
            }
            for pass in 0..40u32 {
                let stamp = base_stamp + pass + 1;
                if pass > 0 {
                    bad.clear();
                    for &(x, y) in to_check.iter() {
                        let il = (y * w + (x - 1)) * 2;
                        let ir = (y * w + (x + 1)) * 2;
                        let iu = ((y - 1) * w + x) * 2;
                        let id = ((y + 1) * w + x) * 2;
                        let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                        let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                        let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                        let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                        let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                        if det < 0.30 {
                            bad.push((x, y));
                        }
                    }
                    if bad.is_empty() {
                        break;
                    }
                }
                marked.clear();
                to_check.clear();
                let (mut x_min, mut x_max, mut y_min, mut y_max) = (w, 0usize, h, 0usize);
                for &(x, y) in &bad {
                    if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
                        let cidx = y * w + x;
                        if check_stamp[cidx] != stamp {
                            check_stamp[cidx] = stamp;
                            to_check.push((x, y));
                        }
                    }
                    for dy in -3i32..=3 {
                        let ny = (y as i32 + dy).clamp(2, (h - 3) as i32) as usize;
                        y_min = y_min.min(ny);
                        y_max = y_max.max(ny);
                        let row = ny * w;
                        for dx in -3i32..=3 {
                            let nx = (x as i32 + dx).clamp(2, (w - 3) as i32) as usize;
                            x_min = x_min.min(nx);
                            x_max = x_max.max(nx);
                            let idx = row + nx;
                            if mark_stamp[idx] != stamp {
                                mark_stamp[idx] = stamp;
                                marked.push((nx, ny));
                            }
                        }
                    }
                }
                if marked.is_empty() {
                    break;
                }
                let rx0 = x_min - 2;
                let rx1 = x_max + 2;
                let row_span = (rx1 - rx0 + 1) * 2;
                for ry in (y_min - 2)..=(y_max + 2) {
                    let off = (ry * w + rx0) * 2;
                    snap[off..off + row_span].copy_from_slice(&xy[off..off + row_span]);
                }
                for &(x, y) in marked.iter() {
                    let mut sx = 0.0f32;
                    let mut sy = 0.0f32;
                    for dy in -2i32..=2 {
                        let row = (y as i32 + dy) as usize * w;
                        for dx in -2i32..=2 {
                            let idx = (row + (x as i32 + dx) as usize) * 2;
                            sx += snap[idx];
                            sy += snap[idx + 1];
                        }
                    }
                    let idx = (y * w + x) * 2;
                    xy[idx] = sx * (1.0 / 25.0);
                    xy[idx + 1] = sy * (1.0 / 25.0);
                    for (cx, cy) in [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if cx >= 1 && cx < w - 1 && cy >= 1 && cy < h - 1 {
                            let cidx = cy * w + cx;
                            if check_stamp[cidx] != stamp {
                                check_stamp[cidx] = stamp;
                                to_check.push((cx, cy));
                            }
                        }
                    }
                }
            }
            return;
        }

        row_spans[..h].fill((w, 0));
        let (mut dt_dil, mut dt_cpy, mut dt_blr, mut dt_chk) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut passes_run = 0u32;
        for _pass in 0..40u32 {
            if bad.is_empty() {
                break;
            }
            passes_run += 1;
            let t_dil = trace_on.then(std::time::Instant::now);
            let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, h, 0usize);
            border_bad.clear();
            for &(x, y) in &bad {
                bad_bits[y * stride + (x >> 6)] |= 1u64 << (x & 63);
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
                if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
                    border_bad.push((x, y));
                }
            }
            let rx0 = (bx0 as i32 - 3).clamp(2, (w - 3) as i32) as usize;
            let rx1 = (bx1 as i32 + 3).clamp(2, (w - 3) as i32) as usize;
            let ry0 = (by0 as i32 - 3).clamp(2, (h - 3) as i32) as usize;
            let ry1 = (by1 as i32 + 3).clamp(2, (h - 3) as i32) as usize;
            let wk0 = rx0 >> 6;
            let wk1 = rx1 >> 6;
            let bwk0 = bx0 >> 6;
            let bwk1 = bx1 >> 6;

            // 1a. Horizontal 7-wide bitset dilation over [by0..=by1, rx0..=rx1]
            for sy in by0..=by1 {
                let row_off = sy * stride;
                for k in wk0..=wk1 {
                    let cur = bad_bits[row_off + k];
                    let prev = if k > 0 { bad_bits[row_off + k - 1] } else { 0 };
                    let next = if k + 1 < stride { bad_bits[row_off + k + 1] } else { 0 };
                    let p1 = (cur << 1) | (prev >> 63);
                    let p2 = (cur << 2) | (prev >> 62);
                    let p3 = (cur << 3) | (prev >> 61);
                    let n1 = (cur >> 1) | (next << 63);
                    let n2 = (cur >> 2) | (next << 62);
                    let n3 = (cur >> 3) | (next << 61);
                    let d = (cur | p1 | p2 | p3 | n1 | n2 | n3) & word_range_mask(k, rx0, rx1);
                    h7_bits[row_off + k] = d;
                }
                bad_bits[row_off + bwk0..=row_off + bwk1].fill(0);
            }

            // 1b. Vertical 7-wide bitset OR into mark_bits and record tight per-row [min_x, max_x] spans
            for y in ry0..=ry1 {
                let ky0 = y.saturating_sub(3).max(by0);
                let ky1 = (y + 3).min(by1);
                let dst_off = y * stride;
                let mut min_x = w;
                let mut max_x = 0usize;
                for k in wk0..=wk1 {
                    let mut v = 0u64;
                    for sy in ky0..=ky1 {
                        v |= h7_bits[sy * stride + k];
                    }
                    mark_bits[dst_off + k] = v;
                    if v != 0 {
                        let first = k * 64 + v.trailing_zeros() as usize;
                        let last = k * 64 + (63 - v.leading_zeros() as usize);
                        min_x = min_x.min(first);
                        max_x = max_x.max(last);
                    }
                }
                row_spans[y] = (min_x, max_x);
            }
            for sy in by0..=by1 {
                let row_off = sy * stride;
                h7_bits[row_off + wk0..=row_off + wk1].fill(0);
            }
            if let Some(t) = t_dil { dt_dil += t.elapsed().as_secs_f64() * 1000.0; }

            // 2. Copy ONLY per-row tight support [sx0-2..=sx1+2] for rows with nearby marks into snap
            let t_cpy = trace_on.then(std::time::Instant::now);
            let hy0 = ry0 - 2;
            let hy1 = ry1 + 2;
            if snap.len() < xy.len() {
                snap.resize(xy.len(), 0.0);
            }
            for sy in hy0..=hy1 {
                let my0 = sy.saturating_sub(2).max(ry0);
                let my1 = (sy + 2).min(ry1);
                let mut sx0 = w;
                let mut sx1 = 0usize;
                for my in my0..=my1 {
                    let (a, b) = row_spans[my];
                    if a <= b {
                        sx0 = sx0.min(a);
                        sx1 = sx1.max(b);
                    }
                }
                if sx0 <= sx1 {
                    let c0 = sx0 - 2;
                    let c1 = sx1 + 2;
                    let off = (sy * w + c0) * 2;
                    let len = (c1 - c0 + 1) * 2;
                    snap[off..off + len].copy_from_slice(&xy[off..off + len]);
                }
            }
            if let Some(t) = t_cpy { dt_cpy += t.elapsed().as_secs_f64() * 1000.0; }

            // 3. Bit-exact 5x5 box smooth visiting ONLY set bits in mark_bits (coarse rayon chunks)
            let t_blr = trace_on.then(std::time::Instant::now);
            let mb_ref: &[u64] = &mark_bits[..];
            let spans_ref: &[(usize, usize)] = &row_spans[..h];
            let snap_ref: &[f32] = &snap[..xy.len()];
            let n_ry = ry1 - ry0 + 1;
            let min_chunk_rows = (n_ry.div_ceil(n_threads)).max(16);
            if n_ry <= 16 || bad.len() <= 64 {
                for y in ry0..=ry1 {
                    let (a, b) = spans_ref[y];
                    if a > b {
                        continue;
                    }
                    let mb_row = &mb_ref[y * stride..(y + 1) * stride];
                    let xy_row = &mut xy[y * w * 2..(y + 1) * w * 2];
                    for k in (a >> 6)..=(b >> 6) {
                        let mut bits = mb_row[k];
                        while bits != 0 {
                            let x = k * 64 + bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let mut sx = 0.0f32;
                            let mut sy = 0.0f32;
                            for dy in -2i32..=2 {
                                let row = (y as i32 + dy) as usize * w;
                                for dx in -2i32..=2 {
                                    let idx = (row + (x as i32 + dx) as usize) * 2;
                                    sx += snap_ref[idx];
                                    sy += snap_ref[idx + 1];
                                }
                            }
                            xy_row[x * 2] = sx * (1.0 / 25.0);
                            xy_row[x * 2 + 1] = sy * (1.0 / 25.0);
                        }
                    }
                }
            } else {
                xy[ry0 * w * 2..(ry1 + 1) * w * 2]
                    .par_chunks_exact_mut(w * 2)
                    .with_min_len(min_chunk_rows)
                    .enumerate()
                    .for_each(|(ly, xy_row)| {
                        let y = ry0 + ly;
                        let (a, b) = spans_ref[y];
                        if a > b {
                            return;
                        }
                        let mb_row = &mb_ref[y * stride..(y + 1) * stride];
                        for k in (a >> 6)..=(b >> 6) {
                            let mut bits = mb_row[k];
                            while bits != 0 {
                                let x = k * 64 + bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let mut sx = 0.0f32;
                                let mut sy = 0.0f32;
                                for dy in -2i32..=2 {
                                    let row = (y as i32 + dy) as usize * w;
                                    for dx in -2i32..=2 {
                                        let idx = (row + (x as i32 + dx) as usize) * 2;
                                        sx += snap_ref[idx];
                                        sy += snap_ref[idx + 1];
                                    }
                                }
                                xy_row[x * 2] = sx * (1.0 / 25.0);
                                xy_row[x * 2 + 1] = sy * (1.0 / 25.0);
                            }
                        }
                    });
            }
            if let Some(t) = t_blr { dt_blr += t.elapsed().as_secs_f64() * 1000.0; }

            // 4. Bitset-filtered Jacobian check on cells adjacent to mark_bits
            let t_chk = trace_on.then(std::time::Instant::now);
            let cy0 = ry0 - 1;
            let cy1 = ry1 + 1;
            let cx0 = rx0 - 1;
            let cx1 = rx1 + 1;
            let cwk0 = cx0 >> 6;
            let cwk1 = cx1 >> 6;
            let xy_ro: &[f32] = xy;
            let check_row = |cy: usize, out: &mut Vec<(usize, usize)>| {
                let (mut a, mut b) = (w, 0usize);
                for my in cy.saturating_sub(1).max(ry0)..=(cy + 1).min(ry1) {
                    let (sa, sb) = spans_ref[my];
                    if sa <= sb {
                        a = a.min(sa);
                        b = b.max(sb);
                    }
                }
                if a > b {
                    return;
                }
                let rk0 = ((a.saturating_sub(1)).max(cx0) >> 6).max(cwk0);
                let rk1 = ((b + 1).min(cx1) >> 6).min(cwk1);
                let row = cy * w;
                let row_u = (cy - 1) * w;
                let row_d = (cy + 1) * w;
                let cur_base = cy * stride;
                let up_base = (cy - 1) * stride;
                let dn_base = (cy + 1) * stride;
                let has_cur = cy >= ry0 && cy <= ry1;
                let has_up = cy > ry0 && cy - 1 <= ry1;
                let has_dn = cy + 1 >= ry0 && cy + 1 <= ry1;
                for k in rk0..=rk1 {
                    let cur = if has_cur { mb_ref[cur_base + k] } else { 0 };
                    let prev = if has_cur && k > 0 { mb_ref[cur_base + k - 1] } else { 0 };
                    let next = if has_cur && k + 1 < stride { mb_ref[cur_base + k + 1] } else { 0 };
                    let up = if has_up { mb_ref[up_base + k] } else { 0 };
                    let dn = if has_dn { mb_ref[dn_base + k] } else { 0 };
                    let mut near = (cur | (cur << 1) | (prev >> 63) | (cur >> 1) | (next << 63) | up | dn)
                        & word_range_mask(k, cx0, cx1);
                    while near != 0 {
                        let cx = k * 64 + near.trailing_zeros() as usize;
                        near &= near - 1;
                        let il = (row + cx - 1) * 2;
                        let ir = (row + cx + 1) * 2;
                        let iu = (row_u + cx) * 2;
                        let id = (row_d + cx) * 2;
                        let ddx_dx = (xy_ro[ir] - xy_ro[il]) * inv_2sx;
                        let ddx_dy = (xy_ro[id] - xy_ro[iu]) * inv_2sy;
                        let ddy_dx = (xy_ro[ir + 1] - xy_ro[il + 1]) * inv_2sx;
                        let ddy_dy = (xy_ro[id + 1] - xy_ro[iu + 1]) * inv_2sy;
                        let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                        if det < 0.30 {
                            out.push((cx, cy));
                        }
                    }
                }
            };
            let n_cy = cy1 - cy0 + 1;
            if n_cy <= 16 || bad.len() <= 64 {
                bad.clear();
                for cy in cy0..=cy1 {
                    check_row(cy, &mut bad);
                }
            } else {
                let min_chk_rows = (n_cy.div_ceil(n_threads)).max(16);
                bad = (cy0..cy1 + 1)
                    .into_par_iter()
                    .with_min_len(min_chk_rows)
                    .fold(Vec::new, |mut local, cy| {
                        check_row(cy, &mut local);
                        local
                    })
                    .reduce(Vec::new, |mut a, mut b| {
                        if a.len() < b.len() {
                            std::mem::swap(&mut a, &mut b);
                        }
                        a.append(&mut b);
                        a
                    });
            }

            for &(bx, by) in border_bad.iter() {
                if bx >= cx0 && bx <= cx1 && by >= cy0 && by <= cy1 {
                    let at = |xx: usize, yy: usize| -> bool {
                        (mark_bits[yy * stride + (xx >> 6)] >> (xx & 63)) & 1 != 0
                    };
                    if at(bx, by) || at(bx - 1, by) || at(bx + 1, by) || at(bx, by - 1) || at(bx, by + 1) {
                        continue;
                    }
                }
                let il = (by * w + bx - 1) * 2;
                let ir = (by * w + bx + 1) * 2;
                let iu = ((by - 1) * w + bx) * 2;
                let id = ((by + 1) * w + bx) * 2;
                let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < 0.30 {
                    bad.push((bx, by));
                }
            }

            for y in ry0..=ry1 {
                let row_off = y * stride;
                mark_bits[row_off + wk0..=row_off + wk1].fill(0);
                row_spans[y] = (w, 0);
            }
            if let Some(t) = t_chk { dt_chk += t.elapsed().as_secs_f64() * 1000.0; }
        }
        if trace_on {
            eprintln!("[pm-ai] jacobian_detail bad0={bad0_len} passes={passes_run} pass0={pass0_ms:.2} dil={dt_dil:.2} copy={dt_cpy:.2} blur={dt_blr:.2} chk={dt_chk:.2}");
        }
    });
}
