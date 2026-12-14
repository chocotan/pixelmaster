/// Fast separable box blur in-place on a single-channel `f32` buffer.
pub(super) fn box_blur_f32(buf: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || w < 2 || h < 2 {
        return;
    }
    let mut tmp = vec![0.0f32; w * h];
    let inv = 1.0 / (2 * radius + 1) as f32;
    let n_threads = if w * h >= 32_768 {
        std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8))
    } else {
        1
    };
    if n_threads > 1 {
        let rows_per = h.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                let buf_ref: &[f32] = buf;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let row = (y0 + ly) * w;
                        let out_row = ly * w;
                        let mut sum = buf_ref[row] * (radius + 1) as f32;
                        for i in 1..=radius {
                            sum += buf_ref[row + i.min(w - 1)];
                        }
                        for x in 0..w {
                            out_chunk[out_row + x] = sum * inv;
                            let add_x = (x + radius + 1).min(w - 1);
                            let sub_x = x.saturating_sub(radius);
                            sum += buf_ref[row + add_x] - buf_ref[row + sub_x];
                        }
                    }
                });
            }
        });
        // Each worker initializes the vertical sliding window at its first owned row.
        let tmp_ref: &[f32] = &tmp;
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in buf.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    let mut sums = vec![0.0f32; w];
                    let top_row = y0.saturating_sub(radius);
                    if y0 < radius {
                        let pad = radius - y0 + 1;
                        let r0 = &tmp_ref[..w];
                        for x in 0..w {
                            sums[x] = r0[x] * pad as f32;
                        }
                        for yy in 1..=(y0 + radius).min(h - 1) {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                sums[x] += rr[x];
                            }
                        }
                    } else {
                        for yy in top_row..=(y0 + radius).min(h - 1) {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                sums[x] += rr[x];
                            }
                        }
                        if y0 + radius >= h {
                            let over = y0 + radius - (h - 1);
                            let last = &tmp_ref[(h - 1) * w..h * w];
                            for x in 0..w {
                                sums[x] += last[x] * over as f32;
                            }
                        }
                    }
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let out_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        let add_r = &tmp_ref[(y + radius + 1).min(h - 1) * w..];
                        let sub_r = &tmp_ref[y.saturating_sub(radius) * w..];
                        for x in 0..w {
                            out_row[x] = sums[x] * inv;
                            sums[x] += add_r[x] - sub_r[x];
                        }
                    }
                });
            }
        });
        return;
    }
    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        let mut sum = buf[row] * (radius + 1) as f32;
        for i in 1..=radius {
            sum += buf[row + i.min(w - 1)];
        }
        for x in 0..w {
            tmp[row + x] = sum * inv;
            let add_x = (x + radius + 1).min(w - 1);
            let sub_x = x.saturating_sub(radius);
            sum += buf[row + add_x] - buf[row + sub_x];
        }
    }
    // Keep each column's f32 recurrence, but visit contiguous rows for cache locality.
    let mut sums: Vec<f32> = tmp[..w].iter().map(|v| v * (radius + 1) as f32).collect();
    for i in 1..=radius {
        let row = i.min(h - 1) * w;
        for x in 0..w {
            sums[x] += tmp[row + x];
        }
    }
    for y in 0..h {
        let row = y * w;
        let add_row = (y + radius + 1).min(h - 1) * w;
        let sub_row = y.saturating_sub(radius) * w;
        for x in 0..w {
            buf[row + x] = sums[x] * inv;
            sums[x] += tmp[add_row + x] - tmp[sub_row + x];
        }
    }
}

/// Fast morphological max dilation (box radius `radius`) on a single-channel `f32` buffer.
pub(super) fn dilate_max_f32(buf: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w < 2 || h < 2 {
        return buf.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let n_threads = if w * h >= 32_768 {
        std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8))
    } else {
        1
    };
    if n_threads > 1 {
        let rows_per = h.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let src_row = &buf[(y0 + ly) * w..(y0 + ly + 1) * w];
                        let dst_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        for x in 0..w {
                            let x0 = x.saturating_sub(radius);
                            let x1 = (x + radius).min(w - 1);
                            let mut m = 0.0f32;
                            for &v in &src_row[x0..=x1] {
                                m = m.max(v);
                            }
                            dst_row[x] = m;
                        }
                    }
                });
            }
        });
        let tmp_ref: &[f32] = &tmp;
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let cy0 = y.saturating_sub(radius);
                        let cy1 = (y + radius).min(h - 1);
                        let dst_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        dst_row.copy_from_slice(&tmp_ref[cy0 * w..(cy0 + 1) * w]);
                        for yy in (cy0 + 1)..=cy1 {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                dst_row[x] = dst_row[x].max(rr[x]);
                            }
                        }
                    }
                });
            }
        });
        return out;
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut m = 0.0f32;
            for xx in x0..=x1 {
                m = m.max(buf[row + xx]);
            }
            tmp[row + x] = m;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut m = 0.0f32;
            for yy in y0..=y1 {
                m = m.max(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}
