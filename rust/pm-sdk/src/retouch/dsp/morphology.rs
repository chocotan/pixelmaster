//! Parallel row/column scheduling for the CPU mask kernels. Small serial
//! consumers use the same line kernels directly in the render contract.
use pm_render_contract::raster::{BoxWindow, Morphology};
use rayon::prelude::*;
use std::collections::VecDeque;

fn separable<T: Copy + Default + Send + Sync>(
    src: &[T],
    [w, h]: [usize; 2],
    pass: impl Fn(&[T], &mut [T], &mut VecDeque<usize>) + Sync,
) -> Vec<T> {
    if w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut rows = vec![T::default(); w * h];
    rows.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each_init(VecDeque::new, |q, (dst, row)| pass(row, dst, q));
    let mut columns = vec![T::default(); w * h];
    columns.par_chunks_exact_mut(h).enumerate().for_each_init(
        || (VecDeque::new(), vec![T::default(); h]),
        |(q, input), (x, dst)| {
            for y in 0..h {
                input[y] = rows[y * w + x];
            }
            pass(input, dst, q);
        },
    );
    rows.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = columns[x * h + y];
            }
        });
    rows
}

pub(crate) fn extrema<T: Copy + Default + PartialOrd + Send + Sync>(
    src: &[T],
    size: [usize; 2],
    window: BoxWindow,
    op: Morphology,
) -> Vec<T> {
    separable(src, size, |s, d, q| window.extrema_line(op, s, d, q))
}

pub(crate) fn binary(src: &[u8], size: [usize; 2], window: BoxWindow, op: Morphology) -> Vec<u8> {
    separable(src, size, |s, d, _| window.binary_line(op, s, d))
}

pub(crate) fn dilate_box_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    extrema(src, [w, h], BoxWindow::centered(radius), Morphology::Dilate)
}

pub(crate) fn erode_box_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    extrema(src, [w, h], BoxWindow::centered(radius), Morphology::Erode)
}

pub(crate) fn dilate_binary_box(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 {
        return src.to_vec();
    }
    binary(src, [w, h], BoxWindow::centered(radius), Morphology::Dilate)
}
