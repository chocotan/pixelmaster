//! Lip residuals on the full source-mip preview are composited in linear light.
use super::FaceCwV6;
use pm_engine::Frame;

// S0 halves the source, repeating odd edges at each level. S1 then samples
// that mip bilinearly. Keep the grid anchored at the source edge, including
// when the crop reverses one of the axes. Outside the ROI the delta is zero.
fn mip_taps(
    source: u32,
    target: u32,
    mip: u32,
    reverse: bool,
    [lo, hi]: [u32; 2],
) -> Vec<(usize, Vec<(usize, f32)>)> {
    let step = 1 << mip;
    let size = source.div_ceil(step);
    let mut axis = Vec::new();
    for i in 0..target {
        let u = if reverse { target - 1 - i } else { i };
        let p =
            ((u as f64 + 0.5) * size as f64 / target as f64 - 0.5).clamp(0.0, (size - 1) as f64);
        let j = p.floor() as u32;
        let t = (p - p.floor()) as f32;
        let mut taps = Vec::new();
        for (k, weight) in [(j, 1.0 - t), ((j + 1).min(size - 1), t)] {
            let start = k * step;
            let end = (start + step).min(source);
            let (l, r) = if reverse {
                (source - end, source - start)
            } else {
                (start, end)
            };
            if weight == 0.0 || l >= hi || r <= lo {
                continue;
            }
            for offset in 0..step {
                let mut x = start + offset;
                if x >= source {
                    x = k;
                    for level in (0..mip).rev() {
                        x = (x * 2 + ((offset >> level) & 1)).min(source.div_ceil(1 << level) - 1);
                    }
                }
                if reverse {
                    x = source - 1 - x;
                }
                if (lo..hi).contains(&x) {
                    taps.push(((x - lo) as usize, weight / step as f32));
                }
            }
        }
        if !taps.is_empty() {
            axis.push((i as usize, taps));
        }
    }
    axis
}

pub(super) fn project_source_mip(
    face: &FaceCwV6,
    full: [u32; 2],
    frame: &mut Frame,
    reversed: [bool; 2],
) {
    let [l, t, r, b] = face.rect;
    let cols = mip_taps(full[0], frame.width, frame.mip, reversed[0], [l, r]);
    let rows = mip_taps(full[1], frame.height, frame.mip, reversed[1], [t, b]);
    let lin: [f32; 256] = std::array::from_fn(|i| pm_engine::srgb_to_linear(i as f32 / 255.0));
    for (y, ys) in rows {
        for (x, xs) in &cols {
            let mut delta = [0.0; 3];
            for &(iy, wy) in &ys {
                for &(ix, wx) in xs {
                    let i = (iy * (r - l) as usize + ix) * 3;
                    for (c, channel) in delta.iter_mut().enumerate() {
                        let src = lin[face.roi_src[i + c] as usize];
                        let dst = lin[face.out_roi[i + c] as usize];
                        *channel += (dst - src) * (wx * wy);
                    }
                }
            }
            for (c, d) in delta.into_iter().enumerate() {
                if d != 0.0 {
                    let value = &mut frame.rgba[(y * frame.width as usize + x) * 4 + c];
                    *value =
                        (pm_engine::linear_to_srgb(lin[*value as usize] + d) * 255.0).round() as u8;
                }
            }
        }
    }
}
