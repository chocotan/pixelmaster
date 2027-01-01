//! Squared Euclidean distance in mask pixels. The two axes are separable.

/// Scratch for one worker's lower envelope of parabolas. Reuse across lines.
pub struct DistanceLine {
    sites: Vec<usize>,
    breaks: Vec<f32>,
}

impl DistanceLine {
    pub fn new(max_len: usize) -> Self {
        Self {
            sites: vec![0; max_len],
            breaks: vec![0.0; max_len + 1],
        }
    }

    /// Compute min_i(costs[i] + (x - i)²). Costs are finite and nonnegative.
    pub fn transform(&mut self, costs: &[f32], out: &mut [f32]) {
        self.envelope(costs, out, f32::INFINITY);
    }

    fn envelope(&mut self, costs: &[f32], out: &mut [f32], empty_sq: f32) {
        let n = costs.len();
        if n == 0 {
            return;
        }
        let mut k = 0;
        self.sites[0] = 0;
        self.breaks[0] = f32::NEG_INFINITY;
        self.breaks[1] = f32::INFINITY;
        for q in 1..n {
            if costs[q] >= empty_sq {
                continue;
            }
            let x = q as f32;
            loop {
                let site = self.sites[k];
                let s = site as f32;
                let cut = ((costs[q] + x * x) - (costs[site] + s * s)) / (2.0 * (x - s));
                if cut > self.breaks[k] {
                    k += 1;
                    self.sites[k] = q;
                    self.breaks[k] = cut;
                    self.breaks[k + 1] = f32::INFINITY;
                    break;
                }
                if k == 0 {
                    self.sites[0] = q;
                    break;
                }
                k -= 1;
            }
        }
        let mut site = 0;
        for (q, value) in out[..n].iter_mut().enumerate() {
            let x = q as f32;
            while self.breaks[site + 1] < x {
                site += 1;
            }
            let offset = x - self.sites[site] as f32;
            *value = offset * offset + costs[self.sites[site]];
        }
    }
}

/// Column-first transform. An empty mask keeps `empty_sq` rather than infinity.
/// The sentinel must exceed the squared diagonal of the mask.
pub fn squared_distance_to_mask<T: Copy>(
    mask: &[T],
    [width, height]: [usize; 2],
    empty_sq: f32,
    foreground: impl Fn(T) -> bool,
) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut distances = vec![empty_sq; width * height];
    let mut line = DistanceLine::new(width.max(height));
    let mut costs = vec![empty_sq; width.max(height)];
    let mut column = vec![empty_sq; height];
    let mut any = false;
    for x in 0..width {
        let mut occupied = false;
        for y in 0..height {
            let hit = foreground(mask[y * width + x]);
            occupied |= hit;
            costs[y] = if hit { 0.0 } else { empty_sq };
        }
        if occupied {
            any = true;
            line.envelope(&costs[..height], &mut column, empty_sq);
            for y in 0..height {
                distances[y * width + x] = column[y];
            }
        }
    }
    if any {
        // The original column result for this row is no longer needed afterwards.
        for row in distances.chunks_exact_mut(width) {
            costs[..width].copy_from_slice(row);
            line.envelope(&costs[..width], row, empty_sq);
        }
    }
    distances
}
