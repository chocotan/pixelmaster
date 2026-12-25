//! Shared host curve preparation. No backend/GPU types enter this module.
use anyhow::{ensure, Result};
pub(crate) type Channels = [Vec<(f32, f32)>; 4];

#[derive(Clone, Debug)]
pub(crate) struct CurveBank {
    pub channels: Channels,
}
impl Default for CurveBank {
    fn default() -> Self {
        Self {
            channels: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
        }
    }
}
impl CurveBank {
    pub fn replace(&mut self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        validate_curve_points(channel, points)?;
        self.channels[channel as usize] = normalized_curve_points(points);
        Ok(())
    }
    pub fn sample_major(&self, samples: usize) -> Vec<[f32; 4]> {
        curve_lut(&self.channels, samples)
            .chunks_exact(4)
            .map(|row| row.try_into().unwrap())
            .collect()
    }
}

pub(crate) fn validate_curve_points(channel: u8, points: &[(f32, f32)]) -> Result<()> {
    ensure!(channel < 4, "curve channel must be 0..3");
    ensure!(
        points.iter().all(|(x, y)| x.is_finite() && y.is_finite()),
        "curve points must be finite"
    );
    Ok(())
}

pub(crate) fn normalized_curve_points(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut deduped: Vec<(f32, f32)> = Vec::with_capacity(pts.len());
    for pt in pts {
        if let Some(last) = deduped.last_mut() {
            if (pt.0 - last.0).abs() < 1e-7 {
                *last = pt;
                continue;
            }
        }
        deduped.push(pt);
    }
    if deduped.len() < 2 {
        vec![(0.0, 0.0), (1.0, 1.0)]
    } else {
        deduped
    }
}

pub(crate) fn curve_lut(channels: &Channels, samples: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(samples * 4);
    for sample in 0..samples {
        let x = sample as f32 / (samples.saturating_sub(1).max(1)) as f32;
        for points in channels {
            values.push(natural_cubic_eval(points, x).clamp(0.0, 1.0));
        }
    }
    values
}

/// Monotone cubic Hermite (Fritsch-Carlson), preserving the original Halide host
/// evaluation order. The Qt curve editor uses the same construction.
pub(crate) fn natural_cubic_eval(points: &[(f32, f32)], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    if points.len() == 1 {
        return points[0].1;
    }
    let n = points.len();
    let x = x.clamp(points[0].0, points[n - 1].0);
    let mut d = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let h = (points[k + 1].0 - points[k].0).max(1e-6);
        d.push((points[k + 1].1 - points[k].1) / h);
    }
    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for k in 1..n - 1 {
        m[k] = if d[k - 1] * d[k] <= 0.0 {
            0.0
        } else {
            (d[k - 1] + d[k]) * 0.5
        };
    }
    for k in 0..n - 1 {
        if d[k].abs() > 1e-12 {
            let a = m[k] / d[k];
            let b = m[k + 1] / d[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let scale = 3.0 / s.sqrt();
                m[k] = scale * a * d[k];
                m[k + 1] = scale * b * d[k];
            }
        }
    }
    let mut i = 0;
    while i + 1 < n && !(points[i].0 <= x && x <= points[i + 1].0) {
        i += 1;
    }
    let (x0, y0) = points[i];
    let (x1, y1) = points[(i + 1).min(n - 1)];
    let h = (x1 - x0).max(1e-6);
    let t = ((x - x0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * m[i]
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * m[i + 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn monotone_curve_layout_sort_reset_and_rejection_are_shared() {
        let mut bank = CurveBank::default();
        bank.replace(0, &[(1.0, 1.0), (0.4, 0.7), (0.0, 0.0)])
            .unwrap();
        let lut = bank.sample_major(256);
        assert_eq!(lut[0], [0.0; 4]);
        assert_eq!(lut[255], [1.0; 4]);
        assert!(lut.windows(2).all(|r| r[0][0] <= r[1][0]));
        assert!(lut[102][0] > 0.69 && lut[102][0] < 0.71);
        assert!((lut[102][1] - 102.0 / 255.0).abs() < 1e-7);
        let old = bank.channels.clone();
        assert!(bank.replace(4, &[]).is_err());
        assert!(bank.replace(0, &[(f32::NAN, 0.0)]).is_err());
        assert_eq!(bank.channels, old);
        bank.replace(0, &[(0.5, 0.5)]).unwrap();
        assert_eq!(bank.channels[0], vec![(0.0, 0.0), (1.0, 1.0)]);
        assert_eq!(
            bank.sample_major(256),
            CurveBank::default().sample_major(256)
        );
    }
}
