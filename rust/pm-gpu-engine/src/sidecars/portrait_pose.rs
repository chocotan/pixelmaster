//! Native portrait_host_stats.h pose producer, from the original dense or sparse semantic bank.
use crate::{aux::local_controls::MaskMetadata, passes::beauty_makeup::FacePose};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{Bank, LocalToneSemantic, PERSON_SLOTS};
#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
    w: f32,
}
fn centroid(points: &[Point]) -> (f32, f32, f64) {
    let mut sums = [0f64; 3];
    for p in points {
        sums[0] += f64::from(p.x) * f64::from(p.w);
        sums[1] += f64::from(p.y) * f64::from(p.w);
        sums[2] += f64::from(p.w);
    }
    (
        (sums[0] / sums[2]) as f32,
        (sums[1] / sums[2]) as f32,
        sums[2],
    )
}
pub(super) fn measure(
    metadata: MaskMetadata,
    bank: &[u8],
    full: [u32; 2],
) -> Result<[FacePose; PERSON_SLOTS]> {
    ensure!(metadata.is_semantic(), "portrait pose requires original semantics");
    metadata.validate_bytes(bank)?;
    let width = metadata.width as usize;
    let bank = Bank::new(bank, width, metadata.height as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid portrait semantic bank"))?;
    let step = (metadata.width.max(metadata.height) / 512).max(1) as usize;
    Ok(std::array::from_fn(|pid| {
        if pid >= bank.slots() {
            return FacePose::default();
        }
        let [x0, y0, x1, y1] = bank.rect(pid);
        let mut eyes = Vec::new();
        let mut fallback = Vec::new();
        let mut mouth = Vec::new();
        let mut mouth_fallback = Vec::new();
        // Keep the original full-image sample lattice when cropping sparse slots.
        for y in (y0.div_ceil(step) * step..y1).step_by(step) {
            let py = (y as f32 + 0.5) / metadata.height as f32 * full[1] as f32;
            for x in (x0.div_ceil(step) * step..x1).step_by(step) {
                let px = (x as f32 + 0.5) / metadata.width as f32 * full[0] as f32;
                let px_slice = bank.slot(y * width + x, pid);
                let ch = |sem: LocalToneSemantic| px_slice[sem.as_usize()];
                let point = |w| Point {
                    x: px,
                    y: py,
                    w: f32::from(w),
                };
                let eye_w = ch(LocalToneSemantic::Eyes);
                let eye_fb = ch(LocalToneSemantic::EyeWhite).max(ch(LocalToneSemantic::Iris));
                if eye_w > 32 {
                    eyes.push(point(eye_w));
                } else if eye_fb > 32 {
                    fallback.push(point(eye_fb));
                }
                let lips_w = ch(LocalToneSemantic::Lips);
                if lips_w > 32 {
                    mouth.push(point(lips_w));
                }
                let mouth_w = ch(LocalToneSemantic::Mouth);
                if mouth_w > 32 {
                    mouth_fallback.push(point(mouth_w));
                }
            }
        }
        if eyes.len() < 4 && fallback.len() >= 4 {
            eyes = fallback;
        }
        let mut m = centroid(&mouth);
        let fb = centroid(&mouth_fallback);
        if m.2 < 100. && fb.2 >= 100. {
            m = fb;
        }
        if eyes.len() < 4 || m.2 < 100. {
            return FacePose::default();
        }
        let (ex, ey, ew) = centroid(&eyes);
        if ew < 100. {
            return FacePose::default();
        }
        let (dx, dy) = (m.0 - ex, m.1 - ey);
        let distance = dx.hypot(dy);
        if distance < 8. {
            return FacePose::default();
        }
        let (rx, ry) = (dy / distance, -dx / distance);
        let project = |p: &Point| (p.x - ex) * rx + (p.y - ey) * ry;
        let lo = eyes.iter().map(project).fold(1e30f32, f32::min);
        let hi = eyes.iter().map(project).fold(-1e30f32, f32::max);
        if hi - lo < 0.30 * distance {
            return FacePose::default();
        }
        let (mut left, mut right) = (lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo));
        for _ in 0..6 {
            let mut sums = [[0f64; 2]; 2];
            for p in &eyes {
                let u = project(p);
                let side = usize::from((u - left).abs() > (u - right).abs());
                sums[side][0] += f64::from(u) * f64::from(p.w);
                sums[side][1] += f64::from(p.w);
            }
            if sums[0][1] > 0. {
                left = (sums[0][0] / sums[0][1]) as f32;
            }
            if sums[1][1] > 0. {
                right = (sums[1][0] / sums[1][1]) as f32;
            }
            if left > right {
                std::mem::swap(&mut left, &mut right);
            }
        }
        let (lp, rp): (Vec<_>, Vec<_>) = eyes
            .into_iter()
            .partition(|p| (project(p) - left).abs() <= (project(p) - right).abs());
        let (lx, ly, lw) = centroid(&lp);
        let (rx, ry, rw) = centroid(&rp);
        if lw < 30. || rw < 30. {
            return FacePose::default();
        }
        let (drx, dry, dmx, dmy) = (rx - lx, ry - ly, m.0 - lx, m.1 - ly);
        let ipd = drx.hypot(dry);
        let em = (m.0 - 0.5 * (lx + rx)).hypot(m.1 - 0.5 * (ly + ry));
        let det = drx * dmy - dry * dmx;
        if ipd < 0.30 * em || ipd > 2.2 * em || det <= 0.15 * ipd * em {
            return FacePose::default();
        }
        let inv = 1. / det;
        let (srx, sry, smx, smy) = (
            656.34 - 358.03,
            542.63 - 549.96,
            509.72 - 358.03,
            853.45 - 549.96,
        );
        let b00 = (dmy * srx - dry * smx) * inv;
        let b01 = (-dmx * srx + drx * smx) * inv;
        let b02 = 358.03 - b00 * lx - b01 * ly;
        let b10 = (dmy * sry - dry * smy) * inv;
        let b11 = (-dmx * sry + drx * smy) * inv;
        let b12 = 549.96 - b10 * lx - b11 * ly;
        let matrix = [
            [b00 * full[0] as f32, b01 * full[1] as f32, b02],
            [b10 * full[0] as f32, b11 * full[1] as f32, b12],
        ];
        if !matrix.iter().flatten().all(|v| v.is_finite()) {
            return FacePose::default();
        }
        FacePose {
            source_to_template: matrix,
            valid: true,
        }
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_features_are_invalid_and_source_scale_is_preserved() {
        let metadata = MaskMetadata {
            width: 64,
            height: 64,
            channels: 68,
        };
        let mut bank = vec![0; 64 * 64 * 68];
        assert!(measure(metadata, &bank, [640, 640])
            .unwrap()
            .iter()
            .all(|p| !p.valid));
        for y in 18..22 {
            for x in (16..20).chain(44..48) {
                bank[(y * 64 + x) * 68 + 7] = 255;
            }
        }
        for y in 44..48 {
            for x in 28..36 {
                bank[(y * 64 + x) * 68 + 8] = 255;
            }
        }
        let a = measure(metadata, &bank, [640, 640]).unwrap()[0];
        let b = measure(metadata, &bank, [1280, 1280]).unwrap()[0];
        assert!(a.valid && b.valid);
        assert_eq!(a.source_to_template, b.source_to_template);
        assert!(measure(metadata, &bank[..10], [640, 640]).is_err());
    }
}
