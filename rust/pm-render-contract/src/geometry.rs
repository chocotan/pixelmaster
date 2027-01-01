//! S1 lens coordinates are full-source pixel boundaries, before the dense backmap.

mod affine;
pub use affine::{Affine2x3, Similarity2D};
mod face_surgery;
pub use face_surgery::{FaceSurgeryMesh, FaceSurgeryPlan};
mod subject_regions;
pub use subject_regions::{SubjectRegions, SubjectSampling};
mod gingiva;
pub use gingiva::{GingivaFace, GingivaPlan, OralMask, UpperLipField};

/// Reconstruction for an already composed inverse warp. No slider amplitudes
/// cross this boundary. A subject edit can reveal the stationary background.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WarpSampling {
    #[default]
    WholeImage,
    Subject,
}

/// Borrowed, interleaved inverse displacements in full-source pixels.
#[derive(Clone, Copy, Debug)]
pub struct WarpFieldView<'a> {
    pub size: [u32; 2],
    pub xy: &'a [f32],
    pub sampling: WarpSampling,
}

/// Shared S1 lens distortion and keystone perspective constants.
pub mod lens_constants {
    pub const PERSPECTIVE_GAIN: f32 = 0.35;
    pub const DISTORTION_GAIN: f32 = 0.35;
    pub const BARREL_SCALE_GAIN: f32 = 0.25;
    pub const PERSP_DENOM_MIN: f32 = 0.20;
    pub const IDENTITY_EPS: f32 = 1e-4;
    pub const INVERSE_BISECTION_ITERS: usize = 48;
    pub const BISECTION_CONVERGE_EPS: f64 = 1e-12;

    pub const PERSPECTIVE_GAIN_F64: f64 = 0.35;
    pub const DISTORTION_GAIN_F64: f64 = 0.35;
    pub const BARREL_SCALE_GAIN_F64: f64 = 0.25;
    pub const PERSP_DENOM_MIN_F64: f64 = 0.20;
}

/// Map output-screen `(keystone_v, keystone_h)` into unrotated full-source `(kv_src, kh_src)`
/// matching the discrete 90-degree rotation and flip encoded by `crop_affine`.
/// Identity / unrotated unflipped crops return `(kv, kh)` unchanged.
pub fn orient_keystone_from_affine(
    kv: f32,
    kh: f32,
    affine: [f32; 6],
    full_size: [f32; 2],
) -> (f32, f32) {
    let w = full_size[0].max(1.0);
    let h = full_size[1].max(1.0);
    let ax = affine[0] / w;
    let bx = affine[1] / w;
    let dy = affine[3] / h;
    let ey = affine[4] / h;
    if ax.abs() >= dy.abs() {
        let sx = if ax < 0.0 { -1.0 } else { 1.0 };
        let sy = if ey < 0.0 { -1.0 } else { 1.0 };
        (kv * sy, kh * sx)
    } else {
        let sx_v = if bx < 0.0 { -1.0 } else { 1.0 };
        let sy_u = if dy < 0.0 { -1.0 } else { 1.0 };
        (kh * sy_u, kv * sx_v)
    }
}

/// Coefficients are normalized distortion and vertical/horizontal perspective (±0.35).
/// Positive distortion uses a division model: its radial derivative is
/// (1 - a*r²)/(1 + a*r²)² >= 0.3/1.7², including the full signed slider domain.
pub fn lens_backmap(p: [f32; 2], size: [f32; 2], coefficients: [f32; 3]) -> [f32; 2] {
    let [kd, kv, kh] = coefficients;
    if coefficients.iter().all(|v| v.abs() <= lens_constants::IDENTITY_EPS) { return p; }
    let n = [p[0] / size[0] * 2.0 - 1.0, p[1] / size[1] * 2.0 - 1.0];
    let denominator = (1.0 - kv*n[1] - kh*n[0]).max(lens_constants::PERSP_DENOM_MIN);
    let scale = 1.0 / (1.0 + lens_constants::PERSPECTIVE_GAIN*(kv.abs() + kh.abs()));
    let pk = n.map(|v| v*scale/denominator);
    let aspect = size[0] / size[1];
    let a = [pk[0]*aspect.max(1.0), pk[1]*(1.0/aspect).max(1.0)];
    let normalizer = ((1.0 + (aspect*aspect).max(1.0/(aspect*aspect)))*0.5).max(1.0);
    let r2 = ((a[0]*a[0] + a[1]*a[1])/normalizer).clamp(0.0, 2.0);
    let radius = (1.0 + lens_constants::DISTORTION_GAIN*(-kd).max(0.0)*r2)
        / ((1.0 + lens_constants::DISTORTION_GAIN*kd.max(0.0)*r2)*(1.0 + lens_constants::BARREL_SCALE_GAIN*(-kd).max(0.0)));
    // Sampling and feathering handle outside-source points; coordinate saturation loses the inverse.
    [(pk[0]*radius + 1.0)*0.5*size[0], (pk[1]*radius + 1.0)*0.5*size[1]]
}

/// Inverse of `lens_backmap`, including the perspective denominator's linear extension.
/// The radial map is strictly increasing, so every finite source point has one preimage.
pub fn lens_inverse_backmap(p: [f64; 2], size: [f32; 2], coefficients: [f32; 3]) -> [f64; 2] {
    if coefficients.iter().all(|v| v.abs() <= lens_constants::IDENTITY_EPS) { return p; }
    let [kd, kv, kh] = coefficients.map(f64::from);
    let q = [p[0]/size[0] as f64*2.0 - 1.0, p[1]/size[1] as f64*2.0 - 1.0];
    let aspect = (size[0]/size[1]) as f64;
    let normalizer = ((1.0 + (aspect*aspect).max(1.0/(aspect*aspect)))*0.5).max(1.0);
    let radius = ((q[0]*aspect.max(1.0)).powi(2)
        + (q[1]*(1.0/aspect).max(1.0)).powi(2)).sqrt()/normalizer.sqrt();
    let dist_scale = 1.0/(1.0 + lens_constants::BARREL_SCALE_GAIN_F64*(-kd).max(0.0));
    let radial = |r: f64| {
        let r2 = (r*r).min(2.0);
        r*(1.0 + lens_constants::DISTORTION_GAIN_F64*(-kd).max(0.0)*r2)/(1.0 + lens_constants::DISTORTION_GAIN_F64*kd.max(0.0)*r2)*dist_scale
    };
    let (mut lo, mut hi) = (0.0, radius*(1.0 + (2.0 * lens_constants::DISTORTION_GAIN_F64)*kd.max(0.0))/dist_scale);
    for _ in 0..lens_constants::INVERSE_BISECTION_ITERS {
        let mid = (lo + hi)*0.5;
        if radial(mid) < radius { lo = mid; } else { hi = mid; }
    }
    let factor = if radius > lens_constants::BISECTION_CONVERGE_EPS { (lo + hi)*0.5/radius } else { 1.0 };
    let pk = q.map(|v| v*factor);
    let scale = 1.0/(1.0 + lens_constants::PERSPECTIVE_GAIN_F64*(kv.abs() + kh.abs()));
    let denominator = scale + kv*pk[1] + kh*pk[0];
    let n = if denominator > 0.0 && scale/denominator >= lens_constants::PERSP_DENOM_MIN_F64 {
        pk.map(|v| v/denominator)
    } else {
        pk.map(|v| v*lens_constants::PERSP_DENOM_MIN_F64/scale)
    };
    [(n[0] + 1.0)*0.5*size[0] as f64, (n[1] + 1.0)*0.5*size[1] as f64]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_radial_derivative_is_positive_over_every_signed_strength_and_radius() {
        for signed in -100..=100 {
            let kd = signed as f64/100.0;
            let mut previous = -1.0;
            for i in 0..=4096 {
                let r = i as f64/1024.0;
                let r2 = (r*r).min(2.0);
                let scale = (1.0 + 0.35*(-kd).max(0.0)*r2)
                    / ((1.0 + 0.35*kd.max(0.0)*r2)*(1.0 + 0.25*(-kd).max(0.0)));
                let mapped = r*scale;
                assert!(mapped > previous, "strength={signed}, radius={r}");
                if i > 0 {
                    assert!((mapped-previous)*1024.0 >= 0.3/1.7f64.powi(2) - 1e-10);
                }
                previous = mapped;
            }
        }
    }

    #[test]
    fn lens_full_signed_domain_boundaries_and_perspective_roundtrip_without_fold() {
        let sizes = [[514.0,770.0], [770.0,514.0], [8192.0,12207.0],
            [12207.0,8192.0], [16384.0,1.0], [1.0,16384.0], [4096.0,4096.0]];
        let mut max_error = 0.0f64;
        for size in sizes {
            for signed in -100..=100 {
                for vertical in [-0.35,0.0,0.35] {
                    for horizontal in [-0.35,0.0,0.35] {
                        let coefficients = [signed as f32/100.0, vertical, horizontal];
                        for y in 0..=8 {
                            for x in 0..=8 {
                                let p = [size[0]*x as f32/8.0, size[1]*y as f32/8.0];
                                let source = lens_backmap(p, size, coefficients);
                                assert!(source.iter().all(|v| v.is_finite()));
                                let back = lens_inverse_backmap(source.map(f64::from), size, coefficients);
                                let error = (back[0]-p[0] as f64).abs().max((back[1]-p[1] as f64).abs());
                                max_error = max_error.max(error);
                                assert!(error < 0.02, "size={size:?} coefficients={coefficients:?} p={p:?} back={back:?} error={error}");
                            }
                        }
                    }
                }
            }
        }
        eprintln!("lens full signed/perspective boundary roundtrip maximum source-pixel error: {max_error}");
    }

    #[test]
    fn lens_positive_endpoint_has_no_corner_return_and_negative_shape_is_preserved() {
        let size = [514.0,770.0];
        let p = lens_backmap(size, size, [1.0,0.0,0.0]);
        let expected = size.map(|v| (1.0 + 1.0/1.7)*0.5*v);
        for i in 0..2 { assert!((p[i]-expected[i]).abs() < 0.0001); }
        let negative = lens_backmap(size, size, [-1.0,0.0,0.0]);
        for i in 0..2 { assert!((negative[i] - size[i]*1.18).abs() < 0.0001); }
        assert_eq!(lens_backmap([0.0,770.0], size, [0.0;3]), [0.0,770.0]);
        // Strong mixed perspective reaches outside the source without losing distinct points.
        let a = lens_backmap(size, size, [-1.0,0.35,0.35]);
        let b = lens_backmap([size[0]*1.01,size[1]*1.01], size, [-1.0,0.35,0.35]);
        assert!(a[0] > size[0]*1.5 && a[1] > size[1]*1.5);
        assert!(b[0] > a[0] && b[1] > a[1]);
    }
}
