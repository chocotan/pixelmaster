/// A forward affine map with two rows [x, y, offset]. Both points are in
/// the caller's coordinate space. Pixel-center offsets are never implicit.
#[derive(Clone, Copy, Debug)]
pub struct Affine2x3 {
    pub m: [[f64; 3]; 2],
}

impl Affine2x3 {
    #[inline]
    pub fn from_coefficients([a, b, tx, c, d, ty]: [f64; 6]) -> Self {
        Self { m: [[a, b, tx], [c, d, ty]] }
    }

    #[inline]
    pub fn coefficients(self) -> [f64; 6] {
        let [[a, b, tx], [c, d, ty]] = self.m;
        [a, b, tx, c, d, ty]
    }

    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        let [[a, b, tx], [c, d, ty]] = self.m;
        [a * x + b * y + tx, c * x + d * y + ty]
    }

    /// Keep both products and the translation in f64 until the final cast.
    #[inline]
    pub fn apply_f32(self, [x, y]: [f32; 2]) -> [f32; 2] {
        self.apply(f64::from(x), f64::from(y)).map(|v| v as f32)
    }

    /// Composition order is self(rhs(point)).
    pub fn compose(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        Self {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    /// The consumer specifies which determinant magnitudes it accepts.
    /// This preserves both strict and inclusive thresholds at the cutoff.
    pub fn inverse_if(&self, accepts_magnitude: impl FnOnce(f64) -> bool) -> Option<Self> {
        let [[a, b, tx], [c, d, ty]] = self.m;
        let det = a * d - b * c;
        if !det.is_finite() || det == 0.0 || !accepts_magnitude(det.abs()) {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Some(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }
}

/// A similarity transform with an optional reflection of the input y axis.
/// y_sign is +1 for preserved handedness or -1 for reflection. Both
/// the source and target coordinates are in the caller's chosen units.
#[derive(Clone, Copy, Debug)]
pub struct Similarity2D {
    pub a: f64,
    pub b: f64,
    pub y_sign: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity2D {
    pub fn from_centers(
        [a, b]: [f64; 2],
        y_sign: f64,
        [sx, sy]: [f64; 2],
        [dx, dy]: [f64; 2],
    ) -> Self {
        Self {
            a,
            b,
            y_sign,
            tx: dx - a * sx + b * y_sign * sy,
            ty: dy - b * sx - a * y_sign * sy,
        }
    }

    #[inline]
    pub fn scale_squared(self) -> f64 {
        self.a * self.a + self.b * self.b
    }

    #[inline]
    pub fn project(self, x: f64, y: f64) -> [f64; 2] {
        let y = self.y_sign * y;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    /// Landmark projection folds the reflection into the coefficients
    /// before multiplying the coordinates, preserving the original order.
    #[inline]
    pub fn project_landmark(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            (self.a * f64::from(x) - self.b * self.y_sign * f64::from(y) + self.tx) as f32,
            (self.b * f64::from(x) + self.a * self.y_sign * f64::from(y) + self.ty) as f32,
        ]
    }

    pub fn as_affine(self) -> Affine2x3 {
        Affine2x3 {
            m: [
                [self.a, -self.b * self.y_sign, self.tx],
                [self.b, self.a * self.y_sign, self.ty],
            ],
        }
    }

    /// The caller validates fitted scale before sampling. Use division
    /// directly so a reciprocal roundoff cannot shift a subsequent crop.
    #[inline]
    pub fn inverse(self) -> Self {
        let det = self.scale_squared();
        let (a, b) = (self.a / det, -self.y_sign * self.b / det);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }
}
