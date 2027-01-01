//! Discrete crop orientation between the upright image used by a model and
//! the display canvas. Lens, straightening, crops and warps are already baked
//! into both coordinate systems. All sizes passed here are canvas sizes.

/// The eight symmetries of a rectangle, represented as an axis swap followed
/// by reflections in output space. Inverting the mapping reverses these steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Orientation {
    transpose: bool,
    reverse_x: bool,
    reverse_y: bool,
}

impl Orientation {
    /// Accepts the validated crop's clockwise quarter turns and output flips.
    pub const fn new((turns, flip_h, flip_v): (u8, bool, bool)) -> Self {
        debug_assert!(turns < 4);
        Self {
            transpose: turns % 2 == 1,
            reverse_x: flip_h ^ matches!(turns, 1 | 2),
            reverse_y: flip_v ^ matches!(turns, 2 | 3),
        }
    }

    /// Swap dimensions or coordinate components, without reflecting them.
    #[inline]
    pub fn axes<T>(self, x: T, y: T) -> (T, T) {
        if self.transpose {
            (y, x)
        } else {
            (x, y)
        }
    }

    pub const fn reversed_axes(self) -> [bool; 2] {
        [self.reverse_x, self.reverse_y]
    }

    pub const fn mirrored(self) -> bool {
        self.transpose ^ self.reverse_x ^ self.reverse_y
    }

    /// Rotate and reflect a displacement without translating it as a position.
    #[inline]
    pub fn canvas_vector<T: std::ops::Neg<Output = T>>(self, x: T, y: T) -> (T, T) {
        let (x, y) = self.axes(x, y);
        (
            if self.reverse_x { -x } else { x },
            if self.reverse_y { -y } else { y },
        )
    }

    /// Map upright normalized coordinates to normalized canvas coordinates.
    #[inline]
    pub fn canvas_uv(self, u: f64, v: f64) -> (f64, f64) {
        let (x, y) = self.axes(u, v);
        (
            if self.reverse_x { 1.0 - x } else { x },
            if self.reverse_y { 1.0 - y } else { y },
        )
    }

    /// Map a normalized canvas landmark to an upright pixel center. Retain
    /// f32 arithmetic, including the subtraction after scaling.
    #[inline]
    pub fn upright_pixel_center(self, (w, h): (u32, u32), (u, v): (f32, f32)) -> [f32; 2] {
        let x = if self.reverse_x { 1.0 - u } else { u };
        let y = if self.reverse_y { 1.0 - v } else { v };
        let (x, y) = self.axes(x * w as f32, y * h as f32);
        [x - 0.5, y - 0.5]
    }

    #[inline]
    fn reflect_pixel(self, (w, h): (usize, usize), x: usize, y: usize) -> (usize, usize) {
        debug_assert!(x < w && y < h);
        (
            if self.reverse_x { w - 1 - x } else { x },
            if self.reverse_y { h - 1 - y } else { y },
        )
    }

    /// Upright pixel to canvas pixel.
    #[inline]
    pub fn canvas_pixel(self, size: (usize, usize), x: usize, y: usize) -> (usize, usize) {
        let (x, y) = self.axes(x, y);
        self.reflect_pixel(size, x, y)
    }

    /// Upright pixel to row-major canvas index.
    #[inline]
    pub fn canvas_index(self, size: (usize, usize), x: usize, y: usize) -> usize {
        let (x, y) = self.canvas_pixel(size, x, y);
        y * size.0 + x
    }

    /// Canvas pixel to row-major upright index.
    #[inline]
    pub fn upright_index(self, size: (usize, usize), x: usize, y: usize) -> usize {
        let (x, y) = self.reflect_pixel(size, x, y);
        let (u, v) = self.axes(x, y);
        v * self.axes(size.0, size.1).0 + u
    }

    /// Map half-open upright edges to half-open canvas edges. Reflect edges
    /// around the full extent, so empty and right/bottom-aligned boxes work.
    pub fn canvas_rect(self, (w, h): (usize, usize), [l, t, r, b]: [usize; 4]) -> [usize; 4] {
        let (l, t) = self.axes(l, t);
        let (r, b) = self.axes(r, b);
        debug_assert!(l <= r && r <= w && t <= b && b <= h);
        let (l, r) = if self.reverse_x {
            (w - r, w - l)
        } else {
            (l, r)
        };
        let (t, b) = if self.reverse_y {
            (h - b, h - t)
        } else {
            (t, b)
        };
        [l, t, r, b]
    }
}
