//! Oriented full-source UVs. The ordered V2 [5] draws sit between the
//! previous face batches and the independent 3D/body inverse mapping.
#[derive(Debug, Clone)]
pub struct FaceSurgeryPlan {
    pub source_size: [u32; 2],
    pub revision: u64,
    /// Interleaved normalized RG, on the same floor(source/4) lattice.
    pub before: Option<Vec<f32>>,
    pub meshes: Vec<FaceSurgeryMesh>,
    pub after: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct FaceSurgeryMesh {
    pub face_index: usize,
    pub source: Vec<[f32; 2]>,
    pub destination: Vec<[f32; 2]>,
    pub indices: Vec<u16>,
}

impl FaceSurgeryPlan {
    pub fn field_size(&self) -> [u32; 2] {
        self.source_size.map(|n| n / 4)
    }

    pub fn validate(&self) -> Result<(), String> {
        let [w, h] = self.field_size();
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > (isize::MAX as u64 / 16) {
            return Err(format!("invalid face surgery lattice {w}x{h}"));
        }
        let len = w as usize * h as usize * 2;
        for field in [&self.before, &self.after].into_iter().flatten() {
            if field.len() != len || !field.iter().all(|v| v.is_finite()) {
                return Err("invalid face surgery displacement layer".into());
            }
        }
        for m in &self.meshes {
            let n = m.source.len();
            if n != m.destination.len()
                || m.indices.is_empty()
                || m.indices.len() % 3 != 0
                || m.indices.iter().any(|&i| i as usize >= n)
                || !m
                    .source
                    .iter()
                    .chain(&m.destination)
                    .flatten()
                    .all(|v| v.is_finite())
            {
                return Err(format!("invalid mesh for face {}", m.face_index));
            }
            for tri in m.indices.chunks_exact(3) {
                let area = |points: &[[f32; 2]]| {
                    let [a, b, c] = [0, 1, 2].map(|i| points[tri[i] as usize]);
                    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                };
                let sign = area(&m.source) * area(&m.destination);
                if !sign.is_finite() || sign <= 0.0 {
                    return Err(format!("face {} folded triangle {tri:?}", m.face_index));
                }
            }
        }
        Ok(())
    }

    /// Audit the actual normalized texture, never attenuate it. The determinant
    /// is affine within a bilinear cell; at clamped borders one derivative is zero.
    pub fn validate_field(&self, rgba: &[f32]) -> Result<(), String> {
        let [w, h] = self.field_size().map(|n| n as usize);
        if w == 0
            || h == 0
            || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(rgba.len())
            || !rgba.iter().all(|v| v.is_finite())
        {
            return Err("invalid RGBA32F face surgery field".into());
        }
        let diff = |a: usize, b: usize, k: f32| {
            [
                (rgba[b * 4] - rgba[a * 4]) * k,
                (rgba[b * 4 + 1] - rgba[a * 4 + 1]) * k,
            ]
        };
        let det = |dx: [f32; 2], dy: [f32; 2]| (1.0 + dx[0]) * (1.0 + dy[1]) - dx[1] * dy[0];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let check = |d: f32, minimum: f32| {
                    if !d.is_finite() || d < minimum {
                        Err(format!(
                            "face surgery revision {} det J={d} at ({x},{y}), minimum {minimum}",
                            self.revision
                        ))
                    } else {
                        Ok(())
                    }
                };
                if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                    check(
                        det(
                            diff(i - 1, i + 1, w as f32 * 0.5),
                            diff(i - w, i + w, h as f32 * 0.5),
                        ),
                        0.30,
                    )?;
                }
                if x + 1 < w && (y == 0 || y + 1 == h) {
                    check(1.0 + diff(i, i + 1, w as f32)[0], 0.20)?;
                }
                if y + 1 < h && (x == 0 || x + 1 == w) {
                    check(1.0 + diff(i, i + w, h as f32)[1], 0.20)?;
                }
                if x + 1 < w && y + 1 < h {
                    let dx = diff(i, i + 1, w as f32);
                    let dy = diff(i, i + w, h as f32);
                    let ex = diff(i + w, i + w + 1, w as f32);
                    let ey = diff(i + 1, i + w + 1, h as f32);
                    for d in [det(dx, dy), det(dx, ey), det(ex, dy), det(ex, ey)] {
                        check(d, 0.20)?;
                    }
                }
            }
        }
        Ok(())
    }
}
