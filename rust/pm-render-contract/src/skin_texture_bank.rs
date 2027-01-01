//! Immutable R8 (non-colour) skin material inputs. Only the global K uses full source UV.
use std::sync::Arc;

/// Side length in texels of each face-local highlight detection plane.
pub const SKIN_HIGHLIGHT_EDGE: u32 = 1000;

#[derive(Clone, Debug)]
pub struct SkinPlane {
    pub size: [u32; 2],
    pub data: Arc<[u8]>,
}

#[derive(Clone, Debug)]
pub struct SkinTextureFace {
    /// Zero-based source face index, independent of semantic slot order.
    pub face_id: u64,
    /// Normalized source x, y, width and height. All face planes use this ROI's UV.
    pub rect: [f32; 4],
    pub ratio: f32,
    /// Pitch, yaw, roll in radians.
    pub pose: [f32; 3],
    pub mesh_variant: u32,
    pub grid: Option<SkinPlane>,
    pub parsing: Option<SkinPlane>,
    /// 255 permits the material; 0 forbids any change.
    pub protection: SkinPlane,
    pub mask: Option<SkinPlane>,
    /// Gloss A, gloss B, matte and surface, in that order.
    pub highlights: [Option<SkinPlane>; 4],
}

#[derive(Clone, Debug)]
pub struct SkinTextureBank {
    pub revision: u64,
    pub full_extent: [u32; 2],
    pub faces: Vec<SkinTextureFace>,
    pub global_grid: Option<SkinPlane>,
}

impl SkinTextureBank {
    fn planes(&self) -> impl Iterator<Item = &SkinPlane> {
        self.global_grid
            .iter()
            .chain(self.faces.iter().flat_map(|f| {
                std::iter::once(&f.protection)
                    .chain(&f.grid)
                    .chain(&f.parsing)
                    .chain(&f.mask)
                    .chain(f.highlights.iter().flatten())
            }))
    }

    pub fn bytes(&self) -> u64 {
        self.planes()
            .fold(0, |n, p| n.saturating_add(p.data.len() as u64))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.revision == 0 || self.full_extent.contains(&0) {
            return Err("invalid skin texture revision or source extent".into());
        }
        let mut seen = [false; crate::semantics::PERSON_SLOTS];
        for f in &self.faces {
            if f.face_id >= seen.len() as u64
                || std::mem::replace(&mut seen[f.face_id as usize], true)
            {
                return Err(format!(
                    "invalid or duplicate skin texture face {}",
                    f.face_id
                ));
            }
            let [x, y, w, h] = f.rect;
            if !f.rect.iter().all(|v| v.is_finite())
                || x < 0.
                || y < 0.
                || w <= 0.
                || h <= 0.
                || x + w > 1.
                || y + h > 1.
                || x + w <= x
                || y + h <= y
                || !(f.ratio > 0. && f.ratio <= 1.)
                || !f.pose.iter().all(|v| v.is_finite())
                || !matches!(f.mesh_variant, 0 | 2 | 3)
            {
                return Err(format!(
                    "invalid skin texture geometry for face {}",
                    f.face_id
                ));
            }
            if f.highlights
                .iter()
                .flatten()
                .any(|p| p.size != [SKIN_HIGHLIGHT_EDGE; 2])
            {
                return Err(format!("invalid highlight extent for face {}", f.face_id));
            }
        }
        for p in self.planes() {
            let [w, h] = p.size;
            if w == 0 || h == 0 || (w as usize).checked_mul(h as usize) != Some(p.data.len()) {
                return Err(format!(
                    "invalid skin texture plane {w}x{h}: {} bytes",
                    p.data.len()
                ));
            }
        }
        Ok(())
    }
}
