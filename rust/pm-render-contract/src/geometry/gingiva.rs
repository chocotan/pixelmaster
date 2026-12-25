//! Image-space RemoveGingiva (80036000). Coordinates are normalized to the entire source.
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct OralMask {
    pub size: [u32; 2],
    pub rgba: Arc<[u8]>,
    /// Full-frame UV to oral ROI UV, applied to (u, v, 1, 0).
    pub uv_rows: [[f32; 4]; 2],
}

#[derive(Debug)]
pub struct GingivaFace {
    pub source: [[f32; 2]; 90],
    pub destination: [[f32; 2]; 90],
    pub strength: f32,
    pub indices: Vec<u16>,
    pub oral: Option<OralMask>,
}

/// G0 (215) backward displacement at lattice texel centers, in full-frame pixels.
#[derive(Debug)]
pub struct UpperLipField {
    pub size: [u32; 2],
    pub xy: Vec<f32>,
}

#[derive(Debug)]
pub struct GingivaPlan {
    pub source_size: [u32; 2],
    /// G1 vertices are post-215. Oral masks remain in the original source space.
    pub upper_lip: Option<UpperLipField>,
    pub faces: Vec<GingivaFace>,
}

impl GingivaPlan {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.source_size.contains(&0) || (self.faces.is_empty() && self.upper_lip.is_none()) {
            return Err("empty RemoveGingiva draw");
        }
        if let Some(field) = &self.upper_lip {
            let [w, h] = field.size.map(u64::from);
            if w == 0
                || h == 0
                || (w * h).checked_mul(2) != Some(field.xy.len() as u64)
                || !field.xy.iter().all(|v| v.is_finite())
            {
                return Err("invalid RemoveGingiva upper lip field");
            }
        }
        for face in &self.faces {
            if !face.strength.is_finite()
                || face.strength <= 0.0
                || face.indices.is_empty()
                || face.indices.len() % 3 != 0
                || face.indices.iter().any(|&i| i >= 90)
                || !face
                    .source
                    .iter()
                    .chain(&face.destination)
                    .flatten()
                    .all(|x| x.is_finite())
            {
                return Err("invalid RemoveGingiva mesh");
            }
            if let Some(mask) = &face.oral {
                let [w, h] = mask.size.map(u64::from);
                let [a, b] = mask.uv_rows;
                if w == 0
                    || h == 0
                    || (w * h).checked_mul(4) != Some(mask.rgba.len() as u64)
                    || !mask.uv_rows.iter().flatten().all(|v| v.is_finite())
                    || a[0] * b[1] == a[1] * b[0]
                {
                    return Err("invalid RemoveGingiva oral ROI");
                }
            }
        }
        Ok(())
    }
}
