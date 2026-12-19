//! S6 eye materials. Editable controls stay independent of source-owned geometry.

use crate::semantics::PERSON_SLOTS;

pub const EYE_MATERIAL_VERSION: u32 = 1;
pub const EYELIGHT_MAX_EYES: usize = 2 * PERSON_SLOTS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeMaterialParams {
    pub version: u32,
    /// 0 = off, 1..=6 = general, 7..=12 = studio.
    pub preset: u32,
    /// Normalized master gain, applied once to the independent L/R gains.
    pub amount: f32,
    pub gains: [f32; 2],
    /// Physical degrees.
    pub rotation: f32,
    /// Horizontal and vertical controls in -100..=100.
    pub offset: [f32; 2],
    pub mirror: bool,
}

impl Default for EyeMaterialParams {
    fn default() -> Self {
        Self {
            version: EYE_MATERIAL_VERSION,
            preset: 0,
            amount: 0.0,
            gains: [1.0; 2],
            rotation: 0.0,
            offset: [0.0; 2],
            mirror: false,
        }
    }
}

impl EyeMaterialParams {
    pub fn active(&self) -> bool {
        self.preset != 0
            && self.amount > 0.0
            && self.gains.iter().any(|&g| g > 0.0)
            && self.validate().is_ok()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != EYE_MATERIAL_VERSION || self.preset > 12 {
            return Err("unsupported eyelight material version or preset".into());
        }
        if !(0.0..=1.0).contains(&self.amount)
            || !self.gains.iter().all(|g| (0.0..=1.0).contains(g))
        {
            return Err("eyelight master and side gains must be in 0..=1".into());
        }
        if !(-180.0..=180.0).contains(&self.rotation)
            || !self.offset.iter().all(|v| (-100.0..=100.0).contains(v))
        {
            return Err("invalid eyelight rotation or offset".into());
        }
        Ok(())
    }
}

/// Positions, lid contour and radius use analysis proxy pixels. UVs are in the
/// fixed 300-unit template and intentionally extend beyond the unit square.
#[derive(Clone, Debug, PartialEq)]
pub struct EyeMesh49 {
    pub face: u32,
    pub slot: u32,
    /// Material side: 0 = left, 1 = right, independent of display mirroring.
    pub side: u32,
    pub vertices: [[f32; 2]; 49],
    pub uv: [[f32; 2]; 49],
    pub indices: [u16; 216],
    pub lid: [[f32; 2]; 24],
    pub radius: f32,
}

impl EyeMesh49 {
    /// All 24 fan triangles precede the 24 pairs of annulus triangles.
    pub const INDICES: [u16; 216] = {
        let mut indices = [0; 216];
        let mut n = 0;
        while n < 24 {
            let i = n as u16 + 1;
            let j = i % 24 + 1;
            indices[3 * n + 1] = i;
            indices[3 * n + 2] = j;
            let k = 72 + 6 * n;
            indices[k] = i + 24;
            indices[k + 1] = i;
            indices[k + 2] = j;
            indices[k + 3] = i + 24;
            indices[k + 4] = j + 24;
            indices[k + 5] = j;
            n += 1;
        }
        indices
    };

    pub fn validate(&self, extent: [u32; 2]) -> Result<(), String> {
        if self.face as usize >= PERSON_SLOTS
            || self.slot as usize >= PERSON_SLOTS
            || self.side > 1
            || self.indices != Self::INDICES
        {
            return Err("invalid eyelight owner, side or topology".into());
        }
        let [w, h] = extent.map(|n| n as f32);
        let [x, y] = self.vertices[0];
        if !(0.0..w).contains(&x)
            || !(0.0..h).contains(&y)
            || !(self.radius > 0.0 && self.radius <= w.max(h))
            || !self
                .vertices
                .iter()
                .chain(&self.lid)
                .all(|&[u, v]| (-w..=2.0 * w).contains(&u) && (-h..=2.0 * h).contains(&v))
            || !self.uv.iter().flatten().all(|v| (-0.1..=1.1).contains(v))
        {
            return Err("invalid eyelight geometry or UV".into());
        }
        Ok(())
    }
}

/// Sparse, immutable bank. A closed or unavailable eye has no entry.
#[derive(Clone, Debug, PartialEq)]
pub struct EyelightBank {
    extent: [u32; 2],
    eyes: Vec<EyeMesh49>,
    revision: u64,
}

impl EyelightBank {
    pub fn new(extent: [u32; 2], eyes: Vec<EyeMesh49>) -> Result<Self, String> {
        if extent.contains(&0) || eyes.len() > EYELIGHT_MAX_EYES {
            return Err("invalid eyelight extent or eye count".into());
        }
        let mut seen = [false; EYELIGHT_MAX_EYES];
        let mut revision = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |word: u32| {
            for byte in word.to_le_bytes() {
                revision = (revision ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        feed(EYE_MATERIAL_VERSION);
        extent.into_iter().for_each(&mut feed);
        for eye in &eyes {
            eye.validate(extent)?;
            let owner = (2 * eye.slot + eye.side) as usize;
            if seen[owner] {
                return Err("duplicate eyelight slot and side".into());
            }
            seen[owner] = true;
            feed(eye.face);
            feed(eye.slot);
            feed(eye.side);
            feed(eye.radius.to_bits());
            // Indices are fixed by the material version and checked above.
            for value in eye.vertices.iter().chain(&eye.uv).chain(&eye.lid).flatten() {
                feed(value.to_bits());
            }
        }
        Ok(Self {
            extent,
            eyes,
            revision: revision.max(1),
        })
    }

    pub fn eyes(&self) -> &[EyeMesh49] {
        &self.eyes
    }

    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn is_empty(&self) -> bool {
        self.eyes.is_empty()
    }
}
