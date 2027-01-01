//! Skin texture controls in slider units. Face keys are SDK active_face indices, not mask slots.
use crate::semantics::PERSON_SLOTS;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkinTextureValues {
    pub gloss: f32,
    pub texture: f32,
    pub clarity: f32,
}

/// Clarity, gloss A, gloss B, matte, positive texture, negative texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinTextureDegrees(pub [f32; 6]);

impl SkinTextureDegrees {
    /// The SDK prepares exactly the planes that can dispatch a GPU cell.
    /// Only the two texture cells have a positive activation threshold.
    pub fn active_degree(self, index: usize) -> Option<f32> {
        const TEXTURE_MIN: f32 = 0.01;
        let threshold = match index {
            0..=3 => 0.,
            4 | 5 => TEXTURE_MIN,
            _ => return None,
        };
        let degree = self.0[index];
        (degree > threshold).then_some(degree)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkinTexturePreset {
    #[serde(rename = "SkinTexture/00")]
    Off,
    #[serde(rename = "SkinTexture/04")]
    Matte,
    #[serde(rename = "SkinTexture/01")]
    Satin,
    #[serde(rename = "SkinTexture/03")]
    Dewy,
}

impl SkinTexturePreset {
    pub const ALL: [Self; 4] = [Self::Off, Self::Matte, Self::Satin, Self::Dewy];

    pub fn values(self) -> SkinTextureValues {
        let [gloss, texture, clarity] = match self {
            Self::Off => [0., 0., 0.],
            Self::Matte => [-40., 30., 20.],
            Self::Satin => [20., 20., 5.],
            Self::Dewy => [60., -30., 10.],
        };
        SkinTextureValues {
            gloss,
            texture,
            clarity,
        }
    }
}

impl SkinTextureValues {
    /// Apply explicit channels, including a selected channel set to zero.
    pub fn with_channels(mut self, mask: u8, values: Self) -> Self {
        if mask & FaceEdit::GLOSS != 0 {
            self.gloss = values.gloss;
        }
        if mask & FaceEdit::TEXTURE != 0 {
            self.texture = values.texture;
        }
        if mask & FaceEdit::CLARITY != 0 {
            self.clarity = values.clarity;
        }
        self
    }

    /// A face override can explicitly disable a single global channel.
    pub fn degrees_for_face(
        self,
        face_id: u64,
        overrides: &SkinTextureOverrides,
    ) -> SkinTextureDegrees {
        overrides
            .iter()
            .flatten()
            .find(|edit| edit.face_id == face_id)
            .map_or(self, |edit| edit.resolve(self))
            .degrees()
    }

    pub fn preset(self) -> Option<SkinTexturePreset> {
        SkinTexturePreset::ALL
            .into_iter()
            .find(|p| p.values() == self)
    }

    pub fn validate(self) -> Result<(), &'static str> {
        if !(-100.0..=100.0).contains(&self.gloss) || !(-100.0..=100.0).contains(&self.texture) {
            return Err("skinGlow and skinTexture must be finite in -100..100");
        }
        if self.clarity < 0.0 {
            return Err("negative skinClarity requires explicit recipe migration");
        }
        if !(0.0..=100.0).contains(&self.clarity) {
            return Err("skinClarity must be finite in 0..100");
        }
        Ok(())
    }

    pub fn degrees(self) -> SkinTextureDegrees {
        // Normalize before narrowing, then interpolate in f32 with the midpoint in the first segment.
        fn signed(value: f32, negative: f32) -> (f32, f32) {
            let u = ((f64::from(value) + 100.) / 200.).clamp(0., 1.) as f32;
            if u <= 0.5 {
                let t = u / 0.5;
                (0., negative + (0. - negative) * t)
            } else {
                ((u - 0.5) / 0.5, 0.)
            }
        }
        let (gloss, matte) = signed(self.gloss, 1.);
        let (texture, surface) = signed(self.texture, 0.49);
        let clarity = (f64::from(self.clarity) / 100.).clamp(0., 1.) as f32;
        SkinTextureDegrees([clarity, gloss, gloss, matte, texture, surface])
    }
}

pub type SkinTextureOverrides = [Option<FaceEdit>; PERSON_SLOTS];

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FaceEdit {
    pub face_id: u64,
    /// Bits 0, 1 and 2 mean explicit gloss, texture and clarity, including zero.
    pub mask: u8,
    pub values: SkinTextureValues,
}

impl FaceEdit {
    pub const GLOSS: u8 = 1;
    pub const TEXTURE: u8 = 2;
    pub const CLARITY: u8 = 4;
    pub const ALL: u8 = Self::GLOSS | Self::TEXTURE | Self::CLARITY;

    pub fn resolve(self, global: SkinTextureValues) -> SkinTextureValues {
        global.with_channels(self.mask, self.values)
    }
}

pub fn validate_skin_texture_overrides(edits: &SkinTextureOverrides) -> Result<(), &'static str> {
    let mut seen = [false; PERSON_SLOTS];
    for edit in edits.iter().flatten() {
        if edit.face_id >= PERSON_SLOTS as u64 || seen[edit.face_id as usize] {
            return Err("duplicate or out-of-range skin texture faceId");
        }
        seen[edit.face_id as usize] = true;
        if edit.mask == 0 || edit.mask & !FaceEdit::ALL != 0 {
            return Err("invalid skin texture channel mask");
        }
        edit.values.validate()?;
    }
    Ok(())
}

/// Use a sparse sequence on disk; indices in this array never identify faces.
pub mod serde_skin_texture_overrides {
    use super::*;
    use serde::{de::Error, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(edits: &SkinTextureOverrides, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(edits.iter().flatten())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<SkinTextureOverrides, D::Error> {
        let entries = Vec::<FaceEdit>::deserialize(d)?;
        if entries.len() > PERSON_SLOTS {
            return Err(D::Error::custom("too many skin texture face edits"));
        }
        let mut edits = [None; PERSON_SLOTS];
        for (slot, edit) in edits.iter_mut().zip(entries) {
            *slot = Some(edit);
        }
        validate_skin_texture_overrides(&edits).map_err(D::Error::custom)?;
        Ok(edits)
    }
}
