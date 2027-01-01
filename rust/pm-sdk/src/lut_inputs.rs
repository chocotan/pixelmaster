//! Runtime inputs of the grading pass. The persisted recipe describes which
//! LUT to use, while these digests identify the actual tables behind it.
use crate::Recipe;
use anyhow::Result;
use pm_engine::cube_lut::{global_lut_digest, local_lut_digest};

#[derive(Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct LutInputs {
    global: Option<[u8; 32]>,
    pub local: Option<[u8; 32]>,
}

impl LutInputs {
    pub(crate) fn capture(recipe: &Recipe) -> Result<Self> {
        Ok(Self {
            global: global_lut_digest(&recipe.params, recipe.global_lut_path.as_deref())?,
            local: local_lut_digest(&recipe.local_pro_grading)?,
        })
    }

    pub(crate) fn is_empty(self) -> bool {
        self.global.is_none() && self.local.is_none()
    }

    pub(crate) fn matches(self, recipe: &Recipe) -> bool {
        Self::capture(recipe).is_ok_and(|current| current == self)
    }

    // Hash the inputs bound when preparing this frame. Reading the files again
    // here could attribute an in-flight preview to a subsequent replacement.
    pub(crate) fn recipe_hash(self, recipe: &Recipe) -> Result<u64> {
        let base = crate::structured_hash::recipe_hash(recipe)?;
        if self.is_empty() {
            return Ok(base);
        }
        Ok(crate::structured_hash::structured_hash(&(base, self))?)
    }
}
