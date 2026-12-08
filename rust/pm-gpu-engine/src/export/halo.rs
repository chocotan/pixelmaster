use anyhow::{ensure, Context, Result};
use pm_render_contract::MAX_RENDER_HALO;

/// Output-space recomputation support, excluding source-space interpolation/warp support.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Halo(u32);

impl Default for Halo {
    fn default() -> Self {
        Self(MAX_RENDER_HALO)
    }
}

impl Halo {
    pub fn new(radius: u32) -> Result<Self> {
        ensure!(radius <= MAX_RENDER_HALO, "algorithm requires halo {radius}; contract maximum is {MAX_RENDER_HALO}; precompute its global field or split the algorithm");
        Ok(Self(radius))
    }

    /// Sequential filters add support; parallel branches supply their maximum before this call.
    pub fn serial(radii: &[u32]) -> Result<Self> {
        let radius = radii.iter().try_fold(0u32, |sum, radius| {
            sum.checked_add(*radius).context("serial halo overflow")
        })?;
        Self::new(radius)
    }

    pub const fn radius(self) -> u32 {
        self.0
    }
}
