//! Local points stay in shared CurveBank; the GPU owns only sampled LUT residency.
use crate::curves::CurveBank;
use anyhow::{ensure, Result};
#[derive(Clone)]
pub(super) struct LocalCurveBanks {
    pub banks: [CurveBank; crate::LOCAL_ADJUSTMENT_RECORDS],
}
impl Default for LocalCurveBanks {
    fn default() -> Self {
        Self {
            banks: std::array::from_fn(|_| CurveBank::default()),
        }
    }
}
#[cfg(test)]
#[path = "local_color_tests.rs"]
mod tests;

impl LocalCurveBanks {
    pub fn candidate(&self, record: u8, channel: u8, points: &[(f32, f32)]) -> Result<Self> {
        ensure!(
            (record as usize) < self.banks.len(),
            "local curve record outside 0..{}",
            self.banks.len().saturating_sub(1)
        );
        let mut next = self.clone();
        next.banks[record as usize].replace(channel, points)?;
        Ok(next)
    }
    pub fn samples(&self) -> Vec<[f32; 4]> {
        self.banks
            .iter()
            .flat_map(|bank| bank.sample_major(crate::LOCAL_CURVE_SAMPLES))
            .collect()
    }
}
