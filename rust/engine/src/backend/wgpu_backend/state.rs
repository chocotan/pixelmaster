use super::super::wgpu_params::GpuSourceInfo;
use crate::curves::CurveBank;
use anyhow::Result;
use pm_gpu_engine::uniforms::color::ColorSidecars;

/// The adapter holds one transaction lock from source metadata resolution through
/// GPU submission/readback. Points/LUTs reset only after source upload succeeds.
#[derive(Default)]
pub(super) struct BackendState {
    pub source: Option<GpuSourceInfo>,
    pub raw_amount: Option<f32>,
    pub curves: CurveBank,
    pub sidecars: ColorSidecars,
    pub local_curves: super::local_color::LocalCurveBanks,
    pub private_file_cache: Option<super::private_file_cache::ScopedPrivateFileCurves>,
}
impl BackendState {
    pub fn source_params(&self,params:&crate::AdjustParams)->Result<crate::AdjustParams> {
        let mut packed=*params;
        if let Some(amount)=self.raw_amount {
            anyhow::ensure!(params.ai_denoise_amount==amount*100.,"RAW amount differs from accepted source; prepare/publish the requested amount first");
            packed.ai_denoise_amount=0.;
        }
        Ok(packed)
    }
    pub fn replace_curve(&mut self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        let mut candidate = self.curves.clone();
        candidate.replace(channel, points)?;
        let sidecars = ColorSidecars {
            curves: candidate.sample_major(256),
        };
        sidecars.validate()?;
        self.curves = candidate;
        self.sidecars = sidecars;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_amount_requires_explicit_publication_and_only_consumes_its_own_field() {
        let state=BackendState{raw_amount:Some(0.37),..Default::default()};
        let p=crate::AdjustParams{ai_denoise_amount:37.,exposure:0.25,..Default::default()};
        let packed=state.source_params(&p).unwrap();
        assert_eq!(packed.ai_denoise_amount,0.);assert_eq!(packed.exposure,p.exposure);
        assert!(state.source_params(&crate::AdjustParams::default()).is_err());
        assert!(state.source_params(&crate::AdjustParams{ai_denoise_amount:f32::NAN,..p}).is_err());
        assert_eq!(BackendState::default().source_params(&p).unwrap().ai_denoise_amount,37.);
    }
    #[test]
    fn curve_failure_leaves_points_and_packed_lut_unchanged() {
        let mut state = BackendState::default();
        state
            .replace_curve(0, &[(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)])
            .unwrap();
        let old = state.sidecars.curves.clone();
        let points = state.curves.channels.clone();
        assert!(state.replace_curve(4, &[]).is_err());
        assert!(state.replace_curve(0, &[(f32::NAN, 0.0)]).is_err());
        assert_eq!(state.sidecars.curves, old);
        assert_eq!(state.curves.channels, points);
    }
}
