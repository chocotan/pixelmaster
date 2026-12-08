//! Curve plan owners retained alongside the native accepted cache scope.
use super::*;
use crate::curves::CurveBank;
use pm_gpu_engine::uniforms::color::ColorSidecars;
use std::thread::ThreadId;

pub(super) struct ScopedPrivateFileCurves {
    owner: ThreadId,
    source: (u64, u64, u64),
    pub(super) curves: CurveBank,
    sidecars: ColorSidecars,
    pub(super) local_curves: super::local_color::LocalCurveBanks,
}
impl ScopedPrivateFileCurves {
    pub(super) fn check_curve(&self, bank: &CurveBank, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        self.check_owner()?;
        crate::curves::validate_curve_points(channel, points)?;
        let points = crate::curves::normalized_curve_points(points);
        ensure!(points == bank.channels[channel as usize] || points == [(0., 0.), (1., 1.)],
            "external curve update conflicts with private file export");
        Ok(())
    }
    pub(super) fn check_owner(&self) -> Result<()> {
        ensure!(self.owner == std::thread::current().id(), "curve publication conflicts with private file export");
        Ok(())
    }
}
impl WgpuBackend {
    pub(super) fn begin_native_private_file_cache(&self) -> Result<()> {
        let mut state = self.state()?;
        ensure!(state.private_file_cache.is_none(), "private file cache is already active");
        let source = self.engine.revision_snapshot()?.context("private file cache requires source")?.source_content;
        self.engine.begin_private_file_cache()?;
        let curves = state.curves.clone();
        let sidecars = state.sidecars.clone();
        let local_curves = state.local_curves.clone();
        state.private_file_cache = Some(ScopedPrivateFileCurves {
            owner: std::thread::current().id(), source,
            curves: std::mem::replace(&mut state.curves, curves),
            sidecars: std::mem::replace(&mut state.sidecars, sidecars),
            local_curves: std::mem::replace(&mut state.local_curves, local_curves),
        });
        Ok(())
    }
    pub(super) fn end_native_private_file_cache(&self) -> Result<()> {
        let mut state = self.state()?;
        state.private_file_cache.as_ref().context("private file cache is not active")?.check_owner()?;
        let same_source = self.engine.revision_snapshot()?.is_some_and(|s|
            Some(s.source_content) == state.private_file_cache.as_ref().map(|s| s.source));
        let result = self.engine.end_private_file_cache();
        let saved = state.private_file_cache.take().unwrap();
        if same_source {
            state.curves = saved.curves;
            state.sidecars = saved.sidecars;
            state.local_curves = saved.local_curves;
        }
        result
    }
}
