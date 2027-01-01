use super::*;
use crate::backend::snapshot::{AcceptedGraphNode, BackendRevisionSnapshot, WgpuSidecarSnapshot};
impl WgpuBackend {
    pub(super) fn read_revision_snapshot(&self) -> Result<Option<BackendRevisionSnapshot>> {
        // Same transaction lock/order as source, sidecar publication and render.
        let state = self.state()?;
        let Some(native) = self.engine.revision_snapshot()? else {
            return Ok(None);
        };
        let curves = state
            .private_file_cache
            .as_ref()
            .map_or(&state.curves, |saved| &saved.curves);
        let local_curves = state
            .private_file_cache
            .as_ref()
            .map_or(&state.local_curves, |saved| &saved.local_curves);
        Ok(Some(state.snapshot_with_curves(
            &native,
            curves,
            local_curves,
        )))
    }
}

impl super::state::BackendState {
    /// A private export uses the working curves. Interactive readback uses
    /// the accepted curves saved before that scope was opened.
    pub(super) fn export_snapshot(
        &self,
        native: &pm_gpu_engine::revision_snapshot::GpuRevisionWitness,
    ) -> BackendRevisionSnapshot {
        self.snapshot_with_curves(native, &self.curves, &self.local_curves)
    }

    fn snapshot_with_curves(
        &self,
        native: &pm_gpu_engine::revision_snapshot::GpuRevisionWitness,
        curves: &crate::curves::CurveBank,
        local_curves: &super::local_color::LocalCurveBanks,
    ) -> BackendRevisionSnapshot {
        let s = &native.sidecars;
        BackendRevisionSnapshot::Wgpu {
            source_content: native.source_content,
            sidecars: WgpuSidecarSnapshot {
                source: s.source,
                mask_bank: s.mask_bank,
                ai_mask: s.ai_mask,
                portrait_mask: s.portrait_mask,
                active_face: s.active_face,
                geometry: s.geometry,
                optical_lut: s.optical_lut,
                relight: s.relight,
                local_curve: s.local_curve,
                repair: s.repair,
                repair_strength_bits: s.repair_strength_bits,
                analysis_key: s.analysis_key,
                statistics_key: s.statistics_key.map(|k| {
                    (
                        k.source_id,
                        k.source_revision,
                        k.source_analysis_revision,
                        k.mask_revision,
                        k.semantic_revision,
                        k.active_face,
                        k.denoise_bits,
                    )
                }),
                custom_key: s.custom_key.map(|k| {
                    (
                        k.source_id,
                        k.source_revision,
                        k.mask_revision,
                        k.semantic_revision,
                        k.controls_hash,
                    )
                }),
                local_data_key: s.local_data_key,
            },
            accepted_graph: native
                .graph_keys
                .iter()
                .map(|k| AcceptedGraphNode {
                    node: k.node as u8,
                    upstream: k.upstream,
                    parameters: k.parameters,
                    sidecars: k.sidecars,
                    roi: [
                        k.roi.origin_x,
                        k.roi.origin_y,
                        k.roi.width,
                        k.roi.height,
                        k.roi.canvas_width,
                        k.roi.canvas_height,
                        k.roi.mip,
                    ],
                })
                .collect(),
            curves: curves.channels.clone(),
            local_curves: local_curves
                .banks
                .iter()
                .map(|b| b.channels.clone())
                .collect(),
            raw_amount: self.raw_amount,
        }
    }
}
