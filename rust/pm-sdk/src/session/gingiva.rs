//! Image boundary 80036000. The model registry ends at 60003000; this stage
//! consumes the full-frame snapshot before publishing the V2 geometry field.
use super::*;
use pm_ai::warp::gingiva::{build_face, degrees, Landmarks};
use pm_render_contract::geometry::GingivaPlan;

impl Session {
    /// Install verified 1009 data in current analysis order. The built-in
    /// analyzer has no Q/P correspondence, signed quality or oral ROI provider.
    pub fn set_gingiva_inputs(&mut self, faces: Vec<Option<Landmarks>>) -> Result<()> {
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("RemoveGingiva requires analysis")?;
        anyhow::ensure!(
            faces.len() == analysis.context.faces.len(),
            "RemoveGingiva face count mismatch"
        );
        self.doc.gingiva = Some((self.doc.analysis_install_id, faces));
        self.sync.last_geometry_sig.clear();
        self.sync.base_preview_cache = None;
        self.retouch.invalidate_active_photo_preserving_l2();
        Ok(())
    }

    pub(super) fn prepare_gingiva(&mut self, p: &AdjustParams) -> Result<()> {
        let off = p.gum_reduce == 0.0 && p.gum_reduce_left == 0.0 && p.gum_reduce_right == 0.0;
        if off && !self.sync.gingiva_active {
            return Ok(());
        }
        if !off
            && self.sync.gingiva_active
            && self.sync.last_geometry_sig == crate::pipeline::geometry_sig(p)
        {
            return Ok(());
        }
        let degree = degrees(p.gum_reduce, p.gum_reduce_left, p.gum_reduce_right)?;
        let mut draw = None;
        if degree != [0.0, 0.0] {
            if let Some(analysis) = &self.doc.analysis {
                let count = analysis.context.faces.len();
                let selected = p.active_face;
                anyhow::ensure!(
                    selected == -1.0
                        || (selected >= 0.0
                            && selected.fract() == 0.0
                            && (selected as usize) < count),
                    "invalid RemoveGingiva face {selected}"
                );
                let source_size = [analysis.source_width, analysis.source_height];
                let inputs = self
                    .doc
                    .gingiva
                    .as_ref()
                    .filter(|(id, _)| *id == self.doc.analysis_install_id);
                let mut faces = Vec::new();
                if count == 0 {
                    eprintln!("[pm-sdk] RemoveGingiva: no faces");
                }
                for i in 0..count {
                    if selected != -1.0 && selected as usize != i {
                        continue;
                    }
                    let Some(input) = inputs
                        .and_then(|(_, inputs)| inputs.get(i))
                        .and_then(Option::as_ref)
                    else {
                        eprintln!("[pm-sdk] RemoveGingiva face {i} skipped: missing verified Q/P, signed confidence, visibility, pose and oral ROI; PM 106/142+52 cannot be indexed as Q/P");
                        continue;
                    };
                    match build_face(input, degree, source_size) {
                        Ok(Some(face)) => {
                            if face.oral.is_none() {
                                eprintln!("[pm-sdk] RemoveGingiva face {i}: oral green ROI missing; skipping cutout");
                            }
                            faces.push(face);
                        }
                        Ok(None) => eprintln!(
                            "[pm-sdk] RemoveGingiva face {i} skipped: zero gated strength"
                        ),
                        Err(reason) => {
                            eprintln!("[pm-sdk] RemoveGingiva face {i} skipped: {reason:#}")
                        }
                    }
                }
                if !faces.is_empty() {
                    draw = Some(GingivaPlan { source_size, faces });
                }
            } else {
                eprintln!("[pm-sdk] RemoveGingiva skipped: no face analysis");
            }
        }
        if draw.is_some() || self.sync.gingiva_active {
            self.engine
                .as_deref()
                .context("renderer unavailable")?
                .set_gingiva_plan(draw.as_ref())?;
            self.sync.gingiva_active = draw.is_some();
        }
        Ok(())
    }
}
