//! Prepare each local operator using only geometry available before it.
use super::*;
use crate::warp::{
    body_shaping_controls::{build_local_controls, FeatureKey, FeatureSupport, ZoneDescriptor},
    body_shaping_mesh::MeshPoint,
};

impl PreparedBodyProgram<'_> {
    pub(super) fn prepare_locals(
        &mut self,
        a: &PhotoAnalysis,
        p: &LiquifyParams,
        active_face: Option<usize>,
    ) -> Result<()> {
        let has_ai_stages = !self.is_identity();
        let controls = build_local_controls(a, p, active_face);
        let canvas = [a.source_width as f32, a.source_height as f32];
        // Retain the public report order while deferring operators that need
        // guides forwarded through the completed meshes.
        let mut neck_slot = None;
        let mut analytic_slots = Vec::new();
        for support in controls.support {
            let key = support.feature_key;
            if key != FeatureKey::SlimNeck && !key.uses_analytic_kernel() {
                self.prepare_meshes(&support, &controls.zones, canvas)?;
                continue;
            }
            let slot = self.report.features.len();
            self.report.add(
                key.as_str(),
                support.requested_value,
                false,
                key == FeatureKey::SlimNeck && support.applicable,
                support.reason,
            );
            if key == FeatureKey::SlimNeck {
                neck_slot = Some((slot, support.requested_value));
            } else {
                analytic_slots.push((key, slot));
            }
        }

        let (analytic, outcomes) =
            PreparedAnalyticBody::prepare(a, p, active_face, |pt| self.forward_center(pt))?;
        for outcome in outcomes {
            if let Some(&(_, slot)) = analytic_slots
                .iter()
                .find(|&&(k, _)| k == outcome.feature_key)
            {
                let entry = &mut self.report.features[slot];
                entry.applied = outcome.applied;
                entry.status = BodySupportStatus::resolve(
                    outcome.raw_value,
                    outcome.applied,
                    outcome.available,
                );
                entry.reason = outcome.reason.to_owned();
            }
        }
        if !analytic.is_empty() {
            self.analytic = Some(analytic);
        }
        if let Some((slot, raw)) = neck_slot {
            let has_upstream = has_ai_stages || !self.locals.is_empty() || self.analytic.is_some();
            let outcome =
                PreparedNeckLocalWarp::prepare(a, raw, active_face, has_upstream, |pt| {
                    self.forward_center(pt)
                })?;
            self.neck_warp = outcome.warp;
            let entry = &mut self.report.features[slot];
            entry.applied = outcome.applied;
            entry.status = BodySupportStatus::resolve(raw, outcome.applied, outcome.available);
            entry.reason = outcome.reason;
        }
        if self.analytic.is_some() || !self.locals.is_empty() || self.neck_warp.is_some() {
            self.boundary = Some(LocalBoundary {
                masks: BodyProtectMasks::cached(a, p.body_bg_protect > 0.5),
                torso: [FeatureKey::WaistLen, FeatureKey::UpperBodyLen]
                    .iter()
                    .any(|key| self.report.feature(key.as_str()).is_some_and(|s| s.applied)),
            });
        }
        Ok(())
    }

    fn prepare_meshes(
        &mut self,
        support: &FeatureSupport,
        zones: &[ZoneDescriptor],
        canvas: Point,
    ) -> Result<()> {
        let mut applied = false;
        let mut unavailable = false;
        let mut any_capped = false;
        let mut min_alpha = 1.0_f32;
        let mut min_area_ratio = 1.0_f64;
        let mut reason = support.reason.to_owned();
        for zone in zones
            .iter()
            .filter(|z| z.feature_key == support.feature_key)
        {
            let Some(points) = self.forward_guides(zone)? else {
                unavailable = true;
                reason =
                    "AI forward inverse did not converge reliably for all P/To/Back/Fixed guides"
                        .into();
                continue;
            };
            let (mesh, feasible) = LocalMesh::new_feasible(&points, zone.intensity, canvas)
                .with_context(|| format!("{} body mesh", support.feature_key.as_str()))?;
            if feasible.capped {
                any_capped = true;
                min_alpha = min_alpha.min(feasible.alpha);
                min_area_ratio = min_area_ratio.min(feasible.min_area_ratio);
            }
            if feasible.alpha > 0.0 {
                self.locals.push(mesh);
                applied = true;
            } else {
                unavailable = true;
            }
        }
        if any_capped {
            if applied {
                reason = format!(
                    "bounded/capped signed endpoint at {:.1}% feasible scale; slider-scaled (min area ratio {:.3}); {reason}",
                    min_alpha * 100.0,
                    min_area_ratio
                );
            } else {
                reason =
                    "bounded/capped at 0.0% feasible scale (no nonzero fold-free displacement)"
                        .into();
            }
        } else if applied && unavailable {
            reason = format!("applied to some owners; {reason}");
        }
        self.report.add(
            support.feature_key.as_str(),
            support.requested_value,
            applied,
            support.applicable && (applied || !unavailable),
            reason,
        );
        Ok(())
    }

    fn forward_guides(&self, zone: &ZoneDescriptor) -> Result<Option<Vec<MeshPoint>>> {
        let mut points = Vec::with_capacity(zone.points.len() + zone.guards.len());
        let guides = zone.points.iter().map(|p| (*p, false));
        let guards = zone
            .guards
            .iter()
            .map(|p| (*p, zone.canvas_anchors.contains(&p.position)));
        for (mut point, canvas_anchor) in guides.chain(guards) {
            // Only canvas anchors remain fixed in the frame. Material guards
            // (including hands) follow upstream geometry with the subject.
            if !canvas_anchor {
                for q in [
                    &mut point.position,
                    &mut point.move_to,
                    &mut point.move_back,
                ] {
                    let Some(mapped) = self.forward_before_legs(*q)? else {
                        return Ok(None);
                    };
                    *q = mapped;
                }
            }
            point.zone = 0;
            points.push(point);
        }
        Ok(Some(points))
    }
}
