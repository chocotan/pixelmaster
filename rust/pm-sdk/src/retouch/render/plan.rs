use super::*;

pub(super) const FIRST_ACTIVATION_STAGES: [StageId; 1] = [
    StageId::FaceBlemish,
];

impl<'a> RenderPlan<'a> {
    pub(super) fn prepare(
        session: &mut Session,
        recipe: &'a Recipe,
        request: StageRequest<'a>,
        native_p: AdjustParams,
    ) -> Result<Self> {
        let StageRequest {
            params,
            strengths,
            view,
            interactive,
            canvas,
            full: (full_w, full_h),
            dir,
            ..
        } = request;
        let slot = view.slot();
        if let Some(dir) = dir {
            for (i, (&deg, spec)) in strengths.iter().zip(STAGE_SPECS.iter()).enumerate() {
                if deg == 0.0 {
                    continue;
                }
                let digest = session.cache_hub.retouch_stage_digests(dir, spec.id, spec.preset, true)?
                    .with_context(|| format!("active retouch model {} unavailable", spec.id.component_id()))?;
                if session.retouch.last_model_digests[i].is_some_and(|prev| prev != digest) {
                    session.retouch.invalidate_model_changed(i);
                }
                session.retouch.last_model_digests[i] = Some(digest);
            }
        }
        let model_generation = session.retouch.model_generation;
        let model_stamps_sig = session.fast_retouch_models_sig(params, dir);
        // Zero-strength previews bypass retouch. Select Exact producers before looking up
        // any Approx material, without upgrading unrelated interactive stages or display.
        let mut exact_activation = [false; COUNT];
        if interactive && matches!(view, View::Preview | View::Comparison) {
            let resident = session.retouch.caches[slot].as_ref();
            for id in FIRST_ACTIVATION_STAGES {
                let i = id.index();
                if strengths[i] == 0.0 || resident.is_some_and(|c| c.stages[i].is_some()) {
                    continue;
                }
                exact_activation[i] = true;
                if has_active_earlier_dep(i, strengths) {
                    // RunningInput applies the entire active prefix, not just same-domain stages.
                    for &prev in &EXEC_ORDER[..stage_exec_pos(i)] {
                        exact_activation[prev] = strengths[prev] != 0.0;
                    }
                }
            }
            // An interactive approximation may track a moving slider, but cannot
            // retain a disabled predecessor or ignore a newly required halo.
            if let Some(cache) = resident {
                for &i in &EXEC_ORDER {
                    if !is_tiled_stage(i) || strengths[i] == 0.0 {
                        continue;
                    }
                    let Some(old) = &cache.stages[i] else { continue };
                    let expected = feature_upstream_for_view_mode_sub(
                        strengths, SparseSubParams::from_params(params), i, view, true,
                    );
                    if old.upstream.len() != expected.len()
                        || old.upstream.iter().zip(&expected).any(|(a, b)| (*a == 0.0) != (*b == 0.0))
                    {
                        for &prev in &EXEC_ORDER[..=stage_exec_pos(i)] {
                            exact_activation[prev] = strengths[prev] != 0.0;
                        }
                    }
                }
            }
            if exact_activation.contains(&true) {
                let path = session.doc.path.as_ref().context("no photo loaded")?;
                if Some(source_stamp(path)?) != session.doc.source_stamp {
                    bail!("source changed since open; reopen before retouch");
                }
            }
        }

        let provenance = session.render_l1_material_identity(true)?;
        let material_scope: String = provenance.0.iter().map(|v| format!("{v:02x}")).collect();
        let revision = u64::from_le_bytes(provenance.0[..8].try_into().unwrap());
        let l1_p = l1_params(params);
        let mp_flag = u8::from(params.makeup_protect > 0.5);
        let l1_key_str = l1_cache_key(
            &l1_p,
            recipe.dcp_profile_path.as_deref(),
            recipe.lens_profile_override.as_deref(),
        )?;
        let non_face_l1_key = format!(
            "{material_scope}:{mp_flag}:{}",
            l1_cache_key(
                &non_face_l1_params(params),
                recipe.dcp_profile_path.as_deref(),
                recipe.lens_profile_override.as_deref(),
            )?
        );
        let halo_pad = HALO
            * (0..COUNT)
                .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
                .count() as u32;
        let (x, y, width, height) = match view {
            View::Full => (0, 0, full_w, full_h),
            View::Preview | View::Comparison => {
                let (w, h) = canvas;
                (0, 0, w, h)
            }
            View::Region {
                x,
                y,
                width,
                height,
            } => {
                // Only expand by HALO per active whole-image tiled stage so single-stage
                // presets (e.g. blemish only) avoid 3x padding overhead. Feature stages (3..41)
                // project cached 512x512 ROI deltas directly onto this clipped region instead of
                // ballooning the region bbox to cover whole-head/body ROIs.
                let left = x.saturating_sub(halo_pad) / 16 * 16;
                let top = y.saturating_sub(halo_pad) / 16 * 16;
                (
                    left,
                    top,
                    (x + width + halo_pad).min(full_w) - left,
                    (y + height + halo_pad).min(full_h) - top,
                )
            }
        };
        let role_key = crate::retouch::role_routing::role_policy_key(params);
        let req_rect = pm_render_contract::ViewportRect::new(x, y, width, height);
        let key = format!("{material_scope}:{mp_flag}:{role_key:x}:{x}:{y}:{width}:{height}:{l1_key_str}");
        let geom_key = format!(
            "{material_scope}:{mp_flag}:{role_key:x}:{}:{}x{}",
            geometry_cache_key(
                &l1_p,
                revision,
                recipe.dcp_profile_path.as_deref(),
                recipe.lens_profile_override.as_deref(),
            )?,
            canvas.0,
            canvas.1,
        );
        // Decouple spatial crop/origin/face-selection match key from localized sculpting warps so
        // eye/mouth/jaw slider changes keep all disjoint AI stages cached cleanly!
        let mask_key = format!(
            "{material_scope}:{mp_flag}:{role_key:x}:{}:{}:{}:{}:{}:{:?}",
            params.active_face.to_bits(),
            x,
            y,
            width,
            height,
            params.crop
        );
        let hyq_active = strengths[StageId::EyeDarkCircles.index()] > 0.0;
        let qyg_active = strengths[StageId::FaceDeoil.index()] > 0.0;
        let eye_whiten_active = strengths[StageId::EyeWhiten.index()] > 0.0;
        let body_skin_unify_active = strengths[StageId::BodySkinUnify.index()] > 0.0;
        let has_l3 = recipe_has_l3_grading(
            recipe,
            &native_p,
            hyq_active,
            qyg_active,
            eye_whiten_active,
            body_skin_unify_active,
        )?;
        Ok(Self {
            recipe,
            request,
            native_p,
            sub: SparseSubParams::from_params(params),
            l1_p,
            rect: req_rect,
            halo_pad,
            exact_activation,
            has_l3,
            key,
            geom_key,
            mask_key,
            non_face_l1_key,
            model_generation,
            model_stamps_sig,
        })
    }

    pub(super) fn exact_stage(&self, i: usize) -> bool {
        !self.request.interactive
            || self.exact_activation[i]
            || self.request.routes.get(STAGE_SPECS[i].id).exact_material_only()
    }

    pub(super) fn stage_ready(&self, rt: &RetouchRuntime, cache: &Cache, i: usize) -> bool {
        let exact = self.exact_stage(i);
        let route = self.request.routes.get(STAGE_SPECS[i].id);
        let expected = feature_upstream_for_view_mode_sub(
            self.request.strengths,
            self.sub,
            i,
            self.request.view,
            exact || route == StageRoute::StripCandidate,
        );
        rt.stage_coverage_valid(cache, i, self.rect, self.halo_pad, &expected)
            && (stage_matches(&cache.stages[i], &expected)
                || (!exact && can_reuse_interactive(&cache.stages[i], route, &expected)))
    }

    pub(super) fn endpoint_ready(&self, rt: &RetouchRuntime, cache: &Cache) -> bool {
        self.request
            .strengths
            .iter()
            .enumerate()
            .all(|(i, &d)| d == 0.0 || self.stage_ready(rt, cache, i))
    }
}
