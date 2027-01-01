//! Same-device window submissions must never wait for a busy preview worker.
use super::{recipe, Target, Worker};
use crate::{beauty, i18n::tr, masks};
use anyhow::{Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::RenderExtent;
use pm_sdk::ViewportRect;

impl Worker {
    // Only a materialized, idle session can encode on the current window frame.
    #[allow(clippy::too_many_arguments)]
    pub fn grade(
        &self,
        target: Target,
        expected_canvas: RenderExtent,
        photo: &PhotoEntry,
        cached_doc: Option<&pm_render_contract::CustomMaskDocument>,
        texture: &wgpu::Texture,
        gpu: &egui_wgpu::RenderState,
        warp: &mut Option<crate::display::Warp>,
    ) -> Result<bool> {
        let Ok(mut state) = self.shared.try_lock() else {
            return Ok(false);
        };
        if state.source != target.source || state.info.is_none() || !state.opaque {
            return Ok(false);
        }
        let owned_doc;
        let doc = match cached_doc {
            Some(doc) => doc,
            None => {
                owned_doc = masks::document(photo)?;
                &owned_doc
            }
        };
        let renderer = &mut *state;
        let session = renderer
            .session
            .as_mut()
            .with_context(|| tr("照片未就绪"))?;
        if !renderer.masks.current(session, photo, doc)? {
            if (doc.requires_semantics() && session.analysis_snapshot().is_none())
                || !masks::rasters_resident(session, photo, doc)?
            {
                return Ok(false);
            }
            if renderer.masks.install(session, photo, doc.clone()).is_err() {
                return Ok(false);
            }
        }
        let (trace_id, _) = crate::trace::active_or_new("direct_grade", "gpu");
        let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
        session.set_trace_id(trace_id);
        let recipe = recipe(photo);
        if let Some(region) = target.region.filter(|_| !target.interactive) {
            if beauty::is_active(&photo.params) {
                return session.try_render_zoom_display(
                    &recipe,
                    region,
                    expected_canvas,
                    texture,
                    &gpu.device,
                    &gpu.queue,
                );
            }
        }
        if target.interactive && target.region.is_none() && session.display_warp().is_some() {
            let warp = warp.get_or_insert_with(|| crate::display::Warp::new(&gpu.device, texture));
            let input = warp.input(&gpu.device, texture);
            if !session.try_render_display(&recipe, input, None, true, expected_canvas)? {
                return Ok(false);
            }
            let field = session
                .display_warp()
                .with_context(|| tr("液化位移场已失效"))?;
            warp.submit(gpu, target.source, field, texture);
            return Ok(true);
        }
        session.try_render_display_with_fidelity(
            &recipe,
            texture,
            target.region,
            false,
            target.interactive,
            expected_canvas,
        )
    }

    pub fn render_liquify_base_direct(
        &self,
        source: u64,
        photo: &PhotoEntry,
        region: Option<ViewportRect>,
        expected_canvas: RenderExtent,
        texture: &wgpu::Texture,
    ) -> Result<bool> {
        let Ok(mut state) = self.shared.try_lock() else {
            return Ok(false);
        };
        if state.source != source || state.info.is_none() || !state.opaque {
            return Ok(false);
        }
        let renderer = &mut *state;
        let session = renderer
            .session
            .as_mut()
            .with_context(|| tr("照片未就绪"))?;
        if !renderer
            .masks
            .current(session, photo, &masks::document(photo)?)?
        {
            return Ok(false);
        }
        let (trace_id, _) = crate::trace::active_or_new("direct_grade", "gpu");
        let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
        session.set_trace_id(trace_id);
        let recipe = recipe(photo);
        session.try_render_display(&recipe, texture, region, true, expected_canvas)
    }
}
