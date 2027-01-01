//! Cache-local mask and RGB sampling. The target and reference are clipped
//! against the same viewport, then independently resized from ordered pixels.
use super::orientation::UprightRoi;
use super::*;
use crate::retouch::features::hair_gray;
use crate::retouch::features::mask_cache::roi_mask_cached_with_gate;
use crate::retouch::features::source_crop::{resized_source_for_stage, OrderedInput};

impl PreparedRoi {
    pub(super) fn masked_input(&self, stage: StageId) -> MaskedInput<'_> {
        (
            &self.input,
            self.input_mask.as_ref().unwrap_or(&self.mask_ref.mask_512),
            self.mask_ref
                .preserved_512
                .as_ref()
                .filter(|_| !stage.spec().uses_rgb_cutout()),
        )
    }

    pub(super) fn recover_neck_input(&mut self, cache: &Cache) -> Result<()> {
        let ctx = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        self.input_mask = jw_neck_input(ctx, self.roi.slot, self.rect, &self.mask_ref.mask_512)?;
        Ok(())
    }
}

impl RoiRequest<'_> {
    fn source(&self, cache: &mut Cache, rect: [u32; 4], edge: usize) -> Result<Arc<SourceRgb>> {
        let source = match self.running_rgb {
            Some(rgb) => Some(OrderedInput::Resident(rgb)),
            None if crate::retouch::registry::needs_ordered_input(self.stage.index(), self.strengths) =>
                Some(OrderedInput::Rows(self.cancel)),
            None => None,
        };
        resized_source_for_stage(
            cache,
            self.stage.index(),
            self.strengths,
            self.sub,
            source,
            rect,
            edge,
        )
    }

    pub(super) fn prepare(
        &self,
        cache: &mut Cache,
        roi_idx: usize,
        roi: Roi,
        raw_wrinkles: &mut Option<RawWrinkles<'_>>,
    ) -> Result<Option<PreparedRoi>> {
        let Some(rect) = local_rect(cache, roi)? else {
            return Ok(None);
        };
        let mask_started = Instant::now();
        let mask_ref = roi_mask_cached_with_gate(cache, roi, rect, self.edge, self.need_gate)?;
        trace_cpu_phase(self.stage, "roi_mask", mask_started, 0.0);
        if !mask_ref.any_nonzero {
            if let Some((raw_map, prefix)) = raw_wrinkles.as_mut() {
                if raw_map.len() < RAW_WRINKLE_LIMIT {
                    raw_map.insert(wrinkle_roi_key(*prefix, roi_idx), Vec::new());
                }
            }
            return Ok(None);
        }
        let source_started = Instant::now();
        let input = self.source(cache, rect, self.edge)?;
        // Only the chest model sees the cutout. Its residual is measured
        // against the same blacked-out input without mutating the shared crop.
        let input = if self.stage.spec().uses_rgb_cutout() {
            let cutout = mask_ref
                .preserved_512
                .as_ref()
                .context("missing clavicle cutout")?;
            let mut pixels = input.pixels().to_vec();
            for (rgb, &exclude) in pixels.chunks_exact_mut(3).zip(cutout.pixels()) {
                if exclude != 0.0 {
                    rgb.fill(0.0);
                }
            }
            Arc::new(SourceRgb::new(self.edge, self.edge, pixels)?)
        } else {
            input
        };
        trace_cpu_phase(self.stage, "source_resize", source_started, 0.0);
        Ok(Some(PreparedRoi {
            roi_idx,
            roi,
            rect,
            input,
            input_mask: None,
            mask_ref,
        }))
    }

    pub(super) fn gray_bypass(&self, cache: &mut Cache, item: &PreparedRoi) -> Result<bool> {
        // Going through the model grid first changes the dark-tail decision on thin gray strands.
        let sample = self.source(cache, item.rect, hair_gray::HIST)?;
        let ctx = cache
            .features
            .as_ref()
            .context("missing gray hair geometry")?;
        ctx.hair_gray_bypass(item.roi.slot, item.rect, sample.pixels())
    }

    pub(super) fn body_unify(
        &self,
        cache: &mut Cache,
        model: Option<&mut RetouchEndpointModel>,
        item: &PreparedRoi,
    ) -> Result<Option<Prediction>> {
        let Some(ref_roi) = cache
            .features
            .as_ref()
            .and_then(|ctx| ctx.body_skin_unify_ref_roi(item.roi.slot))
        else {
            return Ok(None);
        };
        let Some(ref_rect) = local_rect(cache, ref_roi)? else {
            return Ok(None);
        };
        let edge = self.edge;
        let ref_mask = roi_mask_cached_with_gate(cache, ref_roi, ref_rect, edge, false)?;
        if !ref_mask.any_nonzero {
            return Ok(None);
        }
        let ref_input = self.source(cache, ref_rect, edge)?;
        let m = model.context("retouch model missing for body_skin_unify stage")?;
        let prepare_started = Instant::now();
        let ort_before = m.inference_ms();
        // Independent body and face crops share the same discrete transform.
        let ctx = cache
            .features
            .as_ref()
            .context("missing body unification geometry")?;
        let upright = UprightRoi::new(edge, ctx.crop_orientation)?;
        let body_input = upright.input(item.masked_input(self.stage))?;
        let face_input = upright.input((&ref_input, &ref_mask.mask_512, None))?;
        let (body, skin, preserved) = body_input.planes();
        let (face, face_mask, _) = face_input.planes();
        let prepared = m.prepare_masked_with_ref(body, skin, face, face_mask, preserved)?;
        trace_cpu_phase(
            self.stage,
            "endpoint_prepare",
            prepare_started,
            m.inference_ms() - ort_before,
        );
        let mut delta = upright.to_canvas(prepared.endpoint().pixels());
        for (dst, src) in delta.iter_mut().zip(item.input.pixels()) {
            *dst -= src;
        }
        ctx.protect_body_unify(item.roi.slot, item.rect, edge, &mut delta, &|| {
            self.cancel.check()
        })?;
        Ok(Some(Prediction::Rgb(delta)))
    }
}

fn local_rect(cache: &Cache, roi: Roi) -> Result<Option<[u32; 4]>> {
    let [x, y] = cache
        .features
        .as_ref()
        .context("missing feature mask context")?
        .origin;
    let [l, t, r, b] = roi.rect;
    let rect = [
        l.saturating_sub(x),
        t.saturating_sub(y),
        r.saturating_sub(x).min(cache.base.width),
        b.saturating_sub(y).min(cache.base.height),
    ];
    Ok((rect[2] > rect[0] && rect[3] > rect[1]).then_some(rect))
}

// A duplicate pose can take the person probability while the face owns the neck.
// Recover only clipped neck interiors for inference. Blending retains the original mask.
fn jw_neck_input(
    context: &Context,
    slot: usize,
    [l, t, r, b]: [u32; 4],
    mask: &SourceMask,
) -> Result<Option<SourceMask>> {
    use pm_ai::body_parser::LocalToneSemantic as Sem;
    let subjects = &context.analysis.context;
    if subjects.faces.len() != 1 || subjects.poses.len() <= 1 || context.slot_faces[slot] < 0 {
        return Ok(None);
    }
    let (w, h) = (mask.width(), mask.height());
    let sx = (r - l) as f64 / w as f64;
    let sy = (b - t) as f64 / h as f64;
    let mut pixels = mask.pixels().to_vec();
    for (i, neck) in pixels.iter_mut().enumerate() {
        if *neck <= 0.5 || *neck >= 1.0 {
            continue;
        }
        let x = (l + context.origin[0]) as f64 + ((i % w) as f64 + 0.5) * sx - 0.5;
        let y = (t + context.origin[1]) as f64 + ((i / w) as f64 + 0.5) * sy - 0.5;
        let point = context.semantic_point(x, y);
        let at = |s, channel: Sem| point.mask(s, channel as usize);
        let owner = at(slot, Sem::WholePerson);
        if owner - *neck > 1.0 / 255.0 || at(slot, Sem::Clothes).max(at(slot, Sem::Hair)) >= 0.02 {
            continue;
        }
        let mut person = owner;
        for s in 0..context.slot_count() {
            if s == slot || context.slot_faces[s] >= 0 {
                continue;
            }
            if at(s, Sem::AllSkin)
                .max(at(s, Sem::Clothes))
                .max(at(s, Sem::Hair))
                >= 0.5
            {
                person = owner;
                break;
            }
            person = person.max(at(s, Sem::WholePerson));
        }
        if person > owner {
            *neck = person;
        }
    }
    Ok(Some(SourceMask::new(w, h, pixels)?))
}
