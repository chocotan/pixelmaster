mod moisture_axes;
use moisture_axes::MoistureAxes;
use crate::passes::portrait_beauty::moisture::{MoistureParams, MoisturePlan};
use super::{
    compute::State,
    spool::{ByteBoundary, Spool},
    *,
};
use crate::export::{
    moisture_consumer::{ConsumerInputs, ConsumerPlan, VerifiedReader},
    moisture_pyramid::{PreMoistureWorking, PyramidPlan},
    portrait_checkpoint::{
        CheckpointPlan, MaskCanvasSourceReader, OriginalReference, PreparedCanvas,
    },
    portrait_dominant::{DominantInputs, DominantPlan},
    SourceDescriptor, SourceReader, SourceWindow,
};
use crate::passes::portrait_beauty::resource_plan::MaskCoverage;
use anyhow::{Context, Result};
/// Mirror the resident pass when gathering the four skin samples from the
/// source grid. Only the requested row of the atlas is read into scratch.
struct MoistureMask<'a> {
    face: &'a mut dyn VerifiedReader,
    guard: Option<&'a mut dyn VerifiedReader>,
    row: Vec<u8>,
    guard_body: bool,
}
impl VerifiedReader for MoistureMask<'_> {
    fn verify(&self) -> Result<()> {
        self.face.verify()?;
        if let Some(guard) = &self.guard {
            guard.verify()?;
            let a = guard.descriptor().extent;
            let b = self.face.descriptor().extent;
            anyhow::ensure!(a.width == b.width && (a.height == b.height || a.height == 2*b.height),
                "stream moisture guard extent mismatch");
        }
        Ok(())
    }
}
impl SourceReader for MoistureMask<'_> {
    fn descriptor(&self) -> SourceDescriptor { self.face.descriptor() }
    fn read_window(&mut self, window: SourceWindow, dst: &mut [u8]) -> Result<()> {
        self.face.read_window(window, dst)?;
        for skin in dst.chunks_exact_mut(4) {
            skin[3] = skin[2]; // separate face veto from body fringe protection
        }
        if let Some(guard) = &mut self.guard {
            self.row.resize(dst.len(), 0);
            guard.read_window(window, &mut self.row)?;
            for (skin, limit) in dst.chunks_exact_mut(4).zip(self.row.chunks_exact(4)) {
                // Integer equivalent of guarded_mask in s3_moisture_up.
                let allowed = skin[0].min(limit[0]);
                let margin = (skin[0] - allowed).min(200u8.saturating_sub(allowed));
                skin[0] = allowed.saturating_sub((margin + 2) / 5);
            }
            let h = self.face.descriptor().extent.height;
            if self.guard_body && guard.descriptor().extent.height == 2*h {
                let mut body = window;
                body.origin[1] += h;
                guard.read_window(body, &mut self.row)?;
                for (skin, limit) in dst.chunks_exact_mut(4).zip(self.row.chunks_exact(4)) {
                    skin[2] = skin[2].min(limit[0].saturating_mul(2));
                }
            }
        }
        Ok(())
    }
}
impl PortraitStreamPlan {
    pub(super) fn checkpoint(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        state: &mut State,
        inputs: &StreamInputs<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        guard: &mut impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        if state.checkpoint.is_some() {
            return Ok(());
        }
        let [source, mask, ..] = self.native.references();
        let (left, right) = state.images.split_at_mut(mask);
        let source = left[source]
            .as_mut()
            .context("missing ORIGINAL prepared byte source")?;
        let mask = right[0]
            .as_mut()
            .context("missing prepared native mask source")?;
        let mut original = ByteBoundary {
            spool: source,
            descriptor: self.epoch.prepared.descriptor(false),
        };
        let mut masks = ByteBoundary {
            spool: mask,
            descriptor: self.epoch.prepared.descriptor(true),
        };
        let mask = MaskCanvasSourceReader::new(&mut masks, &self.epoch.prepared)?;
        let mut prepared = PreparedCanvas::new(&mut original, mask, self.epoch.prepared.clone())?;
        let plan = CheckpointPlan::new(
            self.epoch.prepared.clone(),
            self.edge,
            MaskCoverage::Present,
        )?;
        state.checkpoint = Some(plan.run(ctx, pool, &mut prepared, directory, ledger, |_| {
            inputs.verify(&self.epoch)?;
            guard(
                &self.epoch,
                StreamEvent::at(
                    usize::MAX,
                    "original references",
                    StreamPoint::GpuProgress,
                    None,
                ),
            )
        })?);
        Ok(())
    }
    pub(super) fn dominant(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        state: &mut State,
        inputs: &StreamInputs<'_>,
        ledger: Arc<dyn CheckpointLedger>,
        guard: &mut impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        if state.dominant.is_some() {
            return Ok(());
        }
        let mut masks = ByteBoundary {
            spool: state.images[self.native.references()[1]]
                .as_mut()
                .context("missing native prepared masks")?,
            descriptor: self.epoch.prepared.descriptor(true),
        };
        let mut source = DominantInputs::new(
            state
                .checkpoint
                .as_mut()
                .context("dominant needs ORIGINAL Regional checkpoint")?,
            &mut masks,
            &self.epoch.prepared,
        )?;
        state.dominant = Some(DominantPlan::with_arithmetic(
            self.epoch.prepared.clone(),
            crate::passes::portrait_beauty::NativeArithmetic::CanonicalSse41,
        )?.run(
            ctx,
            pool,
            &mut source,
            ledger,
            |_| {
                inputs.verify(&self.epoch)?;
                guard(
                    &self.epoch,
                    StreamEvent::at(
                        usize::MAX,
                        "global dominant",
                        StreamPoint::GpuProgress,
                        None,
                    ),
                )
            },
        )?);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moisture(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        state: &mut State,
        inputs: &mut StreamInputs<'_>,
        current: usize,
        output: usize,
        ordinal: usize,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        guard: &mut impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let epoch = self
            .epoch
            .moisture
            .as_ref()
            .context("complete moisture consumer epoch missing")?;
        let axes = self.native.moisture.orientation;
        let mut display_bytes = ByteBoundary {
            spool: state.images[current]
                .as_mut()
                .context("missing PRE-MOISTURE working bytes")?,
            descriptor: epoch.pyramid.working_descriptor(),
        };
        // Only the window layout changes. Keep the original provenance pins,
        // mask coordinates and outer stream epoch through every verification.
        let mut working = MoistureAxes::source(&mut display_bytes, axes);
        let mut epoch = epoch.clone();
        let transposed;
        let native = if axes & 4 != 0 {
            epoch.pyramid.prepared.key.canvas.swap(0, 1);
            let [w, h] = epoch.pyramid.prepared.key.canvas;
            let fields = epoch.fields.as_mut().context("missing moisture source fields")?;
            std::mem::swap(&mut fields.extent.width, &mut fields.extent.height);
            let [face_amount, body_amount] = epoch.amount_bits.map(f32::from_bits);
            let params = MoistureParams { face_amount, body_amount, ..Default::default() };
            transposed = MoisturePlan::new(w, h, &params, MaskCoverage::Present)?;
            &transposed
        } else {
            &self.native.moisture
        };
        let mut prepared = PreMoistureWorking::new(&mut working, epoch.pyramid.clone())?;
        let pyramid = PyramidPlan::new(epoch.pyramid.clone(), self.edge, native)?
            .run(ctx, pool, &mut prepared, directory, ledger.clone(), |_| {
                inputs.verify(&self.epoch)?;
                guard(
                    &self.epoch,
                    StreamEvent::at(ordinal, "moisture pyramid", StreamPoint::GpuProgress, None),
                )
            })?;
        let mut mask = MoistureMask {
            face: inputs.face_body,
            guard_body: self.native.params().moisturize[1] > 0.,
            row: Vec::new(),
            guard: if self.native.uses_moisture_guard() {
                Some(&mut **inputs.hlf_mask.as_mut().context("missing moisture guard")?)
            } else { None },
        };
        let mut source_fields = MoistureAxes::source(inputs.fields, axes);
        let mut source = ConsumerInputs {
            working: &mut working,
            mask: &mut mask,
            fields: Some(&mut source_fields),
        };
        let mut consumer = ConsumerPlan::new(epoch, self.edge)?.for_composition().run(
            ctx,
            pool,
            pyramid,
            &mut source,
            directory,
            ledger.clone(),
            |_, event| {
                guard(
                    &self.epoch,
                    StreamEvent::at(ordinal, event.entry, StreamPoint::GpuProgress, event.window),
                )
            },
        )?;
        let mut result = Spool::create(
            &directory.join(format!("s3-{output:03}-moisture.rgba")),
            PlaneDescriptor {
                image: output,
                extent: self.epoch.source.extent,
                kind: PlaneKind::SkinRgba,
            },
            self.edge,
            ledger,
        )?;
        let mut canonical = consumer.working()?;
        let mut reader = MoistureAxes::display(&mut canonical, axes);
        for core in self.windows() {
            let mut bytes = vec![0; core.extent.pixels() as usize * 4];
            reader.read_window(core, &mut bytes)?;
            guard(
                &self.epoch,
                StreamEvent {
                    ordinal,
                    entry: "moisture finish",
                    point: StreamPoint::AfterGpu,
                    window: Some(core),
                    image: Some(output),
                    bytes: Some(&bytes),
                },
            )?;
            result.write_next(core, &bytes)?;
            state.stats.tiles += 1;
        }
        result.seal()?;
        drop(reader);
        drop(consumer);
        inputs.verify(&self.epoch)?;
        state.images[output] = Some(result);
        Ok(())
    }
}
pub(super) fn reference_kind(refs: [usize; 8], image: usize) -> Option<OriginalReference> {
    refs[4..].iter().position(|i| *i == image).map(|i| {
        [
            OriginalReference::Fine,
            OriginalReference::Coarse,
            OriginalReference::Regional,
            OriginalReference::Wide,
        ][i]
    })
}
