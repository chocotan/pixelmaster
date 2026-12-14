use super::{
    compute::State,
    spool::{ByteBoundary, Spool},
    *,
};
use crate::export::{
    moisture_consumer::{ConsumerInputs, ConsumerPlan},
    moisture_pyramid::{PreMoistureWorking, PyramidPlan},
    portrait_checkpoint::{
        CheckpointPlan, MaskCanvasSourceReader, OriginalReference, PreparedCanvas,
    },
    portrait_dominant::{DominantInputs, DominantPlan},
    SourceReader,
};
use crate::passes::portrait_beauty::resource_plan::MaskCoverage;
use anyhow::{Context, Result};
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
        let mut working = ByteBoundary {
            spool: state.images[current]
                .as_mut()
                .context("missing PRE-MOISTURE working bytes")?,
            descriptor: epoch.pyramid.working_descriptor(),
        };
        let mut prepared = PreMoistureWorking::new(&mut working, epoch.pyramid.clone())?;
        let pyramid = PyramidPlan::new(epoch.pyramid.clone(), self.edge, &self.native.moisture)?
            .run(ctx, pool, &mut prepared, directory, ledger.clone(), |_| {
                inputs.verify(&self.epoch)?;
                guard(
                    &self.epoch,
                    StreamEvent::at(ordinal, "moisture pyramid", StreamPoint::GpuProgress, None),
                )
            })?;
        let mut source = ConsumerInputs {
            working: &mut working,
            mask: inputs.face_body,
            fields: Some(inputs.fields),
        };
        let mut consumer = ConsumerPlan::new(epoch.clone(), self.edge)?.run(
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
                kind: PlaneKind::RgbBytes,
            },
            self.edge,
            ledger,
        )?;
        let mut reader = consumer.working()?;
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
