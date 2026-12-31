//! Public repair transactions: keep the source/accepted epoch locked through GPU completion and commit.
use crate::{aux::repair::*, sidecars::repair::Patch, *};
use anyhow::{ensure, Context};
use pm_render_contract::{RemoveDiagnostic, RemoveOperation};
#[cfg(test)]
#[path = "../tests/repair_product/rollback.rs"]
mod tests;

impl WgpuRenderEngine {
    pub fn repair_state(&self) -> Result<(u64, u64, u64)> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        let e = inner.sidecars.repair_epoch()?;
        Ok((e.source_id, e.source_revision, e.inpaint_revision))
    }
    pub fn set_repair_strength(&self, value: f32) -> Result<()> {
        ensure!(
            value.is_finite() && (0.0..=100.0).contains(&value),
            "invalid repair strength"
        );
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        inner.sidecars.set_repair_strength(value)
    }
    pub fn inpaint_patches_snapshot(&self) -> Result<Vec<Patch>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        inner.sidecars.repair_epoch()?;
        Ok(inner.sidecars.repair_snapshot())
    }
    pub fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<Patch>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        inner.sidecars.repair_epoch()?;
        Ok(inner.sidecars.automatic_snapshot())
    }
    pub fn replace_inpaint_patches(&self, expected: RepairEpoch, patches: &[Patch]) -> Result<u64> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        let s = inner.source.as_ref().context("repair requires source")?;
        let extent = [s.width, s.height];
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_repairs(&self.context, pool, expected, extent, patches)
    }
    pub fn replace_automatic_inpaint_patches(&self, patches: &[([u32; 4], &[u8])]) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        let s = inner.source.as_ref().context("repair requires source")?;
        let extent = [s.width, s.height];
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_automatic(&self.context, pool, extent, patches)
    }
    pub fn remove_patch(&self, operation: &RemoveOperation) -> Result<Vec<u8>> {
        self.repair_evaluate(RepairTask::Patch(operation.clone()), None)
    }
    pub fn remove_scores(&self, operation: &RemoveOperation) -> Result<[f32; 48]> {
        let bytes = self.repair_evaluate(RepairTask::Scores(operation.clone()), None)?;
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        values
            .try_into()
            .map_err(|_| anyhow!("incomplete repair score readback"))
    }
    pub fn remove_diagnostics(
        &self,
        operation: &RemoveDiagnostic,
        input: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        self.repair_evaluate(
            if operation.visualize {
                RepairTask::Visualize(operation.clone())
            } else {
                RepairTask::Dust(operation.clone())
            },
            input,
        )
    }
    pub fn repaired_source_preview(&self, rect: [u32; 4]) -> Result<Vec<u8>> {
        self.context.check()?;
        let mut inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        let source=inner.source.as_ref().context("preview requires original source")?;
        let [x,y,w,h]=rect;pm_render_contract::RenderExtent::preview(w,h)?;
        ensure!(x<source.width&&y<source.height&&w<=source.width-x&&h<=source.height-y,"repaired preview outside source");
        let mut out=Vec::new();out.try_reserve_exact(w as usize*h as usize*4)?;out.resize(w as usize*h as usize*4,0);
        for top in (0..h).step_by(1024) {for left in (0..w).step_by(1024) {
            let width=(w-left).min(1024);let height=(h-top).min(1024);
            let tile=evaluate(&self.context,&mut inner,RepairTask::Preview([x+left,y+top,width,height]),None)?;
            for row in 0..height as usize {let dest=((top as usize+row)*w as usize+left as usize)*4;
                let start=row*width as usize*4;out[dest..dest+width as usize*4].copy_from_slice(&tile[start..start+width as usize*4]);}
        }}Ok(out)
    }
    fn repair_evaluate(&self, task: RepairTask, input: Option<&[u8]>) -> Result<Vec<u8>> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        evaluate(&self.context, &mut inner, task, input)
    }
    pub fn apply_remove_operation(&self, operation: &RemoveOperation) -> Result<u64> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU state poisoned"))?;
        let expected = inner.sidecars.repair_epoch()?;
        let bytes = evaluate(
            &self.context,
            &mut inner,
            RepairTask::Patch(operation.clone()),
            None,
        )?;
        ensure!(
            inner.sidecars.repair_epoch()? == expected,
            "stale GPU repair completion"
        );
        let patches = inner.sidecars.repair_append(operation.rect, bytes)?;
        let s = inner.source.as_ref().unwrap();
        let extent = [s.width, s.height];
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_repairs(&self.context, pool, expected, extent, &patches)
    }
}
fn reserve_work(inner: &mut Inner, bytes: u64) -> Result<u64> {
    let old = inner.sidecars.gpu_bytes();
    if inner.pool.reserve_sidecars(old + bytes).is_ok() {
        return Ok(old);
    }
    let Inner {
        pool,
        graph,
        core,
        staging,
        source,
        sidecars,
        ..
    } = inner;
    graph.clear(pool);
    if let Some(core) = core {
        core.clear(pool);
    }
    staging.trim();
    pool.reserve_staging(0)?;
    if let Some(source) = source {
        source.release_mips(pool);
    }
    sidecars.trim(pool)?;
    pool.trim(true);
    let old = sidecars.gpu_bytes();
    pool.reserve_sidecars(old + bytes)?;
    Ok(old)
}
fn evaluate(
    ctx: &GpuContext,
    inner: &mut Inner,
    task: RepairTask,
    display: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let epoch = inner.sidecars.repair_epoch()?;
    let source = inner.source.as_ref().context("repair requires original")?;
    let prepared = PreparedRepair::new(epoch, [source.width, source.height], task)?;
    let plan = prepared.resource_plan();
    let old = reserve_work(inner, plan.total_bytes)?;
    let result = (|| {
        let source = inner.source.as_ref().unwrap();
        let read_error = std::sync::Mutex::new(None);
        let reader = |x, y| match source.try_pixel(x,y) {
            Ok(pixel)=>pixel,
            Err(error)=>{ *read_error.lock().unwrap_or_else(|p|p.into_inner())=Some(error); [0.;4] }
        };
        let linear = LinearSource::from_reader(epoch, source.width, source.height, &reader)?;
        let host = inner.sidecars.repair_host();
        let accepted = host
            .as_ref()
            .map(|h| {
                AcceptedRepairs::new(
                    epoch,
                    h.mapping_descriptor(epoch.source_id, epoch.inpaint_revision)?,
                    &h.bytes,
                )
            })
            .transpose()?;
        let gathered = gather(
            &prepared,
            &linear,
            accepted.as_ref(),
            display,
            plan.total_bytes,
        )?;
        if let Some(error)=read_error.into_inner().unwrap_or_else(|p|p.into_inner()) { return Err(error); }
        let buffers: Vec<_> = plan
            .buffers()
            .into_iter()
            .map(|size| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("budgeted repair work"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let resources = RepairBuffers {
            gather: &buffers[0],
            points: &buffers[1],
            scratch: [&buffers[2], &buffers[3], &buffers[4]],
            output: &buffers[5],
        };
        let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("budgeted repair result"),
            size: plan.readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass = RepairPass::new_cached(&ctx.device, ctx.pipeline_cache());
        ctx.check()?;
        upload_inputs(
            &ctx.queue,
            &prepared,
            &resources,
            &gathered,
            plan.total_bytes,
        )?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode(
            &ctx.device,
            &mut encoder,
            &prepared,
            epoch,
            &resources,
            plan.total_bytes,
        )?;
        encoder.copy_buffer_to_buffer(resources.output, 0, &read, 0, plan.readback_bytes);
        ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        ctx.check()?;
        let bytes = read.slice(..).get_mapped_range().to_vec();
        read.unmap();
        ensure!(
            inner.sidecars.repair_epoch()? == epoch,
            "repair completion belongs to stale source"
        );
        Ok(bytes)
    })();
    ctx.queue.submit([]);
    ctx.device.poll(wgpu::Maintain::Wait);
    inner.pool.reserve_sidecars(old)?;
    result
}
