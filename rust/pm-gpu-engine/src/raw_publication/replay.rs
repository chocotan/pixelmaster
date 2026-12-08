use super::*;
use crate::aux::raw_denoise::{PreparedRaw,RawJobKey,RawResources,job::readback::Readback};
use budget::Ledger;
use spool::{AmountReader,ParentSpool};
use std::path::Path;

impl WgpuRenderEngine {
    /// V2 amount replay consumes accepted parent-owned cleaned evidence only.
    /// No executor, private job, fake batch or NN ticket exists on this path.
    pub fn prepare_raw_amount<'a>(
        &'a self,lineage:&SourceLineage,bridge:&HostTensorBridge,amount:f32,path:&Path,
        budget:&RawPublicationBudget,mut guard:impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        ensure!(amount.is_finite()&&(0.0..=1.0).contains(&amount),"invalid RAW amount");
        let evidence=lineage.evidence.clone();let plan=&evidence.plan;let epoch=lineage.epoch();
        evidence.residents.check_owner(plan,self,&budget.host)?;
        self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
        bridge.with_source_lineage(&epoch.transaction,||Ok(()))?;
        let memory=plan.memory_plan()?;
        // Acquire BEFORE entering replay; the accepted reader's charge stays live.
        let quota=budget.disk.reserve(path,memory.spool_bytes)?;
        let edge=plan.windows().next().context("empty RAW plan")?.extent;
        let mut spool=ParentSpool::new(quota,plan.descriptor(),edge.width.max(edge.height))?;
        let mut ledger=Ledger::new(self,&budget.host,&evidence.residents);ledger.reserve(&memory)?;
        let pass=RawDenoisePass::new(&self.context.device);
        let profile=scoped(&self.context,||plan.dcp().map(|p|dcp::DcpPass::new(&self.context.device,&self.context.queue,p.clone())).transpose())?;
        let mut cleaned=evidence.cleaned.lock().map_err(|_|anyhow!("RAW cleaned evidence poisoned"))?;
        let candidate=cleaned.candidate.as_mut().context("RAW cleaned evidence missing")?;
        ensure!(candidate.epoch()==plan.epoch(),"RAW lineage/model/source mismatch");
        let mut original=evidence.original.lock().map_err(|_|anyhow!("original RAW reader poisoned"))?;
        let expected=original.descriptor();
        let crop=plan.epoch().metadata.crop;
        ensure!(expected.extent==RenderExtent{width:crop[2],height:crop[3]}
            && expected.identity==(plan.epoch().raw.source_id,plan.epoch().raw.revision)
            && expected.encoding==pm_render_contract::SourceEncoding::LinearSrgb && expected.element_type==ElementType::F32,
            "RAW original reader lineage changed");
        let key=RawJobKey{source_id:epoch.raw.source_id,source_revision:epoch.raw.revision,ai_revision:epoch.transaction.ai_revision};
        for window in plan.windows() {
            self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
            bridge.with_source_lineage(&epoch.transaction,||Ok(()))?;
            let clean=read(candidate.cleaned(),window)?;
            self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
            ensure!(original.descriptor()==expected,"RAW original reader changed");
            let base=read(&mut **original,window)?;
            ensure!(original.descriptor()==expected,"RAW original reader changed");
            self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
            let prepared=PreparedRaw::new(plan.epoch().raw,&plan.epoch().metadata,
                [window.origin[0],window.origin[1],window.extent.width,window.extent.height])?;
            let r=prepared.resource_plan();
            let values=scoped(&self.context,|| {
                let mut resources=RawResources::new(&self.context.device,prepared.clone(),r.total_bytes)?;
                let staging=Readback::new(&self.context,r.readback_bytes)?;
                resources.begin(&self.context.device,&self.context.queue,key)?;
                let result=pass.blend_profiled_cleaned(&self.context.device,&self.context.queue,&mut resources,key,&clean,&base,amount,profile.as_ref())?;
                staging.read(&self.context,result,r.blended_bytes)
            })?;
            self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
            spool.write(window,&values)?;
        }
        spool.seal()?;drop(original);drop(cleaned);drop(profile);drop(ledger);
        self.check_raw_guard(lineage.accepted,epoch,&mut guard)?;
        bridge.with_source_lineage(&epoch.transaction,||Ok(()))?;
        let host=budget.host.reserve(prepare::source_host_bytes(plan.descriptor())?)?;
        let reader:SharedSourceReader=Arc::new(Mutex::new(Box::new(AmountReader{spool,_lineage:evidence.clone(),_host:host})));
        self.prepare_raw_reader(lineage.accepted,reader,evidence,epoch.clone(),None,amount,&mut guard)
    }
}
fn read(reader:&mut dyn SourceReader,w:SourceWindow)->Result<Vec<f32>> {
    let d=reader.descriptor();let count=w.byte_len(d)?/4;
    let mut values=Vec::new();values.try_reserve_exact(count)?;values.resize(count,0f32);
    reader.read_window(w,bytemuck::cast_slice_mut(&mut values))?;
    ensure!(reader.descriptor()==d&&values.iter().all(|v|v.is_finite()),"RAW replay reader changed/nonfinite");Ok(values)
}
fn scoped<T>(ctx:&crate::GpuContext,run:impl FnOnce()->Result<T>)->Result<T> {
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result=run();ctx.queue.submit([]);ctx.device.poll(wgpu::Maintain::Wait);
    let validation=pollster::block_on(ctx.device.pop_error_scope());let oom=pollster::block_on(ctx.device.pop_error_scope());
    result.and_then(|v|{ensure!(validation.is_none()&&oom.is_none(),"RAW replay GPU failure: {validation:?} {oom:?}");ctx.check()?;Ok(v)})
}
