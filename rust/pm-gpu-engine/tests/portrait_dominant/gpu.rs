use super::*;
use crate::{
    export::{
        portrait_checkpoint::{
            CheckpointCandidate, CheckpointEpoch, CheckpointMemory, CheckpointPlan,
            MaskCanvasSourceReader, OriginalReference, PreparedCanvas,
        },
        SourceDescriptor, SourceReader, SourceWindow,
    },
    passes::portrait_beauty::{correction::CorrectionKey, resource_plan::MaskCoverage},
    texture_pool::DEFAULT_TEXTURE_BUDGET,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
#[path = "failures.rs"]
mod failures;
#[path = "whole.rs"]
mod whole;
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/portrait-dominant")
}
fn epoch(w: u32, h: u32) -> CheckpointEpoch {
    CheckpointEpoch {
        key: CorrectionKey {
            source_id: 91,
            source_revision: 3,
            mask_revision: 5,
            geometry_revision: 2,
            repair_revision: 0,
            canvas: [w, h],
        },
        analysis_revision: 7,
        prepared_revision: 4,
        mip_level: 0,
        mip_revision: 3,
        mip_extent: RenderExtent {
            width: w,
            height: h,
        },
    }
}
struct Reader {
    descriptor: SourceDescriptor,
    bytes: Vec<u8>,
    stride: usize,
    reads: u64,
    fail: Option<u64>,
    stale: Option<u64>,
}
impl Reader {
    fn new(descriptor: SourceDescriptor, bytes: &[u8]) -> Self {
        let row = descriptor.extent.width as usize * 4;
        let stride = row + 9;
        let mut padded = vec![0xab; stride * descriptor.extent.height as usize];
        for (src, dst) in bytes.chunks_exact(row).zip(padded.chunks_exact_mut(stride)) {
            dst[..row].copy_from_slice(src);
        }
        Self {
            descriptor,
            bytes: padded,
            stride,
            reads: 0,
            fail: None,
            stale: None,
        }
    }
}
impl SourceReader for Reader {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, out: &mut [u8]) -> Result<()> {
        w.validate(self.descriptor.extent)?;
        ensure!(out.len() == w.extent.pixels() as usize * 4, "QA read size");
        self.reads += 1;
        ensure!(self.fail != Some(self.reads), "injected I/O");
        for (dy, row) in out
            .chunks_exact_mut(w.extent.width as usize * 4)
            .enumerate()
        {
            let start = (w.origin[1] as usize + dy) * self.stride + w.origin[0] as usize * 4;
            row.copy_from_slice(&self.bytes[start..start + row.len()]);
        }
        if self.stale == Some(self.reads) {
            self.descriptor.identity.1 += 1;
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct State {
    host: u64,
    disk: u64,
    host_limit: u64,
    disk_limit: u64,
    reserves: u64,
    releases: u64,
}
struct Ledger(Mutex<State>);
impl Ledger {
    fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(State {
            host: 1 << 20,
            disk: 0,
            host_limit: 256 << 20,
            disk_limit: 4 << 30,
            reserves: 0,
            releases: 0,
        })))
    }
    fn state(&self) -> State {
        *self.0.lock().unwrap()
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        let mut s = self.0.lock().unwrap();
        ensure!(
            s.host + m.host_bytes <= s.host_limit && s.disk + m.spool_bytes <= s.disk_limit,
            "same caller host/disk quota"
        );
        s.host += m.host_bytes;
        s.disk += m.spool_bytes;
        s.reserves += 1;
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        let mut s = self.0.lock().unwrap();
        s.host -= m.host_bytes;
        s.disk -= m.spool_bytes;
        s.releases += 1;
    }
}
fn checkpoint(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    e: &CheckpointEpoch,
    source: &[u8],
    masks: &[u8],
    dir: &Path,
    ledger: Arc<Ledger>,
) -> Result<CheckpointCandidate> {
    let mut s = Reader::new(e.descriptor(false), source);
    let mut m = Reader::new(e.descriptor(true), masks);
    let mut input =
        PreparedCanvas::new(&mut s, MaskCanvasSourceReader::new(&mut m, e)?, e.clone())?;
    fs::create_dir_all(dir)?;
    CheckpointPlan::new(e.clone(), 256, MaskCoverage::Present)?.run(
        ctx,
        pool,
        &mut input,
        dir,
        ledger,
        |current| e.require(current),
    )
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "real GPU + CURRENT Native JIT; own frozen Task98 runner"]
fn actual_public_sparse_matches_whole_gpu_and_current_native() -> Result<()> {
    let out = root();
    let ctx = GpuContext::new()?;
    ensure!(ctx.identity.name.contains("5090"), "select RTX5090");
    let whole = whole::Whole::new(&ctx)?;
    let mut reports = Vec::new();
    let mut total_reads = 0;
    for line in fs::read_to_string(out.join("cases.tsv"))?.lines() {
        let parts: Vec<_> = line.split_whitespace().collect();
        let name = parts[0];
        let w = parts[1].parse()?;
        let h = parts[2].parse()?;
        let e = epoch(w, h);
        let dir = out.join(name);
        let source = fs::read(dir.join("prepared.rgba8"))?;
        let mask = fs::read(dir.join("mask.rgba8"))?;
        let ledger = Ledger::new();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_assets(8 << 20)?;
        let mut cp = checkpoint(
            &ctx,
            &mut pool,
            &e,
            &source,
            &mask,
            &dir.join("private"),
            ledger.clone(),
        )?;
        let full = SourceWindow {
            origin: [0, 0],
            extent: e.descriptor(false).extent,
        };
        let mut regional = vec![0; full.extent.pixels() as usize * 4];
        cp.reference(OriginalReference::Regional)
            .unwrap()
            .read_window(full, &mut regional)?;
        ensure!(
            regional == fs::read(dir.join("regional.native.rgba8"))?,
            "{name}: original Regional itself differs; no reference bytes may replace it"
        );
        let expected = whole.run(&ctx, &mut pool, [w, h], &regional, &mask)?;
        let mut masks = Reader::new(e.descriptor(true), &mask);
        let mut input = DominantInputs::new(&mut cp, &mut masks, &e)?;
        let plan = DominantPlan::new(e.clone())?;
        let target = plan.run(&ctx, &mut pool, &mut input, ledger.clone(), |current| {
            e.require(current)
        })?;
        ensure!(
            target.value().bytes() == expected.as_slice(),
            "{name}: sparse/whole GPU not bit exact"
        );
        ensure!(
            masks.reads == 144,
            "{name}: gathered more than 144 mask points"
        );
        total_reads += masks.reads;
        let native = floats(&fs::read(dir.join("dominant.native.f32"))?);
        let values = target.value().values();
        let mut max_abs = 0f64;
        let mut max_ulp = 0u32;
        let mut different = 0;
        for (a, b) in values.iter().zip(&native) {
            ensure!(
                a.is_finite() && b.is_finite(),
                "nonfinite Native comparison"
            );
            max_abs = max_abs.max(f64::from((a - b).abs()));
            max_ulp = max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
            different += usize::from(a.to_bits() != b.to_bits());
        }
        fs::write(dir.join("dominant.gpu.f32"), target.value().bytes())?;
        fs::write(dir.join("dominant.whole.f32"), &expected)?;
        let gpu = super::gpu::DominantGpu::new(&ctx)?;
        let m = plan.memory_plan();
        pool.reserve_pipeline_assets(m.buffer_bytes)?;
        let points = gpu.coordinates(&ctx, [w, h], &mut || ctx.check())?;
        pool.reserve_pipeline_assets(0)?;
        ensure!(
            bytemuck::cast_slice::<[u32; 2], u8>(&points)
                == fs::read(dir.join("points.native.u32"))?,
            "{name}: global point positions differ"
        );
        fs::write(dir.join("points.gpu.u32"), bytemuck::cast_slice(&points))?;
        let held = ledger.state().host;
        drop(cp);
        ensure!(
            ledger.state().disk == 0
                && ledger.state().host == (1 << 20) + plan.memory_plan().host_bytes,
            "target host lease was lost when input checkpoint dropped"
        );
        target.accept(&ctx, &e, |accepted| {
            ensure!(
                ledger.state().host == (1 << 20) + plan.memory_plan().host_bytes,
                "accepted target lost host charge"
            );
            drop(accepted);
            Ok(())
        })?;
        ensure!(
            ledger.state().host == 1 << 20
                && ledger.state().reserves == ledger.state().releases
                && pool.allocated_bytes() == 8 << 20,
            "{name}: lifetime/pool leak"
        );
        reports.push(format!("{{\"case\":\"{name}\",\"width\":{w},\"height\":{h},\"native_different_floats\":{different},\"native_max_abs\":{max_abs},\"native_max_ulp\":{max_ulp},\"whole_sparse_bit_exact\":true,\"mask_point_reads\":144,\"host_with_checkpoint_and_target\":{held},\"pool_peak_bytes\":{}}}",pool.peak_allocated_bytes()));
        eprintln!("dominant {name}: whole/sparse bits exact; Native different={different} maxAbs={max_abs} maxULP={max_ulp}");
    }
    ensure!(reports.len() >= 24, "need 24 Native cases");
    let epoch = epoch(10000, 10000);
    let plan = DominantPlan::new(epoch)?;
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    pool.reserve_pipeline_assets(plan.memory_plan().buffer_bytes)?;
    let gpu = super::gpu::DominantGpu::new(&ctx)?;
    let points = gpu.coordinates(&ctx, [10000, 10000], &mut || ctx.check())?;
    ensure!(
        bytemuck::cast_slice::<[u32; 2], u8>(&points)
            == fs::read(out.join("100mp-descriptor-only.native.u32"))?,
        "100MP descriptor point mismatch"
    );
    fs::write(
        out.join("100mp-descriptor-only.gpu.u32"),
        bytemuck::cast_slice(&points),
    )?;
    fs::write(out.join("gpu-report.json"),format!("{{\"gpu\":\"{}\",\"scope\":\"ORIGINAL Regional global dominant only; Native float differences reported without invented tolerance\",\"cases_count\":{},\"mask_point_reads\":{total_reads},\"descriptor_100mp_points_only\":144,\"full_100mp_image_processed\":false,\"cases\":[{}]}}",ctx.identity.name,reports.len(),reports.join(",")))?;
    Ok(())
}
