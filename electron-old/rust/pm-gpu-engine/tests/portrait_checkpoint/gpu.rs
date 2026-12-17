use super::*;
use crate::{
    export::{SourceDescriptor, SourceReader, SourceWindow},
    passes::portrait_beauty::{resource_plan::MaskCoverage, surface_plan::SurfaceImage},
    texture_pool::DEFAULT_TEXTURE_BUDGET,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{
    fs,
    path::{Path, PathBuf},
};
#[path = "failures.rs"]
mod failures;
#[path = "reference.rs"]
mod reference;
fn root() -> PathBuf {
    std::env::var_os("PM_CHECKPOINT_QA_DIR").map(PathBuf::from).unwrap_or_else(||
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/portrait-checkpoint"))
}
fn epoch(w: u32, h: u32) -> CheckpointEpoch {
    CheckpointEpoch {
        key: crate::passes::portrait_beauty::correction::CorrectionKey {
            source_id: 13,
            source_revision: 7,
            mask_revision: 9,
            geometry_revision: 3,
            repair_revision: 0,
            canvas: [w, h],
        },
        analysis_revision: 8,
        prepared_revision: 11,
        mip_level: 0,
        mip_revision: 4,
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
    fn new(descriptor: SourceDescriptor, tight: &[u8], padding: usize) -> Self {
        let row = descriptor.extent.width as usize * 4;
        let stride = row + padding;
        let mut bytes = vec![0xcd; stride * descriptor.extent.height as usize];
        for (input, output) in tight.chunks_exact(row).zip(bytes.chunks_exact_mut(stride)) {
            output[..row].copy_from_slice(input);
        }
        Self {
            descriptor,
            bytes,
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
        ensure!(out.len() == w.extent.pixels() as usize * 4, "bad QA gather");
        self.reads += 1;
        ensure!(self.fail != Some(self.reads), "injected source I/O failure");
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
struct Ledger {
    state: std::sync::Mutex<LedgerState>,
    cleanup_paths: std::sync::Mutex<Vec<PathBuf>>,
}
#[derive(Clone, Copy)]
struct LedgerState {
    live: u64,
    limit: u64,
    disk: u64,
    live_disk: u64,
    reserves: u64,
    releases: u64,
}
impl Ledger {
    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            state: std::sync::Mutex::new(LedgerState {
                live: 1 << 20,
                limit: 256 << 20,
                disk: 4 << 30,
                live_disk: 0,
                reserves: 0,
                releases: 0,
            }),
            cleanup_paths: std::sync::Mutex::new(Vec::new()),
        })
    }
    fn state(&self) -> LedgerState {
        *self.state.lock().unwrap()
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        ensure!(
            state.live + m.host_bytes <= state.limit
                && state.live_disk + m.spool_bytes <= state.disk,
            "caller host/disk budget"
        );
        state.live += m.host_bytes;
        state.live_disk += m.spool_bytes;
        state.reserves += 1;
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        for path in self.cleanup_paths.lock().unwrap().iter() {
            assert!(
                !path.exists(),
                "ledger released before owned spool cleanup: {}",
                path.display()
            );
        }
        let mut state = self.state.lock().unwrap();
        state.live -= m.host_bytes;
        state.live_disk -= m.spool_bytes;
        state.releases += 1;
    }
}
#[test]
fn unverified_cleanup_preserves_foreign_file() -> Result<()> {
    let dir = failures::directory("unverified-platform-policy")?;
    let path = dir.join("private.rgba8");
    let moved = dir.join("moved-private.rgba8");
    fs::write(&path, b"owned bytes")?;
    let file = fs::File::open(&path)?;
    fs::rename(&path, &moved)?;
    fs::write(&path, b"foreign accepted data")?;
    assert!(!super::spool::unverified_cleanup(&file, &path));
    assert_eq!(fs::read(&path)?, b"foreign accepted data");
    assert_eq!(fs::read(&moved)?, b"owned bytes");
    drop(file);
    fs::remove_file(path)?;
    fs::remove_file(moved)?;
    fs::remove_dir(dir)?;
    Ok(())
}
#[cfg(all(unix,not(target_os="linux")))]
#[test]
fn failed_spool_cleanup_retains_disk_charge() -> Result<()> {
    let dir = failures::directory("unverified-owned-reservation")?;
    let path = dir.join("private.rgba8");
    let moved = dir.join("moved-owned.rgba8");
    let e = epoch(2, 2);
    let memory = CheckpointPlan::new(e.clone(), 1, MaskCoverage::Present)?.memory_plan()?;
    let ledger = Ledger::new();
    ledger.reserve(&memory)?;
    let reservation = std::sync::Arc::new(super::Reservation {
        ledger: ledger.clone(),
        memory: memory.clone(),
        cleanup_failed: std::sync::atomic::AtomicBool::new(false),
    });
    let spool = ByteSpool::create(&path, e.descriptor(false), 1, Some(reservation.clone()))?;
    fs::rename(&path, &moved)?;
    fs::write(&path, b"foreign accepted data")?;
    drop(spool);
    drop(reservation);
    assert_eq!(fs::read(&path)?, b"foreign accepted data");
    assert_eq!(ledger.state().live_disk, memory.spool_bytes);
    assert_eq!(ledger.state().releases, 0);
    fs::remove_file(path)?;
    fs::remove_file(moved)?;
    ledger.release(&memory); // Explicit caller reconciliation after removing its orphan.
    assert_eq!(ledger.state().live_disk, 0);
    fs::remove_dir(dir)?;
    Ok(())
}
fn tight(reader: &mut dyn SourceReader, w: SourceWindow) -> Result<Vec<u8>> {
    let mut bytes = vec![0; w.extent.pixels() as usize * 4];
    reader.read_window(w, &mut bytes)?;
    Ok(bytes)
}
fn metric(a: &[u8], b: &[u8]) -> (u8, f64) {
    assert_eq!(a.len(), b.len());
    let mut max = 0u8;
    let mut sum = 0f64;
    let mut n = 0u64;
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        if i % 4 == 3 {
            assert_eq!(a, b);
            continue;
        }
        let d = a.abs_diff(b);
        max = max.max(d);
        sum += f64::from(d).powi(2);
        n += 1;
    }
    (
        max,
        if sum == 0. {
            999.
        } else {
            10. * (255f64.powi(2) / (sum / n as f64)).log10()
        },
    )
}
#[test]
#[ignore = "real selected Vulkan GPU and current Native JIT oracle; use ml/tools/verify_portrait_checkpoint.sh"]
fn real_native_and_unchanged_whole_gpu_match_every_window_stage() -> Result<()> {
    ensure!(
        std::env::var("PM_GPU_INDEX").as_deref() == Ok("0"),
        "select PM_GPU_INDEX=0 explicitly"
    );
    let out = root();
    ensure!(
        out.join("native-manifest.json").is_file(),
        "prepare Native checkpoint evidence first"
    );
    let ctx = GpuContext::new()?;
    ensure!(
        ctx.identity.name.contains("5090"),
        "expected real RTX5090, got {}",
        ctx.identity.name
    );
    fs::write(out.join("actual-window.wgsl"), actual_shader_source()?)?;
    let whole = reference::WholeGpu::new(&ctx)?;
    let windows = super::gpu::WindowGpu::new(&ctx)?;
    let mut reports = Vec::new();
    let mut cases = 0;
    let mut stage_count = 0;
    for line in fs::read_to_string(out.join("cases.tsv"))?.lines() {
        let p: Vec<_> = line.split_whitespace().collect();
        let name = p[0];
        let w = p[1].parse::<u32>()?;
        let h = p[2].parse::<u32>()?;
        let edge = p[3].parse::<u32>()?;
        let e = epoch(w, h);
        let plan = CheckpointPlan::new(e.clone(), edge, MaskCoverage::Present)?;
        let memory = plan.memory_plan()?;
        let directory = out.join(name);
        let source = fs::read(directory.join("prepared.rgba8"))?;
        let masks = fs::read(directory.join("mask.rgba8"))?;
        let full = SourceWindow {
            origin: [0, 0],
            extent: e.descriptor(false).extent,
        };
        let mut images: [Option<Vec<u8>>; 8] = std::array::from_fn(|_| None);
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_assets(8 << 20)?;
        pool.reserve_pipeline_assets(memory.buffer_bytes + 4096)?;
        let mut stage_rows = Vec::new();
        for (index, stage) in plan.stages().iter().enumerate() {
            let id = stage.source.unwrap_or(if stage.entry == "skin_reference" {
                SurfaceImage::Coarse
            } else {
                SurfaceImage::Regional
            });
            let input = if id == SurfaceImage::Source {
                &source
            } else {
                images[id as usize].as_ref().unwrap()
            };
            let expected = whole.stage(&ctx, [w, h], stage, input, &masks)?;
            let native = fs::read(directory.join(format!("stage-{index}.native.rgba8")))?;
            let (max, psnr) = metric(&expected, &native);
            ensure!(
                max <= 1 && psnr >= 52.,
                "{name} stage {index} {} Native max={max} psnr={psnr}",
                stage.entry
            );
            if stage.entry != "skin_wide" {
                ensure!(max == 0, "integer Native stage must be exact");
            }
            let mut input_reader = Reader::new(e.descriptor(false), input, 13);
            let mut mask_reader = Reader::new(e.descriptor(true), &masks, 7);
            let mut assembled = vec![0; expected.len()];
            for core in plan.windows() {
                let window = plan.input_window(stage, core)?;
                let bytes = tight(&mut input_reader, window)?;
                let mask = if stage.entry == "triangular" {
                    None
                } else {
                    Some(tight(&mut mask_reader, window)?)
                };
                let result = windows.render(
                    &ctx,
                    &mut pool,
                    stage,
                    [w, h],
                    core,
                    window,
                    &bytes,
                    mask.as_deref(),
                    &mut || ctx.check(),
                )?;
                for (dy, row) in result
                    .chunks_exact(core.extent.width as usize * 4)
                    .enumerate()
                {
                    let start =
                        ((core.origin[1] as usize + dy) * w as usize + core.origin[0] as usize) * 4;
                    assembled[start..start + row.len()].copy_from_slice(row);
                }
            }
            ensure!(
                assembled == expected,
                "{name} stage {index}: byte-exact whole GPU/window seams failed"
            );
            fs::write(
                directory.join(format!("stage-{index}.whole-gpu.rgba8")),
                &expected,
            )?;
            fs::write(
                directory.join(format!("stage-{index}.window-gpu.rgba8")),
                &assembled,
            )?;
            stage_rows.push(format!("{{\"index\":{index},\"entry\":\"{}\",\"native_max_lsb\":{max},\"native_psnr_db\":{psnr},\"whole_window_mismatches\":0}}",stage.entry));
            images[stage.output.unwrap() as usize] = Some(expected);
            stage_count += 1;
        }
        pool.reserve_pipeline_assets(4096)?;
        let mut source_reader = Reader::new(e.descriptor(false), &source, 17);
        let mut mask_reader = Reader::new(e.descriptor(true), &masks, 11);
        let mut prepared = PreparedCanvas::new(
            &mut source_reader,
            MaskCanvasSourceReader::new(&mut mask_reader, &e)?,
            e.clone(),
        )?;
        let stream = directory.join("private-stream");
        fs::create_dir_all(&stream)?;
        let ledger = Ledger::new();
        let mut candidate = plan.run(
            &ctx,
            &mut pool,
            &mut prepared,
            &stream,
            ledger.clone(),
            |current| e.require(current),
        )?;
        ensure!(
            !candidate.is_empty() && candidate.epoch() == &e,
            "candidate state"
        );
        let stats = candidate.stats().clone();
        ensure!(
            stats.stages as usize == plan.stages().len()
                && stats.pixels_written == full.extent.pixels() * u64::from(stats.stages),
            "stage accounting"
        );
        for kind in [
            OriginalReference::Fine,
            OriginalReference::Coarse,
            OriginalReference::Regional,
            OriginalReference::Wide,
        ] {
            let spool = candidate.reference(kind).unwrap();
            let bytes = tight(spool, full)?;
            ensure!(
                bytes == *images[kind.image() as usize].as_ref().unwrap(),
                "{name}: complete staged spool differs from whole GPU {kind:?}"
            );
            fs::write(directory.join(format!("checkpoint-{kind:?}.rgba8")), &bytes)?;
        }
        candidate.accept(&ctx, &e, |complete| {
            drop(complete);
            Ok(())
        })?;
        ensure!(
            fs::read_dir(&stream)?.next().is_none(),
            "private files leaked"
        );
        ensure!(
            pool.allocated_bytes() == (8 << 20) + 4096
                && ledger.state().reserves == 1
                && ledger.state().releases == 1
                && ledger.state().live == 1 << 20,
            "reservations leaked or caller residents changed"
        );
        let alternative_edges: &[u32] = if name == "raw-derived-photo" {
            &[13, 47]
        } else if name == "dilated-global-step" {
            &[256]
        } else {
            &[]
        };
        for &alternative in alternative_edges {
            let alternate = CheckpointPlan::new(e.clone(), alternative, MaskCoverage::Present)?;
            let mut sr = Reader::new(e.descriptor(false), &source, 19);
            let mut mr = Reader::new(e.descriptor(true), &masks, 23);
            let mut prepared = PreparedCanvas::new(
                &mut sr,
                MaskCanvasSourceReader::new(&mut mr, &e)?,
                e.clone(),
            )?;
            let mut candidate = alternate.run(
                &ctx,
                &mut pool,
                &mut prepared,
                &stream,
                ledger.clone(),
                |current| e.require(current),
            )?;
            for kind in [
                OriginalReference::Fine,
                OriginalReference::Coarse,
                OriginalReference::Regional,
                OriginalReference::Wide,
            ] {
                let spool = candidate.reference(kind).unwrap();
                ensure!(
                    tight(spool, full)? == *images[kind.image() as usize].as_ref().unwrap(),
                    "{name}: alternate edge {alternative} changed {kind:?}"
                );
                fs::write(directory.join(format!("checkpoint-edge-{alternative}-{kind:?}.rgba8")), tight(spool, full)?)?;
            }
            candidate.accept(&ctx, &e, |complete| {
                drop(complete);
                Ok(())
            })?;
        }
        ensure!(
            ledger.state().reserves == ledger.state().releases
                && pool.allocated_bytes() == (8 << 20) + 4096,
            "alternate-window cleanup"
        );
        reports.push(format!("{{\"case\":\"{name}\",\"width\":{w},\"height\":{h},\"edge\":{edge},\"alternative_edges\":{alternative_edges:?},\"stages\":[{}],\"stream_tiles\":{},\"processed_stage_pixels\":{},\"pool_peak_bytes\":{},\"host_reserved_bytes\":{},\"spool_peak_reserved_bytes\":{}}}",stage_rows.join(","),stats.tiles,stats.pixels_written,stats.pool_peak_bytes,stats.host_reserved_bytes,stats.spool_peak_bytes));
        cases += 1;
        eprintln!(
            "checkpoint {name}: {} real stages, {} stream tiles; byte-exact GPU seams",
            stats.stages, stats.tiles
        );
    }
    ensure!(cases >= 24, "need at least 24 genuine Native cases");
    fs::write(out.join("gpu-report.json"),format!("{{\"scope\":\"prepared-canvas ORIGINAL references only; current Native portrait.h JIT + unchanged whole-GPU leaf + bounded staged stream\",\"gpu\":\"{}\",\"cases_count\":{cases},\"stages_count\":{stage_count},\"full_100mp_product_verified\":false,\"cases\":[{}]}}\n",ctx.identity.name,reports.join(",\n")))?;
    Ok(())
}
