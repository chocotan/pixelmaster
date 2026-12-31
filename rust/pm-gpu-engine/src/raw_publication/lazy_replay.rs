//! Bounded proxy-chain cache & lazy F32 window reader for sub-20ms RAW amount replay.
//! Preserves exact F32 linear sRGB blend math (`base + (cleaned_dcp - base) * amount`),
//! GPU-only DCP evaluation, and exact `RawHostBudget` accounting.
use super::*;
use crate::aux::raw_denoise::{image::ReplayWorkspace, PreparedRaw, RawJobKey};
use crate::passes::s0_source_pyramid::{average, downsample, SourceUpload, MAX_PROXY_DIMENSION};
use std::sync::Mutex;

/// Immutable proxy mip pyramids for `original` and post-DCP `cleaned`, plus the exact
/// 64x64 Halide tone-statistics sample pairs. Owned strongly by the caller's session state
/// (and weakly by `LineageEvidence`) so photo reset/close immediately releases its host charge.
pub(crate) struct CleanedProxyCache {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) top_mip: u32,
    pub(crate) orig_mips: Vec<([u32; 2], u32, Vec<[f32; 4]>)>,
    pub(crate) cleaned_mips: Vec<([u32; 2], u32, Vec<[f32; 4]>)>,
    pub(crate) tone_samples: Vec<([f32; 4], [f32; 4])>,
    pub(crate) alpha_wide: bool,
    _host: budget::RawHostReservation,
}

impl CleanedProxyCache {
    /// Build proxy mip chains once during `prepare_raw_publication`.
    /// Returns `Ok(None)` if the host budget cannot spare room for the optional replay cache.
    pub(super) fn try_build(
        ctx: &crate::GpuContext,
        plan: &RawImagePlan,
        pass: &RawDenoisePass,
        candidate: &mut RawImageCandidate,
        original: &mut dyn SourceReader,
        host_budget: &RawHostBudget,
    ) -> Result<Option<Arc<Self>>> {
        let descriptor = plan.descriptor();
        let (width, height) = (descriptor.extent.width, descriptor.extent.height);
        let (mut tw, mut th, mut top_mip) = (width, height, 0u32);
        while tw.max(th) > MAX_PROXY_DIMENSION {
            tw = tw.div_ceil(2);
            th = th.div_ceil(2);
            top_mip += 1;
        }
        // Compute exact byte footprint for both mip chains (top_mip..1x1) + tone samples.
        let mut chain_pixels = 0u64;
        {
            let (mut cw, mut ch) = (tw, th);
            loop {
                chain_pixels = chain_pixels.saturating_add(u64::from(cw) * u64::from(ch));
                if cw == 1 && ch == 1 {
                    break;
                }
                cw = cw.div_ceil(2);
                ch = ch.div_ceil(2);
            }
        }
        let (pw, ph) = (width.min(64), height.min(64));
        let host_bytes = chain_pixels
            .saturating_mul(16)
            .saturating_mul(2)
            .saturating_add(u64::from(pw) * u64::from(ph) * 32);
        let Ok(host_reservation) = host_budget.reserve(host_bytes) else {
            return Ok(None);
        };

        let sample_xs: Vec<u32> = (0..pw)
            .map(|px| (((px as f32 + 0.5) * width as f32 / pw as f32) as u32).min(width - 1))
            .collect();
        let sample_ys: Vec<u32> = (0..ph)
            .map(|py| (((py as f32 + 0.5) * height as f32 / ph as f32) as u32).min(height - 1))
            .collect();
        let mut tone_samples = vec![([0.0f32; 4], [0.0f32; 4]); (pw * ph) as usize];
        let mut orig_top = Vec::new();
        orig_top.try_reserve_exact(tw as usize * th as usize)?;
        let mut clean_top = Vec::new();
        clean_top.try_reserve_exact(tw as usize * th as usize)?;
        let mut orig_reducer = Rows::new(top_mip);
        let mut clean_reducer = Rows::new(top_mip);
        let mut alpha_wide = false;

        if let Some(dcp_profile) = plan.dcp() {
            // Preserve GPU-only DCP evaluation by running DcpPass on each window strip.
            let profile = super::replay::scoped(ctx, || {
                dcp::DcpPass::new_cached(&ctx.device, &ctx.queue, dcp_profile.clone(), ctx.pipeline_cache())
            })?;
            let edge = plan.windows().next().context("empty RAW plan")?.extent;
            let strip_h = edge.height.max(1);
            let key = RawJobKey {
                source_id: plan.epoch().raw.source_id,
                source_revision: plan.epoch().raw.revision,
                ai_revision: plan.epoch().transaction.ai_revision,
            };
            let mut workspace = ReplayWorkspace::default();
            let mut y0 = 0u32;
            while y0 < height {
                let sh = strip_h.min(height - y0);
                let mut strip_orig = vec![[0.0f32; 4]; width as usize * sh as usize];
                let mut strip_clean = vec![[0.0f32; 4]; width as usize * sh as usize];
                let mut x0 = 0u32;
                let tile_w = edge.width.max(1);
                while x0 < width {
                    let sw = tile_w.min(width - x0);
                    let window = SourceWindow {
                        origin: [x0, y0],
                        extent: RenderExtent { width: sw, height: sh },
                    };
                    let clean_raw = read_f32_window(candidate.cleaned(), window)?;
                    let base_raw = read_f32_window(original, window)?;
                    let prepared = PreparedRaw::new(
                        plan.epoch().raw,
                        &plan.epoch().metadata,
                        [x0, y0, sw, sh],
                    )?;
                    let blended_bytes = prepared.resource_plan().blended_bytes;
                    // amount = 1.0 returns exact post-DCP cleaned pixels via GPU DcpPass.
                    let clean_dcp = super::replay::scoped(ctx, || {
                        let (resources, staging) = workspace.prepare(ctx, prepared, key)?;
                        let result = pass.blend_profiled_cleaned(
                            &ctx.device,
                            &ctx.queue,
                            resources,
                            key,
                            &clean_raw,
                            &base_raw,
                            1.0,
                            Some(&profile),
                        )?;
                        staging.read(ctx, result, blended_bytes)
                    })?;
                    for dy in 0..sh as usize {
                        let dst_off = dy * width as usize + x0 as usize;
                        let src_off = dy * sw as usize * 4;
                        for dx in 0..sw as usize {
                            let b = [
                                base_raw[src_off + dx * 4],
                                base_raw[src_off + dx * 4 + 1],
                                base_raw[src_off + dx * 4 + 2],
                                base_raw[src_off + dx * 4 + 3],
                            ];
                            let c = [
                                clean_dcp[src_off + dx * 4],
                                clean_dcp[src_off + dx * 4 + 1],
                                clean_dcp[src_off + dx * 4 + 2],
                                clean_dcp[src_off + dx * 4 + 3],
                            ];
                            alpha_wide |= b[3] != 1.0 || c[3] != 1.0;
                            strip_orig[dst_off + dx] = b;
                            strip_clean[dst_off + dx] = c;
                        }
                    }
                    x0 += sw;
                }
                for dy in 0..sh {
                    let y = y0 + dy;
                    let row_start = dy as usize * width as usize;
                    let row_end = row_start + width as usize;
                    let row_o = &strip_orig[row_start..row_end];
                    let row_c = &strip_clean[row_start..row_end];
                    for (py, &sy) in sample_ys.iter().enumerate() {
                        if sy == y {
                            for (px, &sx) in sample_xs.iter().enumerate() {
                                tone_samples[py * pw as usize + px] =
                                    (row_o[sx as usize], row_c[sx as usize]);
                            }
                        }
                    }
                    orig_reducer.push(row_o.to_vec(), &mut orig_top)?;
                    clean_reducer.push(row_c.to_vec(), &mut clean_top)?;
                }
                y0 += sh;
            }
        } else {
            // Unprofiled RAW: stream in bounded 64-row strips to keep syscalls tiny.
            const STRIP_ROWS: u32 = 64;
            let mut orig_bytes = Vec::new();
            let mut clean_bytes = Vec::new();
            let mut y0 = 0u32;
            while y0 < height {
                let sh = STRIP_ROWS.min(height - y0);
                let window = SourceWindow {
                    origin: [0, y0],
                    extent: RenderExtent { width, height: sh },
                };
                let byte_len = window.byte_len(descriptor)?;
                orig_bytes.resize(byte_len, 0);
                clean_bytes.resize(byte_len, 0);
                original.read_window(window, &mut orig_bytes)?;
                candidate.cleaned().read_window(window, &mut clean_bytes)?;
                let row_bytes = width as usize * 16;
                for dy in 0..sh {
                    let y = y0 + dy;
                    let off = dy as usize * row_bytes;
                    let o_slice = &orig_bytes[off..off + row_bytes];
                    let c_slice = &clean_bytes[off..off + row_bytes];
                    let mut row_o = Vec::with_capacity(width as usize);
                    let mut row_c = Vec::with_capacity(width as usize);
                    for (ob, cb) in o_slice.chunks_exact(16).zip(c_slice.chunks_exact(16)) {
                        let o: [f32; 4] = std::array::from_fn(|k| {
                            f32::from_le_bytes(ob[k * 4..k * 4 + 4].try_into().unwrap())
                        });
                        let c: [f32; 4] = std::array::from_fn(|k| {
                            f32::from_le_bytes(cb[k * 4..k * 4 + 4].try_into().unwrap())
                        });
                        ensure!(
                            o.iter().all(|v| v.is_finite()) && c.iter().all(|v| v.is_finite()),
                            "nonfinite F32 pixel during RAW proxy cache build"
                        );
                        alpha_wide |= o[3] != 1.0 || c[3] != 1.0;
                        row_o.push(o);
                        row_c.push(c);
                    }
                    for (py, &sy) in sample_ys.iter().enumerate() {
                        if sy == y {
                            for (px, &sx) in sample_xs.iter().enumerate() {
                                tone_samples[py * pw as usize + px] =
                                    (row_o[sx as usize], row_c[sx as usize]);
                            }
                        }
                    }
                    orig_reducer.push(row_o, &mut orig_top)?;
                    clean_reducer.push(row_c, &mut clean_top)?;
                }
                y0 += sh;
            }
        }
        orig_reducer.finish(&mut orig_top)?;
        clean_reducer.finish(&mut clean_top)?;
        ensure!(
            orig_top.len() == tw as usize * th as usize
                && clean_top.len() == tw as usize * th as usize,
            "incomplete RAW proxy top mip"
        );

        let mut orig_mips = Vec::new();
        let mut cleaned_mips = Vec::new();
        let (mut cur_o, mut cur_c, mut cw, mut ch, mut level) =
            (orig_top, clean_top, tw, th, top_mip);
        loop {
            let done = cw == 1 && ch == 1;
            if done {
                orig_mips.push(([cw, ch], level, cur_o));
                cleaned_mips.push(([cw, ch], level, cur_c));
                break;
            }
            let (next_o, nw, nh) = downsample(&cur_o, cw, ch);
            let (next_c, _, _) = downsample(&cur_c, cw, ch);
            orig_mips.push(([cw, ch], level, cur_o));
            cleaned_mips.push(([cw, ch], level, cur_c));
            cur_o = next_o;
            cur_c = next_c;
            cw = nw;
            ch = nh;
            level += 1;
        }

        Ok(Some(Arc::new(Self {
            width,
            height,
            top_mip,
            orig_mips,
            cleaned_mips,
            tone_samples,
            alpha_wide,
            _host: host_reservation,
        })))
    }
}

/// On-demand per-mip F32 linear blender attached to a lazy `SourcePyramid`.
/// Blends only the requested preview/guide mip in parallel across CPU threads and memoizes it.
pub(crate) struct LazyBlendProxy {
    cache: Arc<CleanedProxyCache>,
    amount: f32,
    memo: Mutex<Vec<SourceUpload>>,
}

impl LazyBlendProxy {
    pub(crate) fn new(cache: Arc<CleanedProxyCache>, amount: f32) -> Self {
        Self {
            cache,
            amount,
            memo: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn alpha_wide(&self) -> bool {
        self.cache.alpha_wide
    }

    pub(crate) fn blend_mip(&self, level: u32) -> Option<SourceUpload> {
        {
            let guard = self.memo.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = guard.iter().find(|u| u.mip == level) {
                return Some(hit.clone());
            }
        }
        let idx = level.checked_sub(self.cache.top_mip)? as usize;
        let ([w, h], lvl, orig) = self.cache.orig_mips.get(idx)?;
        let (_, _, cleaned) = self.cache.cleaned_mips.get(idx)?;
        debug_assert_eq!(*lvl, level);
        let pixels = orig.len();
        let amount = self.amount;
        let mut bytes: Arc<[u8]> = std::iter::repeat_n(0u8, pixels * 16).collect();
        let dst = Arc::get_mut(&mut bytes).unwrap();
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        if workers <= 1 || pixels < 16_384 {
            blend_slice(orig, cleaned, amount, dst);
        } else {
            let chunk_px = pixels.div_ceil(workers).max(1);
            std::thread::scope(|scope| {
                for ((o_chunk, c_chunk), d_chunk) in orig
                    .chunks(chunk_px)
                    .zip(cleaned.chunks(chunk_px))
                    .zip(dst.chunks_mut(chunk_px * 16))
                {
                    scope.spawn(move || blend_slice(o_chunk, c_chunk, amount, d_chunk));
                }
            });
        }
        let upload = SourceUpload {
            bytes,
            width: *w,
            height: *h,
            mip: level,
            encoding: pm_render_contract::SourceEncoding::LinearSrgb,
            format: wgpu::TextureFormat::Rgba32Float,
        };
        let mut guard = self.memo.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.iter().any(|u| u.mip == level) {
            guard.push(upload.clone());
        }
        Some(upload)
    }

    pub(crate) fn tone_statistics(&self) -> Result<[f32; 3]> {
        let (pw, ph) = (self.cache.width.min(64), self.cache.height.min(64));
        let amount = self.amount;
        let mut idx = 0usize;
        crate::source_statistics::source_tone_statistics_reader(
            self.cache.width,
            self.cache.height,
            |_, _| {
                let (b, c) = self.cache.tone_samples[idx];
                idx += 1;
                debug_assert!(idx <= (pw * ph) as usize);
                Ok([
                    b[0] + (c[0] - b[0]) * amount,
                    b[1] + (c[1] - b[1]) * amount,
                    b[2] + (c[2] - b[2]) * amount,
                    b[3] + (c[3] - b[3]) * amount,
                ])
            },
        )
    }
}

#[inline]
fn blend_slice(orig: &[[f32; 4]], cleaned: &[[f32; 4]], amount: f32, dst: &mut [u8]) {
    for ((b, c), out) in orig
        .iter()
        .zip(cleaned.iter())
        .zip(dst.chunks_exact_mut(16))
    {
        let p0 = b[0] + (c[0] - b[0]) * amount;
        let p1 = b[1] + (c[1] - b[1]) * amount;
        let p2 = b[2] + (c[2] - b[2]) * amount;
        let p3 = b[3] + (c[3] - b[3]) * amount;
        out[0..4].copy_from_slice(&p0.to_le_bytes());
        out[4..8].copy_from_slice(&p1.to_le_bytes());
        out[8..12].copy_from_slice(&p2.to_le_bytes());
        out[12..16].copy_from_slice(&p3.to_le_bytes());
    }
}

/// On-demand full-resolution F32 reader for zero-spool amount replay.
/// Supports bounded window reads (full-res export, `try_pixel`, `read_source_window`)
/// while keeping DCP evaluation strictly on GPU when a DCP profile is attached.
pub(super) struct LazyBlendedReader {
    pub(super) evidence: Arc<LineageEvidence>,
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) amount: f32,
    pub(super) _host: budget::RawHostReservation,
    dcp_state: Option<(RawDenoisePass, dcp::DcpPass)>,
}

impl LazyBlendedReader {
    pub(super) fn new(
        evidence: Arc<LineageEvidence>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        amount: f32,
        host: budget::RawHostReservation,
    ) -> Self {
        Self {
            evidence,
            device,
            queue,
            amount,
            _host: host,
            dcp_state: None,
        }
    }
}

impl SourceReader for LazyBlendedReader {
    fn descriptor(&self) -> SourceDescriptor {
        self.evidence.plan.descriptor()
    }

    fn read_window(&mut self, window: SourceWindow, dest: &mut [u8]) -> Result<()> {
        let descriptor = self.descriptor();
        let expected_bytes = window.byte_len(descriptor)?;
        ensure!(dest.len() == expected_bytes, "lazy RAW blended window layout mismatch");

        let mut cleaned_guard = self
            .evidence
            .cleaned
            .lock()
            .map_err(|_| anyhow!("RAW cleaned evidence poisoned"))?;
        let candidate = cleaned_guard
            .candidate
            .as_mut()
            .context("RAW cleaned evidence missing")?;
        let mut original_guard = self
            .evidence
            .original
            .lock()
            .map_err(|_| anyhow!("original RAW reader poisoned"))?;
        let orig_desc = original_guard.descriptor();

        if let Some(dcp_profile) = self.evidence.plan.dcp() {
            if self.dcp_state.is_none() {
                let pass = RawDenoisePass::new(&self.device);
                let profile = dcp::DcpPass::new(&self.device, &self.queue, dcp_profile.clone())?;
                self.dcp_state = Some((pass, profile));
            }
            let (pass, profile) = self.dcp_state.as_mut().unwrap();
            let epoch = self.evidence.plan.epoch();
            let key = RawJobKey {
                source_id: epoch.raw.source_id,
                source_revision: epoch.raw.revision,
                ai_revision: epoch.transaction.ai_revision,
            };
            const MAX_TILE: u32 = 512;
            let win_w = window.extent.width;
            let win_h = window.extent.height;
            let mut ty = 0u32;
            while ty < win_h {
                let th = MAX_TILE.min(win_h - ty);
                let mut tx = 0u32;
                while tx < win_w {
                    let tw = MAX_TILE.min(win_w - tx);
                    let sub = SourceWindow {
                        origin: [window.origin[0] + tx, window.origin[1] + ty],
                        extent: RenderExtent { width: tw, height: th },
                    };
                    let clean_f32 = read_f32_window(candidate.cleaned(), sub)?;
                    let base_f32 = read_f32_window(&mut **original_guard, sub)?;
                    ensure!(
                        original_guard.descriptor() == orig_desc,
                        "RAW original reader changed"
                    );
                    let prepared = PreparedRaw::new(
                        epoch.raw,
                        &epoch.metadata,
                        [sub.origin[0], sub.origin[1], tw, th],
                    )?;
                    let (total_bytes, blended_bytes) = {
                        let rplan = prepared.resource_plan();
                        (rplan.total_bytes, rplan.blended_bytes)
                    };
                    self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                    self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let gpu_res = (|| -> Result<Vec<u8>> {
                        let mut resources = crate::aux::raw_denoise::RawResources::new(
                            &self.device,
                            prepared,
                            total_bytes,
                        )?;
                        resources.begin(&self.device, &self.queue, key)?;
                        let result_buf = pass.blend_profiled_cleaned(
                            &self.device,
                            &self.queue,
                            &mut resources,
                            key,
                            &clean_f32,
                            &base_f32,
                            self.amount,
                            Some(profile),
                        )?;
                        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("RAW lazy DCP readback"),
                            size: blended_bytes,
                            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                            mapped_at_creation: false,
                        });
                        let mut encoder = self.device.create_command_encoder(&Default::default());
                        encoder.copy_buffer_to_buffer(result_buf, 0, &staging, 0, blended_bytes);
                        self.queue.submit([encoder.finish()]);
                        let slice = staging.slice(..blended_bytes);
                        let (tx_ch, rx_ch) = std::sync::mpsc::sync_channel(1);
                        slice.map_async(wgpu::MapMode::Read, move |r| {
                            let _ = tx_ch.send(r);
                        });
                        self.device.poll(wgpu::Maintain::Wait);
                        rx_ch.recv().context("RAW lazy DCP map lost")??;
                        let out = slice.get_mapped_range().to_vec();
                        staging.unmap();
                        Ok(out)
                    })();
                    let validation = pollster::block_on(self.device.pop_error_scope());
                    let oom = pollster::block_on(self.device.pop_error_scope());
                    let src_bytes = gpu_res.and_then(|v| {
                        ensure!(
                            validation.is_none() && oom.is_none(),
                            "RAW lazy DCP GPU failure: {validation:?} {oom:?}"
                        );
                        Ok(v)
                    })?;
                    let tile_row_bytes = tw as usize * 16;
                    let dst_row_bytes = win_w as usize * 16;
                    for dy in 0..th as usize {
                        let s_off = dy * tile_row_bytes;
                        let d_off = (ty as usize + dy) * dst_row_bytes + tx as usize * 16;
                        dest[d_off..d_off + tile_row_bytes]
                            .copy_from_slice(&src_bytes[s_off..s_off + tile_row_bytes]);
                    }
                    tx += tw;
                }
                ty += th;
            }
            return Ok(());
        }

        let clean_f32 = read_f32_window(candidate.cleaned(), window)?;
        let base_f32 = read_f32_window(&mut **original_guard, window)?;
        ensure!(
            original_guard.descriptor() == orig_desc,
            "RAW original reader changed"
        );
        let amount = self.amount;
        for ((b, c), out) in base_f32
            .chunks_exact(4)
            .zip(clean_f32.chunks_exact(4))
            .zip(dest.chunks_exact_mut(16))
        {
            let p0 = b[0] + (c[0] - b[0]) * amount;
            let p1 = b[1] + (c[1] - b[1]) * amount;
            let p2 = b[2] + (c[2] - b[2]) * amount;
            let p3 = b[3] + (c[3] - b[3]) * amount;
            out[0..4].copy_from_slice(&p0.to_le_bytes());
            out[4..8].copy_from_slice(&p1.to_le_bytes());
            out[8..12].copy_from_slice(&p2.to_le_bytes());
            out[12..16].copy_from_slice(&p3.to_le_bytes());
        }
        Ok(())
    }
}

fn read_f32_window(reader: &mut dyn SourceReader, w: SourceWindow) -> Result<Vec<f32>> {
    let d = reader.descriptor();
    let count = w.byte_len(d)? / 4;
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, 0.0f32);
    reader.read_window(w, bytemuck::cast_slice_mut(&mut values))?;
    ensure!(
        reader.descriptor() == d && values.iter().all(|v| v.is_finite()),
        "RAW lazy reader changed or nonfinite"
    );
    Ok(values)
}

struct Rows {
    pending: Option<Vec<[f32; 4]>>,
    child: Option<Box<Rows>>,
}
impl Rows {
    fn new(level: u32) -> Self {
        Self {
            pending: None,
            child: (level > 0).then(|| Box::new(Self::new(level - 1))),
        }
    }
    fn push(&mut self, row: Vec<[f32; 4]>, out: &mut Vec<[f32; 4]>) -> Result<()> {
        if self.child.is_none() {
            out.extend(row);
            return Ok(());
        }
        if let Some(top) = self.pending.take() {
            self.pair(&top, &row, out)
        } else {
            self.pending = Some(row);
            Ok(())
        }
    }
    fn pair(&mut self, top: &[[f32; 4]], bottom: &[[f32; 4]], out: &mut Vec<[f32; 4]>) -> Result<()> {
        let mut row = Vec::new();
        row.try_reserve_exact(top.len().div_ceil(2))?;
        for x in (0..top.len()).step_by(2) {
            let next = (x + 1).min(top.len() - 1);
            row.push(average([top[x], top[next], bottom[x], bottom[next]]));
        }
        self.child.as_mut().unwrap().push(row, out)
    }
    fn finish(&mut self, out: &mut Vec<[f32; 4]>) -> Result<()> {
        if let Some(top) = self.pending.take() {
            self.pair(&top, &top, out)?;
        }
        if let Some(child) = &mut self.child {
            child.finish(out)?;
        }
        Ok(())
    }
}
