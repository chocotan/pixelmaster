//! Existing full-image repair semantics with bounded global source reads and coarse solver storage.
use super::*;
use crate::bounded_export::sampling::{Samples, EDGE};
use anyhow::Result;
use pm_engine::backend::export_file::ExportRgbaRead;
use pm_engine::backend::raw_owned::{RawHostBudget, RawHostReservation};
use pm_render_contract::RenderExtent;
use std::collections::HashMap;

pub(crate) struct Prepared<'a> {
    op: &'a RepairOp,
    rect: ViewportRect,
    crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
    radius: f32,
    offset: [f32; 2],
    points: Vec<[f32; 2]>,
    correction: Option<(usize, usize, usize, Vec<[f32; 3]>)>,
    _host: RawHostReservation,
}

// The preview only materializes remote blocks that a later stroke needs to read.
struct PriorTiles<'a> {
    base: &'a mut dyn ExportRgbaRead,
    tiles: HashMap<[u32; 2], (Vec<u8>, RawHostReservation)>,
}

impl ExportRgbaRead for PriorTiles<'_> {
    fn extent(&self) -> RenderExtent { self.base.extent() }
    fn read(&mut self, origin: [u32; 2], extent: RenderExtent, pixels: &mut [u8]) -> Result<()> {
        if let Some((tile, _)) = self.tiles.get(&origin) {
            anyhow::ensure!(tile.len() == pixels.len(), "repair block extent changed");
            pixels.copy_from_slice(tile);
            Ok(())
        } else {
            self.base.read(origin, extent, pixels)
        }
    }
}

impl RepairState {
    pub(crate) fn apply_sampled_region(&self, base: &mut dyn ExportRgbaRead, host: &RawHostBudget,
        origin: [u32; 2], frame: &mut pm_engine::Frame) -> Result<()> {
        let size = base.extent();
        let full = [size.width, size.height];
        let local = ViewportRect::new(origin[0], origin[1], frame.width, frame.height);
        let reads = self.region_reads(local, full);
        let mut prior = PriorTiles { base, tiles: HashMap::new() };
        for (i, op) in self.ops.iter().enumerate() {
            let rect = op.bounds(full, self.render_crop_ctx);
            let later = reads[i + 1..].as_flattened();
            let remote = later.iter().fold(ViewportRect::default(), |area, read| area.union(rect.intersect(*read)));
            if remote.is_empty() && rect.intersect(local).is_empty() { continue; }
            let mut source = Samples::new(&mut prior, host)?;
            let prepared = Prepared::new(op, rect, self.render_crop_ctx, &mut source, host.reserve(Prepared::bytes(op, rect))?)?;
            prepared.apply(&mut source, origin, frame)?;
            if remote.is_empty() { continue; }
            // Keep this stroke's input immutable, including when its source overlaps its own output.
            let mut pending = Vec::new();
            for y in (remote.y / EDGE * EDGE..remote.bottom()).step_by(EDGE as usize) {
                for x in (remote.x / EDGE * EDGE..remote.right()).step_by(EDGE as usize) {
                    let block = ViewportRect::new(x, y, EDGE.min(full[0] - x), EDGE.min(full[1] - y));
                    let written = block.intersect(rect);
                    if !later.iter().any(|read| !read.intersect(written).is_empty()) { continue; }
                    let reservation = host.reserve(block.pixels() * 4 + 128)?;
                    let mut tile = source.frame([x, y], RenderExtent::unchecked(block.width, block.height))?;
                    prepared.apply(&mut source, [x, y], &mut tile)?;
                    pending.push(([x, y], (tile.rgba, reservation)));
                }
            }
            prior.tiles.extend(pending);
        }
        Ok(())
    }

    pub(crate) fn export_batch(&self, start: usize, samples: &mut Samples<'_>, host: &RawHostBudget) -> Result<Vec<Prepared<'_>>> {
        let size = samples.extent();
        let full = [size.width, size.height];
        let mut batch: Vec<Prepared<'_>> = Vec::new();
        // Keep room for the largest SDR output tile on the same ledger while accumulating solvers.
        let tile_bytes = u64::from(size.width.min(512)) * u64::from(size.height.min(512)) * 4;
        let _tile = host.reserve(tile_bytes)?;
        for op in &self.ops[start..] {
            let rect = op.bounds(full, self.render_crop_ctx);
            if let RepairOp::Stroke(stroke) = op {
                let reads = stroke.reads(rect, full);
                // Destination blending stays ordered inside each tile. Only a global read of
                // earlier writes (including healing boundaries) needs a newly sealed input.
                if batch.iter().any(|prev| reads.iter().any(|read| !prev.rect.intersect(*read).is_empty())) {
                    break;
                }
            }
            let reservation = match host.reserve(Prepared::bytes(op, rect)) {
                Ok(reservation) => reservation,
                Err(_) if !batch.is_empty() => break,
                Err(error) => return Err(error),
            };
            batch.push(Prepared::new(op, rect, self.render_crop_ctx, samples, reservation)?);
        }
        Ok(batch)
    }
}

impl<'a> Prepared<'a> {
    fn bytes(op: &RepairOp, rect: ViewportRect) -> u64 {
        let mut bytes = std::mem::size_of::<Self>() as u64;
        if let RepairOp::Stroke(stroke) = op {
            bytes += std::mem::size_of_val(stroke.points.as_slice()) as u64;
            if stroke.mode != RepairMode::Stamp {
                let edge = rect.width.max(rect.height);
                let ds = if edge > 320 { 4 } else if edge > 160 { 2 } else { 1 };
                // Exact coarse fields + reduction/solver/warm-start scratch; never a full F32 image.
                bytes += u64::from(rect.width.div_ceil(ds).max(2)) * u64::from(rect.height.div_ceil(ds).max(2)) * 48 + 65536;
            }
        }
        bytes
    }

    fn new(
        op: &'a RepairOp,
        rect: ViewportRect,
        crop_ctx: Option<([u32; 2], pm_engine::crop::CropSettings)>,
        samples: &mut Samples<'_>,
        reservation: RawHostReservation,
    ) -> Result<Self> {
        let mut prepared = Self { op, rect, crop_ctx, radius: 0., offset: [0.; 2], points: Vec::new(), correction: None, _host: reservation };
        let full = samples.extent();
        let RepairOp::Stroke(stroke) = op else { return Ok(prepared); };
        if rect.width < 2 || rect.height < 2 { prepared.rect = ViewportRect::default(); return Ok(prepared); }
        let [u, v] = match stroke.source_offset {
            Some(offset) => offset,
            None => find_best_source_offset_with(full.width, full.height, stroke, |x, y| samples.rgb(x, y))?,
        };
        prepared.offset = [u * full.width as f32, v * full.height as f32];
        prepared.radius = (stroke.radius * full.width.min(full.height) as f32).max(1.5);
        prepared.points = stroke.points.iter().map(|p| [p[0] * full.width as f32, p[1] * full.height as f32]).collect();
        if stroke.mode != RepairMode::Stamp {
            let r = prepared.radius;
            let (x0, y0) = (rect.x, rect.y);
            let (rw, rh) = (rect.width as usize, rect.height as usize);
            prepared.correction = Some(poisson::solve_harmonic_correction_with(rw, rh, r, |x, y| {
                let gx = x0 + x as u32; let gy = y0 + y as u32;
                let alpha = prepared.alpha(stroke, gx, gy);
                if alpha >= 0.02 { return Ok((alpha, [0.; 3], [0.; 3])); }
                let dest = samples.pixel(gx, gy)?.map(|v| v as f32 / 255.);
                Ok((alpha, [dest[0], dest[1], dest[2]], prepared.source(samples, gx, gy)?))
            })?);
        }
        Ok(prepared)
    }
    fn alpha(&self, stroke: &RepairStroke, x: u32, y: u32) -> f32 {
        stroke_alpha([x as f32 + 0.5, y as f32 + 0.5], &self.points, self.radius,
            stroke.feather, stroke.opacity)
    }
    fn source(&self, samples: &mut Samples<'_>, x: u32, y: u32) -> Result<[f32; 3]> {
        samples.rgb(x as f32 + 0.5 + self.offset[0], y as f32 + 0.5 + self.offset[1])
    }
    pub(crate) fn apply(&self, samples: &mut Samples<'_>, origin: [u32; 2], frame: &mut pm_engine::Frame) -> Result<()> {
        let area = self.rect.intersect(ViewportRect::new(origin[0], origin[1], frame.width, frame.height));
        if area.is_empty() { return Ok(()); }
        let stroke = match self.op {
            RepairOp::AiPatches(patches) => {
                let full = samples.extent();
                for patch in patches {
                    apply_ai_patch_region_with_crop(
                        &mut frame.rgba, frame.width, frame.height,
                        origin[0], origin[1], full.width, full.height, patch, self.crop_ctx,
                    );
                }
                return Ok(());
            }
            RepairOp::Stroke(stroke) => stroke,
        };
        let (rx, ry) = (self.rect.x, self.rect.y);
        for gy in area.y..area.bottom() { for gx in area.x..area.right() {
            let alpha = self.alpha(stroke, gx, gy); if alpha <= 1e-4 { continue; }
            let at = (((gy - origin[1]) * frame.width + gx - origin[0]) * 4) as usize;
            let dest = [frame.rgba[at] as f32 / 255., frame.rgba[at + 1] as f32 / 255., frame.rgba[at + 2] as f32 / 255.];
            let source = self.source(samples, gx, gy)?;
            let blended = if let Some((ds, gw, gh, correction)) = &self.correction {
                let x = (gx - rx) as usize; let y = (gy - ry) as usize;
                let corr = if *ds == 1 { correction[y * gw + x] } else {
                    poisson::sample_rgb3_bilinear(correction, *gw, *gh,
                        (x as f32 + 0.5) / *ds as f32 - 0.5, (y as f32 + 0.5) / *ds as f32 - 0.5)
                };
                std::array::from_fn(|c| (source[c] + corr[c]).clamp(0., 1.))
            } else { clone_blend(source, dest, stroke.blend_mode) };
            for c in 0..3 { frame.rgba[at + c] = ((dest[c] + (blended[c] - dest[c]) * alpha).clamp(0., 1.) * 255.).round() as u8; }
        }}
        Ok(())
    }
}
