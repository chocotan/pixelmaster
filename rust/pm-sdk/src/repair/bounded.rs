//! Existing full-image repair semantics with bounded global source reads and coarse solver storage.
use super::*;
use crate::bounded_export::sampling::Samples;
use pm_engine::backend::raw_owned::{RawHostBudget, RawHostReservation};
use anyhow::Result;

pub(crate) struct Prepared {
    stroke: Option<RepairStroke>,
    rect: [u32; 4],
    radius: f32,
    points: Vec<[f32; 2]>,
    correction: Option<(usize, usize, usize, Vec<[f32; 3]>)>,
    _host: Option<RawHostReservation>,
}
impl RepairState {
    pub(crate) fn export_operations(&self) -> usize { self.ops.len() }
    pub(crate) fn export_stroke(&self, index: usize) -> Option<RepairStroke> {
        match &self.ops[index] { RepairOp::Stroke(stroke) => Some(stroke.clone()), RepairOp::AiPatches(_) => None }
    }
    pub(crate) fn apply_export(&self, index: usize, prepared: &Prepared, samples: &mut Samples<'_>,
        origin: [u32; 2], frame: &mut pm_engine::Frame) -> Result<()> {
        let full = samples.extent();
        match &self.ops[index] {
            RepairOp::AiPatches(patches) => {
                for patch in patches { apply_ai_patch_region(&mut frame.rgba, frame.width, frame.height,
                    origin[0], origin[1], full.width, full.height, patch); }
                Ok(())
            }
            RepairOp::Stroke(_) => prepared.apply(samples, origin, frame),
        }
    }
}
impl Prepared {
    pub(crate) fn new(stroke: Option<RepairStroke>, samples: &mut Samples<'_>, host: &RawHostBudget) -> Result<Self> {
        let mut prepared = Self { stroke, rect: [0; 4], radius: 0., points: Vec::new(), correction: None, _host: None };
        let full = samples.extent();
        let Some(stroke) = prepared.stroke.as_mut() else { return Ok(prepared); };
        if stroke.source_offset.is_none() {
            stroke.source_offset = Some(find_best_source_offset_with(full.width, full.height, stroke, |x, y| samples.rgb(x, y))?);
        }
        prepared.radius = (stroke.radius * full.width.min(full.height) as f32).max(1.5);
        prepared.points = stroke.points.iter().map(|p| [p[0] * full.width as f32, p[1] * full.height as f32]).collect();
        let r = prepared.radius;
        let pad = if stroke.mode != RepairMode::Stamp { (r + (r * 0.45 + 6.).min(48.)).ceil() } else { (r + 2.).ceil() };
        let min_x = prepared.points.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let min_y = prepared.points.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_x = prepared.points.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let max_y = prepared.points.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let x0 = ((min_x - pad).floor() as i32).clamp(0, full.width as i32 - 1) as u32;
        let y0 = ((min_y - pad).floor() as i32).clamp(0, full.height as i32 - 1) as u32;
        let x1 = ((max_x + pad).ceil() as i32).clamp(0, full.width as i32 - 1) as u32;
        let y1 = ((max_y + pad).ceil() as i32).clamp(0, full.height as i32 - 1) as u32;
        if x0 >= x1 || y0 >= y1 { return Ok(prepared); }
        prepared.rect = [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
        if stroke.mode != RepairMode::Stamp {
            let rw = prepared.rect[2] as usize; let rh = prepared.rect[3] as usize;
            let ds = if rw.max(rh) > 320 { 4 } else if rw.max(rh) > 160 { 2 } else { 1 };
            // Exact coarse fields + reduction/solver/warm-start scratch; never a full F32 image.
            prepared._host = Some(host.reserve((rw.div_ceil(ds).max(2) * rh.div_ceil(ds).max(2)) as u64 * 48 + 65536)?);
            prepared.correction = Some(poisson::solve_harmonic_correction_with(rw, rh, r, |x, y| {
                let gx = x0 + x as u32; let gy = y0 + y as u32;
                let alpha = prepared.alpha(gx, gy);
                if alpha >= 0.02 { return Ok((alpha, [0.; 3], [0.; 3])); }
                let dest = samples.pixel(gx, gy)?.map(|v| v as f32 / 255.);
                Ok((alpha, [dest[0], dest[1], dest[2]], prepared.source(samples, gx, gy)?))
            })?);
        }
        Ok(prepared)
    }
    fn alpha(&self, x: u32, y: u32) -> f32 {
        let stroke = self.stroke.as_ref().unwrap();
        let d = dist_to_polyline(x as f32 + 0.5, y as f32 + 0.5, &self.points);
        if d >= self.radius { 0. } else if stroke.feather <= 1e-4 { stroke.opacity }
        else { (1. - smoothstep(self.radius * (1. - stroke.feather * 0.85), self.radius, d)) * stroke.opacity }
    }
    fn source(&self, samples: &mut Samples<'_>, x: u32, y: u32) -> Result<[f32; 3]> {
        let full = samples.extent();
        let [u, v] = self.stroke.as_ref().unwrap().source_offset.unwrap();
        samples.rgb(x as f32 + 0.5 + u * full.width as f32, y as f32 + 0.5 + v * full.height as f32)
    }
    fn apply(&self, samples: &mut Samples<'_>, origin: [u32; 2], frame: &mut pm_engine::Frame) -> Result<()> {
        let stroke = self.stroke.as_ref().unwrap();
        let [rx, ry, rw, rh] = self.rect;
        if rw == 0 || rh == 0 { return Ok(()); }
        let x0 = origin[0].max(rx); let y0 = origin[1].max(ry);
        let x1 = (origin[0] + frame.width).min(rx + rw); let y1 = (origin[1] + frame.height).min(ry + rh);
        for gy in y0..y1 { for gx in x0..x1 {
            let alpha = self.alpha(gx, gy); if alpha <= 1e-4 { continue; }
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
