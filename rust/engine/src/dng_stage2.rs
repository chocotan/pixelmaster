//! DNG Stage-2 OpcodeList2 parser & deferred post-HCG GainMap evaluator (#2B).
//!
//! Parses DNG 1.4/1.6 `OpcodeList2` (big-endian):
//! - `MapTable` (7), `MapPolynomial` (8), `GainMap` (9),
//! - `DeltaPerRow` (10), `DeltaPerColumn` (11), `ScalePerRow` (12), `ScalePerColumn` (13).
//!
//! Full-frame multiplicative `GainMap`s are extracted cleanly so they can be
//! applied **after** highlight reconstruction (HCG) instead of scalings clipped
//! highlights down before HCG detects saturation.

use anyhow::{bail, ensure, Result};
use rayon::prelude::*;

const MAP_TABLE: u32 = 7;
const MAP_POLYNOMIAL: u32 = 8;
const GAIN_MAP: u32 = 9;
const DELTA_PER_ROW: u32 = 10;
const DELTA_PER_COLUMN: u32 = 11;
const SCALE_PER_ROW: u32 = 12;
const SCALE_PER_COLUMN: u32 = 13;
const MAX_OPCODE_VERSION: u32 = 0x0104_0000;

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        ensure!(len <= self.bytes.len(), "truncated DNG opcode list");
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }
    fn remaining(&self) -> usize {
        self.bytes.len()
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_be_bytes(self.array()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_be_bytes(self.array()?))
    }
}

#[derive(Clone, Debug)]
struct Region {
    top: usize,
    left: usize,
    bottom: usize,
    right: usize,
    plane: usize,
    planes: usize,
    row_pitch: usize,
    col_pitch: usize,
}

impl Region {
    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let top = r.u32()? as usize;
        let left = r.u32()? as usize;
        let bottom = r.u32()? as usize;
        let right = r.u32()? as usize;
        let plane = r.u32()? as usize;
        let planes = r.u32()? as usize;
        let row_pitch = r.u32()? as usize;
        let col_pitch = r.u32()? as usize;
        ensure!(
            top < bottom && left < right && planes > 0 && row_pitch > 0 && col_pitch > 0,
            "invalid DNG opcode region"
        );
        Ok(Self {
            top,
            left,
            bottom,
            right,
            plane,
            planes,
            row_pitch,
            col_pitch,
        })
    }
    fn rows(&self) -> usize {
        (self.bottom - self.top).div_ceil(self.row_pitch)
    }
    fn columns(&self) -> usize {
        (self.right - self.left).div_ceil(self.col_pitch)
    }
    fn contains(&self, row: usize, col: usize, plane: usize) -> bool {
        (self.top..self.bottom).contains(&row)
            && (self.left..self.right).contains(&col)
            && plane >= self.plane
            && (plane - self.plane) < self.planes
            && (row - self.top) % self.row_pitch == 0
            && (col - self.left) % self.col_pitch == 0
    }
    fn is_dense(&self) -> bool {
        self.row_pitch == 1 && self.col_pitch == 1
    }
    fn reaches_edges(&self, height: usize, width: usize) -> bool {
        self.top < self.row_pitch
            && self.left < self.col_pitch
            && self.top + self.rows() * self.row_pitch >= height
            && self.left + self.columns() * self.col_pitch >= width
    }
}

#[derive(Clone, Debug)]
pub struct DngGainMap {
    region: Region,
    points: [usize; 2],
    spacing: [f64; 2],
    origin: [f64; 2],
    planes: usize,
    gains: Vec<f32>,
}

impl DngGainMap {
    fn read(params: &[u8]) -> Result<Self> {
        let mut r = Reader::new(params);
        let region = Region::read(&mut r)?;
        let points = [r.u32()? as usize, r.u32()? as usize];
        let spacing = [r.f64()?, r.f64()?];
        let origin = [r.f64()?, r.f64()?];
        let planes = r.u32()? as usize;
        let count = r.remaining() / 4;
        ensure!(
            count > 0
                && r.remaining() % 4 == 0
                && points[0]
                    .checked_mul(points[1])
                    .and_then(|n| n.checked_mul(planes))
                    == Some(count)
                && (0..2).all(|a| {
                    points[a] == 1
                        || (spacing[a].is_finite() && spacing[a] > 0.0 && origin[a].is_finite())
                }),
            "invalid DNG GainMap"
        );
        let gains: Vec<f32> = (0..count).map(|_| r.f32()).collect::<Result<_>>()?;
        ensure!(
            gains.iter().all(|g| g.is_finite() && *g >= 0.0),
            "non-finite GainMap entry"
        );
        Ok(Self {
            region,
            points,
            spacing,
            origin,
            planes,
            gains,
        })
    }

    pub fn gain_at(&self, row: f64, col: f64, [height, width]: [f64; 2], plane_offset: usize) -> f32 {
        let plane = plane_offset.min(self.planes.saturating_sub(1));
        let axis = |pos: f64, ext: f64, a: usize| {
            let last = self.points[a].saturating_sub(1);
            if last == 0 {
                return (0, 0, 0.0);
            }
            let pt = ((pos / ext.max(1.0) - self.origin[a]) / self.spacing[a])
                .clamp(0.0, last as f64);
            let idx = (pt as usize).min(last - 1);
            (idx, idx + 1, pt - idx as f64)
        };
        let (r0, r1, fr) = axis(row, height, 0);
        let (c0, c1, fc) = axis(col, width, 1);
        let at = |r: usize, c: usize| -> f64 {
            f64::from(self.gains[(r * self.points[1] + c) * self.planes + plane])
        };
        let top = at(r0, c0) * (1.0 - fc) + at(r0, c1) * fc;
        let bot = at(r1, c0) * (1.0 - fc) + at(r1, c1) * fc;
        (top * (1.0 - fr) + bot * fr) as f32
    }
}

#[derive(Clone, Debug)]
enum OpKind {
    Table(Vec<u16>),
    Polynomial(Vec<f64>),
    Gain(DngGainMap),
    OffsetRow(Vec<f32>),
    OffsetCol(Vec<f32>),
    ScaleRow(Vec<f32>),
    ScaleCol(Vec<f32>),
}

#[derive(Clone, Debug)]
struct Operation {
    region: Region,
    kind: OpKind,
}

impl Operation {
    fn is_multiplicative(&self) -> bool {
        matches!(self.kind, OpKind::Gain(_) | OpKind::ScaleRow(_) | OpKind::ScaleCol(_))
    }

    fn apply(&self, value: f32, row: usize, col: usize, plane: usize, extent: [f64; 2]) -> f32 {
        if !self.region.contains(row, col, plane) {
            return value;
        }
        match &self.kind {
            OpKind::Table(table) => {
                let last = table.len() - 1;
                let pos = value.clamp(0.0, 1.0) * f32::from(u16::MAX);
                let i = (pos as usize).min(last);
                let n = (i + 1).min(last);
                let f = (pos - i as f32).clamp(0.0, 1.0);
                let [a, b] = [f32::from(table[i]), f32::from(table[n])];
                (a + (b - a) * f) / f32::from(u16::MAX)
            }
            OpKind::Polynomial(coeffs) => {
                let x = f64::from(value.clamp(0.0, 1.0));
                coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c) as f32
            }
            OpKind::Gain(map) => {
                let po = plane.saturating_sub(self.region.plane);
                value * map.gain_at(row as f64, col as f64, extent, po)
            }
            OpKind::OffsetRow(vals) => value + vals[(row - self.region.top) / self.region.row_pitch],
            OpKind::OffsetCol(vals) => value + vals[(col - self.region.left) / self.region.col_pitch],
            OpKind::ScaleRow(vals) => value * vals[(row - self.region.top) / self.region.row_pitch],
            OpKind::ScaleCol(vals) => value * vals[(col - self.region.left) / self.region.col_pitch],
        }
    }
}

/// Stage-2 DNG `OpcodeList2` evaluator separating pre-demosaic ops from post-HCG GainMaps.
#[derive(Clone, Debug, Default)]
pub struct Stage2Corrections {
    pub extent: [usize; 2], // [width, height]
    deferred_gains: Vec<(DngGainMap, bool)>, // (map, is_dense_full)
    pre_ops: Vec<Operation>,
}

impl Stage2Corrections {
    pub fn parse(bytes: &[u8], width: usize, height: usize, planes: usize) -> Self {
        let mut out = Self {
            extent: [width, height],
            deferred_gains: Vec::new(),
            pre_ops: Vec::new(),
        };
        if bytes.is_empty() || width == 0 || height == 0 {
            return out;
        }
        let Ok(parsed) = parse_opcodes(bytes, planes) else {
            return out;
        };
        // From the end backward: multiplicative GainMaps reaching full edges can safely
        // move after highlight reconstruction (post-HCG) so clipped sites stay detectable.
        let mut movable = true;
        let mut pre_rev = Vec::new();
        let mut deferred_rev = Vec::new();
        for op in parsed.into_iter().rev() {
            movable &= op.is_multiplicative();
            if movable
                && matches!(&op.kind, OpKind::Gain(_))
                && op.region.reaches_edges(height, width)
            {
                let dense = op.region.is_dense();
                if let OpKind::Gain(map) = op.kind {
                    deferred_rev.push((map, dense));
                }
            } else {
                pre_rev.push(op);
            }
        }
        pre_rev.reverse();
        deferred_rev.reverse();
        out.pre_ops = pre_rev;
        out.deferred_gains = deferred_rev;
        out
    }

    pub fn has_pre_ops(&self) -> bool {
        !self.pre_ops.is_empty()
    }

    pub fn has_deferred_gains(&self) -> bool {
        !self.deferred_gains.is_empty()
    }

    /// Apply pre-HCG Stage-2 operations directly to a single-plane raw mosaic.
    pub fn apply_to_mosaic(
        &self,
        samples: &mut [u16],
        width: usize,
        height: usize,
        cfa_at: &(impl Fn(usize, usize) -> u8 + Sync),
        channel_black: [f32; 4],
        channel_white: [f32; 4],
    ) {
        if self.pre_ops.is_empty() || width == 0 || height == 0 {
            return;
        }
        let ext = [self.extent[1] as f64, self.extent[0] as f64];
        samples.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for (x, sample) in row.iter_mut().enumerate() {
                let ch = usize::from(cfa_at(x, y).min(3));
                let black = channel_black[ch];
                let white = channel_white[ch].max(black + 1.0);
                let range = white - black;
                let recorded = (f32::from(*sample) - black) / range;
                if !recorded.is_finite() || recorded >= 1.0 {
                    continue;
                }
                let val = self
                    .pre_ops
                    .iter()
                    .fold(recorded, |v, op| op.apply(v, y, x, 0, ext).min(1.0));
                if (val - recorded).abs() > 1e-6 {
                    *sample = (black + val * range).round().clamp(0.0, 65535.0) as u16;
                }
            }
        });
    }

    /// Evaluate all deferred `GainMap`s at ActiveArea coordinate `(row, col)` -> gain factor
    /// for Bayer/RGB channel `plane` (`0..4`).
    pub fn deferred_gain_at(&self, row: f64, col: f64, plane: usize) -> f32 {
        if self.deferred_gains.is_empty() {
            return 1.0;
        }
        let ext = [self.extent[1] as f64, self.extent[0] as f64];
        let mut g = 1.0f32;
        for (map, dense) in &self.deferred_gains {
            if *dense || map.region.contains(row.round() as usize, col.round() as usize, 0) {
                g *= map.gain_at(row, col, ext, plane.saturating_sub(map.region.plane));
            }
        }
        g
    }

    /// Apply pre-ops and deferred post-HCG GainMaps onto a linear RGB buffer (`width * height * 3`, `[0..]` normalized).
    pub fn apply_deferred_gains_to_rgb(&self, rgb: &mut [f32], width: usize, height: usize) {
        if self.deferred_gains.is_empty() || width == 0 || height == 0 {
            return;
        }
        let [ext_w, ext_h] = self.extent;
        let sx_scale = ext_w.max(1) as f64 / width.max(1) as f64;
        let sy_scale = ext_h.max(1) as f64 / height.max(1) as f64;
        rgb.par_chunks_mut(width * 3).enumerate().for_each(|(y, row)| {
            let fy = y as f64 * sy_scale;
            for (x, px) in row.chunks_exact_mut(3).enumerate() {
                let fx = x as f64 * sx_scale;
                for c in 0..3 {
                    px[c] *= self.deferred_gain_at(fy, fx, c);
                }
            }
        });
    }
}

fn parse_opcodes(bytes: &[u8], planes: usize) -> Result<Vec<Operation>> {
    let mut r = Reader::new(bytes);
    let count = r.u32()? as usize;
    let mut ops = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let id = r.u32()?;
        let version = r.u32()?;
        let _flags = r.u32()?;
        let size = r.u32()? as usize;
        let params = r.take(size)?;
        if version > MAX_OPCODE_VERSION {
            bail!("unsupported DNG opcode version {version:#x}");
        }
        let mut pr = Reader::new(params);
        let op = match id {
            GAIN_MAP => {
                let map = DngGainMap::read(params)?;
                ensure!(map.region.plane < planes, "GainMap plane out of range");
                Operation {
                    region: map.region.clone(),
                    kind: OpKind::Gain(map),
                }
            }
            MAP_TABLE => {
                let region = Region::read(&mut pr)?;
                let n = pr.u32()? as usize;
                ensure!(n > 0 && n * 2 == pr.remaining(), "invalid MapTable length");
                let tbl = (0..n).map(|_| pr.u16()).collect::<Result<Vec<_>>>()?;
                Operation { region, kind: OpKind::Table(tbl) }
            }
            MAP_POLYNOMIAL => {
                let region = Region::read(&mut pr)?;
                let deg = pr.u32()? as usize;
                ensure!(deg <= 8 && pr.remaining() == (deg + 1) * 8, "invalid MapPolynomial");
                let coeffs = (0..=deg).map(|_| pr.f64()).collect::<Result<Vec<_>>>()?;
                Operation { region, kind: OpKind::Polynomial(coeffs) }
            }
            DELTA_PER_ROW | SCALE_PER_ROW => {
                let region = Region::read(&mut pr)?;
                let n = pr.u32()? as usize;
                ensure!(n == region.rows() && n * 4 == pr.remaining(), "invalid per-row opcode");
                let vals = (0..n).map(|_| pr.f32()).collect::<Result<Vec<_>>>()?;
                Operation {
                    region,
                    kind: if id == DELTA_PER_ROW { OpKind::OffsetRow(vals) } else { OpKind::ScaleRow(vals) },
                }
            }
            DELTA_PER_COLUMN | SCALE_PER_COLUMN => {
                let region = Region::read(&mut pr)?;
                let n = pr.u32()? as usize;
                ensure!(n == region.columns() && n * 4 == pr.remaining(), "invalid per-col opcode");
                let vals = (0..n).map(|_| pr.f32()).collect::<Result<Vec<_>>>()?;
                Operation {
                    region,
                    kind: if id == DELTA_PER_COLUMN { OpKind::OffsetCol(vals) } else { OpKind::ScaleCol(vals) },
                }
            }
            _ => bail!("unsupported OpcodeList2 id {id}"),
        };
        ops.push(op);
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_be_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }
    fn push_be_f32(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_be_bytes());
    }
    fn push_be_f64(out: &mut Vec<u8>, v: f64) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    #[test]
    fn parses_scale_per_row_and_defers_full_frame_gain_map() {
        let mut op_list = Vec::new();
        push_be_u32(&mut op_list, 2); // 2 opcodes

        // Opcode 0: ScalePerRow (12) scaling 4 rows by [1.0, 1.25, 1.0, 1.0]
        let mut p0 = Vec::new();
        for v in [0u32, 0, 4, 4, 0, 1, 1, 1, 4] {
            push_be_u32(&mut p0, v);
        }
        for v in [1.0f32, 1.25, 1.0, 1.0] {
            push_be_f32(&mut p0, v);
        }
        push_be_u32(&mut op_list, SCALE_PER_ROW);
        push_be_u32(&mut op_list, 0x0103_0000);
        push_be_u32(&mut op_list, 0);
        push_be_u32(&mut op_list, p0.len() as u32);
        op_list.extend_from_slice(&p0);

        // Opcode 1: GainMap (9) 2x2 radial vignetting compensation [1.5 .. 2.0]
        let mut p1 = Vec::new();
        for v in [0u32, 0, 4, 4, 0, 1, 1, 1] {
            push_be_u32(&mut p1, v);
        }
        push_be_u32(&mut p1, 2);
        push_be_u32(&mut p1, 2);
        push_be_f64(&mut p1, 1.0);
        push_be_f64(&mut p1, 1.0);
        push_be_f64(&mut p1, 0.0);
        push_be_f64(&mut p1, 0.0);
        push_be_u32(&mut p1, 1);
        for g in [1.5f32, 1.5, 2.0, 2.0] {
            push_be_f32(&mut p1, g);
        }
        push_be_u32(&mut op_list, GAIN_MAP);
        push_be_u32(&mut op_list, 0x0103_0000);
        push_be_u32(&mut op_list, 0);
        push_be_u32(&mut op_list, p1.len() as u32);
        op_list.extend_from_slice(&p1);

        let st2 = Stage2Corrections::parse(&op_list, 4, 4, 1);
        assert!(st2.has_pre_ops());
        assert!(st2.has_deferred_gains(), "GainMap should defer past HCG!");
        assert!((st2.deferred_gain_at(0.0, 0.0, 0) - 1.5).abs() < 1e-4);
        assert!((st2.deferred_gain_at(4.0, 0.0, 0) - 2.0).abs() < 1e-4);

        let mut samples = vec![10_000u16; 16];
        samples[0] = 65_535; // Clipped pixel must remain clipped for HCG
        let cfa = |_: usize, _: usize| 0u8;
        st2.apply_to_mosaic(&mut samples, 4, 4, &cfa, [0.0; 4], [65_535.0; 4]);
        assert_eq!(samples[0], 65_535);
        assert_eq!(samples[4], 12_500); // Row 1 scaled by 1.25 BEFORE GainMap

        let mut rgb = vec![1.0f32; 16 * 3];
        st2.apply_deferred_gains_to_rgb(&mut rgb, 4, 4);
        assert!((rgb[0] - 1.5).abs() < 1e-4);
    }
}
