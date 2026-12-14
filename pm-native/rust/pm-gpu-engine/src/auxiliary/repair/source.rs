use super::RepairEpoch;
use anyhow::{ensure, Result};
use pm_render_contract::{
    validate_inpaint_bundle, InpaintBundleHeader, MappingDescriptor, MAX_SOURCE_DIMENSION,
    MAX_SOURCE_PIXELS,
};

/// Authoritative original scene-linear source BEFORE denoise, geometry, tone or beauty.
/// Source-build sanitation/decoding belongs to the caller; no implicit fp16 conversion.
pub struct LinearSource<'a> {
    pub(super) epoch: RepairEpoch,
    pub(super) width: u32,
    pub(super) height: u32,
    pixels: Pixels<'a>,
}
enum Pixels<'a> {
    Slice(&'a [[f32; 4]]),
    Reader(&'a (dyn Fn(u32, u32) -> [f32; 4] + Send + Sync)),
}
impl<'a> LinearSource<'a> {
    pub fn new(epoch: RepairEpoch, width: u32, height: u32, rgba: &'a [[f32; 4]]) -> Result<Self> {
        validate_source(epoch, width, height)?;
        ensure!(
            rgba.len() as u64 == u64::from(width) * u64::from(height),
            "invalid original linear source payload"
        );
        Ok(Self {
            epoch,
            width,
            height,
            pixels: Pixels::Slice(rgba),
        })
    }
    /// Read authoritative original pixels on demand; the caller retains source-build decoding.
    /// Only in-bounds coordinates are requested, including repeated border samples.
    pub fn from_reader(
        epoch: RepairEpoch,
        width: u32,
        height: u32,
        reader: &'a (dyn Fn(u32, u32) -> [f32; 4] + Send + Sync),
    ) -> Result<Self> {
        validate_source(epoch, width, height)?;
        Ok(Self {
            epoch,
            width,
            height,
            pixels: Pixels::Reader(reader),
        })
    }
    pub fn extent(&self) -> [u32; 2] {
        [self.width, self.height]
    }
    pub fn epoch(&self) -> RepairEpoch {
        self.epoch
    }
}
fn validate_source(epoch: RepairEpoch, width: u32, height: u32) -> Result<()> {
    ensure!(
        epoch.source_id != 0
            && epoch.source_revision != 0
            && width > 0
            && height > 0
            && width <= MAX_SOURCE_DIMENSION
            && height <= MAX_SOURCE_DIMENSION
            && u64::from(width) * u64::from(height) <= MAX_SOURCE_PIXELS,
        "invalid original linear source extent/identity"
    );
    Ok(())
}
/// Raw accepted bundle, validated by the existing render contract. Later rectangles
/// win even when their alpha is zero; manual flags do not scale tool sampling.
pub struct AcceptedRepairs<'a> {
    pub(super) epoch: RepairEpoch,
    pub(super) header: InpaintBundleHeader,
    pub(super) width: u32,
    pub(super) bytes: &'a [u8],
}
impl<'a> AcceptedRepairs<'a> {
    pub fn new(epoch: RepairEpoch, descriptor: MappingDescriptor, bytes: &'a [u8]) -> Result<Self> {
        let header = validate_inpaint_bundle(descriptor, bytes)?;
        ensure!(
            descriptor.source_id == epoch.source_id
                && descriptor.revision == epoch.inpaint_revision
                && header.source_revision == epoch.source_revision,
            "accepted repairs source/atlas revision mismatch"
        );
        Ok(Self {
            epoch,
            header,
            width: descriptor.width,
            bytes,
        })
    }
}
pub(super) fn sample(
    source: &LinearSource<'_>,
    accepted: Option<&AcceptedRepairs<'_>>,
    x: i32,
    y: i32,
) -> Result<[f32; 4]> {
    let x = x.clamp(0, source.width as i32 - 1) as u32;
    let y = y.clamp(0, source.height as i32 - 1) as u32;
    let mut result = match &source.pixels {
        Pixels::Slice(rgba) => rgba[(y * source.width + x) as usize],
        Pixels::Reader(reader) => reader(x, y),
    };
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "nonfinite original source sample"
    );
    result[3] = 0.0;
    if let Some(accepted) = accepted {
        if let Some(p) = accepted.header.patches.iter().rev().find(|p| {
            let [px, py, w, h] = p.source_rect;
            x >= px && y >= py && x - px < w && y - py < h
        }) {
            let [px, py, _, _] = p.source_rect;
            let i = ((y - py + p.atlas_rect[1]) * accepted.width + x - px + p.atlas_rect[0])
                as usize
                * 4;
            let pixel = &accepted.bytes[i..i + 4];
            let a = pixel[3] as f32 / 255.0;
            for c in 0..3 {
                let s = pixel[c] as f32 / 255.0;
                let linear = if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                };
                result[c] = result[c] * (1.0 - a) + linear * a;
            }
            result[3] = a;
        }
    }
    Ok(result)
}
pub(super) fn bilinear(
    source: &LinearSource<'_>,
    accepted: Option<&AcceptedRepairs<'_>>,
    x: f32,
    y: f32,
) -> Result<[f32; 4]> {
    let sx = (x - 0.5).clamp(0.0, (source.width - 1) as f32);
    let sy = (y - 0.5).clamp(0.0, (source.height - 1) as f32);
    let ix = sx.floor() as i32;
    let iy = sy.floor() as i32;
    let fx = sx - ix as f32;
    let fy = sy - iy as f32;
    let a = sample(source, accepted, ix, iy)?;
    let b = sample(source, accepted, ix + 1, iy)?;
    let c = sample(source, accepted, ix, iy + 1)?;
    let d = sample(source, accepted, ix + 1, iy + 1)?;
    Ok(std::array::from_fn(|k| {
        (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy
    }))
}
