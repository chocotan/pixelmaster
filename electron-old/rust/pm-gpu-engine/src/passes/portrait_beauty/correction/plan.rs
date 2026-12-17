use super::super::resource_plan::MaskCoverage;
use super::{CorrectionByteState, CorrectionKey, CorrectionParams};
use crate::texture_pool::TextureKey;
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrectionImage {
    Source,
    Masks,
    TemporaryA,
    TemporaryB,
    Fine,
    Coarse,
    Hessian,
    Blemish,
    PouchBox,
    Corrected,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blur {
    pub source: CorrectionImage,
    pub output: CorrectionImage,
    pub controls: [u32; 4],
}
#[derive(Clone, Debug)]
pub struct CorrectionPlan {
    pub width: u32,
    pub height: u32,
    pub images: Vec<CorrectionImage>,
    pub(crate) linear: bool,
    pub(crate) blurs: Vec<Blur>,
    pub(crate) dispatches: u8,
}
impl CorrectionPlan {
    pub fn linear(
        width: u32,
        height: u32,
        p: &CorrectionParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        Self::build(width, height, p, coverage, true)
    }
    pub fn byte(
        width: u32,
        height: u32,
        p: &CorrectionParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        Self::build(width, height, p, coverage, false)
    }
    fn build(
        width: u32,
        height: u32,
        p: &CorrectionParams,
        coverage: MaskCoverage,
        linear: bool,
    ) -> Result<Self> {
        p.validate()?;
        ensure!(width > 0 && height > 0, "S3 correction empty canvas");
        let mut out = Self {
            width,
            height,
            images: vec![],
            linear,
            blurs: vec![],
            dispatches: 0,
        };
        if coverage == MaskCoverage::Empty
            || if linear {
                !p.enabled()
            } else {
                p.is_identity()
            }
        {
            return Ok(out);
        }
        ensure!(
            width.max(height) <= 16384 && u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 correction source exceeds envelope"
        );
        use CorrectionImage::*;
        if linear {
            out.images.extend([Source, Masks]);
            out.dispatches = 2;
        }
        if linear && !p.is_identity() {
            out.images.extend([TemporaryA, Fine, Coarse, Corrected]);
            let stride = (width.min(height) as f32 / 1366.)
                .clamp(1., 4.)
                .round_ties_even() as u32;
            if stride > 1 {
                out.images.push(TemporaryB);
            }
            let mut lowpass = |source, output, radius, extra_stride| {
                out.blurs.push(Blur {
                    source,
                    output: TemporaryA,
                    controls: [radius, 1, 0, 0],
                });
                out.blurs.push(Blur {
                    source: TemporaryA,
                    output: if stride > 1 { TemporaryB } else { output },
                    controls: [radius, 1, 0, 1],
                });
                if stride > 1 {
                    out.blurs.push(Blur {
                        source: TemporaryB,
                        output: TemporaryA,
                        controls: [3, extra_stride, 8, 0],
                    });
                    out.blurs.push(Blur {
                        source: TemporaryA,
                        output,
                        controls: [3, extra_stride, 8, 1],
                    });
                }
            };
            lowpass(Source, Fine, 3, stride);
            lowpass(Fine, Coarse, 9, stride * 3);
            out.dispatches = 2 + out.blurs.len() as u8;
        }
        if p.blemish() {
            out.images.push(Hessian);
            out.dispatches += 2;
        }
        if p.blemish() && p.pouch() {
            out.images.push(Blemish);
        }
        if p.pouch() {
            out.images.push(PouchBox);
            out.dispatches += 2;
        }
        Ok(out)
    }
    pub fn is_identity(&self) -> bool {
        self.dispatches == 0
    }
    pub fn allocation_keys(&self) -> Vec<TextureKey> {
        vec![
            TextureKey {
                width: self.width,
                height: self.height,
                format: wgpu::TextureFormat::Rgba8Uint
            };
            self.images.len()
        ]
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.images.len() as u64 * u64::from(self.width) * u64::from(self.height) * 4
    }
    /// Actual per-dispatch uniform buffers, reserved before encode by the caller.
    pub fn uniform_bytes(&self) -> u64 {
        u64::from(self.dispatches) * super::pass::UNIFORM_BYTES
    }
    pub fn dispatch_count(&self) -> u8 {
        self.dispatches
    }
    pub fn source_halo(&self) -> u32 {
        if self.is_identity() {
            return 0;
        }
        let scale = (self.width.min(self.height) as f32 / 1366.).clamp(1., 4.);
        let stride = scale.round_ties_even() as u32;
        3 + 9
            + if stride > 1 { 12 * stride } else { 0 }
            + (2. * scale).round_ties_even().clamp(2., 8.) as u32
    }
}
/// Caller-owned leases, in `plan.images` order, all disjoint. No hidden images.
pub struct CorrectionResources<'a> {
    pub images: Vec<&'a wgpu::Texture>,
    pub key: CorrectionKey,
}
impl<'a> CorrectionResources<'a> {
    pub fn get(&self, plan: &CorrectionPlan, id: CorrectionImage) -> &'a wgpu::Texture {
        self.images[plan
            .images
            .iter()
            .position(|v| *v == id)
            .expect("planned correction image")]
    }
    pub fn byte_state(&self, plan: &CorrectionPlan) -> Result<CorrectionByteState<'a>> {
        ensure!(
            plan.linear && !plan.is_identity() && plan.images.contains(&CorrectionImage::Fine),
            "S3 correction byte state requires active linear reference plan"
        );
        use CorrectionImage::*;
        Ok(CorrectionByteState {
            source: self.get(plan, Source),
            fine: self.get(plan, Fine),
            coarse: self.get(plan, Coarse),
            masks: self.get(plan, Masks),
            key: self.key,
        })
    }
    pub(crate) fn validate(
        &self,
        device: &wgpu::Device,
        plan: &CorrectionPlan,
        key: CorrectionKey,
        external: &[&wgpu::Texture],
    ) -> Result<()> {
        self.key.require_key(key)?;
        ensure!(
            self.images.len() == plan.images.len(),
            "S3 correction scratch count mismatch"
        );
        for (i, t) in self.images.iter().enumerate() {
            super::validate::texture(
                device,
                t,
                [plan.width, plan.height],
                wgpu::TextureFormat::Rgba8Uint,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            )?;
            ensure!(
                !external.contains(t) && !self.images[..i].contains(t),
                "S3 correction scratch aliases live external/scratch texture"
            );
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_native_degree_boundaries() {
        let p = CorrectionParams {
            degrees: [100., 100., 0., 0.],
        };
        let empty = CorrectionPlan::linear(127, 67, &p, MaskCoverage::Empty).unwrap();
        assert!(empty.is_identity());
        assert_eq!(empty.temporary_bytes() + empty.uniform_bytes(), 0);
        assert_eq!(empty.source_halo(), 0);
        let tiny = CorrectionParams {
            degrees: [0.00001, 0., 0., 0.],
        };
        assert!(
            CorrectionPlan::linear(127, 67, &tiny, MaskCoverage::Present)
                .unwrap()
                .is_identity()
        );
        assert!(!CorrectionPlan::byte(127, 67, &tiny, MaskCoverage::Present)
            .unwrap()
            .is_identity());
        assert!(!CorrectionPlan::linear(
            127,
            67,
            &CorrectionParams {
                degrees: [-50., -100., 0., 0.]
            },
            MaskCoverage::Present
        )
        .unwrap()
        .is_identity());
        let large = CorrectionPlan::linear(4096, 3072, &p, MaskCoverage::Present).unwrap();
        assert_eq!(large.blurs.len(), 8);
        assert!(large.temporary_bytes() > 384 * 1024 * 1024);
        assert_eq!(large.uniform_bytes(), 14 * 48);
        assert_eq!(large.source_halo(), 40);
    }
}
