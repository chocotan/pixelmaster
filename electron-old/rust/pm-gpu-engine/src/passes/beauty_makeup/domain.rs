//! Explicit image semantics; F32 storage never implies a transfer function.
use super::{MakeupNode, MakeupPass};
use crate::texture_pool::TextureKey;
use anyhow::{ensure, Result};

/// Retains the exact context borrow: wgpu 24 device IDs can collide across instances.
/// The legacy pass type/API stays owned and unchanged.
///
/// ```compile_fail,E0505
/// use pm_gpu_engine::{GpuContext, passes::beauty_makeup::MakeupPass};
/// let context = GpuContext::new().unwrap();
/// let pass = MakeupPass::new_native_display_srgb_f32(&context).unwrap();
/// let moved = context;
/// assert_eq!(pass.domain(), pm_gpu_engine::passes::beauty_makeup::MakeupDomain::NativeDisplaySrgb);
/// ```
pub struct NativeDisplaySrgbF32Pass<'ctx> {
    pub(super) inner: MakeupPass,
    pub(super) _context: &'ctx crate::GpuContext,
}
impl std::ops::Deref for NativeDisplaySrgbF32Pass<'_> {
    type Target = MakeupPass;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MakeupDomain {
    LegacyLinear,
    NativeDisplaySrgb,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MakeupBoundary {
    LegacyLinearF16,
    LegacyLinearF32,
    /// Bounded display-sRGB RGB in/out; HDR headroom stays in a separate sidecar.
    NativeDisplaySrgbF32,
}
impl MakeupBoundary {
    pub fn domain(self) -> MakeupDomain {
        match self {
            Self::LegacyLinearF16 | Self::LegacyLinearF32 => MakeupDomain::LegacyLinear,
            Self::NativeDisplaySrgbF32 => MakeupDomain::NativeDisplaySrgb,
        }
    }
    pub fn input_format(self) -> wgpu::TextureFormat {
        match self {
            Self::LegacyLinearF16 => wgpu::TextureFormat::Rgba16Float,
            _ => wgpu::TextureFormat::Rgba32Float,
        }
    }
    pub fn output_format(self) -> wgpu::TextureFormat {
        match self {
            Self::NativeDisplaySrgbF32 => wgpu::TextureFormat::Rgba32Float,
            _ => wgpu::TextureFormat::Rgba16Float,
        }
    }
    pub fn output_key(self, extent: [u32; 2]) -> Result<TextureKey> {
        ensure!(extent.iter().all(|v| *v > 0), "S6 empty canvas");
        self.output_bytes(extent)?;
        Ok(TextureKey {
            width: extent[0],
            height: extent[1],
            format: self.output_format(),
        })
    }
    pub fn output_bytes(self, extent: [u32; 2]) -> Result<u64> {
        let bytes = if self == Self::NativeDisplaySrgbF32 {
            16
        } else {
            8
        };
        u64::from(extent[0])
            .checked_mul(u64::from(extent[1]))
            .and_then(|pixels| pixels.checked_mul(bytes))
            .ok_or_else(|| anyhow::anyhow!("S6 output byte size overflow"))
    }
}

/// Combine with RenderPassNode::parameters(), which contains controls and poses.
/// revision_hash must cover source, geometry, masks and the upstream domain producer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MakeupCacheKey {
    pub boundary: MakeupBoundary,
    pub extent: [u32; 2],
    pub revision_hash: u64,
}
impl MakeupNode<'_> {
    pub fn cache_key(&self, boundary: MakeupBoundary, extent: [u32; 2]) -> Result<MakeupCacheKey> {
        ensure!(
            boundary.domain() == self.pass.domain,
            "S6 cache boundary differs from factory domain"
        );
        boundary.output_key(extent)?;
        Ok(MakeupCacheKey {
            boundary,
            extent,
            revision_hash: self.inputs.revision_hash,
        })
    }
}
