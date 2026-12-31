use super::super::{MakeupBoundary, MakeupParams};
use crate::texture_pool::{ExternalReservation, TextureKey, TexturePool, DEFAULT_TEXTURE_BUDGET};
use anyhow::{ensure, Result};
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MakeupTileWindow {
    pub origin: [u32; 2],
    pub extent: [u32; 2],
}
impl MakeupTileWindow {
    fn expand(self, negative: [u32; 2], positive: [u32; 2], canvas: [u32; 2]) -> Self {
        let origin = std::array::from_fn(|i| self.origin[i].saturating_sub(negative[i]));
        let extent = std::array::from_fn(|i| {
            (self.origin[i] + self.extent[i])
                .saturating_add(positive[i])
                .min(canvas[i])
                - origin[i]
        });
        Self { origin, extent }
    }
    fn union(self, other: Self) -> Self {
        let origin = std::array::from_fn(|i| self.origin[i].min(other.origin[i]));
        let extent = std::array::from_fn(|i| {
            (self.origin[i] + self.extent[i]).max(other.origin[i] + other.extent[i]) - origin[i]
        });
        Self { origin, extent }
    }
    pub fn key(self, format: wgpu::TextureFormat) -> TextureKey {
        TextureKey {
            width: self.extent[0],
            height: self.extent[1],
            format,
        }
    }
    pub fn pixels(self) -> u64 {
        u64::from(self.extent[0]) * u64::from(self.extent[1])
    }
    pub(super) fn words(self) -> [i32; 4] {
        [
            self.origin[0] as i32,
            self.origin[1] as i32,
            self.extent[0] as i32,
            self.extent[1] as i32,
        ]
    }
}

/// Source provenance F/M/id is independent of the post-S1 full canvas C.
/// O is the core origin; signed R/extent describe the upstream render region.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MakeupTileDomain {
    pub full_source: [u32; 2],
    pub full_canvas: [u32; 2],
    pub mip_extent: [u32; 2],
    pub mip_level: u32,
    pub output_origin: [u32; 2],
    pub output_extent: [u32; 2],
    pub render_origin: [i32; 2],
    pub render_extent: [u32; 2],
    pub tile_id: u64,
}
impl MakeupTileDomain {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.mip_level < 32, "S6 invalid whole-source mip id");
        let divisor = 1u64 << self.mip_level;
        ensure!(
            self.mip_extent
                == self
                    .full_source
                    .map(|v| u64::from(v).div_ceil(divisor) as u32),
            "S6 full-source mip extent/id mismatch"
        );
        for i in 0..2 {
            ensure!(
                self.full_source[i] > 0
                    && self.full_source[i] <= 1 << 24
                    && self.full_canvas[i] > 0
                    && self.full_canvas[i] <= 1 << 24
                    && self.output_extent[i] > 0
                    && u64::from(self.output_origin[i]) + u64::from(self.output_extent[i])
                        <= u64::from(self.full_canvas[i])
                    && self.render_extent[i] > 0
                    && i64::from(self.render_origin[i]) >= -(1 << 24)
                    && i64::from(self.render_origin[i]) + i64::from(self.render_extent[i])
                        <= 1 << 24,
                "S6 invalid global F/C/O/signed-R domain"
            );
        }
        Ok(())
    }
}

/// All upstream identities are explicit, including selected-face and pose producers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MakeupTileProducerKey {
    pub source_id: u64,
    pub source_epoch: u64,
    pub source_fields: u64,
    pub semantics: u64,
    pub selected_face: u64,
    pub makeup_pose: u64,
    pub input_domain: u64,
}
#[derive(Clone, Debug)]
pub struct MakeupTilePlan {
    pub domain: MakeupTileDomain,
    pub boundary: MakeupBoundary,
    pub producer: MakeupTileProducerKey,
    /// W contains every true source-image tap, after global canvas clamp.
    pub source_window: MakeupTileWindow,
    pub detect_window: MakeupTileWindow,
    pub horizontal_window: MakeupTileWindow,
    pub output_window: MakeupTileWindow,
    pub detect_radius: u32,
    pub feather_radius: u32,
    pub main_negative: u32,
    pub main_positive: u32,
    pub dispatches: u32,
    pub(super) controls: Vec<u8>,
    params: MakeupParams,
    covered: bool,
}
impl MakeupTilePlan {
    /// Constant work: this never visits image pixels or manufactures sourceFields.
    pub fn new(
        domain: MakeupTileDomain,
        boundary: MakeupBoundary,
        params: &MakeupParams,
        has_coverage: bool,
        producer: MakeupTileProducerKey,
    ) -> Result<Self> {
        domain.validate()?;
        ensure!(
            producer.source_id != 0 && producer.source_epoch != 0,
            "S6 invalid source identity/epoch"
        );
        params.validate()?;
        let output_window = MakeupTileWindow {
            origin: domain.output_origin,
            extent: domain.output_extent,
        };
        let light = params.eyelight.active();
        let active = !params.is_identity() && (has_coverage || light);
        let bright = active && params.eye_bright > 0.;
        let size = domain.full_canvas[0].min(domain.full_canvas[1]) as f32;
        // WGSL round is ties-to-even, including the 240 scale transitions.
        // Catchlights are sampled from the per-eye sidecar bank: no detection/feather halo.
        let (feather_radius, detect_radius) = (0, 0);
        let red = if active && params.eye_red > 0. {
            (size / 240.).round_ties_even().clamp(2., 12.) as u32
        } else {
            0
        };
        let radius = (size / 360.).clamp(1.5, 8.);
        let main_negative = red.max(if bright { radius.ceil() as u32 } else { 0 });
        // pixel_bilinear unconditionally fetches b+1 even at integral centers.
        let main_positive = red.max(if bright { radius.floor() as u32 + 1 } else { u32::from(light) });
        let horizontal_window =
            output_window.expand([0, feather_radius], [0, feather_radius], domain.full_canvas);
        let detect_window =
            horizontal_window.expand([feather_radius, 0], [feather_radius, 0], domain.full_canvas);
        let source_window = output_window
            .expand([main_negative; 2], [main_positive; 2], domain.full_canvas)
            .union(detect_window.expand(
                [detect_radius; 2],
                [detect_radius; 2],
                domain.full_canvas,
            ));
        // Signed R can extend outside C, but must contain every physical W texel.
        for i in 0..2 {
            ensure!(
                i64::from(domain.render_origin[i]) <= i64::from(source_window.origin[i])
                    && i64::from(domain.render_origin[i]) + i64::from(domain.render_extent[i])
                        >= i64::from(source_window.origin[i]) + i64::from(source_window.extent[i]),
                "S6 signed render region omits actual production taps"
            );
        }
        Ok(Self {
            domain,
            boundary,
            producer,
            source_window,
            detect_window,
            horizontal_window,
            output_window,
            detect_radius,
            feather_radius,
            main_negative,
            main_positive,
            dispatches: u32::from(active),
            controls: params.control_bytes(),
            params: *params,
            covered: has_coverage,
        })
    }
    pub fn validate(&self) -> Result<()> {
        let canonical = Self::new(
            self.domain,
            self.boundary,
            &self.params,
            self.covered,
            self.producer,
        )?;
        self.require(&canonical)
    }
    /// Combine with the producer's revision discipline; F/C/O/R/M/id/W,
    /// explicit precision/domain, controls and selected face never alias.
    pub fn cache_key(&self) -> Result<u64> {
        self.validate()?;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.domain.hash(&mut hash);
        self.boundary.hash(&mut hash);
        self.producer.hash(&mut hash);
        self.controls.hash(&mut hash);
        self.covered.hash(&mut hash);
        self.source_window.hash(&mut hash);
        self.detect_window.hash(&mut hash);
        self.horizontal_window.hash(&mut hash);
        match self.params.active_face {
            super::super::ActiveFace::All => u32::MAX,
            super::super::ActiveFace::Index(i) => i,
        }
        .hash(&mut hash);
        Ok(hash.finish())
    }
    pub fn output_key(&self) -> Result<TextureKey> {
        self.validate()?;
        self.boundary.output_key(self.output_window.extent)
    }
    pub(super) fn controls_eye_bright(&self) -> bool {
        self.params.eye_bright > 0.
    }
    pub(super) fn controls_silkworm(&self) -> bool {
        self.params.silkworm > 0.1
    }
    pub fn scratch_keys(&self) -> [TextureKey; 2] {
        let dummy = MakeupTileWindow {
            origin: [0; 2],
            extent: [1; 2],
        };
        [dummy, dummy].map(|w| w.key(wgpu::TextureFormat::Rgba8Uint))
    }
    /// Input W + real sourceFields W + core output + two stage-specific scratch windows.
    /// Immutable curves/contour and existing bank stay owned/charged by their callers.
    pub fn required_texture_bytes(&self) -> Result<u64> {
        self.validate()?;
        if self.dispatches == 0 {
            return Ok(0);
        }
        let input = if self.boundary == MakeupBoundary::LegacyLinearF16 {
            8
        } else {
            16
        };
        Ok(self.source_window.pixels() * (input + 16)
            + self.boundary.output_bytes(self.output_window.extent)?
            + self
                .scratch_keys()
                .iter()
                .map(|k| u64::from(k.width) * u64::from(k.height) * 4)
                .sum::<u64>())
    }
    pub(super) fn words(&self) -> [[i32; 4]; 7] {
        [
            [
                self.domain.full_canvas[0] as i32,
                self.domain.full_canvas[1] as i32,
                self.domain.full_source[0] as i32,
                self.domain.full_source[1] as i32,
            ],
            self.source_window.words(),
            self.detect_window.words(),
            self.horizontal_window.words(),
            self.output_window.words(),
            [
                self.domain.render_origin[0],
                self.domain.render_origin[1],
                self.domain.render_extent[0] as i32,
                self.domain.render_extent[1] as i32,
            ],
            [
                self.domain.mip_extent[0] as i32,
                self.domain.mip_extent[1] as i32,
                self.domain.mip_level as i32,
                0,
            ],
        ]
    }
    pub(super) fn require(&self, other: &Self) -> Result<()> {
        ensure!(
            self.domain == other.domain
                && self.boundary == other.boundary
                && self.producer == other.producer
                && self.source_window == other.source_window
                && self.detect_window == other.detect_window
                && self.horizontal_window == other.horizontal_window
                && self.output_window == other.output_window
                && self.dispatches == other.dispatches
                && self.detect_radius == other.detect_radius
                && self.feather_radius == other.feather_radius
                && self.main_negative == other.main_negative
                && self.main_positive == other.main_positive
                && self.params.active_face == other.params.active_face
                && self.controls == other.controls,
            "S6 malformed/stale tile plan"
        );
        Ok(())
    }
    /// Invoke before allocating/uploading W. The transient probe verifies the complete
    /// texture peak; the returned SAME-pool charge retains real non-texture allocations.
    pub fn preflight(
        &self,
        pool: &mut TexturePool,
        budget: MakeupTileBudget,
    ) -> Result<MakeupTileReservation> {
        let buffers = if self.dispatches == 0 {
            0
        } else {
            std::mem::size_of::<crate::uniforms::makeup::MakeupUniform>() as u64
                + std::mem::size_of_val(&self.words()) as u64
                + (pm_render_contract::eye_highlight::EYE_HIGHLIGHT_MAX_EYES
                    * pm_render_contract::eye_highlight::EYE_HIGHLIGHT_MASK_BYTES)
                    as u64
        };
        let external = budget
            .external_gpu_bytes
            .checked_add(budget.upload_bytes)
            .and_then(|v| v.checked_add(budget.readback_bytes))
            .and_then(|v| v.checked_add(buffers))
            .ok_or_else(|| anyhow::anyhow!("S6 tile reservation overflow"))?;
        let texture = self.required_texture_bytes()?;
        let peak = external
            .checked_add(texture)
            .and_then(|v| v.checked_add(budget.additional_asset_bytes))
            .ok_or_else(|| anyhow::anyhow!("S6 tile peak overflow"))?;
        ensure!(
            budget
                .resident_host_bytes
                .checked_add(budget.transient_host_bytes)
                .is_some_and(|v| v <= budget.host_limit),
            "S6 tile host budget exceeded"
        );
        ensure!(
            pool.allocated_bytes()
                .checked_add(peak)
                .is_some_and(|v| v <= DEFAULT_TEXTURE_BUDGET),
            "S6 tile exceeds shared 384 MiB cap"
        );
        let probe = pool.reserve_external(peak)?;
        drop(probe);
        let charge = pool.reserve_external(external)?;
        Ok(MakeupTileReservation {
            plan: self.clone(),
            pool_address: pool as *const _ as usize,
            _charge: charge,
        })
    }
}
/// Assets already live in the pool are not charged again. Additional assets are
/// a preflight peak only; LutRegistry and asset texture leases retain their charges.
#[derive(Clone, Copy, Debug)]
pub struct MakeupTileBudget {
    pub external_gpu_bytes: u64,
    pub additional_asset_bytes: u64,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub resident_host_bytes: u64,
    pub transient_host_bytes: u64,
    pub host_limit: u64,
}
pub struct MakeupTileReservation {
    pub(super) plan: MakeupTilePlan,
    pub(super) pool_address: usize,
    _charge: ExternalReservation,
}
