use crate::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    MappingDescriptor, RenderParameterBlock, SidecarKind, SidecarRevisions, MAX_RENDER_SIDECARS,
};

pub use pm_render_contract::render_parameter_index as indices;

pub const HALIDE_PARAMETER_SCHEMA_REVISION: u64 = 18;

// 1605..1609 already belong to body skin / eyes / teeth; preserve their owner.
pub const BW_ENABLED: usize = 1610;
pub const BW_MIX_BASE: usize = 1611;
pub const COLOR_GRADING_BASE: usize = 1619;
pub const COLOR_GRADING_ENABLED: usize = 1631;
pub const GRADING_BLENDING: usize = 1632;
pub const GRADING_BALANCE: usize = 1633;
pub const VIGNETTE_STYLE: usize = 1715;
pub const VIGNETTE_FEATHER: usize = 1716;
pub const VIGNETTE_ROUNDNESS: usize = 1717;
pub const VIGNETTE_HIGHLIGHTS: usize = 1718;
pub const GRAIN_ROUGHNESS: usize = 1719;
pub const PARAMETRIC_REGIONS: usize = indices::PARAMETRIC_REGIONS;
pub const PARAMETRIC_SPLITS: usize = indices::PARAMETRIC_SPLITS;
pub const NOISE_DETAIL_BASE: usize = indices::NOISE_DETAIL_BASE;

/// Luminance-preserving linear-RGB white-balance gains calibrated to match
/// Native / Lightroom / Reference temperature (-100..100) and tint (-100..100) strength
/// without negative-channel clipping at extreme corners.
pub fn wb_linear_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let t = (temperature / 100.0).clamp(-1.0, 1.0);
    let g = (tint / 100.0).clamp(-1.0, 1.0);
    let rr = (0.62 * t + 0.30 * g).exp();
    let gr = (0.04 * t - 0.34 * g).exp();
    let br = (-0.88 * t + 0.28 * g).exp();
    let norm = 1.0 / (0.2126 * rr + 0.7152 * gr + 0.0722 * br);
    [rr * norm, gr * norm, br * norm]
}

// LightCraft wheel() (MIT, b70ae174): resolve HSV -> OkLCh hue once per render,
// using the same composed sRGB matrices as the Halide color stage.
pub fn grading_wheel([hue, sat, lum]: [f32; 3]) -> [f32; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h.rem_euclid(2.0) - 1.0).abs();
    let rgb = match h as u32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        4 => [x, 0.0, 1.0],
        _ => [1.0, 0.0, x],
    }
    .map(|v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let [r, g, b] = rgb;
    let l = (0.4121764600 * r + 0.5362739563 * g + 0.05144037306 * b).cbrt();
    let m = (0.2119092047 * r + 0.6807178855 * g + 0.1073998436 * b).cbrt();
    let s = (0.08834481239 * r + 0.2818539739 * g + 0.6302809119 * b).cbrt();
    let angle = (0.02590403706 * l + 0.7827717662 * m - 0.8086757660 * s)
        .atan2(1.977998495 * l - 2.428592205 * m + 0.4505937099 * s);
    let strength = sat.clamp(0.0, 100.0) / 100.0 * 0.09;
    [
        strength * angle.cos(),
        strength * angle.sin(),
        lum.clamp(-100.0, 100.0) / 100.0 * 0.12,
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct HalideSidecarDescriptor {
    pub kind: SidecarKind,
    pub mapping: MappingDescriptor,
}

#[derive(Clone, Copy, Debug)]
pub struct HalideParameterSnapshot {
    pub schema_revision: u64,
    pub params_revision: u64,
    pub params: AdjustParams,
    crop_affine: Option<[f32; 6]>,
    export_hdr:bool,
    sidecars: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS],
}

impl HalideParameterSnapshot {
    pub fn new<I>(params_revision: u64, params: AdjustParams, sidecars: I) -> Result<Self>
    where
        I: IntoIterator<Item = (SidecarKind, MappingDescriptor)>,
    {
        if params_revision == 0 {
            bail!("Halide parameter revision must be non-zero");
        }
        validate_finite_params(&params)?;
        anyhow::ensure!(params.parametric_regions.iter().all(|v| v.is_finite() && (-100.0..=100.0).contains(v)),"parameter curve regions must be finite within -100..100");
        let [a,b,c]=params.parametric_splits;
        anyhow::ensure!([a,b,c].iter().all(|v| v.is_finite()) && a>=10.0 && c<=90.0 && a<b && b<c,
            "parameter curve split points must be ordered within 10..90");
        anyhow::ensure!([params.noise_reduction_detail,params.noise_reduction_contrast,params.color_noise_detail,
            params.color_noise_smoothness,params.sharpen_masking].iter().all(|v| v.is_finite() && (0.0..=100.0).contains(v)),
            "noise detail and sharpening masking must be finite within 0..100");
        anyhow::ensure!(params.ai_denoise_amount.is_finite() && (0.0..=100.0).contains(&params.ai_denoise_amount),"AI denoise amount must be within 0..100");
        if local_record_count(&params) > indices::LOCAL_ADJUSTMENT_MAX_RECORDS {
            bail!(
                "at most {} non-zero local adjustment masks are supported",
                indices::LOCAL_ADJUSTMENT_MAX_RECORDS
            );
        }

        let mut slots: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS] =
            [None; MAX_RENDER_SIDECARS];
        let mut source_id = None;
        for (count, (kind, mapping)) in sidecars.into_iter().enumerate() {
            if count >= slots.len() {
                bail!("Halide parameter sidecar capacity exceeded");
            }
            if !kind.is_render_sidecar() {
                bail!("{kind:?} is not a persistent render sidecar");
            }
            kind.validate_capacity(mapping)?;
            if slots[..count]
                .iter()
                .flatten()
                .any(|slot| slot.kind == kind)
            {
                bail!("duplicate {kind:?} sidecar descriptor");
            }
            if source_id.is_some_and(|current| current != mapping.source_id) {
                bail!("Halide parameter sidecars belong to different sources");
            }
            source_id = Some(mapping.source_id);
            slots[count] = Some(HalideSidecarDescriptor { kind, mapping });
        }

        Ok(Self {
            schema_revision: HALIDE_PARAMETER_SCHEMA_REVISION,
            params_revision,
            params,
            crop_affine: None,
            export_hdr:false,
            sidecars: slots,
        })
    }

    pub fn with_crop_source(mut self, width: u32, height: u32) -> Result<Self> {
        let frame = self
            .params
            .crop
            .frame(crate::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?;
        if self.params.crop != crate::crop::CropSettings::default() {
            self.crop_affine = Some(frame.halide_affine());
        }
        Ok(self)
    }

    pub fn with_hdr_export(mut self)->Result<Self> {
        anyhow::ensure!(self.params.hdr_enabled,"HDR export requires HDR enabled");self.export_hdr=true;Ok(self)
    }
    pub fn sidecar_count(&self) -> usize {
        self.sidecars.iter().flatten().count()
    }

    pub fn sidecars(&self) -> impl Iterator<Item = HalideSidecarDescriptor> + '_ {
        self.sidecars.iter().flatten().copied()
    }

    pub fn sidecar_revisions(&self) -> SidecarRevisions {
        let mut revisions = SidecarRevisions::default();
        for sidecar in self.sidecars() {
            let revision = sidecar.mapping.revision;
            match sidecar.kind {
                SidecarKind::Geometry => revisions.geometry = revision,
                SidecarKind::FaceMask => revisions.face_mask = revision,
                SidecarKind::SubjectMask => revisions.subject_mask = revision,
                SidecarKind::BodyMask => revisions.body_mask = revision,
                SidecarKind::LocalTone => revisions.local_tone = revision,
                SidecarKind::LocalCurve => revisions.local_curve = revision,
                SidecarKind::LocalHsl => revisions.local_hsl = revision,
                SidecarKind::CustomMask => revisions.custom_mask = revision,
                SidecarKind::Curve => revisions.curve = revision,
                SidecarKind::ColorEditor => revisions.color_editor = revision,
                SidecarKind::Inpaint => revisions.inpaint = revision,
                _ => unreachable!("non-render sidecar passed validation"),
            }
        }
        revisions
    }

}

mod packing;
use packing::local_record_count;
mod validation;
pub(crate) use validation::validate_finite_params;
#[cfg(test)]
mod tests;
