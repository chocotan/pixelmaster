//! Display-domain portrait controls. All public amounts use the SDK's -100..100 units.
pub use super::skin::ActiveFace;
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use pm_render_contract::eye_highlight::EYE_HIGHLIGHT_MAX_EYES;
use pm_render_contract::semantics::LocalToneSemantic;

#[derive(Clone, Copy, Debug, Default)]
pub struct MakeupParams {
    pub eyelight: pm_render_contract::eye_material::EyeMaterialParams,
    pub teeth_white: f32,
    pub teeth_desaturation: f32,
    pub teeth_brightness: f32,
    pub eye_bright: f32,
    pub eye_white: f32,
    pub eye_highlight: f32,
    pub eye_pupil: f32,
    pub eye_red: f32,
    pub silkworm: f32,
    pub stereo_highlight: f32,
    pub stereo_shadow: f32,
    pub brow_enhance: f32,
    pub eye_enhance: f32,
    pub eye_saturation: f32,
    pub eye_luma: f32,
    pub eye_stereo: f32,
    pub lip_enhance: f32,
    pub lip_saturation: f32,
    pub lip_luma: f32,
    pub lip_stereo: f32,
    pub active_face: ActiveFace,
}
impl MakeupParams {
    pub fn values(&self) -> [f32; 20] {
        [
            self.teeth_white,
            self.teeth_desaturation,
            self.teeth_brightness,
            self.eye_bright,
            self.eye_white,
            self.eye_highlight,
            self.eye_pupil,
            self.eye_red,
            self.silkworm,
            self.stereo_highlight,
            self.stereo_shadow,
            self.brow_enhance,
            self.eye_enhance,
            self.eye_saturation,
            self.eye_luma,
            self.eye_stereo,
            self.lip_enhance,
            self.lip_saturation,
            self.lip_luma,
            self.lip_stereo,
        ]
    }
    pub fn validate(&self) -> Result<()> {
        self.eyelight.validate().map_err(anyhow::Error::msg)?;
        ensure!(
            !matches!(self.active_face, ActiveFace::Index(i) if i >= LocalToneSemantic::PERSON_SLOTS as u32),
            "S6 activeFace index outside person slot range"
        );
        for (i, v) in self.values().into_iter().enumerate() {
            let min = if matches!(i, 11..=14 | 16..=18) {
                -100.
            } else {
                0.
            };
            ensure!(
                v.is_finite() && (min..=100.).contains(&v),
                "S6 control {i} outside {min}..100"
            );
        }
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        let v = self.values();
        !(self.eyelight.active() || self.teeth_white > 0. && (self.teeth_desaturation > 0. || self.teeth_brightness > 0.)
            || self.eye_bright > 0.
            || self.eye_red > 0.
            || v[8..].iter().any(|x| x.abs() > 0.))
    }
    /// The two sclera sampling rings are defined on the full output, including
    /// when an SDR region is rendered as a separate graph.
    pub(crate) fn eye_red_radius(&self, canvas: [u32; 2]) -> u32 {
        if self.eye_red <= 0. {
            return 0;
        }
        (canvas[0].min(canvas[1]) as f32 / 240.).round_ties_even().clamp(2., 12.) as u32
    }
    pub fn needs_semantics(&self) -> bool {
        // A landmark-only iris mesh can render without parsing. Passive eye-bright
        // and tooth-whitening defaults inherit their parent's activation.
        !(Self {
            eyelight: Default::default(),
            ..*self
        }).is_identity()
    }
    pub fn needs_contour(&self) -> bool {
        self.stereo_highlight > 0.1
            || self.stereo_shadow > 0.1
            || self.eye_stereo > 0.1
            || self.eye_enhance != 0.
            || self.eye_saturation != 0.
            || self.eye_luma != 0.
    }
    // The lip LUT cell gate is on normalized degree, before opacity and masks.
    pub(crate) fn lip_degrees(&self) -> [f32; 3] {
        [self.lip_enhance, self.lip_saturation, self.lip_luma].map(|v| {
            let degree = v / 100.;
            if degree.abs() < 0.01 { 0. } else { degree }
        })
    }
    // Include the per-mesh controls in the graph and tile key, independent of the uniform ABI.
    pub(crate) fn control_bytes(&self) -> Vec<u8> {
        let mut bytes = bytemuck::bytes_of(&self.pack()).to_vec();
        let e = self.eyelight;
        if e.active() {
            bytes.extend_from_slice(bytemuck::cast_slice(&[e.amount, e.gains[0], e.gains[1], e.rotation, e.offset[0], e.offset[1]]));
        }
        bytes
    }
    pub(crate) fn pack(&self) -> MakeupUniform {
        let mut p = MakeupUniform::zeroed();
        p.teeth = [
            self.teeth_white,
            self.teeth_desaturation,
            self.teeth_brightness,
            0.,
        ]
        .map(|v| v / 100.);
        p.eyes = [
            self.eye_bright,
            self.eye_white,
            self.eye_highlight,
            self.eye_pupil,
        ]
        .map(|v| v / 100.);
        p.face = [
            self.eye_red,
            self.silkworm,
            self.stereo_highlight,
            self.stereo_shadow,
        ]
        .map(|v| v / 100.);
        p.eye = [
            self.brow_enhance,
            self.eye_enhance,
            self.eye_saturation,
            self.eye_luma,
        ]
        .map(|v| v / 100.);
        let [master, saturation, luma] = self.lip_degrees();
        p.lip = [master, saturation, luma, self.lip_stereo / 100.];
        if self.eyelight.active() {
            p.eye_hl[2] = self.eyelight.preset;
            p.eye_hl[3] = u32::from(self.eyelight.mirror);
        }
        p.flags[0] = self.eye_stereo.to_bits();
        p
    }
}
/// GPU uniform buffer matching `Params` in `s6_common.wgsl` (16-byte aligned rows).
///
/// Exact `flags` (`vec4u`) ABI layout:
/// - `flags[0]` (`x`): `eye_stereo.to_bits()` (`f32` bitcast read in `s6_cosmetics.wgsl`).
/// - `flags[1]` (`y`): output domain (`0` = `LegacyLinear`, `1` = `NativeDisplaySrgb`).
/// - `flags[2..4]` (`zw`): low/high words of `MakeupSlotMask`; zero enables all slots.
///
/// `eye_hl[0]` is the number of valid per-eye catchlight ROIs; `eye_rects[i]` is the
/// source-normalized `[x0, y0, x1, y1]` of ROI `i` (`eye_bright` catchlight bank).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MakeupUniform {
    pub teeth: [f32; 4],
    pub eyes: [f32; 4],
    pub face: [f32; 4],
    pub eye: [f32; 4],
    pub lip: [f32; 4],
    pub face_mask: [u32; 4],
    pub semantic_mask: [u32; 4],
    pub flags: [u32; 4],
    pub pose: [[f32; 4]; LocalToneSemantic::PERSON_SLOTS * 2],
    pub lut_offsets: [[u32; 4]; 3],
    /// Highlight ROI count, active iris count, preset, mirror.
    pub eye_hl: [u32; 4],
    pub eye_rects: [[f32; 4]; EYE_HIGHLIGHT_MAX_EYES],
    pub eye_owners: [[u32; 4]; EYE_HIGHLIGHT_MAX_EYES.div_ceil(4)],
}
const _: () = assert!(std::mem::size_of::<MakeupUniform>() == 3792);
