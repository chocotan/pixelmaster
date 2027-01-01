//! Runtime ABI selection and validation. Some presets accept either a native
//! strip or the masked endpoint. Resolve the concrete input from the loaded graph.
use super::{glasses, hyq, qyd, teeth, RetouchEndpointModel, RetouchPreset};
use anyhow::{ensure, Result};
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};

const TEXTURED_INPUT: &str = "3597708705";
const TEXTURED_OUTPUT: &str = "2294125226";

#[derive(Clone, Copy)]
pub(super) enum SessionContract {
    Endpoint,
    TexturedAligned142,
    HyqEye,
    QydDualHead,
    WocanSeg,
    Teeth,
    Glasses,
    GlassesGate,
}

impl SessionContract {
    /// Keep the dedicated glasses classifier even when it shares a preset
    /// with the eye-band repair graph.
    pub(super) fn for_preset(self, preset: RetouchPreset) -> Self {
        match preset {
            RetouchPreset::EyeBag => Self::QydDualHead,
            RetouchPreset::EyeAegyosalSeg => Self::WocanSeg,
            RetouchPreset::GlassesGlare if !matches!(self, Self::GlassesGate) => Self::Glasses,
            preset if preset.supports_teeth_strip() => Self::Teeth,
            _ => self,
        }
    }

    pub(super) fn validate(self, session: &Session) -> Result<()> {
        match self {
            Self::HyqEye => return hyq::validate_session(session),
            Self::QydDualHead => return qyd::validate_session(session, false),
            Self::WocanSeg => return qyd::validate_session(session, true),
            Self::Teeth => return teeth::validate_session(session),
            Self::Glasses => return glasses::validate_session(session),
            Self::GlassesGate => return glasses::validate_gate(session),
            _ => {}
        }
        let in_count = session.inputs().len();
        let out_count = session.outputs().len();
        let valid_single_in = in_count == 1
            && (out_count == 1
                || (matches!(self, Self::Endpoint)
                    && ((out_count == 2
                        && session.outputs().iter().any(|o| o.name() == "alpha")
                        && session.outputs().iter().any(|o| o.name() == "pred_rgb"))
                        || (out_count == 3
                            && session.outputs().iter().any(|o| o.name() == "alpha_raw")
                            && session.outputs().iter().any(|o| o.name() == "B")
                            && session.outputs().iter().any(|o| o.name() == "A")))));
        let valid_ref_affine = matches!(self, Self::Endpoint)
            && in_count == 4
            && out_count == 2
            && session.inputs().iter().any(|i| i.name() == "body_rgb")
            && session.inputs().iter().any(|i| i.name() == "body_mask")
            && session.inputs().iter().any(|i| i.name() == "ref_rgb")
            && session.inputs().iter().any(|i| i.name() == "ref_mask")
            && session.outputs().iter().any(|o| o.name() == "affine9")
            && session.outputs().iter().any(|o| o.name() == "alpha_raw");
        ensure!(
            valid_single_in || valid_ref_affine,
            "retouch session contract mismatch: unsupported signature ({} inputs, {} outputs)",
            in_count,
            out_count
        );
        if let Self::TexturedAligned142 = self {
            let input = &session.inputs()[0];
            let output = &session.outputs()[0];
            ensure!(
                input.name() == TEXTURED_INPUT,
                "Textured input name mismatch"
            );
            ensure!(
                output.name() == TEXTURED_OUTPUT,
                "Textured output name mismatch"
            );
            let expected = [1i64, 4, 384, 320];
            let check = |outlet: &ort::value::Outlet, label: &str| -> Result<()> {
                ensure!(
                    matches!(outlet.dtype(), ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32
                            && shape.iter().copied().eq(expected)),
                    "Textured {label} must be fixed-shape FP32 [1,4,384,320]"
                );
                Ok(())
            };
            check(input, "input")?;
            check(output, "output")?;
        }
        Ok(())
    }
}

impl RetouchEndpointModel {
    /// True stage input shape aligned to `StageSpec::RoiPatch.edge` or single-tile contract
    /// (never speculatively runs a 2048px dummy tensor at startup).
    pub fn canonical_prewarm_shape(&self) -> (usize, usize) {
        if self.native_glasses_input().is_some() {
            return (384, 768);
        }
        Self::canonical_shape(self.preset)
    }

    pub fn canonical_shape(preset: RetouchPreset) -> (usize, usize) {
        preset.canonical_shape()
    }

    pub(super) fn native_rgb_input(&self) -> Option<&'static str> {
        self.native_teeth_input()
            .or_else(|| self.native_glasses_input())
    }

    pub(super) fn runtime_input_channels(&self) -> usize {
        if self.native_rgb_input().is_some() {
            3
        } else {
            self.preset.input_channels()
        }
    }

    pub(super) fn runtime_input_name(&self) -> &'static str {
        if let Some(name) = self.native_rgb_input() {
            return name;
        }
        if self.preset == RetouchPreset::FaceTexturedSmooth {
            TEXTURED_INPUT
        } else if self.preset == RetouchPreset::EyeBag {
            "t39"
        } else if self.preset == RetouchPreset::EyeAegyosalSeg {
            "t126"
        } else if self.preset.input_channels() == 4 {
            "rgb_mask"
        } else {
            "input"
        }
    }
}
