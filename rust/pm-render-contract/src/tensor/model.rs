use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorModel {
    Scrfd,
    Landmark,
    Pose,
    FaceParser,
    BodyParser,
    Lama,
    RawNindBayer,
}

impl TensorModel {
    /// Registered model extent in width, height order (tensor order remains NCHW).
    pub const fn input_extent(self) -> (u32, u32) {
        match self {
            Self::Scrfd => (640, 640),
            Self::Pose => (192, 256),
            Self::Landmark => (192, 192),
            Self::BodyParser => (768, 1024),
            Self::FaceParser | Self::Lama | Self::RawNindBayer => (512, 512),
        }
    }

    /// Development-only square AOT prototype; never the registered BodyParser input.
    pub const fn aot_input_extent(self) -> (u32, u32) {
        if matches!(self, Self::BodyParser) {
            (512, 512)
        } else {
            self.input_extent()
        }
    }

    pub const fn input_slots(self) -> u16 {
        if matches!(self, Self::Lama) {
            2
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TensorModel::*;
    #[test]
    fn registered_extents_preserve_six_other_models_and_freeze_aot_body_only() {
        for (model, extent) in [
            (Scrfd, (640, 640)),
            (Landmark, (192, 192)),
            (Pose, (192, 256)),
            (FaceParser, (512, 512)),
            (Lama, (512, 512)),
            (RawNindBayer, (512, 512)),
        ] {
            assert_eq!(model.input_extent(), extent);
            assert_eq!(model.aot_input_extent(), extent);
        }
        assert_eq!(BodyParser.input_extent(), (768, 1024));
        assert_eq!(BodyParser.aot_input_extent(), (512, 512));
        assert_eq!(
            serde_json::to_string(&BodyParser).unwrap(),
            "\"body-parser\""
        );
    }
}
