use super::*;

pub(super) fn identity(preset: RetouchPreset) -> RetouchIdentity {
    let (id, model_sha256, report_sha256, reference_manifest_sha256, reference_signature, split_sha256, degree_field) = match preset {
        RetouchPreset::FaceSkinUnify => (
            "pm-local-research-face-skin-unify-strength100-ffhq10k-v7",
            "9ab06e4b1bedad09cd61a29454ea5fa47d3ec71d3d30e75024301619249734f3",
            "681a374dfc1c84cdc0d675c67330f1ad9c2397f200e0b9506afd9d204e76636f",
            "ceac9e915d2737d422ffb71385dda6a80c9b04a929b43f7054a667a435ae4fe0",
            "953525befc08a50e4c70502fef0a16f5068e018f19d566642540ff38ac8827ea",
            "a6886bcdeb14f94ba829a2e2984fa0c0769da2d5b07a12c054ac95cd21773973",
            "face_skin_unify"),
        RetouchPreset::EyeHxs => (
            "pm-local-research-eye-hxs-strength100-ffhq3k-v8",
            "acfef3b3369e1afcb2c4128911618945e6a34f721d06ead5f356e1f79e368d74",
            "ad9e2eab78b43e9567d2de54798f01c023f5289e0db6f03e614a65e332953253",
            "8ba5cabe2f270cb83b7476e606f0079e1c6f268d4526fe7d67dd39eb9f35e579",
            "4bc8c179d11b6868d6fac1c531cd4fa0d0ae79a607db47252f1b718d0c840fe6",
            "f2fd393bf53e19806a5102c31df7e8ef3aa613bec3784e67a033f9786472d886",
            "eye_hxs"),
        RetouchPreset::BodyNeutralGray => (
            "pm-local-research-body-neutral-gray-strength100-rgbmask4-v10",
            "ce0e4b09108ca44aa239f5bcfde3f0cb77a0eb06e66ece214d5097ab11759790",
            "8112b1e4faaf7b175e6639e408bdc317a1bfd56c5d4a4bdfd5629da836e89eb7",
            "75efc34e717dbd49149681eb648349934269b9fccb6cb6548e6b4e61a0d25091",
            "299204b7b66f44f1b74060810aacb216c917130c794b0bd0394beebcf313eabf",
            "1b86bb65a098aaa5c1d79697942b4863e9ffbbe506878225daff9a9cb2b409ca",
            "neutral_gray"),
        RetouchPreset::BodyHLSmooth => (
            "pm-local-research-body-hlsmooth-strength100-mask4-v13",
            "059f7977f9162338025a905adb28a6c5f3cca03b941c0f756b3ecdb03563d9e6",
            "f4d305979085b39b7ad5a8a0fc4f0f2385c60e2c959a5d51e532529878ea85af",
            "5f942bce0feee47486c1991a1e0233f9bf3c5c1d5325715d1d6833bfe3c74322",
            "3c09c67f3466405470217c261c30e81236df8e4e6c32cfba59a7a4960009796c",
            "8d4240960f5ca560a32bd112aa10630ceeb9ec1909f75cbda195f5e6cb166985",
            "body_hlsmooth"),
        RetouchPreset::Flw => (
            "pm-local-research-flw-strength100-head-roi-mask4-v12",
            "7fd8e339320b2e4a353babd2f44e3dd307977073a16bd36127ed4fa94d622623",
            "ed66b348b7800491905a3600790ac1e279624c40f68d90aa4a379f727560a8f9",
            "77398094316a3b46e13a410b79b8b578b101134c3ea96dac3501b5cdbc261e53",
            "ca34233a2becdaba877efdc520f393e25007c61b079cf08401f03373e0a9c2f7",
            "8bfc91ccac2bd589a8a41ecae7cbb91baaecaa81f2bf2aedea34d99f58e11bc9",
            "flw"),
        RetouchPreset::EyeWhiten => (
            "pm-eye-whiten-v2-rgb3",
            "",
            "",
            "",
            "",
            "",
            "eye_whiten"),
        other if other.is_batch_masked_v3() => (
            "pm-beauty-batch-v1-rgbmask4",
            "",
            "",
            "",
            "",
            "",
            other.key()),
        _ => unreachable!("base identities remain in retouch_endpoint"),
    };
    RetouchIdentity { id, model_sha256, report_sha256, reference_manifest_sha256, reference_signature, split_sha256, degree_field }
}

/// Paths are relative to the `ml/` training/export root.
impl RetouchPreset {
    pub fn relative_model_path(self) -> String {
        format!("exports/retouch/{}.onnx", self.key())
    }
}
