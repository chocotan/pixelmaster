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
    pub fn relative_model_path(self) -> &'static str {
        match self {
            Self::Textured => "exports/retouch/textured.onnx",
            Self::NeutralGray => "exports/retouch/neutral_gray.onnx",
            Self::Blemish => "exports/retouch/blemish.onnx",
            Self::BlemishMultiHead => "exports/retouch/blemish_multihead.onnx",
            Self::FaceSkinUnify => "exports/retouch/face_skin_unify.onnx",
            Self::EyeHxs => "exports/retouch/eye_hxs.onnx",
            Self::BodyNeutralGray => "exports/retouch/body_neutral_gray.onnx",
            Self::BodyHLSmooth => "exports/retouch/body_hlsmooth.onnx",
            Self::Flw => "exports/retouch/flw.onnx",
            Self::BodyBlemish => "exports/retouch/body_blemish.onnx",
            Self::BodyBlemishDeep => "exports/retouch/body_blemish_deep.onnx",
            Self::Quzhi => "exports/retouch/quzhi.onnx",
            Self::Ttw => "exports/retouch/ttw.onnx",
            Self::Yzw => "exports/retouch/yzw.onnx",
            Self::Hyq => "exports/retouch/hyq.onnx",
            Self::Qyd => "exports/retouch/qyd.onnx",
            Self::Qwc => "exports/retouch/qwc.onnx",
            Self::Cw => "exports/retouch/cw.onnx",
            Self::Mow => "exports/retouch/mow.onnx",
            Self::Czw => "exports/retouch/czw.onnx",
            Self::Qhq => "exports/retouch/qhq.onnx",
            Self::Qhz => "exports/retouch/qhz.onnx",
            Self::Jw => "exports/retouch/jw.onnx",
            Self::Sxb => "exports/retouch/sxb.onnx",
            Self::Furu => "exports/retouch/furu.onnx",
            Self::Wg => "exports/retouch/wg.onnx",
            Self::Lk => "exports/retouch/lk.onnx",
            Self::Ycxc => "exports/retouch/ycxc.onnx",
            Self::Ycby => "exports/retouch/ycby.onnx",
            Self::Qsf => "exports/retouch/qsf.onnx",
            Self::HairSmooth => "exports/retouch/hair_smooth.onnx",
            Self::HairGloss => "exports/retouch/hair_gloss.onnx",
            Self::HairGray => "exports/retouch/hair_gray.onnx",
            Self::HairPart => "exports/retouch/hair_part.onnx",
            Self::HairStrand => "exports/retouch/hair_strand.onnx",
            Self::HairColPos => "exports/retouch/hair_col_pos.onnx",
            Self::HairColNeg => "exports/retouch/hair_col_neg.onnx",
            Self::ClothesDetail => "exports/retouch/clothes_detail.onnx",
            Self::ClothesCoarse => "exports/retouch/clothes_coarse.onnx",
            Self::Qyg => "exports/retouch/qyg.onnx",
            Self::HandVeins => "exports/retouch/hand_veins.onnx",
            Self::HandNeutral => "exports/retouch/hand_neutral.onnx",
            Self::Bbw => "exports/retouch/bbw.onnx",
            Self::Ljw => "exports/retouch/ljw.onnx",
            Self::Zzw => "exports/retouch/zzw.onnx",
            Self::Yjfg => "exports/retouch/yjfg.onnx",
            Self::Sypt => "exports/retouch/sypt.onnx",
            Self::EyeWhiten => "exports/retouch/eye_whiten.onnx",
            Self::BodySkinUnify => "exports/retouch/body_skin_unify.onnx",
            Self::FootVeins => "exports/retouch/foot_veins.onnx",
            Self::StretchMarks => "exports/retouch/stretch_marks.onnx",
            Self::ToothRepair => "exports/retouch/tooth_repair.onnx",
            Self::EyelidGen => "exports/retouch/eyelid_gen.onnx",
            Self::MakeupRemoval => "exports/retouch/makeup_removal.onnx",
            Self::ClavicleEnhance => "exports/retouch/clavicle_enhance.onnx",
            Self::Plump => "exports/retouch/plump.onnx",
            Self::JawlineEnhance => "exports/retouch/jawline_enhance.onnx",
            Self::TattooRemove => "exports/retouch/tattoo_remove.onnx",
        }
    }
}

pub(super) fn verify_artifacts(paths: &RetouchPaths, preset: RetouchPreset) -> Result<()> {
    let report: Value = serde_json::from_reader(
        File::open(&paths.report).with_context(|| format!("open export report {}", paths.report.display()))?,
    )?;
    let schema_ver = report["schema_version"].as_u64().unwrap_or(0);
    let accepts_v3_v4 = preset.is_batch_masked_v3()
        || matches!(
            preset,
            RetouchPreset::EyeHxs
                | RetouchPreset::EyeWhiten
                | RetouchPreset::BodyNeutralGray
                | RetouchPreset::BodyHLSmooth
                | RetouchPreset::Flw
        );
    if accepts_v3_v4 && (schema_ver == 3 || schema_ver == 4) {
        ensure!(
            report["status"] == "passed" && report["feature"] == preset.key(),
            "retouch v{schema_ver} export status/feature mismatch for {}",
            preset.key()
        );
        let expected_sha = report["onnx_sha256"]
            .as_str()
            .context("retouch export report missing onnx_sha256")?;
        let actual_sha = file_sha(&paths.model)?;
        ensure!(
            actual_sha == expected_sha,
            "retouch model SHA-256 mismatch for {}",
            preset.key()
        );
        if let Some(expected_bytes) = report["onnx_bytes"].as_u64() {
            ensure!(
                paths.model.metadata()?.len() == expected_bytes,
                "retouch model byte size mismatch for {}",
                preset.key()
            );
        }
        if schema_ver == 3 {
            ensure!(
                report["tensor_contract"]["spatial_multiple"] == 16,
                "batch masked retouch spatial_multiple mismatch for {}",
                preset.key()
            );
        } else {
            let native_sz = report["native_size"].as_u64().unwrap_or(0);
            ensure!(
                native_sz > 0 && native_sz % 16 == 0,
                "retouch v4 native_size contract mismatch for {}",
                preset.key()
            );
        }
        return Ok(());
    }
    let identity = preset.identity();
    verify_model(&paths.model, preset)?;
    // Fixed complete bytes bind all split, source, checkpoint and tensor records;
    // no caller-supplied report or alternate reference can expand this allowlist.
    ensure!(file_sha(&paths.report)? == identity.report_sha256, "fixed retouch export sidecar SHA-256 mismatch");
    ensure!(report["status"] == "passed" && report["onnx_sha256"] == identity.model_sha256,
            "retouch export status/model mismatch");
    ensure!(report["contract_sha256"] == identity.split_sha256, "retouch frozen split mismatch");
    let masked = preset.input_channels() == 4;
    let contract = if masked { &report["contract"] } else { &report["split_contract"] };
    ensure!(contract["schema_version"] == 1 && contract["preset"] == preset.key(), "retouch split schema/preset mismatch");
    if masked {
        let architecture = match preset {
            RetouchPreset::BodyNeutralGray => "MaskedBodyUNet-RGBMask4-RGB3-v1",
            RetouchPreset::BodyHLSmooth => "MaskedHLSmoothUNet-RGBMask4-RGB3-v1",
            RetouchPreset::Flw => "MaskedFaceUNet-RGBMask4-RGB3-v1",
            _ => unreachable!(),
        };
        ensure!(report["schema_version"] == 3 && report["feature"] == preset.key()
                && report["architecture"] == architecture && contract["architecture"] == architecture,
                "masked retouch schema/architecture/feature mismatch");
        ensure!(contract["input_channels"] == 4 && contract["output_channels"] == 3
                && contract["degree_endpoint"] == 100 && report["tensor_contract"]["spatial_multiple"] == 16,
                "masked retouch tensor/degree mismatch");
    } else {
        ensure!(report["schema_version"] == 1 && report["preset"] == preset.key()
                && report["onnx_bytes"] == preset.model_bytes(), "RGB retouch schema/size/preset mismatch");
        ensure!(report["tensor_contract"]["input"] == "float32 NCHW RGB [0,1]"
                && report["tensor_contract"]["output"] == "raw LightUNet.forward, unclamped"
                && report["tensor_contract"]["recommended_spatial_multiple"] == 16,
                "RGB retouch tensor contract mismatch");
    }
    Ok(())
}
