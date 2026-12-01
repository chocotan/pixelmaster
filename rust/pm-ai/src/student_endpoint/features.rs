use super::*;

pub(super) fn identity(preset: StudentPreset) -> StudentIdentity {
    let (id, model_sha256, report_sha256, teacher_manifest_sha256, teacher_signature, split_sha256, degree_field) = match preset {
        StudentPreset::FaceSkinUnify => (
            "pm-local-research-face-skin-unify-strength100-ffhq10k-v7",
            "9ab06e4b1bedad09cd61a29454ea5fa47d3ec71d3d30e75024301619249734f3",
            "2e894347fffeda4ddc9fecbc86384b5586cb8aaaeb32ac673c04340d32dc7fe0",
            "ceac9e915d2737d422ffb71385dda6a80c9b04a929b43f7054a667a435ae4fe0",
            "953525befc08a50e4c70502fef0a16f5068e018f19d566642540ff38ac8827ea",
            "a6886bcdeb14f94ba829a2e2984fa0c0769da2d5b07a12c054ac95cd21773973",
            "face_skin_unify"),
        StudentPreset::EyeHxs => (
            "pm-local-research-eye-hxs-strength100-ffhq3k-v8",
            "acfef3b3369e1afcb2c4128911618945e6a34f721d06ead5f356e1f79e368d74",
            "ad9e2eab78b43e9567d2de54798f01c023f5289e0db6f03e614a65e332953253",
            "8ba5cabe2f270cb83b7476e606f0079e1c6f268d4526fe7d67dd39eb9f35e579",
            "4bc8c179d11b6868d6fac1c531cd4fa0d0ae79a607db47252f1b718d0c840fe6",
            "f2fd393bf53e19806a5102c31df7e8ef3aa613bec3784e67a033f9786472d886",
            "eye_hxs"),
        StudentPreset::BodyNeutralGray => (
            "pm-local-research-body-neutral-gray-strength100-rgbmask4-v10",
            "ce0e4b09108ca44aa239f5bcfde3f0cb77a0eb06e66ece214d5097ab11759790",
            "8112b1e4faaf7b175e6639e408bdc317a1bfd56c5d4a4bdfd5629da836e89eb7",
            "75efc34e717dbd49149681eb648349934269b9fccb6cb6548e6b4e61a0d25091",
            "299204b7b66f44f1b74060810aacb216c917130c794b0bd0394beebcf313eabf",
            "1b86bb65a098aaa5c1d79697942b4863e9ffbbe506878225daff9a9cb2b409ca",
            "neutral_gray"),
        StudentPreset::BodyHLSmooth => (
            "pm-local-research-body-hlsmooth-strength100-mask4-v13",
            "059f7977f9162338025a905adb28a6c5f3cca03b941c0f756b3ecdb03563d9e6",
            "f4d305979085b39b7ad5a8a0fc4f0f2385c60e2c959a5d51e532529878ea85af",
            "5f942bce0feee47486c1991a1e0233f9bf3c5c1d5325715d1d6833bfe3c74322",
            "3c09c67f3466405470217c261c30e81236df8e4e6c32cfba59a7a4960009796c",
            "8d4240960f5ca560a32bd112aa10630ceeb9ec1909f75cbda195f5e6cb166985",
            "body_hlsmooth"),
        StudentPreset::Flw => (
            "pm-local-research-flw-strength100-head-roi-mask4-v12",
            "7fd8e339320b2e4a353babd2f44e3dd307977073a16bd36127ed4fa94d622623",
            "ed66b348b7800491905a3600790ac1e279624c40f68d90aa4a379f727560a8f9",
            "77398094316a3b46e13a410b79b8b578b101134c3ea96dac3501b5cdbc261e53",
            "ca34233a2becdaba877efdc520f393e25007c61b079cf08401f03373e0a9c2f7",
            "8bfc91ccac2bd589a8a41ecae7cbb91baaecaa81f2bf2aedea34d99f58e11bc9",
            "flw"),
        _ => unreachable!("legacy identities remain in student_endpoint"),
    };
    StudentIdentity { id, model_sha256, report_sha256, teacher_manifest_sha256, teacher_signature, split_sha256, degree_field }
}

/// Paths are relative to the pixelmaster2 training/export root, not to exports/.
impl StudentPreset {
    pub fn relative_model_path(self) -> &'static str {
        match self {
            Self::Textured => "exports/textured-v4-strength100-10k-5090.onnx",
            Self::NeutralGray => "exports/neutral_gray-v4-strength100-10k-5090.onnx",
            Self::Blemish => "exports/blemish-v6-strength100-effectcrop128-3080.onnx",
            Self::FaceSkinUnify => "exports/face-skin-unify-v7-strength100-ffhq10k.onnx",
            Self::EyeHxs => "exports/eye-hxs-v8-strength100-ffhq3k.onnx",
            Self::BodyNeutralGray => "runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx",
            Self::BodyHLSmooth => "runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx",
            Self::Flw => "runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx",
        }
    }
}

pub(super) fn verify_artifacts(paths: &StudentPaths, preset: StudentPreset) -> Result<()> {
    let identity = preset.identity();
    verify_model(&paths.model, preset)?;
    // Fixed complete bytes bind all split, source, checkpoint and tensor records;
    // no caller-supplied report or alternate teacher can expand this allowlist.
    ensure!(file_sha(&paths.report)? == identity.report_sha256, "fixed student export sidecar SHA-256 mismatch");
    let report: Value = serde_json::from_reader(File::open(&paths.report)?)?;
    ensure!(report["status"] == "passed" && report["onnx_sha256"] == identity.model_sha256,
            "student export status/model mismatch");
    ensure!(report["contract_sha256"] == identity.split_sha256, "student frozen split mismatch");
    let masked = preset.input_channels() == 4;
    let contract = if masked { &report["contract"] } else { &report["split_contract"] };
    ensure!(contract["schema_version"] == 1 && contract["preset"] == preset.key(), "student split schema/preset mismatch");
    if masked {
        let architecture = match preset {
            StudentPreset::BodyNeutralGray => "MaskedBodyUNet-RGBMask4-RGB3-v1",
            StudentPreset::BodyHLSmooth => "MaskedHLSmoothUNet-RGBMask4-RGB3-v1",
            StudentPreset::Flw => "MaskedFaceUNet-RGBMask4-RGB3-v1",
            _ => unreachable!(),
        };
        ensure!(report["schema_version"] == 3 && report["feature"] == preset.key()
                && report["architecture"] == architecture && contract["architecture"] == architecture,
                "masked student schema/architecture/feature mismatch");
        ensure!(contract["input_channels"] == 4 && contract["output_channels"] == 3
                && contract["degree_endpoint"] == 100 && report["tensor_contract"]["spatial_multiple"] == 16,
                "masked student tensor/degree mismatch");
    } else {
        ensure!(report["schema_version"] == 1 && report["preset"] == preset.key()
                && report["onnx_bytes"] == preset.model_bytes(), "RGB student schema/size/preset mismatch");
        ensure!(report["tensor_contract"]["input"] == "float32 NCHW RGB [0,1]"
                && report["tensor_contract"]["output"] == "raw LightUNet.forward, unclamped"
                && report["tensor_contract"]["recommended_spatial_multiple"] == 16,
                "RGB student tensor contract mismatch");
    }
    let signature = if masked { &contract["teacher_signature"] } else { &report["teacher_signature"] };
    ensure!(signature == identity.teacher_signature, "student export teacher signature mismatch");
    let teacher = &contract["teacher"];
    ensure!(teacher["sha256"] == identity.teacher_manifest_sha256, "student teacher identity mismatch");
    let manifest_path = match &paths.teacher_manifest {
        Some(path) => path.clone(),
        None => PathBuf::from(teacher["manifest"].as_str().context("teacher manifest path missing")?),
    };
    ensure!(file_sha(&manifest_path)? == identity.teacher_manifest_sha256, "student teacher manifest SHA-256 mismatch");
    let manifest: Value = serde_json::from_reader(File::open(&manifest_path)?)?;
    let entry = &manifest["teachers"][preset.key()];
    let payload = &entry["contract"];
    ensure!(manifest["schema"] == 2 && payload["schema"] == 2 && payload["preset"] == preset.key()
            && entry["signature"] == identity.teacher_signature, "teacher preset/schema/signature mismatch");
    let params = &payload["params"];
    ensure!(params[identity.degree_field].as_f64() == Some(100.0), "teacher is not degree100");
    ensure!(payload["size"] == if preset == StudentPreset::EyeHxs { 256 } else { 512 }, "teacher size mismatch");
    for field in EFFECT_FIELDS.iter().copied().filter(|&f| f != identity.degree_field) {
        ensure!(params.get(field).map_or(true, |v| v.as_f64() == Some(0.0)), "teacher has another enabled effect: {field}");
    }
    if preset == StudentPreset::BodyHLSmooth {
        ensure!(params == &serde_json::json!({"degree":100,"body_hlsmooth":100,"high_ui":30,"low_ui":40}),
                "HLSmooth requires fixed512 high30 low40 degree100");
    }
    if preset == StudentPreset::Flw {
        ensure!(contract["roi_adaptername"] == "face_skin_bbox_head_context1p4_resize512"
                && payload["roi_adaptername"] == contract["roi_adaptername"], "FLW requires the head-local ROI contract");
    }
    Ok(())
}
