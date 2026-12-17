use super::super::*;
use std::{io::Write, process::Stdio};

#[test]
fn source_skin_mean_matches_native_host_analysis_for_linear_gamma_and_masks() {
    let directory = root().join("ml/qa/wgpu-phase2/skin-tone");
    std::fs::create_dir_all(&directory).unwrap();
    let sdk = root().join("build/toolchain/Halide-21.0.0-x86-64-linux");
    let binary = directory.join("probe_skin_mean");
    assert!(Command::new("c++")
        .args(["-std=c++17", "-O2", "-ffp-contract=off"])
        .arg(root().join("ml/tools/probe_skin_mean.cpp"))
        .arg(format!("-I{}", sdk.join("include").display()))
        .arg(format!("-L{}", sdk.join("lib").display()))
        .arg(format!("-Wl,-rpath,{}", sdk.join("lib").display()))
        .args(["-lHalide", "-ldl", "-lpthread", "-o"])
        .arg(&binary)
        .status()
        .unwrap()
        .success());
    let pixels: Vec<[f32; 4]> = (0..63)
        .map(|i| {
            [
                i as f32 / 62.0,
                (i % 7) as f32 / 6.0,
                (i % 9) as f32 / 8.0,
                0.37,
            ]
        })
        .collect();
    let half: Vec<u8> = pixels
        .iter()
        .flatten()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let mut input = Vec::new();
    let mut expected = Vec::new();
    let mut log = String::new();
    for encoding in 0..3u32 {
        for mode in 0..4 {
            let (mw, mh) = if mode == 3 { (1, 1) } else { (11, 5) };
            let mut mask = Vec::new();
            for i in 0..mw * mh {
                mask.extend(match mode {
                    0 => [255, 0, 0, 0],
                    1 => [0, 0, 255, 0],
                    2 => [
                        (i * 23 % 256) as u8,
                        (i * 17 % 256) as u8,
                        (i * 37 % 256) as u8,
                        0,
                    ],
                    _ => [255, 0, 255, 0],
                });
            }
            let source = || SkinMeanSource {
                extent: [9, 7],
                pixels: match encoding {
                    0 => SkinMeanPixels::LinearF32(&pixels),
                    _ => SkinMeanPixels::EncodedF16 {
                        rgba: &half,
                        encoding: if encoding == 1 {
                            pm_gpu_engine::SourceEncoding::LinearSrgb
                        } else {
                            pm_gpu_engine::SourceEncoding::GammaSrgb
                        },
                    },
                },
            };
            let measured = measure_skin_mean(
                source(),
                Some(SkinMeanMask {
                    extent: [mw, mh],
                    rgba: &mask,
                    active_face: ActiveFace::Index(2),
                }),
            )
            .unwrap()
            .unwrap();
            assert_eq!(measured.active_face, ActiveFace::Index(2));
            assert_eq!(
                measured.used_legacy_fallback,
                measured.eligible_samples < 16
            );
            if mode == 3 {
                assert_eq!(measured.eligible_samples, 0);
                assert_eq!(measured.statistics.mean_luma(), 160.0);
            }
            assert!(measure_skin_mean(source(), None).unwrap().is_none());
            expected.push(measured.statistics.mean_luma());
            for v in [9, 7, mw, mh, encoding] {
                input.extend_from_slice(&v.to_le_bytes());
            }
            if encoding == 0 {
                for value in pixels.iter().flatten() {
                    input.extend_from_slice(&value.to_le_bytes());
                }
            } else {
                input.extend_from_slice(&half);
            }
            input.extend_from_slice(&mask);
        }
    }
    let mut child = Command::new(binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&input).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let native: Vec<f32> = text.lines().map(|v| v.parse().unwrap()).collect();
    assert_eq!(native.len(), expected.len());
    for (index, (a, b)) in expected.iter().zip(&native).enumerate() {
        log.push_str(&format!("{index}: Rust={a} native={b}\n"));
        assert_eq!(a, b, "native source mean case {index}");
    }
    std::fs::write(directory.join("source-mean-results.txt"), log).unwrap();
    assert!(measure_skin_mean(
        SkinMeanSource {
            extent: [513, 1],
            pixels: SkinMeanPixels::LinearF32(&pixels)
        },
        None
    )
    .is_err());
}
