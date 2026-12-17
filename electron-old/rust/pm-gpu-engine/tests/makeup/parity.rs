#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use super::{
    fixtures::*,
    gpu::{self, Rendered},
};
use crate::*;
use pm_gpu_engine::{lut_registry::LutRegistry, texture_pool::TexturePool, GpuContext};
use std::path::Path;
fn floats(path: &Path) -> Vec<[f32; 4]> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(16)
        .map(|px| {
            std::array::from_fn(|c| f32::from_le_bytes(px[4 * c..4 * c + 4].try_into().unwrap()))
        })
        .collect()
}
fn linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
fn maximum(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
        .fold(0., f32::max)
}
#[test]
fn native_one_byte_linear_error_bound_is_derived_from_srgb() {
    // D is increasing/convex, hence max_k D((k+1)/255)-D(k/255) is at k=254.
    let exact = linear(1.) - linear(254. / 255.);
    let derivative_bound = (2.4 / 1.055) / 255.;
    assert!((exact - 0.008897902886).abs() < 1e-10);
    assert!(exact <= derivative_bound);
    for k in 0..255 {
        assert!(linear((k + 1) as f64 / 255.) - linear(k as f64 / 255.) <= exact + 1e-14);
    }
}
fn sheet(dir: &Path, i: usize, c: &Case, actual: &[[f32; 4]], expected: &[[f32; 4]]) {
    let mut out = format!("P6\n{} {}\n255\n", W * 4, H).into_bytes();
    for y in 0..H as usize {
        let range = y * W as usize..(y + 1) * W as usize;
        for pixels in [&c.pixels, expected, actual] {
            for rgb in &pixels[range.clone()] {
                out.extend(rgb[..3].iter().map(|v| gpu::byte(*v)));
            }
        }
        for (a, b) in actual[range.clone()].iter().zip(&expected[range]) {
            out.extend((0..3).map(|ch| {
                gpu::byte(a[ch])
                    .abs_diff(gpu::byte(b[ch]))
                    .saturating_mul(6)
            }));
        }
    }
    std::fs::write(dir.join(format!("case-{i}.ppm")), out).unwrap();
}
fn assess(dir: &Path, i: usize, c: &Case, actual: &Rendered) -> (String, bool) {
    let expected = floats(&dir.join(reference_fixture::name(&format!("case-{i}-reference.f32"))));
    let injected = floats(&dir.join(reference_fixture::name(&format!("case-{i}-reference-injected.f32"))));
    let mut max_delta = 0u8;
    let mut squares = 0.;
    for (a, b) in actual.pixels.iter().zip(&expected) {
        assert_eq!(a[3], b[3], "{} alpha", c.name);
        for ch in 0..3 {
            assert!(a[ch].is_finite());
            let d = gpu::byte(a[ch]).abs_diff(gpu::byte(b[ch]));
            max_delta = max_delta.max(d);
            squares += f64::from(d).powi(2);
        }
    }
    let mse = squares / (actual.pixels.len() * 3) as f64;
    let psnr = (mse > 0.).then(|| 10. * (255f64.powi(2) / mse).log10());
    let final_linear = maximum(&actual.pixels, &expected);
    let downstream = maximum(&actual.pixels, &injected);
    let mut pre_error = 0.;
    let mut red_gamma = 0.;
    let mut red_linear = 0.;
    if let (Some(pre), Some(red)) = (&actual.before, &actual.red) {
        let native_pre = floats(&dir.join(reference_fixture::name(&format!("case-{i}-reference-pre.f32"))));
        let native_red = floats(&dir.join(reference_fixture::name(&format!("case-{i}-reference-red.f32"))));
        pre_error = maximum(pre, &native_pre);
        red_gamma = maximum(red, &native_red);
        red_linear = red
            .iter()
            .zip(&native_red)
            .flat_map(|(a, b)| {
                (0..3).map(move |ch| (linear(a[ch] as f64) - linear(b[ch] as f64)).abs() as f32)
            })
            .fold(0., f32::max);
    }
    let quantized = c.params.eye_red > 0.;
    let pre_ok = pre_error <= 5e-5;
    // Only the actual byte-quantized eye-red checkpoint gets its proven bound.
    // All upstream math and downstream cosmetics/HDR retain independent strict checks.
    let red_ok = if quantized {
        red_gamma <= 1. / 255. + 2e-6
            && red_linear <= (linear(1.) - linear(254. / 255.)) as f32 + 5e-6
    } else {
        red_gamma <= 5e-5
    };
    let strict_final = downstream <= 2. / 1024. && (quantized || final_linear <= 2. / 1024.);
    let passed =
        max_delta <= 1 && psnr.is_none_or(|p| p >= 52.) && pre_ok && red_ok && strict_final;
    println!("{}: max={max_delta} PSNR={psnr:?} pre={pre_error} red={red_gamma} downstream={downstream} passed={passed}",c.name);
    sheet(dir, i, c, &actual.pixels, &expected);
    (format!("{{\"name\":\"{}\",\"max_delta\":{max_delta},\"psnr\":{},\"max_linear\":{final_linear},\"pre_red_gamma_max\":{pre_error},\"red_gamma_max\":{red_gamma},\"red_decoded_linear_max\":{red_linear},\"downstream_linear_max\":{downstream},\"quantized\":{quantized},\"passed\":{passed}}}",c.name,psnr.map_or("null".into(),|p|p.to_string())),passed)
}
#[test]
#[ignore = "diagnostic replay; fresh full native run remains acceptance gate"]
fn replay_existing_native_fixtures() {
    let dir = root().join("ml/qa/wgpu-phase2/makeup");
    let ctx = GpuContext::new().unwrap();
    let pass = MakeupPass::new(&ctx).unwrap();
    let mut pool = TexturePool::new(384 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    let mut failures = Vec::new();
    for (i, c) in cases().iter().enumerate() {
        let path = dir.join(format!("case-{i}.bin"));
        let pinned = std::fs::read(&path).unwrap();
        c.write(&dir, i);
        assert_eq!(
            pinned,
            std::fs::read(path).unwrap(),
            "fixture changed; regenerate native reference"
        );
        let actual = gpu::render(&ctx, &pass, &mut pool, &mut registry, c);
        let (_, passed) = assess(&dir, i, c, &actual);
        if !passed {
            failures.push(c.name.clone());
        }
    }
    registry.clear(&mut pool).unwrap();
    assert!(
        failures.is_empty(),
        "diagnostic replay failures: {failures:?}"
    );
}
#[test]
#[ignore = "native production Halide JIT + Vulkan"]
fn actual_native_s6_reference_parity() {
    let dir = root().join("ml/qa/wgpu-phase2/makeup");
    std::fs::create_dir_all(&dir).unwrap();
    let report = dir.join("report.json");
    if report.exists() {
        std::fs::remove_file(&report).unwrap();
    }
    let cases = cases();
    for (i, c) in cases.iter().enumerate() {
        c.write(&dir, i);
        let red = dir.join(format!("case-{i}-gpu-red.f32"));
        if red.exists() {
            std::fs::remove_file(red).unwrap();
        }
    }
    assert!(Command::new("python3")
        .arg(root().join(&reference_fixture::name("local-provider/verify_wgpu_makeup_reference")))
        .arg(&dir)
        .arg(cases.len().to_string())
        .arg("--gpu-test-binary")
        .arg(std::env::current_exe().unwrap())
        .status()
        .unwrap()
        .success());
    let ctx = GpuContext::new().unwrap();
    let pass = MakeupPass::new(&ctx).unwrap();
    let mut pool = TexturePool::new(384 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    let mut results = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let actual = gpu::render(&ctx, &pass, &mut pool, &mut registry, c);
        std::fs::write(
            dir.join(format!("case-{i}-wgpu.f32")),
            bytemuck::cast_slice(&actual.pixels),
        )
        .unwrap();
        if let Some(red) = &actual.red {
            std::fs::write(
                dir.join(format!("case-{i}-gpu-red.f32")),
                bytemuck::cast_slice(red),
            )
            .unwrap();
        }
        if let Some(pre) = &actual.before {
            std::fs::write(
                dir.join(format!("case-{i}-gpu-pre.f32")),
                bytemuck::cast_slice(pre),
            )
            .unwrap();
        }
        results.push(actual);
    }
    assert!(Command::new(dir.join("probe_makeup"))
        .arg(&dir)
        .arg(cases.len().to_string())
        .arg("inject")
        .status()
        .unwrap()
        .success());
    let mut records = Vec::new();
    let mut failed = Vec::new();
    for (i, (c, actual)) in cases.iter().zip(&results).enumerate() {
        let (record, passed) = assess(&dir, i, c, actual);
        records.push(record);
        if !passed {
            failed.push(c.name.clone());
        }
    }
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    std::fs::write(report,format!("{{\"adapter\":\"{}\",\"reference\":\"native production S6 with explicit quantization checkpoint injection\",\"gate\":\"MaxDelta<=1 AND PSNR>=52; pre-red gamma<=5e-5; red U8<=1 LSB; nonquant final/downstream/HDR linear<=2/1024\",\"byte_linear_bound\":{},\"registry_limit_bytes\":8388608,\"all_active_bank_bytes\":7864320,\"cases\":[{}]}}\n",ctx.identity.name.replace('"',"'"),linear(1.)-linear(254./255.),records.join(","))).unwrap();
    assert!(failed.is_empty(), "S6 parity failures: {failed:?}");
}
