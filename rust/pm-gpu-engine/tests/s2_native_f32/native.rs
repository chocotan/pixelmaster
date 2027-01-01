#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use super::*;
use pm_gpu_engine::{passes::s2_denoise_dehaze::{guide_scratch_extents, GuideScratch}, uniforms::denoise::DenoiseParams};
use std::{fs, path::PathBuf, fmt::Write};
use wgpu::TextureFormat::{Rgba16Float as F16, Rgba32Float as F32};

fn ordered(v: f32) -> u32 { let b = v.to_bits(); if b & 0x80000000 == 0 { b | 0x80000000 } else { !b } }
fn byte(v: f32) -> u8 {
    let x = v.max(0.0) as f64;
    let encoded = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (encoded.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}
pub fn run(ctx: &GpuContext) {
    let dir = std::env::var_os("PM_S2_NATIVE_QA").map(PathBuf::from).unwrap_or_else(||
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/s2-native-f32"));
    fs::write(dir.join("run-state.json"), "{\"completed\":false,\"passed\":false}\n").unwrap();
    let cases = fs::read_to_string(dir.join("cases.tsv")).expect("missing S2 reference fixtures");
    let count = cases.lines().skip(1).count(); assert!(count >= 24);
    let f32 = DenoiseDehazePass::new_f32(&ctx.device);
    let f16 = DenoiseDehazePass::new(&ctx.device);
    for (label, format) in [("f16", F16), ("f32", F32)] {
        fs::write(dir.join(format!("factory-{label}.wgsl")), DenoiseDehazePass::shader_source_for_format(format).unwrap()).unwrap();
    }
    fs::write(dir.join("factory-guide.wgsl"), include_str!("../../src/shaders/s2_detail_guide.wgsl")).unwrap();
    let executable = dir.join("s2_native_f32-gpu");
    fs::copy(std::env::current_exe().unwrap(), &executable).unwrap();
    fs::write(dir.join("gpu-executable.txt"), executable.display().to_string()).unwrap();
    fs::write(dir.join("gpu-identity.txt"), format!("{:?}\n",ctx.identity)).unwrap();
    let mut metrics = String::from("case,kind,output,max_abs,max_ulp,byte_max,psnr,alpha_abs,guide_abs,guide_dark_abs,gate,passed\n");
    let mut failures = Vec::new();
    for line in cases.lines().skip(1) {
        let columns: Vec<_> = line.split('\t').collect(); assert_eq!(columns.len(), 16);
        let name = columns[0]; let kind = columns[1];
        let n = |i: usize| columns[i].parse::<u32>().unwrap();
        let (sw,sh,ow,oh,iw,ih,ox,oy,lw,lh) = (n(2),n(3),n(4),n(5),n(6),n(7),n(8),n(9),n(10),n(11));
        let load = |suffix: &str| io::load_f32(dir.join(format!("{name}.{suffix}.f32")));
        let source_data = load("source"); let input_data = load("input");
        let fields_data = load("fields"); let controls = load("controls");
        let reference = load(&reference_fixture::name("reference")); let native_guide = load(&reference_fixture::name("reference-guide"));
        assert_eq!(reference.len(), (ow*oh*4) as usize);
        assert_eq!(native_guide.len(), (sw*sh*2) as usize);
        let [
            luminance_amount, chroma_amount, luminance_detail, luminance_contrast,
            color_detail, color_smoothness, dehaze, tone_high_ev,
        ]: [f32; 8] = load("params").try_into().expect("expected eight S2 controls");
        let params = DenoiseParams {
            luminance_amount, chroma_amount, luminance_detail, luminance_contrast,
            color_detail, color_smoothness, dehaze, tone_high_ev,
            input_origin: [ox, oy],
            ..Default::default()
        };
        let source = io::texture(ctx,sw,sh,1,F32); let guide = io::texture(ctx,sw,sh,1,F32);
        let input = io::texture(ctx,iw,ih,1,if n(14)==1 { F16 } else { F32 });
        let fields = io::texture(ctx,ow,oh,1,F32); let local = io::texture(ctx,lw,lh,3,F32);
        io::upload(ctx,&source,&source_data);io::upload(ctx,&input,&input_data);io::upload(ctx,&fields,&fields_data);
        // Native channels 0..11 are packed into the same three RGBA32F layers as production.
        let packed: Vec<_> = (0..3).flat_map(|layer| controls.chunks_exact(12).flat_map(move |p| p[layer*4..layer*4+4].iter().copied())).collect();
        io::upload(ctx,&local,&packed);
        let scratch = guide_scratch_extents(sw,sh).unwrap().map(|(w,h)| io::texture(ctx,w,h,1,F32));
        let scratch_refs = GuideScratch { horizontal_stats:&scratch[0], coefficients:&scratch[1], horizontal_coefficients:&scratch[2] };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        f32.encode_guide(&ctx.device,&mut encoder,&source,&guide,&scratch_refs).unwrap();ctx.queue.submit([encoder.finish()]);
        let actual_guide = io::read(ctx,&guide);
        let guide_abs = actual_guide.chunks_exact(4).zip(native_guide.chunks_exact(2)).flat_map(|(a,b)| [(a[0]-b[0]).abs(),(a[1]-b[1]).abs()]).fold(0f32,f32::max);
        let dark_abs = actual_guide.chunks_exact(4).zip(native_guide.chunks_exact(2)).map(|(a,b)| (a[0]-b[0]).abs()).fold(0f32,f32::max);
        assert!(dark_abs < 3e-6, "native guide dark {name}: {dark_abs}");
        if kind != "hdr" { assert!(guide_abs < 3e-6, "native guide {name}: {guide_abs}"); }
        io::write_f32(dir.join(format!("{name}.gpu-guide.f32")),&actual_guide);
        // Both constructors must build the same four source-native guide pipelines.
        if name == "neutral-pattern" {
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            f16.encode_guide(&ctx.device,&mut encoder,&source,&guide,&scratch_refs).unwrap();ctx.queue.submit([encoder.finish()]);
            assert_eq!(actual_guide,io::read(ctx,&guide));
        }
        for (label,format,pass) in [("f32",F32,&f32),("f16",F16,&f16)] {
            let output = io::texture(ctx,ow,oh,1,format);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            pass.encode_with_local(&ctx.device,&mut encoder,&input,&guide,&fields,&output,&params,if n(15)==1 { Some(&local) } else { None }).unwrap();
            ctx.queue.submit([encoder.finish()]);
            let actual = io::read(ctx,&output);
            let mut max_abs = 0f32;let mut max_ulp=0u32;let mut byte_max=0u8;let mut sum=0f64;let mut alpha_abs=0f32;
            for (i,(a,b)) in actual.chunks_exact(4).zip(reference.chunks_exact(4)).enumerate() {
                for c in 0..3 {
                    assert!(a[c].is_finite() && b[c].is_finite(), "nonfinite {name}/{i}/{c}");
                    max_abs=max_abs.max((a[c]-b[c]).abs());max_ulp=max_ulp.max(ordered(a[c]).abs_diff(ordered(b[c])));
                    let d=byte(a[c]).abs_diff(byte(b[c]));byte_max=byte_max.max(d);sum+=f64::from(d).powi(2);
                }
                let expected = input_data[(((i as u32/ow+oy)*iw+i as u32%ow+ox)*4+3) as usize];
                let expected = if format==F16 { half::f16::from_f32(expected).to_f32() } else { expected };
                assert_eq!(a[3].to_bits(),expected.to_bits(),"original alpha {name}/{i}/{label}");
                alpha_abs=alpha_abs.max((a[3]-b[3]).abs());
            }
            let psnr=if sum==0. { f64::INFINITY } else { 10.*((255.*255.)/(sum/f64::from(ow*oh*3))).log10() };
            let gate=if name.starts_with("neutral-"){65.}else{54.};
            let passed=byte_max<=1 && psnr>=gate && (format==F16 || alpha_abs==0.);
            if !passed { failures.push(format!("{name}/{label}: Max={byte_max}, PSNR={psnr}, alpha={alpha_abs}")); }
            writeln!(metrics,"{name},{kind},{label},{max_abs},{max_ulp},{byte_max},{psnr},{alpha_abs},{guide_abs},{dark_abs},{gate},{passed}").unwrap();
            io::write_f32(dir.join(format!("{name}.gpu-{label}.f32")),&actual);
            eprintln!("native S2 {name}/{label}: abs={max_abs} ULP={max_ulp} Max={byte_max} PSNR={psnr}");
        }
        fs::write(dir.join("metrics.in-progress.csv"),&metrics).unwrap();
    }
    // Exact subregion equality proves the 4px source-evaluated halo and source-space controls survive ROI.
    for label in ["f16","f32"] {
        let whole=io::load_f32(dir.join(format!("whole-local.gpu-{label}.f32")));
        let roi=io::load_f32(dir.join(format!("roi-local.gpu-{label}.f32")));
        for y in 0..17 {for x in 0..21 {for c in 0..4 {
            assert_eq!(roi[(y*21+x)*4+c].to_bits(),whole[((y+9)*53+x+13)*4+c].to_bits(),"ROI {label}/{x}/{y}/{c}");
        }}}
    }
    fs::write(dir.join("metrics.csv"),metrics).unwrap();
    assert!(failures.is_empty(), "native S2 original gates failed: {}",failures.join("; "));
    fs::write(dir.join("run-state.json"),format!("{{\"completed\":true,\"passed\":true,\"cases\":{count},\"comparisons\":{}}}\n",count*2)).unwrap();
}
