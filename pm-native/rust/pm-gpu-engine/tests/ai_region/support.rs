#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::GpuContext;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use wgpu::util::DeviceExt;
pub fn suffix(p: &Path, s: &str) -> PathBuf {
    PathBuf::from(format!("{}{s}", p.display()))
}
pub fn upload<T: bytemuck::Pod>(ctx: &GpuContext, data: &[T]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("AI caller-owned fixture"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
}
pub fn rgba(w: u32, h: u32, kind: u32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let x = i % w;
            let y = i / w;
            if kind == 1 {
                [73, 73, 73, 0]
            } else {
                [
                    (x * 17 + y * 13) as u8,
                    (x * 53 + y * 7) as u8,
                    (x * 3 + y * 71) as u8,
                    if i % 5 == 0 { 255 } else { 0 },
                ]
            }
        })
        .collect()
}
pub fn mask(w: u32, h: u32) -> Vec<u8> {
    (0..w * h)
        .map(|i| match i % 7 {
            0 => 0,
            1 => 127,
            2 => 128,
            _ => 255,
        })
        .collect()
}
pub fn meta(p: &Path, model: u32, w: u32, h: u32, ow: u32, oh: u32, c: u32, a: [f32; 6]) {
    let mut text = format!("{model} {w} {h} {ow} {oh} {c}\n");
    for value in a {
        text.push_str(&format!("{value} "));
    }
    fs::write(suffix(p, ".meta"), text).unwrap();
}
pub fn oracle(reference: &Path, p: &Path, op: &str) {
    assert!(Command::new(reference)
        .arg(p)
        .arg(op)
        .status()
        .unwrap()
        .success());
}
pub fn save_f32(p: PathBuf, values: &[f32]) {
    fs::write(p, bytemuck::cast_slice(values)).unwrap();
}
pub fn compare_float(p: &Path, values: &[f32], gate: f64) -> String {
    save_f32(suffix(p, ".gpu"), values);
    let bytes = fs::read(suffix(p, &reference_fixture::name(".reference"))).unwrap();
    let reference: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(values.len(), reference.len());
    let mut max = 0.0f64;
    let mut sq = 0.0;
    for (&g, &t) in values.iter().zip(&reference) {
        assert!(g.is_finite() && t.is_finite());
        let delta = (f64::from(g) - f64::from(t)).abs();
        assert!(
            delta <= gate,
            "{} gpu={g} AOT={t} delta={delta} fixed_gate={gate}",
            p.display()
        );
        max = max.max(delta);
        sq += delta * delta;
    }
    format!("{{\"case\":\"{}\",\"kind\":\"f32\",\"samples\":{},\"max_abs\":{max},\"rms\":{},\"fixed_gate\":{gate}}}",p.file_name().unwrap().to_str().unwrap(),values.len(),(sq/values.len() as f64).sqrt())
}
pub fn compare_pixels(p: &Path, values: &[u8], exact: bool) -> String {
    fs::write(suffix(p, ".gpu"), values).unwrap();
    let reference = fs::read(suffix(p, &reference_fixture::name(".reference"))).unwrap();
    assert_eq!(values.len(), reference.len());
    let mut max = 0u8;
    let mut sq = 0.0;
    for (&g, &t) in values.iter().zip(&reference) {
        max = max.max(g.abs_diff(t));
        sq += f64::from(g.abs_diff(t)).powi(2);
    }
    let psnr = if sq == 0.0 {
        999.0
    } else {
        10.0 * (255.0f64.powi(2) / (sq / values.len() as f64)).log10()
    };
    assert!(
        max <= u8::from(!exact) && psnr >= 54.0,
        "{} max={max} psnr={psnr}",
        p.display()
    );
    format!("{{\"case\":\"{}\",\"kind\":\"pixels\",\"samples\":{},\"max_abs\":{max},\"psnr_db\":{psnr},\"exact\":{exact}}}",p.file_name().unwrap().to_str().unwrap(),values.len())
}
