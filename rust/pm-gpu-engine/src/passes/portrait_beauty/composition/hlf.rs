//! Shared full-frame byte DAG used by composition and the standalone frequency leaf.
use super::{CompositionPlan, TextureRef};
use super::super::{blur::FrequencyUniform, hlf_math::{self, Preset}};
use anyhow::{ensure, Result};

pub const ENTRIES: &[&str] = &["resize_byte", "triangular", "surface", "mean_rows", "mean_finish", "reconstruct_byte", "combine_byte"];

fn stage(plan: &mut CompositionPlan, entry: &'static str, textures: Vec<(u32, TextureRef)>, u: FrequencyUniform, table: bool, groups: [u32; 2], data: Vec<u8>) {
    debug_assert_eq!(u.controls[3].to_bits(),0,"HLF runtime-zero rounding barrier must remain positive zero");
    plan.compute("frequency", entry, textures, 11, bytemuck::bytes_of(&u).to_vec(), table, groups);
    if !data.is_empty() {
        plan.uniform_bytes += data.len() as u64;
        if let Some(super::Operation::Compute(op)) = plan.operations.last_mut() { op.data = data; }
    }
}
fn resize(plan: &mut CompositionPlan, source: usize, size: [u32; 2], mut u: FrequencyUniform) -> usize {
    use TextureRef::*;
    let input = plan.images[source].key;
    let source_size = [input.width, input.height];
    let output = plan.image("HLF resized RGB8", wgpu::TextureFormat::Rgba8Uint, size);
    u.size = [size[0], size[1], source_size[0], source_size[1]];
    let axes = hlf_math::resize_axes(source_size, size);
    stage(plan, "resize_byte", vec![(0, Image(source)), (8, Write(output))], u, false, size.map(|v| v.div_ceil(8)), bytemuck::cast_slice(&axes).to_vec());
    output
}
pub(super) fn append(plan: &mut CompositionPlan, source: usize, masks: usize) -> Result<usize> {
    use TextureRef::*;
    let size = plan.size;
    let groups = size.map(|v| v.div_ceil(8));
    let controls = [plan.params.face_hl, plan.params.body_hl];
    let mut results = [source; 2];
    for (index, preset) in [Preset::Face, Preset::Body].into_iter().enumerate() {
        let control = controls[index];
        if control[0] <= 0. { continue; }
        let r = hlf_math::resolve(size, plan.canvas, preset, control[2] / 100.);
        ensure!(r.processing.iter().all(|v| *v > 0), "HLF resolved processing dimensions are empty");
        let work_size = hlf_math::work_size(size);
        let mut u = FrequencyUniform {
            size: [size[0], size[1], size[0], size[1]],
            region: [index as u32, hlf_math::clipped_radius(r.decomposition_radius, work_size), r.radius, r.range],
            controls: [control[0] / 100., control[1] / 100., control[2] / 100., 0.],
            flags: [0; 4],
        };
        let work = resize(plan, source, work_size, u);
        u.size = [work_size[0], work_size[1], work_size[0], work_size[1]];
        let mut current = work;
        for axis in 0..2 {
            u.flags[0] = axis;
            let output = plan.image("HLF integer triangular axis", wgpu::TextureFormat::Rgba8Uint, work_size);
            stage(plan, "triangular", vec![(0, Image(current)), (8, Write(output))], u, false, work_size.map(|v| v.div_ceil(8)), vec![]);
            current = output;
        }
        let low = resize(plan, current, size, u);
        let small = if r.processing == size { low } else { resize(plan, low, r.processing, u) };
        u.size = [r.processing[0], r.processing[1], r.processing[0], r.processing[1]];
        let surface = plan.image("HLF channel histogram low", wgpu::TextureFormat::Rgba8Uint, r.processing);
        stage(plan, "surface", vec![(0, Image(small)), (8, Write(surface))], u, false, [(r.processing[0].div_ceil(32)*r.processing[1]).div_ceil(32), 1], vec![]);
        let surface = if r.processing == size { surface } else { resize(plan, surface, size, u) };
        u.size = [size[0], size[1], size[0], size[1]];
        let rows = plan.image("HLF exact mean and project face extent rows", wgpu::TextureFormat::Rgba32Uint, [3, size[1]]);
        let mean = plan.image("HLF global integer means and area gain", wgpu::TextureFormat::Rgba32Uint, [3, 1]);
        stage(plan, "mean_rows", vec![(0, Image(low)), (1, Image(masks)), (2, Image(surface)), (9, Write(rows))], u, false, [size[1].div_ceil(8), 1], vec![]);
        stage(plan, "mean_finish", vec![(4, Image(rows)), (9, Write(mean))], u, false, [1, 1], vec![]);
        let output = plan.byte("HLF per-region amount byte");
        stage(plan, "reconstruct_byte", vec![(0, Image(source)), (2, Image(low)), (3, Image(surface)), (4, Image(mean)), (8, Write(output))], u, true, groups, vec![]);
        results[index] = output;
    }
    let output = plan.byte("HLF once-masked output byte");
    let u = FrequencyUniform {
        size: [size[0], size[1], size[0], size[1]], region: [0; 4], controls: [0.; 4],
        flags: [u32::from(controls[0][0] > 0.), u32::from(controls[1][0] > 0.), 0, 0],
    };
    stage(plan, "combine_byte", vec![(0, Image(source)), (1, Image(masks)), (2, Image(results[0])), (3, Image(results[1])), (8, Write(output))], u, false, groups, vec![]);
    Ok(output)
}
