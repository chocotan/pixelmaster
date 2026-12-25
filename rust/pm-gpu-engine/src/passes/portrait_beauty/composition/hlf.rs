//! Shared byte DAG for HLF: per-person local ROI Joint-RGB path for Face and Body, full-frame path for legacy sidecars.
use super::{CompositionPlan, TextureRef};
use super::super::{
    blur::FrequencyUniform,
    hlf_math::{self, FaceHlfPlan, PlannedFaceHlfRegion, Preset},
};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::HlfRegionKind;

pub const ENTRIES: &[&str] = &[
    "resize_byte",
    "triangular",
    "surface",
    "mean_rows",
    "mean_finish",
    "reconstruct_byte",
    "combine_byte",
    "extract_face_roi",
    "surface_joint_rgb_1d",
    "reconstruct_face_roi",
    "composite_face_roi",
    "combine_face_and_body",
];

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
/// One per-person HLF ROI (`kind` selects Face or Body tables, mask plane and `detailScale` rule).
fn append_hlf_roi(
    plan: &mut CompositionPlan,
    source: usize,
    control: [f32; 4],
    region: PlannedFaceHlfRegion,
    canvas_scale: f32,
    body_planned: bool,
) -> Result<usize> {
    use TextureRef::*;
    let size = plan.size;
    let [rx, ry, rw, rh] = region.rect;
    let roi_size = [rw, rh];
    let roi_groups = roi_size.map(|v| v.div_ceil(8));
    let full_groups = size.map(|v| v.div_ceil(8));
    let r = hlf_math::resolve_for_roi(region.preset(), roi_size, region.full_roi_side, canvas_scale, control[2] / 100.);
    ensure!(r.processing.iter().all(|v| *v > 0), "HLF face ROI resolved processing dimensions are empty");
    let work_size = hlf_math::work_size(roi_size);
    let work_scale = (work_size[0].max(work_size[1]) as f32
        / roi_size[0].max(roi_size[1]).max(1) as f32)
        .min(1.0);
    let scaled_dec = ((r.decomposition_radius as f32 * work_scale).round() as u32).max(1);
    let dec_r = hlf_math::clipped_radius(scaled_dec, work_size);

    // 1) Extract compact local ROI source RGB8 + warped pure face mask & state318 permission.
    let roi_src = plan.image("HLF face ROI RGB8", wgpu::TextureFormat::Rgba8Uint, roi_size);
    let roi_mask = plan.image("HLF face ROI mask and state318", wgpu::TextureFormat::Rgba8Uint, roi_size);
    let extract_u = FrequencyUniform {
        size: [rw, rh, size[0], size[1]],
        region: [region.face_id, rx, ry, hlf_math::mask_plane(region.kind, body_planned)],
        controls: [0.; 4],
        flags: [0; 4],
    };
    stage(
        plan,
        "extract_face_roi",
        vec![(0, Image(source)), (6, Fields), (5, HlfMask), (8, Write(roi_src)), (10, Write(roi_mask))],
        extract_u,
        false,
        roi_groups,
        vec![],
    );

    // 2) Frequency decomposition inside local ROI.
    let mut u = FrequencyUniform {
        size: [rw, rh, rw, rh],
        region: [0, dec_r, r.radius, r.range],
        controls: [control[0] / 100., control[1] / 100., control[2] / 100., 0.],
        flags: [0; 4],
    };
    let work = resize(plan, roi_src, work_size, u);
    u.size = [work_size[0], work_size[1], work_size[0], work_size[1]];
    let mut current = work;
    for axis in 0..2 {
        u.flags[0] = axis;
        let output = plan.image("HLF face ROI triangular axis", wgpu::TextureFormat::Rgba8Uint, work_size);
        stage(plan, "triangular", vec![(0, Image(current)), (8, Write(output))], u, false, work_size.map(|v| v.div_ceil(8)), vec![]);
        current = output;
    }
    u.flags[0] = 0;
    let low = resize(plan, current, roi_size, u);

    // 3) 2-Pass separable Joint-RGB RMS-L2 surface filter on local ROI processing extent.
    let small = if r.processing == roi_size { low } else { resize(plan, low, r.processing, u) };
    u.size = [r.processing[0], r.processing[1], r.processing[0], r.processing[1]];
    let proc_groups = r.processing.map(|v| v.div_ceil(8));
    let mut surface = small;
    for axis in 0..2 {
        u.flags[0] = axis;
        let output = plan.image("HLF ROI joint-RGB surface axis", wgpu::TextureFormat::Rgba8Uint, r.processing);
        stage(
            plan,
            "surface_joint_rgb_1d",
            vec![(0, Image(surface)), (8, Write(output))],
            u,
            false,
            proc_groups,
            vec![],
        );
        surface = output;
    }
    u.flags[0] = 0;
    let surface = if r.processing == roi_size { surface } else { resize(plan, surface, roi_size, u) };

    // 4) Reduce low vs surface over R >= 200; only Body ROIs use fractional luma.
    u.size = [rw, rh, rw, rh];
    let rows = plan.image("HLF face ROI mean rows", wgpu::TextureFormat::Rgba32Uint, [3, rh]);
    let mean = plan.image("HLF face ROI mean stats", wgpu::TextureFormat::Rgba32Uint, [3, 1]);
    stage(plan, "mean_rows", vec![(0, Image(low)), (1, Image(roi_mask)), (2, Image(surface)), (9, Write(rows))], u, false, [rh.div_ceil(8), 1], vec![]);
    u.flags[3] = u32::from(region.kind == HlfRegionKind::Body);
    stage(plan, "mean_finish", vec![(4, Image(rows)), (9, Write(mean))], u, false, [1, 1], vec![]);

    // 5) Neutral-luma restoration + state318 detail protection + unquantized float high residual.
    u.flags[2] = region.face_area_pct.to_bits();
    let roi_out = plan.image("HLF face ROI reconstructed", wgpu::TextureFormat::Rgba8Uint, roi_size);
    stage(
        plan,
        "reconstruct_face_roi",
        vec![(0, Image(roi_src)), (1, Image(roi_mask)), (2, Image(low)), (3, Image(surface)), (4, Image(mean)), (8, Write(roi_out))],
        u,
        false,
        roi_groups,
        vec![],
    );

    // 6) Composite reconstructed face ROI back onto the full frame.
    let composited = plan.byte("HLF face ROI composited");
    let comp_u = FrequencyUniform {
        size: [size[0], size[1], rw, rh],
        region: [rx, ry, rx + rw, ry + rh],
        controls: [0.; 4],
        flags: [0; 4],
    };
    stage(
        plan,
        "composite_face_roi",
        vec![(0, Image(source)), (2, Image(roi_out)), (8, Write(composited))],
        comp_u,
        false,
        full_groups,
        vec![],
    );
    Ok(composited)
}
fn append_full_frame_preset(
    plan: &mut CompositionPlan,
    source: usize,
    masks: usize,
    index: usize,
    preset: Preset,
    control: [f32; 4],
) -> Result<usize> {
    use TextureRef::*;
    let size = plan.size;
    let groups = size.map(|v| v.div_ceil(8));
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
    Ok(output)
}
pub(super) fn append(plan: &mut CompositionPlan, source: usize, masks: usize) -> Result<usize> {
    use TextureRef::*;
    let size = plan.size;
    let groups = size.map(|v| v.div_ceil(8));
    let face_control = plan.params.face_hl;
    let body_control = plan.params.body_hl;
    let face_active = face_control[0] > 0.;
    let body_active = body_control[0] > 0.;

    if let FaceHlfPlan::PerFaceRoi { regions, canvas_scale, body_planned, .. } = plan.face_hlf.clone() {
        let mut current = source;
        let mut face_ran = false;
        // Sequential in-place ROI chain (Face then Body on the evolving image):
        // each ROI reads the previous result, never the pristine `source`, so Face+Body never overwrite.
        for (kind, active, control) in [(HlfRegionKind::Face, face_active, face_control), (HlfRegionKind::Body, body_active && body_planned, body_control)] {
            if !active { continue; }
            for region in regions.iter().filter(|r| r.kind == kind) {
                current = append_hlf_roi(plan, current, control, *region, canvas_scale, body_planned)?;
                face_ran |= kind == HlfRegionKind::Face;
            }
        }
        if !body_active || body_planned {
            return Ok(current);
        }
        // Legacy Body (no Face+Body atlas): full-frame Body on the face-ROI output, combined once.
        let body_out = append_full_frame_preset(plan, current, masks, 1, Preset::Body, body_control)?;
        let output = plan.byte("HLF face-ROI and body combined byte");
        let u = FrequencyUniform {
            size: [size[0], size[1], size[0], size[1]],
            region: [0; 4],
            controls: [0.; 4],
            flags: [0, 1, u32::from(face_ran), 0],
        };
        if face_ran {
            stage(
                plan,
                "combine_face_and_body",
                vec![(0, Image(current)), (1, Image(masks)), (3, Image(body_out)), (6, Fields), (5, HlfMask), (8, Write(output))],
                u,
                false,
                groups,
                vec![],
            );
        } else {
            stage(plan, "combine_byte", vec![(0, Image(current)), (1, Image(masks)), (2, Image(current)), (3, Image(body_out)), (8, Write(output))], u, false, groups, vec![]);
        }
        return Ok(output);
    }

    let controls = [face_control, body_control];
    let mut results = [source; 2];
    for (index, preset) in [Preset::Face, Preset::Body].into_iter().enumerate() {
        let control = controls[index];
        if control[0] <= 0. { continue; }
        results[index] = append_full_frame_preset(plan, source, masks, index, preset, control)?;
    }
    let output = plan.byte("HLF once-masked output byte");
    let u = FrequencyUniform {
        size: [size[0], size[1], size[0], size[1]], region: [0; 4], controls: [0.; 4],
        flags: [u32::from(controls[0][0] > 0.), u32::from(controls[1][0] > 0.), 0, 0],
    };
    stage(plan, "combine_byte", vec![(0, Image(source)), (1, Image(masks)), (2, Image(results[0])), (3, Image(results[1])), (8, Write(output))], u, false, groups, vec![]);
    Ok(output)
}
