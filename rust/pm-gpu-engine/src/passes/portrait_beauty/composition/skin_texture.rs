//! One cell at a time, in bank order. All work images use the logical canvas,
//! even when only a cropped input (including the filter halo) is resident.
use super::{
    BeautyParams, CompositionPlan,
    TextureRef::{self, *},
};
use crate::graph::node::fingerprint;
use anyhow::{ensure, Result};
use pm_render_contract::{
    SkinPlane, SkinTextureBank, SkinTextureFace, SkinTextureOverrides, SkinTextureValues,
};
use std::sync::{Arc, OnceLock};

pub(super) const ENTRIES: &[&str] = &[
    "gather_area",
    "simple_gauss",
    "skin_sharp",
    "gray_curve",
    "project_overlay",
    "gather_face",
    "surface_axis",
    "gauss9_axis",
    "normal_face",
];

// Project-original generator v1.1.0. The pore tile is the decoded L8 plane,
// without gamma conversion, mipmaps, or a DC correction.
fn asset(index: usize) -> &'static SkinPlane {
    static PLANES: [OnceLock<SkinPlane>; 5] = [const { OnceLock::new() }; 5];
    PLANES[index].get_or_init(|| {
        let (size, raw): (_, &[u8]) = match index {
            0 => ([1, 1], &[255]),
            1 => (
                [256, 1],
                include_bytes!("../../../../assets/skin_texture/pos_A.bin"),
            ),
            2 => (
                [256, 1],
                include_bytes!("../../../../assets/skin_texture/pos_B.bin"),
            ),
            3 => (
                [256, 1],
                include_bytes!("../../../../assets/skin_texture/neg_M.bin"),
            ),
            4 => (
                [2048, 2048],
                include_bytes!("../../../../assets/skin_texture/micro_pore.l8"),
            ),
            _ => unreachable!(),
        };
        SkinPlane {
            size,
            data: Arc::from(raw),
        }
    })
}

pub(super) fn without_skin(mut p: BeautyParams) -> BeautyParams {
    p.smooth[3] = 0.;
    p.repair[3] = 0.;
    p.unify[2] = 0.;
    p
}

#[derive(Clone, Copy)]
pub(super) struct SkinTextureDomain {
    pub canvas: [u32; 2],
    pub origin: [u32; 2],
    pub extent: [u32; 2],
    pub crop_affine: Option<[f32; 6]>,
}

impl SkinTextureDomain {
    fn area(self, n: f64) -> [u32; 2] {
        let [w, h] = self.canvas;
        let aspect = f64::from(w) / f64::from(h);
        let height = (n * n / aspect).sqrt().trunc();
        let width = (height * aspect + 0.5).trunc();
        let even = |x: f64, limit: u32| {
            let v = x as u32;
            limit.min(v.saturating_add(v & 1))
        };
        [even(width, w), even(height, h)]
    }

    // Invert the normalized-output -> source-pixel crop once, for the T- gather.
    // All masks instead read the final source fields (which also include warp).
    fn roi(self, source: [u32; 2], rect: [f32; 4]) -> Option<[f32; 4]> {
        let Some([a, b, c, d, e, f]) = self.crop_affine else {
            return Some(rect);
        };
        let det = a * e - b * d;
        if !det.is_finite() || det.abs() < 1e-9 {
            return None;
        }
        let [x, y, w, h] = rect;
        let mut lo = [1f32; 2];
        let mut hi = [0f32; 2];
        for u in [x, x + w] {
            for v in [y, y + h] {
                let px = u * source[0] as f32 - c;
                let py = v * source[1] as f32 - f;
                let q = [(e * px - b * py) / det, (a * py - d * px) / det];
                for i in 0..2 {
                    lo[i] = lo[i].min(q[i]);
                    hi[i] = hi[i].max(q[i]);
                }
            }
        }
        (hi[0] > lo[0] && hi[1] > lo[1]).then_some([lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]])
    }
}

// shortcut: infer camera translation from the face box until calibrated pose is available.
// Use the long edge as the focal length.
fn project(face: &SkinTextureFace, source: [u32; 2]) -> Option<[[f32; 2]; 4]> {
    let [w, h] = source.map(|v| v as f32);
    let [x, y, rw, rh] = face.rect;
    let focal = w.max(h);
    let tz = 274. * focal / (rw * w).max(rh * h);
    let tx = (x + rw * 0.5 - 0.5) * w * tz / focal;
    let ty = (0.5 - y - rh * 0.5) * h * tz / focal;
    let [pitch, yaw, roll] = face.pose;
    let (sx, cx) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let (sz, cz) = roll.sin_cos();
    let shift = -10. + (if yaw >= 0. { 70. } else { -50. }) * (yaw.abs() / 0.6).min(1.);
    let mut corners = [[0.; 2]; 4];
    for (i, corner) in corners.iter_mut().enumerate() {
        let u = (if i < 2 { -137. } else { 137. }) + shift;
        let v = (if i % 2 == 0 { 137. } else { -137. }) - 30.;
        // Rz Ry Rx, followed by P V. Divide at the vertices, then flip Y once.
        let rx = cy * u + sy * sx * v;
        let ry = cx * v;
        let depth = tz - sy * u + cy * sx * v;
        if depth < (tz.min(1_000_000.) - 1500.).max(1.) || depth > tz + 1500. {
            return None;
        }
        *corner = [
            0.5 + focal * (tx + cz * rx - sz * ry) / (w * depth),
            0.5 - focal * (ty + sz * rx + cz * ry) / (h * depth),
        ];
    }
    let [a, b, c, d] = corners;
    let edge = |v: [f32; 2]| (v[0] - b[0]) * (c[1] - b[1]) - (v[1] - b[1]) * (c[0] - b[0]);
    (corners.iter().flatten().all(|v| v.is_finite()) && edge(a) * edge(d) < 0.).then_some(corners)
}

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    canvas_origin: [u32; 4],
    extent_work: [u32; 4],
    roi: [f32; 4],
    kernel: [f32; 4],
    source_rect: [f32; 4],
    mask_step: [f32; 4],
    corners: [[f32; 2]; 4],
}

pub(super) struct Cell<'a> {
    index: usize,
    face: &'a SkinTextureFace,
    primary: &'a SkinPlane,
    uniform: Uniform,
    revision: u64,
}

pub(super) fn only_curves(cells: &[Cell<'_>]) -> bool {
    cells.iter().all(|cell| matches!(cell.index, 1..=3))
}

pub(super) fn resolve<'a>(
    domain: SkinTextureDomain,
    p: &BeautyParams,
    bank: Option<&'a SkinTextureBank>,
    overrides: &SkinTextureOverrides,
) -> Result<Vec<Cell<'a>>> {
    pm_render_contract::validate_skin_texture_overrides(overrides).map_err(anyhow::Error::msg)?;
    let Some(bank) = bank else {
        return Ok(Vec::new());
    };
    bank.validate().map_err(anyhow::Error::msg)?;
    let global = SkinTextureValues {
        gloss: p.smooth[3],
        texture: p.repair[3],
        clarity: p.unify[2],
    };
    let fallback = bank.faces.iter().all(|f| f.grid.is_none());
    let [w, h] = domain.canvas;
    let [ox, oy] = domain.origin;
    let [ew, eh] = domain.extent;
    ensure!(
        ox.checked_add(ew).is_some_and(|x| x <= w) && oy.checked_add(eh).is_some_and(|y| y <= h),
        "skin texture viewport outside logical canvas"
    );
    let mut cells = Vec::new();
    for index in 0..6 {
        for face in &bank.faces {
            let values = overrides
                .iter()
                .flatten()
                .find(|e| e.face_id == face.face_id)
                .map_or(global, |e| e.resolve(global));
            let degree = values.degrees().0[index];
            if degree <= 0. || (index >= 4 && degree <= 0.01) {
                continue;
            }
            let Some(primary) = (match index {
                0 if fallback && global.clarity > 0. => bank.global_grid.as_ref(),
                0 => face.grid.as_ref(),
                4 => face.mask.as_ref(),
                _ if face.parsing.is_none() => None,
                5 => face.highlights[3].as_ref(),
                _ => face.highlights[index - 1].as_ref(),
            }) else {
                continue;
            };
            let Some(roi) = domain.roi(bank.full_extent, face.rect) else {
                continue;
            };
            let work = match index {
                0 => domain.area(2000.),
                4 => domain.area(2048.),
                5 => [1000; 2],
                _ => domain.extent,
            };
            if matches!(index, 0 | 4) && work.iter().any(|&v| v <= 10) {
                continue;
            }
            let mut u = Uniform {
                canvas_origin: [w, h, ox, oy],
                extent_work: [ew, eh, work[0], work[1]],
                roi,
                kernel: [0., 0., degree, (index == 0 && fallback) as u8 as f32],
                source_rect: face.rect,
                mask_step: [0.; 4],
                corners: [[0.; 2]; 4],
            };
            if index == 4 {
                let Some(corners) = project(face, bank.full_extent) else {
                    continue;
                };
                u.corners = corners;
                let step = if face.ratio < 0.08430000394582748 {
                    2.17
                } else {
                    match w.max(h) {
                        0..=2047 => 1.58,
                        2048..=2999 => 1.,
                        3000..=3999 => 0.5,
                        _ => 0.,
                    }
                };
                u.kernel[..2].fill(step);
                if matches!(face.mesh_variant, 2 | 3) {
                    u.mask_step[0] = 3.97 / (work[0] as f32 * roi[2]);
                    u.mask_step[1] = 3.97 / (work[1] as f32 * roi[3]);
                }
            }
            cells.push(Cell {
                index,
                face,
                primary,
                uniform: u,
                revision: bank.revision,
            });
        }
    }
    Ok(cells)
}

fn plane(plan: &mut CompositionPlan, p: &SkinPlane) -> TextureRef {
    let i = plan
        .skin_planes
        .iter()
        .position(|existing| existing.size == p.size && Arc::ptr_eq(&existing.data, &p.data))
        .unwrap_or_else(|| {
            plan.skin_planes.push(p.clone());
            plan.skin_planes.len() - 1
        });
    Skin(i)
}

fn dispatch(
    plan: &mut CompositionPlan,
    entry: &'static str,
    u: &Uniform,
    mut bindings: Vec<(u32, TextureRef)>,
    size: [u32; 2],
) -> usize {
    let out = plan.image(entry, wgpu::TextureFormat::Rgba8Uint, size);
    bindings.push((8, Write(out)));
    plan.compute(
        "skin_texture",
        entry,
        bindings,
        9,
        bytemuck::bytes_of(u).to_vec(),
        false,
        size.map(|v| v.div_ceil(8)),
    );
    out
}

pub(super) fn append_skin_texture(
    plan: &mut CompositionPlan,
    current: &mut usize,
    cells: &[Cell<'_>],
    gloss_only: bool,
) {
    if cells.is_empty() {
        return;
    }
    plan.uniform_bytes += 32; // one zero-origin window for the resident executor
    for cell in cells {
        let mut u = cell.uniform;
        if gloss_only {
            u.kernel[3] = 1.;
        }
        plan.skin_revision = fingerprint(&(
            b"skin-v1.1.0-prefilter",
            plan.skin_revision,
            cell.revision,
            cell.face.face_id,
            cell.index,
            bytemuck::bytes_of(&u),
        ));
        let work = [u.extent_work[2], u.extent_work[3]];
        let mut bindings = vec![
            (0, Image(*current)),
            (3, plane(plan, cell.primary)),
            (6, Fields),
            (7, plane(plan, &cell.face.protection)),
        ];
        if cell.index != 0 {
            bindings.push((
                4,
                plane(plan, cell.face.parsing.as_ref().unwrap_or_else(|| asset(0))),
            ));
        }
        let entry = match cell.index {
            0 => {
                let base = dispatch(plan, "gather_area", &u, vec![(0, Image(*current))], work);
                let mut blur = u;
                blur.kernel[..2].fill(0.730000019);
                let low = dispatch(plan, "simple_gauss", &blur, vec![(0, Image(base))], work);
                bindings.extend([(1, Image(base)), (2, Image(low))]);
                "skin_sharp"
            }
            1..=4 => {
                bindings.push((5, plane(plan, asset(cell.index))));
                if cell.index == 4 {
                    "project_overlay"
                } else {
                    bindings.push((10, Original));
                    "gray_curve"
                }
            }
            5 => {
                let mut face = dispatch(
                    plan,
                    "gather_face",
                    &u,
                    vec![(0, Image(*current)), (10, Original)],
                    work,
                );
                for (name, step) in [("surface_axis", 4.929999828), ("gauss9_axis", 1.450000048)] {
                    for axis in 0..2 {
                        let mut blur = u;
                        blur.kernel[axis] = step;
                        face = dispatch(plan, name, &blur, vec![(0, Image(face))], work);
                    }
                }
                bindings.push((1, Image(face)));
                "normal_face"
            }
            _ => unreachable!(),
        };
        *current = dispatch(plan, entry, &u, bindings, plan.size);
    }
}

pub(super) fn upload_bytes(p: &SkinPlane) -> u64 {
    let [w, h] = p.size.map(u64::from);
    (w + w.next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))) * h
}

pub(super) fn upload(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    p: &SkinPlane,
) -> Result<wgpu::Texture> {
    let [width, height] = p.size;
    ensure!(
        width.max(height) <= device.limits().max_texture_dimension_2d,
        "skin plane exceeds texture limit"
    );
    let stride = width.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let bytes = u64::from(stride) * u64::from(height);
    ensure!(
        bytes <= device.limits().max_buffer_size,
        "skin upload exceeds buffer limit"
    );
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S3 skin staging"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut data = staging.slice(..).get_mapped_range_mut();
        for (row, src) in data
            .chunks_exact_mut(stride as usize)
            .zip(p.data.chunks_exact(width as usize))
        {
            row[..width as usize].copy_from_slice(src);
        }
    }
    staging.unmap();
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S3 skin plane"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.as_image_copy(),
        size,
    );
    Ok(texture)
}
