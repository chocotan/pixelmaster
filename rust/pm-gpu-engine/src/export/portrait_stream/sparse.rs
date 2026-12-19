//! Sparse IO addresses are emitted by the unchanged production samplers on GPU.
use super::{
    gpu::{Address, Upload, WindowGpu},
    input::gather,
    SourceWindow, StreamEpoch, StreamInputs,
};
use crate::{passes::portrait_beauty::composition::Compute, texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;

#[allow(clippy::too_many_arguments)]
pub(super) fn sidecars(
    gpu: &WindowGpu,
    ctx: &GpuContext,
    pool: &mut TexturePool,
    op: &Compute,
    epoch: &StreamEpoch,
    inputs: &mut StreamInputs<'_>,
    core: SourceWindow,
    address: &mut Address,
    uploads: &mut Vec<Upload>,
    edge: u32,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<Option<Vec<u8>>> {
    let gather_module = match op.module {
        "prepare" if op.entry == "prepare" => "prepare_gather",
        "exit" => "exit_gather",
        "runtime_clarity" => "runtime_clarity_gather",
        "unification" if op.entry == "unify" => "semantic_gather",
        "surface" if op.entry == "finish_byte" && epoch.semantics.is_some() => {
            "surface_semantic_gather"
        }
        _ => return Ok(None),
    };
    let field_binding = if op.module == "unification" { 7 } else { 2 };
    let has_fields = op.module != "runtime_clarity";
    let field_upload = if has_fields {
        address.input(field_binding, core.origin, epoch.prepared.key.canvas);
        Some(Upload {
            binding: field_binding,
            extent: [core.extent.width, core.extent.height],
            format: wgpu::TextureFormat::Rgba32Float,
            bytes: gather(inputs.fields, core, 16)?,
        })
    } else {
        None
    };
    address.input(
        1,
        [0, 0],
        [epoch.face_body.extent.width, epoch.face_body.extent.height],
    );
    if op.module == "prepare" {
        address.input(
            3,
            [0, 0],
            [epoch.occupancy.extent.width, epoch.occupancy.extent.height],
        );
    }
    let field_slice = field_upload
        .as_ref()
        .map(std::slice::from_ref)
        .unwrap_or(&[]);
    let requests = gpu
        .render(
            ctx,
            pool,
            gather_module,
            "gather",
            op.uniform_binding,
            &op.uniform,
            address,
            field_slice,
            &[],
            &[],
            check,
        )?
        .remove(0);
    if let Some(u) = field_upload {
        uploads.push(u);
    }
    check()?;
    if matches!(op.module, "unification" | "surface") {
        let descriptor = epoch
            .semantics
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing real semantics"))?;
        let reader = inputs
            .semantics
            .as_deref_mut()
            .ok_or_else(|| anyhow::anyhow!("missing semantic reader"))?;
        let mut read = |w: SourceWindow, d: &mut [u8]| {
            reader.verify()?;
            ensure!(
                reader.descriptor() == *descriptor,
                "semantic identity changed"
            );
            reader.read_taps(w, d)?;
            reader.verify()?;
            ensure!(
                reader.descriptor() == *descriptor,
                "semantic identity changed during gather"
            );
            Ok(())
        };
        return Ok(Some(sparse_io(
            &requests,
            descriptor.extent,
            4,
            0,
            super::input::TAP_BYTES,
            edge,
            &mut read,
            check,
        )?));
    }
    let mask = sparse_io(
        &requests,
        epoch.face_body.extent,
        4,
        0,
        4,
        edge,
        &mut |w, d| {
            let bytes = gather(inputs.face_body, w, 4)?;
            d.copy_from_slice(&bytes);
            Ok(())
        },
        check,
    )?;
    uploads.push(Upload {
        binding: 1,
        extent: [core.extent.width * 4, core.extent.height],
        format: wgpu::TextureFormat::Rgba8Unorm,
        bytes: mask,
    });
    if op.module == "prepare" {
        let occupancy = sparse_io(
            &requests,
            epoch.occupancy.extent,
            1,
            4,
            4,
            edge,
            &mut |w, d| {
                let bytes = gather(inputs.occupancy, w, 4)?;
                d.copy_from_slice(&bytes);
                Ok(())
            },
            check,
        )?;
        ensure!(
            epoch.prepared.key.repair_revision != 0 || occupancy.iter().all(|v| *v == 0),
            "epoch-zero occupancy must be the actual empty lookup"
        );
        uploads.push(Upload {
            binding: 3,
            extent: [core.extent.width, core.extent.height],
            format: wgpu::TextureFormat::Rgba8Uint,
            bytes: occupancy,
        });
    }
    Ok(None)
}

/// Sort/coalesce only integer byte addresses. This performs no image arithmetic.
#[allow(clippy::too_many_arguments)]
fn sparse_io(
    requests: &[u8],
    extent: RenderExtent,
    taps: usize,
    first_slot: usize,
    bpp: usize,
    edge: u32,
    read: &mut impl FnMut(SourceWindow, &mut [u8]) -> Result<()>,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<Vec<u8>> {
    ensure!(requests.len() % 40 == 0, "invalid GPU request byte count");
    let mut order = Vec::with_capacity(requests.len() / 40 * taps);
    for (pixel, p) in requests.chunks_exact(40).enumerate() {
        for tap in 0..taps {
            let offset = (first_slot + tap) * 8;
            let x = u32::from_ne_bytes(p[offset..offset + 4].try_into()?);
            let y = u32::from_ne_bytes(p[offset + 4..offset + 8].try_into()?);
            ensure!(
                x < extent.width && y < extent.height,
                "actual GPU source tap outside global extent"
            );
            order.push((
                u64::from(y) * u64::from(extent.width) + u64::from(x),
                (pixel * taps + tap) * bpp,
            ));
        }
    }
    order.sort_unstable_by_key(|r| r.0);
    let mut output = vec![0; requests.len() / 40 * taps * bpp];
    let mut first = 0;
    while first < order.len() {
        check()?;
        let start = order[first].0;
        let row = start / u64::from(extent.width);
        let mut end = start;
        let mut last = first + 1;
        while last < order.len()
            && order[last].0 <= end + 1
            && order[last].0 / u64::from(extent.width) == row
            && order[last].0 - start < u64::from(edge) * 4
        {
            end = order[last].0;
            last += 1;
        }
        let w = SourceWindow {
            origin: [(start % u64::from(extent.width)) as u32, row as u32],
            extent: RenderExtent {
                width: (end - start + 1) as u32,
                height: 1,
            },
        };
        let mut bytes = vec![0; w.extent.width as usize * bpp];
        read(w, &mut bytes)?;
        for (index, offset) in &order[first..last] {
            let position = (*index - start) as usize * bpp;
            output[*offset..*offset + bpp].copy_from_slice(&bytes[position..position + bpp]);
        }
        first = last;
    }
    check()?;
    Ok(output)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_requests_are_actual_bounded_io_with_duplicates() {
        let mut q = vec![0; 80];
        for (i, [x, y]) in [[2u32, 1u32], [0, 0], [2, 1], [1, 0]]
            .into_iter()
            .enumerate()
        {
            q[i * 8..i * 8 + 4].copy_from_slice(&x.to_ne_bytes());
            q[i * 8 + 4..i * 8 + 8].copy_from_slice(&y.to_ne_bytes());
        }
        let mut reads = 0;
        let out = sparse_io(
            &q[..40],
            RenderExtent {
                width: 3,
                height: 2,
            },
            4,
            0,
            4,
            1,
            &mut |w, d| {
                reads += 1;
                for (i, p) in d.chunks_exact_mut(4).enumerate() {
                    p.fill((w.origin[1] * 3 + w.origin[0] + i as u32) as u8);
                }
                Ok(())
            },
            &mut || Ok(()),
        )
        .unwrap();
        assert_eq!(out, [5u8, 5, 5, 5, 0, 0, 0, 0, 5, 5, 5, 5, 1, 1, 1, 1]);
        assert_eq!(reads, 2);
        q[0..4].copy_from_slice(&3u32.to_ne_bytes());
        assert!(sparse_io(
            &q[..40],
            RenderExtent {
                width: 3,
                height: 2
            },
            4,
            0,
            4,
            1,
            &mut |_, _| Ok(()),
            &mut || Ok(())
        )
        .is_err());
    }
}
