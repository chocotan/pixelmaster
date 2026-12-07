use super::*;

impl ProductHalideEngine {
    pub(super) fn publish_local_curve_sidecar(
        &self,
        curves: &[CurveState; crate::LOCAL_ADJUSTMENT_RECORDS],
    ) -> Result<u64> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let mut values = Vec::with_capacity(crate::LOCAL_CURVE_FLOATS);
        for curve in curves {
            values.extend(curve_lut(curve, crate::LOCAL_CURVE_SAMPLES));
        }
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self
            .next_local_curve_revision
            .fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            crate::LOCAL_CURVE_SAMPLES as u32,
            crate::LOCAL_ADJUSTMENT_RECORDS as u32,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-curve", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::LocalCurve, mapping, source.source_revision)?;
        Ok(revision)
    }

    pub(super) fn ensure_local_hsl_sidecar(&self, params: &AdjustParams) -> Result<()> {
        let mut current = self.local_hsl.lock().expect("product local HSL lock");
        let unchanged = current.as_ref().is_some_and(|old| {
            old.iter()
                .zip(params.lt_hsl_bank.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if unchanged {
            return Ok(());
        }
        if current.is_none()
            && params
                .lt_hsl_bank
                .iter()
                .all(|value| value.abs() <= f32::EPSILON)
        {
            *current = Some(params.lt_hsl_bank);
            return Ok(());
        }
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let bytes = params
            .lt_hsl_bank
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_local_hsl_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            24,
            crate::LOCAL_ADJUSTMENT_RECORDS as u32,
            1,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-hsl", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::LocalHsl, mapping, source.source_revision)?;
        *current = Some(params.lt_hsl_bank);
        self.accepted_local_hsl_revision
            .store(revision, Ordering::Release);
        Ok(())
    }
    pub(super) fn publish_curve_sidecar(&self, curves: &CurveState) -> Result<u64> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let values = curve_lut(curves, 256);
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_curve_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            256,
            1,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-curve", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Curve, mapping, source.source_revision)?;
        Ok(revision)
    }

    pub(super) fn current_sidecars(
        &self,
        source: &ActiveSource,
        snapshot: &RevisionSnapshot,
    ) -> Result<Vec<(SidecarKind, MappingDescriptor)>> {
        let mut sidecars = Vec::new();
        if snapshot.sidecars.geometry != 0 {
            if let Some((width, height, channels, _)) = self
                .geometry
                .lock()
                .expect("product halide geometry lock")
                .clone()
            {
                sidecars.push((
                    SidecarKind::Geometry,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::F32,
                        width,
                        height,
                        channels,
                        source.source_id,
                        snapshot.sidecars.geometry,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.curve != 0 {
            sidecars.push((
                SidecarKind::Curve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    256,
                    1,
                    4,
                    source.source_id,
                    snapshot.sidecars.curve,
                )?,
            ));
        }
        let local_curve_revision = self.accepted_local_curve_revision.load(Ordering::Acquire);
        if local_curve_revision != 0 {
            sidecars.push((
                SidecarKind::LocalCurve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    crate::LOCAL_CURVE_SAMPLES as u32,
                    crate::LOCAL_ADJUSTMENT_RECORDS as u32,
                    4,
                    source.source_id,
                    local_curve_revision,
                )?,
            ));
        }
        let local_hsl_revision = self.accepted_local_hsl_revision.load(Ordering::Acquire);
        if local_hsl_revision != 0 {
            sidecars.push((
                SidecarKind::LocalHsl,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    24,
                    crate::LOCAL_ADJUSTMENT_RECORDS as u32,
                    1,
                    source.source_id,
                    local_hsl_revision,
                )?,
            ));
        }
        let custom_revision = self.accepted_custom_revision.load(Ordering::Acquire);
        if custom_revision != 0 {
            if let Some((width, height, channels)) =
                *self.custom_mask.lock().expect("product custom mask lock")
            {
                sidecars.push((
                    SidecarKind::CustomMask,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        channels,
                        source.source_id,
                        custom_revision,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.face_mask != 0 {
            if let Some((width, height)) = *self.face_mask.lock().expect("product halide face lock")
            {
                sidecars.push((
                    SidecarKind::FaceMask,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        4,
                        source.source_id,
                        snapshot.sidecars.face_mask,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.local_tone != 0 {
            if let Some((width, height, channels)) =
                *self.local_mask.lock().expect("product halide local lock")
            {
                sidecars.push((
                    SidecarKind::LocalTone,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        channels,
                        source.source_id,
                        snapshot.sidecars.local_tone,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.inpaint != 0 {
            if let Some((_, _, descriptor)) = self
                .inpaint
                .lock()
                .expect("product halide inpaint lock")
                .clone()
            {
                sidecars.push((SidecarKind::Inpaint, descriptor));
            }
        }
        Ok(sidecars)
    }

    pub(super) fn next_snapshot(&self, source: &ActiveSource) -> Result<RevisionSnapshot> {
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        self.snapshot_template(source, params_revision, generation)
    }

    pub(super) fn snapshot_template(
        &self,
        source: &ActiveSource,
        params_revision: u64,
        generation: u64,
    ) -> Result<RevisionSnapshot> {
        let local_curve_revision = self.accepted_local_curve_revision.load(Ordering::Acquire);
        let local_hsl_revision = self.accepted_local_hsl_revision.load(Ordering::Acquire);
        let global_curve_revision = self.accepted_curve_revision.load(Ordering::Acquire);
        let curve_revision = global_curve_revision
            .max(local_curve_revision)
            .max(local_hsl_revision);
        let face_revision = self.accepted_face_revision.load(Ordering::Acquire);
        let local_revision = self.accepted_local_revision.load(Ordering::Acquire);
        let geometry_revision = self.accepted_geometry_revision.load(Ordering::Acquire);
        let inpaint_revision = self.accepted_inpaint_revision.load(Ordering::Acquire);
        let custom_revision = self.accepted_custom_revision.load(Ordering::Acquire);
        let ai_revision = face_revision
            .max(local_revision)
            .max(custom_revision)
            .max(inpaint_revision);
        Ok(RevisionSnapshot {
            source_id: source.source_id,
            source_revision: source.source_revision,
            source_analysis_revision: 1,
            ai_revision,
            geometry_revision,
            curve_revision,
            sidecars: SidecarRevisions {
                geometry: geometry_revision,
                face_mask: face_revision,
                local_tone: local_revision,
                local_curve: local_curve_revision,
                local_hsl: local_hsl_revision,
                custom_mask: custom_revision,
                curve: global_curve_revision,
                inpaint: inpaint_revision,
                ..SidecarRevisions::default()
            },
            schema_revision: RENDER_SCHEMA_REVISION,
            aot_revision: AOT_PIPELINE_REVISION,
            params_revision,
            generation,
        })
    }
}


/// Machine-readable product export tiling plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductExportTilePlan {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub canvas_pixels: u64,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_count: u64,
    pub max_tile_pixels: u64,
    pub max_tile_rgba_bytes: u64,
}

pub(super) fn choose_export_tile_size(
    canvas_width: u32,
    canvas_height: u32,
    requested_edge: u32,
    backend: HalideBackend,
) -> Result<(u32, u32)> {
    // A 4096² CPU tile took 7.4s on four cores, exceeding the unchanged 5s deadline.
    let requested_edge = if backend == HalideBackend::Cpu {
        requested_edge.min(1024)
    } else {
        requested_edge
    };
    if requested_edge == 0 {
        bail!("export tile edge must be non-zero");
    }
    // Clamp the requested edge into the preview envelope first, then shrink the
    // trailing edge so the final tile never exceeds the remaining canvas.
    let max_edge_w = requested_edge.min(MAX_PREVIEW_WIDTH).min(canvas_width);
    let max_edge_h = requested_edge.min(MAX_PREVIEW_HEIGHT).min(canvas_height);
    if max_edge_w == 0 || max_edge_h == 0 {
        bail!("export tile size collapses to zero for canvas {canvas_width}x{canvas_height}");
    }
    // Keep the tile under the preview pixel ceiling even when both edges are large.
    let mut tile_w = max_edge_w;
    let mut tile_h = max_edge_h;
    while u64::from(tile_w) * u64::from(tile_h) > MAX_PREVIEW_PIXELS {
        if tile_w >= tile_h && tile_w > 1 {
            tile_w /= 2;
        } else if tile_h > 1 {
            tile_h /= 2;
        } else {
            bail!(
                "unable to choose export tile under preview envelope for canvas {canvas_width}x{canvas_height}"
            );
        }
    }
    // Final validation through the same contract the worker uses.
    RenderExtent::preview(tile_w, tile_h).with_context(|| {
        format!("chosen export tile {tile_w}x{tile_h} is outside the preview envelope")
    })?;
    Ok((tile_w, tile_h))
}

/// Monotone cubic Hermite (Fritsch-Carlson). Smooth through the control
/// points and never overshoots between them, so the LUT stays monotone when
/// the points are monotone. Evaluated identically by the Qt curve editor.
pub(super) fn natural_cubic_eval(points: &[(f32, f32)], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    if points.len() == 1 {
        return points[0].1;
    }
    let n = points.len();
    let x = x.clamp(points[0].0, points[n - 1].0);
    // Secants.
    let mut d = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let h = (points[k + 1].0 - points[k].0).max(1e-6);
        d.push((points[k + 1].1 - points[k].1) / h);
    }
    // Fritsch-Carlson tangents.
    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for k in 1..n - 1 {
        m[k] = if d[k - 1] * d[k] <= 0.0 {
            0.0
        } else {
            (d[k - 1] + d[k]) * 0.5
        };
    }
    for k in 0..n - 1 {
        if d[k].abs() > 1e-12 {
            let a = m[k] / d[k];
            let b = m[k + 1] / d[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let scale = 3.0 / s.sqrt();
                m[k] = scale * a * d[k];
                m[k + 1] = scale * b * d[k];
            }
        }
    }
    let mut i = 0;
    while i + 1 < n && !(points[i].0 <= x && x <= points[i + 1].0) {
        i += 1;
    }
    let (x0, y0) = points[i];
    let (x1, y1) = points[(i + 1).min(n - 1)];
    let h = (x1 - x0).max(1e-6);
    let t = ((x - x0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * m[i]
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * m[i + 1]
}

/// Keep only old geometry outside the cumulative replacement rectangle.
pub(super) fn subtract_repair_rect(old: [u32;4], new: [u32;4]) -> Vec<[u32;4]> {
    let [x,y,w,h] = old;
    let left = x.max(new[0]);
    let top = y.max(new[1]);
    let right = (x+w).min(new[0]+new[2]);
    let bottom = (y+h).min(new[1]+new[3]);
    if left >= right || top >= bottom { return vec![old]; }
    [[x,y,w,top-y], [x,bottom,w,y+h-bottom],
     [x,top,left-x,bottom-top], [right,top,x+w-right,bottom-top]]
        .into_iter().filter(|r| r[2] != 0 && r[3] != 0).collect()
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    #[test]
    fn replacement_trims_only_overlap_and_preserves_old_repair_area() {
        let old = [2,3,8,7];
        let pieces = subtract_repair_rect(old,[4,5,3,2]);
        assert_eq!(pieces.iter().map(|r| r[2]*r[3]).sum::<u32>(),8*7-3*2);
        for y in 3..10 { for x in 2..10 {
            let retained = pieces.iter().filter(|r| x>=r[0] && y>=r[1] && x<r[0]+r[2] && y<r[1]+r[3]).count();
            assert_eq!(retained,usize::from(!(4..7).contains(&x) || !(5..7).contains(&y)));
        }}
        assert!(subtract_repair_rect(old,[0,0,100,100]).is_empty());
        assert_eq!(subtract_repair_rect(old,[10,10,2,2]),vec![old]);
    }

    #[test]
    fn cpu_export_tiles_fit_the_existing_deadline_work_budget() {
        assert_eq!(choose_export_tile_size(4688, 7028, 4096, HalideBackend::Cpu).unwrap(), (1024, 1024));
        for backend in [HalideBackend::Cuda, HalideBackend::Metal, HalideBackend::Opencl] {
            assert_eq!(choose_export_tile_size(4688, 7028, 4096, backend).unwrap(), (4096, 4096));
        }
        assert_eq!(choose_export_tile_size(127, 95, 4096, HalideBackend::Cpu).unwrap(), (127, 95));
        assert_eq!(choose_export_tile_size(4688, 7028, 512, HalideBackend::Cpu).unwrap(), (512, 512));
        assert_eq!(choose_export_tile_size(4688, 7028, 1024, HalideBackend::Cpu).unwrap(), (1024, 1024));
        assert!(choose_export_tile_size(4688, 7028, 0, HalideBackend::Cpu).is_err());
        assert!(choose_export_tile_size(0, 7028, 4096, HalideBackend::Cpu).is_err());
    }

    #[test]
    fn active_source_snapshots_share_the_immutable_pixel_buffer() {
        let source = ActiveSource {
            source_id: 1,
            source_revision: 1,
            width: 1,
            height: 1,
            pixels_f16: Arc::from([0u8; 8]),
            encoding: SourceEncoding::LinearSrgb,
        };
        let snapshot = source.clone();
        assert!(Arc::ptr_eq(&source.pixels_f16, &snapshot.pixels_f16));
        assert_eq!(Arc::strong_count(&source.pixels_f16), 2);
        drop(source);
        assert_eq!(&*snapshot.pixels_f16, &[0u8; 8]);
    }

    #[test]
    fn large_repair_patches_are_tiled_without_resampling() {
        let rgba: Vec<u8> = (0..1025 * 2 * 4).map(|i| (i % 251) as u8).collect();
        let tiles = inpaint_tiles(2048, 100, &[([5, 6, 1025, 2], &rgba)]).unwrap();
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0].0, [5, 6, 1024, 2]);
        assert_eq!(tiles[1].0, [1029, 6, 1, 2]);
        for row in 0..2 {
            assert_eq!(&tiles[0].1[row*4096..(row+1)*4096], &rgba[row*4100..row*4100+4096]);
            assert_eq!(&tiles[1].1[row*4..(row+1)*4], &rgba[row*4100+4096..(row+1)*4100]);
        }
        assert!(inpaint_tiles(10, 10, &[([0, 0, 2, 2], &[0; 4])]).is_err());
    }
}

pub(super) fn normalized_curve_points(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if pts.len() < 2 {
        vec![(0.0, 0.0), (1.0, 1.0)]
    } else {
        pts
    }
}
pub(super) fn curve_lut(curves: &CurveState, samples: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(samples * 4);
    for sample in 0..samples {
        let x = sample as f32 / (samples.saturating_sub(1).max(1)) as f32;
        for channel in 0..4 {
            values.push(natural_cubic_eval(&curves.channels[channel], x).clamp(0.0, 1.0));
        }
    }
    values
}
