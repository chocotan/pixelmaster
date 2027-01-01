//! Dedicated Qyd/Wocan material; no generic 4-channel ROI, under-eye Refiner or HD reinjection.
//! Protection uses available PM semantic planes, not the unavailable reference 17-plane parser.
use super::*;
use crate::masks::hlf::{box_blur_reflect101, erode_rect_5x5, fill_polygon_u8};
use crate::retouch::guards::rasterize_eyelash_rim_protection;
use anyhow::ensure;
use geometry::{Geometry, Points, N};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};
mod geometry;

const TEMPLATE_SHA: &str = "1e1bca8e8b7c760e81ed76da4dec51173e0d43b3b264c4e79d21ddb02587919f";
const PROTECTION: &str = "PM skin + lens + soft rim >80; eye D2/B3, LM194 lash guard, rim D4/B5, lip D9, hand/arm, hair, clothing, background, mouth, neck veto; LM194 nose D19/B9, upper lid B15; PM proxies, no reference17 or manual10010";
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn rle(mask: &[u8]) -> Vec<[usize; 2]> {
    let mut runs: Vec<[usize; 2]> = Vec::new();
    for &v in mask {
        if let Some(last) = runs.last_mut().filter(|last| last[1] == v as usize) {
            last[0] += 1;
        } else {
            runs.push([1, v as usize]);
        }
    }
    runs
}
fn float_sha(values: &[f32]) -> String {
    digest(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

// Only the contour filters run at the parser's 384 scale. Keep the existing native
// skin and organ samples at full resolution, even on rotated or warped portraits.
fn semantic_edges(
    ctx: &Context,
    slot: usize,
    geo: &Geometry,
    scale: [f64; 2],
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    const SIDE: usize = 384;
    let to_image = geo.semantic_sampler(SIDE);
    let owners = ctx.face_occluders([
        0,
        0,
        ctx.analysis.proxy_width as usize,
        ctx.analysis.proxy_height as usize,
    ]);
    let mut samples = vec![[0u8; 4]; SIDE * SIDE];
    samples
        .par_chunks_mut(SIDE)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            cancel.check()?;
            for (x, sample) in row.iter_mut().enumerate() {
                let [u, v] = to_image(x, y);
                let point =
                    ctx.semantic_point((u + 0.5) * scale[0] - 0.5, (v + 0.5) * scale[1] - 0.5);
                *sample = [
                    point.mask(slot, Sem::Eyes.as_usize()),
                    point.mask(slot, Sem::Lips.as_usize()),
                    point.fine_mask(slot, FineSemantic::EyeGlasses),
                    point.face_occlusion(&|p| ctx.face_occlusion_pixel(slot, &owners, p), [0.; 2]),
                ]
                .map(|f| (f * 255.).round_ties_even() as u8);
            }
            Ok(())
        })?;
    let plane = |c: usize| samples.iter().map(|s| s[c]).collect::<Vec<_>>();
    let eyes = box_blur_reflect101(&geometry::dilate::<SIDE>(&plane(0), 2), SIDE, SIDE, 1);
    let lips = geometry::dilate::<SIDE>(&plane(1), 9);

    // PM classifies the lens and frame together. Its morphological gradient approximates
    // the accessory plane. Fill the eye holes before erosion so the iris outline
    // doesn't turn into a second frame across the lower lid.
    let support = |q| if q > 80 { 255u8 } else { 0u8 };
    let lens: Vec<_> = samples
        .iter()
        .map(|p| support(p[2].saturating_add(p[0])))
        .collect();
    let glasses: Vec<_> = samples.iter().map(|p| support(p[2])).collect();
    let mut rim = geometry::dilate::<SIDE>(&glasses, 5);
    for (v, inner) in rim.iter_mut().zip(erode_rect_5x5(&lens, SIDE, SIDE)) {
        *v = v.saturating_sub(inner);
    }
    let rim = box_blur_reflect101(&geometry::dilate::<SIDE>(&rim, 4), SIDE, SIDE, 2);
    let mut edges = Vec::with_capacity(3 * SIDE * SIDE);
    for (i, &[eye, lip, _, occlusion]) in samples.iter().enumerate() {
        // The native veto already contains the original eye and lip probabilities.
        let margin = eyes[i]
            .saturating_sub(eye)
            .saturating_add(lips[i].saturating_sub(lip));
        edges.extend_from_slice(&[rim[i], margin, occlusion]);
    }
    Ok(super::resize::resize_u8::<3>(&edges, SIDE, SIDE, N, N))
}

fn protection(
    ctx: &Context,
    slot: usize,
    geo: &Geometry,
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let [l, t, r, b] = geo.rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut skin = vec![0u8; w * h];
    let mut veto = vec![0u8; w * h];
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;
    skin.par_chunks_exact_mut(w)
        .zip(veto.par_chunks_exact_mut(w))
        .enumerate()
        .try_for_each(|(y, (skin_row, veto_row))| -> Result<()> {
            if y & 63 == 0 {
                cancel.check()?;
            }
            let cy = (t as f64 + y as f64 + 0.5) * scale_y - 0.5;
            for x in 0..w {
                let cx = (l as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let s = point
                    .mask(slot, Sem::FaceSkin.as_usize())
                    .max(point.fine_mask(slot, FineSemantic::EyeGlasses));
                ensure!(
                    s.is_finite() && (0.0..=1.0).contains(&s),
                    "Qyd invalid skin support"
                );
                skin_row[x] = (s * 255.).round_ties_even() as u8;
                let mut excl = 0.;
                for owner in 0..ctx.slot_count() {
                    for sem in [
                        Sem::Eyes,
                        Sem::Brows,
                        Sem::Hair,
                        Sem::Clothes,
                        Sem::Background,
                        Sem::OralCavity,
                        Sem::Teeth,
                        Sem::Lips,
                        Sem::NeckSkin,
                    ] {
                        let v = point.mask(owner, sem.as_usize());
                        ensure!(
                            v.is_finite() && (0.0..=1.0).contains(&v),
                            "Qyd invalid semantic veto"
                        );
                        excl = (excl + v).min(1.);
                    }
                }
                veto_row[x] = (excl * 255.).round_ties_even() as u8;
            }
            Ok(())
        })?;
    let edges = semantic_edges(ctx, slot, geo, [scale_x, scale_y], cancel)?;
    // PM's lash head attenuates FaceSkin only. Glasses and stage makeup can
    // therefore leave exposed lash roots. Reuse the SDK's native rim guard.
    let lashes = rasterize_eyelash_rim_protection(&geo.points, N);
    let skin = geo.canonical_gray(&skin)?;
    let veto = geo.canonical_gray(&veto)?;
    let poly = |ids: &[usize]| {
        let mut out = vec![0; N * N];
        let p: Vec<_> = ids.iter().map(|&i| geo.points[i].map(f32::trunc)).collect();
        fill_polygon_u8(&mut out, N, N, &p, 255);
        out
    };
    let nose = geometry::dilate::<N>(&poly(&[58, 62, 63, 64, 65, 72, 71, 70, 69]), 19);
    let nose = geometry::blur(&nose.iter().map(|&v| v as f32).collect::<Vec<_>>(), 9);
    let upper = poly(&[
        4, 3, 2, 1, 0, 18, 19, 20, 21, 22, 59, 54, 66, 40, 39, 38, 37, 36, 9, 10, 11, 12, 13,
    ]);
    let upper = geometry::blur(&upper.iter().map(|&v| v as f32).collect::<Vec<_>>(), 15);
    Ok((0..N * N)
        .map(|i| {
            let rim = edges[3 * i];
            let excluded = veto[i]
                .saturating_add(rim)
                .saturating_add(edges[3 * i + 1])
                .max(edges[3 * i + 2])
                .max((lashes[i] * 255.).round_ties_even() as u8);
            let x = (excluded as f32 + nose[i].round_ties_even() + upper[i].round_ties_even())
                .clamp(0., 255.);
            if skin[i].saturating_add(rim) > 80 {
                (1. - x * (1. / 255.)).clamp(0., 1.)
            } else {
                0.
            }
        })
        .collect())
}

fn eye_material(heads: pm_ai::retouch_endpoint::QydHeads) -> Result<(Vec<f32>, Vec<f32>)> {
    const W: usize = 512;
    const H: usize = 384;
    ensure!(
        heads.rgb.len() == W * H * 3
            && heads.mask.len() == W * H
            && heads.rgb.iter().all(|v| v.is_finite())
            && heads
                .mask
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "Qyd invalid dual heads"
    );
    // Quantize the linear RGB head before resizing; cache conversion rounds to even.
    let mut rgb: Vec<_> = heads
        .rgb
        .into_iter()
        .map(|v| ((v + 1.) * 127.5).round_ties_even().clamp(0., 255.))
        .collect();
    let mut mask = heads.mask;
    let (mut left, mut top, mut right, mut bottom) = (W, H, 0, 0);
    for (i, &m) in mask.iter().enumerate() {
        if m > 0.001 {
            left = left.min(i % W);
            top = top.min(i / W);
            right = right.max(i % W + 1);
            bottom = bottom.max(i / W + 1);
        }
    }
    if right == 0 {
        mask.fill(0.);
    } else {
        let iw = right - left;
        let ih = bottom - top;
        let l = left.saturating_sub(4);
        let t = top.saturating_sub(4);
        let r = (l + iw + 8).min(W);
        let b = (t + ih + 8).min(H);
        if (r - l) * (b - t) * 10 < W * H * 9 {
            for y in 0..H {
                for x in 0..W {
                    if x < l || x >= r || y < t || y >= b {
                        mask[y * W + x] = 0.;
                        rgb[(y * W + x) * 3..(y * W + x + 1) * 3].fill(0.);
                    }
                }
            }
        }
    }
    for y in 0..H {
        for x in 0..W {
            let mut feather = if y < 30 {
                y as f32 / 29.
            } else if y >= H - 30 {
                1. - (y - (H - 30)) as f32 / 29.
            } else {
                1.
            };
            // Columns overwrite the horizontal ramp, including all four corners.
            if x < 50 {
                feather = x as f32 / 49.;
            } else if x >= W - 50 {
                feather = 1. - (x - (W - 50)) as f32 / 49.;
            }
            mask[y * W + x] *= feather;
        }
    }
    Ok((rgb, mask))
}

struct Face {
    id: usize,
    slot: usize,
    role_scale: f32,
    geo: Geometry,
    src: Vec<u8>,
    repair: Vec<f32>,
    mask_gate: Vec<f32>,
    wocan: Vec<f32>,
    support: Vec<u8>,
    delta: Vec<i16>,
}
pub(in crate::retouch) struct Qyd {
    faces: Vec<Face>,
    full: (u32, u32),
    applied: Option<(f32, f32)>,
}
impl Qyd {
    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + 4 * (f.repair.len() + f.mask_gate.len() + f.wocan.len())
                    + f.support.len()
                    + 2 * f.delta.len()) as u64
            })
            .sum()
    }
    pub(in crate::retouch) fn detect(
        model: &mut RetouchEndpointModel,
        wocan: &mut RetouchEndpointModel,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let raw = fs::read(model.model_path().with_extension("template.bin"))?;
        ensure!(
            raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
            "Qyd requires pinned 1024 LM194 template"
        );
        let trace_active = pm_ai::portrait_trace::active();
        let qyd_sha = if trace_active {
            digest(&fs::read(model.model_path())?)
        } else {
            String::new()
        };
        let wocan_sha = if trace_active {
            digest(&fs::read(wocan.model_path())?)
        } else {
            String::new()
        };
        let mut target = [[0.; 2]; 194];
        for (v, bytes) in target.iter_mut().flatten().zip(raw.chunks_exact(4)) {
            *v = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        ensure!(
            target.iter().flatten().all(|v| v.is_finite()),
            "Qyd invalid template"
        );
        pm_ai::portrait_trace::event(
            "qyd_model",
            || serde_json::json!({"sha256":qyd_sha,"wocan_sha256":wocan_sha,"template_sha256":TEMPLATE_SHA,"full":full,"semantic_contract":PROTECTION,"work_grid":"current native output; reference HD selection unavailable"}),
        );
        // Source LM194 indices remain anatomical after a canvas reflection. Use
        // the crop's handedness for the whole similarity, never flip one eye.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let y_sign = if (u - x) * (q - y) < (p - x) * (v - y) {
            -1.
        } else {
            1.
        };
        let mut faces = Vec::new();
        for (id, face) in ctx.analysis.context.faces.iter().enumerate() {
            if !ctx.face_selected(id as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(id as i32, StageId::EyeBag);
            if role_scale <= 1e-4 {
                continue;
            }
            cancel.check()?;
            let mut points = Points::try_from(face.landmarks_194.as_deref().unwrap_or_default())
                .with_context(|| format!("Qyd face {id} requires LM194"))?;
            ensure!(
                points.iter().flatten().all(|v| v.is_finite()),
                "Qyd nonfinite LM194 for face {id}"
            );
            if !ctx.geometry.is_identity() {
                for p in &mut points {
                    let (u, v) = ctx.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
                    *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                }
            }
            let visibility = face
                .visibility_142
                .as_deref()
                .with_context(|| format!("Qyd face {id} requires PM142 visibility"))?;
            let Some(geo) = Geometry::new(&points, &target, visibility, full, y_sign)? else {
                pm_ai::portrait_trace::event(
                    "qyd_skip",
                    || serde_json::json!({"face":id,"reason":"native geometry/yaw/visibility legal skip"}),
                );
                continue;
            };
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&idx| idx == id as i32)
                .with_context(|| format!("Qyd face {id} lacks semantic owner"))?;
            let src = fetch(geo.rect)?;
            let canonical = geo.canonical(&src)?;
            let gate = protection(ctx, slot, &geo, full, cancel)?;
            let mut rgb = vec![0.; N * N * 3];
            let mut mask = vec![0.; N * N];
            let mut field = vec![0.; N * N];
            let mut w = vec![0.; N * N];
            // Infer B1/B2 together, always in left-then-right order without mirroring.
            let mut batch = Vec::new();
            let eyes: Vec<_> = geo
                .windows
                .iter()
                .filter(|(side, _)| *side != "strip")
                .copied()
                .collect();
            for &(_, rect) in &eyes {
                batch.extend(geometry::crop(&canonical, rect, 512, 384));
            }
            cancel.check()?;
            let heads = model.infer_qyd(&batch)?;
            ensure!(
                heads.rgb.len() == eyes.len() * 512 * 384 * 3
                    && heads.mask.len() == eyes.len() * 512 * 384,
                "Qyd batch head size mismatch"
            );
            for (index, &(_, rect @ [_, _, ew, eh])) in eyes.iter().enumerate() {
                let len = 512 * 384;
                let out = pm_ai::retouch_endpoint::QydHeads {
                    rgb: heads.rgb[index * len * 3..(index + 1) * len * 3].to_vec(),
                    mask: heads.mask[index * len..(index + 1) * len].to_vec(),
                };
                let (repair, m) = eye_material(out)?;
                geometry::paste::<3>(
                    &mut rgb,
                    &geometry::resize::<3>(&repair, 512, 384, ew, eh),
                    rect,
                );
                geometry::paste::<1>(
                    &mut mask,
                    &geometry::resize::<1>(&m, 512, 384, ew, eh),
                    rect,
                );
                geometry::paste::<1>(&mut field, &vec![1.; ew * eh], rect);
            }
            let (_, strip @ [_, _, sw, sh]) = geo
                .windows
                .iter()
                .find(|(side, _)| *side == "strip")
                .copied()
                .context("Qyd missing Wocan strip")?;
            cancel.check()?;
            let prediction = wocan.infer_wocan_seg(&geometry::crop(&canonical, strip, 384, 128))?;
            ensure!(
                prediction.len() == 384 * 128
                    && prediction
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "Qyd invalid Wocan probability"
            );
            geometry::paste::<1>(
                &mut w,
                &geometry::resize::<1>(&prediction, 384, 128, sw, sh),
                strip,
            );
            let wocan = geometry::blur(&w, 25)
                .into_iter()
                .map(|v| v.clamp(0., 1.))
                .collect();
            let gate_u8: Vec<u8> = gate
                .iter()
                .map(|&g| (g * 255.).round_ties_even() as u8)
                .collect();
            let allowed: Vec<_> = gate.iter().zip(field).map(|(&g, f)| g * f).collect();
            let support = geo
                .back::<1>(&allowed)?
                .into_iter()
                .map(|v| if v > 0. { 255 } else { 0 })
                .collect::<Vec<_>>();
            let repair = geo.back::<3>(&rgb)?;
            let mask_gate = mask.iter().zip(gate).map(|(&m, g)| m * g).collect();
            let [l, t, r, b] = geo.rect;
            pm_ai::portrait_trace::event(
                "qyd_face",
                || serde_json::json!({"face":id,"slot":slot,"full":full,"roi":geo.rect,"support_shape":[r-l,b-t],"support_rle":rle(&support),"support_sha256":digest(&support),"template_sha256":TEMPLATE_SHA,"fit_local":geo.matrix(),"fit_local_f64":geo.matrix64(),"canonical_rule":PROTECTION,"gate_shape":[N,N],"gate_rle":rle(&gate_u8),"gate_sha256":digest(&gate_u8),"lm194":points.as_slice(),"windows":geo.windows}),
            );
            faces.push(Face {
                id,
                slot,
                role_scale,
                geo,
                src,
                repair,
                mask_gate,
                wocan,
                support,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            faces,
            full,
            applied: None,
        })
    }
    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        keep: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let q = degree / 100.;
        ensure!(
            q.is_finite()
                && q > 0.001
                && q <= 1.
                && keep.is_finite()
                && (0.0..=1.0).contains(&keep),
            "Qyd invalid active strength"
        );
        let keep = if keep <= 0.001 { 0. } else { keep };
        if self.applied == Some((q, keep)) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            f.delta.clear();
        }
        for index in 0..self.faces.len() {
            cancel.check()?;
            let (previous, current) = self.faces.split_at_mut(index);
            let f = &mut current[0];
            let fq = q * f.role_scale;
            let canonical_alpha: Vec<_> = f
                .mask_gate
                .iter()
                .zip(&f.wocan)
                .map(|(&m, &w)| ((m * (1. - keep * w)) * fq).clamp(0., 1.))
                .collect();
            let alpha = f.geo.back::<1>(&canonical_alpha)?;
            let [l, t, r, b] = f.geo.rect;
            let (w, h) = ((r - l) as usize, (b - t) as usize);
            let mut before: Vec<i16> = f.src.iter().map(|&v| v as i16).collect();
            // Every model saw the stage-entry frame; overlapping faces compose in detection order.
            for prev in previous {
                let [pl, pt, pr, pb] = prev.geo.rect;
                for y in t.max(pt)..b.min(pb) {
                    for x in l.max(pl)..r.min(pr) {
                        let dst = ((y - t) as usize * w + (x - l) as usize) * 3;
                        let src = ((y - pt) * (pr - pl) + (x - pl)) as usize * 3;
                        for c in 0..3 {
                            before[dst + c] = (before[dst + c] + prev.delta[src + c]).clamp(0, 255);
                        }
                    }
                }
            }
            f.delta.resize(f.src.len(), 0);
            let mut protected_nonzero = 0;
            for (i, &a) in alpha.iter().enumerate() {
                ensure!(
                    a.is_finite() && (0.0..=1.0).contains(&a),
                    "Qyd invalid projected alpha"
                );
                if a == 0. {
                    continue;
                }
                ensure!(f.support[i] != 0, "Qyd alpha outside independent support");
                for c in 0..3 {
                    let k = i * 3 + c;
                    // Preserve exact identity when the repair equals the source, including tiny alpha.
                    let post = (before[k] as f32 + (f.repair[k] - before[k] as f32) * a)
                        .trunc()
                        .clamp(0., 255.) as i16;
                    f.delta[k] = post - before[k];
                    if f.support[i] == 0 && f.delta[k] != 0 {
                        protected_nonzero += 1;
                    }
                }
            }
            let changes: Vec<_> = f.delta.iter().flat_map(|v| v.to_le_bytes()).collect();
            pm_ai::portrait_trace::event(
                "qyd_apply",
                || serde_json::json!({"face":f.id,"slot":f.slot,"full":self.full,"roi":f.geo.rect,"degree":degree,"keep_wocan":keep,"support_shape":[w,h],"support_rle":rle(&f.support),"support_sha256":digest(&f.support),"template_sha256":TEMPLATE_SHA,"alpha_nonzero":alpha.iter().filter(|&&v|v>0.).count(),"alpha_sha256":float_sha(&alpha),"protected_nonzero":protected_nonzero,"delta_sha256":digest(&changes),"wocan_min":f.wocan.iter().copied().fold(1.,f32::min),"wocan_max":f.wocan.iter().copied().fold(0.,f32::max),"wocan_mean":f.wocan.iter().sum::<f32>()/(N*N) as f32,"canonical_rule":PROTECTION}),
            );
        }
        self.applied = Some((q, keep));
        Ok(())
    }
    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }
    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "Qyd material not composed");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.geo.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }
    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "Qyd material not composed");
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.geo.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
