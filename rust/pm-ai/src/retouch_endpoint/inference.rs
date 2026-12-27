use super::tensor::{
    decode_affine_3head, decode_body_skin_unify_affine9, decode_dual_alpha_pred_rgb,
    decode_rgba_residual_delta, decode_rgba_tanh_replace, pack_masked_batch_nchw,
    pack_masked_nchw, pack_masked_nchw_aligned, pack_nchw, pack_resized_mask_nchw,
    pack_resized_masked_nchw, pack_resized_rgb_nchw, padded_shape, verify_and_unpack_item,
};
use super::{
    apply_preserved_endpoint_transition, preserve_keep_edit, validate_degree, PreparedEndpoint,
    PreparedMultiHead6Ch, RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset,
    SessionContract, SourceMask, SourceRgb, WarmedShapeKey,
};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointOutputKind {
    Rgb3 { output_name: &'static str },
    RgbaTanhReplace { output_name: &'static str },
    RgbaResidualDelta { output_name: &'static str },
    DualAlphaPredRgb { out_h: usize, out_w: usize },
    Affine3Head { out_h: usize, out_w: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefAffine9Abi {
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
}

impl RefAffine9Abi {
    fn inspect(session: &Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 4 && session.outputs().len() == 2,
            "reference affine retouch expects 4 inputs and 2 outputs, got {} and {}",
            session.inputs().len(),
            session.outputs().len()
        );
        let find_in = |name: &str, ch: i64| -> Result<(usize, usize)> {
            let outlet = session
                .inputs()
                .iter()
                .find(|i| i.name() == name)
                .with_context(|| format!("missing reference affine input {name}"))?;
            let shape = tensor_shape_f32(outlet, name)?;
            ensure!(
                shape[1] == ch && shape[2] > 0 && shape[3] > 0,
                "reference affine input {name} must be FP32 [B,{ch},H,W], got {shape:?}"
            );
            Ok((shape[2] as usize, shape[3] as usize))
        };
        let (in_h, in_w) = find_in("body_rgb", 3)?;
        ensure!(find_in("body_mask", 1)? == (in_h, in_w), "body_mask spatial shape mismatch");
        ensure!(find_in("ref_rgb", 3)? == (in_h, in_w), "ref_rgb spatial shape mismatch");
        ensure!(find_in("ref_mask", 1)? == (in_h, in_w), "ref_mask spatial shape mismatch");

        let find_out = |name: &str, ch: i64| -> Result<(usize, usize)> {
            let outlet = session
                .outputs()
                .iter()
                .find(|o| o.name() == name)
                .with_context(|| format!("missing reference affine output {name}"))?;
            let shape = tensor_shape_f32(outlet, name)?;
            ensure!(
                shape[1] == ch && shape[2] > 0 && shape[3] > 0,
                "reference affine output {name} must be FP32 [B,{ch},H,W], got {shape:?}"
            );
            Ok((shape[2] as usize, shape[3] as usize))
        };
        let (out_h, out_w) = find_out("affine9", 9)?;
        ensure!(find_out("alpha_raw", 1)? == (out_h, out_w), "alpha_raw spatial shape mismatch");
        Ok(Self { in_h, in_w, out_h, out_w })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EndpointAbi {
    input_name: &'static str,
    fixed_input_hw: Option<(usize, usize)>,
    dynamic_batch: bool,
    signed_rgb_input: bool,
    output: EndpointOutputKind,
}

fn static_known_tensor_name(name: &str) -> Result<&'static str> {
    match name {
        "input" => Ok("input"),
        "rgb_mask" => Ok("rgb_mask"),
        "output" => Ok("output"),
        "rgb" => Ok("rgb"),
        "out" => Ok("out"),
        other => anyhow::bail!("unsupported retouch tensor name: {other}"),
    }
}

pub(super) fn tensor_shape_f32<'a>(outlet: &'a ort::value::Outlet, label: &str) -> Result<&'a [i64]> {
    let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
        anyhow::bail!("retouch {label} must be an FP32 tensor");
    };
    ensure!(
        *ty == TensorElementType::Float32 && shape.len() == 4,
        "retouch {label} must be rank-4 FP32 tensor, got {ty:?} {shape:?}"
    );
    Ok(shape)
}

pub(super) fn session_fixed_input_hw(session: &Session) -> Option<(usize, usize)> {
    let input = session.inputs().first()?;
    let ValueType::Tensor { shape, .. } = input.dtype() else {
        return None;
    };
    if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 {
        Some((shape[2] as usize, shape[3] as usize))
    } else {
        None
    }
}

impl EndpointAbi {
    fn inspect(preset: RetouchPreset, session: &Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 1,
            "retouch endpoint expects 1 input, got {}",
            session.inputs().len()
        );
        let input = &session.inputs()[0];
        let in_shape = tensor_shape_f32(input, "input")?;
        ensure!(
            in_shape[1] == preset.input_channels() as i64,
            "retouch {} input channels mismatch: expected {}, got {}",
            preset.key(),
            preset.input_channels(),
            in_shape[1]
        );
        let input_name = static_known_tensor_name(input.name())?;
        let fixed_input_hw = if in_shape[2] > 0 && in_shape[3] > 0 {
            Some((in_shape[2] as usize, in_shape[3] as usize))
        } else {
            None
        };
        let dynamic_batch = in_shape[0] <= 0;

        let outputs = session.outputs();
        if outputs.len() == 2 {
            let find_head = |name: &str, ch: i64| -> Result<(usize, usize)> {
                let outlet = outputs
                    .iter()
                    .find(|o| o.name() == name)
                    .with_context(|| format!("missing dual-head output {name}"))?;
                let shape = tensor_shape_f32(outlet, name)?;
                ensure!(
                    shape[1] == ch && shape[2] > 0 && shape[3] > 0,
                    "dual-head output {name} must be FP32 [B,{ch},H,W], got {shape:?}"
                );
                Ok((shape[2] as usize, shape[3] as usize))
            };
            let (ah, aw) = find_head("alpha", 1)?;
            let (ph, pw) = find_head("pred_rgb", 3)?;
            ensure!(
                (ah, aw) == (ph, pw),
                "dual-head spatial shapes disagree: alpha=({ah},{aw}) pred_rgb=({ph},{pw})"
            );
            return Ok(Self {
                input_name,
                fixed_input_hw,
                dynamic_batch,
                signed_rgb_input: true,
                output: EndpointOutputKind::DualAlphaPredRgb { out_h: ah, out_w: aw },
            });
        }
        if outputs.len() == 3 {
            let find_head = |name: &str, ch: i64| -> Result<(usize, usize)> {
                let outlet = outputs
                    .iter()
                    .find(|o| o.name() == name)
                    .with_context(|| format!("missing 3-head affine output {name}"))?;
                let shape = tensor_shape_f32(outlet, name)?;
                ensure!(
                    shape[1] == ch && shape[2] > 0 && shape[3] > 0,
                    "affine output {name} must be FP32 [B,{ch},H,W], got {shape:?}"
                );
                Ok((shape[2] as usize, shape[3] as usize))
            };
            let (ah, aw) = find_head("alpha_raw", 1)?;
            let (bh, bw) = find_head("B", 3)?;
            let (mh, mw) = find_head("A", 9)?;
            ensure!(
                (ah, aw) == (bh, bw) && (ah, aw) == (mh, mw),
                "affine 3-head spatial shapes disagree: alpha=({ah},{aw}) B=({bh},{bw}) A=({mh},{mw})"
            );
            return Ok(Self {
                input_name,
                fixed_input_hw,
                dynamic_batch,
                signed_rgb_input: true,
                output: EndpointOutputKind::Affine3Head { out_h: ah, out_w: aw },
            });
        }

        ensure!(
            outputs.len() == 1,
            "retouch {} must return 1 output (or 3 affine heads), got {}",
            preset.key(),
            outputs.len()
        );
        let output = &outputs[0];
        let out_shape = tensor_shape_f32(output, "output")?;
        let output_name = static_known_tensor_name(output.name())?;
        match out_shape[1] {
            3 => Ok(Self {
                input_name,
                fixed_input_hw,
                dynamic_batch,
                signed_rgb_input: false,
                output: EndpointOutputKind::Rgb3 { output_name },
            }),
            4 => {
                let kind = if preset == RetouchPreset::ClavicleEnhance {
                    EndpointOutputKind::RgbaResidualDelta { output_name }
                } else {
                    EndpointOutputKind::RgbaTanhReplace { output_name }
                };
                Ok(Self {
                    input_name,
                    fixed_input_hw,
                    dynamic_batch,
                    signed_rgb_input: true,
                    output: kind,
                })
            }
            other => anyhow::bail!(
                "unsupported retouch {} output channels {other} (shape {out_shape:?})",
                preset.key()
            ),
        }
    }
}

impl RetouchEndpointModel {
    /// Run the static Textured ABI on a 288x384 aligned RGB byte-domain crop.
    /// The model receives black 16-column side pads and a zero fourth plane.
    pub fn prepare_textured_aligned(&mut self, aligned_rgb_u8: &[u8]) -> Result<PreparedTextured> {
        ensure!(self.preset == RetouchPreset::FaceTexturedSmooth, "aligned FaceTexturedSmooth inference requires the FaceTexturedSmooth preset");
        ensure!(aligned_rgb_u8.len() == 288 * 384 * 3, "aligned Textured crop must be 288x384 RGB");
        let (h, w) = self.canonical_prewarm_shape();
        let mut tensor = Array4::<f32>::zeros((1, 4, h, w));
        let planes = tensor.as_slice_mut().context("non-contiguous Textured input")?;
        planes[..3 * h * w].fill(-1.0);
        for (i, rgb) in aligned_rgb_u8.chunks_exact(3).enumerate() {
            let dst = i / 288 * w + i % 288 + 16;
            for c in 0..3 {
                planes[c * h * w + dst] = (rgb[c] as f32 - 127.5) * (2.0 / 255.0);
            }
        }
        ensure!(planes[3 * h * w..].iter().all(|x| x.to_bits() == 0), "invalid Textured plane 4");
        let input_name = self.runtime_input_name();
        let unpacked = self.run_with_oom_fallback(
            SessionContract::TexturedAligned142,
            input_name,
            tensor,
            "aligned Textured inference",
            |outputs| {
                ensure!(outputs.len() == 1, "Textured model must return one output");
                let output = outputs.get("2294125226").context("Textured output name mismatch")?;
                let (shape, data) = output.try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("Textured output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(dimensions == [1, 4, 384, 320] && data.len() == 491_520, "unexpected Textured output {dimensions:?}");
                ensure!(data.iter().all(|v| (-1.0..=1.0).contains(v)), "Textured output is outside Tanh range");
                let plane = 384 * 320;
                let mut proposal_rgb = vec![0.0f32; 288 * 384 * 3];
                let mut mask = vec![0.0f32; 288 * 384];
                for y in 0..384 {
                    for x in 0..288 {
                        let src = y * 320 + x + 16;
                        let dst = (y * 288 + x) * 3;
                        proposal_rgb[dst] = (data[src] + 1.0) * 127.5;
                        proposal_rgb[dst + 1] = (data[plane + src] + 1.0) * 127.5;
                        proposal_rgb[dst + 2] = (data[2 * plane + src] + 1.0) * 127.5;
                        mask[y * 288 + x] = (data[3 * plane + src] + 1.0) * 127.5 / 255.0;
                    }
                }
                Ok(PreparedTextured { proposal_rgb, mask })
            },
        )?;
        Ok(unpacked)
    }

    /// Unmasked RGB3 inference; four-channel presets require prepare_masked.
    /// Raw HXS calls preserve legacy RGB3 semantics and do not certify eye protection.
    pub fn prepare(&mut self, source: &SourceRgb) -> Result<PreparedEndpoint> {
        ensure!(self.preset.input_channels() == 3, "four-channel retouch model requires prepare_masked with an explicit matching mask");
        self.infer_with_mask(source, None)
    }

    /// Supply the same-coordinate body/face condition for RGBMask4 models or the
    /// allowance for RGB3 FaceSkinUnify/HXS. Preserved core (`>= PRESERVED_CORE_THRESHOLD`)
    /// is copied identically while transition rims blend smoothly (`1 - smooth_preserve`)
    /// so valid sclera edits near iris boundaries survive. Soft masks are never multiplied
    /// into the endpoint a second time. FLW expects a head-local ROI; HLSmooth requires a
    /// qualified 512x512 body ROI.
    pub fn prepare_masked(&mut self, source: &SourceRgb, mask: &SourceMask,
                          preserved_mask: Option<&SourceMask>) -> Result<PreparedEndpoint> {
        self.prepare_masked_inner(source, mask, preserved_mask, false)
    }

    /// Reference-conditioned 4-input inference (`body_rgb`, `body_mask`, `ref_rgb`, `ref_mask`)
    /// for body skin unification. Falls back transparently to single-input `prepare_masked` when
    /// a legacy single-input model artifact is loaded.
    pub fn prepare_masked_with_ref(
        &mut self,
        source: &SourceRgb,
        mask: &SourceMask,
        ref_source: &SourceRgb,
        ref_mask: &SourceMask,
        preserved_mask: Option<&SourceMask>,
    ) -> Result<PreparedEndpoint> {
        ensure!(
            self.preset == RetouchPreset::BodySkinUnify,
            "prepare_masked_with_ref requires RetouchPreset::BodySkinUnify"
        );
        mask.validate_source(source)?;
        ref_mask.validate_source(ref_source)?;
        if let Some(preserved) = preserved_mask {
            preserved.validate_source(source)?;
        }
        let n_inputs = self.session_for(SessionContract::Endpoint)?.inputs().len();
        if n_inputs == 1 {
            return self.prepare_masked(source, mask, preserved_mask);
        }
        let abi = {
            let session = self.session_for(SessionContract::Endpoint)?;
            RefAffine9Abi::inspect(session)?
        };
        let body_rgb = pack_resized_rgb_nchw(source, abi.in_h, abi.in_w, true)?;
        let body_mask = pack_resized_mask_nchw(mask, abi.in_h, abi.in_w)?;
        let ref_rgb = pack_resized_rgb_nchw(ref_source, abi.in_h, abi.in_w, true)?;
        let ref_mask_t = pack_resized_mask_nchw(ref_mask, abi.in_h, abi.in_w)?;
        let unpacked = self.run_ref_affine9_with_oom_fallback(
            body_rgb,
            body_mask,
            ref_rgb,
            ref_mask_t,
            |outputs| {
                ensure!(outputs.len() == 2, "body skin unify model must return 2 outputs");
                let extract = |name: &str, ch: i64| -> Result<&[f32]> {
                    let (shape, data) = outputs
                        .get(name)
                        .with_context(|| format!("missing body skin unify output {name}"))?
                        .try_extract_tensor::<f32>()
                        .map_err(|e| anyhow::anyhow!("body skin unify {name} tensor: {e:?}"))?;
                    let dims: Vec<i64> = shape.iter().copied().collect();
                    ensure!(
                        dims == [1, ch, abi.out_h as i64, abi.out_w as i64],
                        "unexpected body skin unify {name} shape {dims:?}"
                    );
                    Ok(data)
                };
                let affine9 = extract("affine9", 9)?;
                let alpha_raw = extract("alpha_raw", 1)?;
                decode_body_skin_unify_affine9(
                    source,
                    mask,
                    abi.out_h,
                    abi.out_w,
                    affine9,
                    alpha_raw,
                )
            },
        )?;
        let mut prepared = PreparedEndpoint::from_raw(source, unpacked, self.preset)?;
        apply_preserved_endpoint_transition(source, mask, preserved_mask, &mut prepared.endpoint.pixels);
        Ok(prepared)
    }

    /// Explicit engineering probe at native dimensions, padded to 16 without
    /// resize. Non512 HLSmooth results do not inherit fixed512 reference qualification.
    pub fn prepare_masked_unqualified_sizes(&mut self, source: &SourceRgb, mask: &SourceMask,
                                            preserved_mask: Option<&SourceMask>) -> Result<PreparedEndpoint> {
        self.prepare_masked_inner(source, mask, preserved_mask, true)
    }

    fn prepare_masked_inner(&mut self, source: &SourceRgb, mask: &SourceMask,
                            preserved_mask: Option<&SourceMask>, unqualified_sizes: bool) -> Result<PreparedEndpoint> {
        ensure!(
            matches!(
                self.preset,
                RetouchPreset::FaceSkinUnify
                    | RetouchPreset::EyeRedness
                    | RetouchPreset::EyeWhiten
                    | RetouchPreset::BodyNeutralGray
                    | RetouchPreset::BodyHLSmooth
                    | RetouchPreset::FaceWrinkles
            ) || self.preset.is_batch_masked_v3(),
            "prepare_masked is only for feature retouch models"
        );
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask { preserved.validate_source(source)?; }
        ensure!(unqualified_sizes || self.preset != RetouchPreset::BodyHLSmooth
                || (source.width == 512 && source.height == 512),
                "HLSmooth is qualified only at512x512; use prepare_masked_unqualified_sizes explicitly for engineering probes");
        let mut prepared = self.infer_with_mask(source, Some(mask))?;
        apply_preserved_endpoint_transition(source, mask, preserved_mask, &mut prepared.endpoint.pixels);
        if self.preset == RetouchPreset::BodyNeutralGray { prepared.blend_mask = Some(mask.clone()); }
        Ok(prepared)
    }

    /// Batched masked inference across ROIs with matching source extents (chunks of up to 4 on GPU/CPU).
    /// Falls back cleanly per-item within the active device on CUDA OOM for multi-item chunks, never CPU fallback.
    pub fn prepare_masked_batch(
        &mut self,
        items: &[(&SourceRgb, &SourceMask, Option<&SourceMask>)],
    ) -> Result<Vec<PreparedEndpoint>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            return Ok(vec![self.prepare_masked(items[0].0, items[0].1, items[0].2)?]);
        }
        ensure!(
            matches!(
                self.preset,
                RetouchPreset::FaceSkinUnify
                    | RetouchPreset::EyeRedness
                    | RetouchPreset::EyeWhiten
                    | RetouchPreset::BodyNeutralGray
                    | RetouchPreset::BodyHLSmooth
                    | RetouchPreset::FaceWrinkles
            ) || self.preset.is_batch_masked_v3(),
            "prepare_masked_batch is only for feature retouch models"
        );
        let abi = self.inspect_endpoint_abi()?;
        if !abi.dynamic_batch
            || abi.fixed_input_hw.is_some()
            || !matches!(abi.output, EndpointOutputKind::Rgb3 { .. })
        {
            let mut out = Vec::with_capacity(items.len());
            for &(src, mask, pres) in items {
                out.push(self.prepare_masked(src, mask, pres)?);
            }
            return Ok(out);
        }
        let channels = self.preset.input_channels();
        let (h, w) = padded_shape(items[0].0)?;
        let sw = items[0].0.width;
        let sh = items[0].0.height;
        let all_same_shape = items.iter().all(|(src, _, _)| src.width == sw && src.height == sh);
        if !all_same_shape || (self.preset == RetouchPreset::BodyHLSmooth && (sw != 512 || sh != 512)) {
            let mut out = Vec::with_capacity(items.len());
            for &(src, mask, pres) in items {
                out.push(self.prepare_masked(src, mask, pres)?);
            }
            return Ok(out);
        }
        for &(src, mask, pres) in items {
            mask.validate_source(src)?;
            if let Some(p) = pres {
                p.validate_source(src)?;
            }
        }
        let tensor = pack_masked_batch_nchw(items, channels, h, w)?;
        let mask_planes: Vec<Vec<f32>> = if channels == 4 {
            let item_len = channels * h * w;
            let slice = tensor.as_slice().context("noncontiguous batched masked tensor")?;
            (0..items.len())
                .map(|i| slice[i * item_len + 3 * h * w..(i + 1) * item_len].to_vec())
                .collect()
        } else {
            Vec::new()
        };
        let batch_n = items.len();
        let (input_name, output_name) = if channels == 4 {
            ("rgb_mask", "rgb")
        } else {
            ("input", "output")
        };
        let preset = self.preset;
        let unpacked_batch = self.run_with_oom_fallback(
            SessionContract::Endpoint,
            input_name,
            tensor,
            "research batched retouch inference",
            |outputs| {
                ensure!(outputs.len() == 1, "retouch model must return one output");
                let output = outputs
                    .get(output_name)
                    .context("retouch output name mismatch")?;
                let (shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(
                    dimensions == [batch_n as i64, 3, h as i64, w as i64],
                    "unexpected batched retouch output {dimensions:?}"
                );
                let out_item_len = 3 * h * w;
                let mut unpacked_all = Vec::with_capacity(batch_n);
                for (i, &(source, _, _)) in items.iter().enumerate() {
                    let out_slice = &data[i * out_item_len..(i + 1) * out_item_len];
                    let m_plane = mask_planes.get(i).map(|v| v.as_slice());
                    unpacked_all.push(verify_and_unpack_item(source, m_plane, h, w, out_slice)?);
                }
                Ok(unpacked_all)
            },
        );
        match unpacked_batch {
            Ok(unpacked_all) => {
                let mut results = Vec::with_capacity(batch_n);
                for (i, unpacked) in unpacked_all.into_iter().enumerate() {
                    let (source, mask, preserved_mask) = items[i];
                    let mut prepared = PreparedEndpoint::from_raw(source, unpacked, preset)?;
                    apply_preserved_endpoint_transition(
                        source,
                        mask,
                        preserved_mask,
                        &mut prepared.endpoint.pixels,
                    );
                    if preset == RetouchPreset::BodyNeutralGray {
                        prepared.blend_mask = Some(mask.clone());
                    }
                    results.push(prepared);
                }
                Ok(results)
            }
            Err(err) if is_cuda_oom_message(&err.to_string()) => {
                let mut results = Vec::with_capacity(batch_n);
                for &(source, mask, preserved_mask) in items {
                    results.push(self.prepare_masked(source, mask, preserved_mask)?);
                }
                Ok(results)
            }
            Err(err) => Err(err),
        }
    }

    pub(super) fn run_with_oom_fallback<R>(
        &mut self,
        contract: SessionContract,
        input_name: &'static str,
        tensor: Array4<f32>,
        err_prefix: &str,
        mut extract: impl FnMut(&ort::session::SessionOutputs<'_>) -> Result<R>,
    ) -> Result<R> {
        let (batch, channels, h, w) = tensor.dim();
        let preset = self.preset;
        // A cached portrait can make this the first ORT call in the process.
        // Load the configured runtime before Value::from_array invokes ort::api().
        self.session_for(contract)?;
        let value = ort::value::Value::from_array(tensor)
            .map_err(|e| anyhow::anyhow!("retouch tensor: {e:?}"))?;
        let is_cuda = self.execution_provider == Some(RetouchExecutionProvider::Cuda);
        let ep_label = self.execution_provider.map(|ep| ep.label());
        let run_started = std::time::Instant::now();
        let result = {
            let session = self.session_for(contract)?;
            let shrink_dev = crate::session::session_cuda_shrink_device(session);
            let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                .map_err(|e| anyhow::anyhow!("retouch run options: {e:?}"))?;
            let timer = crate::portrait_trace::timer();
            let res = session.run_with_options(ort::inputs![input_name => value.view()], &run.options);
            let run_ms = crate::portrait_trace::ms(timer);
            crate::portrait_trace::event("retouch_ort_run", || serde_json::json!({
                "input": input_name, "run_ms": run_ms,
                "preset": preset.key(), "ok": res.is_ok(), "provider": ep_label,
                "shape": [batch, channels, h, w],
            }));
            match res {
                Ok(outputs) => extract(&outputs).map_err(|e| format!("{e:#}")),
                Err(e) => Err(format!("{e:?}")),
            }
        };
        self.inference_ms += run_started.elapsed().as_secs_f64() * 1000.0;
        let err_msg = match result {
            Ok(value) => {
                self.warmed_shapes.last_inferred_shape = Some((channels, h, w));
                if let Some(provider) = ep_label {
                    self.warmed_shapes.insert(WarmedShapeKey {
                        provider,
                        channels,
                        height: h,
                        width: w,
                        input_name,
                    });
                }
                return Ok(value);
            }
            Err(error) => error,
        };
        if is_cuda && crate::session::is_cuda_device_loss_message(&err_msg) {
            self.unload_session();
            anyhow::bail!("{err_prefix}: {err_msg}");
        }
        if is_cuda && is_cuda_oom_message(&err_msg) {
            self.unload_session();
            self.cuda_fallback_reason = Some(format!("CUDA VRAM exhausted: {err_msg}"));
            return Err(anyhow::anyhow!(
                "{err_prefix} CUDA VRAM exhausted: {err_msg}"
            ));
        }
        Err(anyhow::anyhow!("{err_prefix}: {err_msg}"))
    }

    fn run_ref_affine9_with_oom_fallback<R>(
        &mut self,
        body_rgb: Array4<f32>,
        body_mask: Array4<f32>,
        ref_rgb: Array4<f32>,
        ref_mask: Array4<f32>,
        mut extract: impl FnMut(&ort::session::SessionOutputs<'_>) -> Result<R>,
    ) -> Result<R> {
        let (batch, _, h, w) = body_rgb.dim();
        let preset = self.preset;
        let channels = preset.input_channels();
        let input_name = self.runtime_input_name();
        self.session_for(SessionContract::Endpoint)?;
        let v_br = ort::value::Value::from_array(body_rgb)
            .map_err(|e| anyhow::anyhow!("body_rgb tensor: {e:?}"))?;
        let v_bm = ort::value::Value::from_array(body_mask)
            .map_err(|e| anyhow::anyhow!("body_mask tensor: {e:?}"))?;
        let v_rr = ort::value::Value::from_array(ref_rgb)
            .map_err(|e| anyhow::anyhow!("ref_rgb tensor: {e:?}"))?;
        let v_rm = ort::value::Value::from_array(ref_mask)
            .map_err(|e| anyhow::anyhow!("ref_mask tensor: {e:?}"))?;
        let is_cuda = self.execution_provider == Some(RetouchExecutionProvider::Cuda);
        let ep_label = self.execution_provider.map(|ep| ep.label());
        let run_started = std::time::Instant::now();
        let result = {
            let session = self.session_for(SessionContract::Endpoint)?;
            let shrink_dev = crate::session::session_cuda_shrink_device(session);
            let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                .map_err(|e| anyhow::anyhow!("retouch run options: {e:?}"))?;
            let timer = crate::portrait_trace::timer();
            let res = session.run_with_options(
                ort::inputs![
                    "body_rgb" => v_br.view(),
                    "body_mask" => v_bm.view(),
                    "ref_rgb" => v_rr.view(),
                    "ref_mask" => v_rm.view(),
                ],
                &run.options,
            );
            let run_ms = crate::portrait_trace::ms(timer);
            crate::portrait_trace::event("retouch_ort_run", || serde_json::json!({
                "input": "body_rgb+ref_rgb", "run_ms": run_ms,
                "preset": preset.key(), "ok": res.is_ok(), "provider": ep_label,
                "shape": [batch, channels, h, w],
            }));
            match res {
                Ok(outputs) => extract(&outputs).map_err(|e| format!("{e:#}")),
                Err(e) => Err(format!("{e:?}")),
            }
        };
        self.inference_ms += run_started.elapsed().as_secs_f64() * 1000.0;
        let err_msg = match result {
            Ok(value) => {
                self.warmed_shapes.last_inferred_shape = Some((channels, h, w));
                if let Some(provider) = ep_label {
                    self.warmed_shapes.insert(WarmedShapeKey {
                        provider,
                        channels,
                        height: h,
                        width: w,
                        input_name,
                    });
                }
                return Ok(value);
            }
            Err(error) => error,
        };
        if is_cuda && crate::session::is_cuda_device_loss_message(&err_msg) {
            self.unload_session();
            anyhow::bail!("body skin unify inference: {err_msg}");
        }
        if is_cuda && is_cuda_oom_message(&err_msg) {
            self.unload_session();
            self.cuda_fallback_reason = Some(format!("CUDA VRAM exhausted: {err_msg}"));
            return Err(anyhow::anyhow!(
                "body skin unify inference CUDA VRAM exhausted: {err_msg}"
            ));
        }
        Err(anyhow::anyhow!("body skin unify inference: {err_msg}"))
    }

    fn inspect_endpoint_abi(&mut self) -> Result<EndpointAbi> {
        let preset = self.preset;
        let session = self.session_for(SessionContract::Endpoint)?;
        EndpointAbi::inspect(preset, session)
    }

    fn infer_with_mask(
        &mut self,
        source: &SourceRgb,
        mask: Option<&SourceMask>,
    ) -> Result<PreparedEndpoint> {
        let abi = self.inspect_endpoint_abi()?;
        let preset = self.preset;
        match abi.output {
            EndpointOutputKind::Rgb3 { output_name } => {
                let tensor = if self.preset.input_channels() == 4 {
                    let m = mask.context("four-channel retouch model requires a mask")?;
                    pack_masked_nchw(source, m)?
                } else {
                    pack_nchw(source)?
                };
                let (_, channels, h, w) = tensor.dim();
                let mask_plane = if channels == 4 {
                    Some(
                        tensor
                            .as_slice()
                            .context("noncontiguous masked input")?[3 * h * w..]
                            .to_vec(),
                    )
                } else {
                    None
                };
                let unpacked = self.run_with_oom_fallback(
                    SessionContract::Endpoint,
                    abi.input_name,
                    tensor,
                    "research retouch inference",
                    |outputs| {
                        ensure!(outputs.len() == 1, "retouch model must return one output");
                        let output = outputs
                            .get(output_name)
                            .context("retouch output name mismatch")?;
                        let (shape, data) = output
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
                        let dimensions: Vec<i64> = shape.iter().copied().collect();
                        ensure!(
                            dimensions == [1, 3, h as i64, w as i64],
                            "unexpected retouch output {dimensions:?}"
                        );
                        verify_and_unpack_item(source, mask_plane.as_deref(), h, w, data)
                    },
                )?;
                PreparedEndpoint::from_raw(source, unpacked, preset)
            }
            EndpointOutputKind::DualAlphaPredRgb { out_h, out_w } => {
                let m = mask.context("dual-head retouch model requires a mask")?;
                let (th, tw) = match abi.fixed_input_hw {
                    Some(hw) => hw,
                    None => padded_shape(source)?,
                };
                ensure!(
                    out_h == th && out_w == tw,
                    "dual-head input ({th}x{tw}) and output ({out_h}x{out_w}) shapes must match"
                );
                let tensor = pack_resized_masked_nchw(source, m, th, tw, abi.signed_rgb_input)?;
                let input_snapshot = tensor
                    .as_slice()
                    .context("noncontiguous dual-head input")?
                    .to_vec();
                let unpacked = self.run_with_oom_fallback(
                    SessionContract::Endpoint,
                    abi.input_name,
                    tensor,
                    "dual-head retouch inference",
                    |outputs| {
                        ensure!(outputs.len() == 2, "dual-head model must return 2 outputs");
                        let extract = |name: &str, ch: i64| -> Result<&[f32]> {
                            let (shape, data) = outputs
                                .get(name)
                                .with_context(|| format!("missing dual-head output {name}"))?
                                .try_extract_tensor::<f32>()
                                .map_err(|e| anyhow::anyhow!("dual-head {name} tensor: {e:?}"))?;
                            let dims: Vec<i64> = shape.iter().copied().collect();
                            ensure!(
                                dims == [1, ch, out_h as i64, out_w as i64],
                                "unexpected dual-head {name} shape {dims:?}"
                            );
                            Ok(data)
                        };
                        let alpha = extract("alpha", 1)?;
                        let pred_rgb = extract("pred_rgb", 3)?;
                        decode_dual_alpha_pred_rgb(
                            source,
                            m,
                            &input_snapshot,
                            out_h,
                            out_w,
                            alpha,
                            pred_rgb,
                        )
                    },
                )?;
                PreparedEndpoint::from_raw(source, unpacked, preset)
            }
            EndpointOutputKind::Affine3Head { out_h, out_w } => {
                let (th, tw) = match abi.fixed_input_hw {
                    Some(hw) => hw,
                    None => padded_shape(source)?,
                };
                let tensor = pack_resized_rgb_nchw(source, th, tw, abi.signed_rgb_input)?;
                let unpacked = self.run_with_oom_fallback(
                    SessionContract::Endpoint,
                    abi.input_name,
                    tensor,
                    "affine 3-head retouch inference",
                    |outputs| {
                        ensure!(outputs.len() == 3, "affine 3-head model must return 3 outputs");
                        let extract = |name: &str, ch: i64| -> Result<&[f32]> {
                            let (shape, data) = outputs
                                .get(name)
                                .with_context(|| format!("missing affine output {name}"))?
                                .try_extract_tensor::<f32>()
                                .map_err(|e| anyhow::anyhow!("affine {name} tensor: {e:?}"))?;
                            let dims: Vec<i64> = shape.iter().copied().collect();
                            ensure!(
                                dims == [1, ch, out_h as i64, out_w as i64],
                                "unexpected affine {name} shape {dims:?}"
                            );
                            Ok(data)
                        };
                        let alpha_raw = extract("alpha_raw", 1)?;
                        let bias = extract("B", 3)?;
                        let matrix = extract("A", 9)?;
                        decode_affine_3head(source, out_h, out_w, alpha_raw, bias, matrix)
                    },
                )?;
                PreparedEndpoint::from_raw(source, unpacked, preset)
            }
            EndpointOutputKind::RgbaTanhReplace { output_name } => {
                let m = mask.context("4ch tanh-replace retouch model requires a mask")?;
                let (th, tw) = match abi.fixed_input_hw {
                    Some(hw) => hw,
                    None => padded_shape(source)?,
                };
                let tensor = pack_resized_masked_nchw(source, m, th, tw, abi.signed_rgb_input)?;
                let input_snapshot = tensor
                    .as_slice()
                    .context("noncontiguous 4ch input")?
                    .to_vec();
                let unpacked = self.run_with_oom_fallback(
                    SessionContract::Endpoint,
                    abi.input_name,
                    tensor,
                    "4ch tanh-replace retouch inference",
                    |outputs| {
                        ensure!(outputs.len() == 1, "4ch retouch model must return one output");
                        let output = outputs
                            .get(output_name)
                            .context("4ch retouch output name mismatch")?;
                        let (shape, data) = output
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow::anyhow!("4ch retouch output tensor: {e:?}"))?;
                        let dims: Vec<i64> = shape.iter().copied().collect();
                        ensure!(
                            dims == [1, 4, th as i64, tw as i64],
                            "unexpected 4ch retouch output {dims:?}"
                        );
                        decode_rgba_tanh_replace(source, m, &input_snapshot, th, tw, data)
                    },
                )?;
                PreparedEndpoint::from_raw(source, unpacked, preset)
            }
            EndpointOutputKind::RgbaResidualDelta { output_name } => {
                let m = mask.context("4ch residual retouch model requires a mask")?;
                let (th, tw) = match abi.fixed_input_hw {
                    Some(hw) => hw,
                    None => padded_shape(source)?,
                };
                let tensor = pack_resized_masked_nchw(source, m, th, tw, abi.signed_rgb_input)?;
                let plane = th * tw;
                let mask_plane = tensor
                    .as_slice()
                    .context("noncontiguous 4ch residual input")?[3 * plane..4 * plane]
                    .to_vec();
                let unpacked = self.run_with_oom_fallback(
                    SessionContract::Endpoint,
                    abi.input_name,
                    tensor,
                    "4ch residual retouch inference",
                    |outputs| {
                        ensure!(outputs.len() == 1, "4ch residual model must return one output");
                        let output = outputs
                            .get(output_name)
                            .context("4ch residual output name mismatch")?;
                        let (shape, data) = output
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow::anyhow!("4ch residual output tensor: {e:?}"))?;
                        let dims: Vec<i64> = shape.iter().copied().collect();
                        ensure!(
                            dims == [1, 4, th as i64, tw as i64],
                            "unexpected 4ch residual output {dims:?}"
                        );
                        decode_rgba_residual_delta(source, m, &mask_plane, th, tw, data)
                    },
                )?;
                PreparedEndpoint::from_raw(source, unpacked, preset)
            }
        }
    }

    pub fn process(&mut self, source: &SourceRgb, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        if degree == 0.0 { return Ok(source.clone()); }
        self.prepare(source)?.at(degree)
    }

    /// Degree0 is an exact source copy and does not initialize ORT. Mask extents
    /// are still checked so mismatched ROI coordinates never pass silently.
    pub fn process_masked(&mut self, source: &SourceRgb, mask: &SourceMask,
                          preserved_mask: Option<&SourceMask>, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask { preserved.validate_source(source)?; }
        if degree == 0.0 { return Ok(source.clone()); }
        self.prepare_masked(source, mask, preserved_mask)?.at(degree)
    }

    /// Run a 6-channel multi-head blemish model (`[1,4,H,W] -> [1,6,H,W]`), returning
    /// interleaved repaired RGB (`3 * W * H`) and `[blemish_m, acne_m, spot_m]` tri-masks (`3 * W * H`).
    pub fn prepare_multihead_6ch(
        &mut self,
        source: &SourceRgb,
        mask: &SourceMask,
        preserved_mask: Option<&SourceMask>,
    ) -> Result<PreparedMultiHead6Ch> {
        ensure!(
            self.preset == RetouchPreset::FaceBlemish,
            "prepare_multihead_6ch requires RetouchPreset::BlemishMultiHead"
        );
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask {
            preserved.validate_source(source)?;
        }
        let fixed_hw = {
            let session = self.session_for(SessionContract::Endpoint)?;
            session_fixed_input_hw(session)
        };
        let tensor = match fixed_hw {
            Some((fh, fw)) if fh == source.height && fw == source.width => {
                pack_masked_nchw(source, mask)?
            }
            Some((fh, fw)) => pack_resized_masked_nchw(source, mask, fh, fw, false)?,
            None => pack_masked_nchw_aligned(source, mask, 256)?,
        };
        let (_, _, h, w) = tensor.dim();
        let sw = source.width;
        let sh = source.height;
        let resized_io = fixed_hw.is_some_and(|(fh, fw)| fh != sh || fw != sw);
        let (repair_rgb, tri_masks) = self.run_with_oom_fallback(
            SessionContract::Endpoint,
            "rgb_mask",
            tensor,
            "multihead blemish inference",
            |outputs| {
                let output = outputs
                    .get("repair_and_masks")
                    .context("multihead blemish output name mismatch")?;
                let (shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("multihead blemish output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(
                    dimensions == [1, 6, h as i64, w as i64],
                    "unexpected multihead blemish output {dimensions:?}"
                );
                let plane = h * w;
                let mut repair_rgb = vec![0.0f32; sw * sh * 3];
                let mut tri_masks = vec![0.0f32; sw * sh * 3];
                let sample_ch = |ch: usize, y: usize, x: usize| -> f32 {
                    if !resized_io {
                        return data[ch * plane + y * w + x];
                    }
                    let u = ((x as f32 + 0.5) * (w as f32) / (sw as f32) - 0.5)
                        .clamp(0.0, (w - 1) as f32);
                    let v = ((y as f32 + 0.5) * (h as f32) / (sh as f32) - 0.5)
                        .clamp(0.0, (h - 1) as f32);
                    let x0 = u.floor() as usize;
                    let y0 = v.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let fx = u - x0 as f32;
                    let fy = v - y0 as f32;
                    let p = &data[ch * plane..(ch + 1) * plane];
                    let top = p[y0 * w + x0] * (1.0 - fx) + p[y0 * w + x1] * fx;
                    let bot = p[y1 * w + x0] * (1.0 - fx) + p[y1 * w + x1] * fx;
                    top * (1.0 - fy) + bot * fy
                };
                for y in 0..sh {
                    let dst_row = y * sw;
                    for x in 0..sw {
                        let d_px = dst_row + x;
                        let d3 = d_px * 3;
                        let m = mask.pixels[d_px].clamp(0.0, 1.0);
                        let keep = if m == 0.0 {
                            0.0
                        } else {
                            preserved_mask.map_or(1.0, |p| preserve_keep_edit(p.pixels[d_px]))
                        };
                        if keep <= 0.0 {
                            repair_rgb[d3..d3 + 3].copy_from_slice(&source.pixels[d3..d3 + 3]);
                        } else {
                            let pred = [
                                sample_ch(0, y, x).clamp(0.0, 1.0),
                                sample_ch(1, y, x).clamp(0.0, 1.0),
                                sample_ch(2, y, x).clamp(0.0, 1.0),
                            ];
                            for c in 0..3 {
                                let s = source.pixels[d3 + c];
                                repair_rgb[d3 + c] = if keep >= 1.0 {
                                    pred[c]
                                } else {
                                    s + (pred[c] - s) * keep
                                };
                            }
                            let eff_m = m * keep;
                            tri_masks[d3] = sample_ch(3, y, x).clamp(0.0, 1.0) * eff_m;
                            tri_masks[d3 + 1] = sample_ch(4, y, x).clamp(0.0, 1.0) * eff_m;
                            tri_masks[d3 + 2] = sample_ch(5, y, x).clamp(0.0, 1.0) * eff_m;
                        }
                    }
                }
                Ok((repair_rgb, tri_masks))
            },
        )?;
        Ok(PreparedMultiHead6Ch {
            repair_rgb,
            tri_masks,
        })
    }
}

/// Aligned Textured output in the 288x384 canonical face canvas.
pub struct PreparedTextured {
    pub proposal_rgb: Vec<f32>,
    pub mask: Vec<f32>,
}

pub(super) fn is_cuda_oom_message(msg: &str) -> bool {
    crate::session::is_cuda_oom_message(msg)
}
