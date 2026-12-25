use super::tensor::{
    pack_masked_batch_nchw, pack_masked_nchw, pack_nchw, padded_shape, verify_and_unpack_item,
};
use super::{
    apply_preserved_endpoint_transition, preserve_keep_edit, validate_degree, PreparedEndpoint,
    PreparedMultiHead6Ch, RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset, SourceMask,
    SessionContract, SourceRgb, WarmedShapeKey,
};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;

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
        self.infer(source, pack_nchw(source)?)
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
                RetouchPreset::FaceBlemishLegacy
                    | RetouchPreset::FaceSkinUnify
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
        let tensor = if self.preset.input_channels() == 4 { pack_masked_nchw(source, mask)? }
                     else { pack_nchw(source)? };
        let mut prepared = self.infer(source, tensor)?;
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
                RetouchPreset::FaceBlemishLegacy
                    | RetouchPreset::FaceSkinUnify
                    | RetouchPreset::EyeRedness
                    | RetouchPreset::EyeWhiten
                    | RetouchPreset::BodyNeutralGray
                    | RetouchPreset::BodyHLSmooth
                    | RetouchPreset::FaceWrinkles
            ) || self.preset.is_batch_masked_v3(),
            "prepare_masked_batch is only for feature retouch models"
        );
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

    fn infer(&mut self, source: &SourceRgb, tensor: Array4<f32>) -> Result<PreparedEndpoint> {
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
        let preset = self.preset;
        let (input_name, output_name) = if channels == 4 { ("rgb_mask", "rgb") } else { ("input", "output") };
        let unpacked = self.run_with_oom_fallback(
            SessionContract::Endpoint,
            input_name,
            tensor,
            "research retouch inference",
            |outputs| {
                ensure!(outputs.len() == 1, "retouch model must return one output");
                let output = outputs.get(output_name).context("retouch output name mismatch")?;
                let (shape, data) = output.try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(dimensions == [1, 3, h as i64, w as i64], "unexpected retouch output {dimensions:?}");
                verify_and_unpack_item(source, mask_plane.as_deref(), h, w, data)
            },
        )?;
        PreparedEndpoint::from_raw(source, unpacked, preset)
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
        let tensor = pack_masked_nchw(source, mask)?;
        let (_, _, h, w) = tensor.dim();
        let sw = source.width;
        let sh = source.height;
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
                for y in 0..sh {
                    let src_row = y * w;
                    let dst_row = y * sw;
                    for x in 0..sw {
                        let s_idx = src_row + x;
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
                                data[s_idx].clamp(0.0, 1.0),
                                data[plane + s_idx].clamp(0.0, 1.0),
                                data[2 * plane + s_idx].clamp(0.0, 1.0),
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
                            tri_masks[d3] = (data[3 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
                            tri_masks[d3 + 1] = (data[4 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
                            tri_masks[d3 + 2] = (data[5 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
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
