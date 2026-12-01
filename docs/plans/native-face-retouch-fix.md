# Native-resolution face model repair

The Electron “脸部修图” slider looked like broad smoothing. The previous investigation's assertion that the model was barely contributing was not established: `blemish` included both a model patch and a shader fallback, and the diagnostic pasted source-space patch RGB onto a tone-mapped preview. This investigation isolates the paths and compares them in the same space.

## Confirmed causes and changes

1. `NativePhotoAnalyzer::build_retouch_patches` previously ran the retouch models on the 2048-long-edge analysis proxy, then resized the complete RGBA prediction onto the native source. For DSC08947.ARW this replaced a roughly 1389×1388 native crop with pixels inferred from a 405×405 crop. This removed native texture even where detection requested no blemish repair.
2. The ABPN postprocessor introduced a lowpass, two quadratic curves, luma/chroma gains and attenuated pore detail, beyond the upstream learned single-curve operator. It also quantized local inpainting before ABPN. These steps are removed. Detection now follows sigmoid + nearest sampling + upstream .35/.5 thresholds; ABPN uses the repaired floating tensor and a single quadratic with the upstream 500px/20px border fade.
3. The Electron composite slider silently set `blemish`, `skinSmooth`, and `neutralGrayStereoscopic` together. “脸部修图” now controls `blemish`; 中性灰平整 and 中性灰立体 are exposed independently. Existing project parameter values are retained and can be reset independently.

Native ROI RGB is decoded using the same gamma/linear conversion as the analyzer. Face detection/semantics remain on the bounded proxy; only semantic alpha is resized to source resolution. The actual RGB prediction is no longer resized. No weights were changed.

`MODEL_REVISION` adds `native-retouch-single-curve-v1` and advances pipeline-v33 to v34 so old low-resolution patches cannot be restored. That causes a one-time regeneration; subsequent loads restore the new persistent cache.

The earlier arm-smoothing issue was independently traced to stale workers using `max(face,body)` for the two neutral-gray controls. The previously rebuilt v50 CUDA worker remains in use; this fix does not change the Halide worker ABI or AOT graph.

## Reference and reproducibility

Upstream source consulted:

- https://github.com/modelscope/modelscope/blob/master/modelscope/pipelines/cv/skin_retouching_pipeline.py (`retouch_local`, `predict_roi`)
- https://github.com/modelscope/modelscope/blob/master/modelscope/models/cv/skin_retouching/utils.py (`patch_partition_overlap`, `smooth_border_mg`, `gen_diffuse_mask`)

Evidence is in `build/evidence/portrait-retouch-fix/`:

- `render-ablation.cjs`: neutral, model+shader-fallback, flatten only, contour only, and combined renders. Separate caches with/without model patches isolate their contribution; this is not a pure-model ablation of `blemish` alone.
- `reference.py`: independent PyTorch preprocessing/postprocessing around the installed ONNX models, evaluated with CPU ONNX Runtime. It reproduces the cited local repair + curve equations, not the optional upstream full-image whitening.
- `src-tauri/pm-ai/examples/retouch_probe.rs`: reproducible unadjusted proxy/native source crops and model outputs; requires a cached face analysis.
- `fixed-native-detail.png`: source / old upscaled patch / new native model prediction at 1:1.
- `fixed-preview-comparison.png`: production previews in the same display space.
- `verify-export.cjs`: actual N-API full export, reset and reload checks.

## Observed results

Input: DSC08947.ARW, 4688×7028; proxy 1366×2048; selected native model ROI 1389×1388. CUDA production backend: RTX 5090, v50 worker.

- Fixed Rust/CUDA prediction vs independent CPU reference on the same native input: mean absolute RGB difference **0.0037007/255**, maximum **1/255**, 99th percentile zero. This validates local preprocessing/postprocessing of the installed ONNX models on this fixture. It does not prove that ONNX weights equal the original PyTorch checkpoint; original conversion provenance remains a separate qualification gap.
- In the selected 370×370 eye/skin 1:1 crop, luminance highpass (Gaussian sigma 1.2) standard deviation is source **2.2632**, old patch **0.9719**, fixed patch **2.2498**. This quantifies the observed detail loss from proxy upscaling; it is not a general aesthetic quality metric.
- Fresh full native analysis: **4248 ms**. Cached reopen with decode + sidecar restoration: **1461 ms**. No inference occurs on that cache hit.
- At 1366×2048 preview, the fixed `blemish=80`, flatten-only, contour-only and combined effects have **zero pixels differing by more than 2/255 below y=850**, which includes both arms and lower body in this fixture.
- PNG and JPEG exports: **4688×7028**. Native face-region preview and the corresponding PNG export region are **byte-identical**. Reset to zero restores preview bytes exactly; loading the photo again from persistent cache reproduces the repaired preview exactly.
- pm-ai library tests: **85 passed, 1 ignored**. Added regressions cover native-patch detail, neutral-curve texture identity, single-curve/border behavior and detection resize/thresholds. Electron typecheck, four existing control/history tests (updated to check independent strengths), and production bundle build pass.

Read-image inspection was performed on `fixed-native-detail.png`, `fixed-preview-comparison.png`, `after/export/export-face-1to1.png` and `after/export/whole-export-review.jpg`. The fixed model-only path retains eyelashes, skin grain and makeup boundaries; the separately enabled flatten control still smooths the face by design.

Scope: one actual portrait RAW plus deterministic synthetic contract cases. This is not a claim of model accuracy across all faces, occlusions, skin tones or severe blemishes. Failures to load/infer optional models can still yield no automatic repair patch; they should not be interpreted as successful model repair.
