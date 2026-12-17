# Independent AI region / owned tensor bridge

This directory is an independent GPU plugin publicly registered as
`pm_gpu_engine::aux::ai_region`. The integration test uses that public module,
without copying production source through a test-only path. It installs no
SDK/backend integration, model registry, loader, cache, network client or session.

## Stable adapter API

```rust
pub struct OwnedPreparedAiInput {
    pub transaction: pm_render_contract::AiTransaction,
    pub bundle: OwnedTensorBundle,
}
impl OwnedPreparedAiInput {
    pub fn validate(&self) -> anyhow::Result<()>;
}
pub trait OwnedModelExecutor {
    fn model(&self) -> pm_render_contract::TensorModel;
    fn execute_owned(&mut self, prepared: OwnedPreparedAiInput)
        -> anyhow::Result<OwnedTensorBundle>;
}
```

Implement the trait on an **already constructed, caller-owned** ONNX session.
Call `prepared.validate()` before accessing inputs. `bundle.nchw(slot)` returns
`([u32; 4], &[f32])`; `bundle.slot(slot)` returns the existing checked slot
metadata and a contiguous borrowed f32 slice. LaMa uses image slot 0 and mask
slot 1. Return ONNX outputs using:

```rust
OwnedTensorBundle::pack(&transaction, TensorDirection::Output, vec![
    TensorValues { slot: 0, shape: output_shape, values: output_values },
])?
```

Alternatively, `OwnedTensorBundle::new(&transaction, direction, descriptor,
Arc<[f32]>)` accepts an existing descriptor/storage pair. Its name is `new`, not
`from_values`. `pack` validates **every slot and the complete descriptor before
allocating a combined payload**. Both constructors reuse `AiTransaction::validate`,
`validate_bundle` and existing tensor validators. Model input dimensions come
from `TensorModel::input_extent/input_slots`; RawNIND input is specifically
`[1,4,512,512]`, other image slots are RGB `[1,3,H,W]`. Input values must be finite.
Output NaN/Inf/abs>65504 remains representable until native-compatible GPU finite
copy/argmax/LaMa handling. Published tensor artifacts must be finite.

Slot offsets remain 64-byte aligned **byte offsets**, including padding.
Arc storage has natural f32 alignment; it does not promise a 64-byte base pointer.
No byte-to-float unsafe casts, memfd, shared mappings or sockets are used.
There is no schema, model filename table or parallel model registry in this plugin.
The caller continues using `pm_ai::model_paths`, manifest verification and existing
model/session validation. The optional pm-ai adapter belongs to the parent task.

## HostTensorBridge flow

1. `HostTensorBridge::new(SourceEpoch { source_id, source_revision,
   source_analysis_revision })`; `begin(AiTransaction)` yields an `AiTicket`.
2. Construct a `PreparePlan::new(transaction, rgba_descriptor, Sampling::Letterbox)`.
   Reserve its `resource_plan().total_bytes` in the caller's budget.
3. `bridge.prepare(&pass, &device, &queue, &ticket, &plan, &source_buffer,
   mask_with_descriptor, reserved_bytes)` produces `OwnedPreparedAiInput`.
4. Explicitly call `bridge.execute(&ticket, &mut executor, prepared)` if inference
   is desired. Pipeline/bridge construction and preprocessing never invoke a model.
5. Construct `PostprocessPlan::new(transaction, &output)`, reserve its plan and call
   `bridge.postprocess(...)`. Check the caller's GPU error scope/device state.
6. `bridge.commit(&ticket, artifact)` performs the final exact live-ticket check.
   The caller publishes the returned owned artifact while holding its existing
   source/publication guard. If publication is delayed after commit, recheck the
   caller's source epoch under that guard before inserting it into a cache.

`cancel(ticket, reason)` and `replace_source(epoch)` invalidate retained tickets,
including during inference/readback. Newer AI revisions discard lower revisions.
Source identity, source revision, analysis revision, auxiliary revision, transform
and all tensor revisions remain attached to the request. At most eight requests
are live. The finished replay window is 64 IDs, matching the native service;
unique request IDs need not arrive in sorted order. Completion cannot publish twice.
No bridge mutex is held during GPU readback or model execution.

## Pixel boundary and native semantics

- `CropPlan` + `AiRegionPass::crop`: tight **linear f32 RGBA** source storage,
  existing `AiTransform`, bilinear repeat-edge source sampling, native finite
  sanitization, linear-to-sRGB transfer, rounded packed gamma RGBA8 output.
  Affine coordinates use `x+0.5,y+0.5` with no additional -0.5 adjustment.
- `Sampling::Letterbox`: input has **already been rendered/cropped**. The transform
  stays correlation metadata and is not applied twice. For registered BodyParser,
  `PreparePlan::new` uses RGB ImageNet normalization and separable `image::Triangle`
  at 768W x 1024H, including antialias support and intermediate f32/rounded U8 order.
  The caller retains the original person margin/aspect crop. Other six model domains
  retain their native math. `PreparePlan::native_aot` explicitly replays the old
  square prototype (Body nearest/reversed mean/std); raw-only prototype readback
  cannot construct a valid current owned Body input.
- `Sampling::Affine`: direct native `AiPrepareAffine` semantics on packed gamma
  RGB, black exterior only for Landmark; repeat edge for other supported models.
  It is a separate contract from linear-source affine crop, which repeats edges.
  BodyParser/LaMa direct-affine modes are rejected; no substitute is invented.
- Native `ai_bridge.cpp` accepts an affine pointer but its prepare wrapper calls
  `AiPrepare`, not `AiPrepareAffine`. The service first renders the selected region
  for Landmark/FaceParser and the repaired region for LaMa. The caller must retain
  that region/proxy selection; `crop` does not compose existing repair patches.
- Current BodyParser output is strictly `[1,29,256,192]`. Its one-channel skin mask
  samples logits before argmax with the real caller's clamped `+1.5` convention,
  original 29-label skin set, scale-dependent chamfer feather and source RGB chroma
  gate. `original` must be the selected crop at **output extent**, not a 192x256
  colour proxy. FaceParser retains native hard semantic colors. The explicit
  `PostprocessPlan::native_aot` preserves the original Body radius-14 morphology,
  chroma fallback and nearest restore for the 44 native replay cases.
- Raw score/landmark/pose tensors retain original shapes and slot offsets. The
  bridge performs native finite cleanup; existing detector/pose decoders and NMS
  remain pm-ai responsibilities, not a second decoder implementation here.
- LaMa restore uses the original rounded letterbox content rectangle, native
  nearest prediction lookup, 9x9 exp feather / 23.990704 normalization, masked-only
  RGB blend and binary cumulative alpha preserving previously covered pixels.
  Prediction units are 0..255, not normalized model input units.

Explicit fma rounding barriers preserve native affine coordinate operations.
A quotient-residual fma correction prevents approximate GPU reciprocal division
from selecting the previous nearest pixel at exact integer grid boundaries.
These fixes preserve the declared math; parity gates were not widened.

## Resource ownership / budget

`ResourcePlan` reports `gpu_bytes`, `staging_bytes`, `host_bytes`, `total_bytes`.
Reservations are caller-enforced; this plugin does not own another global pool.
All operation-owned GPU buffers, the 96-byte uniform, staging and peak host
copy/Arc conversion allocations are included. Borrowed source buffers, expanded
mask buffers, retained original patches, model inputs/outputs already held by the
caller, session/provider allocations, pipeline/driver allocations and concurrent
operations need **separate caller reservations**. Release resources only when the
GPU operation completes or the caller's queue-ordered resource policy permits it.

Let `B` be prepared/output tensor bytes, `S = logits_width*logits_height*4`,
`D = artifact_width*artifact_height*4`, `A = artifact U8 byte_len`:

| Operation | GPU bytes | Staging | Conservative host peak |
|---|---:|---:|---:|
| Prepare (non-Body or AOT prototype) | B+96 | B | 2B |
| Registered Body Triangle prepare | B+source_width*1024*12+96 | B | 2B |
| Registered Body mask | B+S+2D+16+96 | D | 2D+2A |
| Source affine crop | D+96 | D | 2D |
| Parser / LaMa postprocess | B+2S+16+D+96 | D | 2D+2A |
| Finite tensor copy | 2B+96 | B | 2B |

The pixel plan currently reserves the same classes/small-mask/chroma buffers for
LaMa and FaceParser; those small fixed-layout buffers are not hidden allocations.
Every size, reservation and storage binding/device limit is checked before image
allocation. Auxiliary mask metadata remains U8 one-channel; the GPU buffer stores
**one u32 per U8 sample**, each 0..255. RGBA8 source buffers store one packed u32
per pixel; linear sources store interleaved vec4<f32>. Upload/expansion belongs
to the caller and is not an implicit CPU preprocessing fallback.

All pixel loops execute GPU compute. CPU work is descriptor/revision validation,
finite validation at the owned input/publication boundary, tiny plans/tickets,
readback and byte/Arc packing. Chroma reference is two floats computed on GPU in
native reduction order. Readback is synchronous; no asynchronous scheduler is
installed. For concurrent work, reserve the sum of live plans and retained tensors.

## Verified and unsupported paths

| TensorModel / path | Independent support | Unverified / remaining work |
|---|---|---|
| SCRFD | native letterbox/direct affine RGB input; finite raw score outputs | actual inference, SCRFD decode/NMS adapter and SDK publication |
| Landmark | native raw RGB and direct affine with black exterior | actual 106-point inference/mapping adapter; legacy direct pm-ai sampling differs |
| Pose | native 640 letterbox and raw finite output | actual YOLO pose inference/decode adapter |
| FaceParser | native 512 RGB standardization; hard RGBA class mask | product SegNeXt ten soft planes/Triangle path is a different contract |
| BodyParser | registered ConvNeXt29 768W x 1024H RGB Triangle; 29-channel 192W x 256H logits and native crop skin mask | whole SDK publication; Sapiens ONNX absent and not substituted |
| LaMa | native 512 image+mask input and restored feathered patch | product conservative max-pool/dilated/zero-masked Triangle pipeline is a different contract |
| RawNindBayer | owned transport validates four-plane input | pixel prepare/gain/finish belong to `aux/raw_denoise`; camera RGB output `[1,3,1024,1024]` retains millionfold nominal gain and MUST NOT be passed through generic abs>65504 cleanup |
| f16 model tensors | explicitly rejected | future typed f16 storage adapter |
| StrokeRaster / legacy RGB8 LamaCompose generators | no AI-region API | not invoked by `runtime/ai_bridge.cpp`; existing painting/repair integration remains separate |
| Other registry/retouch/XSeg/SAM/flow models | no new model IDs or registry | separate input/output contracts and evidence required |

The original native-only run below did not load installed models. Task76's separate
v2 proof runs actual registered ConvNeXt29 on CPU ORT with physical GPU preparation
and mask postprocessing. Reproduce with `python3 ml/tools/verify_body_native_contract.py`;
new evidence is under `ml/qa/wgpu-phase3/body-native-contract/v2-*`, preserving Task72.
No training/download/conversion occurred. This is not full SDK publication acceptance.

## Reproduce and evidence

Run from the repository: `bash ml/tools/verify_ai_region.sh`.
The script builds CPU AOT from the **original local** `ai_host.cpp` and
`source_cache.cpp` using the existing local Halide toolchain. It links the original
`runtime/ai_bridge.cpp` and calls actual AOT pipelines. Older cached CPU archives
were found to contain incompatible Landmark normalization and are not used.
No numerical reference implementation, mocks, model session or remote access is used
by the 44 numerical comparisons. The executor-failure unit test exercises metadata
only and is not included in the numerical comparison count.

Evidence is under `ml/qa/wgpu-phase3/ai-region/`: `verified-report.json`,
`verification.log`, `full-shader-bundle.log`, `reference-sha256.txt`,
`source-shader-sha256.txt`, `comparison-long.png`, `pixel-delta-long.png`, and
individual fixtures/GPU/CPU-AOT outputs. `inspect_ai_region_aot.sh` saves lowered
native statements/assembly for the precision investigations when requested.

Coverage: 18 model-input cases, six direct affine ROI/flip cases, five linear
crop SDR/gray/HDR/NaN/Inf cases, three raw finite score cases, eight parser cases
(including full 512x512 grids, dynamic restoration, class-255 and finite ties),
four LaMa dynamic ROI/soft-mask/cumulative-alpha cases; separate cancellation,
source-swap, supersede, replay, capacity, malformed layout/shape and budget guards.
All seven production WGSL bundles and the entire existing shader directory pass
Naga parsing/validation. Rust files <500, facade <250, WGSL files <350, uniform=96.
