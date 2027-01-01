# Owned ONNX execution

The [owned executor](../owned_executor.rs) runs prepared tensors through an
existing ONNX Runtime session. Enable `pm-ai/wgpu-backend` to use it. The
[AI crate](../../Cargo.toml) has an empty default feature set. The
[SDK](../../../pm-sdk/Cargo.toml) enables this feature through its default
`wgpu-backend` configuration.

## Call boundary

Use `HostTensorBridge::execute` with a live ticket and a mutable
`OwnedModelExecutor`. The bridge checks the ticket before and after inference.
The caller owns GPU postprocessing and checks the active source and cancellation
state again under its publication guard before committing a result.

The model adapters keep sessions private. They implement the shared interface
for [Scrfd](../scrfd/executor.rs), [PoseEstimator](../pose/executor.rs),
[FaceParser](../parser/executor.rs), [BodyParser](../body_parser/executor.rs),
[LamaInpaint](../inpaint/executor.rs) and [RawNindDenoise](../denoise/executor.rs).
For mapped bundles, the [prepared tensor interface](../tensor_boundary.rs)
defines `PreparedModelExecutor`, which returns a
`pm_render_contract::SealedTensorBundle`.

A caller that owns the session can use
`execute_session(&mut session, expected_model, prepared)` directly. It must
provide the same ticket checks and any model-specific output validation the
adapter would perform. Session creation, model selection, preprocessing and
publication belong to the caller.

## Tensor contracts

- `OwnedPreparedAiInput::validate()` checks the transaction and input bundle.
  The executor rejects a different model before creating ORT input values.
  Single-input models use positional binding. LaMa binds slots 0 and 1 by
  the names `image` and `mask`.
- `collect_outputs` checks F32 type, rank, dimensions, payload lengths, slot
  count and the combined aligned byte limit before copying any output. Slots
  retain ORT iteration order and the request, source and tensor revisions.
  The [tensor contract](../../../pm-render-contract/src/tensor.rs) allows up to
  32 slots. Generic output packing preserves nonfinite and large values for
  downstream handling.
- The BodyParser v5 adapter requires finite F32 input `[1,3,1024,768]` and
  two finite F32 outputs. Slot 0 carries `semantic_logits [1,29,512,384]`
  and slot 1 carries `task_logits [1,4,512,384]`.
- RawNIND consumes RGGB F32 `[1,4,512,512]`. The executor requires exactly one
  finite camera RGB F32 tensor `[1,3,1024,1024]` and preserves its nominal gain.

## Host memory and checks

Budget the retained input and output bundles separately from ORT workspaces,
provider transfers and GPU region resources. For input payload `I` and aligned
output payload `O`, allow approximately `I + 2O` additional host bytes during
execution. The input becomes a contiguous owned ndarray. Output values pass
through per-slot vectors and an aligned bundle before conversion to shared
storage.

From the workspace root, run the existing executor checks with

```sh
cargo test --locked -p pm-ai --features wgpu-backend --lib owned_executor::
```

Ignored cases require separate local fixtures or model files. Tensor checks
alone do not establish image quality or successful SDK publication.
