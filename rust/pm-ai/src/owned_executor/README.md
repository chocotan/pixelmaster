# Owned ONNX executor adaptation (Task44)

Enable the optional `wgpu-backend` feature. Existing model constructors and their
private sessions remain unchanged. The default feature list stays empty and the
legacy Halide prepared-executor behavior remains available.

## Public API

```rust
use pm_ai::owned_executor::{OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle};

// Implemented for Scrfd, Landmark106, PoseEstimator, FaceParser,
// BodyParser, LamaInpaint and RawNindDenoise.
let executor: &mut dyn OwnedModelExecutor = &mut already_constructed_model;
let output: OwnedTensorBundle = bridge.execute(&ticket, executor, prepared)?;
```

The re-exported object-safe trait and owned types are the existing GPU bridge
contracts; no second tensor/transaction schema is introduced. A caller that owns
an ORT session directly can explicitly call:

```rust
pm_ai::owned_executor::execute_session(&mut session, expected_model, prepared)?
```

`execute_session` never loads a session or resolves a model path. Production
model constructors still call the existing `pm_session` and manifest validators.
No loader, registry, provider configuration, model name table or preprocessing
math was added or changed. The implementation never converts through sealed
shared-memory tensors. Legacy sealed transport appears only in the separate
legacy adapters and the reference side of parity tests.

Each model's old PreparedModelExecutor and new OwnedModelExecutor implementation
lives in its own private `executor.rs` child module. This gives both adapters
access to the same private session without publishing fields for tests or adding
more executor code to the large body/inpaint source files.

## Contracts and publication boundary

- Call `OwnedPreparedAiInput::validate()` before tensor access or inference.
  Its existing bundle constructor enforces model NCHW dimensions, slots, float
  layout/length, source/request/tensor revisions and finite inputs. Mismatched
  executor models fail before creating ORT input values.
- Single-input models keep the house positional `ort::inputs![value]` binding.
  LaMa binds two slots by the existing `image` and `mask` names. A toy graph
  deliberately reverses declaration order to verify named binding.
- Every actual ORT output dimension converts with `u32::try_from(i64)`. Existing
  TensorSlotDescriptor validation checks rank, nonzero dimensions, byte length
  and shape overflow. All output metadata, types, slot count and combined aligned
  envelope are checked before copying any output tensor into host Vec storage.
- Ordinary output NaN, Inf and values outside +/-65504 are preserved for the
  original GPU postprocess. No cleaning, resizing or normalization happens here.
- RawNIND input remains `[1,4,512,512]`; output must be the only tensor and exactly
  `[1,3,1024,1024]` f32 camera RGB. Non-finite RawNIND predictions are errors.
  Its millionfold nominal gain is preserved, with no abs>65504 cleanup or clamp.
- Output slots are numbered in the existing ORT iteration order and retain the
  prepared transaction's model, request/source/tensor identities and revisions.
- `execute_session` has no access to the active photo or cancellation authority.
  Call it through `HostTensorBridge::execute` to check the live ticket before and
  after inference. Caller integration still owns GPU postprocessing, commit and
  atomic publication under its source/publication guard. This change does not
  publish results or complete SDK/Phase3 acceptance.

## Copies and caller budget

This is **owned in-process transport, not zero-copy**. The caller separately
reserves host/model memory; the GPU region plugin's budget does not include it.

1. The input Arc slice is copied to a contiguous owned ndarray used by ORT,
   matching the existing house input conversion.
2. ORT owns its output tensors and any provider workspaces or device transfers.
3. Output data copies into per-slot Vecs, then into the checked aligned bundle
   Vec; converting that Vec to Arc storage can temporarily require another copy.

For input payload `I` and aligned output payload `O`, allow an additional input
copy of approximately `I` and conservatively two output-host-copy payloads
`2O`, **in addition** to retained input/output bundles and ORT/session/provider
memory. Output metadata is bounded by the existing 32-slot contract. No new
allocation pool, hidden runtime reservation or zero-copy claim is introduced.

Feature forwarding is:

- pm-ai/wgpu-backend -> optional pm-gpu-engine + pm-engine/wgpu-backend
- pm-sdk/wgpu-backend -> pm-engine/wgpu-backend + pm-ai/wgpu-backend
- pm-napi/wgpu-backend -> pm-sdk/wgpu-backend + pm-engine/wgpu-backend

No SDK Rust, engine backend, shared Core, SidecarStore, GPU bridge or GPU root
registration file is modified by Task44. SDK renderer opt-in selection and
selected-face publication are separate parent tasks.

## Task76 native Body contract v2

`TensorModel::input_extent(BodyParser)` now describes the registered ConvNeXt29:
768W x 1024H, input `[1,3,1024,768]`, output `[1,29,256,192]`. Owned packing and
the Body prepared adapter reject obsolete Body512 before ORT. Existing default
`BodyParser::parse_crop` crop/aspect, RGB normalization and weights are unchanged.
The worker's development AOT prototype uses explicit `aot_input_extent`; it is
not a second production model identity. No protocol/transaction fields changed.

Run `python3 ml/tools/verify_body_native_contract.py` for new `v2-*` evidence under
`ml/qa/wgpu-phase3/body-native-contract/`. It repeats seven toys (Body's new native
shape is explicitly a transport toy), four previous real models, FaceSegNeXt22,
LaMa, current ConvNeXt29 owned/prepared/direct all-output equality, physical GPU
Triangle and real source crop mask comparisons, 44 unchanged explicit AOT cases,
and default/wgpu SDK/NAPI builds. Two long sheets show actual input pixels and
mask overlays/deltas, without claiming model accuracy. No Sapiens model is used.
The original Task72 blocked output files and source snapshots remain immutable;
the following section records what that historical version proved.

## Task72 large-model follow-up (historical evidence)

The Task44 table and root `verified-report.json` below describe the original run.
Run `python3 ml/tools/verify_owned_large_models.py <new-run-name>` for a separate,
non-overwriting evidence directory under
`ml/qa/wgpu-phase3/owned-executor/large-models/`. The runner repeats the original
seven toys, four actual weights, lifecycle tests, default/wgpu pm-ai tests and
SDK/NAPI compile checks before adding these explicit CPU ORT checks:

- Original manifest `face_parsing_segnext22.onnx`: all 22 output channels at
  512x512; owned/prepared/direct-ORT bits, descriptors, output names/order and
  finite values. Non-square transaction destinations retain the same tensors;
  incompatible non-square model input is rejected, never resized.
- Original manifest `lama_fp32_512.onnx`: asymmetric rectangular and empty masks,
  reversed input storage slots and reversed oracle named-argument order. Every
  output is compared against both prepared and direct ORT. A changed-mask output
  must differ, while the same mask with reordered storage must remain bit-exact.
- Original manifest `body_parsing_convnext29.onnx`: real 1024H x 768W legacy
  inference is compared against direct ORT. Both actual adapters must reject the
  old512 input at ORT; existing owned input validation must reject native1024.
  This is a proved contract blocker, **not an owned BodyParser pass**.
- Local BiSeNet/ResNet18 face weights are rejected by the unchanged manifest.
  The local-only Sapiens inventory is recorded separately: safetensors are never
  converted or passed off as a manifest-verified Sapiens ONNX model.

Each run pins original model hashes before/after, ORT and test-executable hashes,
source/script snapshots and hashes, exact input fixtures, all output binaries,
per-inference/session timing and Linux process peak RSS. CPU-only evidence does
not accept GPU preprocessing, SDK publication, image accuracy or full Phase3.
No production executor or shared GPU input contract is modified for these tests.

## Evidence and reproduce

Run `bash ml/tools/verify_owned_executor.sh` from the repository. The saved
fixture generator creates tiny local ONNX files (174–2307 bytes), without model
training or downloads. Test-only sessions bypass the production manifest only
for these explicitly labelled toy graphs; production constructors remain gated.

The script runs the default and feature-enabled pm-ai unit suites, seven actual
CPU ORT toy adapters, error/lifecycle cases, four explicitly selected local
manifest-verified weight comparisons, and default/feature SDK+NAPI compile checks.
The feature compile check enables **only the NAPI feature** to exercise forwarding.

| Adapter | Toy ORT / legacy-owned parity | Actual local weight validation |
|---|---|---|
| SCRFD | bit-exact multi-slot f32 output, metadata, NaN/Inf preservation | manifest-verified local 3.2 MiB weights, fixed-input transport parity |
| Landmark106 | bit-exact, checked NCHW | manifest-verified local 4.8 MiB weights, fixed-input transport parity |
| PoseEstimator | bit-exact | manifest-verified local 13 MiB weights, fixed-input transport parity |
| FaceParser | bit-exact | 106 MiB weights not loaded in this scoped run |
| BodyParser | bit-exact native 512 input | 217 MiB model not loaded; direct Sapiens input is 1024 high x 768 wide |
| LamaInpaint | bit-exact named image/mask binding | 199 MiB weights not loaded in this scoped run |
| RawNindDenoise | bit-exact 4-plane/3-channel x2 output and millionfold gain | manifest-verified local 30 MiB weights, fixed-input transport parity and gain retention |

These are tensor transport/session contract tests, **not image accuracy tests**.
Large models are not implicitly loaded together. GPU providers, model image
quality, SDK publication and full Phase3 acceptance are not verified here.

Error coverage includes wrong executor model; source/request/analysis/transform
metadata; missing/wrong input slots/shapes and non-finite input rejection;
negative/zero/oversized/scalar/rank-invalid output shapes; non-f32 output;
excessive output slots; incompatible session input; RawNIND shape/finite errors;
source replacement or cancellation before execution and after an actual ORT run.

`ml/qa/wgpu-phase3/owned-executor/verified-report.json` records exact test/check
results, feature edges, per-model descriptors/transactions, bit-exact output hashes,
copy boundaries and exclusions. Individual `.owned.bin` / `.legacy.bin` pairs,
fixture manifest, existing model manifest digests, logs and source/runtime SHA256
files are retained in that directory. No GPU pre/postprocessing test or product
registration result is relabelled as owned ONNX acceptance.
