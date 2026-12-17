# wgpu product adapter responsibilities

`WgpuBackend` implements the existing `RenderBackend` strategy and is the default
production backend (`wgpu-backend` remains the compatible feature name). It delegates GPU
allocation, source pixels, node execution and caching to `pm-gpu-engine`; it never
keeps another source pixel vector.

## Modules

- `wgpu_adapter.rs`: product facade, feature validation and the transaction boundary.
- `wgpu_backend/state.rs`: lightweight source metadata, curve points and prepared
  sample-major curve LUT; failed updates never replace accepted state.
- `wgpu_params.rs`, `wgpu_pack_color.rs`: typed mapping using the existing profile,
  crop, calibration, WB, grading and point-color helpers.
- `wgpu_fields.rs`: exhaustive serialized-field ownership, including explicitly
  deferred non-default controls and documented legacy no-ops.
- `wgpu_backend/repair.rs`: existing trait tools and source/repair transaction guard;
  [repair.md](repair.md) documents atlas ownership, epochs, S1 precision and verification.
- `../../curves.rs`: backend-independent curve normalization and monotone Hermite
  evaluation retained unchanged from the original product implementation.

## Source and curve transactions

The adapter state mutex is held from metadata resolution through typed packing and
GPU rendering/readback. Every adapter path acquires this lock before calling the
GPU engine, whose resource mutex is therefore always the second lock.

Source loading validates metadata and tight RGBA-f16 length first. It uploads the
candidate source while holding the transaction lock. Only a successful GPU load
publishes metadata and resets all curves. Failed loading retains the old source,
metadata and accepted curve LUT.

Curve setters validate channel 0..3 and finite control points, use the shared
legacy sorting/reset rules, and build a candidate 256xRGBA sample-major LUT.
Points and LUT are published together only after validation succeeds. Empty or
single-point input resets that channel to identity.

Source metadata accepts the existing SourceMetadata contract: 1000..50000 K and
-200..200 tint. The existing RAW injection and shader clamps are applied later.
Exposure white uses `2^(-(0.7 - clamp(EXIF exposure_bias, -5, 5)))`.

## Local controls and unsupported features

`local_records()` resolves dense-bank priority over legacy scalar controls and
returns canonical mask/semantic/12-value records. The adapter converts them to
native `LocalControlRecord` and calls `render_adjusted_rgba_with_local`. The local
mask setter preserves the existing 1/20/48/68-channel product layouts; the native
engine owns upload, budget accounting, revisions and failed-update rollback.

Local HSL/curves, warp, face masks, custom-mask documents, repair tools and region
rendering have product adapters. Their source/sidecar ownership remains in the GPU
engine. Deferred non-default S3 beauty/AI controls are explicitly rejected by the
field manifest. Nonzero blemish with live portrait masks is also rejected until
the single native S3 factory is accepted; automatic atlas strength alone is wired
through the existing blemish control. HDR-enabled preview retains its SDR rendition
behavior, while HDR export has its separate acceptance work.

## External reference fixtures

The live-worker comparison programs are preserved locally under
`rust/engine/retired/` and are not engine build targets. They require their frozen
external reference binaries and original manifests; old AOT is not evidence of a
new-symbol build. The production engine does not spawn or select a reference worker.

The ignored bounded replay reads the frozen 71-recipe Native matrix from an explicit
`PM_NATIVE_HDR_FIXTURE_DIR` directory. The existing local fixture is:

`ml/qa/wgpu-phase3/portrait-stream/native-product-closure/canonical-stepwise-impact-r16/hdr71`

It compares frozen Native bytes and current same-GPU whole/tiled output. Missing
fixtures are errors, and the replay remains an explicitly invoked GPU test. The
retirement change was checked with CPU tests only; it does not claim a new GPU run.
