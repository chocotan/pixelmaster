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
- `../../render_types/fields.rs` declares the serialized fields shared by projects,
  presets and the GPU adapter. `wgpu_fields.rs` validates native ownership.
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

## Local controls and output

The compact local records preserve dense-bank priority and keep HSL and
curve data separately. SDK-only controls must be consumed before the native
render. [Geometry](geometry.md), [portrait controls](portrait.md) and
[repair](repair.md) have distinct sidecar lifetimes.

The preview, HDR and bounded export adapters share typed frame preparation.
[OutputContract](../../../../pm-gpu-engine/src/export/hdr.rs) validates
the output format, HDR headroom and SDR rendition before rendering. The
encoder publishes a file only after the final ownership and cancellation check.
