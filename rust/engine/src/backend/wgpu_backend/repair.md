# Repair product integration

The existing `RenderBackend` repair contract is implemented by `WgpuBackend`.
`repair.rs` is the small adapter; `pm-gpu-engine/src/repair_engine.rs` owns GPU
execution and `sidecars/repair.rs` owns the accepted source-space document.
The independent `aux::repair` component remains the sole pixel implementation.

## Source and atlas transaction

Adapter calls hold the existing state lock before acquiring the GPU engine lock.
The engine keeps that lock across prepare, allocation, submission, readback,
GPU error checks and atlas acceptance. Jobs carry the complete source id, source
revision and inpaint revision. A stale job, invalid patch, capacity rejection,
budget refusal or lost device cannot advance the accepted epoch or replace the
accepted host atlas.

The document uses `pm-render-contract`'s existing atlas schema, native rectangle
subtraction, source tile bounds, 16-tile capacity and manual flags. A new atlas
and its metadata are reserved alongside the old GPU buffers before upload. Only
a checked successful upload publishes the new buffers, host bundle and revision.
Automatic-patch replacement preserves accepted manual patches and publishes its
automatic snapshot only after atlas acceptance.

A newly loaded source has revision **0** and **no host atlas**. The first actual
publication advances the revision. Explicit clear and snapshot replay advance it,
including empty clear; the geometry cache uses that real revision. Source swap
resets manual/automatic patches and strength. Aggressive trim drops GPU atlas
buffers but retains the host document; subsequent rendering rebuilds the atlas
without changing its accepted epoch.

Tool sampling borrows `SourcePyramid::pixel` through `LinearSource::from_reader`.
The original decoded/sanitized source's existing F16 host bytes remain the single
source allocation; no full RGBA32 host copy or replacement CPU pixel algorithm is
introduced. The component's exact work plan reserves all gather, scratch, output,
points, uniform and readback buffers against the same texture pool as source,
sidecars, graph textures, staging and immutable pipeline assets. Cache trimming
may free GPU copies while preserving the accepted host source and atlas. Native
source previews use bounded 1024-pixel ROIs without downsampling.

## Native boundary

With active repair, S0 and the existing S1 geometry factory use RGBA32Float. Source
UV fields are RGBA32Float, including the sampled halo. `aux::repair` composes after
S1 geometry/lens/source sampling and before S2; it interpolates encoded patch bytes
before decoding, applies manual strength 1 and automatic strength `blemish/100`,
and retains repair coverage for native support/protection fields. S2 accepts the
unrounded RGBA32 sampled input and preserves its existing explicit-RNE RGBA16
output boundary. No half-rounded scene is passed as an unquantized S1 boundary.

S4 uses the existing F32 factory and S4/S6 cache/LUT submission ownership is
preserved. For transparent sources, the final alpha owner reads authoritative S1
RGBA32 alpha, as native `composition::pack_rgba8` does, so later RGB stages cannot
introduce half-rounding differences into alpha. This is independent of S5/S7 RGB
math. Cached factories are published only after GPU validation; their candidate
asset reservations roll back on failure.

The complete single S3 factory remains separate. Nonzero blemish with live
portrait masks returns an explicit S3 error, including when the S1 atlas exists;
this prevents silently accepting the still-pending native S3 blemish branch.
Source-domain repair coverage is not a substitute for an accepted S3 factory.

## Verification

Run the existing repair product group from the repository root with
`python3 scripts/qa.py products --only repair`. The GPU repair checks also
exercise rollback under a fixed budget and device loss. They require a
selected adapter and are excluded from the default CPU run.
