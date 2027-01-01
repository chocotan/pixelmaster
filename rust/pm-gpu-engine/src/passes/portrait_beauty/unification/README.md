# Native S3 face/body unification leaf

This module ports `portrait.h::build_native_beauty`'s shared deoil/unification
expression (native stage 7). It is not a complete S3 factory or Product acceptance.
`face_bright` is absent from the GPU control API: native line 1016 fixes
`bright_deg` to zero, and the production `native_enabled` predicate excludes
FaceBright. The native reference varies FaceBright to verify S3 remains unchanged;
actual FaceBright belongs to S4.

## Public import and ordering

```rust
use pm_gpu_engine::passes::portrait_beauty::unification::{
    UnificationParams, UnificationInputs, SemanticPackedMask,
    UnificationByteState, UnificationPlan, UnificationResources, UnificationPass,
};
```

`UnificationParams` has `face`, `body`, and `deoil` slider values. Negative native
values clamp to zero. `TryFrom<&BeautyParams>` consumes `unify[0..2]` and
`repair[2]`, and rejects unrelated active operators in the standalone wrapper.
The private GPU uniform is **864 bytes**.

For a future ordered S3 factory:

1. Quantize the repaired/S2 linear source once and build original-source fine,
   coarse, regional and wide references with the existing Surface strategy.
2. Preserve those references across correction, surface, and water-glow stages.
   `encode_dominant` computes the native 12×12 face/body dominant target into
   2×12 RGBA32F rows and a 2×1 RGBA32F target. It can be computed once and retained.
3. `encode_byte` consumes `UnificationByteState.water_rgb` = native `water_u8`,
   plus the original references and protected native byte masks. It emits
   **`deoil_unif_u8`, RGBA8Uint**. In the local face path a changed RGB byte
   sets A to 255 so the final composition can bypass untouched pixels. This
   internal coverage flag is independent of the original image alpha.
   Deoil is deliberately included
   because `face_highlight::apply_sampled` has no byte store before unification.
   An already rounded/deoiled byte image would change native mixed-control math.
4. Keep this byte output for signed texture → HLFreq → moisturizing → clarity.
   `encode_exit` performs the final byte-to-linear conversion and restores
   `max(original_linear.rgb - 1, 0)` **once**, copying original straight alpha.
   The complete factory must retain the original upstream linear image.

`UnificationByteState.masks` is native `[face, body, pouch, unpatched face]`.
This stage reads only face/body; it neither rewrites nor manufactures the pouch
or inpaint-unpatched masks. Upstream correction keeps their native semantics.
For legacy `faceSkinUniform` playback, the composition also samples the
face plane of the existing HLF atlas when available. This plane isolates
facial skin from neck and organ coverage. The guarded byte kernels clamp
face coverage to that plane and discard values at or below 64/255.
The standalone interface retains its existing mask bindings.
The standalone wrapper uses existing `BeautyInputs.face_mask` (source-space
RGBA8Unorm `[face, protection, body, pouch]`) and original Surface references.
As required by the unchanged BeautyInputs API, source fields are full-canvas
RGBA32Float, RG normalized original-source centers; fields never pass through F16.

`UnificationPass::new` is the **RGBA32Float output factory**. The explicit
`with_output_format(..., Rgba16Float)` variant is diagnostic. Both accept typed
`LinearRgba16` or `LinearRgba32` input. Only the diagnostic final F16 store uses
nearest-even packing; byte state, reductions, source fields and F32 alpha do not.

## Required data and provenance

`UnificationInputs` embeds the unchanged `BeautyInputs`, a measured
`PortraitStatistics` reference, the caller's `expected_key`, source precision,
and optional `SemanticPackedMask`. Body unification requires a real semantic bank;
face-only operation can use measured global statistics without one. Active
operations reject missing statistics, masks, fields, bank, or caller scratch.
Trusted empty coverage and inactive controls return `Bypassed` without allocating
or dispatching; the caller aliases the original input and does not read output.

The pass calls the existing `PortraitStatistics::require_key`: source ID/revision,
source-analysis revision, mask revision, semantic revision, selected face and
original/denoise-blended identity must all agree. Byte state additionally carries
geometry revision. No statistics are inferred from S3 output or replaced with
fabricated zero values. The original-source semantic bank uses four interleaved lanes for small groups
and ROI1 owner rectangles for larger groups, with 17 U8 channels per lane.
The 864-byte uniform holds 50 owner deltas and a global fallback at index 50. Body person
weights are native `max(channel 4, channel 13)` after bilinear sampling in full
source coordinates. Confidence resolves person-weighted measured deltas first,
then measured global deltas, then native GPU dominant CIELAB deltas.

## Physical resources

The diagnostic plan exposes nine physical `allocation_keys` in order:

| Slots | Contents | Size/format |
|---|---|---|
| 0..5 | existing Surface reference pool, with regional/coarse-temp lifetime reuse | six full-canvas RGBA8Uint |
| 6 | dominant rows | 2×12 RGBA32Float |
| 7 | face/body dominant target | 2×1 RGBA32Float |
| 8 | deoil/unification output | full-canvas RGBA8Uint |

Total scratch is **28 × width × height + 416 bytes**. `plan.allocate(device,
&mut shared_pool)` uses actual caller-owned texture budget reservations and rolls
back partial allocations on error. The semantic bank, mask, source fields,
original and output images remain caller-owned sidecars and must be reserved in
the same 384 MiB budget. No internal full-frame allocation occurs. Byte encoding
itself needs only the supplied state and caller output, with one dispatch.
Textures/banks are checked for shape, usage, simultaneous aliasing, storage-buffer
binding size, and device bounds. Whole canvases only: incomplete tiles are
rejected; the original Surface halo and a global dominant reduction are required.

## Reproduce and evidence

```sh
bash ml/tools/verify_portrait_unification.sh
```

All preparation scripts are saved under `ml/tools`; every generated artifact is
under `ml/qa/wgpu-phase2/portrait/unification`. The C++ reference invokes the actual
production graph and `runtime::ensure_portrait_host_analysis`, not the legacy
`enable_portraiture=false` tone formula. Original statistics fixture groups are
reused unchanged; HDR source statistics are remeasured by the same actual native
provider and the existing Rust statistics module. Native helper, provider,
script, binary, source/analysis/mask/semantic/field/reference hashes are recorded.

The integration test imports the public module rather than path-copying source.
It covers 44 native cases ×2 input formats ×2 output formats (176 comparisons),
including degrees and inert FaceBright, four person slots, class 13, global and
low-confidence dominant fallback, 15/16 sample thresholds, denoise, coordinate
flips/subpixel remap, HDR and non-F16-representable alpha. Byte and display gates
remain max ≤1 LSB / PSNR ≥52 dB; bypass/neutral remains ≥65 dB. HDR restoration is
checked bit-for-bit against the actual GPU decode plus exactly one original
residual, without epsilon; F32 alpha is copied bit-for-bit. Complete shaders for
both output formats pass Naga, and private uniform size, stale/missing inputs,
aliases, reuse and one-byte-short/shared-384-MiB budget failures are checked.

Existing 368-case acceptance artifacts and their source files are not modified.
Large-image native parity/performance, expanded tile scheduling, the complete
ordered S3 factory, and Product/SDK wiring remain parent-owned work.
