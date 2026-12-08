# S4/S6 product integration

`WgpuBackend` forwards typed `PortraitParams` companions to Core. The actual order is
S1 → S2 → **pending S3 identity slot** → S4 → S5 → S6 → S7. The independent S3
operators are not chained: the byte-domain single factory is still pending.
`faceBright` remains explicitly deferred pending its focused product case; native
S3 fixes `bright_deg` to zero, while the actual lightness LUT belongs to S4. The
other unconnected S3/AI controls retain explicit rejection.

The shared source-owned portrait store holds the exact RGBA
skin/protection/body/under-eye host `Arc`, its matching packed GPU buffer,
active-face provenance and native 4×17 semantic bank revision. It derives native
source-to-template poses from that same semantic host bank and uses the original
linear F32 source mip with both dimensions ≤512 for `sourceMeanSkin`, before
geometry/S3. The immutable source analysis mip is reused when face selection or
mask revision changes. No absent required statistics, pose or semantic input is
replaced with invented zero data. Missing face masks follow native identity;
active S6 with actual coverage rejects a missing required semantic bank/pose.

A single `LutRegistry` owns the 8 MiB asset reservation. Core checks its stage cache
before preparation. A dirty S4 encodes, **submits and drops its borrowed node**
before S6 prepares. S6 also submits/drops before another frame may mutate the
registry. Stage images are published together only after successful readback;
failed LUT preparation keeps the entire stage graph unchanged (prepared F32 source
mips belong to CoreResources, outside the graph). Uploaded face candidates reserve the coexisting peak
before committing host/GPU/revision. Aggressive trim retains exact host material.

Active prepared portrait coverage uses the native F32 source mip. With S2
bypassed, geometry and tone also retain F32 precision; S4 outputs F32 and S6
accepts F16/F32. This avoids cumulative FP16 rounding at bright-eye/red-eye byte
boundaries. The Phase1 path and S2 operator keep their existing F16 behavior.
New lazy variant constant resources are included in the pool reservation.

Run `bash ml/tools/verify_portrait_product.sh` and
`bash ml/tools/verify_portrait_product_baselines.sh`. All outputs go to
`ml/qa/wgpu-phase2/product`. The product matrix uses the real JPEG and ARW plus a
straight-alpha derivative, with explicitly supplied deterministic source masks
(not an AI-analysis accuracy test), and the current native CPU AOT worker through
`RenderBackend`. Its cases include all S4/S6 controls, local adjustment, Warp,
crop, bokeh and selected-face provenance. The existing independent native S4/S6
tests remain unchanged apart from accepting the F32 sampled input boundary.

## SDK selected-mask boundary

`RenderBackend::set_selected_face_mask_rgba(width, height, rgba, active_face)` now
carries selected-mask provenance through both backends. The SDK uses it during
analysis upload and face-selection changes; the product probe also uses the trait
for selected cases. Halide forwards the already-selected bytes after the shared
integer -1..3 check. Wgpu forwards to its typed source-owned portrait store.
The legacy `set_face_mask_rgba` remains the all-face setter. Invalid, fractional
or non-finite selections are rejected; a mismatched selected mask is not silently
reused for another face. SDK routing and selection validation have regression tests.
