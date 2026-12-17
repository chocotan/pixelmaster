# Product geometry integration

`WgpuBackend` forwards `RenderBackend::set_warp_field`, `set_geometry_anchors`, and
`render_region_rgba` under its source/metadata transaction lock. The GPU engine
holds the source/sidecar lock for uploads and the complete render. SDK-generated
target anchors and AI flow already include face/pose controls; WarpBuild never
reapplies `AdjustParams`.

The 135 explicitly listed SDK geometry controls are classified `SidecarDriven`
when their base classification is deferred. Non-default controls require a loaded
geometry sidecar. They do not change GPU uniform packing. The caller must upload
new flow/targets when these controls change, just as it owns curve sidecar updates.
`bodyHeight` and `longLegs` keep their existing uniform behavior; the SDK's
`strip_halide_vertical_stretch_if_pose` removes them when pose flow owns stretch.
Unmigrated AI features remain rejected. Tests compare this ownership list directly
with the real SDK packer and audit every serialized adjustment leaf.

Source-owned `WarpRuntime` keeps host data through trim and owns a lazy WarpBuild
pipeline. Dense fields use RG32F in full-source pixel displacement units, accept
1..4096 per axis, require exactly width*height*2 floats, and sanitize NaN/Inf to
zero. Anchor uploads retain native sentinel and finite-or-zero semantics, truncate
to eight 64-row faces like Halide, and build the native ceil(source/4) grid.

All image allocations use TexturePool. During candidate replacement, old and new
textures coexist in its accounting. Scratch/anchor/bounds/uniform buffers add to
all existing sidecar buffer reservations until GPU completion. Host content and
revision publish only after successful construction. Failed uploads retain the
old Warp and its pixels. Aggressive trim drops textures and preserves host content;
successful source replacement resets it. S1 hashes the real texture/revision and
emits warped source-center coordinates for local color, masks and guide sampling.
Only S1 and its descendants become dirty; color-only edits still dispatch S7 alone.

For active portrait blur, `sidecars/person_mask.rs` supplies S1's compact RGBA8 view
of the native 68-channel AI bank. R is max(0,17,34,51), G is channel 11, B=0, A=255.
The existing S1 shader samples this view with nearest source-center coordinates;
coverage or hint above 0.01 selects 1-person coverage, otherwise radial fallback.
Legacy 1/20/48-channel banks do not enable native `local_masks` and retain radial
fallback. They are never interpreted using the four-person 17-channel stride.

The view is first derived/uploaded only when portrait blur needs it. Warm frames
reuse it; only source identity and AI-bank revision invalidate its contents.
Custom banks and curve updates do not rebuild it. Updating an already resident
view reserves old/new mask buffers and pooled image textures concurrently before
publishing either candidate. Failure retains the old bank, texture and revision.
Trim preserves the derived host bytes for reupload; successful source replacement
clears them. Inactive portrait blur has no person-view dependency in the S1 key.

Historical reproduction commands (require the local archived comparison tools and
external reference binaries; these are no longer engine build targets):

```sh
PM_GPU_INDEX=0 bash ml/tools/verify_wgpu_warp_product.sh
PM_GPU_INDEX=0 bash ml/tools/verify_wgpu_warp_regressions.sh
PM_GPU_INDEX=0 bash ml/tools/verify_person_bokeh.sh
PM_GPU_INDEX=0 bash ml/tools/verify_person_bokeh_baselines.sh
```

Historical artifacts: `ml/qa/wgpu-phase1/warp-product/`. The archived product probe
compared the former worker-backed renderer and `WgpuBackend`, including crop/viewport/local-color,
transparent alpha, RAW defaults, clear, source swap and nonfinite cleanup. Its gate
is Max RGB/alpha 1 LSB and RGB PSNR >=54 dB; source-only regressions retain >=65 dB.
The independent operator-level native AOT/JIT grid suite remains at
`ml/qa/wgpu-phase1/warp/`; it does not replace product-level verification.
Person-bokeh artifacts are in `ml/qa/wgpu-phase1/person-bokeh/`, with actual product
reference comparisons for union/hint thresholds, legacy layouts, crop/Warp/viewport,
local color, RAW defaults, trim and source replacement. Its neutral case keeps
65 dB; adjusted cases retain Max 1 LSB / 54 dB. The runner also verifies every
stored source/mask/Warp/output hash through `person_bokeh_probe/check_report.py`.
