# Product geometry integration

`WgpuBackend` forwards `RenderBackend::set_warp_field`, `set_geometry_anchors`, and
`render_region_rgba` under its source/metadata transaction lock. The GPU engine
holds the source/sidecar lock for uploads and the complete render. SDK-generated
target anchors and AI flow already include face/pose controls; WarpBuild never
reapplies `AdjustParams`.

The geometry group in the [field manifest](../../render_types/fields.rs)
requires a published sidecar for non-default controls. The SDK uses
`without_fixed_stretch` before entering the backend so the long-leg and
body-height controls already folded into the warp cannot be applied twice.
A raw GPU caller can still request the fixed-band transform directly.

Source-owned `WarpRuntime` keeps host data through trim and owns a lazy WarpBuild
pipeline. Dense fields use RG32F in full-source pixel displacement units, accept
1..4096 per axis, require exactly width*height*2 floats, and sanitize NaN/Inf to
zero. Anchor uploads retain native sentinel and finite-or-zero semantics, truncate
to eight 64-row faces, and build the native ceil(source/4) grid.

All image allocations use TexturePool. During candidate replacement, old and new
textures coexist in its accounting. Scratch/anchor/bounds/uniform buffers add to
all existing sidecar buffer reservations until GPU completion. Host content and
revision publish only after successful construction. Failed uploads retain the
old Warp and its pixels. Aggressive trim drops textures and preserves host content;
successful source replacement resets it. S1 hashes the real texture/revision and
emits warped source-center coordinates for local color, masks and guide sampling.
Only S1 and its descendants become dirty; color-only edits still dispatch S7 alone.

The [person mask](../../../../pm-gpu-engine/src/sidecars/person_mask.rs)
feeds both portrait blur and silhouette reconstruction. Red and green hold
person coverage and the background hint. Blue tracks enclosed gaps. Alpha
selects the reconstruction policy for the current warp. A change in warp
ownership can invalidate this view even when the AI bank is unchanged.
The bounds and render variants use the same coordinate and sampling functions.

See [geometry and liquify](../../../../../docs/technical/geometric-sculpting-and-liquify.md)
for the forward landmark order and the inverse sampler.
