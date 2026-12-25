# Prepared RGB8 high/low frequency smoothing

`hlf_math.rs` is an independent scalar implementation of the recovered prepared
RGB8 operators. `composition/hlf.rs` schedules the corresponding production WGSL
stages. `FrequencyPass` consumes that same plan. The retired Gaussian/sparse
bilateral shader and local Halide beauty builder are not reference outputs.

The face preset interpolates decomposition radii 3/5/13 at long edges
384/768/2048, low radii 5/20/40, range15, and divisors1/2/2/3 at
768/769/2047/2048. Body uses decomposition3/8 and low8/24 at768/2048,
range10, divisors1/2 at768/769. Radius interpolation truncates before the low
curve and divisor; decomposition interpolation adds0.5 before truncation.
The low curve maps0/0.5/1 to-0.5/0/0.5. Project full-canvas dimensions anchor
these curves; the project currently supplies a full-canvas prepared domain,
not the reference pipeline's unclosed photo ROI producer.

The decomposition caps working area at9M and uses even dimensions plus2, RGB8
linear resize, then two integer triangular axes, each divided and truncated
before the next axis. CPU-generated resize coefficient buffers preserve the
binary64 coordinate calculation, binary32 conversion and nearest-even 11-bit
coefficients, including the exact2x downsampling branch. High bytes are
`trunc((src-low)*0.5+128)`, including the observable loss of odd residuals.

The low filter uses an unmasked replicated square window, a separate channel
histogram and ascending-bin float accumulation. It has no spatial Gaussian or
cross-channel color metric. Skin coverage>=200 selects integer before/after
means; if any channel mean differs, all three channels use the natural cubic
restoration LUT targeting`min(before+2,255)`. LUT construction uses CPU binary64
arithmetic and retains LOW8 conversion and the recovered endpoint constant.
The universal packed LUT occupies16MiB; its reservation, integer statistics
images and exact resize buffers are included in the shared budget. There is no
F16 intermediate in HLF.

Amount maps through(0,0),(0.3,0.5),(1,1). High gain is
`((H+H)-1)*S+1`. Reconstructed color, amount blend and coverage blend have separate
truncation boundaries. The project retains its six UI controls in0..100 units
and explicitly maps each to worker floats with`/100`; this does not assert
reference teacher UI-percent equivalence. Body controls remain in the renderer regardless
of installed models. The SDK's historical body model stage retains its ordinal
for cache/dependency compatibility but always receives zero strength, so it
cannot consume high/low or apply the effect twice. Other model routes are unchanged.

The project source-mask sampling, feature protection and normalized world
coordinates remain unchanged. Face and body run independently on one unchanged
source; project overlap normalizes their byte results and applies max coverage
once. For`S`, the current project face-mask bounding extent supplies face area:
1%=>0.3,5%=>0.7; absent face coverage retains1. This is a documented project
geometry mapping, not the original face-box producer. Genuine optional
`state318` detail-permission blending is implemented by the scalar reference;
production omits it because no independently identified producer exists in the
current input contract. Skin coverage is never substituted for that permission.

The linear exit preserves original alpha and mask0 values and restores source
HDR residual once. F32 stays F32. Explicit F16 output uses the existing project
rounding policy. No original ICC, transfer-function or alpha full-photo parity
is claimed.

HLF has global means and resized work domains. The bounded portrait-stream
executor traverses each node's actual original/work/processing extent. Resize
windows come from the same global binary64-derived coefficients, with clamp in
full-domain coordinates before window-origin subtraction. Histogram windows
initialize the same integer bins at each window's first global x; their weights
and floating accumulation expressions are unchanged. No mask gates neighbors.

Before/after byte sums, eligible counts and face bounds accumulate exactly into
full-domain integer row records using bounded spool reads. The production GPU
`mean_finish` performs one global 64-bit-equivalent reduction, and every output
window reads those same means and gain. There is no tile-local q, mean or spline.
The natural cubic LOW8 LUT is resident once per active stream execution. Uint32
statistics, global resize axes and LUT residency enter the existing ledger; the
384MiB limit is unchanged. Intermediate spools retain their real dimensions and
types, including even+2 domains beyond a full-texture adapter limit. Full-canvas
allocation still fails explicitly when its full work texture exceeds the device.

`controls.w` is a runtime positive-zero rounding barrier in every HLF uniform.
The multiply helper must use that uniform as the FMA addend: a compile-time zero
lets the driver fold the multiply and contract a later add across a byte boundary.
CPU topology assertions pin the lane and shader validation pins its use.

CPU tests cover resolved presets, integer axes, odd high bytes, skin threshold,
histogram float order, spline LOW8, permission blending, staged recombination,
all six controls, shared production routing, typed scratch and total budget.
Naga validates the production shaders for both output boundaries and arithmetic
profiles. GPU numerical agreement, full-photo original ROI/mask parity and
runtime performance require separate selected-device testing; no such result is
implied by CPU/source validation.

## Per-person ROI path (Face and Body)

With a Face+Body atlas sidecar (`set_hlf_data(.., body_planned = true)`), both presets run per person through
`extract_face_roi` -> decomposition -> `surface_joint_rgb_1d` -> `reconstruct_face_roi` -> `composite_face_roi`
(`composition/hlf.rs::append_hlf_roi`). The mask texture is vertically stacked: top plane Face, bottom plane
Body (`R` mask, `G` `state+0x318` low-frequency permission, `B` 1-based owner per kind, `A` reserved); the plane is
selected by `FrequencyUniform.region.w` (`hlf_math::mask_plane`). Chain order is every Face ROI, then every Body
ROI, each reading the previous result, so Face+Body can never overwrite one another. Body-specific data
(`pm-sdk/src/masks/body_hlf.rs`): skin minus FaceSkin/AllFace/Hair/Clothes, `>= 11` gate, `tri_blur(5)` feather
(inward-only clip), `state318 = tri_blur(11)(erode_9x9(feather))`, COCO-shoulder collar arc attenuating the mask by
`0.7`, ROI = skin `>= 4` bbox `+-25px` then `1.125x`, `detailScale` from the person's face area (`1.0` when the photo
has no face, encoded as `HLF_NO_FACE_AREA_PCT`). Body tables: decomposition 3/8, low radius 8/24 at 768/2048,
range 10, divisors 1/2/2/3 at 768/769/2047/2048, `resolve_for_roi(Preset::Body, ..)`. Preview/export scale is the
continuous `canvas_scale` anchored to the full-resolution ROI side (no preview-sync upsampling of the high band).
Luma restoration is neutral (`clamp(Yb-Ya, -6, 6)` shift, no per-channel `+2` spline) and the high residual is float.
Sidecars without Body planes (`body_planned = false`) keep the legacy full-frame Body path described above.
