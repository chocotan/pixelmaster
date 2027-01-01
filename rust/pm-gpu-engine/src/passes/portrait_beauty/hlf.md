# Prepared RGB8 high/low frequency smoothing

`hlf_math.rs` is an independent scalar implementation of the recovered prepared
RGB8 operators. `composition/hlf.rs` schedules the corresponding production WGSL
stages. `FrequencyPass` consumes that same plan. The prepared RGB8 operators
define the reference output.

The face preset interpolates decomposition radii 3/5/13 at long edges
384/768/2048, low radii 5/20/40, range 15, and divisors 1/2 at 768/769.
Atlas mode resolves each preset against its projected ROI. The Body low band uses the canonical preview scale on large canvases.
Legacy full-frame mode uses canvas dimensions. The Body preset uses
decomposition 3/8 and low radii 8/24 at 768/2048, range 10, and divisors
1/2/2/3 at 768/769/2047/2048. The integer low radius is scaled by
`1 + (low - 0.5)` before division. The decomposition radius rounds to nearest.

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

In the prepared byte path amount maps through (0,0), (0.3,0.5), (1,1).
The base high gain is `((H+H)-1)*S+1`. In legacy mode reconstructed color,
amount and coverage have separate truncation boundaries. The project retains
its six UI controls in 0..100 units, with high neutral at 50.
Body controls remain in the renderer regardless
of installed models. The SDK's historical body model stage retains its ordinal
for cache/dependency compatibility but always receives zero strength, so it
cannot consume high/low or apply the effect twice. Other model routes are unchanged.

Legacy mode computes face and body from the same source, normalizes their
overlap and applies maximum coverage once. It derives `S` from the face-mask
extent (1% maps to 0.3, 5% maps to 0.7, absent face coverage retains 1).
It has no `state318` detail plane.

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

The vertically stacked atlas has Face on top and Body below. Each plane
stores coverage in R, `state318` low-frequency permission in G and a 1-based
owner ID in B. The caller leaves A reserved. When a face skin exclusion is
published, the renderer stores the removed coverage in the internal face
plane's A byte. The face mean uses the original R + A, while reconstruction
and moisture use the remaining R. This keeps the brightness correction
stable outside a protected beard. All face regions run first, followed by
body regions, each reading the previous result.

Face uses `extract_face_roi`, byte decomposition, `surface`,
`reconstruct_byte` and `composite_face_roi`. The SDK excludes the ears and
facial features before feathering, clips to visible skin, pads the mask extent
by 25 pixels and expands it by 1.125. The detected face area supplies `S`.
The LUT lift is applied equally to all three channels to limit color drift.
Only the low band is blended with its original values by G. A positive
high-frequency boost is damped by `1 / (1 + (maxAbsHigh / 18)^2)` against
halos. The reconstructed byte is truncated, then the degree and coverage
are blended before one final round. A zero mask keeps the incoming RGBA bytes.

Body uses the same triangular decomposition, channel histogram, amount curve
and area gain. A body without a linked face uses `S = 1`. Its SDK plane in
`pm-sdk/src/masks/body_hlf.rs` excludes the face, jaw, hair and clothes.
The per-person ROI encloses skin at or above 4, padded by 25 proxy pixels at
the reference scale and expanded by 1.125. Coverage uses the 11 threshold
and an inward-clipped triangular feather of radius 5. The low-band permission
uses 9×9 erosion and triangular blur of radius 11, with the existing smaller
erosion fallback for thin skin. The shoulder arc attenuates coverage once
by up to 70%.

When faces are available only associated owner slots contribute. An image
with no detected faces uses one global body ROI, union coverage and a
single set of means, preserving measured shoulders across the slots.

Body reconstruction in `reconstruct_face_roi` preserves the floating high
residual and uses the fractional per-person luminance offset clamped to
±6 levels. A 5×5 binomial kernel filters the signed low correction, weighted
by the smaller of coverage and low permission. Its tap spacing is the
decomposition radius divided by three and rounded, clamped to 1–3 low-grid
pixels, then projected into the actual output. Streamed mask
and low input windows include two such steps of padding on each side.
Both detail directions taper at weak skin support and strong edges. An existing
ring guard limits low corrections that reinforce edges. The final mask blend
rounds once. An unchanged RGB byte triplet keeps the incoming change marker.
The streamed color planes preserve this marker through extraction, reconstruction
and compositing.

On canvases longer than 2048 pixels, Body uses the same canonical preview
edge as the SDK to resolve its decomposition and low filter grids. Both low
planes are resized to the native ROI before the mean and correction passes.
High detail still comes from that ROI's original pixels, including in a
full-resolution preview. Face scheduling is independent of this cap.
Sidecars without Body planes (`body_planned = false`) keep the legacy full-frame Body path described above.
