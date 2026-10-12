# LightCraft algorithm and preview adaptations

Upstream: https://github.com/storytold/lightcraft

Pinned commit: `b70ae1741e8236757377ca85eecaafb8788a82ab`.
The copied/adapted portions use the upstream MIT license, retained in
`lightcraft-LICENSE-MIT.txt` and included by `scripts/build-gpui.sh`.
Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.

| Upstream source | SHA-256 | PixelMaster owner |
|---|---|---|
| `crates/pipeline/src/colorops.rs` | `8ba34984474db9b4348ddea804f1c5a3e62e1fbfe4f6f5ea5ad033622654051e` | `halide/generator/graph/composition.h`: perceptual saturation, skin-protected vibrance, raised-cosine eight-band mixer |
| `crates/color/src/perceptual.rs` | `64c0f55d2e0266ba09d98d79dee015b970e176bc9c6248ebcd0fcec38d78fcb5` | same: OkLab forward/inverse transforms |
| `crates/pipeline/src/tone.rs` | `b42862a7b4fb2cbf3670ad493366259922bd0eafc6da364dc7266723f0fe6dbb` | `halide/generator/graph/common.h`: short SDR highlight shoulder |
| `crates/preview/src/lru.rs` | `b5aa56e9f872e2c48f0301428a47552c338bc6654dfb76628b39d9dda4df1638` | `gpui/src/thumbnails.rs`: cost-bounded LRU with unused operations removed |
| `crates/engine/src/memory.rs` | `d5017948fa8e977b59469c734495ac1e727243aa526729b9a118db74823297c3` | `pm-render-contract/src/memory.rs`: default budget, shares, urgent/background weighted decode gate |
| `crates/engine/src/media.rs` | `023f6d984b9c5dc495fe8693902420edd79f28788dbd9e4ef13580e4d9999e50` | same: rendered-thumbnail LRU share |
| `crates/ui-egui/src/render.rs` | `c520e2a4a77a737efe27b2edf2629bd3e0abbce0d19c39c65b60d98981ec3876` | same: three-second idle policy; worker serialized reclamation |
| `crates/gpu/src/ctx.rs` | `daa85b18bbe52352b02fa095893d4172029719f5fbaf8bc6c5fa10e68c56f80a` | worker adaptation of safe release after completed GPU work, using existing Halide APIs |
| `crates/gpu/src/lib.rs` | `e8d86e20182f0307c392db1f91deac88e80a4f26167eae3feb03a43763002cbd` | worker adaptation of idle shared-source device release |
| `crates/ui-egui/src/widgets.rs` | `fc73adf1fb3a0355f96c76b07d98c16d3c8cdef65579fc695b198e33b551a81c` | `gpui/src/widgets/reset_slider.rs`: eight-band mixer gradient stops |
| `crates/ui-egui/src/panels/edit.rs` | `e5dc1e4cffa7adc8027c9e1fd65676598b00c2854df403b2959d16822327e9c4` | GPUI three grading wheels, upstream direction/rounding/layout/reset |
| `crates/ui-egui/src/panels/right.rs` | `02e9a2f61b8d437238c3233b38dd3cd8f8618ad9a51100565e9d749bfebe41df` | GPUI crop control order, aspect/custom menu, lock/swap, guides and straighten |
| `crates/ui-egui/src/panels/detail.rs` | `eedc7f2512313854623ec02908eeb632984914416ea5f313346073118aa8c5a4` | GPUI cross handles, outside rotation, double-click completion, modifier straighten |
| `LICENSE-MIT` | `1470a5d44a88a9d385d9530763ea411ca199670d07f561a61d54256323972b92` | `docs/third-party/lightcraft-LICENSE-MIT.txt` |
| `crates/pipeline/src/finish.rs` | `c5fe370bed18e0052060738afaf22930140d7470f3fe473632f8d513467aae09` | `graph/composition.h`, `tone_color.cpp`: four-region parametric curve, HDR/SDR rendition and existing color/effect controls |
| `crates/pipeline/src/spots.rs` | `6d3d3f8371e9f24fcd9b7cb4075bf05c25c56e0336a0beec7f8679e5048b10dd` | `graph/remove.h`: source ranking, Heal/Clone/Remove |
| `crates/pipeline/src/redeye.rs` | `cc22f0cd77d2a97a320a0660699bd65806a4cedb3ab46fcbb7546fc637880d51` | `graph/remove.h`: pupil detection, red/pet eye, catchlight |
| `crates/pipeline/src/visualize.rs` | `854df695831c4694686a69f8a3001b7ea86f3b92978308edb7892c0295b323aa` | `graph/remove.h`: temporary spot diagnostic |
| `crates/pipeline/src/dust.rs` | `0e66442e6eb80668c219616260bc1e050a86f715882b44d2ada49cf753dad68e` | `graph/remove.h`, `gpui/src/remove.rs`: AOT candidate detection and metadata grouping |
| `crates/denoise-core/src/run.rs` | `6f0fa8a5a9e0d5b0a6538d872166c8cbe416ff2f0e84493b5ea6fe2b8307f96c` | `denoise_cache.cpp`, `denoise_bridge.cpp`: Bayer preparation, nominal gain, overlap and highlight protection |
| `crates/denoise-core/src/tiles.rs` | `983749fea5abc8f0bfabc6e50a9a90819e0aa0c7cbdaec2b2985392c9ef27ab5` | `pm-render-contract/src/denoise.rs`: canonical bounded tile geometry |
| `crates/denoise-core/src/known.rs` | `3059d64216ffcee3da38fc6b96eded95db9cc784b98f1434c18874eff27acc66` | `config/model-manifest.json`: user-selected pinned RawNIND weight source and contract |

## Algorithm boundaries

The color math is translated into Halide expressions inside the existing AOT
graph. It adds no runtime Rust pixel pass, wgpu renderer, JIT, or product dependency
on LightCraft. The upstream Rec.2020 transforms are composed with linear sRGB
forward and inverse transforms, preserving signed cube roots and unclamped
intermediate values. Eight band centers and the skin center are generated from
upstream's sRGB HSV -> OkLCh path. Public slider units remain unchanged.

Global HSL, vibrance and saturation now use OkLCh. This intentionally changes
the response of existing nonzero color settings. The existing AI, local-adjustment
and curve ordering is retained, and PixelMaster's RAW default chroma multiplier
is applied after upstream color operations. Existing local HSL is not replaced.
PixelMaster's final sRGB encoding/clamping remains its output boundary; this is
not a claim of full LightCraft pipeline or gamut-map equivalence.

Exposure in both projects is already the scene-linear gain `2^EV`. The upstream
SDR shoulder is adapted after PixelMaster's source-aware exposure compression,
with white-endpoint normalization faded in continuously from EV=0. Applying the short shoulder directly to the
unbounded exposed image would clip source highlights above 1.05; retaining the
source-aware bound preserves highlight separation and source white. Neutral
exposure keeps the existing source look. Contrast, shadow/highlight region
adjustments, camera defaults and AI operations retain their current owners.

`tests/lightcraft_color_contract.cpp` compares eight linear-RGB results against
the unmodified upstream `ColorOps::apply`, converting to and from Rec.2020 using
the upstream matrices. Cases include neutral gray, skin, blue, desaturation,
mixed color controls and three mixer bands. The source program used inputs from
the checked-in cases, `DevelopSettings::default()`, the matching color/mixer
values, `SRGB.to_space(REC2020)`, `ColorOps::new(...).apply(..., 0, 0)` and
`REC2020.to_space(SRGB)`. Thus the reference does not repeat the Halide port.
Tolerance is 0.00002 in unclamped linear RGB, including negative output channels.
The native generator contract separately checks full render behavior,
preview/export agreement, neutral identity, masks, monotonic exposure, grain,
and tiled export. Current AOT pipeline revision is 29, render schema 16,
typed parameter schema 15 and wire contract 7; the fixed parameter bank remains
1792 floats.

The above MIT attribution applies to the adapted denoise preparation/tile math.
RawNIND model weights have their own GPL-3.0 terms and are not included in Git.
They remain `development_only` in PixelMaster's manifest. PixelMaster executes
the model using its existing ONNX runtime and all pixel preprocessing, gain,
development, accumulation and blending in the existing Halide worker; none of
LightCraft's pure-Rust neural runtime or wgpu kernels is imported.

## Resource and response boundaries

LightCraft's cost-budget and per-slot request replacement are adapted to the
existing PixelMaster bridge. The rendered-thumbnail LRU uses upstream's
`min(128 MiB, cache_share / 4)` budget (128 MiB at the default 1.5 GiB budget), accounting
for JPEG bytes plus a conservative 256-square RGBA decode per entry; pending
requests are capped at 32 and failures at 256 entries. GPUI may hold additional
image/texture references; this is not a budget for the whole application.
Filmstrip/gallery items request and touch their thumbnail only when their
prepaint bounds intersect the scroll container's content mask. Offscreen render
reads use peek, and gallery construction no longer queues every project cover.
Elements themselves are still constructed for the whole list; this does not
claim a virtualized UI list or cancellation of already-running decodes.

Following upstream's immutable decoded-source sharing, `ActiveSource.pixels_f16`
is an `Arc<[u8]>`. Source snapshots in preview/export/AI reads retain the same
buffer, instead of copying the full RGBA-f16 allocation on every source clone.
The buffer is copied from the decoded input once at source load; source identity
and transition locks retain their existing meaning. A pointer-identity regression
check verifies sharing and that a snapshot remains readable after its owner drops.

Only the first write into an empty latest-render slot sends a wakeup within each
sidecar-mutation group. Curve/mask/geometry barriers start a new group, and an
older wakeup cannot consume a request requiring a still-queued sidecar mutation.
The 300 ms final-frame deadline survives source-view and analysis notifications;
only an actual new render restarts it. A completed
interactive frame is still displayed while newer work is pending, preserving
continuous feedback. Whole-image previews no longer upscale a smaller source;
native-resolution region rendering remains responsible for zoom detail. Small
images can also finish the existing `--grab` path without waiting for a 4096 frame.

The supplied screenshot informs neutral dark canvas/panel colors only; no
reference image, icon, font or other artwork is copied into the repository.
