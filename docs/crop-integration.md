# Crop integration contract

The independent modules implement metadata geometry, a GPUI transaction panel,
and an uncropped-canvas overlay. They do not modify host state or the Halide ABI.
They are **not active in the application until the following host integration**.

## Required wiring

1. Export `pub mod crop;` in engine/lib.rs and add `pub mod crop; pub mod
   crop_overlay;` in gpui/panels/mod.rs. Replace the panel's path module with
   `pub use pm_engine::crop as model` so host and panel use the same Rust type.
2. Add `#[serde(default)] crop: CropSettings` to the persistent per-photo data and
   editor/render snapshot. Old projects load identity. On load validate both the
   crop and lock; malformed external crop data must report an error, not silently
   change the photograph. UI edits call `constrained`; imports call `frame`.
3. Create `CropPanel::new(SourceSize { width: decoded.width, height:
   decoded.height }, stored_crop, cx)`. Decode already applies EXIF: never rotate
   those dimensions a second time. `SourceSize::from_encoded` is metadata-only.
   Call `begin` when changing photos and cancel any outstanding pointer capture.
4. Subscribe to `CropEvent`: Preview sets transient crop and requests the existing
   sharp interactive render without disk writes; Apply commits one undo step,
   persists and requests final quality; FinishPreview requests final quality
   after slider release/numeric commit without persisting; Cancel restores baseline and exits crop.
   StraightenTool captures two points in normalized uncropped source coordinates,
   then calls `straighten_line`. Enter/Escape shortcuts call apply/cancel only when
   an input is not consuming the key. Numeric fields accept Enter and focus loss.
5. Show `crop_overlay(draft, source)` exactly over the uncropped displayed image,
   excluding letterbox. The tool's background should use the same source-space
   mapping, including AI warp, with output crop disabled. Parent capture routes
   down/move/up even outside the overlay. `hit_test` uses normalized source point,
   displayed image dimensions and 8–10 physical pixel hit radius. Save settings
   and source point at pointer-down. Convert cumulative source delta with
   `source_delta_to_crop(delta, source, start.straighten)`; call `panel.drag` with
   that immutable start. Pointer release schedules final quality. Handle identity
   is in source/crop-frame axes; do not reinterpret it through output flips.
6. `draft.frame(source)` supplies native dimensions, `fit(max_w,max_h)` preview
   size, six affine coefficients and forward/inverse coordinates. Export uses its
   native size before any requested downscale. A cropped preview must carry its
   actual width/height to canvas layout; changing only zoom is not a crop. The
   same settings/frame are used for export, thumbnails and view/ROI mapping.

## Halide production graph patch

Apply `docs/crop-halide.patch` after reviewing it. It changes only the shared
production ToneColor sampling coordinates: both preview/export generator
registrations use this class, and every AI mask, local control, detail guide,
inpaint patch and face mask continues to sample through the existing `full_x/y`
coordinates. It adds no Rust pixel loop and no second render engine.

Reserve render parameter index 1610 (`CROP_ACTIVE`) and 1611..1616
(`CROP_AFFINE`) in pm-render-contract/protocol.rs. Capacity 1792 already fits these
slots; inactive defaults remain identity. In HalideParameterSnapshot's parameter
construction, populate 1610=1 and the six values from `frame.halide_affine()`.
The worker cannot infer source size from AdjustParams alone: compute/store the
frame at the render boundary that already has the oriented source extent, and
pass the crop packet into the parameter snapshot. Bump parameter schema,
render schema and AOT pipeline revision together and rebuild the AOT artifacts
with the existing build script. Do not accept an old manifest with the new schema.

The legacy RenderGeometry generator in render.cpp has no parameter input. It is
a geometry probe, not the ToneColor production crop path. If exposing that probe
with crop enabled, add the same affine inputs and update its native call ABI; it
must not be mistaken for a crop-aware production render.

The existing AdjustParams rotate/zoom/pan/keystone currently are not read by the
production ToneColor graph. Do not silently map rect to zoom/pan. Crop quarter
turns and straighten belong to CropSettings; migrate old rotate only through an
explicit documented conversion. Perspective/lens transformations must compose
after this output-to-source crop mapping before the AI warp, identically for the
preview, export and overlay inverse mapping. Their implementation is outside
these owned modules.

## Coordinate and validation rules

Rect is normalized to the full EXIF-oriented source dimensions in the rotated
straighten frame; rotation is around the full image center. Clockwise output
quarter turns preserve the source selection, swap native dimensions and rotate
the ratio lock with the image. Horizontal/vertical flips act on output axes before
inverse quarter turn and inverse straighten. Crops stay nonempty in 0..1 and all
four inverse-mapped corners stay inside the source. Custom ratios are finite
positive, bounded to 1:100..100:1; straighten is finite ±45°, quarter count 0..3.
Locks describe output pixel aspect, not normalized width/height. `constrained`
shrinks around the center to fit without expanding the prior selection. Drag
resizing retains the opposite edge/corner, clamps by interpolation at the actual
rotated source boundary and has a one-source-pixel minimum at pointer resize.

Coordinates are pixel **boundaries**, so output pixel (x,y) maps through
[(x+0.5)/out_w,(y+0.5)/out_h], then Halide subtracts 0.5 for source sample indices.
Tile origin belongs in output coordinates before normalization. Forward/inverse
ROI and mask tooling must use these same conventions at all render resolutions.

LightCraft source is fixed at b70ae1741e8236757377ca85eecaafb8788a82ab;
adapted files retain MIT attribution, with license text already in
docs/third-party/lightcraft-LICENSE-MIT.txt.

## Verification in the independent worktree

- `cargo test --manifest-path src-tauri/engine/Cargo.toml --test crop_math`: 6 passed.
  Tests iterate quarter turns, both flips, straighten angles, ratio locks and
  all nine drag handles; check EXIF dimensions, inverse round trips, output
  dimensions, parameter float packing and preview/export normalized positions.
- `cargo check --manifest-path gpui/Cargo.toml --test crop_components`: passed.
- `cargo test --manifest-path gpui/Cargo.toml --test crop_components`: 1 passed;
  compiles both real components and verifies rotated/flipped handle hit tests.
- `rustfmt --check` on the five new Rust files: passed.
- `git apply --check docs/crop-halide.patch`: passed against base 68c930b3.

The UI has not been displayed in a running window because host wiring is owned
by the coordinator. No new AOT artifacts were built, and crop-aware production
pixel output/AI preservation requires the integrated Halide regression run.
All tests use synthetic coordinates; no user photos or project files were opened.
