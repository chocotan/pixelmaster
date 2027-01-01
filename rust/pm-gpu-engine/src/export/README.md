# Bounded raster export

## Public integration contract

- `TilePlan::new(canvas, core_edge, halo)` streams a full canvas; `TilePlan::roi(canvas, origin, extent, core_edge, halo)` streams just a bounded ROI while retaining the original canvas coordinates. The default core constant is 2048; `Halo::default()` is the existing contract maximum, 192. `Halo::serial(&radii)` adds sequential filter support, checks overflow, and rejects unsupported radii rather than silently clipping support. Parallel branches must first take their maximum. A nonlocal/global field must be prepared once or handled explicitly, not represented by a guessed finite halo.
- `Tile` carries the existing `RenderRegion`, signed `render_origin`, padded `render_extent`, and `core_offset`. Outer image halo pixels remain outside the canvas; they are not squeezed into the canvas. `RenderedTile::crop` strips the true halo and preserves scalar/alpha bits.
- `SourceDescriptor` retains the existing `RenderExtent`, `ElementType::{F16,F32}`, `SourceEncoding`, and `(source_id, source_revision)`. Source pixels are **straight RGBA**. `SliceSource` borrows the existing host backing and copies only window rows, without decoding, quantizing, changing alpha, or cloning the full source. `SourceReader` allows mapped/file/other host backing without requiring a full-frame `Vec`.
- `AffineSource` accepts the same `[a,b,c,d,e,f]` normalized-canvas-UV to full-source-boundary affine as `GeometryParams`. It computes conservative bounds over the padded output region, includes f32 arithmetic uncertainty, then adds bilinear/Catmull support and clamps source texels to the full source. Rotations, flips, crop/zoom/pan, anisotropic scaling and outside-source footprints are covered. This planner is **affine-only**.
- For lens distortion, keystone, vertical stretch, warp, dispersion, radial blur and bokeh, implement `SourceWindowPlanner::window`. `SourceWindow::from_sample_bounds` takes **continuous full-source pixel-index extrema after all geometry/displacement/effect taps**, then adds interpolation support. Four nonlinear transformed corners are not a conservative bound. `Halo` is output-space filter support; it does not replace source-space displacement bounds.
- `ExportJob::new` accepts a validated [output contract](hdr.rs) and checks the snapshot, source and tile plan. It freezes source, analysis, parameter, AI and sidecar revisions. Tile `generation` is `base.generation + tile.index`, checked for overflow before work. Renderer responses must return exactly that snapshot. Source replacement before/during gather or render aborts before writing that tile.
- `TileRenderer::resources` is a pure preflight declaration; it must not allocate or dispatch. It supplies conservative retained/working GPU and host bytes, upload staging and 0–2 readback slots. `render` receives the typed `TileRequest` and borrowed tight `SourceWindowData`; it returns typed **core-only** `TilePixels`. Use `RenderedTile::crop` when the pipeline reads back the padded region.
- `TileSink::write_tile` is synchronous streaming ownership. Any retained host output or encoder buffering is caller-budgeted. Error propagation leaves a partial sink; the product must write a temporary destination and only commit/rename after `execute` succeeds. This module does not open or overwrite output files.

## Rendering and checks

The [product renderer](product_renderer/README.md) borrows GPU resources
and plans source windows from geometry and filter support. The file adapter
validates the selected format and rendering limits, then passes an immutable
output contract to every tile. RGBA32Float output preserves scene headroom.
The SDR path yields straight RGBA8. For a half-float image, the [precision
helper](../passes/precision.rs) rounds before the storage write.

From the workspace root, run the existing planning and shader checks with

```sh
cargo test --locked -p pm-gpu-engine --test export --test source_window --test shaders
```

Some separate GPU cases require saved input data. The SDK delivery group
checks actual output files and metadata. A memory plan alone does not establish
physical device memory consumption.
