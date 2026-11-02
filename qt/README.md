# PixelMaster Qt6

PixelMaster provides a native Qt6 Widgets desktop UI alongside the existing GPUI
entry point. PixCake's original styles and assets are integrated into the Qt shell;
the deterministic pixel engine remains in Rust + Halide and is exposed through
the native C ABI in `src-tauri/engine/src/capi.rs`. See
[`docs/plans/pixcake-qt-port.md`](../docs/plans/pixcake-qt-port.md) for provenance,
compatibility boundaries and the real workflow checks.

## Fast development build

```bash
# Reuses Cargo, CMake, and the sealed CUDA worker caches.
./scripts/build-qt.sh
./build/qt-build/pixelmaster-qt

# Or keep the existing pnpm habit; package.json has no JS dependencies.
pnpm run qt:run
```

The first native build still needs the Rust engine and a qualified worker. Later
edits to Qt only rebuild the affected C++ objects; edits to Rust only rebuild
the affected Cargo crates. CPU/OpenCL/CUDA AOT generation is a release gate,
not part of every UI iteration.

## Smoke test

```bash
QT_QPA_PLATFORM=offscreen \
  ./build/qt-build/pixelmaster-qt \
  example-arw/DSC08947.ARW --grab build/runtime/qt-frame.png
```

The command opens the pinned RAW through `pm_engine_create` ->
`pm_source_open` -> `pm_engine_load_source` -> `pm_engine_render` and saves a
full UI screenshot.

## UI structure

- `main.cpp` - QApplication entry point
- `MainWindow` - toolbar, central layout, status bar
- `ProjectStore` - versioned `.pmp` list/create/delete/load/import/save while preserving unknown fields
- `panels/GalleryPanel` - dedicated `~/PixelMaster/*.pmp` project manager with open/delete actions
- `panels/CanvasPanel` + `widgets/CanvasView` - real RGBA frame display, cursor-anchored wheel zoom, pan, and zoom-aware Halide resolution
- `panels/AdjustmentPanel` - RGB histogram plus exposure, contrast, highlights,
  shadows, whites, blacks, temperature, tint, and HSL controls
- `panels/LocalTonePanel` - person/background + semantic selector and 12 local controls
- `panels/PortraitPanel` - 25 existing portrait controls in four sections
- `panels/CropPanel` + `widgets/CropOverlay` - source-space crop handles, aspect locks, rotation, straighten, flip, apply/cancel through the existing engine geometry
- `MainWindowEditing` - per-photo persistent undo/redo/history, gesture transactions and editor tool wiring
- `panels/PresetPanel` + `Presets` - shared `.pmpreset` v1 capture, validation, storage and selective application
- `BatchExportJob` + `BatchExportDialog` - cancellable real-app batch JPEG export from private project snapshots
- `panels/FilmstripPanel` - asynchronous RAW/raster thumbnails and photo selection
- `widgets/HistogramWidget` - live RGB histogram from the rendered Qt frame
- `widgets/ResetSlider` - double-click reset slider

The project UI restores global/HSL/local/portrait adjustments per photo and saves edits atomically
after a 500 ms debounce. RAW thumbnail extraction runs through the Rust decoder on
QtConcurrent workers, so project and filmstrip population do not block the GUI thread.

The local/portrait widgets expose only parameters already implemented by Halide or the
landmark warp path. `libpm_ai.so` analyzes the current photo on a single-worker
QtConcurrent queue, uploads face/local semantic masks through checked engine sidecars,
and enables per-face reshape only after analysis succeeds. Set `PM_MODELS` when models
are not in the repository/app `models` directory.

The Export action calls the Rust C ABI for full-resolution tiled Halide rendering
and JPEG encoding; paths must end in `.jpg` or `.jpeg`. It waits for current AI,
custom-mask and geometry tasks before exporting. Qt never reimplements product
image processing. The engine now owns the existing project/history/preset data
models shared by both frontends; Qt uses narrow JSON edit operations for them.

See [`qt-full-editing.md`](../docs/plans/qt-full-editing.md) for native tests,
keyboard shortcuts, source affine handling and verification limits. Release
layout and host ABI requirements are in
[`qt-release-packaging.md`](../docs/plans/qt-release-packaging.md).

Levels, Color Editor, and Color Grading are intentionally removed from both
Qt and the Halide render graph. Their ABI slots remain reserved where required
by the shared render-parameter compatibility contract.
