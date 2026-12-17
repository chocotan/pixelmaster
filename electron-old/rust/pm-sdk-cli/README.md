# PixelMaster standalone CLI

`pixelmaster` is a headless command-line client of `pm-sdk`. It starts no Electron, Qt or GPUI application. Image decoding, model analysis, persistent cache management, backend selection, rendering and full-resolution export are delegated to `pm_sdk::Session`; this crate implements only argument parsing, JSON input/output and preview-file encoding.

## Build

From the repository root:

```bash
cargo build --release --manifest-path rust/Cargo.toml -p pm-sdk-cli
```

The executable is `rust/target/release/pixelmaster`. It builds the in-process wgpu renderer by default and needs a compatible GPU for probing/rendering. AI models and ONNX Runtime must be installed separately when requested.

## Configuration and recipe

`--config` reads an SDK configuration JSON file. Omitting it uses `SdkConfig::default()`: wgpu rendering without a worker or runtime directory. Those defaults do not discover a repository or mutate environment variables. For reproducible AI use, configure explicit model/cache paths, for example:

```json
{
  "renderBackend": "wgpu",
  "modelsDir": "/opt/pixelmaster/models",
  "cacheDir": "/home/example/.cache/pixelmaster/ai",
  "ortLibrary": "/opt/pixelmaster/runtime/onnxruntime-gpu/lib/libonnxruntime.so",
  "backend": "cpu"
}
```

`renderBackend` defaults to `wgpu`; an explicit value overrides `PM_RENDER_BACKEND`. Explicit `halide` returns a retirement error. `runtimeDir` and `workerPath` are removed and rejected as unknown JSON fields, including `null`. `backend` defaults to `cpu` for analysis, retouch and RawNIND while rendering remains wgpu. Explicit `auto` is preserved and can fail provider calibration/resource budgets; it is not silently rewritten to CPU. Legacy `cuda`, `metal` and `opencl` backend selections return errors.

`--recipe` reads a versioned SDK recipe. Generate a complete default recipe instead of reproducing adjustment defaults in another application:

```bash
pixelmaster defaults > recipe.json
```

The recipe has `version` (currently 1), `params`, `curves`, `localCurves`, and `dcpProfilePath`. JSON property names are camelCase. Edit the generated `params` to select desired effects. Omitting `--recipe` uses the default neutral recipe. The CLI never rewrites the supplied config or recipe.

Input/output paths and the `--config`/`--recipe` filenames are relative to the process working directory. Paths **inside configuration JSON** (`modelsDir`, `retouchModelsDir`, `cacheDir`, `ortLibrary`) are relative to the configuration file's directory. `dcpProfilePath` inside a recipe is relative to the recipe file's directory. The SDK's `SdkConfig::from_file` and `Recipe::from_file` implement those rules, so a configuration can be moved with its runtime assets and used from another working directory.

## Commands

```text
pixelmaster defaults
pixelmaster probe [--config FILE]
pixelmaster analyze INPUT [--config FILE] [--force]
pixelmaster render INPUT --output FILE [--recipe FILE] [--config FILE]
                   [--analyze] [--preview N]
pixelmaster --help
```

### Inspect the configured backend

```bash
pixelmaster probe --config sdk.json
```

Prints the SDK backend identity as JSON. No photograph is required.

### Analyze a photograph

```bash
pixelmaster analyze portrait.ARW --config sdk.json
pixelmaster analyze portrait.ARW --config sdk.json --force
```

`analyze` opens the source and calls the SDK analysis method. Normal analysis can reuse a valid persistent cache; `--force` asks the SDK to regenerate it. The analysis summary is emitted as JSON.

### Export at full source resolution

```bash
pixelmaster render portrait.ARW \
  --config sdk.json \
  --recipe recipe.json \
  --analyze \
  --output result.jpg
```

Without `--preview`, the CLI calls the SDK's full-resolution export method. JPEG export quality is 95. `--analyze` explicitly ensures AI analysis exists before rendering; without it the CLI uses the SDK's normal open/cache-restoration behavior. Recipes that require uncached AI data should be rendered with `--analyze`.

Supported output extensions are `.jpg`, `.jpeg`, `.png`, `.tif`, and `.tiff`, matched case-insensitively. The command emits the SDK export result as JSON.

### Write a bounded preview

```bash
pixelmaster render portrait.ARW \
  --config sdk.json \
  --recipe recipe.json \
  --analyze \
  --preview 2048 \
  --output preview.png
```

The positive integer supplied to `--preview` is passed as both maximum width and maximum height. The SDK determines the resulting aspect ratio and dimensions. The CLI encodes the returned RGBA8 frame and prints `path`, `width`, `height`, `gpuMs`, and `preview: true` as JSON. Preview output encoding uses the `image` crate's format defaults; full exports use the SDK exporter.

Both preview and full export reject the source photograph as the destination, including aliases. A preview creates missing parent directories and encodes into a temporary file in the destination directory. It checks the destination again before replacing an existing output. A failed encode or commit leaves the previous output intact.

## Automation and argument handling

Command results are JSON on stdout; errors are written to stderr and cause a nonzero exit status. SDK diagnostics can also appear on stderr. `defaults` and help do not initialize a GPU or load models.

Unknown commands/options, duplicate options, missing input/value/output, extra input paths, unsupported output extensions, zero/negative/non-integer preview sizes, invalid JSON, missing files and SDK errors fail explicitly. Quote paths containing spaces. Input and configuration paths are retained as native OS paths, including non-UTF-8 paths on Unix.

To process an input filename beginning with a dash, put options first and use the separator:

```bash
pixelmaster render --config sdk.json --output result.png -- -portrait.ARW
```

## Tests

```bash
cargo test --manifest-path rust/Cargo.toml -p pm-sdk-cli
```

The parser tests cover default full export, explicit preview/analysis/config/recipe forwarding, missing/unknown/duplicate arguments, invalid preview dimensions, dash-prefixed inputs, and non-UTF-8 Unix paths. Additional tests validate supported destination formats and reject truncated preview frames before writing any file. Actual model and rendering behavior is tested through the SDK and its configured runtime, not duplicated in the CLI.
