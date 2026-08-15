# External RAW golden corpus

## Repository example RAW

When the gitignored development sample exists at `example-arw/DSC08947.ARW`, use the checked-in manifest `DSC08947.example-manifest.json` through these stable entry points:

```bash
# About 7 seconds: real LibRaw decode, scene-linear/as-shot/statistics checks.
pnpm test:example-raw

# Full render-release gate: copies the sample into a temporary manifested corpus,
# runs frontend/workspace/release GPU/custom-protocol checks, then emits the
# complete 24-preset visual sweep under build/tonecheck.
pnpm verify:example-raw

# Rebuild only the visual sweep after engine/shader changes.
pnpm test:tone-sweep
```

`PM_EXAMPLE_RAW=/absolute/path/to/compatible/DSC08947.ARW` can override the default location, but the bytes must match the checked-in SHA-256. `PM_TONECHECK_OUTPUT="$PWD/build/<name>"` can choose another private output below `PM_BUILD_ROOT`; paths outside the repository build root are rejected. The full script uses a real copy rather than a symlink because the strict corpus test rejects paths that canonicalize outside the corpus root.

## External corpus

PixelMaster does not commit camera RAW files without a clear redistribution license. CI can mount a private or separately licensed corpus and set `PM_RAW_CORPUS` to its directory.

Required layout:

```text
raw-corpus/
  manifest.json
  camera-a.ARW
  camera-b.DNG
```

`manifest.json` must use the schema shown in `manifest.example.json`. The integration test validates every case's SHA-256, decoder revision, cropped dimensions, as-shot white balance, scene-linear median luminance, and clipped-highlight fraction. A configured directory without a valid manifest or asset fails; it never silently skips.

Generate the measurements for one licensed RAW file:

```bash
PM_RAW_CORPUS=/absolute/path/to/photo.ARW \
  cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine \
  print_raw_golden_manifest_case -- --ignored --nocapture
```

Place the printed case under `cases`, set `decoderRevision` to the current `SOURCE_DECODER_REVISION`, then run the strict gate:

```bash
PM_RAW_CORPUS=/absolute/path/to/raw-corpus \
  cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine \
  configured_raw_golden_corpus_matches_manifest -- --nocapture
```

The example values are placeholders and intentionally do not refer to an unlicensed asset. Manifest tolerances are bounded by the test (`250K`, `5 tint units`, `0.02` median luma, and `0.05` clipped fraction), so a corpus cannot disable drift detection with vacuous values. Keep actual corpus files outside the repository unless their redistribution license is recorded alongside them.

The mandatory render-release entry point refuses a missing or single-file corpus and also runs the production frontend build, workspace tests, release GPU suite, and custom-protocol application build. Model redistribution compliance remains a separate explicit gate through `pnpm models:release-check` because the development manifests intentionally mark third-party weights as `development_only`.

```bash
PM_RAW_CORPUS=/absolute/path/to/raw-corpus pnpm verify:release
```
