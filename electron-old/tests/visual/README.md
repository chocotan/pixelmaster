# PixelMaster visual regression tests

This suite turns an approved visual result into an automatic regression gate. It does not add a second renderer: `tonecheck` renders every case through the provenance-verified sealed Halide worker, and `visualcheck` evaluates the resulting lossless PNG frames.

## Privacy

RAW inputs, approved baselines, current renders, difference images, heatmaps, and reports can all contain private photographic content. Keep them outside Git:

- `tests/visual-baselines/` is ignored and stores approved PNGs plus `baseline-manifest.json`.
- `tests/visual-artifacts/` is ignored and stores individual test runs.
- External directories are supported through `PM_VISUAL_BASELINE_DIR` and `PM_VISUAL_ARTIFACT_DIR`.
- Repo-local baseline and artifact paths are rejected unless Git confirms they are ignored.
- Directories are mode `0700`; files are mode `0600` on Unix.

Do not upload failure artifacts to a public CI service. A private corpus should run on a self-hosted runner or use a private artifact store with an explicit retention policy.

## Commands

A visual run always requires the worker and matching canonical AOT authority. Missing variables are errors, never skipped tests.

```bash
export PM_HALIDE_WORKER=/path/to/pm-halide-worker-cuda
export PM_HALIDE_CANONICAL_AOT_DIR=/path/to/canonical-aot
export PM_VISUAL_BACKEND=cuda
export PM_VISUAL_SUITE=tone-core-v1

pnpm test:visual
```

Optional paths:

```bash
export PM_VISUAL_RAW=/path/to/approved-input.ARW
export PM_VISUAL_BASELINE_DIR=/private/baselines
export PM_VISUAL_ARTIFACT_DIR=/private/artifacts
```

The checked-in `tone-core-v1.toml` is bound to the example RAW SHA-256. `PM_VISUAL_SUITE` must be a lowercase identifier; it resolves both `tests/visual/$PM_VISUAL_SUITE.toml` and the matching private baseline namespace. A different input requires a separate reviewed suite rather than silently reusing this baseline.

Dataset licensing and private-corpus selection guidance is maintained in [DATASETS.md](DATASETS.md). PixelMaster never downloads third-party datasets automatically.

## Approving a baseline

Approval is intentional and auditable. It first runs all same-session behavioral assertions, then copies only golden cases from that render session.

```bash
PM_VISUAL_APPROVAL_REASON='Revision 13 tone behavior manually approved' \
  pnpm visual:approve
```

An existing baseline is never overwritten by that command. Reapproval additionally requires both a reason and explicit authority rebinding:

```bash
PM_VISUAL_APPROVAL_REASON='Approved intentional tone algorithm revision' \
PM_VISUAL_REBIND=1 \
  pnpm visual:reapprove
```

The private baseline manifest records input SHA-256, backend, geometry, preset-manifest SHA-256, performance-report schema version, measured `tonecheck` executable SHA-256, worker SHA-256, deterministic AOT manifest SHA-256, schedule revision, source manifest and source hashes. A normal comparison reports harness/worker/AOT/source identity drift but still compares pixels: detecting the effect of a new candidate against the old approved authority is the purpose of regression testing.

## Metrics and artifacts

Golden comparisons hard-fail on dimension changes and report:

- changed-pixel count and maximum per-channel 8-bit absolute error;
- MAE, RMSE, p95 and p99 per-channel absolute error;
- SSIM using non-overlapping 8x8 windows over sRGB-8 Rec.709 luma, `C1=(0.01*255)^2`, `C2=(0.03*255)^2`, and `f64` accumulation; partial edge windows are weighted by their pixel counts;
- CIEDE2000 after standard sRGB transfer, XYZ D65 and Lab D65 conversion;
- p95/p99 using the nearest-rank rule: sort ascending and select one-based rank `ceil(N * p)`.

A failed golden case produces a direct absolute-difference PNG, a fixed DeltaE 0..5 heatmap, and a baseline/current/heatmap triptych. Heatmaps are never normalized per image.

Same-session relational assertions cover exact reset, visible RMSE, mean-luma and luma-standard-deviation changes, source-luma-bin response, linear chromaticity, Laplacian detail energy, and local-mask isolation. Linear chromaticity excludes the quantized-black singularity at or below a linear RGB sum of `0.003`. The local regions reproduce tonecheck's deterministic U8x1 compatibility ellipse and therefore require `ltSemantic` 0 or 2. Outside-mask checks conservatively include only pixels whose complete clipped 3x3 compatibility-coverage neighborhood is exactly zero.

## Automation boundary

The first aesthetic decision for a new feature or intentional rendering change still needs one human approval. Once approved, subsequent regressions, slider direction, reset identity, visible response, color drift, endpoint-region response, and local leakage are automatic. An AI reviewer can triage private diff artifacts, but it is advisory; deterministic thresholds own pass/fail.

## CI tiers

1. Run `cargo test -p pm-engine visual_regression` on every change. These tests need no RAW or GPU.
2. Run `pnpm test:visual` on the qualified CUDA host for tone/detail changes and pull requests that affect rendering. The current `tonecheck` provenance gate accepts the CUDA canonical authority used for revision 13; it is not a claim that CPU or AMD OpenCL visual baselines are currently runnable.
3. Extend visual authority and approve separate CPU and real AMD OpenCL baselines as future work. Existing native behavior and composition contracts continue to cover the portable backends in the meantime.
4. Run each approved private RAW suite separately through `PM_VISUAL_SUITE` on a self-hosted runner.

Baseline images are intentionally not committed. CI must mount the approved baseline tree and private RAW corpus before running the visual gate.
