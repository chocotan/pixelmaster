# pm-gpu-engine

In-process Rust/WGSL rendering used by the default `pm-engine::WgpuBackend`. This delivery is validated on Linux/Vulkan. Other platforms are unverified; private file-backed export currently requires Linux.

The crate owns GPU context selection, the texture/staging/LUT budget, the S0–S7 render graph, sidecar revisions, auxiliary tools and bounded file export. Public application and SDK contracts belong to `pm-engine` and `pm-sdk`; this crate does not start a rendering worker or run model inference.

- `context.rs`, `texture_pool.rs`, `staging_ring.rs`: device resources and reservations.
- `graph/`, `passes/`, `shaders/`: node keys, transactional cache outputs and compute stages.
- `sidecars/`, `auxiliary/`: masks, curves, geometry, repair and owned regional tensor preparation.
- `export/`: source windows, non-local checkpoints, tile coverage and owned temporary storage.

Interactive rendering tracks live GPU reservations without a fixed total allocation cap; reusable idle textures are evicted above a 384MiB cache watermark, and graph caches retain at most one entry per node. Actual adapter texture, dispatch and buffer limits still apply. Explicit bounded export and `TexturePool::new(limit)` retain their strict budgets; host and disk leases have separate accounting. Driver allocations are outside the tracked pool. Float export uses actual RGBA32F readback; preview pixels remain straight-alpha encoded sRGB RGBA8. Unsupported compositions return errors instead of dropping effects.

CPU checks and shader layout validation can run without a device:

```sh
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --lib -- --test-threads=1
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test shaders
```

Explicit GPU or external-reference tests remain marked as such; ignored tests are not evidence of execution. Private reference bundles, model weights and local validation outputs are not distributed with this crate.

See the [public documentation](../../docs/README.md), [SDK contract](../../sdk/README.md) and [project directory rules](../../AGENTS.md).
