# pm-gpu-engine

The default `pm-engine::WgpuBackend` runs Rust and WGSL rendering in process.
The [engine](../engine/src/backend/wgpu_backend/README.md) and
[SDK](../pm-sdk/src/lib.rs) own the application interfaces. Model sessions run
in `pm-ai`.

- [Device selection](src/context.rs), [texture pool](src/texture_pool.rs),
  [staging ring](src/staging_ring.rs) and [LUT registry](src/lut_registry.rs)
  manage GPU resources.
- `graph/`, `passes/` and `shaders/` define node keys, cached outputs and the
  S0–S7 render stages.
- `sidecars/` and `auxiliary/` supply masks, curves, geometry, repair and
  regional tensor preparation.
- [Bounded export](src/export/README.md) handles source windows, non-local
  checkpoints, tile coverage and temporary storage.

The interactive pool tracks live allocations and evicts idle resources above
a 384 MiB cache watermark. Explicit `TexturePool::new(limit)` pools enforce a
hard budget. Adapter limits still apply to textures, buffers and dispatches.
Host and disk leases have separate accounting. Driver allocations fall outside
the tracked pool.

Float export reads RGBA32F. Preview pixels use straight-alpha encoded sRGB
RGBA8. Unsupported compositions return errors.

Run the library and shader checks from the workspace root with

```sh
cargo test --locked -p pm-gpu-engine --lib -- --test-threads=1
cargo test --locked -p pm-gpu-engine --test shaders
```

Ignored GPU and fixture-dependent cases require separate runs. See the
[public documentation](../../docs/README.md) and
[project directory rules](../../AGENTS.md).
