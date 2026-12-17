# Task42 repair boundary regression closure

The independent review was reproduced before production edits using the public
`pm_gpu_engine::aux::repair` API. The original observations remain in
`../component-review/before-fix-probe-results.json` and
`../component-review/before-fix-patch-sweep.txt`.

## Recoverable gather allocation

The legal 2048x2048 visualization plan grants 369,098,888 tracked GPU bytes and
requires a 134,217,728-byte host gather vector. A granted GPU budget does not
promise that host allocation will succeed. `Vec::with_capacity` aborted the
process when the review allocator rejected allocations >=64MiB (SIGABRT/-6).

The production change is `Vec::new` + `try_reserve_exact` with error context.
The already-exact plan reserves the complete count before any push; later pushes
do not request growth. The fault-injection process now returns normally, requires
the error chain to contain `TryReserveError`, and checks that the source epoch is
unchanged. This handles allocator-reported failure; it does not claim protection
from an operating system terminating a process after overcommitting memory.

## Native narrow-feather f32 evaluation

Review radius=10/feather=0.01 produced 12 extra binary alpha pixels; legal feathers
1e-7 at radii 10 and 5 produced RGB errors of 6 and 4 LSB. The old shader allowed
inner-radius contraction/reassociation and used a GPU division without residual
correction. A one-ulp endpoint error is observable because publication alpha is
`coverage > 0`, not an approximate visual mask.

The real dynamic Halide graph lowering is retained as
`../component-review/native-ramp.ramp.stmt`; `ml/tools/repair_ramp_probe.cpp` is the
small source probe. The shader now preserves f32 evaluation of the feather,
inner radius, differences and normalized ratio with explicit fma boundaries and
a quotient-residual correction. The existing ramp helper is fixed in place;
there is no duplicate math implementation, new epsilon, radius cutoff, special
case for a test parameter or changed output threshold. The native denominator
floor remains 1e-6. In particular, native tiny-feather coverage at exactly the
outer radius is preserved rather than being forced to zero.

The 20 original independent-review cases now have zero RGBA byte differences.
The probe records every result, then asserts alpha exactness, Max<=1 LSB and
PSNR>=54dB. The runner requires both subprocesses to exit zero, checks all 20
records again and creates a new source/binary/fixture evidence manifest. It no
longer treats an abort or a statistics-only sweep as success.

## Required final verification

`PM_GPU_INDEX=0 bash ml/tools/verify_wgpu_repair.sh` must pass after the last edit.
It includes the 31 real CPU AOT core cases, nine real production-graph CPU JIT
composition cases, four parent-added source-reader CPU tests, the isolated OOM
injection, all 20 strict review cases and full-directory Naga validation. The
original SDR gates remain Max<=1 LSB / PSNR>=54dB, neutral>=65dB; alpha and
FLOAT32 geometry contracts are unchanged. `acceptance.json` and the logs contain
the final measured results. Two regenerated long images include the core,
composition and review image cases (57 rows; three score cases remain numeric).

`LinearSource::from_reader`, its Slice/Reader implementation and the parent's
original-source S0 pixel reader were preserved. No Core, Sidecar, SDK, backend or
shared root registration was edited for this repair. The plugin still does not
publish state. Native S1 composition remains after geometry/lens sampling and
before S2, interpolating encoded patch bytes before decoding and preserving
manual/AI strength and later-wins semantics.

This closes component-level boundaries on the tested RTX5090/Vulkan device with
real CPU Halide references. Full product wiring (Task40), other GPU vendors,
real-photo corpus coverage, physical driver VRAM and the default-backend switch
remain outside this component acceptance. Production remains Halide.
