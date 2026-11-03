---
title: "Halide-Owned Linux/NVIDIA CUDA Pixel Pipeline - Plan"
type: refactor
date: 2026-08-10
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
execution: code
product_contract_source: ce-plan-bootstrap
deepened: 2026-08-10
---

# Halide-Owned Linux/NVIDIA CUDA Pixel Pipeline - Plan

> **Current runtime note (2026-08-12):** This document preserves the original U1-U8 CUDA qualification plan and its CUDA-specific performance evidence. The shipped Linux runtime now builds three independent stock-Halide AOT workers and selects `CUDA -> OpenCL -> CPU` after a bounded product-level probe. Targets are `host-cuda-cuda_capability_86`, `host-opencl`, and `host`; the later OpenCL compatibility fix replaces native half arithmetic with the official exact Halide float16-to-float32 expansion. CPU functional product smoke is qualified locally. OpenCL artifacts and fallback selection are qualified locally, but AMD hardware qualification still requires a real AMD OpenCL machine; the CUDA 25MP/50ms SLA does not transfer to OpenCL or CPU.

## Goal Capsule

| Field | Decision |
|---|---|
| Objective | Replace PixelMaster's wgpu/WGSL and Rust pixel-processing paths with a stock Halide 21 AOT pipeline for Linux/NVIDIA CUDA. |
| Product boundary | LibRaw remains the decoder. ONNX Runtime remains the neural-network executor. Halide owns every deterministic pixel transform before, between, and after those boundaries. |
| Runtime shape | A dedicated Linux worker process owns the stock Halide CUDA runtime, source buffers, caches, render calls, and final RGBA readback. |
| Compatibility posture | Treat the renderer as a new implementation. Do not require numeric or visual equivalence with the current WGSL output. Preserve the user-facing control vocabulary and project data unless a later product decision changes them. |
| Execution profile | Prove stock Halide 21 CUDA viability first. Then migrate feature groups behind a development-only engine switch. Remove wgpu/WGSL after the Halide path is complete. |
| Stop conditions | Stop before product migration if the official unmodified Halide 21 runtime cannot execute the representative fused CUDA AOT kernel within the U1 latency, launch-count, finite-output, and worker-recovery gates. |
| Tail ownership | This plan owns implementation, verification, deletion of the retired renderer, packaging, and operational documentation. |

## Product Contract

### Summary

PixelMaster will use Halide AOT as its only deterministic pixel-processing implementation. LibRaw will continue to decode RAW files. ONNX Runtime will continue to run face, landmark, segmentation, pose, and inpainting models. Halide host AOT will prepare and postprocess model pixels. Halide CUDA AOT will own interactive rendering, geometric warps, masks, compositing, color, tone, detail, and output conversion.

The product will not share GPU resources with wgpu. The completed product will not depend on wgpu, WGSL, a patched Halide runtime, Halide JIT, or LLVM. A dedicated worker process will contain the stock Halide CUDA runtime so an unbounded stock-runtime or driver wait can be terminated without blocking the Tauri process.

### Problem Frame

The previous plan inserted a Halide tone stage between WGSL pre-tone and post-tone passes. That design required same-device resource import, a maintained Halide runtime patch, cross-owner synchronization, and a WGSL fallback. The user has replaced that requirement with a greenfield Halide-owned renderer.

The current engine spreads deterministic pixel behavior across `src-tauri/engine/src/shader.rs`, `src-tauri/engine/src/lib.rs`, `src-tauri/src/commands/mod.rs`, and image-processing loops in `src-tauri/pm-ai/src/`. A partial port would preserve duplicate algorithms and repeated host/GPU transfers. The new renderer therefore moves the full deterministic pixel chain to Halide while retaining only decode, neural inference, non-pixel orchestration, project state, and encoding in their current owners.

### Primary User

The primary user edits high-resolution Sony RAW photographs on a Linux workstation with a NVIDIA CUDA GPU. The user expects every existing adjustment category to remain available through the current desktop workflow, but accepts a new rendering result and new goldens.

### Key Product Decisions

- **Halide owns the full deterministic pixel pipeline.** (session-settled: user-directed - chosen over a tone-only Halide stage: one renderer should own exposure, white balance, tone, color, detail, geometry, masks, compositing, and output.)
- **LibRaw and ONNX Runtime remain.** (session-settled: user-directed - chosen over replacing decode and neural inference: Halide receives their pixels and metadata but does not replace a RAW decoder or ONNX executor.)
- **The product removes wgpu/WGSL.** (session-settled: user-directed - chosen over shared wgpu/Halide buffers and a WGSL fallback: the renderer is treated as a new Halide implementation.)
- **Use official unmodified Halide 21.** (session-settled: user-directed - chosen over compiling a patched Halide runtime: the build consumes the downloaded official archive and does not patch Halide source.)
- **Do not require old-renderer equivalence.** (session-settled: user-directed - chosen over WGSL differential parity: new invariant, visual-quality, and performance baselines define correctness.)
- **The first release is Linux/NVIDIA CUDA.** Windows, macOS, mobile, WebGPU, Metal, and D3D12 are not first-release targets.
- **Local visual qualification may use Sony-only RAW files.** The gate must not claim cross-vendor coverage.

### Requirements

- R1. Every deterministic operation that reads or writes image pixels after LibRaw decode or around ONNX inference is implemented by a checked-in Halide generator and shipped as AOT code.
- R2. LibRaw remains responsible for RAW decode, metadata, scene-linear sRGB conversion, crop, source encoding, and as-shot white-balance metadata.
- R3. ONNX Runtime remains responsible for model execution, model tensor outputs, NMS, identity reconciliation, and non-pixel landmark geometry.
- R4. Halide host AOT inside the worker owns deterministic model input preparation and pixel-output postprocessing, including resize, normalization, mask conversion, morphology, resampling, stroke rasterization, LaMa patch restoration, and feathered pixel composition. ONNX tensors cross the worker boundary through sealed host mappings.
- R5. Halide CUDA AOT owns source caching, mip and resampling logic, dehaze analysis, warp-field evaluation, inverse warp sampling, masks, portrait composition, exposure, white balance, calibration, global and local tone, levels, curves, HSL, color editing, grading, sharpening, denoise, grain, vignette, and final RGBA8 conversion.
- R6. A parameter update executes one fused parameter-dependent CUDA kernel. Source-dependent, AI-dependent, and geometry-dependent cache kernels may run only when their revision changes.
- R7. Preview and export use the same Halide expressions, parameter schema, color-domain contract, source revision, AI revision, and algorithm revision. Schedules and tile sizes may differ.
- R8. The completed product has no wgpu, wgpu-hal, WGSL shader, or runtime renderer fallback. During migration, the old engine may remain available only through a development switch until U7 removes it.
- R9. The product uses the official Halide 21.0.0 binary archive with exact source commit and archive SHA-256. It does not modify or rebuild Halide source.
- R10. Release packages contain generated AOT objects, generated headers, the minimal stock Halide runtime, and the MIT notice. They do not contain `libHalide`, LLVM, a generator executable, or JIT support.
- R11. The Tauri process remains responsive when the stock CUDA runtime blocks, crashes, or exits. It may restart the Halide worker once per active source. A repeated failure enters a visible `Unavailable` state and returns structured preview/export errors until the user opens another source, restarts the app, or invokes the explicit renderer retry.
- R12. The only normal interactive-render image transfer after source upload is the final RGBA8 preview or export-tile readback. Sealed host mappings at the LibRaw and CPU ONNX boundaries, including model input and output tensors, are allowed and are revision-triggered rather than parameter-triggered.
- R13. Source, AI, geometry, curve, and parameter revisions prevent stale results from publishing. A completed frame is published only when every revision still matches the active snapshot.
- R14. The renderer supports sources up to 100 megapixels with neither dimension above 16,384 pixels. Preview dimensions preserve source aspect while fitting all three bounds: width at or below 4,096, height at or below 8,192, and total pixels at or below 25,165,824. Work outside the source envelope fails visibly; the UI reduces preview backing dimensions to remain inside the preview envelope.
- R15. The public adjustment vocabulary, reset behavior, undo/redo behavior, project persistence, JPEG IPC response, and export commands remain available. Pixel values and old goldens are not compatibility contracts.

### Key Flows

- F1. Opening a photo decodes it through LibRaw or the raster decoder, places source pixels in a versioned shared host mapping, sends the mapping to the Halide worker, builds source caches, and publishes the first Halide preview. The existing photo-loading surface remains active until that preview publishes; `Starting` names worker startup, not a second photo-loading UI.
- F2. Changing a control sends only a parameter snapshot and generation. The worker reuses source, AI, geometry, curve, and analysis caches, executes one fused CUDA render kernel, reads back RGBA8, and returns the matching generation.
- F3. Completing or requesting ONNX analysis sends a sealed source/proxy mapping to Halide host AOT in the worker. The worker returns a sealed model-input tensor, `pm-ai` executes ONNX in the Tauri process, and the model output returns through another sealed mapping for Halide postprocessing. The resulting masks, patches, and sidecars update worker caches without changing source identity.
- F4. Export uses the same Halide algorithm revision and immutable snapshot as preview. It renders full-image-coordinate tiles with declared halos and publishes only the completed encoded file.
- F5. A worker timeout, crash, or protocol failure invalidates in-flight generations, terminates the worker, freezes the last valid frame, and performs at most one cold restart and source replay. While `Restarting`, controls continue to update the latest in-memory snapshot but no render is submitted; export is disabled. When replay completes, only the latest snapshot renders. A repeated failure leaves the editor visibly unavailable without silently switching renderers.

### Acceptance Examples

- AE1. Given a RAW source with as-shot white balance, when its first preview renders, then LibRaw supplies source pixels and metadata and Halide performs all subsequent pixel transforms exactly once.
- AE2. Given a raster source marked gamma sRGB, when it renders with neutral controls, then Halide applies the raster color-domain path and returns finite RGBA8 without treating it as scene-linear RAW.
- AE3. Given a current parameter generation followed immediately by a newer generation, when the older worker response arrives last, then the older frame is discarded.
- AE4. Given new SCHP, face, pose, or LaMa outputs, when the AI revision advances, then Halide rebuilds only the affected AI or geometry cache and the next frame uses the new revision.
- AE5. Given a stock Halide CUDA call that exceeds its deadline, when the watchdog fires, then the Tauri process remains responsive, kills the worker, rejects stale output, and performs no more than one automatic restart.
- AE6. Given a second worker failure for the same active source, when recovery is exhausted, then preview and export return a structured `Unavailable` error. The UI freezes the last valid frame, disables pixel-adjustment and export controls, shows the compact Chinese failure state, and offers a `重试渲染器` control. That control starts one fresh worker attempt and replays the current source without granting another automatic restart if the attempt fails.
- AE7. Given a 4688x7028 Sony RAW, when preview and full export use the same snapshot, then the output has no tile seam, mask leak, non-finite pixel, or mismatched parameter revision.
- AE8. Given a release build, when native dependencies and symbols are inspected, then generated AOT and the minimal runtime are present while wgpu, WGSL, libHalide, LLVM, and JIT artifacts are absent.

### Success Criteria

#### Functional and Invariant Gates

- Every current control category has one Halide owner before `src-tauri/engine/src/shader.rs` is removed.
- Neutral parameters produce finite bounded output and preserve alpha semantics.
- Exposure and monotone tone controls remain directionally monotone on synthetic gray ramps.
- White balance and calibration preserve a neutral axis when their effective transforms are neutral.
- `saturation = -100` produces neutral chroma even when vibrance and dehaze are enabled.
- Masked operations never affect pixels outside the declared mask plus documented feather or filter halo.
- Curve, levels, HSL, color-editor, grading, portrait, warp, inpaint, detail, denoise, grain, vignette, and dehaze tests assert new behavior directly rather than comparing with WGSL.
- Preview and export carry matching source, AI, geometry, curve, parameter, schema, and AOT revisions.

#### Visual Quality Gate

Visual qualification uses at least 12 private Sony RAW files and the existing 24-preset sweep structure. Inputs, absolute private paths, generated images, manifests containing private paths, and benchmark outputs remain outside Git.

Reviewers inspect default, moderate, extreme, subject-local, background-local, portrait, warp, inpaint, dehaze, detail, color-editor, grading, calibration, denoise, grain, and vignette cases. A release is blocked by repeatable halos, tile seams, mask leakage, non-finite pixels, destructive skin hue shifts, broken neutral controls, clipped alpha, or unusable interaction. The gate judges the new Halide output on its own quality. It does not compare against WGSL parity.

#### Performance and Memory Gates

- A 512x768 warmed parameter render on the reference RTX 5090 has p95 at or below 16.7 ms and p99 at or below 33 ms from worker command receipt to RGBA8 readiness.
- A 2,048-pixel-wide warmed preview has p95 at or below 33 ms.
- The largest eligible preview has p95 at or below 50 ms and conforms to the R14 width, height, and total-pixel bounds.
- One parameter render emits one parameter-dependent CUDA kernel launch. Transfer commands and revision-triggered cache builds are counted separately.
- Stock-runtime kernel submission overhead is recorded separately and remains below 1 ms p99 for the representative fused launch on the reference GPU. Device synchronization includes kernel completion and is reported separately from DtoH readback.
- First-source cache construction has p95 at or below 300 ms after AOT and driver warmup. First interactive output is available within 2 seconds after decode, excluding explicitly requested ONNX analysis.
- Final preview readback has p95 at or below 4 ms for a standard 4096x2731 preview and at or below 12 ms for the 25,165,824-pixel envelope maximum. Each record separates kernel submission, `cuMemcpyDtoH` or `cuMemcpyDtoHAsync`, `cuStreamSynchronize` or `cuCtxSynchronize`, host-buffer readiness, and worker IPC.
- Parameter-generation-to-canvas-publication p95 is at or below 33 ms at 512x768, 67 ms at a 2,048-wide preview, and 100 ms at the largest preview envelope. The record separates worker queueing, Halide work, readback, JPEG encode, Tauri IPC, `createImageBitmap`, and canvas draw.
- A 4688x7028 export completes within 15 seconds p95 on the reference system.
- Preview commands use one 250 ms monotonic deadline after warmup. Worker startup/GPU probe, source-cache, and AI/geometry-cache commands each use 2 seconds. Export uses one 5-second deadline per tile. Graceful shutdown has 2 seconds before `SIGKILL`; a deadline includes every stock-runtime wait and IPC step for that command.
- Preview device memory for a 33MP source remains at or below 1.5 GiB. Tiled 100MP export remains at or below 2.0 GiB device memory.
- No parameter update allocates a new full-size source, mip pyramid, mask set, or warp field.
- Fifty open/render/close cycles have zero warm steady-state allocation slope after cache high-water stabilization.

#### Reliability and Release Gates

- U1 proves that the unmodified official Halide 21 archive can generate, link, and execute the representative CUDA AOT pipeline on the reference GPU.
- A CPU target, unspecified backend, wrong archive hash, wrong generator hash, wrong target string, or wrong object hash cannot pass the CUDA gate.
- A worker crash, protocol corruption, deadline breach, and simulated hung call leave the Tauri process and UI responsive.
- One worker restart replays source and current sidecars without publishing a stale frame.
- Release inspection finds no wgpu, WGSL, libHalide, LLVM, or JIT dependency.
- Detailed performance logs remain opt-in through `PM_PERF_LOG=1`.

### Scope Boundaries

#### In Scope

- Official Halide 21 host and CUDA AOT generation.
- Dedicated Linux Halide worker process and versioned IPC.
- Shared host mappings for source input and final output.
- Halide implementations of all current deterministic pixel operations.
- New algorithm and schedule design without WGSL equivalence constraints.
- Tiled preview/export, worker recovery, packaging, tests, and Sony RAW qualification.
- Removal of wgpu, pollster, WGSL shaders, and obsolete Rust pixel loops after ownership is complete.

#### Deferred

- Cross-vendor RAW qualification beyond Sony.
- AMD and Intel enablement beyond capability probing and explicit allowlisting.
- Windows, macOS, mobile, WebGPU, Metal, and D3D12.
- Replacing LibRaw.
- Replacing ONNX Runtime or retraining models.
- Moving JPEG compression into Halide.
- Calendar-based automatic benchmark infrastructure.

#### Out of Scope

- Patching or rebuilding Halide source.
- Sharing wgpu buffers or devices with Halide.
- Retaining a WGSL product fallback.
- WGSL/Halide numeric or visual differential parity.
- UI redesign or internationalization refactoring.
- AI denoise.

### Dependencies and Assumptions

- The official archive is `Halide-21.0.0-x86-64-linux-b629c80de18f1534ec71fddd8b567aa7027a0876.tar.gz` with SHA-256 `b56139ddc5d863486b9b339e1c9b7cc3f6aadd4dd8a2eff2202e79ca68706091`.
- The local complete archive may be supplied through `PM_HALIDE_ARCHIVE`. `PM_HALIDE_ROOT` may instead reference an extracted directory produced from that exact archive; the build validates bundled header, library, tools, version, and file hashes against the manifest. Exactly one input is authoritative, and no local absolute path is committed.
- Halide source commit `b629c80de18f1534ec71fddd8b567aa7027a0876` identifies v21.0.0. Source is documentation input only and is not built or patched.
- The reference GPU is an NVIDIA GeForce RTX 5090 with driver 610.57.04 and compute capability 12.0. The pinned Halide target emits `sm_86` PTX that the allowlisted driver JITs for this device. Passing this tuple does not enable other tuples.
- Stock Halide 21 CUDA returns asynchronously from a kernel launch and synchronizes `copy_to_host` through `cuStreamSynchronize()` or `cuCtxSynchronize()`. Process isolation and fixed command deadlines are required because an in-process driver call cannot be cancelled safely.
- The checked-in U1 resource contract is `src-tauri/pm-halide-worker/halide/resource-budget.toml`. It caps the representative pipeline at 16 device-buffer arguments, 64 KiB fixed metadata sidecars, a 2048x2048 RGBA8 inpaint atlas, 32-pixel neighborhood halo, 96 sampled values per output, 64 independent parameter branches, 32 KiB shared memory, 8 MiB generated PTX, and 16 MiB AOT object size.
- The Tauri/WebKit process consumes JPEG bytes through the existing IPC contract. Final RGBA8 readback and Rust JPEG encoding remain valid boundaries.
- Private Sony RAW files remain in a local, Git-ignored dataset directory and never enter Git or `PM_BUILD_ROOT`.

### Product Contract Preservation

Changed by explicit user direction on 2026-08-10. The prior tone-only R1-R13 contract, patched-runtime requirement, shared-wgpu architecture, WGSL fallback, and parity gates are superseded. This plan's R1-R15 are the only live Product Contract IDs for the new renderer.

## Planning Contract

### Key Technical Decisions

- KTD1. **Consume the official Halide archive without rebuilding Halide.** The build verifies the exact archive name, v21 source commit, SHA-256, Halide version, generator sources, target string, schedule revision, object hashes, one `host-cuda-cuda_capability_86` minimal-runtime hash, and MIT notice. Host-scheduled and CUDA-scheduled `no_runtime` objects link into the worker against that single runtime. Generator compilation may use a pinned build image, but Halide source compilation and runtime patches are forbidden. Governs R9 and R10.
- KTD2. **Isolate all Halide execution in one worker process.** The worker exclusively owns the single stock `host-cuda-cuda_capability_86` runtime, host AOT calls, CUDA context, device allocations, caches, CUDA AOT calls, and final readback. The Tauri process owns lifecycle, monotonic deadlines, restart policy, and user-visible error state. Deadlines are 2 seconds for startup/probe and revision-triggered cache work, 250 ms for warmed preview, 5 seconds per export tile, and 2 seconds for graceful shutdown before `SIGKILL`. This bounds an unresponsive stock CUDA runtime or driver synchronization call without sharing GPU objects. Governs R11 and R12.
- KTD3. **Use a sealed, versioned Linux process protocol.** A private `SOCK_SEQPACKET` socketpair preserves message and `SCM_RIGHTS` descriptor association. The source owner creates `memfd` mappings with `MFD_CLOEXEC|MFD_ALLOW_SEALING`, writes and unmaps them, then applies `F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_WRITE|F_SEAL_SEAL` before transfer. The worker creates and seals completed output/tensor mappings before returning them. Receivers verify seals, exact `fstat` size, checked dimensions/stride/byte math, schema, generation, and descriptor count before read-only mapping. Sender and receiver ownership, ACK-close order, restart-retained replay descriptors, source replacement, and process-exit closure are defined by the protocol crate. `halide_buffer_t` never crosses the boundary. Governs R11-R13.
- KTD4. **Schedule host and CUDA AOT inside the worker by data ownership.** Host-scheduled AOT handles deterministic pixel transforms at LibRaw/ONNX host boundaries using sealed mappings. CUDA-scheduled AOT owns interactive caches and rendering. Tauri commands orchestrate the worker-to-ONNX-to-worker tensor exchange. Non-pixel NMS, identity, landmark geometry, state orchestration, and JPEG compression remain Rust. No Halide runtime links into the Tauri or `pm-ai` process. Governs R1-R5.
- KTD5. **Use revisioned persistent caches.** Source, source-analysis, AI, geometry, curve, and AOT revisions key independently allocated worker resources. Parameter changes upload only a bounded parameter snapshot. Governs R6, R7, and R13.
- KTD6. **Fuse the parameter-dependent render against a numeric resource contract.** One Halide generator defines the complete parameter-dependent expression and one CUDA schedule produces one steady-state kernel launch. Source, AI, and geometry cache generators run only on revision changes. `resource-budget.toml` fixes U1 at no more than 16 device-buffer arguments, 64 KiB fixed metadata, a 2048x2048 inpaint atlas, 32-pixel halo, 96 sampled values per output, 64 independent parameter branches, 32 KiB shared memory, 8 MiB PTX, and 16 MiB object size. U1 exercises 512x768, 4096x2731, 4096x6144, and 2048x8192 extents. Every later feature unit reruns launch-count, resource-budget, object-size, and latency gates; a required budget increase is a new stop/go decision, not silent drift. Governs R5 and R6.
- KTD7. **Replace the WGSL uniform with a versioned Halide schema.** Keep `AdjustParams` as the public control vocabulary, then convert it into a new typed parameter snapshot with bounded curve, face, mask, patch, and geometry sidecars. The 848-byte WGSL ABI is retired and does not constrain layout. Governs R13 and R15.
- KTD8. **Keep one explicit color-domain contract.** RAW enters as scene-linear sRGB with as-shot metadata. Raster input carries gamma-sRGB encoding. Halide performs every decode/encode boundary explicitly and writes final unpremultiplied RGBA8 sRGB. Governs R2, R5, and R7.
- KTD9. **Use one algorithm with schedule-specific preview and export.** Preview uses one tile whose dimensions preserve aspect while fitting width 4,096, height 8,192, and 25,165,824 total pixels. Export uses full-image-coordinate strips with a declared maximum 32-pixel halo and overlapping recomputation. Grain and coordinate-sensitive operations use global coordinates. Governs R7 and R14.
- KTD10. **Fail visibly instead of switching renderers.** Worker state is `Starting`, `Ready`, `Rendering`, `Restarting`, or `Unavailable`. `Starting` is covered by the existing photo-loading surface; `Ready` and `Rendering` add no badge. `Restarting` freezes the last valid frame, accepts controls into a latest-only snapshot, and disables export until replay completes. After a repeated failure, `Unavailable` freezes the last frame, disables pixel-adjustment and export controls, shows a compact Chinese reason, and exposes `重试渲染器`. The explicit retry performs one fresh worker attempt without another automatic retry; opening another source or restarting the app resets the one-automatic-restart allowance. Governs R8 and R11.
- KTD11. **Migrate by ownership, then delete the old engine.** A development-only engine selector allows implementation to land in bounded units. It is not a runtime fallback or release feature. U7 switches the product to Halide, removes the selector, and deletes every retired wgpu/WGSL/Rust pixel owner. Governs R1 and R8.
- KTD12. **Qualify the new renderer directly.** Existing tests may supply inputs and assertion patterns, but obsolete WGSL ABI and pixel goldens are replaced. New invariants, visual review, worker fault tests, memory accounting, and AOT identity are authoritative. Governs R15.
- KTD13. **Allowlist exact runtime tuples.** The first release enables only measured Linux/NVIDIA CUDA GPU, driver, AOT, runtime, and source-envelope tuples. The worker sets an explicit `HL_GPU_DEVICE`, then U1 attests the selected NVIDIA device name, UUID, compute capability, driver, generated PTX target, and successful driver load before publication. Governs R9, R11, and R14.
- KTD14. **Preserve the worker topology and modularize only the generator graph.** The `photo-manufactura` operation-stack architecture is study-only: its in-process JIT, OpenCV hybrid stages, CPU fallback, unpinned multi-backend selection, planar/interleaved copies, boolean cache, and untiled export conflict with KTD1-KTD6 and KTD9-KTD13. U6 keeps the current worker/protocol/runtime/build topology, but splits the growing render expression into stateless compile-time graph modules owned by one top-level fused generator. Parameter-independent neighborhood analysis becomes revisioned cache AOT; parameter-dependent composition stays one manually scheduled CUDA launch. Exact Halide v21 app sources may be adapted for bounded algorithms, CMake idioms, and tests only when their license/provenance is recorded, their API exists in stock v21, and the adaptation preserves the fixed target, resource contract, and no-JIT package. Autoscheduler, extra release targets, runtime fallback, and app driver layers remain out of scope. Governs R1, R5-R10, and R13-R15.

### High-Level Technical Design

#### Process Topology

```mermaid
flowchart LR
  UI[React editor] --> CMD[Tauri commands]
  CMD --> ENG[pm-engine client]
  ENG --> RAW[LibRaw or raster decode]
  CMD <--> AI[pm-ai ONNX Runtime]
  RAW --> MEM[sealed source memfd]
  ENG --> WORKER[pm-halide-worker]
  MEM --> WORKER
  WORKER --> HOST[Halide host-scheduled AOT]
  HOST --> TENSOR[sealed model tensor memfd]
  TENSOR --> AI
  AI --> RESULT[sealed model output memfd]
  RESULT --> HOST
  HOST --> CACHE[source and AI caches]
  CACHE --> RENDER[one fused Halide CUDA render]
  RENDER --> OUT[sealed RGBA8 output memfd]
  OUT --> JPEG[Rust JPEG encoder]
  JPEG --> UI
```

#### Worker Sequence

```mermaid
sequenceDiagram
  participant E as Engine client
  participant W as Halide worker
  participant H as Stock Halide CUDA
  E->>W: OpenSource(sealed source fd, source revision)
  W->>H: Upload source and build source caches
  E->>W: PrepareAiInput(source/proxy revision)
  W-->>E: Sealed model-input tensor fd
  E->>E: Run ONNX through pm-ai
  E->>W: PostprocessAiOutput(sealed output fd, AI revision)
  W->>H: Execute host AOT and rebuild changed AI cache
  E->>W: UpdateSidecars(geometry/curve revisions)
  W->>H: Rebuild changed caches only
  E->>W: Render(parameter generation)
  W->>H: Execute one fused parameter kernel
  H-->>W: Complete and copy RGBA8 to a worker-owned mapping
  W-->>E: Sealed output fd, frame metadata, and matching revisions
  alt deadline, crash, or protocol fault
    E->>W: terminate
    E->>E: invalidate generations and restart once
  end
```

#### Pixel Ownership

| Boundary | Owner | Halide target | Notes |
|---|---|---|---|
| RAW decode and metadata | LibRaw through `pm-engine` | None | Produces scene-linear sRGB and as-shot metadata. |
| Raster decode | `image` crate through `pm-engine` | None | Produces gamma-sRGB input with explicit encoding. |
| ONNX tensor image preparation | Halide host AOT in worker | Host schedule in `host-cuda-cuda_capability_86` runtime | Returns a sealed model-input mapping to `pm-ai`. |
| ONNX model execution | `pm-ai` / ONNX Runtime | None | Neural inference only. |
| ONNX pixel-output postprocess | Halide host AOT in worker | Host schedule in `host-cuda-cuda_capability_86` runtime | Receives sealed model output; owns argmax, masks, morphology, resize, patch restore, and feather. |
| Landmark identity and geometry | Rust | None | Non-pixel points and revision identity. |
| Source, AI, warp, and analysis caches | Halide worker | CUDA | Rebuilt only on matching revision changes. |
| Interactive and export pixels | Halide worker | CUDA | One algorithm, schedule-specific extent and tiling. |
| Final RGBA8 readback | Halide worker | CUDA to host | The one normal post-upload image transfer. |
| JPEG encoding and IPC | Rust and Tauri | None | Compression and transport are not pixel adjustment owners. |

#### Generator Composition

```mermaid
flowchart LR
  SRC[revisioned source cache] --> GUIDES[parameter-independent guide caches]
  AI[revisioned AI and sidecars] --> FUSED[one top-level render generator]
  GUIDES --> FUSED
  PARAMS[typed parameter block] --> FUSED
  FUSED --> TONE[pointwise tone and color graph]
  TONE --> DETAIL[bounded detail and denoise graph]
  DETAIL --> PORTRAIT[portrait and patch composition graph]
  PORTRAIT --> FINISH[grain, vignette, encode, packed RGBA8]
  FINISH --> PREVIEW[manual preview schedule]
  FINISH --> EXPORT[manual export schedule]
```

Graph modules contribute `Func` and `Expr` definitions at generator compile time; they are not standalone runtime pipelines. The top-level output remains the only parameter-dependent realization. Guide-cache AOT calls occur only when their owning source or sidecar revision changes.

### Output Structure

```text
src-tauri/
  pm-render-contract/
    Cargo.toml
    src/lib.rs
    tests/protocol_contract.rs
  pm-halide-worker/
    Cargo.toml
    build.rs
    src/main.rs
    src/runtime.rs
    src/worker.rs
    tests/worker_smoke.rs
    halide/
      CMakeLists.txt
      aot-manifest.toml
      resource-budget.toml
      generator/
        pm_generators.cpp
        source_cache.cpp
        ai_host.cpp
        warp_cache.cpp
        render.cpp
        tone_color.cpp
        graph/
          common.h
          detail.h
          portrait.h
          composition.h
      schedule/
        preview.h
        export.h
      upstream-sources.toml
      runtime/
        generated/
      tests/
        generator_contract.cpp
  engine/
    src/halide_client.rs
    src/halide_engine.rs
    src/halide_params.rs
    src/bin/halidecandidate.rs
    src/bin/halidebench.rs
    src/bin/selftest.rs
    src/bin/tonecheck.rs
    tests/halide_aot_contract.rs
    tests/halide_render_contract.rs
    tests/halide_source_contract.rs
    tests/halide_sidecar_contract.rs
    tests/halide_color_contract.rs
    tests/halide_tone_contract.rs
    tests/halide_portrait_contract.rs
    tests/halide_detail_contract.rs
    tests/halide_composition_contract.rs
    tests/halide_export_contract.rs
scripts/
  build-halide-pipeline.sh
  verify-halide-aot.sh
  verify-halide-candidate.sh
  verify-halide-release.sh
  verify-example-raw.sh
  verify-release.sh
docs/
  halide-pixel-ownership.md
```

Generated object files and private benchmark output live under Cargo build output or the repository-local, Git-ignored `PM_BUILD_ROOT`. They are not committed.

### Sequencing and Proof Direction

1. Prove the exact official archive, stock runtime, worker isolation, selected GPU, representative fused launch, and AOT identity before porting product features.
2. Establish the process protocol and output contract before replacing `Engine` internals.
3. Move source and ONNX-bound pixel preparation before interactive feature groups so later stages consume one Halide-owned contract.
4. Establish source, AI, geometry, curve, and warp caches before the fused render accumulates all features.
5. Add pointwise color and tone before neighborhood and portrait features. Rerun launch-count and latency gates after every feature group.
6. Before U6 algorithms expand the fused expression, extract stateless graph modules under the same top-level generator and add a structured upstream provenance ledger. Adapt only exact Halide v21 algorithms that survive the one-launch, halo, layout, and resource contracts; keep expensive parameter-independent analysis in revisioned cache generators.
7. Add export tiling and fault recovery before removing the old renderer.
8. Delete wgpu/WGSL and obsolete Rust pixel loops only after an ownership inventory has no unresolved owner.

### System-Wide Impact

- `pm-engine` changes from an in-process wgpu renderer to a client of the Halide worker while preserving its public `Frame` and adjustment-facing API during migration.
- `pm-ai` keeps model sessions and geometric results. Tauri commands exchange sealed model tensors with host-scheduled AOT in the worker; no Halide runtime links into `pm-ai`.
- `src-tauri/src/commands/mod.rs` loses pixel loops and direct renderer resource management. It remains the orchestration owner.
- Frontend rendering continues to consume JPEG bytes. It gains only a compact worker-state/error surface using existing Chinese hard-coded UI conventions.
- Release packaging gains the worker executable, generated AOT objects, minimal runtime, manifest, and MIT notice.
- Non-Linux targets become explicitly unsupported instead of silently using WGSL.

### Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Stock Halide CUDA driver synchronization blocks indefinitely | Render call cannot be cancelled in-process | Isolate runtime in a killable worker; U1 proves timeout and restart before feature migration. |
| One fused kernel grows too large | Register pressure, compiler limits, or latency failure | U1 starts with representative branches and sampling; every feature unit rechecks launch count, compiled object size, and latency. Stop if the stock runtime cannot meet gates. |
| Removing fallback turns backend failure into outage | Preview and export unavailable | Visible worker state, one restart, structured error, exact allowlist, and no silent fallback. |
| Shared-mapping resize or ownership race | `SIGBUS`, stale pixels, leaked descriptors, or replay failure | `SOCK_SEQPACKET`, exact descriptor counts, immutable seals, checked size math, single-writer creation, ACK-close order, and restart-retained replay descriptors are mandatory in KTD3 and U2. |
| Host/GPU cache duplication exceeds memory | OOM on large sources | Persistent source allocation, revisioned sidecars, preview single tile, export strips, closed memory ledger. |
| Neighborhood filters create tile seams | Export differs from preview | One declared maximum halo, global coordinates, overlapping recomputation, seam tests. |
| Host AOT scope is incomplete | Rust pixel algorithms remain hidden | Maintain `docs/halide-pixel-ownership.md`, mapping each deterministic pixel loop to its Halide generator, revision key, owning unit, and deletion proof; U7 blocks deletion until every entry is resolved. |
| Sony-only visual corpus misses vendor behavior | False cross-vendor confidence | Label the gate Sony-only and defer other vendors without claiming support. |
| Official archive availability changes | Builds become irreproducible | Verify and cache by exact archive SHA; fail closed when the archive differs. |
| Reference code imports incompatible runtime assumptions or unclear license obligations | JIT/fallback paths return or release provenance becomes ambiguous | Treat `photo-manufactura` as study-only; adapt only exact Halide v21 app code after recording source path, commit, license, source hash, transformation, and owning test in `upstream-sources.toml`. |
| Device selection chooses an unintended GPU | Invalid benchmark and behavior | Set `HL_GPU_DEVICE`, attest the selected NVIDIA device name, UUID, compute capability, and driver, then allowlist the exact tuple before the worker becomes `Ready`. |

### Sources and Research

- `src-tauri/engine/src/lib.rs` - current renderer ownership, caches, readback, and public API.
- `src-tauri/engine/src/shader.rs` - current deterministic pixel inventory and stage ordering.
- `src-tauri/engine/src/decode.rs` and `src-tauri/engine/src/raw.rs` - preserved source contract.
- `src-tauri/pm-ai/src/` - ONNX inference and deterministic pixel loops to separate.
- `src-tauri/src/commands/mod.rs` - orchestration and remaining pixel-processing loops.
- Halide v21.0.0 README and generator documentation: https://github.com/halide/Halide/tree/v21.0.0
- Halide v21 CUDA runtime header: https://github.com/halide/Halide/blob/v21.0.0/src/runtime/HalideRuntimeCuda.h
- Halide v21 CUDA runtime implementation: https://github.com/halide/Halide/blob/v21.0.0/src/runtime/cuda.cpp
- Halide local Laplacian reference at exact v21 commit: https://github.com/halide/Halide/blob/b629c80de18f1534ec71fddd8b567aa7027a0876/apps/local_laplacian/local_laplacian_generator.cpp; source SHA-256 `595a379eea46ba4862caeb1ff86bc41769c6e53423e1904d00e6ed6947d8edc4`.
- Halide bilateral grid reference at exact v21 commit: https://github.com/halide/Halide/blob/b629c80de18f1534ec71fddd8b567aa7027a0876/apps/bilateral_grid/bilateral_grid_generator.cpp; source SHA-256 `2911e77dcb65f95f5f5bc616934945a13aae42777b14b0e33fea9304b05849e0`.
- Halide unsharp reference at exact v21 commit: https://github.com/halide/Halide/blob/b629c80de18f1534ec71fddd8b567aa7027a0876/apps/unsharp/unsharp_generator.cpp; source SHA-256 `324d2ceb70891b12e1c7aa09b19a8dba5b7e866723e543cdcd7ed60c400f562c`.
- Halide compositing reference at exact v21 commit: https://github.com/halide/Halide/blob/b629c80de18f1534ec71fddd8b567aa7027a0876/apps/compositing/compositing_generator.cpp; source SHA-256 `4997e73ac3cc96c4d9e7b73c106d735c68c76d02d563e08a052bf563e757b8be`.
- Halide resize reference at exact v21 commit: https://github.com/halide/Halide/blob/b629c80de18f1534ec71fddd8b567aa7027a0876/apps/resize/resize_generator.cpp; source SHA-256 `91a57da4d4d4f514276e3558eba2eb4b1a99f35a2a21ed5a18ebf510fb1a0f71`.
- The fixed Halide v21 license text has SHA-256 `ae33bdc767ac668fc2e41756471e713b00e3726b7f1c1c3290d51864041f92d2`; every adapted source remains subject to that notice and the per-source provenance ledger.
- `photo-manufactura` architecture at reviewed commit `73ad62137133dce613476c6640c5c20bf2ef5bd8`: https://github.com/blendezu/photo-manufactura/tree/73ad62137133dce613476c6640c5c20bf2ef5bd8. Its stateless graph organization informed KTD14; its runtime, build, cache, fallback, and data-transfer architecture is explicitly rejected. Its GPL-3.0 license text has SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`; no source is copied before PixelMaster adopts a compatible root license.

## Implementation Units

### U1. Stock Halide AOT and Worker Viability Gate

**Goal:** Prove that the exact official unmodified Halide 21 archive can generate, link, package, and execute a representative one-launch CUDA pipeline inside a killable worker on the reference GPU.

**Requirements:** R6, R9-R12, R14; AE5, AE8; KTD1, KTD2, KTD6, KTD10, KTD13.

**Dependencies:** Verified baseline commit `f9a660b392b3f77b937e5e19e807c2c2f5cfab66`, the official Halide archive, NVIDIA CUDA Driver API loader, C++ build tools, reference RTX 5090, and at least 12 local Sony RAW files.

**Status:** Passed. Reproducible AOT and release/performance evidence were migrated to `build/qualified-v13/evidence`, with CUDA/OpenCL/CPU authorities under `build/qualified-v13/authorities`; the private Sony viability corpus remains outside the repository.

**Files:**

- `src-tauri/Cargo.toml`
- `src-tauri/Cargo.lock`
- `src-tauri/engine/Cargo.toml`
- `src-tauri/engine/build.rs`
- `src-tauri/engine/src/bin/halidecandidate.rs`
- `src-tauri/engine/tests/halide_aot_contract.rs`
- `src-tauri/pm-render-contract/Cargo.toml`
- `src-tauri/pm-render-contract/src/lib.rs`
- `src-tauri/pm-halide-worker/Cargo.toml`
- `src-tauri/pm-halide-worker/build.rs`
- `src-tauri/pm-halide-worker/src/main.rs`
- `src-tauri/pm-halide-worker/src/runtime.rs`
- `src-tauri/pm-halide-worker/halide/CMakeLists.txt`
- `src-tauri/pm-halide-worker/halide/aot-manifest.toml`
- `src-tauri/pm-halide-worker/halide/resource-budget.toml`
- `src-tauri/pm-halide-worker/halide/generator/pm_generators.cpp`
- `scripts/build-halide-pipeline.sh`
- `scripts/verify-halide-aot.sh`
- `scripts/verify-halide-candidate.sh`
- `tests/raw-corpus/README.md`
- `docs/09-换机交接与后续开发指南.md`

**Approach:**

- Verify the official archive and compile generators against its packaged headers and `libHalide` without compiling Halide source.
- Generate one minimal stock `host-cuda-cuda_capability_86` runtime and host-scheduled plus CUDA-scheduled `no_runtime` objects. Record exact hashes and target identity.
- Build a representative fused kernel from `resource-budget.toml`. It exercises 16 device-buffer argument slots, 64 parameter branches, 96 sampled values per output, 32-pixel support, fixed metadata, the 2048x2048 inpaint-atlas contract, color and portrait arithmetic, and packed RGBA8 output at every declared U1 extent.
- Launch the AOT call in a worker process. Pin and attest `HL_GPU_DEVICE`, NVIDIA device name, UUID, compute capability, driver, emitted `sm_86` PTX, and stock-runtime driver synchronization separately.
- Use private Sony inputs only from a local, Git-ignored dataset directory outside `PM_BUILD_ROOT`. Do not commit images, paths, contact sheets, or benchmark records.
- Treat U1 as stop/go. Do not begin U2 if CUDA execution, one-launch fusion, worker termination, finite output, AOT identity, or latency fails.

**Test Scenarios:**

1. The exact archive name, source commit, SHA, Halide version, target, generator hash, schedule revision, AOT object hash, runtime hash, and MIT notice validate.
2. A changed archive, generator, target, runtime, or object hash fails before link or execution.
3. Missing or invalid `PM_HALIDE_ARCHIVE` and an extracted `PM_HALIDE_ROOT` without the exact manifest-verified bundle hashes produce a clear build error and never select a system Halide.
4. The representative AOT object executes on the attested RTX 5090 CUDA context. CPU and unspecified targets cannot pass.
5. Synthetic neutral, ramp, extreme, NaN-injection, empty-mask, and edge-sampling inputs produce finite bounded output with declared behavior.
6. The representative parameter render emits one CUDA kernel launch at 512x768, 4096x2731, 4096x6144, and 2048x8192; each run records PTX/object size, buffer-argument count, branch/sample budget, shared memory, latency, and output bounds.
7. Stock-runtime readback records kernel submission, `cuMemcpyDtoH` or `cuMemcpyDtoHAsync`, stream/context synchronization, host-buffer readiness, and IPC separately and satisfies the standard and maximum-envelope readback gates.
8. Worker startup/probe, cache, preview, export-tile, and shutdown deadline injections trigger the exact KTD2 classification without blocking the parent.
9. Killing or hanging the worker leaves the parent responsive and demonstrates one bounded restart path.
10. Two clean generator builds from the same official archive and pinned generator environment produce byte-identical AOT/runtime output after normalization.
11. Release inspection finds generated runtime/AOT and MIT notice but no `libHalide`, LLVM, JIT, wgpu, or WGSL in the worker artifact.
12. At least 12 private Sony RAWs run through the disposable candidate without crash, non-finite output, or a repeatable blocker category. The evidence is labeled Sony-only.

**Verification:** U1 passes only with recorded archive, resource-budget, and AOT identities; selected NVIDIA device, UUID, compute-capability, driver, and PTX-target attestation; single-launch traces at all declared extents; latency/readback distributions; deadline and worker-timeout evidence; finite-output evidence; and private Sony reports below `PM_BUILD_ROOT`.

### U2. Worker Protocol, Shared Mappings, and Engine Client

**Goal:** Establish the production process boundary, versioned revisions, bounded mappings, final readback, and one-restart lifecycle without changing the active product renderer.

**Requirements:** R11-R15; F1, F2, F5; AE3, AE5, AE6; KTD2, KTD3, KTD5, KTD10.

**Dependencies:** U1.

**Status:** Closed locally. `pnpm halide:verify-protocol` passes against the final live files; all first-round findings and follow-up proof gaps are fixed. A fresh-context retry closure review and a follow-up live-artifact attestation both report no P0/P1 findings.

**Files:**

- `src-tauri/pm-render-contract/src/lib.rs`
- `src-tauri/pm-render-contract/src/error.rs`
- `src-tauri/pm-render-contract/src/lifecycle.rs`
- `src-tauri/pm-render-contract/src/mapping.rs`
- `src-tauri/pm-render-contract/src/protocol.rs`
- `src-tauri/pm-render-contract/tests/protocol_contract.rs`
- `src-tauri/pm-halide-worker/src/main.rs`
- `src-tauri/pm-halide-worker/src/service.rs`
- `src-tauri/pm-halide-worker/tests/worker_smoke.rs`
- `src-tauri/engine/src/halide_client.rs`
- `src-tauri/engine/src/halide_engine.rs`
- `src-tauri/engine/src/bin/halideprotocol.rs`
- `scripts/verify-halide-protocol.sh`

**Approach:** Define source, typed sidecar, AI-tensor, preview/export render, frame, error, health, and shutdown messages with a fixed versioned 24-byte header plus byte-canonical JSON bounded to 64 KiB. Use a private `SOCK_SEQPACKET` socketpair and sealed `memfd` descriptors according to KTD3. Validate message/FD count, descriptor schema, source/revision/generation, stride alignment, mapping identity, seals, exact size, and checked extent math before read-only mapping. Keep `Engine::render_rgba()` and `Frame` unchanged; the new client remains unselected until the later product cutover. The parent applies absolute 2s startup/cache/shutdown, 250ms preview, and 5s export-tile deadlines, one automatic restart with source-first latest-sidecar replay, terminal second failure, and one explicit retry. Lifecycle state keeps the last accepted/published snapshot separate from the exact pending render: `begin_render` updates only pending, a matching Frame atomically promotes it, a structured rejection clears only the exact matching pending snapshot, the first fault restart preserves pending only for exact resume, and terminal failure clears it before explicit retry.

**Test Scenarios:**

1. Valid sealed source, tensor, sidecar, and output descriptors map read-only with exact bounds, channel layout, message association, and ownership transfer.
2. Missing seals, post-size-change attempts, truncated, oversized, duplicate, stale, wrong-schema, wrong-source, extra-fd, missing-fd, and overflowed descriptors fail without mapping untrusted ranges or delivering `SIGBUS`.
3. An older generation returned after a newer render never publishes.
4. Worker exit, timeout, protocol corruption, and restart replay invalidate prior generations.
5. One restart retains only parent-owned sealed replay descriptors, closes every dead-worker descriptor, restores the active source and current revisions, and enters `Unavailable` after a second failure.
6. The parent process remains responsive while the worker is blocked; Tauri/UI state wiring remains a later cutover concern.
7. Source descriptors above 100MP, either source dimension above 16,384, preview dimensions above 4096x8192, preview pixels above 25,165,824, zero dimensions, and overflowed byte-length calculations fail visibly before mapping or worker publication.

**Verification:** `pnpm halide:verify-protocol` runs 28 protocol, mapping, worker, existing engine, and dedicated Frame-client tests plus a real fork/exec fault smoke. It proves mapping bounds/alignment/seals, exact schema bytes, raw ancillary mismatch/truncation and no-leak handling, mapping-reuse rejection, independent source-analysis/render-schema/AOT identities, revision-domain monotonicity, stale Frame rejection, transactional source replacement, initial source-load timeout recovery with a fresh worker, `SIGSTOP` preview deadline and automatic restart, newest-sidecar replay distinguished as `Unsupported` rather than `StaleRevision`, worker-exit detection, terminal second failure and failed restart, live-worker kill/reap, graceful shutdown, explicit retry, and structured deadline/error propagation without enabling the Halide renderer. Evidence below `PM_BUILD_ROOT` includes sanitized test inventory plus source-set, binary, report, and toolchain hashes with enforced `0700`/`0600` modes and privacy scan.

**Final local evidence:** source set `60c222833b16b05e639ffc7d12ee224b9412bb772b439ab5751a3fac9a087ac0`; worker `d9b3e473f1d32e21973c6083232c1936db99a4edee12228e282eb1d517fe14bf`; client `5f0b05bbf3b0c6773ab1be36a744a134c14e434b03f2baf5c7c25a0a7d2013c3`; report `12b25ae92c019950faa36aa262f62c1d1e7082ce3d1d570e1f263285bc39192e`; warmed-preview hang detection `264.23077 ms`; killed-worker exit detection `0.49527000000000004 ms`. The retry review first detected that a later Cargo command had overwritten the attested live worker; rerunning the protocol gate as the final Cargo-target-mutating step closed that artifact-order P1. The follow-up independent attestation states `Retry U2 closure review: no P0/P1 findings.` U2's valid render response remains intentionally `Unsupported`; real Halide source rendering begins in U3, and product wgpu removal remains U7.

### U3. Halide Source Pipeline and Host AOT Adapters

**Goal:** Move source-domain and ONNX-bound deterministic pixel work into Halide while preserving LibRaw and ONNX model execution.

**Requirements:** R1-R4, R8, R13; F1, F3; AE1, AE2, AE4; KTD4, KTD5, KTD8.

**Dependencies:** U2.

**Files:**

- `src-tauri/pm-halide-worker/halide/generator/source_cache.cpp`
- `src-tauri/pm-halide-worker/halide/generator/ai_host.cpp`
- `src-tauri/pm-halide-worker/src/worker.rs`
- `src-tauri/engine/src/halide_engine.rs`
- `src-tauri/engine/src/decode.rs`
- `src-tauri/pm-ai/src/inpaint.rs`
- `src-tauri/pm-ai/src/body_parser.rs`
- `src-tauri/pm-ai/src/parser.rs`
- `src-tauri/src/commands/mod.rs`
- `src-tauri/pm-halide-worker/halide/tests/generator_contract.cpp`
- `src-tauri/engine/tests/halide_source_contract.rs`
- `docs/halide-pixel-ownership.md`

**Approach:** Implement explicit RAW-linear and raster-gamma source paths. Generate source mips and bounded analysis caches in CUDA AOT. Execute resize, tensor normalization, mask argmax/resampling, morphology, LaMa restore, feather, and other deterministic ONNX-bound pixel work as host-scheduled AOT inside the worker. Tauri commands pass sealed model tensors between the worker and `pm-ai`; NMS, identity, and point geometry remain Rust. Create `docs/halide-pixel-ownership.md` from a source scan and update each entry with its Halide owner, revision key, test, and deletion unit.

**Test Scenarios:**

1. RAW scene-linear and raster gamma sources follow different explicit color-domain paths.
2. As-shot metadata is materialized once and is not double-applied.
3. Host AOT model inputs match each model's dimensions, channel order, range, and padding contract.
4. Mask and LaMa postprocessing stays within declared bounds and never changes outside-mask pixels except documented feather.
5. Source and AI revision changes rebuild only their affected caches.
6. Extreme dimensions, empty masks, thin masks, and non-square inputs remain bounded and deterministic.
7. Every deterministic pixel loop found in the four owning source areas has one checked-in inventory entry; unresolved entries block U4 and U7.

**Verification:** Decode goldens remain valid at the decode boundary, while new host-AOT and cache tests prove the Halide-owned pixel results independently.

### U4. Geometry, Warp, Masks, Curves, and Sidecar Caches

**Goal:** Give Halide complete ownership of deterministic geometry fields and sidecar pixel caches needed by the renderer.

**Requirements:** R1, R4-R7, R13; F2, F3; AE4; KTD5, KTD7, KTD9.

**Dependencies:** U3.

**Files:**

- `src-tauri/pm-halide-worker/halide/generator/warp_cache.cpp`
- `src-tauri/pm-halide-worker/halide/generator/render.cpp`
- `src-tauri/pm-halide-worker/src/worker.rs`
- `src-tauri/engine/src/halide_params.rs`
- `src-tauri/pm-render-contract/src/lib.rs`
- `src-tauri/pm-ai/src/warp.rs`
- `src-tauri/engine/tests/halide_sidecar_contract.rs`

**Approach:** Keep point-anchor generation in Rust, then use Halide to generate, validate, and sample the warp field. Upload bounded face, subject, body, local-tone, curve, color-editor, and inpaint sidecars by independent revisions. Replace the WGSL uniform with the typed Halide parameter schema and fixed-capacity sidecar descriptors. The canonical persistent render-sidecar set is geometry, face, subject, body, local-tone, curve, color-editor, and inpaint. `AiMask` is a LaMa input auxiliary checked through `AiTransaction.auxiliary_revision`; although its revision remains representable on the wire, it is excluded from adjusted-render parameter/cache equality and cannot become an implicit U5 composition dependency. A nonzero render `ai_revision` must be proven by a live AI artifact or by a replayed canonical AI-domain render sidecar with the same mapping revision; an auxiliary mask never satisfies that check.

**Test Scenarios:**

1. Zero or incomplete anchors produce identity warp.
2. Extreme anchors remain finite, bounded, and free of foldover under the new validation rule.
3. Curve edits invalidate only curve state and preserve source/AI caches.
4. Subject and background masks remain complementary after resampling and feather.
5. Sidecar capacity overflow, wrong dimensions, and stale revisions fail before execution.
6. Global-coordinate warp sampling is identical across preview and export tiles away from declared halos.

**Verification:** Sidecar and warp tests establish bounded contracts and stable revision behavior before the full feature render depends on them.

### U5. Fused Global, Local, and Color Pipeline

**Goal:** Implement the complete pointwise and cached-guide adjustment pipeline in the one-launch Halide render generator.

**Requirements:** R5-R8, R13-R15; F2, F4; AE1-AE3, AE7; KTD5-KTD9, KTD12.

**Dependencies:** U4.

**Files:**

- `src-tauri/pm-halide-worker/halide/generator/render.cpp`
- `src-tauri/pm-halide-worker/halide/schedule/preview.h`
- `src-tauri/pm-halide-worker/halide/schedule/export.h`
- `src-tauri/engine/src/halide_params.rs`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `src-tauri/engine/tests/halide_color_contract.rs`
- `src-tauri/engine/tests/halide_tone_contract.rs`

**Approach:** Design new Halide algorithms for exposure, highlight rolloff, white balance, calibration, adaptive global/local tone, levels, curves, HSL, color editor, grading, saturation, vibrance, and local masked composition. Preserve control names and ranges where practical, but establish new formulas and goldens. Keep all parameter-dependent expressions in the fused render schedule. As-shot metadata is identified by the exact `(source_id, source_revision)` pair. Same-ID source replacement acquires `latest_desired -> client -> source_metadata`, completes the worker source transition only after all guards are held, and publishes revisioned metadata plus desired snapshot within that transaction; adjusted parameter resolution occurs under the serialized client guard and fails closed on any identity mismatch. If both automatic attempts for the first source fail, the client retains one exact replay contract while the engine publishes nothing; a successful explicit retry uses the same lock order and atomically initializes the still-absent metadata/desired pair from the exact active replay contract. Explicit retry after an ordinary render fault validates but never overwrites an already published engine source contract.

**Test Scenarios:**

1. Neutral controls are finite and preserve the declared neutral color axis.
2. Exposure, tone zones, levels, and curves satisfy monotone synthetic-ramp contracts.
3. White balance, tint, and calibration move known colors in their declared directions without NaN or negative-output leaks.
4. HSL sectors, color selections, and grading operate only in declared color/lightness ranges.
5. `saturation = -100` remains neutral under every other color control.
6. Global and local controls use the current matching mask revision and never publish a stale composition.
7. The complete feature group still emits one parameter-dependent launch and satisfies latency gates.

**Verification:** New direction and invariant tests pass, the Sony 24-preset sweep is visually reviewed, and no WGSL differential threshold is used.

### U6. Portrait, Dehaze, Detail, Denoise, Grain, and Full Composition

**Goal:** Complete the renderer with all remaining deterministic pixel features while preserving one-launch steady-state rendering.

**Requirements:** R1, R4-R8, R12-R15; F2-F4; AE4, AE7; KTD4-KTD9, KTD12, KTD14.

**Dependencies:** U5.

**Files:**

- `src-tauri/pm-halide-worker/halide/generator/source_cache.cpp`
- `src-tauri/pm-halide-worker/halide/generator/tone_color.cpp`
- `src-tauri/pm-halide-worker/halide/generator/graph/common.h`
- `src-tauri/pm-halide-worker/halide/generator/graph/detail.h`
- `src-tauri/pm-halide-worker/halide/generator/graph/portrait.h`
- `src-tauri/pm-halide-worker/halide/generator/graph/composition.h`
- `src-tauri/pm-halide-worker/halide/upstream-sources.toml`
- `src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp`
- `src-tauri/pm-halide-worker/halide/schedule/preview.h`
- `src-tauri/pm-halide-worker/halide/schedule/export.h`
- `src-tauri/engine/src/halide_params.rs`
- `src-tauri/engine/tests/halide_portrait_contract.rs`
- `src-tauri/engine/tests/halide_detail_contract.rs`
- `src-tauri/engine/tests/halide_composition_contract.rs`
- `src-tauri/engine/src/bin/halidebench.rs`

**Approach:** First preserve the proven U5 expression while extracting color-domain helpers, bounded neighborhood definitions, portrait operations, and final composition into stateless compile-time graph modules. `tone_color.cpp` remains the one top-level generator and owns the single output schedule; module boundaries must not add AOT calls or runtime buffers. Add dehaze analysis/cache and other parameter-independent guides as independently revisioned cache generators. Adapt the exact Halide v21 unsharp, bilateral-grid, local-Laplacian, and compositing math only where it meets the declared support radius and one-launch contract; do not copy their `compute_root` multi-kernel schedules into steady-state rendering. Then add edge-aware texture and clarity, sharpening, luminance and chroma denoise, skin and portrait tools, LaMa patch composition, chromatic correction, grain, vignette, and final RGBA8 conversion. Define each neighborhood support radius and the pipeline maximum halo. Keep grain and geometry in full-image coordinates. Record every adapted upstream source's exact commit, path, license, hash, transformation, and owning tests; do not import `photo-manufactura` code, autoscheduler, JIT, OpenCV, or CPU fallback.

**Test Scenarios:**

1. Dehaze remains bounded in flat sky, branches, high saturation, and deep shadows.
2. Detail and sharpening respond to edges without halos outside the declared support.
3. Denoise reduces synthetic noise without shifting a neutral patch or destroying an edge beyond its contract.
4. Portrait operations are confined to valid face/body masks and preserve excluded pixels.
5. LaMa composition changes only the user region plus inward feather.
6. Grain is stable across tiles and does not alias across preview extents.
7. All features enabled stay within launch-count, latency, memory, and finite-output gates.
8. Extracting graph modules preserves the accepted U5 synthetic invariants and 24-preset outputs before new U6 effects are enabled.
9. The upstream provenance gate rejects an unknown commit, mismatched source hash, incompatible license record, post-v21-only API, autoscheduler dependency, or imported runtime driver layer.

**Verification:** Focused tests, benchmark distributions, source-cache accounting, and visual crops prove each feature group and the combined pipeline.

### U7. Tiled Export, Product Cutover, and wgpu Removal

**Goal:** Make Halide the only product renderer, prove full-resolution tiled output, and delete every retired renderer owner.

**Requirements:** R1, R7-R10, R12-R15; F1-F4; AE7, AE8; KTD1, KTD8-KTD12, KTD14.

**Dependencies:** U6.

**Files:**

- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/halide_engine.rs`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `src-tauri/engine/src/bin/spike.rs` (delete or rewrite without wgpu/pollster)
- `src-tauri/engine/src/bin/hslprobe.rs` (delete or rewrite without wgpu/pollster)
- `src-tauri/engine/src/shader.rs` (delete)
- `src-tauri/engine/Cargo.toml`
- `src-tauri/Cargo.lock`
- `src-tauri/src/commands/mod.rs`
- `src-tauri/src/lib.rs`
- `src-tauri/tauri.conf.json`
- `src/App.tsx`
- `docs/halide-pixel-ownership.md`
- `scripts/verify-example-raw.sh`
- `scripts/verify-release.sh`
- `src-tauri/engine/tests/halide_export_contract.rs`

**Approach:** Implement full-image-coordinate tile planning, halo overlap, atomic frame/export publication, and final JPEG flow. Adapt the exact Halide v21 resize center-coordinate, normalized-kernel, and strict-float rules where they improve export scaling, while preserving PixelMaster's fixed packed RGBA8 and tile-origin contract rather than importing the app driver. Switch `Engine` to the Halide client, remove the development selector, delete wgpu pipelines and WGSL shaders, remove obsolete Rust pixel loops, and remove wgpu/pollster dependencies. Preserve the frontend IPC and project-control vocabulary. Close every checked-in pixel-ownership entry before deleting its old owner.

**Test Scenarios:**

1. Preview and export use the same algorithm and revisions at different schedules.
2. Synthetic impulse, gradient, mask edge, grain, warp, and dehaze cases have no tile seam above 1/255.
3. A 4688x7028 Sony RAW exports at default and extreme settings within time and memory gates.
4. A validated synthetic 100MP source completes tiled export without full-frame intermediate allocation.
5. `src/App.tsx` derives preview backing dimensions that preserve aspect and fit the R14 width, height, and total-pixel envelope.
6. Repository search finds no active wgpu, wgpu-hal, pollster, WGSL, shader module, or retired pixel-loop owner.
7. Existing UI render, underlay, open-photo, export, reset, undo/redo, and persistence flows still call the preserved command contract.
8. A checked-in `docs/halide-pixel-ownership.md` has no unresolved entry, and repository search agrees with its final deletion proof.
9. Sources above the R14 megapixel or side limit fail visibly without allocating a worker source buffer.

**Verification:** Release and example-RAW gates pass through Halide only, dependency inspection proves wgpu removal, and visual seam evidence is displayed and reviewed.

### U8. Fault Qualification, Sony Visual Gate, and Release Packaging

**Goal:** Qualify the Halide-only product path under faults, long sessions, private Sony inputs, and release packaging constraints.

**Requirements:** R9-R15; F1-F5; AE3-AE8; KTD1-KTD3, KTD5, KTD10, KTD12-KTD14.

**Dependencies:** U7.

**Files:**

- `src-tauri/pm-halide-worker/tests/worker_smoke.rs`
- `src-tauri/engine/src/bin/halidebench.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `scripts/verify-halide-release.sh`
- `scripts/verify-release.sh`
- `scripts/verify-example-raw.sh`
- `tests/raw-corpus/README.md`
- `docs/09-换机交接与后续开发指南.md`
- `src/components/HeaderBar.tsx`
- `src/hooks/useRenderLoop.ts`
- `src/styles.css`

**Approach:** Exercise crash, timeout, malformed IPC, stale generation, open/close, source replacement, and one-restart behavior. Run the complete Sony-only visual matrix and performance/memory matrix. Package the worker, AOT manifest, minimal runtime, Halide MIT notice, and all notices required by recorded adapted upstream sources; do not package generators, RunGen, autoschedulers, app drivers, JIT, LLVM, or extra runtime targets. Use the existing photo-loading surface during `Starting`; freeze the last valid frame during `Restarting`; disable export until replay; and show compact Chinese `Unavailable`, reason, and `重试渲染器` controls without adding an i18n framework.

**Test Scenarios:**

1. Crash, timeout, protocol corruption, and simulated hung worker preserve Tauri/UI responsiveness.
2. One restart freezes the last valid frame, coalesces edits into the latest snapshot, disables export, then restores current state. A second failure exposes `Unavailable`, disables pixel-changing controls and export, and `重试渲染器` performs one fresh attempt without an automatic retry loop.
3. Fifty photo cycles and 500 seeded updates show no stale publication, memory slope, or cache cross-contamination.
4. Parameter-generation-to-canvas-publication benchmarks satisfy the 512x768, 2,048-wide, and largest-envelope gates and preserve the full worker/JPEG/IPC/bitmap/draw breakdown.
5. The 12-image Sony matrix and 24 presets have no blocker artifact and retain private evidence outside Git.
6. Release installation finds every required AOT/runtime/license artifact and no forbidden compiler or retired renderer dependency.
7. NVIDIA tuple attestation passes only for the measured driver/capability envelope; unknown tuples fail visibly.

**Verification:** The full release gate, package inspection, fault report, performance report, memory ledger, and directly displayed Sony visual evidence pass before enablement.

## Verification Contract

### Command Gates

Planning records command intent; implementation may add focused commands as files land. The final repository must expose stable scripts for these gates:

- Frontend and TypeScript build through `pnpm build`.
- Rust workspace tests through `cargo test --manifest-path src-tauri/Cargo.toml --workspace`.
- Exact archive and AOT identity through `scripts/verify-halide-aot.sh`.
- U1 CUDA viability through `scripts/verify-halide-candidate.sh`.
- U2 process protocol through `scripts/verify-halide-protocol.sh`.
- Halide-only example RAW through `pnpm verify:example-raw`.
- Private Sony corpus and release package through `PM_RAW_CORPUS=<manifested-private-corpus> pnpm verify:release`.
- Formatting, shell syntax, JSON validation, dependency inspection, package symbol inspection, and `git diff --check`.

### Evidence Matrix

| Evidence | Owner | Gate |
|---|---|---|
| Official archive SHA, source commit, target, generator, resource budget, schedule, object, runtime, and notice identities | U1 | Build cannot use a system or modified Halide. |
| Actual CUDA device attestation and one-launch trace | U1 | CPU or unspecified backend cannot pass. |
| Worker kill/restart and parent responsiveness | U1/U2/U8 | Stock-runtime wait cannot freeze the app process. |
| Mapping seals, bounds, ownership, schema, descriptor association, and generation rejection | U2 | Malformed, mutable, stale, or mismatched IPC cannot publish, over-map, or trigger `SIGBUS`. |
| RAW/raster color-domain and host-AOT model adapters | U3 | Pixel ownership and source semantics are explicit. |
| Sidecar, mask, curve, and warp revisions | U4 | Cache invalidation is narrow and stale-safe. |
| Tone/color invariants and Sony sweep | U5 | New algorithm is correct without WGSL parity. |
| Portrait/detail/dehaze/composition tests and combined benchmark | U6 | Full feature pipeline stays bounded. |
| Tile seam, full export, and dependency deletion | U7 | Halide is the sole product renderer. |
| Fault, long-session, end-to-end publication latency, package, memory, performance, and visual reports | U8 | Release is supportable on the allowlisted tuple. |

### Review Requirements

- U1 receives independent systems and performance review before U2.
- U2 receives protocol, file-descriptor, bounds, and lifecycle review.
- U3/U4 receive pixel-ownership inventory review against the checked-in `docs/halide-pixel-ownership.md` to catch hidden Rust processing.
- U5/U6 receive algorithm, schedule, color-domain, and visual review.
- U7 receives deletion and dependency review before old renderer files are removed.
- U8 receives final code, package, fault, performance, and professional visual review.
- Generated screenshots, crops, contact sheets, and benchmark plots are displayed directly during review and remain outside Git unless explicitly licensed and approved.

## Definition of Done

### Global Completion

- The official unmodified Halide 21 AOT pipeline is the only product pixel renderer.
- LibRaw and ONNX Runtime remain the only non-Halide decode/inference boundaries.
- Every deterministic pixel operation has a checked-in Halide generator owner.
- wgpu, wgpu-hal, pollster, WGSL, patched-runtime files, and renderer fallback logic are absent.
- Preview and export pass revision, invariant, visual, performance, memory, seam, and fault gates.
- Worker failure cannot freeze the Tauri/UI process and has one bounded restart.
- Release packages contain only required AOT/runtime/license artifacts and no compiler/JIT payload.
- Private RAWs, private paths, screenshots, generated images, manifests, and benchmark output are absent from Git.
- Abandoned experimental code and dead-end generators are removed from the final diff.
- Documentation explains the stock archive requirement, build, worker states, private corpus, diagnostics, and release verification.

### Unit Completion Map

- U1 is done when stock Halide 21 proves exact AOT and resource-budget identity, actual CUDA execution on the attested NVIDIA tuple, one-launch latency at every declared extent, driver-copy/readback timing, fixed command deadlines, finite output, worker termination, and Sony-only viability.
- U2 is done when sealed protocol mappings, descriptor ownership, bounds, revisions, one restart, and structured failure are independently verified.
- U3 is done when source and ONNX-bound deterministic pixels have Halide owners and explicit color-domain tests.
- U4 is done when geometry, warp, mask, curve, and sidecar caches are bounded and revision-safe.
- U5 is done when global/local tone and every color tool run in the fused Halide render and pass new invariants.
- U6 is done when portrait, dehaze, detail, denoise, composition, grain, vignette, and RGBA8 output pass combined gates.
- U7 is done when tiled export passes, the product switches to Halide, and the old renderer and dependencies are deleted.
- U8 is done when fault, long-session, Sony visual, performance, memory, allowlist, and release-package gates pass.
